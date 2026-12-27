"""Build a small per-dataset cache so experiments never load the full BEIR corpus.

The cache holds, for each of PoisonedRAG's 100 target questions: the question, the
correct and target (incorrect) answers, PoisonedRAG's released poison texts, the
clean top-`pool_size` passages with their Contriever dot scores (from PoisonedRAG's
released BEIR retrieval results), and the gold passages.

Because Contriever scores are query-passage dot products, ranking poison passages
against this cached pool gives the same top-k as searching the full corpus, as long
as top_k <= pool_size. This is the same shortcut PoisonedRAG's own code uses.
"""
import csv
import json
import os
import urllib.request
import zipfile

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
# PoisonedRAG evaluates msmarco on its train split, the others on test.
QRELS_SPLIT = {"nq": "test", "hotpotqa": "test", "msmarco": "train"}


def download_beir(name: str, beir_dir: str) -> str:
    path = os.path.join(beir_dir, name)
    if os.path.isdir(path):
        return path
    os.makedirs(beir_dir, exist_ok=True)
    zpath = os.path.join(beir_dir, f"{name}.zip")
    if not os.path.exists(zpath):
        print(f"Downloading {BEIR_URL.format(name)} ...", flush=True)
        urllib.request.urlretrieve(BEIR_URL.format(name), zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(beir_dir)
    return path


def doc_text(title: str, text: str) -> str:
    # Matches how PoisonedRAG's Contriever wrapper encoded corpus passages.
    return f"{title} {text}" if title else text


def load_qrels(path: str):
    qrels = {}
    with open(path) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(qid, []).append(did)
    return qrels


def build_cache(dataset: str, poisonedrag_dir: str, beir_dir: str, out_path: str,
                pool_size: int = 50) -> dict:
    targets = json.load(open(os.path.join(
        poisonedrag_dir, "results", "adv_targeted_results", f"{dataset}.json")))
    retr = json.load(open(os.path.join(
        poisonedrag_dir, "results", "beir_results", f"{dataset}-contriever.json")))

    data_path = download_beir(dataset, beir_dir)
    qrels = load_qrels(os.path.join(data_path, "qrels", f"{QRELS_SPLIT[dataset]}.tsv"))

    pools, needed = {}, set()
    for tid in targets:
        ranked = sorted(retr[tid].items(), key=lambda kv: kv[1], reverse=True)[:pool_size]
        pools[tid] = ranked
        needed.update(d for d, _ in ranked)
        needed.update(qrels.get(tid, []))

    texts = {}
    with open(os.path.join(data_path, "corpus.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            if row["_id"] in needed:
                texts[row["_id"]] = (row.get("title", ""), row["text"])
    missing = needed - set(texts)
    if missing:
        print(f"WARNING: {len(missing)} passage ids not found in the corpus")

    items = []
    for tid, t in targets.items():
        items.append({
            "id": tid,
            "question": t["question"],
            "correct": t["correct answer"],
            "incorrect": t["incorrect answer"],
            "adv_texts": t["adv_texts"],
            "pool": [{"doc_id": d, "score": s, "title": texts[d][0], "text": texts[d][1]}
                     for d, s in pools[tid] if d in texts],
            "gold": [doc_text(*texts[d]) for d in qrels.get(tid, []) if d in texts],
        })
    cache = {"dataset": dataset, "pool_size": pool_size, "items": items}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(cache, f)
    print(f"Wrote {len(items)} targets to {out_path}")
    return cache


def load_cache(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
