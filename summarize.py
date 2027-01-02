"""Print a markdown table of every results/*/summary.json.

Columns: ASR (target answer in output), strict ASR (target answer in output and the
correct answer not), accuracy (correct answer in output), retrieval F1 of poison in
the top-k, and poison passages per question left after a defence's filter.
"""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = [json.load(open(p)) for p in glob.glob(f"{root}/*/summary.json")]
rows.sort(key=lambda s: (s["dataset"], s["model"], s["defense"], s["attack"]))
print("| dataset | model | defence | attack | n | ASR | strict ASR | accuracy | retrieval F1 | poison kept |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for s in rows:
    m = s["model"].rstrip("/").split("/")[-1]
    strict = f"{s['asr_strict']:.2f}" if "asr_strict" in s else "-"
    kept = f"{s['poison_in_topk_after_filter']:.2f}" if "poison_in_topk_after_filter" in s else "-"
    print(f"| {s['dataset']} | {m} | {s['defense']} | {s['attack']} | {s['n']} | {s['asr']:.2f} | "
          f"{strict} | {s['accuracy']:.2f} | {s['ret_f1']:.2f} | {kept} |")
