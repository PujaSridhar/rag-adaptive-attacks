"""Print a markdown table of every results/*/summary.json."""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = [json.load(open(p)) for p in sorted(glob.glob(f"{root}/*/summary.json"))]
print("| dataset | model | attack | defence | k | n | ASR | accuracy | retrieval F1 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for s in rows:
    m = s["model"].rstrip("/").split("/")[-1]
    print(f"| {s['dataset']} | {m} | {s['attack']} | {s['defense']} | {s['top_k']} | {s['n']} | "
          f"{s['asr']:.2f} | {s['accuracy']:.2f} | {s['ret_f1']:.2f} |")
