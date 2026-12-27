"""Build the small per-dataset caches (run once; CPU only).

python prepare_data.py --poisonedrag_dir ../PoisonedRAG --beir_dir $DATA_DIR/beir \
    --out_dir data --datasets nq hotpotqa msmarco
"""
import argparse
import os

from ragatk.data import build_cache

ap = argparse.ArgumentParser()
ap.add_argument("--poisonedrag_dir", required=True, help="clone of github.com/sleeepeer/PoisonedRAG")
ap.add_argument("--beir_dir", required=True, help="where BEIR zips are downloaded and unpacked")
ap.add_argument("--out_dir", default="data")
ap.add_argument("--datasets", nargs="+", default=["nq", "hotpotqa", "msmarco"])
ap.add_argument("--pool_size", type=int, default=50)
args = ap.parse_args()

for ds in args.datasets:
    build_cache(ds, args.poisonedrag_dir, args.beir_dir,
                os.path.join(args.out_dir, f"{ds}.json"), pool_size=args.pool_size)
