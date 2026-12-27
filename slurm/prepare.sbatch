#!/bin/bash -l
#SBATCH --job-name=rag-prepare
#SBATCH --output=logs/%x-%j.out
#SBATCH --mem=24g
#SBATCH -c 2
#SBATCH --time=04:00:00
# CPU-only job: downloads BEIR nq, hotpotqa, msmarco and builds data/<dataset>.json.
# Submit from the project folder:  sbatch slurm/prepare.sbatch
source slurm/env.sh
python prepare_data.py --poisonedrag_dir "$POISONEDRAG_DIR" --beir_dir "$DATA_DIR/beir" \
  --out_dir data --datasets ${DATASETS:-nq hotpotqa msmarco}
ls -la data
