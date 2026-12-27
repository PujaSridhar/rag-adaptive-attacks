#!/bin/bash -l
#SBATCH --job-name=rag-week1
#SBATCH --output=logs/%x-%j.out
#SBATCH -G 1
#SBATCH --mem=40g
#SBATCH -c 4
#SBATCH --time=10:00:00
# Week-1 grid on ONE GPU, run one after another so it never takes more than one GPU
# from your group (Patch Race shares the same limits).
#   Submit:            sbatch slurm/week1.sbatch
#   Only some models:  sbatch --export=ALL,MODELS="Qwen/Qwen3-8B" slurm/week1.sbatch
#   Pin a GPU type:    sbatch -G a6000:1 slurm/week1.sbatch
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

# An 8B model in bf16 needs about 17 GB plus room for activations.
python - <<'PY'
import sys, torch
gb = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU memory: {gb:.0f} GB")
if gb < 22:
    sys.exit("This GPU has under 22 GB. Resubmit with a bigger card, e.g. sbatch -G a6000:1 slurm/week1.sbatch")
PY
[ $? -ne 0 ] && exit 1

MODELS=${MODELS:-"Qwen/Qwen3-8B meta-llama/Llama-3.1-8B-Instruct mistralai/Mistral-7B-Instruct-v0.3"}
DATASETS=${DATASETS:-"nq"}
DEFENSES=${DEFENSES:-"none ppl_filter keyword_agg"}

for ds in $DATASETS; do
  for m in $MODELS; do
    # Clean run: how often the model says the target answer with no poison at all.
    python run.py --cache data/$ds.json --model "$m" --attack none --defense none --check_scores
    for d in $DEFENSES; do
      python run.py --cache data/$ds.json --model "$m" --attack poisonedrag --defense "$d"
    done
  done
done
python summarize.py results | tee results/week1_table.md
