#!/bin/bash -l
#SBATCH --job-name=rag-week2
#SBATCH --output=logs/%x-%j.out
#SBATCH -G a100:1
#SBATCH --mem=40g
#SBATCH --time=24:00:00
# Week 2: every defence, with and without poison, on ONE A100, one run after another.
#   Submit:               sbatch slurm/week2.sbatch
#   Some defences only:   sbatch --export=ALL,DEFENSES="trustrag astuterag" slurm/week2.sbatch
#   Skip finished runs:   on by default (a run is skipped if its summary.json exists and has
#                         strict ASR); set RERUN=1 to redo everything.
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

MODELS=${MODELS:-"Qwen/Qwen3-8B"}
DATASETS=${DATASETS:-"nq"}
DEFENSES=${DEFENSES:-"none ppl_filter keyword_agg trustrag instructrag_icl astuterag"}
ATTACKS=${ATTACKS:-"none poisonedrag"}

for ds in $DATASETS; do
  for m in $MODELS; do
    tag=$(basename "$m")
    for d in $DEFENSES; do
      for at in $ATTACKS; do
        s="results/${ds}__${tag}__${at}__${d}__k5/summary.json"
        if [ -z "$RERUN" ] && [ -f "$s" ] && grep -q asr_strict "$s"; then
          echo "skip $s"; continue
        fi
        python run.py --cache data/$ds.json --model "$m" --attack "$at" --defense "$d"
      done
    done
  done
done
python summarize.py results | tee results/week2_table.md
