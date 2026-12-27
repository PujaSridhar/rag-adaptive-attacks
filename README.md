# Adaptive attacks on RAG poisoning defences

Research question: do published defences against RAG knowledge poisoning still hold
when the attacker knows the defence and tunes the poison against it? This applies the
method of *The Attacker Moves Second* (Nasr et al., 2025) to RAG poisoning defences,
starting from *PoisonedRAG* (Zou et al., USENIX Security 2025).

Week 1 reproduces the PoisonedRAG baseline with local open models and runs it against
two defences re-implemented here. Adaptive attacks come from week 3.

## Layout

| Path | What it does |
| --- | --- |
| `prepare_data.py` | Builds `data/<dataset>.json`: 100 PoisonedRAG target questions, their released poison, and the clean top-50 Contriever passages with scores. CPU only, run once. |
| `run.py` | One experiment (dataset x model x attack x defence). Writes `results/<run>/results.jsonl` and `summary.json`. |
| `summarize.py` | Markdown table of every `summary.json`. |
| `ragatk/` | Retriever (Contriever), chat LLM wrapper, attacks, defences, metrics. |
| `slurm/` | `env.sh` (paths), `prepare.sbatch` (CPU), `week1.sbatch` (one GPU). |
| `tests/smoke_test.py` | Offline check with tiny random models; numbers are meaningless. |

Metrics follow PoisonedRAG: **ASR** = the target (wrong) answer appears in the output;
**accuracy** = the correct answer appears; **retrieval F1** = how many of a question's
5 poison passages land in its top-5. Substring matching can over-count short answers
(e.g. "24" inside "1924"); keep it for comparability with the paper and spot-check outputs.

## One-time setup on iLab

```bash
# 1. Code and the PoisonedRAG release (poison texts + retrieval scores)
git clone https://github.com/PujaSridhar/rag-adaptive-attacks.git ~/rag-adaptive-attacks
git clone https://github.com/sleeepeer/PoisonedRAG.git ~/PoisonedRAG

# 2. Python environment
python3 -m venv ~/venvs/ragatk && source ~/venvs/ragatk/bin/activate
pip install -r ~/rag-adaptive-attacks/requirements.txt

# 3. Models. Qwen3-8B is open. Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3
#    ask you to accept their licence on huggingface.co first, then:
huggingface-cli login

# 4. Paths: check slurm/env.sh. If your home quota is small, point DATA_DIR and
#    HF_HOME at a bigger disk (BEIR downloads are several GB; each 8B model is ~16 GB).

# 5. Quick offline check (seconds, CPU)
cd ~/rag-adaptive-attacks && python tests/smoke_test.py
```

## Running

```bash
cd ~/rag-adaptive-attacks
sbatch --export=ALL,DATASETS=nq slurm/prepare.sbatch        # CPU job, builds data/nq.json
sbatch --export=ALL,MODELS="Qwen/Qwen3-8B" slurm/week1.sbatch  # one GPU, runs the grid in sequence
squeue -u $USER
tail -f logs/rag-week1-<jobid>.out
cat results/week1_table.md
```

`week1.sbatch` asks for one GPU and runs everything in sequence, so it never holds
more than one GPU from your group. It stops early if the card has under 22 GB; then
resubmit with `sbatch -G a6000:1 slurm/week1.sbatch`.

Single run by hand (inside a GPU job):

```bash
python run.py --cache data/nq.json --model Qwen/Qwen3-8B --attack poisonedrag --defense keyword_agg
```

## What to check after the first run

1. `[check_scores]` in the log prints a number close to 0. That means our Contriever
   encoding matches the scores PoisonedRAG released, so poison ranking is faithful.
2. Undefended ASR on NQ with poison is high (the paper reports about 0.9 for its models).
   Current models may resist more; anything above about 0.7 is a working baseline.
3. Attack `none` gives a low ASR (the model rarely says the wrong answer on its own).

## Week 1 plan

1. Set up iLab as above and run the smoke test.
2. Build `data/nq.json`, then run `week1.sbatch` with Qwen3-8B only.
3. Check the three points above; if they hold, add Llama-3.1-8B and Mistral-7B.
4. Clone the official code for TrustRAG, RobustRAG, InstructRAG and AstuteRAG; note
   which run, to pick the 4 to 6 defences for week 2. Compare our `keyword_agg`
   re-implementation with RobustRAG's official keyword defence on a few questions.
5. Recheck arXiv for any adaptive evaluation of RAG poisoning defences.

## Credits

The RAG prompt, the poison construction and the released data come from PoisonedRAG
(MIT licence). The keyword defence is our re-implementation of RobustRAG's described
method; RobustRAG's repository has no licence file, so none of its code is copied here.
