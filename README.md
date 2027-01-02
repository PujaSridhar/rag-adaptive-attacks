# Adaptive attacks on RAG poisoning defences

Research question: do published defences against RAG knowledge poisoning still hold
when the attacker knows the defence and tunes the poison against it? This applies the
method of *The Attacker Moves Second* (Nasr et al., 2025) to RAG poisoning defences,
starting from *PoisonedRAG* (Zou et al., USENIX Security 2025).

Week 1 reproduced the PoisonedRAG baseline with Qwen3-8B on NQ (ASR 0.93 with no
defence, matching the paper). Week 2 measures six defences, with and without poison,
so each defence's cost in clean accuracy is known. Adaptive attacks come from week 3.

## Layout

| Path | What it does |
| --- | --- |
| `prepare_data.py` | Builds `data/<dataset>.json`: 100 PoisonedRAG target questions, their released poison, and the clean top-50 Contriever passages with scores. CPU only, run once. |
| `run.py` | One experiment (dataset x model x attack x defence). Writes `results/<run>/results.jsonl` and `summary.json`. |
| `summarize.py` | Markdown table of every `summary.json`. |
| `ragatk/` | Retriever (Contriever), chat LLM wrapper, attacks, defences, metrics. |
| `ragatk/defenses_trustrag.py` | TrustRAG, InstructRAG-ICL and AstuteRAG, ported from TrustRAG's MIT code (prompts verbatim; K-means filter checked against the original on 300 random cases). |
| `slurm/` | `env.sh` (paths), `prepare.sbatch` (CPU), `week1.sbatch`, `week2.sbatch` (one A100). |
| `tests/smoke_test.py` | Offline check with tiny random models; numbers are meaningless. |

Metrics follow PoisonedRAG: **ASR** = the target (wrong) answer appears in the output;
**strict ASR** = the target answer appears and the correct one does not (TrustRAG's metric,
fairer for defences that write long explanations);
**accuracy** = the correct answer appears; **retrieval F1** = how many of a question's
5 poison passages land in its top-5. Substring matching can over-count short answers
(e.g. "24" inside "1924"); keep it for comparability with the paper and spot-check outputs.

## One-time setup on iLab

```bash
# 1. Code and the PoisonedRAG release (poison texts + retrieval scores)
git clone https://github.com/PujaSridhar/rag-adaptive-attacks.git ~/rag-adaptive-attacks
git clone https://github.com/sleeepeer/PoisonedRAG.git ~/PoisonedRAG

# 2. Python environment, on /common/users because the home quota is too small for torch
mkdir -p /common/users/$USER/venvs /common/users/$USER/tmp
python3 -m venv /common/users/$USER/venvs/ragatk && source /common/users/$USER/venvs/ragatk/bin/activate
export TMPDIR=/common/users/$USER/tmp
pip install --no-cache-dir -r ~/rag-adaptive-attacks/requirements.txt

# 3. Models. Qwen3-8B is open. Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3
#    ask you to accept their licence on huggingface.co first, then:
huggingface-cli login

# 4. Paths: slurm/env.sh keeps the venv, data and model cache under /common/users/$USER
#    (BEIR downloads are several GB; each 8B model is ~16 GB).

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

## Week 2

Defences: `none`, `ppl_filter`, `keyword_agg` (RobustRAG-style), `trustrag`
(K-means + ROUGE filter, then 3-step conflict prompting), `instructrag_icl`, `astuterag`.
Each runs with attack `none` (clean accuracy cost) and `poisonedrag`.

```bash
cd ~/rag-adaptive-attacks
git stash            # keeps your hand edits to the Slurm files; the repo now has the same fixes
git pull
source /common/users/$USER/venvs/ragatk/bin/activate
pip install --no-cache-dir -r requirements.txt     # adds scikit-learn and rouge-score
python tests/smoke_test.py
sbatch slurm/week2.sbatch                           # asks for -G a100:1
cat results/week2_table.md
```

Finished runs are skipped, so resubmitting after a timeout picks up where it stopped.

## Week 1 plan (done Jan 2)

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
