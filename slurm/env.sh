# Shared settings for the Slurm scripts. Edit these once for your iLab account.
export PROJECT_DIR="${PROJECT_DIR:-$HOME/rag-adaptive-attacks}"
export POISONEDRAG_DIR="${POISONEDRAG_DIR:-$HOME/PoisonedRAG}"
export DATA_DIR="${DATA_DIR:-$HOME/rag-data}"          # BEIR downloads (several GB)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"  # model downloads (~16 GB per 8B model)
export PYENV_ACTIVATE="${PYENV_ACTIVATE:-$HOME/venvs/ragatk/bin/activate}"

if [ -f "$PYENV_ACTIVATE" ]; then
  source "$PYENV_ACTIVATE"
elif command -v conda >/dev/null 2>&1; then
  conda activate "${CONDA_ENV:-ragatk}"
fi
cd "$PROJECT_DIR"
mkdir -p logs results
