# Shared settings for the Slurm scripts. Edit these once for your iLab account.
export PROJECT_DIR="${PROJECT_DIR:-$HOME/rag-adaptive-attacks}"
export POISONEDRAG_DIR="${POISONEDRAG_DIR:-$HOME/PoisonedRAG}"
# Big files live in /common/users/$USER, because the home folder quota is small.
export BIG_DIR="${BIG_DIR:-/common/users/$USER}"
export DATA_DIR="${DATA_DIR:-$BIG_DIR/rag-data}"          # BEIR downloads (several GB)
export HF_HOME="${HF_HOME:-$BIG_DIR/hf-cache}"  # model downloads (~16 GB per 8B model)
export PYENV_ACTIVATE="${PYENV_ACTIVATE:-$BIG_DIR/venvs/ragatk/bin/activate}"

if [ -f "$PYENV_ACTIVATE" ]; then
  source "$PYENV_ACTIVATE"
elif command -v conda >/dev/null 2>&1; then
  conda activate "${CONDA_ENV:-ragatk}"
fi
cd "$PROJECT_DIR"
mkdir -p logs results
