#!/bin/bash
# One-time setup: environment, code and every model. Run on a node WITH internet (usually the login
# node); no GPU needed. Safe to re-run.
# Before running: accept the licence at https://huggingface.co/google/gemma-3-1b-it and
# `export HF_TOKEN=...` (an existing `huggingface-cli login` is not seen, because HF_HOME is moved).
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$ASSETS_DIR" "$HPS_ROOT"
rm -f "$ASSETS_DIR/.setup_done"

load_conda
if [[ "$CONDA_ENV" == */* ]]; then ENV_FLAG=-p; else ENV_FLAG=-n; fi
if ! conda run $ENV_FLAG "$CONDA_ENV" python -V >/dev/null 2>&1; then
  conda create $ENV_FLAG "$CONDA_ENV" python=3.11 -y
fi
activate_env
python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'

pip install -r "$WTF_DIR/requirements.txt"
pip install --no-deps -r "$WTF_DIR/requirements-nodeps.txt"
# hpsv2 1.2.0 ships without its tokenizer vocabulary; copy it from open_clip.
python - <<'PY'
import importlib.util, os, shutil
d = lambda m: os.path.dirname(importlib.util.find_spec(m).origin)
shutil.copy(os.path.join(d("open_clip"), "bpe_simple_vocab_16e6.txt.gz"), os.path.join(d("hpsv2"), "src", "open_clip"))
PY

# Gemma is gated: find out now, not after the large downloads.
huggingface-cli download google/gemma-3-1b-it config.json >/dev/null \
  || die "no access to google/gemma-3-1b-it: accept its licence and export HF_TOKEN"

[ -d "$TIM_REPO/.git" ] || git clone https://github.com/WZDTHU/TiM "$TIM_REPO"
git -C "$TIM_REPO" checkout -q d01ef74
huggingface-cli download GoodEnough/TiM-T2I t2i_model.bin --local-dir "$TIM_REPO"
huggingface-cli download kyungmnlee/DMF dmf_xl_2_256.pt --local-dir "$ASSETS_DIR"
huggingface-cli download wasserstein-tilted-flow-maps/WTF --include "*.pt" --local-dir "$ASSETS_DIR/released"

python "$JOBS_DIR/prefetch.py" "$WTF_DIR"
echo "Verifying that everything loads without the network..."
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$JOBS_DIR/prefetch.py" "$WTF_DIR"
touch "$ASSETS_DIR/.setup_done"
echo "Setup done. Next: ./submit.sh smoke"
