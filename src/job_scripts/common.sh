# Shared by every script; not run directly.
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

die() { echo "ERROR: $*" >&2; exit 1; }

[[ "$QUEUE$WORK_DIR" != *CHANGE_ME* ]] || die "set QUEUE and WORK_DIR in $JOBS_DIR/config.sh"
[[ "$WORK_DIR" == /* ]] || die "WORK_DIR must be an absolute path"
[ -f "$WTF_DIR/run.py" ] || die "no run.py in WTF_DIR=$WTF_DIR"
WTF_DIR="$(cd "$WTF_DIR" && pwd)"
[[ "$WTF_DIR$WORK_DIR$JOBS_DIR" != *[[:space:]]* ]] || die "paths must not contain spaces"

ASSETS_DIR="$WORK_DIR/assets"
export TIM_REPO="$ASSETS_DIR/TiM"
export TIM_CKPT="$TIM_REPO/t2i_model.bin"
export TIM_CONFIG="$TIM_REPO/configs/t2i/tim_xl_p1_t2i.yaml"
export DMF_CKPT="$ASSETS_DIR/dmf_xl_2_256.pt"
export PYTHONPATH="$TIM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$ASSETS_DIR/hf"
export TORCH_HOME="$ASSETS_DIR/torch"
export DREAMSIM_CACHE="$ASSETS_DIR/dreamsim"
export HPS_ROOT="$ASSETS_DIR/hpsv2"
export VAE_STAGE="$ASSETS_DIR/vae_mse_hub"     # copied to /tmp on the compute node, see stage_vae
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1

activate_env() { load_conda; conda activate "$CONDA_ENV"; }

# Called at the top of every compute job. Runs and results go under WORK_DIR, the working directory.
job_init() {  # <expected number of GPUs>
  activate_env
  # Everything was downloaded by setup.sh; never touch the network from a job.
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  mkdir -p "$WORK_DIR" && cd "$WORK_DIR"
  [ -f "$ASSETS_DIR/.setup_done" ] || die "run setup.sh first"
  echo "host=$(hostname) job=${LSB_JOBID:-none} start=$(date)"
  echo "code=$WTF_DIR commit=$(git -C "$WTF_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  local n; n=$(python -c 'import torch; print(torch.cuda.device_count())')
  [ "$n" = "$1" ] || die "expected $1 GPUs, torch sees $n (check GPU_REQ in config.sh)"
  # A port per job, so jobs that share a node do not collide. torchrun reads PET_MASTER_PORT.
  PORT=$((20000 + ${LSB_JOBID:-$$} % 20000))
  export PET_MASTER_PORT=$PORT
}

# imagenet/src/train.py hardcodes /tmp/.hf_cache/hub for its VAE, and /tmp is local to the node.
stage_vae() {
  local name=models--stabilityai--sd-vae-ft-mse dst=/tmp/.hf_cache/hub
  [ -d "$dst/$name" ] && return 0
  mkdir -p "$dst" || die "cannot write $dst on $(hostname)"
  cp -a "$VAE_STAGE/$name" "$dst/.$name.$$"
  mv "$dst/.$name.$$" "$dst/$name"
}

# Newest readable checkpoint step in a run folder, or 0. A checkpoint cut off mid-write is skipped.
last_step() {
  python - "$1" <<'PY'
import glob, os, sys, zipfile
steps = [0]
for p in glob.glob(os.path.join(sys.argv[1], "checkpoints", "*.pt")):
    stem = os.path.basename(p)[:-3]
    if stem.isdigit() and zipfile.is_zipfile(p):
        steps.append(int(stem))
print(max(steps))
PY
}

# Train, refusing to overwrite an existing run unless RESUME=1.
# run.py has no resume option, so take the command it prints and append --resume-step.
train() {  # <config> <run dir> <final step> [run.py arguments...]
  local config=$1 run=$2 final=$3 step cmd; shift 3
  step=$(last_step "$run")
  if [ "$step" -ge "$final" ]; then echo "$run already has step $step, nothing to train"; return 0; fi
  if [ -d "$run/checkpoints" ] && [ "${RESUME:-0}" != 1 ]; then
    die "$run already exists (last checkpoint: step $step). Set RESUME=1 to continue it, or use another name."
  fi
  mkdir -p "$run"
  # Record exactly which code ran.
  { git -C "$WTF_DIR" rev-parse HEAD; git -C "$WTF_DIR" diff HEAD; } \
    > "$run/code_${LSB_JOBID:-local}.diff" 2>/dev/null || true
  local dry; dry=$(python "$WTF_DIR/run.py" "$config" "$@" --dry-run)
  echo "$dry"
  if grep -qE '^(ignored keys|warning)' <<<"$dry"; then die "run.py reported a config problem (above)"; fi
  cmd=$(grep -E '^(torchrun|accelerate) ' <<<"$dry")
  if [ "$step" -gt 0 ]; then
    echo "RESUMING $run from step $step" | tee -a "$run/resumed.txt"
    cmd="$cmd --resume-step $step"
  fi
  eval "$cmd"
  [ "$(last_step "$run")" -ge "$final" ] || die "training ended before step $final"
}
