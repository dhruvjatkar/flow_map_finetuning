# Site settings. Edit this file for your cluster; nothing else should need changing.
# Any value can also be overridden from the environment, e.g. QUEUE=short ./submit.sh smoke

JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── LSF ──────────────────────────────────────────────────────────────────────
: "${QUEUE:=CHANGE_ME}"          # GPU queue (see `bqueues`)
: "${PROJECT:=}"                 # bsub -P, leave empty if your site does not use it
: "${NGPUS:=8}"                  # GPUs per training job, all on one node
: "${TRAIN_CORES:=32}"           # bsub -n for training jobs
: "${EVAL_CORES:=4}"             # bsub -n for 1-GPU evaluation jobs
# GPU request; %N is replaced by the GPU count. Add your site's model selector to get the right
# GPUs, e.g. "num=%N:mode=exclusive_process:gmodel=NVIDIAH100_80GB" (names: `bhosts -gpu -w`).
: "${GPU_REQ:=num=%N:j_exclusive=yes}"
# Extra bsub options, word-split. Put memory here if the site default is small. Units and
# per-slot/per-job meaning differ by site, e.g. TRAIN_EXTRA='-R rusage[mem=8GB]'.
# Training wants about 256 GB of host RAM in total, evaluation about 48 GB.
: "${TRAIN_EXTRA:=}"
: "${EVAL_EXTRA:=}"

# Wall-clock limits, HH:MM. Training times are for 8xH100: raise them for slower or fewer GPUs.
: "${WALL_SMOKE:=2:00}"
: "${WALL_IMAGENET:=5:00}"       # about 3 h expected
: "${WALL_T2I:=9:00}"            # about 6 h expected
: "${WALL_EVAL:=3:00}"           # about 15 min (ImageNet) or 1 h (text-to-image) expected

# ── Paths (shared filesystem, visible from compute nodes, no spaces) ─────────
: "${WTF_DIR:=$JOBS_DIR/../WTF}"               # code to run; point at another checkout for a variant
: "${WORK_DIR:=/CHANGE_ME/wtf_work}"           # about 500 GB free: checkpoints, results, logs, models

# ── Python ───────────────────────────────────────────────────────────────────
: "${CONDA_ENV:=wtf}"                          # env name or prefix path
load_conda() {
  # If conda comes from a module, add e.g. `module load miniconda` here.
  eval "$(conda shell.bash hook)"
}
