#!/bin/bash
# Submit jobs to LSF. Run on a login node.
#   ./submit.sh smoke                                 check the setup (do this first)
#   ./submit.sh all                                   everything: smoke, then 3 ImageNet seeds + T2I, with evals
#   ./submit.sh imagenet <name> "<seeds>" [key=value ...]
#   ./submit.sh t2i      <name> "<seeds>" [key=value ...]
#   ./submit.sh eval <imagenet|t2i> <name> "<seeds>"  evaluation only
#   ./submit.sh table                                 print results so far
# Environment: DRY_RUN=1 prints the bsub commands, RESUME=1 continues an interrupted run,
#              AFTER=<job id> waits for that job to succeed, WTF_DIR=<path> runs another checkout.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $((40 % NGPUS)) = 0 ] && [ "$NGPUS" -ge 2 ] || die "NGPUS must be 2, 4, 5, 8, ... (divide 40), got $NGPUS"

# Prints the job id on stdout, everything else on stderr.
submit() {  # <job name> <gpus> <wall> <dependency job id or ""> <script> [args...]
  local name=$1 gpus=$2 wall=$3 dep=$4 script=$5 cores extra out; shift 5
  if [ "$gpus" = 1 ]; then cores=$EVAL_CORES extra=$EVAL_EXTRA; else cores=$TRAIN_CORES extra=$TRAIN_EXTRA; fi
  local opts=(-J "$name" -q "$QUEUE" -n "$cores" -W "$wall" -R "span[hosts=1]" -gpu "${GPU_REQ//%N/$gpus}"
              -o "$WORK_DIR/logs/$name.%J.log")
  [ -z "$PROJECT" ] || opts+=(-P "$PROJECT")
  [ -z "$dep" ] || opts+=(-w "done($dep)")
  set -f; opts+=($extra); set +f
  local cmd=(env "WTF_DIR=$WTF_DIR" "WORK_DIR=$WORK_DIR" "QUEUE=$QUEUE" "NGPUS=$NGPUS" "CONDA_ENV=$CONDA_ENV"
             "RESUME=${RESUME:-0}" bash "$JOBS_DIR/$script" "$@")
  if [ "${DRY_RUN:-0}" = 1 ]; then
    { printf '%q ' bsub "${opts[@]}" "${cmd[@]}"; echo; } >&2
    echo "DRY_$name"; return
  fi
  mkdir -p "$WORK_DIR/logs"
  out=$(bsub "${opts[@]}" "${cmd[@]}") || die "bsub failed for $name"
  echo "$name: $out" >&2
  [[ "$out" =~ \<([0-9]+)\> ]] || die "cannot read a job id from: $out"
  echo "${BASH_REMATCH[1]}"
}

train_and_eval() {  # <bench> <name> <seeds> <dependency> [key=value ...]
  local bench=$1 name=$2 seeds=$3 dep=$4 wall s id; shift 4
  if [ "$bench" = imagenet ]; then wall=$WALL_IMAGENET; else wall=$WALL_T2I; fi
  for s in $seeds; do
    id=$(submit "${name}_s$s" "$NGPUS" "$wall" "$dep" job_train.sh "$bench" "$name" "$s" "$@")
    submit "eval_${name}_s$s" 1 "$WALL_EVAL" "$id" job_eval.sh "$bench" "$name" "$s" >/dev/null
  done
}

check_args() {  # <name> <seeds> [key=value ...]
  [[ "$1" =~ ^[A-Za-z0-9_.-]+$ ]] || die "bad run name '$1'"
  [[ "$2" =~ ^[0-9]+(\ [0-9]+)*$ ]] || die "seeds must look like \"0 1 2\", got '$2'"
  shift 2
  local kv; for kv in "$@"; do
    [[ "$kv" =~ ^[a-z_]+\.[a-z0-9_]+=[A-Za-z0-9_.+/-]+$ ]] || die "override must look like group.key=value, got '$kv'"
  done
}

case "${1:-}" in
  smoke) submit smoke "$NGPUS" "$WALL_SMOKE" "${AFTER:-}" job_smoke.sh >/dev/null ;;
  all)
    id=$(submit smoke "$NGPUS" "$WALL_SMOKE" "${AFTER:-}" job_smoke.sh)
    train_and_eval imagenet wtf_imagenet "0 1 2" "$id"
    train_and_eval t2i wtf_t2i "3" "$id" ;;
  imagenet|t2i)
    [ $# -ge 3 ] || die "usage: $0 $1 <name> \"<seeds>\" [key=value ...]"
    bench=$1; shift; check_args "$@"
    name=$1 seeds=$2; shift 2
    train_and_eval "$bench" "$name" "$seeds" "${AFTER:-}" "$@" ;;
  eval)
    [ $# = 4 ] && [[ "$2" = imagenet || "$2" = t2i ]] || die "usage: $0 eval <imagenet|t2i> <name> \"<seeds>\""
    check_args "$3" "$4"
    for s in $4; do submit "eval_$3_s$s" 1 "$WALL_EVAL" "${AFTER:-}" job_eval.sh "$2" "$3" "$s" >/dev/null; done ;;
  table) python3 "$JOBS_DIR/results.py" table "$WORK_DIR/eval_runs" ;;
  *) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
