#!/bin/bash
# Usage: job_train.sh <imagenet|t2i> <name> <seed> [config key=value ...]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bench=$1 name=$2 seed=$3; shift 3
sets=(); for kv in "$@"; do sets+=(--set "$kv"); done
job_init "$NGPUS"
run=exps/${name}_s$seed

if [ "$bench" = imagenet ]; then
  stage_vae
  train "$WTF_DIR/imagenet/configs/wtf_imagenet.yaml" "$run" 12500 --gpus "$NGPUS" \
    --set optim.master_port=$PORT --set optim.seed=$seed --set optim.exp_name=${name}_s$seed ${sets[@]+"${sets[@]}"}
else
  # cost_at_tau=false is what the paper's numbers used; the shipped config says true.
  # batch_size is per GPU, so grad_accum keeps the global batch at 2 x 40 = 80.
  train "$WTF_DIR/t2i/configs/wtf_t2i.yaml" "$run" 1460 --gpus "$NGPUS" \
    --set optim.master_port=$PORT --set optim.seed=$seed --set optim.out_dir=$run \
    --set optim.grad_accum=$((40 / NGPUS)) --set estimator.cost_at_tau=false ${sets[@]+"${sets[@]}"}
fi
echo "TRAINING DONE: $run"
