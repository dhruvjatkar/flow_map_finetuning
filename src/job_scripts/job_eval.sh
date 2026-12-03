#!/bin/bash
# Evaluate the final checkpoint of a run at every reported NFE, on 1 GPU.
# Usage: job_eval.sh <imagenet|t2i> <name> <seed>
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bench=$1 run=$2_s$3
job_init 1
if [ "$bench" = imagenet ]; then
  for n in 1 250; do
    python "$WTF_DIR/eval.py" "$WTF_DIR/imagenet/configs/wtf_imagenet.yaml" --nfe $n \
      --ckpt "exps/$run/checkpoints/0012500.pt" --output-dir "eval_runs/$run/nfe$n"
  done
else
  for n in 1 4 8 50; do   # 1 GPU is part of the protocol: the noise depends on the GPU rank
    python "$WTF_DIR/eval.py" "$WTF_DIR/t2i/configs/wtf_t2i.yaml" --nfe $n --gpus 1 \
      --ckpt "exps/$run/checkpoints/0001460.pt" --output-dir "eval_runs/$run/nfe$n"
  done
fi
echo "EVALUATION DONE: $run"
