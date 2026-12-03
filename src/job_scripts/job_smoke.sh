#!/bin/bash
# Check the metrics against the released checkpoints, then run a few training steps of each benchmark.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
job_init "$NGPUS"
id=${LSB_JOBID:-local}
out=eval_runs/smoke_$id
IN=$WTF_DIR/imagenet/configs/wtf_imagenet.yaml
T2I=$WTF_DIR/t2i/configs/wtf_t2i.yaml

echo "=== 1/4 ImageNet metrics"
python "$WTF_DIR/eval.py" "$IN" --nfe 1 \
  --ckpt "$ASSETS_DIR/released/wtf_imagenet_seed0_step12500.pt" --output-dir "$out/imagenet"
python "$JOBS_DIR/results.py" check imagenet "$out/imagenet/pc.json"

echo "=== 2/4 text-to-image metrics"
python "$WTF_DIR/eval.py" "$T2I" --nfe 4 --gpus 1 \
  --ckpt "$ASSETS_DIR/released/wtf_t2i_step1460.pt" --output-dir "$out/t2i"
python "$JOBS_DIR/results.py" check t2i "$out/t2i/eval_results_nfe4.json"

echo "=== 3/4 ImageNet training, 20 steps"
stage_vae
time train "$IN" "exps/smoke_in_$id" 20 --gpus "$NGPUS" --set optim.master_port=$PORT \
  --set optim.exp_name=smoke_in_$id --set optim.max_train_steps=20 --set optim.checkpointing_steps=20

echo "=== 4/4 text-to-image training, 10 steps"
time train "$T2I" "exps/smoke_t2i_$id" 10 --gpus "$NGPUS" --set optim.master_port=$PORT \
  --set optim.grad_accum=$((40 / NGPUS)) --set estimator.cost_at_tau=false \
  --set optim.out_dir=exps/smoke_t2i_$id --set optim.num_iters=10

rm -rf "exps/smoke_in_$id" "exps/smoke_t2i_$id"
echo "SMOKE TEST PASSED"
