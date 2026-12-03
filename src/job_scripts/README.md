# LSF jobs for WTF

| file | purpose |
|---|---|
| `config.sh` | **edit this**: queue, GPU request, paths, conda |
| `setup.sh` | one-time install and download, on a node with internet |
| `submit.sh` | submits everything below (`./submit.sh` prints usage) |
| `job_smoke.sh` | checks metrics on the released checkpoints, then trains a few steps |
| `job_train.sh`, `job_eval.sh` | one training run; its evaluation at every reported NFE |
| `results.py`, `prefetch.py`, `common.sh` | results table, model downloads, shared code |

## Reproduce the paper

```bash
vi config.sh                  # QUEUE, WORK_DIR, GPU_REQ at least
export HF_TOKEN=...           # after accepting the google/gemma-3-1b-it licence
./setup.sh
./submit.sh smoke             # read the log in $WORK_DIR/logs; must end with SMOKE TEST PASSED
./submit.sh imagenet wtf_imagenet "0 1 2"
./submit.sh t2i wtf_t2i "3"
./submit.sh table
```

`./submit.sh all` chains the same jobs, with training held until the smoke test succeeds.

## Run a variant

```bash
./submit.sh imagenet lam20 "0 1 2" objective.target_control_fraction=20     # config change
WTF_DIR=/path/to/WTF_variant ./submit.sh imagenet variant "0 1 2"           # code change, separate checkout
```

Jobs read the code when they **start**, not when they are submitted, so do not edit a checkout that has
queued jobs. Each run stores its commit and uncommitted changes to tracked files in `code_<job>.diff`.

## Notes

- **Interrupted run:** `RESUME=1 ./submit.sh <same arguments>`. It continues from the newest intact checkpoint
  (every 2,500 steps on ImageNet, every 10 on text-to-image) but is not bit-identical to an uninterrupted run.
  Resumed runs are marked by `resumed.txt`.
- **Failed training:** its evaluation job stays pending forever. Remove it with `bkill`.
- **Text-to-image** trains with `cost_at_tau=false`, as the paper's numbers did, not the shipped `true`.
- **Fewer GPUs:** `NGPUS=4` keeps the global batch size the same. Raise `WALL_*` accordingly.
- **Fixed lengths:** evaluation expects step 12,500 (ImageNet) and 1,460 (text-to-image).
- **Home directory:** ImageReward (about 2 GB) always caches in `~/.cache/ImageReward`.
