"""Load every model that training and evaluation use, on CPU, so that all of them end up in the caches.

setup.sh runs this twice: once online to download, once offline to prove that compute nodes without
internet will find everything. It goes through the repository's own loaders where it can.
"""
import gc
import os
import sys

wtf = sys.argv[1]
sys.path.insert(0, os.path.join(wtf, "t2i", "src"))

import torch
from huggingface_hub import snapshot_download


def step(name, fn):
    print(f"[prefetch] {name}", flush=True)
    fn()
    gc.collect()


def image_reward():
    # Same compatibility patch as the repository: these helpers moved inside transformers.
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu
    for n in dir(pu):
        if not n.startswith("_") and not hasattr(mu, n):
            setattr(mu, n, getattr(pu, n))
    import ImageReward
    ImageReward.load("ImageReward-v1.0", device="cpu")


def diversity():
    from lib.metrics import DiversityComputer
    d = DiversityComputer(device=torch.device("cpu"))
    d._ensure_clip()
    d._ensure_dreamsim()


def main():
    from diffusers.models import AutoencoderKL
    from imscore.hps.model import HPSv2
    from lib.reward_func.rewards import hpscore, pickscore

    step("Gemma-3-1B-it (gated)", lambda: snapshot_download("google/gemma-3-1b-it"))
    step("DC-AE", lambda: snapshot_download("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers"))
    step("SD-VAE ema (ImageNet evaluation)", lambda: AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema"))
    step("SD-VAE mse (ImageNet training)", lambda: AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse", cache_dir=os.environ["VAE_STAGE"]))
    step("HPSv2.1 (ImageNet training)", lambda: HPSv2.from_pretrained("RE-N-Y/hpsv21"))
    step("HPSv2.1 (evaluation, T2I training)", lambda: hpscore(device=torch.device("cpu")))
    step("PickScore", lambda: pickscore(device=torch.device("cpu")))
    step("ImageReward", image_reward)
    step("CLIP and DreamSim", diversity)
    print("[prefetch] all models load", flush=True)


if __name__ == "__main__":
    main()
