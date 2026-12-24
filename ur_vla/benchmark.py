"""How long does one decision take on this computer?

python -m ur_vla.benchmark examples/*.png
"""

import argparse
import time

import numpy as np
import torch
from PIL import Image

from .language import INSTRUCTIONS
from .policy import DEFAULT_MODEL, Policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("-n", type=int, default=30)
    a = ap.parse_args()
    images = [np.asarray(Image.open(f).convert("RGB")) for f in a.images]
    t0 = time.time()
    policy = Policy(a.model, a.device, compile=False if a.no_compile else None)
    name = torch.cuda.get_device_name() if policy.device.type == "cuda" else "CPU"
    print(f"{name}, {policy.model.action_query.dtype}, compiled: {policy.generate.compiled}, ready after {time.time() - t0:.0f} s")
    for think in (True, False):
        policy.think = think
        ms = [policy.act(images[k % len(images)], INSTRUCTIONS[k % len(INSTRUCTIONS)], 1.0).latency * 1e3 for k in range(a.n + 2)][2:]
        what = "with reasoning text" if think else "without text"
        print(f"{what:20s} median {np.median(ms):6.0f} ms   p90 {np.percentile(ms, 90):6.0f} ms   ({1e3 / np.median(ms):.1f} Hz)")
    if policy.device.type == "cuda":
        print(f"GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
