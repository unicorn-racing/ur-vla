"""Does the text change the action? Same picture, instruction and speed; only the written plan is replaced.

python -m ur_vla_sim.check_influence --data data/val.npz
"""

import argparse
import json
import re

import numpy as np
import torch

from ur_vla.model import VLA

from .dataset import Frames
from .drivers import DEFAULT_MODEL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/val.npz")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("-n", type=int, default=256)
    a = ap.parse_args()
    frames = Frames([a.data])
    model = VLA.load(a.model, torch.bfloat16).for_inference()
    rows = np.random.default_rng(0).choice(len(frames), a.n, replace=False)
    s = [frames.sample(r) for r in rows]
    own = [x.own_speed for x in s]

    def act(mode, texts=None):
        out = [], [], []
        for k in range(0, a.n, 32):
            q = slice(k, k + 32)
            r = model.generate(frames.images(rows[q]), [x.instruction for x in s[q]], own[q], mode, texts[q] if texts else None)
            for o, x in zip(out, (r[0], r[1].cpu().numpy(), r[2].cpu().numpy())):
                o.append(x)
        return sum(out[0], []), np.concatenate(out[1]), np.concatenate(out[2])

    text, w, v = act("think")
    seen = [" ".join(re.split(r"(?<=\.) (?=[A-Z])", t)[:3]) for t in text]  # road, position and car stay; the plan is replaced
    label_w, label_v = np.stack([x.waypoints for x in s]), np.array([x.speed for x in s])
    r = {
        "own text": dict(waypoint_error_m=float(np.linalg.norm(w - label_w, axis=-1).mean()), speed_error=float(np.abs(v - label_v).mean()))
    }
    _, w0, v0 = act("none")
    r["no text"] = dict(
        waypoint_error_m=float(np.linalg.norm(w0 - label_w, axis=-1).mean()), speed_error=float(np.abs(v0 - label_v).mean())
    )
    _, _, x = act("forced", [t + " So I stop." for t in seen])
    r["told to stop"] = dict(share_that_stops=float((x < 0.2).mean()))
    for speed in (0.5, 1.5):
        plan = [f" So I {'speed up to' if speed > o else 'slow down to'} {speed} m/s and go straight." for o in own]
        _, _, x = act("forced", [t + p for t, p in zip(seen, plan)])
        r[f"told {speed} m/s"] = dict(mean_speed=float(x.mean()), std=float(x.std()))
    end = {}
    for side in ("left", "right"):
        plan = [f" So I move to the {side} side: I hold {o:.1f} m/s and steer gently {side}." for o in own]
        end[side] = act("forced", [t + p for t, p in zip(seen, plan)])[1][:, -1, 1]
    r["told left or right"] = dict(distance_between_ends_m=float((end["left"] - end["right"]).mean()))
    print(json.dumps({k: {q: round(x, 3) for q, x in d.items()} for k, d in r.items()}, indent=1))


if __name__ == "__main__":
    main()
