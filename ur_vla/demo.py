"""Ask the model about one picture or a folder of pictures. No simulator, no car.

python -m ur_vla.demo examples/*.png --instruction "Go fast. Overtake slower cars." --speed 1.2 --out out/
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import center_crop_resize
from .draw import draw_panel
from .interface import load_policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="jeongsang-ryu/ur-vla-500m", help="model id, folder, or http://host:port of a server")
    ap.add_argument("--instruction", default="Go fast. Overtake slower cars.")
    ap.add_argument("--speed", type=float, default=1.0, help="own speed told to the model [m/s]")
    ap.add_argument("--out", help="folder for annotated pictures")
    a = ap.parse_args()
    policy = load_policy(a.model)
    for f in a.images:
        image = np.asarray(Image.open(f).convert("RGB"))
        if image.shape != (320, 512, 3):
            image = center_crop_resize(image)
        plan = policy.act(image, a.instruction, a.speed)
        print(f"\n{f}  ({plan.latency * 1e3:.0f} ms)\n  {plan.text}")
        end = plan.waypoints[-1]
        print(f"  target speed {plan.speed:.2f} m/s, last waypoint {end[0]:.2f} m ahead, {end[1]:+.2f} m left")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            Image.fromarray(draw_panel(image, plan, a.instruction, f"own speed {a.speed} m/s")).save(Path(a.out) / (Path(f).stem + ".png"))


if __name__ == "__main__":
    main()
