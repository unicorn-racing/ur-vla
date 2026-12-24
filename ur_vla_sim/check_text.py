"""Is the written reasoning true? Compares the model's sentences with the simulator.

python -m ur_vla_sim.check_text runs/vla_*.npz
"""

import argparse
import json
import re
from collections import Counter

import numpy as np

from . import reasoning
from .env import NO_CAR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    c, gap_error = Counter(), []
    for f in a.logs:
        with np.load(f) as z:
            log = {k: z[k] for k in z.files}
        for i, w in zip(*np.nonzero(log["alive"] & (log["text"] != ""))):
            text = str(log["text"][i, w])
            fact = {k[5:]: float(log[k][i, w]) for k in log if k.startswith("fact_") and log[k].ndim == 2}
            part = re.split(r"(?<=\.) (?=[A-Z])", text) + ["", ""]
            c["n"] += 1
            c["position"] += part[1] == reasoning.position(fact)
            true, said = (re.search("left|right", x) for x in (reasoning.road(fact), part[0]))
            if true:
                c["bends"] += 1
                c["bend side"] += bool(said) and said[0] == true[0]
            there, told = reasoning.sees_car(fact), "red car" in text
            c["seen" if there and told else "missed" if there else "invented" if told else "none"] += 1
            m = re.search(r"([\d.]+) m ahead", text)
            if there and m and 0.05 < fact["gap"] < NO_CAR:
                gap_error.append(abs(float(m[1]) - fact["gap"]))
            m = re.search(r"(?:to|hold) (\d+\.\d) m/s", text)
            if m or "I stop" in text:
                c["speeds"] += 1
                c["speed"] += abs((0.0 if "I stop" in text else float(m[1])) - float(log["speed"][i, w])) < 0.15

    def share(x, *of):
        total = sum(c[q] for q in of)
        return round(c[x] / total, 3) if total else None

    print(json.dumps({
        "texts": c["n"],
        "side of the bend is right": share("bend side", "bends"),
        "own position sentence is right": share("position", "n"),
        "car in view is mentioned": share("seen", "seen", "missed"),
        "mentioned car exists": share("seen", "seen", "invented"),
        "distance error, median [m]": round(float(np.median(gap_error)), 3) if gap_error else None,
        "speed in the text = speed of the action": share("speed", "speeds"),
    }, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
