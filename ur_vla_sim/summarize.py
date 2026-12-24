"""One table from many evaluation logs.

python -m ur_vla_sim.summarize runs/
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SHOW = ("runs", "ok", "wall_hits", "car_hits", "cars_that_passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    a = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(Path(a.folder).glob("*.npz")):
        with np.load(f) as z:
            s = json.loads(str(z["summary"]))
        time = "measured" if s["measured"] else f"{s['period']:.2f}+{s['delay']:.2f}"
        what = s["driver"] + (f" ({s['text']})" if s["text"] else "")
        groups[what, time, s["instruction"], s["scenario"]].append(s)
    print(
        f"{'driver':14} {'period+delay':12} {'scenario':8} {'ok/runs':>8} {'wall':>4} {'car':>4} {'passed':>6} {'m/s':>5} {'left +':>6}  instruction"
    )
    for (what, time, words, scenario), g in sorted(groups.items()):
        t = {k: sum(s[k] for s in g) for k in SHOW}
        v, lat = np.mean([s["mean_speed"] for s in g]), np.mean([s["mean_lateral"] for s in g])
        passed = t["cars_that_passed"] if scenario in ("pass", "duo") else "-"
        print(
            f"{what:14} {time:12} {scenario:8} {t['ok']:>4}/{t['runs']:<3} {t['wall_hits']:>4} {t['car_hits']:>4} {passed:>6} {v:5.2f} {lat:+6.2f}  {words}"
        )


if __name__ == "__main__":
    main()
