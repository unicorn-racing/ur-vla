"""Collect labelled camera frames with the expert.

    python -m ur_vla_sim.collect data/part1.npz --tracks r00,r01,r02 --cars 48 --steps 60 --seed 1

Every pair: the even car is the rear car, the odd car a leader with a random speed cap, stops and lane. Cars are disturbed so
that the data also shows recoveries. --wrong-speed 0.5: half of the time a rear car drives at a random wrong speed while the
label stays the expert's speed; without it the model learns to copy its own speed. Labels always come from the expert.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.io import encode_jpeg

from ur_vla.language import INTERACTIONS, SPEEDS
from ur_vla.tracker import Tracker

from .env import CAR_LENGTH, CONTROL_DT, PairEnv
from .expert import Expert
from .reasoning import LANE

PERIOD = 4  # control steps per decision (0.2 s)
LABELS = ("waypoints", "lane_waypoints", "speed", "target", "lateral", "heading", "k_now", "k_ahead", "gap", "other_lateral", "bearing")


class Episodes:
    def __init__(self, env, rng, pair_share):
        self.env, self.rng, self.pair_share = env, rng, pair_share
        n = env.n
        self.task = np.zeros(n, int)
        self.cap = np.full(n, 9.0)
        self.next_change = np.zeros(n)

    def start(self, pairs):
        r, e = self.rng, self.env
        ids, station, lateral, heading = [], [], [], []
        for p in pairs:
            rear, gap, both = r.uniform(0, e.length), CAR_LENGTH + r.uniform(0.4, 3.5), int(r.random() < self.pair_share)
            for w, s in ((2 * p, rear), (2 * p + 1, rear + gap)):
                inter = r.choice(4, p=[0.5, 0.26, 0.12, 0.12] if w % 2 == 0 else [0.1, 0.2, 0.35, 0.35])
                self.task[w] = len(INTERACTIONS) * r.integers(len(SPEEDS)) + inter
                lane = [r.choice([-1, 0, 1]) * LANE, 0, LANE, -LANE][inter]
                ids.append(w)
                station.append(s)
                lateral.append(np.clip(lane + r.normal(0, 0.18), -0.5, 0.5))
                heading.append(np.clip(r.normal(0, 0.18), -0.45, 0.45))
                e.visible[w], self.cap[w], self.next_change[w] = both, 9.0, 0
        return e.place(np.array(station), np.array(lateral), np.array(heading), ids)

    def update_leaders(self, t):
        r, there = self.rng, self.env.visible.cpu().numpy()
        for w in range(1, self.env.n, 2):
            if there[w] and t >= self.next_change[w]:
                stop = r.random() < 0.3
                self.cap[w] = 0.0 if stop else r.uniform(0.3, 1.4)
                self.next_change[w] = t + (r.uniform(1, 3) if stop else r.uniform(2, 6))


def collect(track, cars, steps, rng, pair_share, wrong_speed, out, track_id):
    env = PairEnv(track, cars)
    expert, tracker, ep, n = Expert(env), Tracker(cars), Episodes(env, rng, pair_share), cars
    wrong, disturb, until, failed = np.full(n, -1.0), np.zeros(n), np.zeros(n), 0

    def array(x):
        return x.float().cpu().numpy()

    obs = ep.start(range(n // 2))
    for k in range(steps):
        t = k * PERIOD * CONTROL_DT
        pair = env.pair_truth(obs.truth)
        bad = np.unique(np.nonzero(((obs.truth["done"] > 0) | pair["hit"]).cpu().numpy())[0] // 2)
        if len(bad):
            failed += len(bad)
            obs = ep.start(bad)
            pair = env.pair_truth(obs.truth)
        ep.update_leaders(t)
        label = expert(obs.truth, pair, ep.task)
        speed = array(obs.wheel_speed)
        jpgs = encode_jpeg(list(obs.image.permute(0, 3, 1, 2)), quality=88)
        out["jpg"] += [np.asarray(j.cpu()) for j in jpgs]
        out["own_speed"].append(np.maximum(0, speed * rng.normal(1, 0.02, n) + rng.normal(0, 0.02, n)).astype(np.float32))
        out["task"].append(ep.task.copy())
        out["track"].append(np.full(n, track_id))
        for q in LABELS:
            out[q].append(array(label[q]))
        drive = np.minimum(out["speed"][-1], ep.cap)
        drive = np.where(wrong >= 0, wrong, drive) if wrong_speed else drive
        tracker.set_plan(out["waypoints"][-1], drive)
        new = until <= t
        rear = np.arange(n) % 2 == 0
        wrong = np.where(new & rear, np.where(rng.random(n) < wrong_speed, rng.uniform(0, 2.2, n), -1.0), wrong)
        disturb = np.where(new, np.where(rng.random(n) < 0.5, 0, rng.normal(0, 0.16, n)), disturb)
        until = np.where(new, t + rng.uniform(0.4, 1.2, n), until)
        for j in range(PERIOD):
            steer, target = tracker.command(array(obs.wheel_speed))
            limit = tracker.geometry.max_steer
            obs = env.step(np.clip(steer + disturb, -limit, limit), target, look=j == PERIOD - 1)
            tracker.move(array(obs.wheel_speed), array(obs.yaw_rate), CONTROL_DT)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--tracks", required=True, help="e.g. r00,r01")
    ap.add_argument("--cars", type=int, default=48)
    ap.add_argument("--steps", type=int, default=60, help="decisions of 0.2 s per track")
    ap.add_argument("--pairs", type=float, default=0.65, help="share of pairs that see each other")
    ap.add_argument("--wrong-speed", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng, t0 = np.random.default_rng(a.seed), time.time()
    out = {q: [] for q in ("jpg", "own_speed", "task", "track", *LABELS)}
    for i, track in enumerate(a.tracks.split(",")):
        failed = collect(track, a.cars, a.steps, rng, a.pairs, a.wrong_speed, out, i)
        print(f"{track}: {len(out['jpg'])} frames so far, {failed} pairs restarted, {time.time() - t0:.0f} s", flush=True)
        torch.cuda.empty_cache()
    jpg = out.pop("jpg")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, jpg=np.concatenate(jpg), jpg_start=np.r_[0, np.cumsum([len(j) for j in jpg])],
             **{q: np.concatenate(v) for q, v in out.items()})  # fmt: skip
    print("saved", a.out)


if __name__ == "__main__":
    main()
