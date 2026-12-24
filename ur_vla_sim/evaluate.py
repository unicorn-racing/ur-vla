"""Closed-loop evaluation on one track.

    python -m ur_vla_sim.evaluate --track bean --scenario pass --driver vla --out runs/v1_pass_bean.npz

Scenarios (n runs each, random starts):
    solo     one lap
    follow   told to stay behind; a scripted leader changes speed (0.3-1.2 m/s) and stops
    pass     told to overtake; a scripted leader drives slowly (0.3-0.7 m/s) on one side
    duo      both cars are the policy: the rear car is told "fast, overtake", the front car "safe, keep right"

A run fails when a corner of the car goes over the edge of the duct (0.8 m from the centre line) or the two footprints overlap.
The truth is used for scoring and for the scripted cars, never by the policy. No safety filter.

Time: by default the simulator waits for the model. --period and --delay set how often it decides and how late the plan
arrives, in simulated seconds; --measured uses the real computing time of this computer for both.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ur_vla.language import instruction, task_id
from ur_vla.tracker import LOOKAHEAD, Lookahead, Tracker

from . import drivers
from .env import CAR_LENGTH, CAR_WIDTH, CONTROL_DT, NO_CAR, PairEnv
from .expert import Expert

SCENARIOS = ("solo", "follow", "pass", "duo")
EGO_TASK = dict(solo=("normal", "stay"), follow=("normal", "stay"), duo=("fast", "pass"))
EGO_TASK["pass"] = ("fast", "pass")
FACTS = ("k_now", "k_ahead", "lateral", "heading", "gap", "other_lateral", "bearing", "speed", "waypoints")
EDGE = 0.8  # [m] from the centre line to the duct


class ScriptedLeader:
    """Lane and top speed of the cars that are not driven by the policy."""

    def __init__(self, scenario, n, rng):
        self.scenario, self.rng = scenario, rng
        self.cap = np.full(n, 9.0)
        self.next_change = np.zeros(n)

    def tasks(self, task):
        r, m = self.rng, len(task) // 2
        if self.scenario == "duo":
            task[1::2] = task_id("safe", "right")
        elif self.scenario == "follow":
            task[1::2] = [task_id("normal", x) for x in r.choice(["stay", "left", "right"], m)]
        elif self.scenario == "pass":
            task[1::2] = [task_id("normal", x) for x in r.choice(["left", "right"], m)]
            self.cap[1::2] = r.uniform(0.3, 0.7, m)
        return task

    def update(self, t):
        if self.scenario != "follow":
            return
        r = self.rng
        for w in range(1, len(self.cap), 2):
            if t >= self.next_change[w]:
                stop = r.random() < 0.3
                self.cap[w] = 0 if stop else r.uniform(0.3, 1.2)
                self.next_change[w] = t + (r.uniform(1.5, 3) if stop else r.uniform(3, 7))


def run(track, scenario, driver, runs=16, seconds=0, period=0.2, delay=0.0, measured=False, speed=None, interaction=None,
        unseen_words=False, seed=0, record_graph=True, lookahead=LOOKAHEAD):  # fmt: skip
    """driver: None (expert) or an object from drivers.py. -> summary dict, log arrays"""
    rng = np.random.default_rng(1000 + seed)
    solo = scenario == "solo"
    n = runs if solo else 2 * runs
    env = PairEnv(track, n, pairs=not solo, render=driver is not None, record_graph=record_graph)
    expert = Expert(env)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=env.device)

    def array(x):
        return x.float().cpu().numpy()

    if solo:
        start = (np.arange(n) + rng.random(n)) * env.length / n
    else:
        rear = (np.arange(runs) + rng.random(runs)) * env.length / runs
        start = np.stack([rear, rear + CAR_LENGTH + rng.uniform(0.8, 2.5, runs)], 1).ravel()
    obs = env.place(start, rng.uniform(-0.25, 0.25, n), rng.uniform(-0.15, 0.15, n))
    seconds = seconds or (env.length / 0.9 if solo else 60.0)
    ticks = int(seconds / CONTROL_DT + 1e-9)
    s, i = EGO_TASK[scenario]
    leader = ScriptedLeader(scenario, n, rng)
    task = leader.tasks(np.full(n, task_id(speed or s, interaction or i)))
    words = [instruction(t, unseen=unseen_words) for t in task]
    by_policy = np.ones(n, bool)
    if scenario in ("follow", "pass"):
        by_policy[1::2] = False
    every, late = int(round(period / CONTROL_DT)), int(round(delay / CONTROL_DT))

    tracker = Tracker(n, lookahead=lookahead)
    alive, why, end = np.ones(n, bool), np.array([""] * n, object), np.full(n, ticks * CONTROL_DT)
    driven, worst = np.zeros(n), np.zeros(n)
    order, passed = np.zeros(n, int), np.zeros(n, int)
    plans, log, latencies, next_decision = [], [], [], 0

    for k in range(ticks):
        t, truth = k * CONTROL_DT, obs.truth
        pair = env.pair_truth(truth)
        # ---- score
        label = expert(truth, pair, task)
        c, s = label["heading"].cos().abs(), label["heading"].sin().abs()
        corner = truth["lateral"].abs() + CAR_WIDTH / 2 * c + CAR_LENGTH / 2 * s
        off, hit = ((corner > EDGE) | (truth["done"] > 0)).cpu().numpy(), pair["hit"].cpu().numpy()
        now, gap = array(truth["driven"]), array(pair["gap"])
        worst = np.where(alive, np.maximum(worst, array(truth["lateral"].abs())), worst)
        lap = solo & (now >= env.length)
        for w in np.nonzero(alive & (off | hit | lap))[0]:
            alive[w], end[w] = False, t
            why[w] = "lap" if lap[w] and not off[w] else "car" if hit[w] else "wall"
        driven = np.where(alive, now, driven)
        new = np.where((gap > CAR_LENGTH) & (gap < NO_CAR - 9), 1, np.where(gap < -CAR_LENGTH, -1, order))
        passed += alive & (order == 1) & (new == -1) & (np.abs(gap) < 4)
        order = new
        if not solo:  # a pair ends together
            for a in range(0, n, 2):
                if alive[a] != alive[a + 1]:
                    w = a if alive[a] else a + 1
                    alive[w], why[w], end[w] = False, "partner", t
        if not alive.any():
            break
        # ---- decide
        if k >= next_decision:
            told = np.maximum(0, array(obs.wheel_speed * tensor(rng.normal(1, 0.02, n))))  # wheel speed with 2 % noise
            leader.update(t)
            waypoints = array(label["waypoints"])
            v = np.minimum(array(label["speed"]), leader.cap)
            text = [""] * n
            lag = late
            next_decision = k + every
            if driver is not None:
                ids = np.nonzero(by_policy & alive)[0]
                out = driver(obs.image[torch.as_tensor(ids, device=env.device)], task[ids], [words[w] for w in ids], told[ids].tolist())
                for w, x in zip(ids, out[0]):
                    text[w] = x
                waypoints[ids], v[ids] = out[1], np.clip(out[2], 0, 2.2)
                if measured:
                    latencies.append(driver.latency)
                    lag = max(1, int(np.ceil(driver.latency / CONTROL_DT)))
                    next_decision = k + lag
            plans.append((k + lag, waypoints, v, tracker.pose.copy()))
            facts = {"fact_" + q: array(label[q]) for q in FACTS}
            log.append(dict(t=t, pose=array(env.qpos[:, :7]), alive=alive.copy(), waypoints=waypoints, speed=v, own_speed=array(obs.wheel_speed),
                            text=np.array(text), **facts))  # fmt: skip
        while plans and plans[0][0] <= k:
            _, waypoints, v, pose = plans.pop(0)
            tracker.set_plan(waypoints, v, pose)
        # ---- act
        steer, target = tracker.command(array(obs.wheel_speed))
        obs = env.step(steer, target * alive, look=driver is not None and k + 1 >= next_decision)
        tracker.move(array(obs.wheel_speed), array(obs.yaw_rate), CONTROL_DT)

    ego = slice(None) if solo else slice(0, None, 2)
    result = [w or "time" for w in why[ego]]
    summary = dict(
        track=track, scenario=scenario, instruction=words[0], runs=len(result), seed=seed,
        ok=sum(w == ("lap" if solo else "time") for w in result),
        wall_hits=int(sum(w == "wall" for w in why)), car_hits=int(sum(w == "car" for w in result)),
        cars_that_passed=int((passed[ego] > 0).sum()), mean_speed=round(float((driven[ego] / end[ego]).mean()), 2),
        mean_lateral=round(float(np.mean(np.concatenate([x["fact_lateral"][ego][x["alive"][ego]] for x in log]))), 3),
        worst_lateral=round(float(worst[ego].max()), 2), metres=round(float(driven[ego].sum()), 1),
        period=period, delay=delay, measured=measured,
    )  # fmt: skip
    if latencies:
        summary["latency_ms"] = [round(float(q) * 1e3) for q in np.percentile(latencies, (50, 90, 100))]
    arrays = {q: np.stack([x[q] for x in log]) for q in log[0]}
    return summary, dict(arrays, why=why.astype(str), task=task, instructions=np.array(words))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="bean")
    ap.add_argument("--scenario", choices=SCENARIOS, default="solo")
    ap.add_argument("--driver", choices=("vla", "cnn", "expert"), default="vla")
    ap.add_argument("--model", default=drivers.DEFAULT_MODEL, help="model id or folder")
    ap.add_argument("--text", choices=("think", "none", "swapped"), default="think")
    ap.add_argument("--runs", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=0, help="default: one slow lap for solo, 60 s otherwise")
    ap.add_argument("--period", type=float, default=0.25)
    ap.add_argument("--delay", type=float, default=0.25)
    ap.add_argument("--lookahead", type=float, nargs=4, metavar=("BASE", "PER_SPEED", "SHORTEST", "LONGEST"), help="pure pursuit [m]")
    ap.add_argument("--measured", action="store_true", help="use the computing time of this computer (at most 4 runs)")
    ap.add_argument("--speed", choices=("fast", "normal", "safe"))
    ap.add_argument("--interaction", choices=("pass", "stay", "left", "right"))
    ap.add_argument("--unseen-words", action="store_true", help="instructions worded differently from the training data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-graph", action="store_true", help="if the GPU driver cannot capture Warp graphs")
    ap.add_argument("--out", help="log for summarize, check_text and video (.npz)")
    a = ap.parse_args()
    if a.measured and (a.driver != "vla" or a.runs > 4):
        ap.error("--measured needs --driver vla and --runs 4 or less")
    driver = drivers.make(a.driver, a.model, a.text, a.measured)
    summary, log = run(a.track, a.scenario, driver, a.runs, a.seconds, a.period, a.delay, a.measured, a.speed, a.interaction,
                       a.unseen_words, a.seed, not a.no_graph, Lookahead(*a.lookahead) if a.lookahead else LOOKAHEAD)  # fmt: skip
    summary.update(driver=a.driver, text=a.text if a.driver == "vla" else "")
    print("RESULT", json.dumps(summary), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, summary=json.dumps(summary), **log)


if __name__ == "__main__":
    main()
