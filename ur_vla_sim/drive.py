"""Drive one car in the simulator with the driver that also runs on the real car, and save a video of what it saw and wrote.

python -m ur_vla_sim.drive --track bean --instruction "Go fast. Overtake slower cars." --leader 0.6 --out drive.mp4
python -m ur_vla_sim.drive --policy http://127.0.0.1:8600          # the model runs in `python -m ur_vla.server`
"""

import argparse

import numpy as np

from ur_vla.draw import draw_panel
from ur_vla.interface import load_policy
from ur_vla.language import task_id
from ur_vla.tracker import Tracker

from .connector import SimulatedCar
from .drivers import DEFAULT_MODEL
from .env import CAR_LENGTH, CAR_WIDTH, CONTROL_DT, PairEnv
from .expert import Expert
from .video import Writer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=DEFAULT_MODEL, help="model id, folder, or http://host:port of a policy server")
    ap.add_argument("--track", default="bean", help="bean, oval, serp, r00-r11, v00, v01, or r<any number> for a new one")
    ap.add_argument("--instruction", default="Go fast. Overtake slower cars.")
    ap.add_argument("--leader", type=float, help="put a scripted car with this top speed [m/s] 2 m ahead")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--latency", type=float, help="fixed delay of the plans [s]; default: the measured one")
    ap.add_argument("--start", type=float, default=0, help="station on the track [m]")
    ap.add_argument("--out", help="video (.mp4, needs ffmpeg)")
    a = ap.parse_args()
    policy = load_policy(a.policy)
    env = PairEnv(a.track, 2, pairs=a.leader is not None)
    car = SimulatedCar(policy, a.instruction, latency=a.latency)
    expert, leader = Expert(env), Tracker(2)
    task = np.full(2, task_id("normal", "right"))
    obs = env.place([a.start, a.start + CAR_LENGTH + 2.0], np.array([0, -0.38]), np.zeros(2))
    video = Writer(a.out, 1024, 840) if a.out else None
    shown, result = None, "finished without contact"
    for k in range(int(a.seconds / CONTROL_DT)):
        now = k * CONTROL_DT
        pair = env.pair_truth(obs.truth)
        label = expert(obs.truth, pair, task)
        c, s = float(label["heading"][0].cos().abs()), float(label["heading"][0].sin().abs())
        if abs(float(obs.truth["lateral"][0])) + CAR_WIDTH / 2 * c + CAR_LENGTH / 2 * s > 0.8 or bool(pair["hit"][0]):
            result = f"CONTACT after {now:.1f} s"
            break
        command = car.tick(now, obs)
        plan = car.driver.plan
        if plan is not None and plan is not shown:
            shown = plan
            print(f"{now:5.1f} s  {float(obs.wheel_speed[0]):.1f} m/s  {plan.latency * 1e3:4.0f} ms  {plan.text}", flush=True)
        if video:
            foot = f"{float(obs.wheel_speed[0]):.1f} m/s   steer {np.degrees(command.steer):+.0f} deg   {command.status}   simulation, t {now:.1f} s"
            video.add(draw_panel(obs.image[0].cpu().numpy(), car.driver.plan_now(), a.instruction, foot))
        leader.set_plan(label["waypoints"].cpu().numpy(), label["speed"].clamp(max=a.leader or 0).cpu().numpy())
        steer, speed = leader.command(obs.wheel_speed.cpu().numpy())
        steer[0], speed[0] = command.steer, command.speed
        obs = env.step(steer, speed)
    if video:
        video.close()
        print("saved", a.out)
    print(f"{result}: {float(obs.truth['driven'][0]):.1f} m, {float(obs.truth['driven'][0]) / env.length:.2f} laps")


if __name__ == "__main__":
    main()
