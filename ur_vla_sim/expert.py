"""The teacher: sees the simulator's truth and gives the waypoints, speed and facts that become training labels."""

import math

import numpy as np
import torch

from ur_vla.language import INTERACTIONS, SPEEDS
from ur_vla.model import POINTS, SPACING

from .env import CAR_LENGTH, NO_CAR
from .reasoning import LANE

# speed instruction -> top speed [m/s], lateral acceleration [m/s^2], gap kept to a stopped car [m]
LIMITS = {"fast": (2.0, 1.7, 0.5), "normal": (1.4, 1.2, 0.5), "safe": (0.9, 0.8, 0.9)}
BRAKING = 0.8  # [m/s^2]


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class Expert:
    def __init__(self, env):
        self.env = env
        k, n, ds = env.curvature.abs(), env.points, env.ds
        w = int(0.3 / ds)  # look 0.3 m to both sides for the sharpest curvature
        sharp = torch.nn.functional.max_pool1d(torch.cat([k[-w:], k, k[:w]])[None, None], 2 * w + 1, 1)[0, 0]
        profiles = []
        for top, side_acc, _ in (LIMITS[s] for s in SPEEDS):
            v = torch.sqrt(side_acc / sharp.clamp(min=1e-3)).clamp(0.5, top).cpu().numpy().copy()
            for i in range(3 * n - 1, -1, -1):  # brake early enough for the next bend
                v[i % n] = min(v[i % n], math.sqrt(v[(i + 1) % n] ** 2 + 2 * BRAKING * ds))
            profiles.append(v)
        self.profile = torch.tensor(np.stack(profiles), device=env.device)
        self.keep_gap = torch.tensor([LIMITS[s][2] for s in SPEEDS], device=env.device)

    def __call__(self, truth, pair, task):
        """task: instruction id per car (ur_vla.language.task_id). -> dict of labels and facts, first dimension n

        Overtaking uses only what the front camera shows: a car within 3 m that keeps to one side -> take the other side; in the
        middle -> no room, wait; nobody ahead -> stay in the present lane, so that a car just passed is not cut off."""
        e = self.env
        n, dev, here, mine, other = e.n, e.device, truth["point"], truth["lateral"], pair["lateral"]
        task = torch.as_tensor(task, device=dev)
        speed_id, inter = task // len(INTERACTIONS), task % len(INTERACTIONS)
        zero = torch.zeros(n, device=dev)
        close = (pair["gap"] > 0) & (pair["gap"] < 3.0 + CAR_LENGTH)
        stay_in_lane = torch.where(mine.abs() > 0.2, torch.sign(mine) * LANE, zero)
        free_side = torch.where(other.abs() > 0.2, -torch.sign(other) * LANE, zero)
        target = torch.where(close, free_side, stay_in_lane)
        is_pass, is_left, is_right = (inter == INTERACTIONS.index(x) for x in ("pass", "left", "right"))
        target = torch.where(is_pass, target, torch.where(is_left, zero + LANE, torch.where(is_right, zero - LANE, zero)))

        dist = (torch.arange(1, POINTS + 1, device=dev) * SPACING)[None]
        i = (here[:, None] + (dist / e.ds).round().long()) % e.points

        def path(lane):
            lat = lane[:, None] + (mine - lane)[:, None] * torch.exp(-dist / 0.7)  # merges within about 1.5 m
            yaw = e.cyaw[i]
            dx = e.cx[i] - torch.sin(yaw) * lat - truth["pos"][:, :1]
            dy = e.cy[i] + torch.cos(yaw) * lat - truth["pos"][:, 1:2]
            c, s = torch.cos(truth["yaw"])[:, None], torch.sin(truth["yaw"])[:, None]
            return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)

        speed = self.profile[speed_id, (here + int(0.25 / e.ds)) % e.points]
        gap = pair["gap"] - CAR_LENGTH  # bumper to bumper
        ahead = (pair["gap"] > 0) & (pair["gap"] < 4.5)
        follow = torch.sqrt((gap - self.keep_gap[speed_id]).clamp(min=0))  # can still stop with 0.5 m/s^2
        follow = torch.where(follow < 0.15, zero, follow)
        in_free_lane = (other - mine).abs() > 0.45
        speed = torch.where(ahead & ~(in_free_lane & is_pass), torch.minimum(speed, follow), speed)

        def curvature(a, b):
            at = torch.arange(int(a / e.ds), int(b / e.ds), 5, device=dev)
            return e.curvature[(here[:, None] + at) % e.points]

        k = curvature(0.8, 2.6)
        return dict(
            waypoints=path(target),
            lane_waypoints=torch.stack([path(zero), path(zero + LANE), path(zero - LANE)], 1),  # middle, left, right
            speed=speed,
            target=target,
            k_now=curvature(0, 0.8).mean(1),
            k_ahead=k.gather(1, k.abs().argmax(1, keepdim=True))[:, 0],
            lateral=mine,
            heading=wrap(truth["yaw"] - e.cyaw[here]),
            gap=torch.where(ahead, gap, torch.full_like(gap, NO_CAR)),
            other_lateral=other,
            bearing=wrap(pair["bearing"]),
        )
