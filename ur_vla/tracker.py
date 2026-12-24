"""Turns the model's last plan into steering at 20 Hz or more (numpy only, one car or many).

The model answers 2-8 times a second and each answer is late. Between answers the tracker follows the last plan by dead
reckoning: wheel speed and gyro tell how far the car has moved since the image of that plan was taken.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VehicleGeometry:
    wheelbase: float = 0.335  # [m] car of the simulation (Traxxas Slash)
    max_steer: float = math.radians(30)  # [rad] at the wheels


@dataclass(frozen=True)
class Lookahead:
    """Pure pursuit steers to the point of the path this far away: clip(base + per_speed * measured speed, shortest, longest) [m].

    Longer is calmer but cuts the inside of bends. The defaults are the ones used in the evaluations.
    """

    base: float = 0.40
    per_speed: float = 0.15
    shortest: float = 0.3
    longest: float = 0.8

    def __call__(self, speed):
        return np.clip(self.base + self.per_speed * speed, self.shortest, self.longest)


SLASH = VehicleGeometry()
LOOKAHEAD = Lookahead()


def _to_local(dx, dy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def pure_pursuit(waypoints, speed, geometry=SLASH, lookahead=LOOKAHEAD):
    """waypoints (n, K, 2) in the current car frame, speed (n,) -> steering angle (n,) [rad, + = left]."""
    n = len(waypoints)
    look = lookahead(speed)
    pts = np.concatenate([np.zeros((n, 1, 2)), waypoints], 1)
    dist = np.hypot(pts[..., 0], pts[..., 1])
    beyond = dist >= look[:, None]
    beyond[:, -1] = True  # path shorter than the look-ahead distance: steer to its end
    j = np.maximum(beyond.argmax(1), 1)  # first point beyond the look-ahead distance
    row = np.arange(n)
    a, b = dist[row, j - 1], dist[row, j]
    t = np.clip((look - a) / np.maximum(b - a, 1e-3), 0, 1)[:, None]
    p = pts[row, j - 1] * (1 - t) + pts[row, j] * t
    steer = np.arctan(2 * geometry.wheelbase * p[:, 1] / np.maximum((p**2).sum(-1), 1e-3))
    return np.clip(steer, -geometry.max_steer, geometry.max_steer)


class Tracker:
    """State for n cars. Poses are dead-reckoned (x, y, yaw) in an arbitrary fixed frame per car."""

    STOP_BELOW = 0.12  # [m/s] a smaller target speed means "stop"

    def __init__(self, n=1, geometry=None, points=8, lookahead=None):
        self.geometry, self.lookahead = geometry or SLASH, lookahead or LOOKAHEAD
        self.pose = np.zeros((n, 3))
        self.plan_pose = np.zeros((n, 3))
        self.waypoints = np.zeros((n, points, 2))
        self.speed = np.zeros(n)

    def set_plan(self, waypoints, speed, pose=None):
        """pose: dead-reckoned pose when the plan's image was taken (default: now)."""
        self.waypoints = np.asarray(waypoints, float).reshape(self.waypoints.shape).copy()
        self.speed = np.asarray(speed, float).reshape(self.speed.shape).copy()
        self.plan_pose = np.array(self.pose if pose is None else pose, float).reshape(self.pose.shape)

    def move(self, speed, yaw_rate, dt):
        """Dead reckoning step: wheel speed [m/s], gyro z [rad/s, + = left], dt [s]."""
        self.pose[:, 2] += np.asarray(yaw_rate) * dt
        self.pose[:, 0] += np.asarray(speed) * dt * np.cos(self.pose[:, 2])
        self.pose[:, 1] += np.asarray(speed) * dt * np.sin(self.pose[:, 2])

    def local_waypoints(self):
        """The plan's points in the current car frame."""
        x, y = _to_local(self.pose[:, 0] - self.plan_pose[:, 0], self.pose[:, 1] - self.plan_pose[:, 1], self.plan_pose[:, 2])
        dx, dy = self.waypoints[..., 0] - x[:, None], self.waypoints[..., 1] - y[:, None]
        lx, ly = _to_local(dx, dy, (self.pose[:, 2] - self.plan_pose[:, 2])[:, None])
        return np.stack([lx, ly], -1)

    def remaining(self):
        """Distance to the last point of the plan [m]; <= 0 when the car has used it up."""
        end = self.local_waypoints()[:, -1]
        return np.where(end[:, 0] > 0, np.hypot(end[:, 0], end[:, 1]), 0.0)

    def command(self, speed):
        """-> steering angle (n,) [rad], target speed (n,) [m/s]"""
        w = self.local_waypoints()
        w = np.where((w[..., 0] < 0.02)[..., None], 0.0, w)  # points already passed do not count
        used_up = np.hypot(w[:, -1, 0], w[:, -1, 1]) < 0.25
        w = np.where(used_up[:, None, None], self.waypoints, w)
        target = np.where(self.speed < self.STOP_BELOW, 0.0, self.speed)
        return pure_pursuit(w, np.broadcast_to(np.asarray(speed, float), target.shape), self.geometry, self.lookahead), target
