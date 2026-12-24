"""Flat tracks, 1.6 m wide, between two round ducts. Built in memory from a centre line.

train   r00 ... r11   random closed curves
val     v00, v01      random closed curves with other seeds
test    bean, oval, serp   hand-made, never used for training
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ASSETS = Path(__file__).parent / "assets"
WIDTH = 1.6  # [m] between the ducts
ROAD_Z = 0.02  # [m] road surface above the hall floor
DUCT_RADIUS = 0.125  # [m]
STEP = 0.02  # [m] between centre line points
SPLITS = dict(train=[f"r{i:02d}" for i in range(12)], val=["v00", "v01"], test=["bean", "oval", "serp"])


@dataclass
class Track:
    name: str
    s: np.ndarray  # station [m]
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray  # unwrapped [rad]
    curvature: np.ndarray  # [1/m], + = left
    length: float

    @property
    def step(self):
        return self.length / len(self.s)


def _resample(name, points):
    def spline(p):
        p = np.vstack([p, p[:1]])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        return CubicSpline(d, p, bc_type="periodic"), d[-1]

    cs, end = spline(points)
    cs, length = spline(cs(np.linspace(0, end, 4000, endpoint=False)))
    n = int(round(length / STEP))
    s = np.arange(n) * length / n
    xy, d1, d2 = cs(s), cs(s, 1), cs(s, 2)
    curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
    return Track(name, s, xy[:, 0], xy[:, 1], np.unwrap(np.arctan2(d1[:, 1], d1[:, 0])), curvature, float(length))


def _random(name, seed):
    """Jittered points on a circle, smoothed. Kept when the smallest radius is 1.05-2.2 m and lanes stay 2.1 m apart."""
    rng = np.random.default_rng(seed)
    while True:
        k = rng.integers(7, 13)
        th = np.sort((np.arange(k) + rng.uniform(-0.3, 0.3, k)) * 2 * np.pi / k)
        r = rng.uniform(4, 8) * rng.uniform(0.45, 1.25, k)
        p = np.c_[r * np.cos(th) * rng.uniform(1, 1.5), r * np.sin(th)]
        if rng.random() < 0.5:
            p = p[::-1]
        t = _resample(name, p)
        sharpest = np.abs(t.curvature).max()
        if not 25 < t.length < 75 or not 1 / 2.2 <= sharpest <= 1 / 1.05:
            continue
        x, y, s = t.x[::10], t.y[::10], t.s[::10]
        apart = np.hypot(x[:, None] - x, y[:, None] - y)
        along = np.abs(s[:, None] - s)
        if (apart[np.minimum(along, t.length - along) > 4.0] < 2.1).any():
            continue
        return t


def load(name) -> Track:
    if name in SPLITS["test"]:
        c = json.loads((ASSETS / "tracks" / f"{name}.json").read_text())
        return _resample(name, np.c_[c["x"], c["y"]])
    if name[0] in "rv" and name[1:].isdigit():
        return _random(name, {"r": 100, "v": 900}[name[0]] + int(name[1:]))
    raise ValueError(f"unknown track {name!r}: use {SPLITS}")


def road_obj(t: Track) -> str:
    """Closed ribbon with 9 points across the top; the texture repeats every metre along the track."""
    i = np.arange(0, len(t.s), 5)
    across = np.r_[np.linspace(WIDTH / 2, -WIDTH / 2, 9), -WIDTH / 2, WIDTH / 2]
    height = np.r_[np.full(9, ROAD_Z), 0, 0]
    u = np.r_[np.linspace(0, 1, 9), 1, 0]
    m, k = len(i), len(across)
    x = t.x[i, None] - across * np.sin(t.yaw[i, None])
    y = t.y[i, None] + across * np.cos(t.yaw[i, None])
    out = [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in zip(x.ravel(), y.ravel(), np.tile(height, m))]
    out += [f"vt {b:.4f} {v:.4f}" for v in t.s[i] for b in u]
    for a in range(m):
        b = (a + 1) % m
        for j in range(k):
            q = (j + 1) % k
            p0, p1, p2, p3 = a * k + j + 1, a * k + q + 1, b * k + j + 1, b * k + q + 1
            out += [f"f {p0}/{p0} {p1}/{p1} {p2}/{p2}", f"f {p1}/{p1} {p3}/{p3} {p2}/{p2}"]
    return "\n".join(out) + "\n"


def walls_xml(t: Track) -> str:
    """Two rows of duct (capsules, 0.25 m long) and the four walls of the hall. Only for the eye: nothing collides."""
    g = []
    look = 'group="1" contype="0" conaffinity="0"'
    z = ROAD_Z + DUCT_RADIUS
    for side in (1, -1):
        d = side * (WIDTH / 2 + DUCT_RADIUS)
        p = np.c_[t.x - d * np.sin(t.yaw), t.y + d * np.cos(t.yaw)]
        q = np.vstack([p, p[:1]])
        a = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        at = np.linspace(0, a[-1], int(a[-1] / 0.25), endpoint=False)
        q = np.c_[np.interp(at, a, q[:, 0]), np.interp(at, a, q[:, 1])]
        for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
            ends = f"{x0:.4f} {y0:.4f} {z:.3f} {x1:.4f} {y1:.4f} {z:.3f}"
            g.append(f'<geom type="capsule" {look} rgba=".78 .78 .80 1" size="{DUCT_RADIUS}" fromto="{ends}"/>')
    x0, y0, x1, y1 = t.x.min() - 3, t.y.min() - 3, t.x.max() + 3, t.y.max() + 3
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    for px, py, sx, sy in ((cx, y0, hx, 0.05), (cx, y1, hx, 0.05), (x0, cy, 0.05, hy), (x1, cy, 0.05, hy)):
        g.append(f'<geom type="box" {look} rgba=".85 .85 .8 1" pos="{px} {py} 1" size="{sx} {sy} 1"/>')
    return "".join(g)
