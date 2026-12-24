"""Reasoning text for training: English templates filled in from the simulator's truth.

These sentences are labels only. At run time the model writes its own text from the camera image.

facts (floats unless noted): k_now, k_ahead curvature here and 0.8-2.6 m ahead; lateral, heading own position; gap (bumper to
bumper), other_lateral, bearing of the partner; steer, own_speed, speed (label), target (lane) and mode ("pass", "stay", ...).
"""

LANE = 0.38  # [m] lateral offset of the two lanes
VISIBLE_GAP, VISIBLE_BEARING = 4.0, 0.72  # the partner is in the picture


def side(x):
    return "left" if x > 0 else "right"


def bend(k):
    a = abs(k)
    if a < 0.12:
        return ""
    return ("gentle " if a < 0.35 else "" if a < 0.6 else "sharp ") + side(k)


def road(f):
    now, ahead = bend(f["k_now"]), bend(f["k_ahead"])
    if not now and not ahead:
        return "The track is straight."
    if not now:
        return f"A {ahead} bend is coming."
    if ahead and side(f["k_now"]) != side(f["k_ahead"]):
        return f"I am in a {now} bend and then it turns {side(f['k_ahead'])}."
    return f"I am in a {now} bend." if ahead else f"I am leaving a {now} bend."


def position(f):
    e, y = f["lateral"], f["heading"]
    if abs(e) < 0.1:
        where = "in the middle"
    elif abs(e) < 0.25:
        where = f"a bit {side(e)} of the middle"
    elif abs(e) < 0.48:
        where = f"on the {side(e)} side"
    else:
        where = f"close to the {side(e)} duct"
    return f"I am {where}" + (f", pointing {side(y)}." if abs(y) > 0.2 else ".")


def sees_car(f):
    return f["gap"] < VISIBLE_GAP and abs(f["bearing"]) < VISIBLE_BEARING


def other_car(f):
    if not sees_car(f):
        return "No car ahead."
    o = f["other_lateral"]
    where = f" on the {side(o)} side" if abs(o) > 0.2 else " in the middle"
    return f"A red car is {f['gap']:.1f} m ahead{where}." if f["gap"] > 0.05 else f"A red car is right next to me{where}."


def decision(f):
    v, steer, target = f["speed"], f["steer"], f["target"]
    if abs(steer) < 0.05:
        turn = "go straight"
    else:
        turn = ("steer gently " if abs(steer) < 0.15 else "steer " if abs(steer) < 0.32 else "steer hard ") + side(steer)
    change = "speed up to" if v > f["own_speed"] + 0.15 else "slow down to" if v < f["own_speed"] - 0.15 else "hold"
    act = "I stop." if v < 0.12 else f"I {change} {v:.1f} m/s and {turn}."
    if f.get("lane_only"):
        return f"So I move to the {side(target)} side: {act}"
    if sees_car(f) and f["gap"] < 3.0:
        if f["mode"] == "pass" and target:
            return f"The {side(target)} side is free, so I overtake on the {side(target)}: {act}"
        if f["mode"] == "pass":
            return f"There is no room to pass, so I wait behind: {act}"
        return f"I stay behind it, so {act}"
    if f["mode"] in ("left", "right"):
        return f"I keep to the {f['mode']} side, so {act}"
    return f"So {act}"


def write(f):
    return " ".join([road(f), position(f), other_car(f), decision(f)])


def mirrored(f):
    """The same facts in a left-right mirrored picture."""
    f = dict(f)
    for k in ("k_now", "k_ahead", "lateral", "heading", "other_lateral", "bearing", "target"):
        f[k] = -f[k]
    f["mode"] = {"left": "right", "right": "left"}.get(f["mode"], f["mode"])
    return f
