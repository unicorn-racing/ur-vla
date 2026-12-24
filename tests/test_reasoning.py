"""Label text (needs no simulator, only the text module)."""

from ur_vla_sim import reasoning

FACTS = dict(k_now=0.0, k_ahead=0.5, lateral=-0.3, heading=0.0, gap=1.2, other_lateral=-0.4, bearing=0.0, steer=0.1, own_speed=1.0,
             speed=1.5, target=reasoning.LANE, mode="pass")  # fmt: skip


def test_overtaking_text():
    assert reasoning.write(FACTS) == (
        "A left bend is coming. I am on the right side. A red car is 1.2 m ahead on the right side. "
        "The left side is free, so I overtake on the left: I speed up to 1.5 m/s and steer gently left."
    )


def test_mirror_swaps_sides():
    a, b = reasoning.write(FACTS), reasoning.write(dict(reasoning.mirrored(FACTS), steer=-FACTS["steer"]))
    swap = {"left": "right", "right": "left"}
    assert " ".join(swap.get(w, w) for w in a.replace(".", " .").replace(":", " :").split()) == " ".join(
        b.replace(".", " .").replace(":", " :").split()
    )
