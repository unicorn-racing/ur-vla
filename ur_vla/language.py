"""The instructions (input language) the model was trained on: one speed sentence + one interaction sentence."""

SPEED = {
    "fast": ["Go fast.", "Drive as fast as you can.", "Be quick.", "Push hard."],
    "normal": ["Drive normally.", "Drive the track.", "Keep a normal pace."],
    "safe": ["Drive safely.", "Go slowly and carefully.", "Take it easy.", "Be careful."],
}
INTERACTION = {
    "pass": ["Overtake slower cars.", "Pass the car ahead if you can.", "Do not get stuck behind a slow car."],
    "stay": ["Stay behind the car ahead.", "Do not overtake.", "Follow the car in front."],
    "left": ["Keep to the left side.", "Stay on the left."],
    "right": ["Keep to the right side.", "Stay on the right."],
}
# never used in training: checks that the model reads the sentence and not a fixed list
UNSEEN = {
    "fast": "Hurry up, we need a quick lap.",
    "normal": "Just drive around at a regular speed.",
    "safe": "Slow and safe, please.",
    "pass": "If someone slow is in front, get past them.",
    "stay": "Never pass anyone, just follow.",
    "left": "Use the left half of the road.",
    "right": "Use the right half of the road.",
}
SPEEDS, INTERACTIONS = list(SPEED), list(INTERACTION)
INSTRUCTIONS = [f"{SPEED[s][0]} {INTERACTION[i][0]}" for s in SPEEDS for i in INTERACTIONS]


def task_id(speed, interaction):
    """("fast", "pass") -> 0 ... ("safe", "right") -> 11"""
    return len(INTERACTIONS) * SPEEDS.index(speed) + INTERACTIONS.index(interaction)


def split_task(task):
    return SPEEDS[task // len(INTERACTIONS)], INTERACTIONS[task % len(INTERACTIONS)]


def instruction(task, rng=None, unseen=False):
    """Sentence for a task id: the first wording, a random one (rng), or the wording kept out of training."""
    s, i = split_task(int(task))
    if unseen:
        return f"{UNSEEN[s]} {UNSEEN[i]}"
    pick = (lambda x: x[0]) if rng is None else (lambda x: x[rng.integers(len(x))])
    return f"{pick(SPEED[s])} {pick(INTERACTION[i])}"
