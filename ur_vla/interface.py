"""What a policy looks like to everything around it.

A policy is any object with

    act(image, instruction, speed) -> Plan

image        uint8 RGB array (320, 512, 3), already in the training camera's view (see camera.py)
instruction  a sentence, e.g. "Go fast. Overtake slower cars."
speed        the car's own speed from the wheels [m/s]

`Policy` (policy.py) runs the network in this process, `RemotePolicy` asks a `python -m ur_vla.server` somewhere else.
The simulator uses only this interface, and a connector for a real car can do the same.
"""

import json
import urllib.request
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Plan:
    """What the model decided from one image."""

    text: str  # the reasoning the model wrote before acting ("" when thinking is off)
    waypoints: np.ndarray  # (8, 2) points [m], x forward, y left, in the car frame at the time of the image
    speed: float  # target speed [m/s]
    latency: float = 0.0  # seconds from the call to the answer
    info: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            dict(text=self.text, waypoints=np.asarray(self.waypoints).round(4).tolist(), speed=self.speed, latency=self.latency)
        )

    @staticmethod
    def from_json(s) -> "Plan":
        d = json.loads(s)
        return Plan(d["text"], np.asarray(d["waypoints"], float), float(d["speed"]), float(d["latency"]))


class RemotePolicy:
    """Client of `python -m ur_vla.server`. Needs neither torch nor a GPU on this computer."""

    def __init__(self, url="http://127.0.0.1:8600", timeout=2.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def act(self, image, instruction, speed) -> Plan:
        image = np.ascontiguousarray(image, dtype=np.uint8)
        head = dict(shape=image.shape, instruction=instruction, speed=float(speed))
        req = urllib.request.Request(
            self.url + "/act",
            data=json.dumps(head).encode() + b"\n" + image.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return Plan.from_json(r.read())


def load_policy(source, **kw):
    """URL -> RemotePolicy; otherwise a checkpoint folder or a Hugging Face model id -> Policy."""
    if str(source).startswith(("http://", "https://")):
        return RemotePolicy(source)
    from .policy import Policy

    return Policy(source, **kw)
