"""Collected frames -> training samples (image, instruction, own speed) -> (reasoning text, waypoints, speed)."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from torchvision.io import decode_jpeg

from ur_vla.language import instruction, split_task, task_id
from ur_vla.tracker import pure_pursuit

from . import reasoning

FACTS = ("k_now", "k_ahead", "lateral", "heading", "gap", "other_lateral", "bearing", "target")


@dataclass
class Sample:
    instruction: str
    task: int
    own_speed: float
    text: str
    waypoints: np.ndarray
    speed: float
    other_plan: bool  # the text and action are a different plan than the expert's


class Frames:
    def __init__(self, files):
        self.parts = []
        for f in files:
            with np.load(f) as z:
                self.parts.append({k: z[k] for k in z.files})
        self.index = np.concatenate([np.c_[np.full(len(p["speed"]), i), np.arange(len(p["speed"]))] for i, p in enumerate(self.parts)])
        self.pool = ThreadPoolExecutor(6)

    def __len__(self):
        return len(self.index)

    def images(self, rows, device="cuda"):
        """uint8 (B, 3, 320, 512). Decoded on the CPU: GPU decoding in a second thread corrupted GPU memory."""
        raw = []
        for i, j in self.index[rows]:
            p = self.parts[i]
            raw.append(torch.from_numpy(p["jpg"][p["jpg_start"][j] : p["jpg_start"][j + 1]]))
        return torch.stack(list(self.pool.map(decode_jpeg, raw))).pin_memory().to(device)

    def sample(self, row, rng=None, other_plan=0.0, mirror=False) -> Sample:
        """rng: random wording of the instruction (None: the first wording).
        other_plan: chance that the last sentence and the action are replaced together by another lane and speed. The picture
        does not explain that action, so the network has to read the text.
        mirror: left and right swapped everywhere (the caller flips the image)."""
        i, j = self.index[row]
        p = self.parts[i]
        task, waypoints, speed = int(p["task"][j]), p["waypoints"][j], float(p["speed"][j])
        own = float(p["own_speed"][j])
        facts = {k: float(p[k][j]) for k in FACTS}
        changed = rng is not None and rng.random() < other_plan
        if changed:
            lane = int(rng.integers(3))  # 0: keep the lane, change only the speed; 1 left; 2 right
            speed = float(rng.choice([0.0, round(rng.uniform(0.3, 2.0), 1)], p=[0.25, 0.75]))
            if lane:
                waypoints = p["lane_waypoints"][j, lane]
                facts.update(target=reasoning.LANE * (1 if lane == 1 else -1), lane_only=True)
        speed_word, mode = split_task(task)
        facts["mode"] = mode
        if mirror:
            waypoints = waypoints * np.array([1, -1], np.float32)
            facts = reasoning.mirrored(facts)
            task = task_id(speed_word, facts["mode"])
        steer = float(pure_pursuit(waypoints[None].astype(float), np.array([own]))[0])
        facts.update(speed=speed, own_speed=own, steer=steer)
        return Sample(instruction(task, rng), task, own, reasoning.write(facts), waypoints, speed, changed)
