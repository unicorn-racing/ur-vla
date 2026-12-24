"""Things that can drive in `evaluate`: they answer for a batch of cars. -> texts, waypoints (m, 8, 2), speeds (m,)"""

from pathlib import Path

import numpy as np
import torch

DEFAULT_MODEL = "jeongsang-ryu/ur-vla-500m"


class VLADriver:
    def __init__(self, source, mode="think"):
        """mode: think | none (no text) | swapped (act on the text of another car: does the text matter?)"""
        from ur_vla.model import VLA

        self.model, self.mode = VLA.load(source, torch.bfloat16).for_inference(), mode

    def __call__(self, image, tasks, instructions, speeds):
        x = image.permute(0, 3, 1, 2)
        text, waypoints, v = self.model.generate(x, instructions, speeds, "none" if self.mode == "none" else "think")
        if self.mode == "swapped" and len(text) > 1:
            text = [text[(j + len(text) // 2) % len(text)] for j in range(len(text))]
            text, waypoints, v = self.model.generate(x, instructions, speeds, "forced", texts=text)
        return text, waypoints.cpu().numpy(), v.cpu().numpy()


class MeasuredVLADriver:
    """One image at a time with the fast generator, as on a car. `latency` is the time of the slowest car (one computer each)."""

    def __init__(self, source, mode="think"):
        from ur_vla.policy import Policy

        self.policy, self.latency = Policy(source, think=mode != "none"), 0.0

    def __call__(self, image, tasks, instructions, speeds):
        plans = [self.policy.act(i.cpu().numpy(), t, v) for i, t, v in zip(image, instructions, speeds)]
        self.latency = max(p.latency for p in plans)
        return [p.text for p in plans], np.stack([p.waypoints for p in plans]), np.array([p.speed for p in plans])


class CNNDriver:
    def __init__(self, source):
        from safetensors.torch import load_file

        from ur_vla.model import CNN

        self.model = CNN()
        self.model.load_state_dict(load_file(self.find(source)))
        self.model.eval().cuda()

    @staticmethod
    def find(source):
        if Path(source).is_file():
            return source
        if Path(source).is_dir():
            return Path(source) / "baseline_cnn" / "model.safetensors"
        from huggingface_hub import hf_hub_download

        return hf_hub_download(source, "baseline_cnn/model.safetensors")

    @torch.no_grad()
    def __call__(self, image, tasks, instructions, speeds):
        speeds = torch.tensor(speeds, dtype=torch.float32, device="cuda")
        w, v = self.model(image.permute(0, 3, 1, 2), torch.as_tensor(tasks, device="cuda"), speeds)
        return [""] * len(w), w.cpu().numpy(), v.cpu().numpy()


def make(name, model=DEFAULT_MODEL, mode="think", measured=False):
    if name == "expert":
        return None
    if name == "cnn":
        return CNNDriver(model)
    return MeasuredVLADriver(model, mode) if measured else VLADriver(model, mode)
