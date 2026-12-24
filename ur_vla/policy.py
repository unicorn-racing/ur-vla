"""Policy: the trained model behind the act(image, instruction, speed) interface."""

import time
import warnings

import numpy as np
import torch

from .interface import Plan
from .model import VLA, FastGenerator

DEFAULT_MODEL = "jeongsang-ryu/ur-vla-500m"


class Policy:
    def __init__(self, source=DEFAULT_MODEL, device=None, dtype=None, compile=None, think=True, max_speed=2.2):
        """source     Hugging Face model id or a local folder
        compile    faster generation after a slow first call (default: on for CUDA)
        think      False: act without writing the reasoning (about 5x faster)"""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cuda = self.device.type == "cuda"
        dtype = dtype or (torch.bfloat16 if cuda else torch.float32)
        self.model = VLA.load(source, dtype).for_inference(self.device, dtype)
        self.think, self.max_speed = think, max_speed
        self.generate = FastGenerator(self.model, compile=cuda if compile is None else compile)
        if self.generate.compiled:
            try:
                self._warm_up(6)
            except Exception as e:  # torch.compile needs a C compiler and the Python headers
                if compile:
                    raise
                reason = str(e).strip().splitlines()[0][:160]
                warnings.warn(f"generation is not compiled and about 3x slower (is python3-dev installed?): {reason}", stacklevel=2)
                self.generate = FastGenerator(self.model, compile=False)
        if not self.generate.compiled:
            self._warm_up(1)

    def _warm_up(self, n):
        for _ in range(n):
            self.act(np.zeros((320, 512, 3), np.uint8), "Drive normally. Stay behind the car ahead.", 1.0)

    def act(self, image, instruction, speed) -> Plan:
        if image.shape != (320, 512, 3) or image.dtype != np.uint8:
            raise ValueError(f"expected a uint8 RGB image (320, 512, 3), got {image.dtype} {image.shape}; see ur_vla.camera")
        t0 = time.perf_counter()
        x = torch.from_numpy(np.array(image)).to(self.device).permute(2, 0, 1)[None]
        text, waypoints, v = self.generate(x, instruction, max(0.0, float(speed)), self.think)
        waypoints, v = waypoints.cpu().numpy().astype(float), float(v)  # waits for the GPU
        return Plan(text, waypoints, min(max(v, 0.0), self.max_speed), time.perf_counter() - t0)
