"""Simulator side of UR-VLA (MuJoCo Warp, needs an NVIDIA GPU): environment, expert, data, training, evaluation, videos.

The core package `ur_vla` never imports this one.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # render without a display; must be set before mujoco is imported
