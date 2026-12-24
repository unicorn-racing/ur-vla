"""UR-VLA core: the model, the path tracker and the driver. Nothing here depends on a simulator or on ROS."""

from .language import INSTRUCTIONS, instruction
from .tracker import Lookahead, Tracker, VehicleGeometry

__version__ = "0.1.0"
__all__ = [
    "INSTRUCTIONS",
    "instruction",
    "Lookahead",
    "Tracker",
    "VehicleGeometry",
    "Plan",
    "Policy",
    "RemotePolicy",
    "Driver",
    "load_policy",
]


def __getattr__(name):  # torch is imported only when the model itself is used
    if name in ("Plan", "RemotePolicy", "load_policy"):
        from . import interface

        return getattr(interface, name)
    if name == "Policy":
        from .policy import Policy

        return Policy
    if name in ("Driver", "DriverConfig", "Command"):
        from . import driver

        return getattr(driver, name)
    raise AttributeError(name)
