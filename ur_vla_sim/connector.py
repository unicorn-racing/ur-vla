"""Connects the driver meant for a real car (ur_vla.Driver) to the simulator, in simulated time.

A connector for a real car does the same job with its own sensors: image, wheel speed and gyro in, steering and speed out.
Here a plan takes effect as much later as the policy needed to compute it.
"""

from ur_vla.driver import Driver, DriverConfig

from .env import CONTROL_DT


class SimulatedCar:
    def __init__(self, policy, instruction, index=0, max_speed=2.2, latency=None):
        """index: which world of the PairEnv; latency: fixed delay [s] instead of the measured one"""
        self.index, self.latency = index, latency
        self.driver = Driver(policy, DriverConfig(instruction=instruction, max_speed=max_speed))
        self.pending = None  # (arrival time, stamp of the image, plan)

    def tick(self, now, obs):
        """One control step: sensors in, command out."""
        d, i = self.driver, self.index
        d.on_motion(now, float(obs.wheel_speed[i]), float(obs.yaw_rate[i]))
        d.on_image(now, obs.image[i].cpu().numpy())
        if self.pending and now >= self.pending[0] - 1e-6:
            d.accept(*self.pending[1:])
            self.pending = None
        if self.pending is None:  # the computer is free: think about the newest image
            stamp, plan = d.think()
            late = plan.latency if self.latency is None else self.latency
            self.pending = (stamp + max(late, CONTROL_DT), stamp, plan)
        return d.command(now)
