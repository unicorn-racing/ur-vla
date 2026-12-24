"""Driver: connects a slow policy to a fast control loop. The simulator uses it, and a real car can use the same class.

    driver = Driver(policy, DriverConfig(instruction="Drive safely. Stay behind the car ahead."))
    driver.start()                                    # the model thinks in its own thread
    driver.on_motion(stamp, speed, yaw_rate)          # wheels + gyro, 20 Hz or more
    driver.on_image(stamp, image)                     # training view, any rate; only the newest one is used
    command = driver.command(now)                     # any rate -> steering [rad], speed [m/s], status

All stamps are seconds of one clock chosen by the caller, and the car must move in that same time (a simulator that runs
slower than real time has to give simulated time). If the image, the wheel speed or the plan is too old, the command is
speed 0 and `status` says why.
"""

import threading
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .interface import Plan
from .tracker import Lookahead, Tracker


@dataclass
class DriverConfig:
    instruction: str = "Drive safely. Stay behind the car ahead."
    max_speed: float = 1.0  # [m/s] the model's target is cut to this
    lookahead: Lookahead = Lookahead()  # of the pure pursuit steering
    image_timeout: float = 0.5  # [s] newest image
    motion_timeout: float = 0.2  # [s] newest wheel speed / gyro
    plan_timeout: float = 1.5  # [s] since the image of the plan being followed
    history: float = 5.0  # [s] of poses kept to place late plans


@dataclass
class Command:
    steer: float  # [rad] at the wheels, + = left
    speed: float  # [m/s]
    status: str  # "ok" or the reason for speed 0

    @property
    def ok(self):
        return self.status == "ok"


class Driver:
    def __init__(self, policy, config=None, geometry=None):
        self.policy, self.config = policy, config or DriverConfig()
        self.tracker = Tracker(1, geometry, lookahead=self.config.lookahead)
        self.plan: Plan | None = None
        self.plan_stamp = None  # stamp of the image the plan was made from
        self.error = ""  # last exception of the policy
        self._poses = deque()  # (stamp, pose, speed)
        self._image = None  # (stamp, image) not used yet
        self._image_stamp = None
        self._lock = threading.RLock()
        self._new_image = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------------ inputs
    def on_motion(self, stamp, speed, yaw_rate):
        with self._lock:
            if self._poses:
                dt = stamp - self._poses[-1][0]
                if dt <= 0:
                    return
                if dt < self.config.motion_timeout:
                    self.tracker.move(speed, yaw_rate, dt)
                else:  # gap: the car's motion since the plan is unknown, so the plan is worthless
                    self.plan = None
                    self._poses.clear()
            self._poses.append((stamp, self.tracker.pose.copy(), float(speed)))
            while stamp - self._poses[0][0] > self.config.history:
                self._poses.popleft()

    def on_image(self, stamp, image):
        with self._lock:
            self._image, self._image_stamp = (stamp, image), stamp
        self._new_image.set()

    # ------------------------------------------------------------------ thinking
    def think(self):
        """Run the policy on the newest unused image. -> (stamp of the image, plan) or None"""
        with self._lock:
            item, self._image = self._image, None
            self._new_image.clear()
            if item is None or not self._poses:
                return None
            speed = self._at(item[0])[1]
        return item[0], self.policy.act(item[1], self.config.instruction, speed)

    def accept(self, stamp, plan):
        """Follow this plan from now on. It is placed where the car was when the image was taken."""
        with self._lock:
            if not self._poses or stamp < self._poses[0][0] - self.config.motion_timeout:
                return  # no record of where the car was then
            self.tracker.set_plan(plan.waypoints, plan.speed, self._at(stamp)[0])
            self.plan, self.plan_stamp = plan, stamp

    def _at(self, stamp):
        """Dead-reckoned pose and speed nearest to a stamp."""
        _, pose, speed = min(self._poses, key=lambda p: abs(p[0] - stamp))
        return pose, speed

    def start(self):
        def loop():
            while not self._stop.is_set():
                if not self._new_image.wait(0.1):
                    continue
                try:
                    done = self.think()
                    if done:
                        self.accept(*done)
                        self.error = ""
                except Exception as e:  # e.g. the policy server is away: the plan times out and the car stops
                    self.error = f"{type(e).__name__}: {e}"
                    self._stop.wait(0.2)

        self._stop.clear()
        self._thread = threading.Thread(target=loop, name="ur-vla", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------------ output
    def plan_now(self) -> Plan | None:
        """The plan being followed, with its waypoints moved into the present car frame (for drawing)."""
        with self._lock:
            return self.plan and replace(self.plan, waypoints=self.tracker.local_waypoints()[0])

    def command(self, now) -> Command:
        c = self.config
        with self._lock:
            status = self._status(now)
            if self.plan is None or not self._poses:
                return Command(0.0, 0.0, status)
            steer, speed = self.tracker.command(self._poses[-1][2])
            return Command(float(steer[0]), float(np.clip(speed[0], 0, c.max_speed)) if status == "ok" else 0.0, status)

    def _status(self, now):
        c = self.config
        if not self._poses or now - self._poses[-1][0] > c.motion_timeout:
            return "no wheel speed / gyro"
        if self._image_stamp is None or now - self._image_stamp > c.image_timeout:
            return "no camera image"
        if self.plan is None:
            return "waiting for the first plan" + (f" ({self.error})" if self.error else "")
        if now - self.plan_stamp > c.plan_timeout:
            return "plan too old" + (f" ({self.error})" if self.error else "")
        if self.tracker.remaining()[0] <= 0:
            return "plan used up"
        return "ok"
