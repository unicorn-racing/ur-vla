"""The core without a model, a GPU, a simulator or ROS."""

import math
import subprocess
import sys
import threading

import numpy as np
import pytest

from ur_vla.camera import TRAINING_CAMERA, ViewAdapter, project_waypoints
from ur_vla.driver import Driver, DriverConfig
from ur_vla.interface import Plan, RemotePolicy
from ur_vla.language import INSTRUCTIONS, instruction, split_task, task_id
from ur_vla.server import make_server
from ur_vla.tracker import Lookahead, Tracker, pure_pursuit

IMAGE = np.zeros((320, 512, 3), np.uint8)


def arc(radius, n=8, step=0.3):
    a = np.arange(1, n + 1) * step / radius
    return np.c_[radius * np.sin(a), radius * (1 - np.cos(a))]


class FakePolicy:
    def __init__(self, waypoints, speed=1.0, latency=0.2):
        self.plan, self.seen = Plan("So I hold 1.0 m/s.", waypoints, speed, latency), []

    def act(self, image, words, speed):
        self.seen.append((words, speed))
        return self.plan


def test_core_needs_no_simulator_ros_or_torch():
    code = "import sys\nfor m in ('torch','transformers','mujoco','warp','rclpy','ur_vla_sim'): sys.modules[m]=None\n"
    code += "import ur_vla, ur_vla.driver, ur_vla.camera, ur_vla.draw, ur_vla.interface, ur_vla.server, ur_vla.demo"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_instructions():
    assert len(set(INSTRUCTIONS)) == 12
    assert all(task_id(*split_task(t)) == t for t in range(12))
    assert instruction(task_id("fast", "pass")) == "Go fast. Overtake slower cars."


def test_pure_pursuit_steers_to_the_radius():
    for r in (1.2, 3.0, -2.0):
        steer = pure_pursuit(arc(r)[None], np.array([1.0]))[0]
        assert steer == pytest.approx(math.atan(0.335 / r), abs=0.02)


def test_lookahead():
    assert Lookahead()(np.array([0.0, 1.0, 9.0])) == pytest.approx([0.4, 0.55, 0.8])
    path = arc(2.0)[None]
    far = Lookahead(0.4, 0.45, 0.7, 1.5)
    assert pure_pursuit(path, np.array([1.0]), lookahead=far)[0] == pytest.approx(math.atan(0.335 / 2), abs=0.02)
    # longer than the path: steer to its last point, not to its first
    bent = np.stack([np.linspace(0.3, 2.4, 8), np.r_[np.zeros(7), 1.0]], -1)[None]
    assert pure_pursuit(bent, np.array([1.0]), lookahead=Lookahead(9, 0, 0, 9))[0] > 0.05
    assert Driver(FakePolicy(arc(2.0)), DriverConfig(lookahead=far)).tracker.lookahead is far


def test_late_plan_still_gives_the_right_path():
    """The plan was made 0.25 s ago; the tracker must steer as if the arc had been known all the time."""
    t, r, v, dt = Tracker(1), 2.0, 1.5, 0.05
    before = t.pose.copy()
    for _ in range(5):
        t.move(v, v / r, dt)
    t.set_plan(arc(r), v, before)
    steer, speed = t.command(v)
    assert steer[0] == pytest.approx(math.atan(0.335 / r), abs=0.03) and speed[0] == v
    assert t.remaining()[0] < np.hypot(*arc(r)[-1])


def test_waypoint_straight_ahead_is_in_the_middle_of_the_picture():
    (u, v), *_ = project_waypoints([(1.2, 0), (2.4, 0)])
    assert u == TRAINING_CAMERA.width / 2 and 160 < v < 320


def test_view_adapter_identity():
    c = TRAINING_CAMERA
    k = [[c.focal, 0, c.width / 2 - 0.5], [0, c.focal, c.height / 2 - 0.5], [0, 0, 1]]
    image = np.random.default_rng(0).integers(0, 255, (c.height, c.width, 3), dtype=np.uint8)
    a = ViewAdapter(k, [], (c.width, c.height), c.pitch_deg)
    assert a.coverage > 0.99
    assert np.abs(a(image).astype(int) - image)[1:-1, 1:-1].max() <= 1


def test_view_adapter_agrees_with_opencv():
    cv2 = pytest.importorskip("cv2")
    c, k = TRAINING_CAMERA, np.array([[527.0, 0, 640.2], [0, 528.0, 361.5], [0, 0, 1]])
    dist, pitch = np.array([-0.04, 0.01, 0.0005, -0.0003, -0.005]), -8.0
    a = ViewAdapter(k, dist, (1280, 720), pitch)
    new = np.array([[c.focal, 0, c.width / 2 - 0.5], [0, c.focal, c.height / 2 - 0.5], [0, 0, 1]])
    # opencv: R maps source camera rays to the new camera; the new camera looks further down
    turn = cv2.Rodrigues(np.array([math.radians(pitch - c.pitch_deg), 0, 0]))[0]
    u, v = cv2.initUndistortRectifyMap(k, dist, turn, new, (c.width, c.height), cv2.CV_32FC1)
    assert np.abs(u - a.u)[a.valid].max() < 0.01 and np.abs(v - a.v)[a.valid].max() < 0.01


def test_driver_stops_when_something_is_missing():
    d = Driver(FakePolicy(arc(3.0), 1.8), DriverConfig(max_speed=1.2))
    assert d.command(0.0).status == "no wheel speed / gyro"
    d.on_motion(0.0, 0.0, 0.0)
    assert d.command(0.0).status == "no camera image"
    d.on_image(0.0, IMAGE)
    assert d.command(0.0).status.startswith("waiting")
    d.accept(*d.think())
    c = d.command(0.0)
    assert c.ok and c.speed == 1.2 and c.steer > 0
    assert d.command(0.3).status == "no wheel speed / gyro" and d.command(0.3).speed == 0
    for k in range(1, 8):
        d.on_motion(k * 0.1, 0.0, 0.0)
    assert d.command(0.7).status == "no camera image" and d.command(0.7).speed == 0
    for k in range(8, 17):
        d.on_motion(k * 0.1, 0.0, 0.0)
        d.on_image(k * 0.1, IMAGE)
    assert d.command(1.6).status == "plan too old" and d.command(1.6).speed == 0


def test_driver_stops_at_the_end_of_a_plan():
    d = Driver(FakePolicy(arc(1e6)), DriverConfig(plan_timeout=100))
    d.on_motion(0.0, 1.0, 0.0)
    d.on_image(0.0, IMAGE)
    d.accept(*d.think())
    for k in range(1, 26):
        d.on_motion(k * 0.1, 1.0, 0.0)
        d.on_image(k * 0.1, IMAGE)
    assert d.command(2.5).status == "plan used up"


def test_driver_survives_a_failing_policy():
    class Broken:
        called = threading.Event()

        def act(self, *a):
            self.called.set()
            raise OSError("server is away")

    d = Driver(Broken())
    d.on_motion(0.0, 0.0, 0.0)
    d.start()
    d.on_image(0.0, IMAGE)
    assert Broken.called.wait(2)
    d.stop()
    assert "server is away" in d.command(0.0).status and d.command(0.0).speed == 0


def test_server_round_trip():
    fake = FakePolicy(arc(2.0), 0.9)
    server = make_server(fake, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    plan = RemotePolicy(f"http://127.0.0.1:{server.server_port}").act(IMAGE, "Go fast.", 0.4)
    server.shutdown()
    assert fake.seen == [("Go fast.", 0.4)]
    assert plan.text == fake.plan.text and np.allclose(plan.waypoints, fake.plan.waypoints, atol=1e-3) and plan.speed == 0.9
