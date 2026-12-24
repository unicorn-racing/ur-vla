"""Many cars at once in MuJoCo Warp: one car per world, worlds in pairs.

    env = PairEnv("bean", n=32)              # worlds 0/1, 2/3, ... are partners: each shows the other as a red car
    obs = env.place(station, lateral, heading_error)
    obs = env.step(steer, speed)             # 50 ms; arrays of n

obs.image, obs.wheel_speed and obs.yaw_rate are what the real car would have. obs.truth is for the expert and for scoring.
Partners see each other but do not touch: an overlap of the two footprints is reported as a collision by pair_truth.
"""

import math
import re
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from ur_vla.camera import TRAINING_CAMERA

from . import car, tracks

CAR_LENGTH, CAR_WIDTH = 0.56, 0.30  # [m] footprint
CONTROL_DT = car.SUBSTEPS * car.DT  # 0.05 s
OFF_TRACK, ROLLED_OVER, FELL = 1, 2, 3  # truth["done"]
OFF_TRACK_AT = 0.65  # [m] centre of the car from the centre line (the footprint test of the evaluation is stricter)
NO_CAR = 99.0  # truth gap when there is no partner

# visual groups: 0 road (wheel rays), 1 ducts, 3 own car, 4 the partner. Mesh -> (origin in the spec frame or None, colour)
CAR_MESHES = {
    "Detection_box_mount": (None, "0.08 0.08 0.09 1"),
    "Lidar_mount_GL_5": (None, "0.08 0.08 0.09 1"),
    "NUC_case": (None, "0.55 0.57 0.6 1"),
    "detection_box": (None, "0.85 0.85 0.82 1"),
    "upper_plate": (None, "0.12 0.12 0.13 1"),
    "plate": ((0.1625, 0, 0.024), ".1 .1 .11 1"),
    "front_bumper": ((0.398, 0, 0.0378), ".08 .08 .09 1"),
    "lidar": ((0.272, 0, 0.1425), ".05 .05 .06 1"),
}


@dataclass
class Obs:
    image: torch.Tensor | None  # uint8 RGB (n, 320, 512, 3)
    wheel_speed: torch.Tensor  # (n,) mean of the four wheels [m/s], 50 Hz sensor
    yaw_rate: torch.Tensor  # (n,) gyro z [rad/s]
    truth: dict


def _vec(p):
    return " ".join(f"{v:.5f}" for v in p)


def car_geoms(group, colour=None):
    out = ""
    for name, (origin, rgba) in CAR_MESHES.items():
        pos = np.asarray(origin or (0, 0, 0)) - car.COM
        out += f'<geom type="mesh" mesh="{name}" pos="{_vec(pos)}" rgba="{colour or rgba}" group="{group}" contype="0" conaffinity="0"/>'
    for hub in car.HUBS:
        out += (
            f'<geom type="cylinder" size="{car.WHEEL_RADIUS} .024" pos="{_vec(hub)}" zaxis="0 1 0" rgba=".06 .06 .06 1" '
            f'group="{group}" contype="0" conaffinity="0"/>'
        )
    return out


def build_model(track: tracks.Track, cam=TRAINING_CAMERA) -> mujoco.MjModel:
    pitch = math.radians(cam.pitch_deg)
    pos = np.array([cam.mount_x, 0, cam.mount_height]) - car.COM
    up = (-math.sin(pitch), 0.0, math.cos(pitch))
    meshes = "".join(f'<mesh name="{m}" file="{m}.obj"/>' for m in CAR_MESHES)
    # the hall floor is 0.5 mm below the road and also carries the wheels: ray casting misses a few spots of the road mesh
    xml = f"""<mujoco model="ur_vla"><option timestep="{car.DT}" gravity="0 0 -9.81" integrator="Euler"/>
<visual><headlight ambient=".5 .5 .5" diffuse="0 0 0" specular="0 0 0"/></visual>
<asset><texture name="road" type="2d" file="road.png"/><material name="road" texture="road"/>
<texture name="grid" type="2d" builtin="checker" rgb1=".62 .62 .58" rgb2=".52 .52 .49" width="512" height="512"/>
<material name="grid" texture="grid" texrepeat="60 60"/><mesh name="road" file="road.obj"/>{meshes}</asset>
<worldbody><light directional="true" dir="-0.505 0.505 -0.707" diffuse=".8 .8 .8" castshadow="false"/>
<geom name="road" type="mesh" mesh="road" group="0" material="road" contype="0" conaffinity="0"/>
<geom name="floor" type="plane" size="60 60 .1" pos="0 0 {tracks.ROAD_Z - 0.0005}" material="grid" group="0" contype="0" conaffinity="0"/>
{tracks.walls_xml(track)}
<body name="partner" mocap="true" pos="0 0 -5">{re.sub('rgba="[^"]*"', 'rgba=".85 .12 .1 1"', car_geoms(4), count=len(CAR_MESHES))}</body>
<body name="car" pos="0 0 .3"><freejoint name="root"/>
<inertial pos="0 0 0" mass="{car.SPEC["mass"]}" diaginertia="{_vec(car.SPEC["inertia_diag"])}"/>{car_geoms(3)}
<camera name="front" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" fovy="{cam.vfov_deg}" xyaxes="0 -1 0 {up[0]:.6f} {up[1]:.6f} {up[2]:.6f}"
 resolution="{cam.width} {cam.height}"/><site name="imu" pos="0 0 0"/></body></worldbody>
<sensor><gyro name="gyro" site="imu"/></sensor></mujoco>"""
    files = {f"{m}.obj": (tracks.ASSETS / "car" / f"{m}.obj").read_bytes() for m in CAR_MESHES}
    files["road.png"] = (tracks.ASSETS / "road.png").read_bytes()
    files["road.obj"] = tracks.road_obj(track).encode()
    return mujoco.MjModel.from_xml_string(xml, files)


@wp.kernel
def record_k(sensors: wp.array2d[float], wheels: wp.array2d[float], j: int, out: wp.array3d[float]):
    w = wp.tid()
    out[w, j, 0] = 0.25 * (wheels[w, 0] + wheels[w, 1] + wheels[w, 2] + wheels[w, 3])
    out[w, j, 1] = sensors[w, 2]


@wp.kernel
def show_partner_k(qpos: wp.array2d[float], visible: wp.array[int], body: int, pos: wp.array2d[wp.vec3], quat: wp.array2d[wp.quat]):
    w = wp.tid()
    j = w + 1 - 2 * (w % 2)
    if visible[j] == 1:
        pos[w, body] = wp.vec3(qpos[j, 0], qpos[j, 1], qpos[j, 2])
        quat[w, body] = wp.quat(qpos[j, 3], qpos[j, 4], qpos[j, 5], qpos[j, 6])
    else:
        pos[w, body] = wp.vec3(0.0, 0.0, -5.0)
        quat[w, body] = wp.quat(1.0, 0.0, 0.0, 0.0)


def rotation(q):
    w, x, y, z = q.unbind(-1)
    m = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]  # fmt: skip
    return torch.stack(m, -1).reshape(*q.shape[:-1], 3, 3)


class PairEnv:
    def __init__(self, track, n, pairs=True, render=True, record_graph=True):
        """pairs: partners see each other; render: camera images; record_graph: False if the GPU driver cannot capture graphs"""
        assert n % 2 == 0, "worlds come in pairs"
        wp.config.quiet = True
        wp.init()
        self.n, self.device, self.render = n, torch.device("cuda:0"), render
        self.track = t = tracks.load(track)
        self.model = mjm = build_model(t)
        data = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, data)
        self.m = mjw.put_model(mjm)
        self.d = mjw.put_data(mjm, data, nworld=n, nconmax=4, njmax=8)
        self.body = mjm.body("car").id
        self._partner_id = int(mjm.body("partner").mocapid[0])

        def z(*shape, dtype=float):
            return wp.zeros(shape, dtype=dtype)

        nb = car.NB
        self.car_state = dict(k=z(n, dtype=int), dbuf=z(n, nb), cbuf=z(n, nb), df=z(n), sp=z(n), integ=z(n), vw=z(n, 4), spin=z(n, 4),
                              e=z(n, 4, 2), heave=z(n, 4), fz=z(n, 4), fsum=z(n, dtype=wp.vec3), tx=z(n, 4))  # fmt: skip
        self._cmd_speed, self._cmd_steer = z(n), z(n)
        self._org, self._dir, self._nrm = (z(n, 4, dtype=wp.vec3) for _ in range(3))
        self._dist, self._geom, self._peaks = z(n, 4), z(n, 4, dtype=int), z(n, 3)
        self._exclude = wp.array([self.body] * 4, dtype=int)
        self._params = wp.array(np.tile(car.suspension_row(), (n, 1)), dtype=float)
        self._road_only = mjw._src.types.vec6(1, 0, 0, 0, 0, 0)
        cam = TRAINING_CAMERA
        kw = dict(nworld=n, render_depth=False)
        self._rays = mjw.create_render_context(mjm, cam_res=(1, 1), render_rgb=False, cam_active=[False], enabled_geom_groups=[0], **kw)
        if render:
            self._view = mjw.create_render_context(
                mjm, cam_res=(cam.width, cam.height), render_rgb=True, cam_active=[True], enabled_geom_groups=[0, 1, 3, 4],
                use_shadows=False, background_color=(0.6, 0.7, 0.9, 1.0), **kw
            )  # fmt: skip
            self._rgb = wp.zeros((n, cam.height, cam.width), dtype=wp.vec3)
            self._rgb_t = wp.to_torch(self._rgb)
        self._record = z(n, car.SUBSTEPS, 2)
        self._record_t = wp.to_torch(self._record)
        self._visible = wp.array(np.full(n, int(pairs), np.int32), dtype=int)
        self.visible = wp.to_torch(self._visible)  # 0 hides a car from its partner
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self._state_t = [wp.to_torch(a) for a in self.car_state.values()]
        self._steer_t, self._speed_t = wp.to_torch(self._cmd_steer), wp.to_torch(self._cmd_speed)

        def line(a):
            return torch.tensor(a, dtype=torch.float32, device=self.device)

        self.cx, self.cy, self.cyaw, self.curvature = line(t.x), line(t.y), line(t.yaw), line(t.curvature)
        self.points, self.ds, self.length = len(t.s), t.step, t.length
        self.partner = torch.arange(n, device=self.device) ^ 1
        self._near = torch.zeros(n, dtype=torch.long, device=self.device)  # nearest centre line point
        self._laps = torch.zeros(n, dtype=torch.long, device=self.device)
        self._start = torch.zeros(n, device=self.device)
        self._substep = 0
        self._wheel_speed = torch.zeros(n, device=self.device)
        self._physics_graph = self._view_graph = None
        self._physics()
        self._look()
        wp.synchronize()
        if record_graph:
            with wp.ScopedCapture() as c:
                self._physics()
            self._physics_graph = c.graph
            with wp.ScopedCapture() as c:
                self._look()
            self._view_graph = c.graph

    # ------------------------------------------------------------------ simulation
    def _physics(self):
        c, d = self.car_state, self.d
        for j in range(car.SUBSTEPS):
            wp.launch(car.ray_org, dim=(self.n, 4), inputs=[d.xpos, d.xmat, self.body, self._org, self._dir, self._params])
            mjw.rays(self.m, d, self._org, self._dir, self._road_only, True, self._exclude, self._dist, self._geom, self._nrm, self._rays)
            wp.launch(
                car.car_step, dim=self.n,
                inputs=[d.xpos, d.xmat, d.qvel, self.body, self._dist, self._nrm, self._cmd_speed, self._cmd_steer, c["k"], c["dbuf"],
                        c["cbuf"], c["df"], c["sp"], c["integ"], c["vw"], c["spin"], c["e"], c["heave"], c["fz"], c["fsum"],
                        d.xfrc_applied, self._params, c["tx"], self._peaks],
            )  # fmt: skip
            mjw.step(self.m, d)
            wp.launch(record_k, dim=self.n, inputs=[d.sensordata, c["vw"], j, self._record])

    def _look(self):
        d = self.d
        wp.launch(show_partner_k, dim=self.n, inputs=[d.qpos, self._visible, self._partner_id, d.mocap_pos, d.mocap_quat])
        mjw.kinematics(self.m, d)
        if self.render:
            mjw.camlight(self.m, d)
            mjw.refit_bvh(self.m, d, self._view)
            mjw.render(self.m, d, self._view)
            mjw.get_rgb(self._view, 0, self._rgb)

    def _run(self, graph, function):
        torch.cuda.synchronize()
        if graph is not None:
            wp.capture_launch(graph)
        else:
            function()
        wp.synchronize()

    def step(self, steer, speed, look=True) -> Obs:
        """steer [rad], speed [m/s] for 50 ms. look=False skips the camera (image None)."""
        self._steer_t.copy_(torch.as_tensor(steer, dtype=torch.float32, device=self.device))
        self._speed_t.copy_(torch.as_tensor(speed, dtype=torch.float32, device=self.device))
        self._run(self._physics_graph, self._physics)
        # wheel speed is a 50 Hz sensor (every 10th physics step): keep the latest sample
        due = [j for j in range(car.SUBSTEPS) if (self._substep + j + 1) % 10 == 0]
        self._wheel_speed = self._record_t[:, due[-1], 0].clone()
        self._substep += car.SUBSTEPS
        return self.observe(look)

    def observe(self, look=True) -> Obs:
        image = None
        if look:
            image = self.look()
        return Obs(image, self._wheel_speed, self._record_t[:, -1, 1].clone(), self.truth())

    def look(self):
        self._run(self._view_graph, self._look)
        return (self._rgb_t.clamp(0, 1) * 255).to(torch.uint8) if self.render else None

    def place(self, station, lateral, heading_error, ids=None) -> Obs:
        """Put cars at rest: station along the track [m], lateral offset [m, + = left], heading error [rad]."""
        ids = np.arange(self.n) if ids is None else np.asarray(ids)
        t, it = self.track, torch.as_tensor(ids, device=self.device)
        station = np.asarray(station, float) % self.length
        i = np.round(station / self.ds).astype(int) % self.points
        yaw = t.yaw[i] + heading_error
        q = np.zeros((len(ids), 7))
        q[:, 0], q[:, 1] = t.x[i] - np.sin(t.yaw[i]) * lateral, t.y[i] + np.cos(t.yaw[i]) * lateral
        q[:, 2], q[:, 3], q[:, 6] = tracks.ROAD_Z + car.COM[2] + 0.003, np.cos(yaw / 2), np.sin(yaw / 2)
        self.qpos[it, :7] = torch.tensor(q, dtype=torch.float32, device=self.device)
        self.qvel[it] = 0
        for name in ("qacc_warmstart", "qacc", "xfrc_applied", "qfrc_applied"):
            wp.to_torch(getattr(self.d, name))[it] = 0
        for a in [*self._state_t, self._steer_t, self._speed_t, self._laps]:
            a[it] = 0
        self._near[it] = torch.as_tensor(i, device=self.device)
        self._start[it] = torch.tensor(station, dtype=torch.float32, device=self.device)
        self._wheel_speed = self._wheel_speed.clone()
        self._wheel_speed[it] = 0
        self._record_t[it] = 0
        if len(ids) == self.n:
            self._substep = 0
        torch.cuda.synchronize()
        mjw.kinematics(self.m, self.d)
        return self.observe()

    # ------------------------------------------------------------------ truth (expert and scoring only)
    def truth(self):
        q = self.qpos[:, :7]
        p, r = q[:, :3], rotation(q[:, 3:7])
        v = torch.einsum("nji,nj->ni", r, self.qvel[:, :3])
        i = (self._near[:, None] + torch.arange(-80, 400, device=self.device)[None]) % self.points  # search near the last point
        near = i.gather(1, ((self.cx[i] - p[:, :1]) ** 2 + (self.cy[i] - p[:, 1:2]) ** 2).argmin(1, keepdim=True))[:, 0]
        jump, half = near - self._near, self.points // 2
        self._laps += (jump < -half).long() - (jump > half).long()
        self._near = near
        yaw_c = self.cyaw[near]
        lateral = -(p[:, 0] - self.cx[near]) * torch.sin(yaw_c) + (p[:, 1] - self.cy[near]) * torch.cos(yaw_c)
        done = torch.zeros(self.n, dtype=torch.long, device=self.device)
        done[r[:, 2, 2] < 0.3] = ROLLED_OVER
        done[p[:, 2] < tracks.ROAD_Z - 0.3] = FELL
        done[lateral.abs() > OFF_TRACK_AT] = OFF_TRACK
        driven = near.float() * self.ds + self._laps.float() * self.length - self._start
        driven = torch.where(driven < -self.length / 2, driven + self.length, driven)
        return dict(pos=p.clone(), quat=q[:, 3:7].clone(), yaw=torch.atan2(r[:, 1, 0], r[:, 0, 0]), forward_speed=v[:, 0], point=near.clone(),
                    station=near.float() * self.ds, driven=driven, lateral=lateral, done=done)  # fmt: skip

    def pair_truth(self, truth):
        """gap: how far the partner is ahead along the track [m, centre to centre, negative = behind]; hit: footprints overlap"""
        length, j = self.length, self.partner
        ds = truth["station"][j] - truth["station"]
        ds = torch.remainder(ds + length / 2, length) - length / 2
        d = truth["pos"][j, :2] - truth["pos"][:, :2]

        def axes(y):
            return torch.stack([y.cos(), y.sin()], -1), torch.stack([-y.sin(), y.cos()], -1)

        def dot(a, b):
            return (a * b).sum(-1)

        (fa, la), (fb, lb) = axes(truth["yaw"]), axes(truth["yaw"][j])
        overlap = torch.full((self.n,), 1e9, device=self.device)  # separating axis test of two rectangles
        for a in (fa, la, fb, lb):
            reach = CAR_LENGTH / 2 * (dot(a, fa).abs() + dot(a, fb).abs()) + CAR_WIDTH / 2 * (dot(a, la).abs() + dot(a, lb).abs())
            overlap = torch.minimum(overlap, reach - dot(d, a).abs())
        there = self.visible[j] == 1
        gap = torch.where(there, ds, torch.full_like(ds, NO_CAR))
        return dict(gap=gap, lateral=truth["lateral"][j], bearing=torch.atan2(d[:, 1], d[:, 0]) - truth["yaw"], hit=(overlap > 0) & there)
