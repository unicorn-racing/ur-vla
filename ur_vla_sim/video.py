"""Demo video from an evaluation log.

    python -m ur_vla_sim.video runs/vla_duo_bean_s0.npz duo.mp4 --car 0 --seconds 40

Left: the picture the model got, with its plan. Right: a view from behind, for people only. Below: the instruction and the
reasoning the model wrote for exactly this picture.
"""

import argparse
import json
import math
import subprocess
import textwrap

import numpy as np


class Writer:
    def __init__(self, path, width, height, fps=20):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", path]  # fmt: skip
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def add(self, image):
        self.p.stdin.write(np.asarray(image, np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def between(a, b, u):
    """Pose between two logged ones (position linear, rotation normalised linear)."""
    q = a * (1 - u) + b * u * np.r_[np.ones(3), np.full(4, 1 if a[3:] @ b[3:] > 0 else -1)]
    q[3:] /= np.linalg.norm(q[3:])
    q[:3] = a[:3] * (1 - u) + b[:3] * u
    return q


def main():
    import mujoco
    import torch
    from PIL import Image, ImageDraw

    from ur_vla.draw import draw_plan, font
    from ur_vla.interface import Plan

    from .env import PairEnv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("out")
    ap.add_argument("--car", type=int, default=0)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=40)
    a = ap.parse_args()
    with np.load(a.log) as z:
        log = {k: z[k] for k in z.files}
    info, w, other = json.loads(str(log["summary"])), a.car, a.car ^ 1
    pairs = info["scenario"] != "solo"
    rows = np.nonzero((log["t"] >= a.start) & (log["t"] < a.start + a.seconds) & log["alive"][:, w])[0]
    env = PairEnv(info["track"], 2, pairs=pairs)
    width, height, vw, vh = 1280, 720, 640, 400
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = vw, vh
    renderer, data = mujoco.Renderer(env.model, vh, vw), mujoco.MjData(env.model)
    cam, opt, azimuth = mujoco.MjvCamera(), mujoco.MjvOption(), None
    opt.geomgroup[:] = 1
    line = np.c_[env.track.x, env.track.y][::10]
    low, high = line.min(0) - 1, line.max(0) + 1
    zoom = min(200 / (high - low)[0], 130 / (high - low)[1])

    def on_map(p):
        return 1062 + (p[0] - low[0]) * zoom, 700 - (p[1] - low[1]) * zoom

    video = Writer(a.out, width, height)
    for i, j in zip(rows[:-1], rows[1:]):
        pose, nxt, text = log["pose"][i], log["pose"][j], str(log["text"][i, w])
        env.qpos[:, :7] = torch.tensor(np.stack([pose[w], pose[other] if pairs else pose[w]]), dtype=torch.float32, device=env.device)
        view = env.look()[0].cpu().numpy()
        plan = Plan(text, log["waypoints"][i, w], float(log["speed"][i, w]))
        left = draw_plan(view, plan).resize((vw, vh), Image.BICUBIC)
        base = Image.new("RGB", (width, height), (16, 18, 24))
        base.paste(left, (0, 0))
        d = ImageDraw.Draw(base)
        d.text((10, 8), "front camera = model input", font=font(15), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((20, vh + 12), "INSTRUCTION (input)", font=font(15), fill=(120, 190, 255))
        d.text((20, vh + 32), str(log["instructions"][w]), font=font(24), fill=(255, 255, 255))
        d.text((20, vh + 74), "REASONING (written by the model for this picture)", font=font(15), fill=(255, 200, 80))
        for q, s in enumerate(textwrap.wrap(text or "(no text)", 78)[:5]):
            d.text((20, vh + 96 + 34 * q), s, font=font(26), fill=(255, 240, 200))
        how = "measured computing time" if info["measured"] else f"decides every {info['period']:.2f} s, plan {info['delay']:.2f} s late"
        foot = f"simulation, {how}   speed {log['own_speed'][i, w]:.1f} m/s   target {plan.speed:.1f} m/s   t {log['t'][i]:.1f} s"
        d.text((20, height - 26), foot, font=font(15), fill=(150, 155, 165))
        d.line([on_map(p) for p in [*line, line[0]]], fill=(110, 115, 125), width=5)
        for q, colour in ([(other, (235, 60, 50))] if pairs else []) + [(w, (90, 220, 120))]:
            x, y = on_map(pose[q][:2])
            d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colour)
        steps = max(1, round((log["t"][j] - log["t"][i]) * 20))
        for u in np.arange(steps) / steps:
            data.qpos[:7] = between(pose[w], nxt[w], u)
            if pairs:
                p = between(pose[other], nxt[other], u)
                data.mocap_pos[0], data.mocap_quat[0] = p[:3], p[3:]
            mujoco.mj_forward(env.model, data)
            q0, qx, qy, qz = data.qpos[3:7]
            yaw = math.degrees(math.atan2(2 * (q0 * qz + qx * qy), 1 - 2 * (qy**2 + qz**2)))
            azimuth = yaw if azimuth is None else azimuth + ((yaw - azimuth + 180) % 360 - 180) * 0.12
            ahead = 0.6 * np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0])
            cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = data.qpos[:3] + ahead, azimuth, -30, 3.4
            renderer.update_scene(data, cam, opt)
            right = Image.fromarray(renderer.render())
            ImageDraw.Draw(right).text(
                (10, 8),
                "view from behind (not seen by the model)",
                font=font(15),
                fill=(255, 255, 255),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
            base.paste(right, (vw, 0))
            video.add(base)
    video.close()
    print("saved", a.out)


if __name__ == "__main__":
    main()
