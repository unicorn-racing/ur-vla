"""The camera the model was trained with, and how to make another camera look like it.

The model has only seen one camera: 512 x 320 pixels, 62 deg vertical field of view, pitched 15 deg down, 0.365 m above the
floor. `ViewAdapter` turns the picture of a real, calibrated camera into that view: undistort, zoom, and rotate by the pitch
difference. A rotation cannot undo a different mounting height, so mount the camera close to 0.365 m where possible.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    width: int = 512
    height: int = 320
    vfov_deg: float = 62.0
    pitch_deg: float = -15.0  # negative = looking down
    mount_height: float = 0.365  # [m] above the floor
    mount_x: float = 0.040  # [m] ahead of the rear axle

    @property
    def focal(self):
        return self.height / 2 / math.tan(math.radians(self.vfov_deg) / 2)


TRAINING_CAMERA = CameraSpec()
CAR_CENTER_X = 0.163  # [m] origin of the waypoints (centre of mass) ahead of the rear axle


def project_waypoints(waypoints, cam=TRAINING_CAMERA):
    """Waypoints on the floor -> pixels in the training view (points behind the camera are dropped)."""
    p = math.radians(cam.pitch_deg)
    c, s = math.cos(p), math.sin(p)
    out = []
    for x, y in np.asarray(waypoints):
        fwd, up = x + CAR_CENTER_X - cam.mount_x, -cam.mount_height
        depth, v = c * fwd + s * up, -s * fwd + c * up
        if depth > 0.1:
            out.append((cam.width / 2 - cam.focal * y / depth, cam.height / 2 - cam.focal * v / depth))
    return out


class ViewAdapter:
    """Resamples a calibrated camera image into the training view.

    K           3x3 intrinsics of the source image
    dist        OpenCV distortion coefficients (k1 k2 p1 p2 [k3 [k4 k5 k6]]), empty for a rectified image
    size        (width, height) of the source image
    pitch_deg   pitch of the source camera, negative = looking down
    """

    def __init__(self, K, dist, size, pitch_deg, cam=TRAINING_CAMERA):
        K = np.asarray(K, float).reshape(3, 3)
        u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
        x, y = (u - cam.width / 2) / cam.focal, (v - cam.height / 2) / cam.focal  # optical frame: x right, y down, z forward
        a = math.radians(pitch_deg - cam.pitch_deg)  # source camera looks this much higher than the training camera
        c, s = math.cos(a), math.sin(a)
        yy, zz = c * y + s, -s * y + c
        ok = zz > 0.05
        zz = np.where(ok, zz, 1.0)
        px, py = self._distort(x / zz, yy / zz, dist)
        # pixel centres are at integers in K
        self.u, self.v = K[0, 0] * px + K[0, 1] * py + K[0, 2], K[1, 1] * py + K[1, 2]
        w, h = size
        self.size = (int(w), int(h))
        self.valid = ok & (self.u >= 0) & (self.u <= w - 1) & (self.v >= 0) & (self.v <= h - 1)
        self.coverage = float(self.valid.mean())  # share of the training view the source camera can fill (rest is black)
        uu, vv = np.clip(self.u, 0, w - 1.001), np.clip(self.v, 0, h - 1.001)
        iu, iv = uu.astype(int), vv.astype(int)
        fu, fv = uu - iu, vv - iv
        i = iv * w + iu
        self._index = (i, i + 1, i + w, i + w + 1)
        weights = ((1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv)
        self._weight = [(q * self.valid).astype(np.float32)[..., None] for q in weights]

    @staticmethod
    def _distort(x, y, dist):
        d = np.zeros(8)
        dist = np.asarray(dist, float).ravel()[:8]
        d[: len(dist)] = dist
        k1, k2, p1, p2, k3, k4, k5, k6 = d
        r2 = x * x + y * y
        g = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        return x * g + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * g + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y

    def __call__(self, image):
        """uint8 RGB (h, w, 3) -> uint8 RGB in the training view"""
        if image.shape[:2] != self.size[::-1]:
            raise ValueError(f"image is {image.shape[1]}x{image.shape[0]}, the calibration is for {self.size[0]}x{self.size[1]}")
        flat = image.reshape(-1, 3)
        out = sum(flat[i] * w for i, w in zip(self._index, self._weight))
        return (out + 0.5).astype(np.uint8)


def center_crop_resize(image, cam=TRAINING_CAMERA):
    """For pictures without a calibration: crop to the training aspect ratio and resize. The geometry will be wrong."""
    from PIL import Image

    h, w = image.shape[:2]
    cw = min(w, int(h * cam.width / cam.height))
    ch = min(h, int(w * cam.height / cam.width))
    x, y = (w - cw) // 2, (h - ch) // 2
    crop = Image.fromarray(image[y : y + ch, x : x + cw])
    return np.asarray(crop.resize((cam.width, cam.height), Image.BILINEAR))
