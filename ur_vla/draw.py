"""Picture for people: the model's view with its plan, and below it the instruction and the reasoning it wrote."""

import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera import project_waypoints


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def draw_plan(image, plan, scale=2):
    """Training view with the plan's waypoints as a green line."""
    im = Image.fromarray(image).resize((image.shape[1] * scale, image.shape[0] * scale), Image.BICUBIC)
    pts = [(u * scale, v * scale) for u, v in project_waypoints(plan.waypoints)] if plan else []
    if len(pts) > 1:
        ImageDraw.Draw(im).line(pts, fill=(60, 230, 120), width=3 * scale)
    return im


def draw_panel(image, plan, instruction, footer="", scale=2):
    view = draw_plan(image, plan, scale)
    w, h = view.size
    im = Image.new("RGB", (w, h + 100 * scale), (16, 18, 24))
    im.paste(view, (0, 0))
    d = ImageDraw.Draw(im)
    x, y = 8 * scale, h + 6 * scale
    d.text((x, y), "INSTRUCTION  " + instruction, font=font(9 * scale), fill=(120, 190, 255))
    y += 15 * scale
    text = plan.text if plan else ""
    for line in textwrap.wrap(text or "(no text)", 74)[:4]:
        d.text((x, y), line, font=font(12 * scale), fill=(255, 240, 200))
        y += 16 * scale
    d.text((x, h + 86 * scale), footer, font=font(8 * scale), fill=(150, 155, 165))
    return np.asarray(im)
