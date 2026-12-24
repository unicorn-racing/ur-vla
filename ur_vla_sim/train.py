"""Fine-tune SmolVLM2-500M into the racing VLA, or train the small CNN baseline.

    python -m ur_vla_sim.train models/v0 --data "data/normal_*.npz" --steps 2500
    python -m ur_vla_sim.train models/v1 --data "data/*_?.npz" --steps 2000 --init models/v0
    python -m ur_vla_sim.train models/cnn --data "data/*_?.npz" --steps 6000 --arch cnn --batch 128

All parts are trained except the word embeddings and the output layer of the language model. Loss: words of the reasoning
(cross entropy) + 5 x waypoint error + 2 x speed error (L1). Needs about 14 GB of GPU memory at --batch 32.
"""

import argparse
import glob
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from ur_vla.model import CNN, VLA

from .dataset import Frames


def batch(model, frames, rows, rng, train, a):
    """-> model inputs, waypoints, speeds"""
    n, device = len(rows), "cuda"
    mirror = rng.random(n) < 0.5 if train else np.zeros(n, bool)
    s = [frames.sample(r, rng if train else None, a.other_plan if train else 0, m) for r, m in zip(rows, mirror)]
    image = frames.images(rows, device)
    m = torch.as_tensor(mirror, device=device)[:, None, None, None]
    image = torch.where(m, image.flip(-1), image)
    if train:  # contrast and brightness
        r = 2 * torch.rand(2, n, 1, 1, 1, device=device) - 1
        image = (image.float() * (1 + 0.25 * r[0]) + 20 * r[1]).clamp(0, 255).to(torch.uint8)
    waypoints = torch.as_tensor(np.stack([x.waypoints for x in s]), dtype=torch.float32, device=device)
    speed = torch.tensor([x.speed for x in s], device=device)
    if isinstance(model, CNN):
        inputs = image, torch.tensor([x.task for x in s], device=device), torch.tensor([x.own_speed for x in s], device=device)
        return inputs, waypoints, speed
    prompts = [model.prompt_ids(x.instruction, x.own_speed) for x in s]
    texts = []
    for x in s:
        drop = a.drop_text >= 1 or (train and not x.other_plan and rng.random() < a.drop_text)
        texts.append([] if drop else model.text_ids(x.text))
    length = [len(p) + len(t) for p, t in zip(prompts, texts)]
    ids = torch.full((n, max(length)), model.end)
    for i, (p, t) in enumerate(zip(prompts, texts)):
        ids[i, : length[i]] = torch.tensor(p + t)
    # the words of a replaced plan are read, not learned
    learn_from = torch.tensor([length[i] if x.other_plan else len(prompts[i]) for i, x in enumerate(s)])
    return (image, ids.to(device), torch.tensor(length, device=device), learn_from.to(device)), waypoints, speed


def losses(model, inputs, waypoints, speed):
    if isinstance(model, CNN):
        w, v = model(*inputs)
        words = torch.zeros((), device=v.device)
    else:
        with torch.autocast("cuda", torch.bfloat16):
            words, w, v = model(*inputs)
    return words, (w - waypoints).abs().mean(), (v - speed).abs().mean()


def optimizer(model, lr):
    if isinstance(model, CNN):
        groups = [dict(params=list(model.parameters()), lr=1e-3)]
    else:
        new = [model.action_query, *model.action_head.parameters()]
        vision = list(model.vision.parameters())
        known = {id(p) for p in new + vision}
        rest = [p for p in model.parameters() if id(p) not in known and p.requires_grad]
        groups = [dict(params=rest, lr=lr), dict(params=vision, lr=lr * 0.5), dict(params=new, lr=lr * 5)]
    return torch.optim.AdamW(groups, weight_decay=0.01, fused=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="folder for the trained model")
    ap.add_argument("--data", required=True, help="files or patterns, comma separated")
    ap.add_argument("--val", default="data/val.npz")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init", help="continue from this model")
    ap.add_argument("--arch", choices=("vla", "cnn"), default="vla")
    ap.add_argument("--other-plan", type=float, default=0.15, help="share of samples with a replaced plan")
    ap.add_argument("--drop-text", type=float, default=0.15, help="share of samples without text; 1 = never any text")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    files = sorted(f for p in a.data.split(",") for f in glob.glob(p))
    frames, val = Frames(files), Frames([a.val])
    print(len(files), "files,", len(frames), "frames, validation", len(val), flush=True)
    if a.arch == "cnn":
        model = CNN().cuda()
    else:
        model = (VLA.load(a.init) if a.init else VLA.from_base()).cuda()
        for part in (model.vision, model.language):
            part.gradient_checkpointing_enable({"use_reentrant": False})
        model.language.embed_tokens.requires_grad_(False)
        model.lm_head.requires_grad_(False)
    opt = optimizer(model, a.lr)
    base = [g["lr"] for g in opt.param_groups]

    @torch.no_grad()
    def validate():
        model.eval()
        rows = np.arange(0, len(val), max(1, len(val) // 512))[:512]
        r = [torch.stack(losses(model, *batch(model, val, rows[k : k + 64], rng, False, a))).tolist() for k in range(0, len(rows), 64)]
        model.train()
        return np.mean(r, 0).round(4).tolist()

    ready = queue.Queue(6)

    def feed():  # decoding and tokenising in a second thread
        feed_rng = np.random.default_rng(a.seed + 1)
        order, at = feed_rng.permutation(len(frames)), 0
        for _ in range(a.steps):
            if at + a.batch > len(order):
                order, at = feed_rng.permutation(len(frames)), 0
            ready.put(batch(model, frames, order[at : at + a.batch], feed_rng, True, a))
            at += a.batch

    threading.Thread(target=feed, daemon=True).start()
    model.train()
    t0, recent, history = time.time(), [], []
    for k in range(a.steps):
        scale = min(1, (k + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * k / a.steps)))
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * scale
        words, w, v = losses(model, *ready.get())
        loss = words + 5 * w + 2 * v
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError(f"step {k}: loss {loss.item()}, gradient {norm.item()}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        recent.append(torch.stack([words.detach(), w.detach(), v.detach()]))
        if (k + 1) % max(100, a.steps // 10) == 0 or k + 1 == a.steps:
            now = torch.stack(recent).mean(0).tolist()
            recent = []
            history.append(dict(step=k + 1, train=now, val=validate()))
            shown = [" ".join(f"{x:.4f}" for x in history[-1][q]) for q in ("train", "val")]
            memory = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"step {k + 1}: text/waypoint/speed loss {shown[0]} | val {shown[1]} | {time.time() - t0:.0f} s, {memory:.1f} GB",
                flush=True,
            )
    out = Path(a.out)
    if a.arch == "cnn":
        from safetensors.torch import save_file

        (out / "baseline_cnn").mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / "baseline_cnn" / "model.safetensors")
    else:
        model.save(out)
    (out / "training.json").write_text(json.dumps(dict(arguments=vars(a), history=history), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
