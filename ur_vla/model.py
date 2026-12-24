"""The network: SmolVLM2-500M + 9 learned action queries + a small MLP.

    image tokens | instruction, own speed | reasoning text <end> | 9 queries  ->  8 waypoints + target speed

The language model first writes its reasoning, then the queries read image, instruction and that text in one pass.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache, StaticCache

BASE_MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
POINTS = 8  # waypoints per plan
SPACING = 0.3  # [m] between waypoints along the path
SPEED_SCALE, SPEED_OFFSET = 1.5, 0.75  # network output 0 = 0.75 m/s


def straight_line(device):
    """The plan when the network outputs zero: straight ahead."""
    x = torch.arange(1, POINTS + 1, device=device).float() * SPACING
    return torch.stack([x, torch.zeros_like(x)], -1)


class VLA(nn.Module):
    def __init__(self, backbone, tokenizer):
        """Use VLA.from_base (new model on SmolVLM2) or VLA.load (trained model)."""
        super().__init__()
        self.tokenizer = tokenizer
        self.vision, self.connector = backbone.model.vision_model, backbone.model.connector
        self.language, self.lm_head = backbone.model.text_model, backbone.lm_head
        self.base_config = backbone.config
        width = self.language.config.hidden_size
        mean = self.language.embed_tokens.weight.mean(0).detach()
        self.action_query = nn.Parameter(torch.randn(POINTS + 1, width) * 0.02 + mean)
        self.action_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512), nn.GELU(), nn.Linear(512, 2))
        nn.init.zeros_(self.action_head[-1].weight)
        nn.init.zeros_(self.action_head[-1].bias)
        self.end = tokenizer.convert_tokens_to_ids("<end_of_utterance>")
        self._before_image = self._ids("<|im_start|>User:<fake_token_around_image><global-img>")
        self._after_image = self._ids("<fake_token_around_image>")
        self._answer = self._ids("<end_of_utterance>\nAssistant:")

    # ------------------------------------------------------------------ load / save
    @classmethod
    def from_base(cls, base=BASE_MODEL, pretrained=True):
        tokenizer = AutoTokenizer.from_pretrained(base)
        kw = dict(dtype=torch.float32, attn_implementation="sdpa")
        if pretrained:
            return cls(AutoModelForImageTextToText.from_pretrained(base, **kw), tokenizer)
        return cls(AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(base), **kw), tokenizer)

    @classmethod
    def load(cls, source, dtype=torch.float32):
        """source: folder written by save(), or a Hugging Face model id."""
        from safetensors.torch import load_file

        folder = Path(source)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(snapshot_download(str(source), allow_patterns=["*.json", "*.txt", "*.safetensors"]))
        model = cls.from_base(folder / "base", pretrained=False).to(dtype)
        model.load_state_dict(load_file(folder / "model.safetensors"))
        return model

    def save(self, folder, **info):
        from safetensors.torch import save_file

        folder = Path(folder)
        (folder / "base").mkdir(parents=True, exist_ok=True)
        self.base_config.save_pretrained(folder / "base")
        self.tokenizer.save_pretrained(folder / "base")
        state = {k: v.detach().half().cpu().contiguous().clone() for k, v in self.state_dict().items()}
        save_file(state, folder / "model.safetensors", metadata={"format": "pt"})
        config = dict(model_type="ur_vla", base_model=BASE_MODEL, points=POINTS, spacing_m=SPACING, image_size=[512, 320], **info)
        (folder / "config.json").write_text(json.dumps(config, indent=1) + "\n")

    def for_inference(self, device="cuda", dtype=torch.bfloat16):
        self.to(device=device, dtype=dtype).eval()
        self.action_head.float()
        return self

    # ------------------------------------------------------------------ tokens
    def _ids(self, s):
        return self.tokenizer(s, add_special_tokens=False).input_ids

    def prompt_ids(self, instruction, speed):
        return self._after_image + self._ids(f"{instruction} Speed {speed:.1f} m/s.") + self._answer

    def text_ids(self, text):
        return self._ids(" " + text) + [self.end]

    # ------------------------------------------------------------------ parts
    def encode_image(self, image):
        """uint8 (B, 3, H, W), H and W multiples of 64 -> (B, tokens, width); 512 x 320 gives 40 tokens"""
        x = (image.float() / 255 - 0.5) / 0.5
        rows, cols = x.shape[-2] // 16, x.shape[-1] // 16
        x = x.to(self.vision.embeddings.patch_embedding.weight.dtype)
        full = torch.ones(len(x), rows, cols, dtype=torch.bool, device=x.device)
        z = self.vision(pixel_values=x, patch_attention_mask=full).last_hidden_state
        b, _, d = z.shape
        s = 4  # 4 x 4 patches -> 1 token (the pixel shuffle of SmolVLM, written so that non-square images work)
        z = z.view(b, rows // s, s, cols // s, s, d).permute(0, 1, 3, 2, 4, 5).reshape(b, rows * cols // s**2, d * s**2)
        return self.connector.modality_projection(z)

    def image_prefix(self, image):
        ids = torch.tensor(self._before_image, device=image.device)
        head = self.language.embed_tokens(ids)[None].expand(len(image), -1, -1)
        z = self.encode_image(image)
        return torch.cat([head.to(z.dtype), z], 1)

    def decode_action(self, h):
        o = self.action_head(h.float())
        waypoints = straight_line(h.device) + o[:, :POINTS].cumsum(1) * SPACING
        return waypoints, o[:, POINTS, 0] * SPEED_SCALE + SPEED_OFFSET

    # ------------------------------------------------------------------ training
    def forward(self, image, ids, length, prompt_length):
        """ids (B, M): prompt + text + <end>, right padded; length: prompt + text; prompt_length: start of the text whose
        words are trained (= length: no text loss). -> text loss, waypoints, speed"""
        b, m = ids.shape
        device, nq = ids.device, POINTS + 1
        prefix = self.image_prefix(image)
        p = prefix.shape[1]
        emb = torch.cat([self.language.embed_tokens(ids), torch.zeros(b, nq, prefix.shape[-1], device=device)], 1).to(prefix.dtype)
        at = torch.arange(m + nq, device=device)[None]
        is_query = (at >= length[:, None]) & (at < length[:, None] + nq)
        emb[is_query] = self.action_query.to(prefix.dtype).repeat(b, 1)
        used = (at < length[:, None] + nq).long()
        mask = torch.cat([torch.ones(b, p, device=device, dtype=torch.long), used], 1)
        out = self.language(inputs_embeds=torch.cat([prefix, emb], 1), attention_mask=mask, use_cache=False)
        h = out.last_hidden_state[:, p:]
        waypoints, speed = self.decode_action(h[is_query].view(b, nq, -1))
        label = (at[:, 1:m] >= prompt_length[:, None]) & (at[:, 1:m] < length[:, None])
        if label.any():
            loss = F.cross_entropy(self.lm_head(h[:, : m - 1][label]).float(), ids[:, 1:][label])
        else:
            loss = h.sum() * 0
        return loss, waypoints, speed

    # ------------------------------------------------------------------ inference, many images at once
    @torch.no_grad()
    def generate(self, image, instructions, speeds, mode="think", texts=None, max_new=80):
        """mode: "think" (write the reasoning, then act), "none" (act without text), "forced" (act on the given texts).
        image uint8 (B, 3, 320, 512) -> texts, waypoints (B, 8, 2), speeds (B,)"""
        device, b = image.device, len(image)
        with torch.autocast(device.type, torch.bfloat16):
            prefix = self.image_prefix(image)
            p = prefix.shape[1]
            seq = [self.prompt_ids(t, v) for t, v in zip(instructions, speeds)]
            if mode == "forced":
                seq = [s + self.text_ids(t) for s, t in zip(seq, texts)]
            m = max(map(len, seq))  # left padding
            ids = torch.full((b, m), self.end, device=device)
            used = torch.zeros(b, m, dtype=torch.long, device=device)
            for i, s in enumerate(seq):
                ids[i, m - len(s) :] = torch.tensor(s, device=device)
                used[i, m - len(s) :] = 1
            mask = torch.cat([torch.ones(b, p, dtype=torch.long, device=device), used], 1)
            pos = (mask.cumsum(1) - 1).clamp(min=0)
            cache = DynamicCache()

            def run(emb, mask, pos):
                o = self.language(
                    inputs_embeds=emb.to(prefix.dtype), attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True
                )
                return o.last_hidden_state

            h = run(torch.cat([prefix, self.language.embed_tokens(ids).to(prefix.dtype)], 1), mask, pos)[:, -1]
            nxt = pos[:, -1:] + 1
            words = []
            if mode == "think":
                live = torch.ones(b, dtype=torch.bool, device=device)
                for k in range(max_new):
                    t = self.lm_head(h).argmax(-1)
                    t = torch.where(live, t, torch.full_like(t, self.end))
                    words.append(t)
                    mask = torch.cat([mask, live.long()[:, None]], 1)
                    h = run(self.language.embed_tokens(t)[:, None], mask, nxt)[:, -1]
                    nxt = nxt + live.long()[:, None]
                    live = live & (t != self.end)
                    if k % 4 == 3 and not live.any():
                        break
            nq = POINTS + 1
            mask = torch.cat([mask, torch.ones(b, nq, dtype=torch.long, device=device)], 1)
            h = run(self.action_query[None].expand(b, -1, -1), mask, nxt + torch.arange(nq, device=device)[None])
        waypoints, speed = self.decode_action(h)
        if words:
            out = [s.strip() for s in self.tokenizer.batch_decode(torch.stack(words, 1), skip_special_tokens=True)]
        else:
            out = list(texts) if mode == "forced" else [""] * b
        return out, waypoints.float(), speed.float()


class FastGenerator:
    """One image at a time with low latency: fixed-size key/value cache and a compiled one-token step."""

    def __init__(self, model: VLA, max_tokens=256, compile=True):
        self.model = model.eval()
        self.device = model.action_query.device
        self.dtype = model.action_query.dtype
        self.max_tokens = max_tokens
        self.cache = StaticCache(config=model.language.config, max_cache_len=max_tokens)
        self.compiled = compile
        self._one = torch.compile(self._step, mode="reduce-overhead") if compile else self._step

    def _step(self, emb, pos):
        m = self.model
        o = m.language(inputs_embeds=emb, position_ids=pos[None], cache_position=pos, past_key_values=self.cache, use_cache=True)
        return o.last_hidden_state, m.lm_head(o.last_hidden_state[:, -1]).argmax(-1)

    def _pos(self, a, b):
        return torch.arange(a, b, device=self.device)

    @torch.no_grad()
    def __call__(self, image, instruction, speed, think=True, max_new=80):
        """image uint8 (1, 3, 320, 512) -> text, waypoints (8, 2), speed ()"""
        m = self.model
        self.cache.reset()
        ids = torch.tensor([m.prompt_ids(instruction, speed)], device=self.device)
        emb = torch.cat([m.image_prefix(image).to(self.dtype), m.language.embed_tokens(ids)], 1)
        n = emb.shape[1]
        max_new = min(max_new, self.max_tokens - n - POINTS - 1)
        _, token = self._step(emb, self._pos(0, n))
        words = []
        for _ in range(max_new if think else 0):
            t = token.item()
            words.append(t)
            token = token.clone()
            if self.compiled:
                torch.compiler.cudagraph_mark_step_begin()
            _, token = self._one(m.language.embed_tokens(token)[None], self._pos(n, n + 1))
            n += 1
            if t == m.end:
                break
        h, _ = self._step(m.action_query[None], self._pos(n, n + POINTS + 1))
        waypoints, v = m.decode_action(h)
        return m.tokenizer.decode(words, skip_special_tokens=True).strip(), waypoints[0].float(), v[0].float()


class CNN(nn.Module):
    """Baseline: same data and action format, a small network, the instruction as a number, no text."""

    def __init__(self):
        super().__init__()

        def conv(i, o, stride=2):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.BatchNorm2d(o), nn.ReLU())

        self.features = nn.Sequential(
            conv(3, 32), conv(32, 64), conv(64, 96), conv(96, 128), conv(128, 128, 1), nn.AdaptiveAvgPool2d((5, 8)), nn.Flatten()
        )
        self.head = nn.Sequential(nn.Linear(128 * 40 + 13, 256), nn.ReLU(), nn.Linear(256, 2 * POINTS + 1))

    def forward(self, image, task, speed):
        x = F.interpolate(image.float() / 255 - 0.5, (160, 256), mode="area")
        o = self.head(torch.cat([self.features(x), F.one_hot(task, 12).float(), speed[:, None]], 1))
        waypoints = straight_line(o.device) + o[:, :-1].view(-1, POINTS, 2).cumsum(1) * SPACING
        return waypoints, o[:, -1] * SPEED_SCALE + SPEED_OFFSET
