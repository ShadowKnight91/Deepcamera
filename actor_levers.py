"""
actor_levers.py -- test-time token fitting (TTF), an object-level lever only
the compositional refiner can use (24 Nov 2026, PUSH (d) in
new_weekly_plan.txt). The object-reference decoder, the other one, is a branch
of prov_decoder.ProvenanceDecoder.

Per image, an offset to each actor's appearance tokens (the asset encoder's
output) is fitted so the refiner redraws the SOURCE view at a zero move with
every actor's box blanked out of the ControlNet image -- the actor-blank
objective R1 was trained with, at test time. The fitted offsets then render
the target view (pipeline2_provenance._ttf_offsets, --actor_ttf_steps).

The actor view prior that also lived here was DELETED on 25 Nov, on the
user's word: it overfit CARLA. Pasted into the decoder's input it scored
-0.02 per actor on CARLA val and -0.22 on real static people (nuScenes mini).
"""
from __future__ import annotations

import contextlib
import logging
import math
from typing import Optional

import numpy as np
import torch

log = logging.getLogger("actor_levers")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


@contextlib.contextmanager
def token_offsets(composer, delta: Optional[torch.Tensor]):
    """While active, the composer's asset encoder adds `delta` ((A, n_tok, C),
    one frame) to its tokens -- the appearance code, before layout, depth
    rank and the transformer, so the same offset serves any camera."""
    if delta is None:
        yield
        return
    enc = composer.asset_encoder
    orig = enc.forward

    def fwd(crops, class_id, pose):
        out = orig(crops, class_id, pose)
        n = out.shape[0] // delta.shape[0]
        return out + delta.to(out.dtype).repeat(n, 1, 1)
    enc.forward = fwd
    try:
        yield
    finally:
        enc.forward = orig


def blank_all_actors(cond: torch.Tensor, assets: dict) -> torch.Tensor:
    """Every actor's box in the ControlNet image made a hole of its class --
    blank_actor_regions' rule for one actor, applied to all of them."""
    out = cond.clone()
    _B, _c, H, W = out.shape
    box = assets["tgt_box"][0].float().cpu()
    cls = assets["class_id"][0].cpu()
    for a in range(int(assets["n_actors"][0])):
        x0, y0, x1, y1 = (float(v) for v in box[a])
        px0, py0 = max(0, int(math.floor(x0 * W))), max(0, int(math.floor(y0 * H)))
        px1, py1 = min(W, int(math.ceil(x1 * W))), min(H, int(math.ceil(y1 * H)))
        c = int(cls[a])
        if px1 <= px0 or py1 <= py0 or c not in (0, 1):
            continue
        out[0, 0:3, py0:py1, px0:px1] = 0.0
        out[0, 3, py0:py1, px0:px1] = 1.0
        out[0, 4:, py0:py1, px0:px1] = 0.0
        out[0, 4 + c + 1, py0:py1, px0:px1] = 1.0
    return out


def fit_actor_tokens(b: dict, cond0: torch.Tensor, delta0: torch.Tensor, assets0: dict,
                     src_rgb: np.ndarray, steps: int = 40, lr: float = 5e-3,
                     l2: float = 1e-2, t_lo: int = 50, t_hi: int = 600,
                     seed: int = 0) -> Optional[torch.Tensor]:
    """The per-actor token offsets (A, n_tok, C) for one frame: `steps` of Adam
    on the noise-prediction loss of the SOURCE photo at a zero move
    (cond0 / delta0 / assets0 from the zero-move render), every actor blanked
    out of the ControlNet image, the loss on the latent cells of the actors'
    boxes only. None when the frame has no actor."""
    import pipeline2_compositional as pcomp
    n = int(assets0["n_actors"][0])
    if n == 0 or steps <= 0:
        return None
    dev, wd, slc = b["device"], b["wd"], b["slc"]
    vae, sched, composer = b["vae"], b["sched"], b["composer"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        x = torch.from_numpy(src_rgb).permute(2, 0, 1)[None].float().div(127.5).sub(1.0)
        x0 = vae.encode(x.to(dev, vae.dtype)).latent_dist.mean * vae.config.scaling_factor
        x0 = x0.to(wd)
    condb = blank_all_actors(cond0, assets0)
    h, w = x0.shape[-2:]
    m = torch.zeros(1, 1, h, w, device=dev)
    box = assets0["tgt_box"][0].float()
    for a in range(n):
        x0b, y0b, x1b, y1b = (float(v) for v in box[a])
        cx0, cy0 = max(0, int(math.floor(x0b * w)) - 1), max(0, int(math.floor(y0b * h)) - 1)
        cx1, cy1 = min(w, int(math.ceil(x1b * w)) + 1), min(h, int(math.ceil(y1b * h)) + 1)
        if cx1 > cx0 and cy1 > cy0:
            m[..., cy0:cy1, cx0:cx1] = 1.0
    if float(m.sum()) == 0:
        return None
    A, nt, C = int(slc.max_actors), int(slc.n_tok_actor), int(composer.C)
    delta = torch.zeros(A, nt, C, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    ctx = (torch.autocast(device_type=dev.type, dtype=wd) if wd != torch.float32
           else contextlib.nullcontext())
    for mod in (b["unet"], b["controlnet"], composer):
        mod.requires_grad_(False)
    losses = []
    with torch.enable_grad():
        for _ in range(steps):
            t = torch.randint(t_lo, t_hi, (1,), generator=g).to(dev)
            eps = torch.randn(x0.shape, generator=g).to(dev, x0.dtype)
            noisy = sched.add_noise(x0, eps, t)
            with token_offsets(composer, delta):
                ehs, _eu, cond_d, _cu, rk = pcomp._bundle_conditioning(b, condb, delta0, assets0)
                with ctx:
                    pred = pcomp._bundle_eps(b, noisy, t, ehs, cond_d, rk)
            err = ((pred.float() - eps.float()) ** 2 * m).sum() / (m.sum() * pred.shape[1])
            loss = err + l2 * (delta[:n] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(err))
    k = max(1, len(losses) // 4)
    log.debug(f"TTF: {n} actors, noise loss {np.mean(losses[:k]):.4f} -> {np.mean(losses[-k:]):.4f}, "
              f"|offset| {float(delta[:n].abs().mean()):.4f}")
    fit_actor_tokens.last = {"first": float(np.mean(losses[:k])), "last": float(np.mean(losses[-k:])),
                             "offset": float(delta[:n].abs().mean()), "n": n}
    return delta.detach()
