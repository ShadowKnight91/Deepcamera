"""
prov_decoder.py -- keep what the camera saw at full resolution (23 Nov 2026).

WHY. Both refiners decode through Stable Diffusion 1.5's autoencoder, whose
latent is 8x smaller than the image: a scored person (median 40 px tall) is
about five latent cells. Whatever the refiner does, its output passes through
that bottleneck, so the fine detail of people, cars and texture is redrawn
rather than kept. The coarse render already holds the source photo's actual
pixels for everything the camera saw. On real photos the refiners lose 1.9 dB
to it on people (nuScenes, 23 Nov); the autoencoder alone takes a 33.5 dB
copy of a person to 19.5 dB (46 photos, 14 Nov).

WHAT. ProvenanceDecoder is SD's decoder with a second input: the refiner's
conditioning image (coarse RGB, hole mask, one-hot segmentation; [0, 1]) at
full resolution. A small CNN encodes it, and its features are added into the
decoder after the middle block and after each up block (1/8, 1/4, 1/2, 1/1,
1/1 of the image) through zero-initialised 1x1 convolutions. A per-pixel gate
can also copy the coarse render's pixel outright, behind a zero-initialised
scale. At initialisation it IS SD's decoder (check: bit-identical). Trained on
CARLA train pairs against the true target, it learns where the render's
pixels are right and keeps them, and where they are not (holes, splat
cracks, billboard edges) it leaves the refiner's latent in charge.

Works for any refiner that decodes SD 1.5 latents; attach() hangs it on the
autoencoder object and decode_latents() is what the samplers call.

Modes:
  check     zero-init equivalence with vae.decode, and a training step
  prepare   CARLA pairs -> <out>/<split>/<sample>.npz (target, coarse, hole,
            seg, sky, the target's latent); ground-truth geometry, the
            front-end given by --amodal_completer
  train     the decoder on prepared pairs (L1 + VGG perceptual, random crops,
            latents perturbed so the decoder does not trust them blindly)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

log = logging.getLogger("prov_decoder")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

N_SEG = 8                     # RefinementUNet.N_CATEGORIES: the cond image's one-hot classes
COND_CH = 3 + 1 + N_SEG       # pipeline2_controlnet.CONDITIONING_CHANNELS


def _zero_conv(cin: int, cout: int) -> nn.Conv2d:
    c = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(c.weight)
    nn.init.zeros_(c.bias)
    return c


class _Res(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.a = nn.Conv2d(ch, ch, 3, padding=1)
        self.b = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


class CondBranch(nn.Module):
    """The conditioning image at 1/1, 1/2, 1/4 and 1/8 of its size."""

    def __init__(self, in_ch: int = COND_CH, width=(64, 128, 256, 256)):
        super().__init__()
        w1, w2, w4, w8 = width
        self.stem = nn.Sequential(nn.Conv2d(in_ch, w1, 3, padding=1), _Res(w1))
        self.d2 = nn.Sequential(nn.Conv2d(w1, w2, 3, stride=2, padding=1), _Res(w2))
        self.d4 = nn.Sequential(nn.Conv2d(w2, w4, 3, stride=2, padding=1), _Res(w4))
        self.d8 = nn.Sequential(nn.Conv2d(w4, w8, 3, stride=2, padding=1), _Res(w8))
        self.width = width

    def forward(self, c):
        f1 = self.stem(c)
        f2 = self.d2(f1)
        f4 = self.d4(f2)
        f8 = self.d8(f4)
        return f1, f2, f4, f8


class ActorRefBranch(nn.Module):
    """OBJECT-REFERENCE DECODING (24 Nov; only the compositional method can
    feed it). For every actor, the decoder's full-resolution features inside
    its target box (RoIAlign to roi x roi) cross-attend to the actor's OWN
    source crop (the refiner's whole crop: RGB*alpha + alpha, 64 px -> 16 x 16
    tokens). The result is pasted back into the box through a
    zero-initialised 1x1 conv, so the branch starts out doing nothing. It can
    fetch an actor's texture where the warp put it slightly wrong -- what the
    scene-level decoder, which copies the warped pixel in place, cannot."""

    def __init__(self, feat_ch: int, dim: int = 128, roi: int = 24, heads: int = 4):
        super().__init__()
        self.roi = roi
        self.enc = nn.Sequential(nn.Conv2d(4, 64, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(64, dim, 3, stride=2, padding=1), _Res(dim),
                                 nn.Conv2d(dim, dim, 3, stride=2, padding=1), _Res(dim))
        self.ref_pos = nn.Parameter(torch.randn(1, 256, dim) * 0.02)
        self.q_in = nn.Conv2d(feat_ch, dim, 1)
        self.q_pos = nn.Parameter(torch.randn(1, roi * roi, dim) * 0.02)
        self.box_mlp = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.nq, self.nk, self.nm = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.out = _zero_conv(dim, feat_ch)

    def forward(self, feat: torch.Tensor, obj: dict) -> torch.Tensor:
        from torchvision.ops import roi_align
        B, C, H, W = feat.shape
        idx = obj["valid"].nonzero()
        if idx.numel() == 0:
            return feat
        bi, ai = idx[:, 0], idx[:, 1]
        boxes = obj["box_px"][bi, ai].to(feat.device, torch.float32)        # (N, 4) x0 y0 x1 y1
        rois = torch.cat([bi[:, None].to(boxes), boxes], 1)
        q = roi_align(feat.float(), rois, output_size=(self.roi, self.roi), spatial_scale=1.0,
                      sampling_ratio=2, aligned=True).to(feat.dtype)
        N = q.shape[0]
        wh = torch.stack([(boxes[:, 2] - boxes[:, 0]) / W, (boxes[:, 3] - boxes[:, 1]) / H,
                          (boxes[:, 0] + boxes[:, 2]) / (2 * W), (boxes[:, 1] + boxes[:, 3]) / (2 * H)], 1)
        q = self.q_in(q).flatten(2).transpose(1, 2) + self.q_pos + self.box_mlp(wh.to(q.dtype))[:, None]
        crops = obj["crops"][bi, ai].to(feat.device, q.dtype)
        k = self.enc(crops).flatten(2).transpose(1, 2) + self.ref_pos   # (N, 256, dim)
        kn = self.nk(k)
        h = q + self.attn(self.nq(q), kn, kn, need_weights=False)[0]
        h = h + self.mlp(self.nm(h))
        o = self.out(h.transpose(1, 2).reshape(N, -1, self.roi, self.roi))  # (N, C, roi, roi)
        delta = torch.zeros_like(feat)
        bl = boxes.tolist()
        for n_ in range(N):
            x0, y0, x1, y1 = bl[n_]
            xs0, xs1 = max(0, int(math.floor(x0))), min(W, int(math.ceil(x1)))
            ys0, ys1 = max(0, int(math.floor(y0))), min(H, int(math.ceil(y1)))
            if xs1 <= xs0 or ys1 <= ys0 or x1 - x0 < 1 or y1 - y0 < 1:
                continue
            gx = (torch.arange(xs0, xs1, device=feat.device, dtype=torch.float32) + 0.5 - x0) / (x1 - x0) * 2 - 1
            gy = (torch.arange(ys0, ys1, device=feat.device, dtype=torch.float32) + 0.5 - y0) / (y1 - y0) * 2 - 1
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            grid = torch.stack([xx, yy], -1)[None].to(o.dtype)
            patch = F.grid_sample(o[n_:n_ + 1], grid, mode="bilinear", align_corners=False)
            b_ = int(bi[n_])
            delta[b_:b_ + 1, :, ys0:ys1, xs0:xs1] = delta[b_:b_ + 1, :, ys0:ys1, xs0:xs1] + patch
        return feat + delta


def obj_refs_from_assets(assets: dict, H: int, W: int) -> dict:
    """The object-reference inputs from the compositional refiner's packed
    assets (batch of 1): its whole crops, its target boxes in pixels of an
    H x W output, and which slots are real."""
    crops = assets["crops"]
    if crops.shape[2] != 4:
        raise ValueError("object-reference decoding needs whole crops (actor_crop 'whole')")
    box = assets["tgt_box"].float()
    A = box.shape[1]
    n = assets["n_actors"].cpu()
    box_px = box * torch.tensor([W, H, W, H], dtype=torch.float32)
    valid = ((torch.arange(A)[None] < n[:, None]) & (box_px[..., 2] - box_px[..., 0] >= 1)
             & (box_px[..., 3] - box_px[..., 1] >= 1) & (box_px[..., 2] > 0) & (box_px[..., 0] < W)
             & (box_px[..., 3] > 0) & (box_px[..., 1] < H))
    return {"crops": crops, "box_px": box_px, "valid": valid}


class ProvenanceDecoder(nn.Module):
    """SD 1.5's post_quant_conv + decoder, plus the conditioning branch, and
    (obj_ref) the object-reference branch after the third up block."""

    def __init__(self, vae, in_ch: int = COND_CH, obj_ref: bool = False):
        super().__init__()
        import copy
        self.scaling_factor = float(vae.config.scaling_factor)
        self.post_quant_conv = copy.deepcopy(vae.post_quant_conv)
        self.decoder = copy.deepcopy(vae.decoder)
        dec = self.decoder
        chans = [dec.mid_block.resnets[-1].out_channels] + [
            ub.resnets[-1].out_channels for ub in dec.up_blocks]          # 512, 512, 512, 256, 128
        self.branch = CondBranch(in_ch)
        w1, w2, w4, w8 = self.branch.width
        # after mid (1/8), up0 (1/4), up1 (1/2), up2 (1/1), up3 (1/1)
        self.inj = nn.ModuleList([_zero_conv(w8, chans[0]), _zero_conv(w4, chans[1]),
                                  _zero_conv(w2, chans[2]), _zero_conv(w1, chans[3]),
                                  _zero_conv(w1, chans[4])])
        # the copy gate: out = dec + scale * sigmoid(gate) * (coarse - dec)
        self.gate = nn.Conv2d(w1 + chans[4], 1, 3, padding=1)
        self.copy_scale = nn.Parameter(torch.zeros(()))
        self.grad_ckpt = False
        self.in_ch = in_ch
        self.obj = ActorRefBranch(chans[3]) if obj_ref else None

    def forward(self, latents: torch.Tensor, cond: torch.Tensor,
                obj: Optional[dict] = None) -> torch.Tensor:
        """latents: (B, 4, h, w) in the diffusion latent space (scaled);
        cond: (B, C, 8h, 8w) in [0, 1]; obj: obj_refs_from_assets (the
        compositional refiner only; None = scene-level decoding). Returns
        (B, 3, 8h, 8w) in [-1, 1]."""
        dec = self.decoder
        f1, f2, f4, f8 = self.branch(cond[:, :self.in_ch].to(latents.dtype))
        x = self.post_quant_conv(latents / self.scaling_factor)
        x = dec.conv_in(x)
        run = (lambda m, *a: torch.utils.checkpoint.checkpoint(m, *a, use_reentrant=False)) \
            if (self.grad_ckpt and torch.is_grad_enabled()) else (lambda m, *a: m(*a))
        x = run(dec.mid_block, x) + self.inj[0](f8)
        feats = (f4, f2, f1, f1)
        for k, ub in enumerate(dec.up_blocks):
            x = run(ub, x)
            x = x + self.inj[k + 1](feats[k])
            if k == 2 and self.obj is not None and obj is not None:
                x = self.obj(x, obj)
        h = x
        x = dec.conv_out(dec.conv_act(dec.conv_norm_out(x)))
        coarse = cond[:, :3].to(x.dtype) * 2.0 - 1.0
        g = torch.sigmoid(self.gate(torch.cat([h, f1], dim=1)))
        return x + self.copy_scale * g * (coarse - x)


def attach(vae, path: str, device=None) -> ProvenanceDecoder:
    """Load a trained decoder and hang it on `vae` (vae.prov_decoder), where
    decode_latents finds it."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pd = ProvenanceDecoder(vae, in_ch=int(ck.get("in_ch", COND_CH)),
                           obj_ref=bool(ck.get("obj_ref", False)))
    pd.load_state_dict(ck["state_dict"])
    dev = device or next(vae.parameters()).device
    pd.to(dev, next(vae.parameters()).dtype).eval().requires_grad_(False)
    vae.prov_decoder = pd
    vae.prov_decoder_tag = ck.get("tag", "")
    log.info(f"provenance decoder {path} ({vae.prov_decoder_tag}) attached")
    return pd


def decode_latents(vae, latents: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
    """SD latents -> (B, 3, H, W) in [-1, 1]: through the provenance decoder
    when one is attached and the conditioning image is given, else vae.decode."""
    pd = getattr(vae, "prov_decoder", None)
    if pd is not None and cond is not None:
        c = cond.to(latents.device)
        if c.shape[0] != latents.shape[0]:
            c = c.expand(latents.shape[0], -1, -1, -1)
        # the object references, when the compositional sampler hung them on
        # the autoencoder for this frame (pipeline2_provenance._generate_compositional)
        obj = getattr(vae, "_obj_refs", None)
        return pd(latents.to(next(pd.parameters()).dtype), c, obj=obj)
    return vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]


# ─────────────────────────────────────────────────────────────────────────────
#  data
# ─────────────────────────────────────────────────────────────────────────────
def _cond_np(coarse: np.ndarray, hole: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """(COND_CH, H, W) float32 in [0, 1], as build_conditioning_image makes it."""
    c = np.empty((COND_CH,) + hole.shape, np.float32)
    c[:3] = coarse.transpose(2, 0, 1).astype(np.float32) / 255.0
    c[3] = hole.astype(np.float32)
    for k in range(N_SEG):
        c[4 + k] = (seg == k)
    return c


def prepare(data_dir: str, out_dir: str, split: str, n: int, completer: Optional[str],
            seed: int = 2026, pretrained_model: Optional[str] = None,
            geometry: str = "gt", geometry_cache: Optional[str] = None,
            depth_global_scale: Optional[float] = None, depth_edge_tau: Optional[float] = None,
            depth_crossfit: Optional[str] = None, seg_crossfit: Optional[str] = None,
            shard: int = 0, n_shards: int = 1, depth_dir: Optional[str] = None):
    """`geometry` "estimated" lifts each source photo from the estimators, as
    eval_all --geometry estimated does (same flags), into <out>/<split>_est;
    "gt" into <out>/<split>. --shard i --n_shards k takes every k-th sample
    from i, so k jobs can fill one folder side by side. depth_dir (25 Nov):
    another model's depth maps (flash3d_carla.py export_depth: UniDepth) in
    place of Depth Anything's -- give such pairs their own --out."""
    import pipeline2_provenance as P
    cfg = P.Config()
    P.apply_saved_frontend(cfg, {"amodal_completer": completer},
                           source=f"prov_decoder prepare ({completer})")
    est = geometry == "estimated"
    if est:
        if not geometry_cache:
            raise SystemExit("--geometry estimated needs --geometry_cache")
        cfg.real_depth_global_scale = depth_global_scale
        cfg.real_depth_edge_tau = depth_edge_tau
        cfg.depth_crossfit_dir = depth_crossfit
        cfg.seg_crossfit_dir = seg_crossfit
        cfg.depth_dir = depth_dir
    elif geometry != "gt":
        raise SystemExit(f"geometry must be gt or estimated, got {geometry!r}")
    elif depth_dir:
        raise SystemExit("--depth_dir applies to --geometry estimated only")
    vb = P.vae_only_bundle(pretrained_model)
    vae = vb.vae
    sf = float(vae.config.scaling_factor)
    # 24 Nov: the per-actor data the object-reference branch needs
    # (ActorRefBranch): the refiner's own whole crops and target boxes, as R1
    # extracts them (actor_crop "whole", 24 actors).
    import pipeline2_compositional as pcomp
    from pipeline2_carla_v2 import CoarseRenderer
    slc = pcomp.SLConfig()
    slc.actor_crop, slc.max_actors = "whole", 24
    renderer = CoarseRenderer(cfg)
    names = P.band_subset(data_dir, cfg, split, n, seed)[shard::max(1, n_shards)]
    out = Path(out_dir) / (f"{split}_est" if est else split)
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in names if not (out / f"{s}.npz").exists()]
    log.info(f"prepare: {len(names)} {split} samples ({geometry} geometry, shard {shard} of "
             f"{n_shards}), {len(names) - len(todo)} already there")
    done, t0 = 0, time.time()
    if todo:
        for batch, i, parts in P._split_iter(data_dir, cfg, 0, split, todo):
            name = batch["sample_name"][i]
            move = P._move_from_batch(batch, i, cfg)
            assets = (P.scene_from_carla_batch_estimated(batch, i, cfg, parts, geometry_cache)
                      if est else P.scene_from_carla_batch(batch, i, cfg, parts))
            coarse, hole, inst, sky, seg, outside = P.render_provenance(assets, move, with_outside=True)
            tgt = P._to_uint8(batch["tgt_rgb"][i])
            x = torch.from_numpy(tgt).permute(2, 0, 1)[None].float().div(127.5).sub(1.0)
            with torch.no_grad():
                z = vae.encode(x.to(vb.device, vb.weight_dtype)).latent_dist.mean * sf
            parsed = assets.parsed
            pinst = parsed.get("instance_map")
            pinst = (np.zeros_like(parsed["label_map"]) if pinst is None
                     else np.asarray(pinst)).astype(np.int32)
            act = pcomp.extract_actor_assets(
                assets.image, np.asarray(parsed["label_map"]).astype(np.int32), pinst,
                np.asarray(parsed["depth_map"]).astype(np.float32), move, cfg, renderer, slc)
            np.savez_compressed(out / f"{name}.npz", target=tgt, coarse=coarse,
                                hole=hole.astype(np.uint8), seg=seg.astype(np.uint8),
                                sky=sky.astype(np.uint8), latent=z[0].float().cpu().numpy().astype(np.float16),
                                a_crops=act["crops"].astype(np.float16), a_box=act["tgt_box"],
                                a_cls=act["class_id"].astype(np.int8), a_rank=act["rank"].astype(np.int8),
                                a_n=np.int32(act["n_actors"]), a_iid=act["inst_id"], a_pose=act["pose"])
            done += 1
            if done % 100 == 0:
                log.info(f"  prepare: {done}/{len(todo)} ({(time.time() - t0) / done:.2f} s each)")
    (out / f"prepare_shard{shard}of{n_shards}.json").write_text(json.dumps({
        "split": split, "n": len(names), "seed": seed, "data_dir": str(data_dir),
        "geometry": geometry, "geometry_cache": geometry_cache,
        "depth_global_scale": depth_global_scale, "depth_edge_tau": depth_edge_tau,
        "depth_crossfit": depth_crossfit, "seg_crossfit": seg_crossfit, "depth_dir": depth_dir,
        "amodal_completer_tag": getattr(cfg, "amodal_completer_tag", "") or ""}, indent=2))
    log.info(f"prepare: {split} -> {out} ({done} written)")


def prepare_real(pairs_dir: str, out_dir: str, completer: Optional[str],
                 depth_dir: Optional[str] = None, pretrained_model: Optional[str] = None,
                 n: int = 0, shard: int = 0, n_shards: int = 1):
    """27 Nov: decoder pairs from REAL photo pairs with true poses -- training
    pairs from nuscenes_pairs.py prep --exclude_scenes_from <the test pairs>,
    so no scene is shared with the test set. Each source photo is built into a
    scene as real_stereo builds it: placed on the canvas camera, lifted with
    depth_dir's depth AS IS (UniDepth's, flash3d_carla.py export_depth of these
    pairs) or, without depth_dir, Depth Anything's with real_stereo's
    calibration. The target photo is placed the same way. <out>/real/<stem>.npz
    holds CARLA prepare's fields plus "valid": the pixels a loss may use (the
    target photo's own pixels in the band, minus what moved between the two
    photos: masks/<stem>.png bit 2). n > 0: the first n pairs (a smoke test)."""
    import pipeline2_provenance as P
    import pipeline2_compositional as pcomp
    from pipeline2_carla_v2 import CoarseRenderer
    root = Path(pairs_dir)
    calib = json.loads((root / "calib.json").read_text())
    moves, intr = calib.get("moves") or {}, calib.get("intrinsics") or {}
    heights = calib.get("camera_heights_m") or {}
    cfg = P.Config()
    P.apply_saved_frontend(cfg, {"amodal_completer": completer},
                           source=f"prov_decoder prepare --pairs_dir ({completer})")
    cfg.real_depth_edge_tau = P.REAL_EDGE_TAU
    as_is = bool(depth_dir)
    if as_is:                                   # the adopted real-photo setting (25 Nov)
        cfg.real_camera_height_m = cfg.real_depth_ruler_m = cfg.real_depth_global_scale = None
        meta = json.loads((Path(depth_dir) / "export.json").read_text())
        if meta.get("pairs_tag") != P._pairs_tag(calib):
            raise SystemExit(f"{depth_dir} holds the depth of other pairs than {root}")
    else:                                       # real_stereo's defaults for Depth Anything
        cfg.real_depth_ruler_m = P.REAL_RULER_M
        cfg.real_depth_global_scale = 1.0 / float(P.REAL_FALLBACK_FACTOR)
    cfg.proxy_carve = bool(P.REAL_PROXY_CARVE)
    band = P.default_band(cfg)
    parts = P.Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    vb = P.vae_only_bundle(pretrained_model)
    vae, sf = vb.vae, float(vb.vae.config.scaling_factor)
    slc = pcomp.SLConfig()
    slc.actor_crop, slc.max_actors = "whole", 24
    renderer = CoarseRenderer(cfg)
    lefts = sorted(p for p in (root / "left").iterdir() if p.suffix.lower() in P.STEREO_SUFFIXES)
    pairs = [(p, root / "right" / p.name) for p in lefts
             if (root / "right" / p.name).is_file() and p.stem in moves and p.stem in intr]
    pairs = pairs[shard::max(1, n_shards)]
    if n and n > 0:
        pairs = pairs[:n]
    out = Path(out_dir) / "real"
    out.mkdir(parents=True, exist_ok=True)
    todo = [(lp, rp) for lp, rp in pairs if not (out / f"{lp.stem}.npz").exists()]
    log.info(f"prepare --pairs_dir: {len(pairs)} pairs from {root} (shard {shard} of {n_shards}), "
             f"{len(pairs) - len(todo)} already there; depth "
             f"{'from ' + str(depth_dir) + ' as is' if as_is else 'Depth Anything, calibrated'}")
    done, t0, kept = 0, time.time(), []
    for lp, rp in todo:
        stem = lp.stem
        l_rgb, r_rgb = P._read_photo(lp), P._read_photo(rp)
        if l_rgb is None or r_rgb is None or l_rgb.shape != r_rgb.shape:
            log.warning(f"prepare --pairs_dir: {stem} unreadable or the two sizes differ -- skipped")
            continue
        if not as_is:
            cfg.real_camera_height_m = heights.get(stem, 1.5) or None
        K = np.asarray(intr[stem], np.float64)
        canvas, parsed, _view = P.place_photo_parsed(
            l_rgb, K, cfg, band, parts, 2, depth=P._export_depth(depth_dir, stem) if as_is else None)
        assets = P._assemble(parts, parsed, canvas, cfg)
        move = P.CameraMove.from_camera_json({"move": moves[stem]})
        coarse, hole, _inst, sky, seg = P.render_provenance(assets, move)[:5]
        target, view = P.place_photo(r_rgb, K, cfg, band)
        flags = P._pair_flags(root / "masks" / f"{stem}.png", K, cfg)
        valid = view & flags["static"] if flags else view
        x = torch.from_numpy(target).permute(2, 0, 1)[None].float().div(127.5).sub(1.0)
        with torch.no_grad():
            z = vae.encode(x.to(vb.device, vb.weight_dtype)).latent_dist.mean * sf
        pp = assets.parsed
        pinst = pp.get("instance_map")
        pinst = (np.zeros_like(pp["label_map"]) if pinst is None else np.asarray(pinst)).astype(np.int32)
        act = pcomp.extract_actor_assets(
            assets.image, np.asarray(pp["label_map"]).astype(np.int32), pinst,
            np.asarray(pp["depth_map"]).astype(np.float32), move, cfg, renderer, slc)
        np.savez_compressed(out / f"{stem}.npz", target=target, coarse=coarse,
                            hole=hole.astype(np.uint8), seg=seg.astype(np.uint8),
                            sky=sky.astype(np.uint8), latent=z[0].float().cpu().numpy().astype(np.float16),
                            valid=valid.astype(np.uint8),
                            a_crops=act["crops"].astype(np.float16), a_box=act["tgt_box"],
                            a_cls=act["class_id"].astype(np.int8), a_rank=act["rank"].astype(np.int8),
                            a_n=np.int32(act["n_actors"]), a_iid=act["inst_id"], a_pose=act["pose"])
        kept.append(float(valid.mean()))
        done += 1
        if done % 100 == 0:
            log.info(f"  prepare --pairs_dir: {done}/{len(todo)} ({(time.time() - t0) / done:.2f} s each)")
    (out / f"prepare_shard{shard}of{n_shards}.json").write_text(json.dumps({
        "pairs_dir": str(root.resolve()), "pairs_tag": P._pairs_tag(calib), "n": len(pairs),
        "depth_dir": str(Path(depth_dir).resolve()) if as_is else None, "depth_as_is": as_is,
        "excluded_scenes": (calib.get("counts") or {}).get("scenes_excluded"),
        "valid_frac_mean": round(float(np.mean(kept)), 4) if kept else None,
        "amodal_completer_tag": getattr(cfg, "amodal_completer_tag", "") or ""}, indent=2))
    log.info(f"prepare --pairs_dir: -> {out} ({done} written; loss mask covers "
             f"{np.mean(kept) if kept else float('nan'):.3f} of the canvas)")


class PairSet(torch.utils.data.Dataset):
    def __init__(self, folders, crop: int = 256):
        folders = [folders] if isinstance(folders, (str, Path)) else list(folders)
        self.files = sorted(f for d in folders for f in Path(d).glob("*.npz"))
        if not self.files:
            raise SystemExit(f"no prepared pairs in {folders}")
        log.info(f"PairSet: {len(self.files)} pairs from {len(folders)} folder(s)")
        self.crop = crop

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):
        """(latent, cond, target, loss mask[, crops, boxes, valid actors]). The
        loss mask (27 Nov) is a real pair's "valid" (the target photo's own,
        static pixels), all ones for a CARLA pair."""
        d = np.load(self.files[k])
        tgt, z = d["target"], d["latent"].astype(np.float32)
        cond = _cond_np(d["coarse"], d["hole"], d["seg"])
        pm = (d["valid"].astype(np.float32) if "valid" in d.files
              else np.ones(tgt.shape[:2], np.float32))
        H, W = tgt.shape[:2]
        c = self.crop
        x = y = 0
        if c and c < H:
            y = random.randrange(0, (H - c) // 8 + 1) * 8
            x = random.randrange(0, (W - c) // 8 + 1) * 8
            tgt, cond, pm = tgt[y:y + c, x:x + c], cond[:, y:y + c, x:x + c], pm[y:y + c, x:x + c]
            z = z[:, y // 8:(y + c) // 8, x // 8:(x + c) // 8]
        t = torch.from_numpy(np.ascontiguousarray(tgt)).permute(2, 0, 1).float().div(127.5).sub(1.0)
        out = [torch.from_numpy(np.ascontiguousarray(z)), torch.from_numpy(np.ascontiguousarray(cond)), t,
               torch.from_numpy(np.ascontiguousarray(pm))[None]]
        if "a_crops" in d.files:                  # the actors, boxes in this crop's pixels
            h, w = tgt.shape[:2]
            A = d["a_crops"].shape[0]
            box = torch.from_numpy(d["a_box"].astype(np.float32)) * torch.tensor([W, H, W, H]) \
                - torch.tensor([x, y, x, y], dtype=torch.float32)
            valid = ((torch.arange(A) < int(d["a_n"])) & (box[:, 2] - box[:, 0] >= 1)
                     & (box[:, 3] - box[:, 1] >= 1) & (box[:, 2] > 0) & (box[:, 0] < w)
                     & (box[:, 3] > 0) & (box[:, 1] < h))
            out += [torch.from_numpy(d["a_crops"].astype(np.float32)), box, valid]
        return tuple(out)


# ─────────────────────────────────────────────────────────────────────────────
#  train
# ─────────────────────────────────────────────────────────────────────────────
def degrade_actor_latents(z: torch.Tensor, box_px: torch.Tensor, valid: torch.Tensor,
                          p: float = 0.8, noise: float = 0.5) -> torch.Tensor:
    """24 Nov. The target's own latent already holds every actor, so a decoder
    trained on it has nothing to fetch from the object references (the first
    local run's branch learned ~nothing: obj - prov 0.00). Inside each actor's
    box, with probability p, the latent becomes what a refiner or a misplaced
    geometry hands the decoder: either pooled 4x and blown back up plus noise
    (the actor roughly right, its detail gone), or shifted by 1-2 cells (its
    detail in the wrong place)."""
    B, C, h, w = z.shape
    zb = F.interpolate(F.avg_pool2d(z, 4, ceil_mode=True), size=(h, w), mode="nearest")
    out = z.clone()
    for b in range(B):
        for a in valid[b].nonzero().flatten().tolist():
            if random.random() >= p:
                continue
            x0, y0, x1, y1 = (box_px[b, a] / 8.0).tolist()
            cx0, cy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
            cx1, cy1 = min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            if random.random() < 0.5:
                reg = zb[b, :, cy0:cy1, cx0:cx1]
                out[b, :, cy0:cy1, cx0:cx1] = reg + noise * torch.randn_like(reg)
            else:
                dy, dx = random.choice([-2, -1, 1, 2]), random.choice([-2, -1, 0, 1, 2])
                src = torch.roll(z[b], shifts=(dy, dx), dims=(1, 2))
                out[b, :, cy0:cy1, cx0:cx1] = src[:, cy0:cy1, cx0:cx1]
    return out

def train(pairs_dir: str, out: str, steps: int = 4000, batch: int = 8, crop: int = 256,
          lr: float = 1e-4, dec_lr: float = 2e-5, latent_noise: float = 0.3,
          w_percep: float = 0.1, pretrained_model: Optional[str] = None, val_dir: Optional[str] = None,
          seed: int = 0, grad_ckpt: bool = True, log_every: int = 100, workers: int = 2,
          obj_ref: bool = False, init: Optional[str] = None, p_obj_off: float = 0.2,
          obj_lr: float = 3e-4, actor_degrade: float = 0.8):
    """obj_ref (24 Nov): with the object-reference branch, trained on the
    prepared actors; `init` starts from a trained decoder (the new branch
    starts at zero, so step 0 decodes exactly as it did). p_obj_off: the
    share of batches decoded without any actor, so the same weights also
    decode scene-level (ControlNet's case). actor_degrade: the share of
    actors whose latent is degraded in training (degrade_actor_latents)."""
    import pipeline2_provenance as P
    from pipeline2_carla_v2 import PerceptualLoss
    torch.manual_seed(seed)
    random.seed(seed)
    vb = P.vae_only_bundle(pretrained_model)
    dev = vb.device
    vae = vb.vae.float()
    pd = ProvenanceDecoder(vae, obj_ref=obj_ref).to(dev).float().train()
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        missing, unexpected = pd.load_state_dict(ck["state_dict"], strict=False)
        bad = [m for m in missing if not m.startswith("obj.")] + list(unexpected)
        if bad:
            raise SystemExit(f"--init {init} does not fit this decoder: {bad[:5]}")
        log.info(f"init from {init} ({len(missing)} new tensors, all in the object branch)")
    pd.grad_ckpt = grad_ckpt
    del vb
    branch_params = list(pd.branch.parameters()) + list(pd.inj.parameters()) + \
        list(pd.gate.parameters()) + [pd.copy_scale]
    dec_params = list(pd.decoder.parameters()) + list(pd.post_quant_conv.parameters())
    groups = [{"params": branch_params, "lr": lr}, {"params": dec_params, "lr": dec_lr}]
    if pd.obj is not None:
        groups.append({"params": list(pd.obj.parameters()), "lr": obj_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    percep = PerceptualLoss(device=str(dev)).to(dev).eval()
    ds = PairSet(pairs_dir, crop)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers,
                                     drop_last=True, persistent_workers=workers > 0)
    use_bf16 = dev.type == "cuda"
    step, t0, run = 0, time.time(), {}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    while step < steps:
        for item in dl:
            z, cond, tgt, pm = (v.to(dev) for v in item[:4])
            obj = None
            if pd.obj is not None and len(item) > 4 and random.random() >= p_obj_off:
                crops, box, valid = (v.to(dev) for v in item[4:7])
                obj = {"crops": crops, "box_px": box, "valid": valid}
            # Perturb the latent: the refiner's latents are not the target's,
            # so the decoder has to check them against the render, not copy them.
            s = torch.rand(z.shape[0], 1, 1, 1, device=dev) * latent_noise
            z = z + s * torch.randn_like(z)
            if obj is not None and actor_degrade > 0:
                z = degrade_actor_latents(z, obj["box_px"], obj["valid"], p=actor_degrade)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                x = pd(z, cond, obj=obj)
            x = x.float()
            # 27 Nov: only the pixels the loss mask keeps (a real pair: the target
            # photo's static pixels; a CARLA pair: all, so its loss is as before).
            # Outside it the prediction counts as the target for the perceptual term.
            l1 = ((x - tgt).abs() * pm).sum() / (pm.sum() * x.shape[1]).clamp_min(1.0)
            xl = torch.where(pm > 0.5, x, tgt)
            lp = percep(xl.clamp(-1, 1), tgt) if w_percep > 0 else torch.zeros((), device=dev)
            loss = l1 + w_percep * lp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pd.parameters(), 1.0)
            opt.step()
            step += 1
            for k, v in (("l1", l1), ("percep", lp), ("copy_scale", pd.copy_scale)):
                run[k] = run.get(k, 0.0) * 0.98 + float(v) * 0.02 if k in run else float(v)
            if step % log_every == 0 or step == 1:
                log.info(f"step {step}/{steps}  l1 {run['l1']:.4f}  percep {run['percep']:.4f}  "
                         f"copy_scale {run['copy_scale']:+.3f}  {(time.time() - t0) / step:.2f} s/step")
            if step >= steps:
                break
    torch.save({"state_dict": pd.state_dict(), "in_ch": pd.in_ch, "steps": steps,
                "tag": f"provdec_{Path(out).stem}", "pairs": str(pairs_dir),
                "latent_noise": latent_noise, "w_percep": w_percep, "crop": crop,
                "obj_ref": pd.obj is not None, "init": init, "p_obj_off": p_obj_off,
                "obj_lr": obj_lr, "actor_degrade": actor_degrade}, out)
    log.info(f"train: saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  evaluate: one refiner's own latents, decoded both ways
# ─────────────────────────────────────────────────────────────────────────────
def _boot_ci(vals, groups, n: int = 4000, seed: int = 0):
    """Mean and 95% interval resampling whole groups (frames)."""
    vals, groups = np.asarray(vals, float), np.asarray(groups)
    if len(vals) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    m = [vals[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return float(vals.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def evaluate(checkpoint: str, decoder: Optional[str], data_dir: str, n: int,
             split: str = "val", seed: int = 2026, steps: int = 30,
             mixed_precision: str = "bf16", completer: Optional[str] = None,
             out: Optional[str] = None, min_box: int = 28,
             ttf_steps: int = 0, ttf_lr: Optional[float] = None) -> dict:
    """Sample `checkpoint` on n `split` frames (true geometry), keep its final
    latents, and score every decoding of the SAME latents:
      sd       SD's decoder (every result before 23 Nov)
      prov     the provenance decoder, scene-level (what ControlNet can use)
      obj      + the object references (compositional checkpoint and a decoder
               with an object branch only)
    ttf_steps > 0 adds a second sample of the same frame with test-time token
    fitting: ttf_sd (SD's decoder) and ttf_best (the fullest decoding above).
    Beside the coarse render: the whole image, the seen pixels, the
    disoccluded surface and each actor (eval_all's size filter), with paired
    differences whose intervals resample frames."""
    import pipeline2_provenance as P
    from pipeline2_controlnet import build_conditioning_image
    cfg = P.Config()
    if completer:
        P.apply_saved_frontend(cfg, {"amodal_completer": completer},
                               source=f"prov_decoder evaluate ({completer})")
    bundle = P.load_bundle(checkpoint, None, mixed_precision, cfg)
    cb = getattr(bundle, "comp_bundle", None)
    vae = cb["vae"] if cb else bundle.vae
    dev = bundle.device
    sf = float(vae.config.scaling_factor)
    seen = []
    orig = vae.decode

    def capture(z, *a, **k):
        seen.append(z.detach().float().clone())
        return orig(z, *a, **k)
    vae.decode = capture
    pd = None
    if decoder:
        ck = torch.load(decoder, map_location="cpu", weights_only=False)
        pd = ProvenanceDecoder(vae, in_ch=int(ck.get("in_ch", COND_CH)),
                               obj_ref=bool(ck.get("obj_ref", False)))
        pd.load_state_dict(ck["state_dict"])
        pd = pd.to(dev).float().eval()
    comp = bundle.backend == "compositional"
    can_obj = comp and pd is not None and pd.obj is not None
    H, W = cfg.image_h, cfg.image_w

    def dec(z, cond, obj=None):
        with torch.no_grad():
            x = pd(z, cond, obj=obj)
        return ((x[0].float().clamp(-1, 1) + 1.0) * 127.5).round().permute(1, 2, 0) \
            .cpu().numpy().astype(np.uint8)

    names = P.band_subset(data_dir, cfg, split, n, seed)
    rows, actors = [], []
    t0 = time.time()
    for batch, i, parts in P._split_iter(data_dir, cfg, 0, split, names):
        move = P._move_from_batch(batch, i, cfg)
        scene = P.scene_from_carla_batch(batch, i, cfg, parts)
        coarse, hole, inst, sky, seg, outside = P.render_provenance(scene, move, with_outside=True)
        tgt = P._to_uint8(batch["tgt_rgb"][i])
        seen.clear()
        gen, _ = P._generate_for_eval(bundle, scene, coarse, hole, seg, move, steps, 0.0, 4.0, seed=0)
        outs = {"sd": gen, "coarse": coarse}
        cond = build_conditioning_image(coarse, hole, seg)[None]
        cond_d = cond.to(dev)
        z = seen[-1].to(dev) * sf if seen else None
        best_obj = None
        if pd is not None and z is not None:
            outs["prov"] = dec(z, cond_d)
            if can_obj:
                best_obj = obj_refs_from_assets(P._object_ref_assets(bundle, scene, move), H, W)
                outs["obj"] = dec(z, cond_d, best_obj)
        if ttf_steps > 0 and comp:
            from actor_levers import token_offsets
            delta = P._ttf_offsets(bundle, scene, ttf_steps, lr=ttf_lr)
            seen.clear()
            with token_offsets(cb["composer"], delta):
                gen_t, _ = P._generate_for_eval(bundle, scene, coarse, hole, seg, move, steps,
                                                0.0, 4.0, seed=0)
            outs["ttf_sd"] = gen_t
            if pd is not None and seen:
                outs["ttf_best"] = dec(seen[-1].to(dev) * sf, cond_d, best_obj)
        hb = hole.astype(bool)
        known, disocc = ~hb, hb & ~sky.astype(bool)
        row = {"sample": batch["sample_name"][i]}
        for k, im in outs.items():
            row[f"{k}_all"] = P._psnr_uint8(im, tgt)
            row[f"{k}_known"] = P._masked_psnr_uint8(im, tgt, known)
            row[f"{k}_disocc"] = P._masked_psnr_uint8(im, tgt, disocc) if disocc.sum() >= 64 else None
        rows.append(row)
        for r in P.actor_records(scene, inst, move):
            bw, bh = r["bbox_xywh"][2:]
            if max(bw, bh) < min_box or min(bw, bh) < P.MIN_IDENTITY_SHORT_SIDE:
                continue
            t = P._crop(tgt, r["bbox_xywh"])
            a = {"sample": row["sample"], "category": r["category"]}
            for k, im in outs.items():
                c = P._crop(im, r["bbox_xywh"])
                a[k] = P._psnr_uint8(c, t) if c is not None and c.shape == t.shape else None
            actors.append(a)
        if len(rows) % 5 == 0:
            log.info(f"  evaluate: {len(rows)}/{len(names)} ({(time.time() - t0) / len(rows):.1f} s each)")

    variants = [k for k in ("sd", "prov", "obj", "ttf_sd", "ttf_best", "coarse")
                if any(f"{k}_all" in r for r in rows)]

    def mean(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return round(float(np.mean(v)), 3) if v else None
    res = {"checkpoint": checkpoint, "decoder": decoder, "ttf_steps": ttf_steps,
           "n": len(rows), "n_actors": len(actors), "means": {}, "paired": {}}
    for k in variants:
        res["means"][k] = {reg: mean([r.get(f"{k}_{reg}") for r in rows]) for reg in ("all", "known", "disocc")}
        res["means"][k]["actor"] = mean([a.get(k) for a in actors])
        res["means"][k]["person"] = mean([a.get(k) for a in actors if a["category"] == "person"])
    pairs = [("prov", "sd"), ("obj", "prov"), ("ttf_sd", "sd"),
             ("ttf_best", "obj" if "obj" in variants else "prov"), ("ttf_best", "sd"), ("obj", "sd")]
    for a_, b_ in pairs:
        if a_ not in variants or b_ not in variants:
            continue
        cell = {}
        for reg in ("all", "known"):
            d = [(r[f"{a_}_{reg}"] - r[f"{b_}_{reg}"], r["sample"]) for r in rows
                 if r.get(f"{a_}_{reg}") is not None and r.get(f"{b_}_{reg}") is not None]
            cell[reg] = _boot_ci([x for x, _ in d], [g for _, g in d])
        for lab, sel in (("actor", lambda a: True), ("person", lambda a: a["category"] == "person")):
            d = [(a[a_] - a[b_], a["sample"]) for a in actors
                 if sel(a) and a.get(a_) is not None and a.get(b_) is not None]
            cell[lab] = _boot_ci([x for x, _ in d], [g for _, g in d])
        res["paired"][f"{a_} - {b_}"] = cell
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"summary": res, "rows": rows, "actors": actors}, indent=1))
    log.info(f"means ({len(rows)} frames, {len(actors)} actors):")
    for k in variants:
        m = res["means"][k]
        log.info(f"  {k:9s} all {m['all']}  seen {m['known']}  holes {m['disocc']}  "
                 f"actor {m['actor']}  person {m['person']}")
    log.info("paired (A - B, frames resampled):")
    for key, cell in res["paired"].items():
        s = "  ".join(f"{reg} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for reg, v in cell.items()
                      if v[0] is not None)
        log.info(f"  {key:22s} {s}")
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  check
# ─────────────────────────────────────────────────────────────────────────────
def check(pretrained_model: Optional[str] = None) -> bool:
    import pipeline2_provenance as P
    vb = P.vae_only_bundle(pretrained_model)
    vae = vb.vae.float()
    dev = vb.device
    pd = ProvenanceDecoder(vae).to(dev).float().eval()
    g = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(2, 4, 32, 32, generator=g).to(dev)
    cond = torch.rand(2, COND_CH, 256, 256, generator=g).to(dev)
    with torch.no_grad():
        ref = vae.decode(z / vae.config.scaling_factor, return_dict=False)[0]
        got = pd(z, cond)
        via = decode_latents(vae, z, None)
    d = float((ref - got).abs().max())
    ok1 = d == 0.0 and float((ref - via).abs().max()) == 0.0
    print(f"check 1: at initialisation the decoder IS vae.decode (max |diff| {d:.2e}): "
          f"{'PASS' if ok1 else 'FAIL'}")
    pd.train()
    pd.grad_ckpt = True
    opt = torch.optim.AdamW(pd.parameters(), lr=1e-4)
    x = pd(z, cond)
    loss = (x - torch.zeros_like(x)).abs().mean()
    loss.backward()
    gs = float(pd.copy_scale.grad.abs()) if pd.copy_scale.grad is not None else 0.0
    gi = float(pd.inj[-1].weight.grad.abs().sum())
    opt.step()
    ok2 = gs > 0 and gi > 0
    print(f"check 2: gradients reach the copy scale ({gs:.2e}) and the injections "
          f"({gi:.2e}): {'PASS' if ok2 else 'FAIL'}")
    vae.prov_decoder = pd.eval()
    with torch.no_grad():
        a = decode_latents(vae, z, cond)
        b = pd(z, cond)
    ok3 = float((a - b).abs().max()) == 0.0
    print(f"check 3: decode_latents uses an attached decoder when given the cond image: "
          f"{'PASS' if ok3 else 'FAIL'}")
    del vae.prov_decoder
    # 24 Nov, the object branch: zero at initialisation; gradients reach it
    po = ProvenanceDecoder(vae, obj_ref=True).to(dev).float().eval()
    po.load_state_dict(pd.state_dict(), strict=False)
    A = 3
    crops = torch.rand(2, A, 4, 64, 64, generator=g).to(dev) * 2 - 1
    box = torch.tensor([[[10, 20, 60, 120], [100, 100, 140, 200], [-30, 200, 20, 300]]] * 2,
                       dtype=torch.float32).to(dev)
    valid = torch.tensor([[True, True, True], [True, False, True]]).to(dev)
    obj = {"crops": crops, "box_px": box, "valid": valid}
    with torch.no_grad():
        o0, o1 = pd(z, cond), po(z, cond, obj=obj)
    ok4 = float((o0 - o1).abs().max()) == 0.0
    print(f"check 4: the object branch adds nothing at initialisation: {'PASS' if ok4 else 'FAIL'}")
    po.train()
    x = po(z, cond, obj=obj)
    x.abs().mean().backward()
    go = float(po.obj.out.weight.grad.abs().sum()) if po.obj.out.weight.grad is not None else 0.0
    ok5 = go > 0
    print(f"check 5: gradients reach the object branch ({go:.2e}): {'PASS' if ok5 else 'FAIL'}")
    return ok1 and ok2 and ok3 and ok4 and ok5


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("check")
    c.add_argument("--pretrained_model", default=None)
    p = sub.add_parser("prepare")
    p.add_argument("--data_dir", default="carla_data_v4")
    p.add_argument("--out", default="prov_decoder/pairs")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=None,
                   help="CARLA: samples (default 2000); --pairs_dir: the first n pairs (default all)")
    p.add_argument("--pairs_dir", default=None,
                   help="27 Nov: REAL pairs with true poses (nuscenes_pairs.py prep) instead of "
                        "CARLA, into <out>/real; with --depth_dir their depth as is (UniDepth)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--amodal_completer", default="amodal_completer/completer.pt")
    p.add_argument("--pretrained_model", default=None)
    p.add_argument("--geometry", default="gt", choices=["gt", "estimated"])
    p.add_argument("--geometry_cache", default=None)
    p.add_argument("--depth_global_scale", type=float, default=None)
    p.add_argument("--depth_edge_tau", type=float, default=None)
    p.add_argument("--depth_crossfit", default=None)
    p.add_argument("--seg_crossfit", default=None)
    p.add_argument("--depth_dir", default=None,
                   help="25 Nov, with --geometry estimated: another model's depth maps "
                        "(flash3d_carla.py export_depth: UniDepth); give the pairs their own --out")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    t = sub.add_parser("train")
    t.add_argument("--pairs", nargs="+", default=["prov_decoder/pairs/train"])
    t.add_argument("--out", default="prov_decoder/provdec.pt")
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--dec_lr", type=float, default=2e-5)
    t.add_argument("--latent_noise", type=float, default=0.3)
    t.add_argument("--w_percep", type=float, default=0.1)
    t.add_argument("--no_grad_ckpt", action="store_true")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--pretrained_model", default=None)
    t.add_argument("--obj_ref", action="store_true", help="with the object-reference branch")
    t.add_argument("--init", default=None, help="start from this trained decoder")
    t.add_argument("--p_obj_off", type=float, default=0.2)
    t.add_argument("--obj_lr", type=float, default=3e-4)
    t.add_argument("--actor_degrade", type=float, default=0.8,
                   help="share of actors whose latent is degraded in training (object branch)")
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--decoder", default=None)
    e.add_argument("--data_dir", default="carla_data_v4")
    e.add_argument("--n", type=int, default=50)
    e.add_argument("--split", default="val")
    e.add_argument("--seed", type=int, default=2026)
    e.add_argument("--steps", type=int, default=30)
    e.add_argument("--mixed_precision", default="bf16")
    e.add_argument("--amodal_completer", default=None)
    e.add_argument("--out", default=None)
    e.add_argument("--ttf_steps", type=int, default=0, help="test-time token fitting steps")
    e.add_argument("--ttf_lr", type=float, default=None, help="its Adam step (default 0.03)")
    a = ap.parse_args(argv)
    if a.mode == "evaluate":
        evaluate(a.checkpoint, a.decoder, a.data_dir, a.n, a.split, a.seed, a.steps,
                 a.mixed_precision, a.amodal_completer, a.out, ttf_steps=a.ttf_steps,
                 ttf_lr=a.ttf_lr)
        return
    if a.mode == "check":
        sys.exit(0 if check(a.pretrained_model) else 1)
    if a.mode == "prepare" and a.pairs_dir:
        given = [f for f, v in (("--geometry estimated", a.geometry != "gt"),
                                ("--geometry_cache", a.geometry_cache),
                                ("--depth_crossfit", a.depth_crossfit),
                                ("--seg_crossfit", a.seg_crossfit),
                                ("--depth_global_scale", a.depth_global_scale)) if v]
        if given:
            raise SystemExit(f"{', '.join(given)} are CARLA settings; --pairs_dir builds each "
                             f"photo as real_stereo does")
        prepare_real(a.pairs_dir, a.out, a.amodal_completer, depth_dir=a.depth_dir,
                     pretrained_model=a.pretrained_model, n=a.n or 0, shard=a.shard,
                     n_shards=a.n_shards)
    elif a.mode == "prepare":
        prepare(a.data_dir, a.out, a.split, 2000 if a.n is None else a.n, a.amodal_completer,
                a.seed, a.pretrained_model,
                a.geometry, a.geometry_cache, a.depth_global_scale, a.depth_edge_tau,
                a.depth_crossfit, a.seg_crossfit, a.shard, a.n_shards, depth_dir=a.depth_dir)
    elif a.mode == "train":
        train(a.pairs, a.out, a.steps, a.batch, a.crop, a.lr, a.dec_lr, a.latent_noise,
              a.w_percep, a.pretrained_model, grad_ckpt=not a.no_grad_ckpt, workers=a.workers,
              obj_ref=a.obj_ref, init=a.init, p_obj_off=a.p_obj_off, obj_lr=a.obj_lr,
              actor_degrade=a.actor_degrade)


if __name__ == "__main__":
    main()
