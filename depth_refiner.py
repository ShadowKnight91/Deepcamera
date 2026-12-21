"""
VIEW-SYNTHESIS DEPTH REFINER (VSDR; 28 Nov 2026, plan PUSH f).

Why: every view this project renders is the source photo carried through ONE
depth map, and that map comes from a monocular model trained for depth, not
for warping (UniDepth as is on real photos). Flash3D puts a learned per-pixel
offset on top of the very same UniDepth and trains it THROUGH its renderer,
on the other view of real video; on the 465 nuScenes test pairs its seen
pixels beat ours by 0.72 dB although the global scale is right (the
depth-scale sweep, 27 Nov) -- the error is local, and a tenth of the seen
pixels, those within 3 px of a depth edge, score 3.6 dB below the rest.

What: a residual on the base depth, trained the way Flash3D's offsets are,
but written out as a depth export (real_stereo --depth_dir, or
Config.depth_dir on CARLA), so nothing downstream changes:

    depth = base * exp(delta),   delta = DELTA_MAX * tanh(net(rgb, log base))

with the net's last layer zero-initialised: the untrained refiner IS the base.

TRAINING, on pairs in real_stereo's layout (nuscenes_pairs.py prep:
calib.json "moves" / "intrinsics" / "pairs", left/<stem>, right/<stem>,
masks/<stem>.png) with the base depth of each left photo (flash3d_carla.py
export_depth). Every source pixel p goes through the refined depth into the
target camera, X_t = R (D(p) K^-1 p - t) (CameraMove's convention), and the
target photo is sampled where it lands; the loss is the photometric error
against the source photo,

    0.85 (1 - SSIM) / 2 + 0.15 |I_s - I_t(p')|      (monodepth2's),

over the pixels that land inside the target photo, on its static region
(masks bit 2), nearer than FAR_M (the far field and sky carry no parallax),
and that the warp explains better than no motion does (monodepth2's
auto-mask: cars driving with us); plus an edge-aware smoothness on delta and
a small pull towards the base. Pairs from one scene in ten are held out.

MODES
  check    a synthetic plane pair with a known depth error: zero init must
           reproduce the base exactly, the identity warp must be exact, and a
           short training run must bring the depth to the truth.
  train    --pairs_dir --depth_dir --out [--steps --batch --lr --width]
           [--lidar_dir --w_lidar --w_photo --inputs ltd --zero_mean 0
           --delta_max --max_pairs]
  export   --pairs_dir --depth_dir --model --out: <out>/<stem>.npz ("depth",
           float16 metres, the base map's size) and export.json (kind
           "depth", model "<base model>+vsdr", the pairs' tag), which
           real_stereo --depth_dir takes as it takes UniDepth's.

LIDAR-TAUGHT DEPTH (LTD; 18 Dec, plan GEOMETRY). On the nuScenes side pairs
the copied (covered) pixels hold 75-84% of every method's squared error and
the copy loses 2.5 dB from d1 to d3: the depth misplaces what the camera
saw. nuScenes has what CARLA gave for free and no photo collection does: a
LiDAR sweep at the source photo's time. train --lidar_dir (nuscenes_pairs.py
lidar: u, v, z of the keyframe's LIDAR_TOP in the left photo) adds

    w_lidar * mean |log D(p) - log z_lidar(p)|     over the LiDAR's pixels,

so the correction is taught by a measurement, not only by the photo pair
(--w_photo 0: by the LiDAR alone). With it the scale may change too
(--zero_mean 0) and --inputs ltd gives the net what an absolute correction
needs: the base's own log depth and each pixel's ray ((u - cx)/fx, (v -
cy)/fy; nuScenes' cameras are mounted alike, so the ray's elevation tells
where the road is). --delta_max widens the bound. The checkpoint is chosen
by the held-out LiDAR error. Inference is camera-only: the LiDAR is never
read at export.

FAIRNESS (for the paper): trained on real nuScenes training pairs, none of
the test scenes (nuscenes_pairs.py prep --exclude_scenes_from). Flash3D
RE10K's offsets were trained on RE10K, not on driving; the matching
baseline, if asked, is Flash3D fine-tuned on the same pairs.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Windows: numpy's MKL and torch each bring an OpenMP runtime; the pipeline's own
# imports (transformers, via pipeline2_carla_v2) set this, so this module does too.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DELTA_MAX = 0.3            # |log depth| correction bound: x0.74 .. x1.35
# --backbone: optional frozen pretrained image features at the net's bottleneck
# (28 Nov, v2): Depth Anything V2 Small's DINOv2 encoder, already in the HF cache
# here and on Sol (it is CARLA's estimated-geometry depth model). none = v1.
BACKBONES = {"none": None, "da2s": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"}
FAR_M = 80.0               # beyond this the base depth is not trained (no parallax)
INPUTS = {"v3": 1, "ltd": 4}   # the net's non-RGB input channels (net_inputs)
SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
FORMAT = 1


# ─────────────────────────────────────────────────────────────────────────────
#  THE NETWORK
# ─────────────────────────────────────────────────────────────────────────────
def _block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    g = lambda c: nn.GroupNorm(8 if c % 8 == 0 else 1, c)
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), g(cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), g(cout), nn.SiLU())


class FrozenBackbone(nn.Module):
    """A pretrained ViT encoder (frozen): its patch features, the mean over
    its output levels, as (B, C, H/14, W/14) for an image in [0, 1]."""

    def __init__(self, repo: str):
        super().__init__()
        from transformers import AutoModelForDepthEstimation
        self.bb = AutoModelForDepthEstimation.from_pretrained(repo).backbone.eval()
        for q in self.bb.parameters():
            q.requires_grad_(False)
        self.dim = int(self.bb.config.hidden_size)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):            # stays frozen, in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        B, _, H, W = rgb.shape
        h, w = max(1, round(H / 14)), max(1, round(W / 14))
        x = F.interpolate(rgb.float(), size=(h * 14, w * 14), mode="bilinear", align_corners=False)
        maps = self.bb((x - self.mean) / self.std).feature_maps
        f = torch.stack([m[:, 1:, :] if m.dim() == 3 else m.flatten(2).transpose(1, 2)
                         for m in maps]).mean(0)                     # drop CLS: (B, N, C)
        return f.transpose(1, 2).reshape(B, self.dim, h, w)


class VSDRNet(nn.Module):
    """A small U-Net: RGB (in [-1, 1]) and the base's log depth (minus its
    median) in, a log-depth correction out (zero at initialisation). With
    feat_ch, a frozen backbone's features are added at the bottleneck through
    a zero-initialised 1x1 projection, so the net starts as v1 does."""

    def __init__(self, ch: Tuple[int, ...] = (32, 64, 128, 256), in_ch: int = 4, feat_ch: int = 0,
                 delta_max: float = DELTA_MAX):
        super().__init__()
        self.ch = tuple(ch)
        self.delta_max = float(delta_max)
        self.enc = nn.ModuleList([_block(in_ch, ch[0])] +
                                 [_block(ch[i - 1], ch[i], 2) for i in range(1, len(ch))])
        self.dec = nn.ModuleList([_block(ch[i] + ch[i - 1], ch[i - 1])
                                  for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 3, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.feat_proj = None
        if feat_ch:
            self.feat_proj = nn.Conv2d(feat_ch, ch[-1], 1)
            nn.init.zeros_(self.feat_proj.weight)
            nn.init.zeros_(self.feat_proj.bias)

    def forward(self, rgb: torch.Tensor, log_d: torch.Tensor,
                feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """log_d: net_inputs' channels (v3: the centred log depth alone)."""
        x = torch.cat([rgb * 2.0 - 1.0, log_d.to(rgb.dtype)], 1)
        skips = []
        for blk in self.enc:
            x = blk(x)
            skips.append(x)
        if self.feat_proj is not None and feat is not None:
            x = x + self.feat_proj(F.interpolate(feat.to(x.dtype), size=x.shape[-2:],
                                                 mode="bilinear", align_corners=False))
        for blk, s in zip(self.dec, reversed(skips[:-1])):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, s], 1))
        return self.delta_max * torch.tanh(self.head(x))


def centred_log_depth(d: torch.Tensor) -> torch.Tensor:
    """log depth minus each image's median, clipped: the net sees shape, not scale."""
    ld = torch.log(d.clamp_min(1e-3))
    med = ld.flatten(1).median(1).values.view(-1, 1, 1, 1)
    return (ld - med).clamp(-3.0, 3.0)


def net_inputs(d0: torch.Tensor, K: torch.Tensor, kind: str = "v3") -> torch.Tensor:
    """The net's non-RGB inputs. v3: the base's log depth minus its median
    (shape, not scale). ltd (18 Dec) adds what an absolute correction needs:
    the base's own log depth (/4) and each pixel's ray, (u - cx)/fx and
    (v - cy)/fy, from the working K (a mirrored pair's K mirrors them)."""
    c = centred_log_depth(d0)
    if kind == "v3":
        return c
    if kind != "ltd":
        raise ValueError(f"unknown inputs {kind!r}")
    B, _, H, W = d0.shape
    K = K.float()
    vv, uu = torch.meshgrid(torch.arange(H, device=d0.device, dtype=torch.float32),
                            torch.arange(W, device=d0.device, dtype=torch.float32), indexing="ij")
    az = (uu[None] - K[:, 0, 2].view(B, 1, 1)) / K[:, 0, 0].view(B, 1, 1)
    el = (vv[None] - K[:, 1, 2].view(B, 1, 1)) / K[:, 1, 1].view(B, 1, 1)
    ab = (torch.log(d0.float().clamp_min(1e-3)) / 4.0).clamp(-1.0, 1.75)
    return torch.cat([c.float(), ab, az[:, None], el[:, None]], 1)


# ─────────────────────────────────────────────────────────────────────────────
#  THE WARP AND THE LOSS
# ─────────────────────────────────────────────────────────────────────────────
def warp_to_source(tgt: torch.Tensor, depth: torch.Tensor, K: torch.Tensor, R: torch.Tensor,
                   t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The target image sampled at where each source pixel lands, through the
    source depth: X_t = R (D K^-1 p - t). Pixel i's centre sits at i (this
    project's K convention), so grid_sample runs with align_corners=True.
    Returns (warped (B,C,H,W), grid (B,H,W,2), inside (B,1,H,W) bool)."""
    B, _, H, W = depth.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=depth.device, dtype=depth.dtype),
                            torch.arange(W, device=depth.device, dtype=depth.dtype), indexing="ij")
    fx, fy = K[:, 0, 0].view(B, 1, 1), K[:, 1, 1].view(B, 1, 1)
    cx, cy = K[:, 0, 2].view(B, 1, 1), K[:, 1, 2].view(B, 1, 1)
    d = depth[:, 0]
    P = torch.stack([(xs - cx) / fx * d, (ys - cy) / fy * d, d], 1) - t.view(B, 3, 1, 1)
    Pt = torch.einsum("bij,bjhw->bihw", R, P)
    z = Pt[:, 2]
    zs = z.clamp_min(1e-3)
    u, v = fx * Pt[:, 0] / zs + cx, fy * Pt[:, 1] / zs + cy
    grid = torch.stack([2.0 * u / (W - 1) - 1.0, 2.0 * v / (H - 1) - 1.0], -1)
    warped = F.grid_sample(tgt, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    inside = ((z > 0.1) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)).unsqueeze(1)
    return warped, grid, inside


def dssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(1 - SSIM) / 2 per pixel over 3x3 windows (monodepth2's), (B,C,H,W)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = lambda a: F.pad(a, (1, 1, 1, 1), mode="reflect")
    mx, my = F.avg_pool2d(pad(x), 3, 1), F.avg_pool2d(pad(y), 3, 1)
    sx = F.avg_pool2d(pad(x * x), 3, 1) - mx * mx
    sy = F.avg_pool2d(pad(y * y), 3, 1) - my * my
    sxy = F.avg_pool2d(pad(x * y), 3, 1) - mx * my
    n = (2 * mx * my + c1) * (2 * sxy + c2)
    d = (mx * mx + my * my + c1) * (sx + sy + c2)
    return ((1 - n / d) / 2).clamp(0, 1)


def photometric(x: torch.Tensor, y: torch.Tensor, kind: str = "l1") -> torch.Tensor:
    """The per-pixel photometric error, averaged over channels: (B,1,H,W).
    "l1" (v3 default, 28 Nov): |x - y|. "dssim_l1": monodepth2's 0.85 DSSIM +
    0.15 L1 -- NOT physical here: on smooth, low-variance windows 8-bit
    quantisation dominates SSIM, and a synthetic plane showed the true depth
    aligned to 0.0026 L1 while DSSIM stayed at 0.012-0.025, so a wrong warp
    could beat the truth by lowering DSSIM."""
    if kind == "l1":
        return (x - y).abs().mean(1, keepdim=True)
    return (0.85 * dssim(x, y) + 0.15 * (x - y).abs()).mean(1, keepdim=True)


def smoothness(delta: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """Edge-aware first-order smoothness of the correction."""
    dx = (delta[..., :, 1:] - delta[..., :, :-1]).abs()
    dy = (delta[..., 1:, :] - delta[..., :-1, :]).abs()
    ix = (img[..., :, 1:] - img[..., :, :-1]).abs().mean(1, keepdim=True)
    iy = (img[..., 1:, :] - img[..., :-1, :]).abs().mean(1, keepdim=True)
    return (dx * torch.exp(-10.0 * ix)).mean() + (dy * torch.exp(-10.0 * iy)).mean()


def post_delta(delta: torch.Tensor, d0: torch.Tensor, stride: int = 1,
               zero_mean: bool = False) -> torch.Tensor:
    """v3 (28 Nov): the correction made smooth by construction (averaged over
    stride x stride cells, then brought back bilinearly: no pixel-level
    noise, so no new depth edges for the edge filter to cut into holes) and,
    with zero_mean, without its per-image mean over the trained (near)
    pixels: the base's scale is kept, only its shape changes. The same at
    export as in training."""
    if stride > 1:
        delta = F.interpolate(F.avg_pool2d(delta, stride, stride, ceil_mode=True),
                              size=delta.shape[-2:], mode="bilinear", align_corners=False)
    if zero_mean:
        w = (d0 < FAR_M).to(delta.dtype)
        mean = (delta * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1.0)
        delta = delta - mean
    return delta


def pair_loss(net: nn.Module, b: Dict[str, torch.Tensor], w_smooth: float = 0.05,
              w_prior: float = 0.01, train: bool = True,
              backbone: Optional[nn.Module] = None, stride: int = 1,
              zero_mean: bool = False, photo: str = "l1", w_photo: float = 1.0,
              w_lidar: float = 0.0, inputs: str = "v3",
              photo_mask: str = "base") -> Tuple[torch.Tensor, Dict[str, float]]:
    """The loss of one batch and its parts, with the base's own photometric
    error on the same pixels, for the improvement the log reports.

    The pixels are fixed before the net speaks (v3, 28 Nov): where the BASE
    depth's warp lands inside the target, static (the target's annotated
    moving boxes are out), nearer than FAR_M. v1/v2 chose them by the
    refined warp and monodepth2's auto-mask (better explained than by no
    motion), which let the net drop its own worst pixels instead of fixing
    them: held-out error -14% on the training scenes, worse renders on the
    test scenes. The auto-mask is gone too: judged by the base depth it
    would drop exactly the pixels the base gets wrong. A pixel the refined
    depth sends out of the frame samples the zero padding and pays for it.
    pe_id is kept only to report how much motion there is.

    With b["lz"] (LTD, 18 Dec: the source's LiDAR depth at the working size,
    0 where no return), the mean |log D - log z| over its pixels is reported
    beside the base's, and with w_lidar it is trained.

    photo_mask "both" (LTD): also inside the target under the REFINED warp.
    The base-only mask charges a correction that brings the depth nearer for
    every border pixel it carries out of the frame (zero padding): on the
    mini side pairs a LiDAR-right depth scored WORSE (0.070 -> 0.081) while
    its LiDAR error fell 0.40 -> 0.11. With the LiDAR holding the depth, the
    net cannot buy a lower loss by sending pixels out of the frame."""
    src, tgt, d0 = b["src"], b["tgt"], b["d0"]
    feat = backbone(src) if backbone is not None else None
    delta = post_delta(net(src, net_inputs(d0, b["K"], inputs), feat), d0, stride, zero_mean)
    depth = d0 * torch.exp(delta)
    warped, _grid, inside = warp_to_source(tgt, depth, b["K"], b["R"], b["t"])
    pe = photometric(src, warped, photo)
    with torch.no_grad():
        pe_id = photometric(src, tgt, photo)
        w0, g0, in0 = warp_to_source(tgt, d0, b["K"], b["R"], b["t"])
        st0 = F.grid_sample(b["static"], g0, mode="nearest", padding_mode="zeros",
                            align_corners=True) > 0.5
        pe0 = photometric(src, w0, photo)
        m = in0 & st0 & (d0 < FAR_M)
        if photo_mask == "both":
            m = m & inside
        elif photo_mask != "base":
            raise ValueError(f"unknown photo_mask {photo_mask!r}")
        m = m.float()
    n = m.sum().clamp_min(1.0)
    l_photo = (pe * m).sum() / n
    l_smooth = smoothness(delta, src)
    l_prior = (delta ** 2).mean()
    loss = w_photo * l_photo + w_smooth * l_smooth + w_prior * l_prior
    extra = {}
    if "lz" in b:
        lm = (b["lz"] > 0).float()
        nl = lm.sum().clamp_min(1.0)
        llz = torch.log(b["lz"].float().clamp_min(1e-3))
        l_lidar = ((torch.log(depth.float().clamp_min(1e-3)) - llz).abs() * lm).sum() / nl
        if w_lidar:
            loss = loss + w_lidar * l_lidar
        with torch.no_grad():
            extra = {"lidar": float(l_lidar),
                     "lidar_base": float(((torch.log(d0.float().clamp_min(1e-3)) - llz).abs() * lm).sum() / nl),
                     "lidar_px": float(lm.sum() / lm.shape[0])}
    with torch.no_grad():
        parts = {"loss": float(loss), "photo": float(l_photo), "smooth": float(l_smooth),
                 "prior": float(l_prior), "pe_ref": float(l_photo),
                 "pe_base": float((pe0 * m).sum() / n), "mask": float(m.mean()),
                 "delta_abs": float(delta.abs().mean()), **extra}
    return loss, parts


# ─────────────────────────────────────────────────────────────────────────────
#  PAIRS
# ─────────────────────────────────────────────────────────────────────────────
def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"{path}: unreadable")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_depth(depth_dir: Path, stem: str) -> np.ndarray:
    f = depth_dir / f"{stem}.npz"
    if not f.is_file():
        raise SystemExit(f"{depth_dir}: no {f.name} (export the base depth for these pairs)")
    with np.load(f) as z:
        d = np.asarray(z["depth"], np.float32)
    if d.ndim != 2 or not np.isfinite(d).all() or float(d.min()) <= 0:
        raise SystemExit(f"{f}: not a positive, finite (H, W) depth map")
    return d


def _load_lidar(lidar_dir: Path, stem: str, s_x: float, s_y: float, h: int, w: int) -> np.ndarray:
    """nuscenes_pairs.py lidar's points as a sparse map at the working size:
    each point to its nearest pixel (centre-aligned), the nearest return
    where several meet; float16 metres, 0 where none."""
    f = lidar_dir / f"{stem}.npz"
    if not f.is_file():
        raise SystemExit(f"{lidar_dir}: no {f.name} (nuscenes_pairs.py lidar for these pairs)")
    with np.load(f) as z:
        u, v, d = (np.asarray(z[k], np.float64) for k in ("u", "v", "z"))
    x = np.rint((u + 0.5) * s_x - 0.5).astype(np.int64)
    y = np.rint((v + 0.5) * s_y - 0.5).astype(np.int64)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & np.isfinite(d) & (d > 0)
    lz = np.full((h, w), np.inf, np.float32)
    np.minimum.at(lz, (y[ok], x[ok]), d[ok].astype(np.float32))
    lz[~np.isfinite(lz)] = 0.0
    return lz.astype(np.float16)


def _scaled_K(K: np.ndarray, s_x: float, s_y: float) -> np.ndarray:
    """K of a centre-aligned resize: x' = (x + 0.5) s - 0.5 (pixel i's centre at i)."""
    K = np.array(K, np.float64)
    K[0, 0] *= s_x
    K[1, 1] *= s_y
    K[0, 2] = (K[0, 2] + 0.5) * s_x - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * s_y - 0.5
    return K


def _move_Rt(move: dict) -> Tuple[np.ndarray, np.ndarray]:
    """A calib.json "moves" record as CameraMove's (R, t): X_t = R (X_s - t)."""
    from pipeline2_carla_v2 import CameraMove
    m = CameraMove.from_camera_json({"move": move})
    return m.rotation().astype(np.float64), m.translation().astype(np.float64)


def pairs_tag(calib: dict) -> str:
    """real_stereo's _pairs_tag (the moves and intrinsics, hashed)."""
    key = {"moves": calib.get("moves") or {}, "intrinsics": calib.get("intrinsics") or {}}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def list_pairs(pairs_dir: Path) -> Tuple[dict, List[Tuple[str, Path, Path]]]:
    calib = json.loads((pairs_dir / "calib.json").read_text())
    moves, intr = calib.get("moves") or {}, calib.get("intrinsics") or {}
    rows = []
    for lp in sorted(p for p in (pairs_dir / "left").iterdir() if p.suffix.lower() in SUFFIXES):
        rp = pairs_dir / "right" / lp.name
        if lp.stem in moves and lp.stem in intr and rp.is_file():
            rows.append((lp.stem, lp, rp))
    if not rows:
        raise SystemExit(f"{pairs_dir}: no left/<stem> with a right/<stem>, a move and intrinsics")
    return calib, rows


def load_pair(pairs_dir: Path, depth_dir: Path, calib: dict, stem: str, lp: Path, rp: Path,
              width: int, lidar_dir: Optional[Path] = None) -> dict:
    """One pair at the working width: the two photos (uint8), the base depth
    (nearest, as the pipeline itself resamples depth; float16 as exported),
    the target's static mask, K and the move; with lidar_dir, the source's
    LiDAR ("lz", _load_lidar)."""
    src, tgt = _read_rgb(lp), _read_rgb(rp)
    if src.shape != tgt.shape:
        raise SystemExit(f"{stem}: the two photos differ in size")
    H0, W0 = src.shape[:2]
    h = int(round(H0 * width / W0))
    s_x, s_y = width / W0, h / H0
    d = _load_depth(depth_dir, stem)
    d = cv2.resize(d, (width, h), interpolation=cv2.INTER_NEAREST)
    mp = pairs_dir / "masks" / f"{stem}.png"
    if mp.is_file():
        f = cv2.imdecode(np.fromfile(str(mp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        static = cv2.resize(((f & 2) > 0).astype(np.uint8), (width, h),
                            interpolation=cv2.INTER_NEAREST)
    else:
        static = np.ones((h, width), np.uint8)
    R, t = _move_Rt(calib["moves"][stem])
    scene = str((calib.get("pairs") or {}).get(stem, {}).get("scene", stem))
    out = {"stem": stem, "scene": scene,
           "src": cv2.resize(src, (width, h), interpolation=cv2.INTER_AREA),
           "tgt": cv2.resize(tgt, (width, h), interpolation=cv2.INTER_AREA),
           "d0": d.astype(np.float16), "static": static,
           "K": _scaled_K(np.asarray(calib["intrinsics"][stem]), s_x, s_y), "R": R, "t": t}
    if lidar_dir is not None:
        out["lz"] = _load_lidar(lidar_dir, stem, s_x, s_y, h, width)
    return out


def _flip(p: dict) -> dict:
    """The pair mirrored left-right: x -> W-1-x, X -> -X; R' = F R F, t' = F t."""
    W = p["src"].shape[1]
    Fm = np.diag([-1.0, 1.0, 1.0])
    K = p["K"].copy()
    K[0, 2] = (W - 1) - K[0, 2]
    out = {**p, "src": p["src"][:, ::-1], "tgt": p["tgt"][:, ::-1], "d0": p["d0"][:, ::-1],
           "static": p["static"][:, ::-1], "K": K, "R": Fm @ p["R"] @ Fm, "t": Fm @ p["t"]}
    if "lz" in p:
        out["lz"] = p["lz"][:, ::-1]
    return out


def to_batch(items: List[dict], dev: torch.device) -> Dict[str, torch.Tensor]:
    f = lambda k: torch.from_numpy(np.ascontiguousarray(np.stack([it[k] for it in items])))
    b = {"src": f("src").permute(0, 3, 1, 2).float().div(255).to(dev),
         "tgt": f("tgt").permute(0, 3, 1, 2).float().div(255).to(dev),
         "d0": f("d0").unsqueeze(1).float().to(dev),
         "static": f("static").unsqueeze(1).float().to(dev),
         "K": f("K").float().to(dev), "R": f("R").float().to(dev), "t": f("t").float().to(dev)}
    if "lz" in items[0]:
        b["lz"] = f("lz").unsqueeze(1).float().to(dev)
    return b


def held_out(scene: str) -> bool:
    """One scene in ten, by name: the same split on every machine."""
    return int(hashlib.sha1(scene.encode()).hexdigest(), 16) % 10 == 0


# ─────────────────────────────────────────────────────────────────────────────
#  TRAIN / EXPORT
# ─────────────────────────────────────────────────────────────────────────────
def train(a) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    pairs_dir, depth_dir = Path(a.pairs_dir), Path(a.depth_dir)
    base_meta = json.loads((depth_dir / "export.json").read_text()) if (depth_dir / "export.json").is_file() else {}
    calib, rows = list_pairs(pairs_dir)
    if base_meta.get("pairs_tag") not in (None, pairs_tag(calib)):
        raise SystemExit(f"{depth_dir} holds the depth of other pairs (pairs_tag {base_meta.get('pairs_tag')})")
    lidar_dir = Path(a.lidar_dir) if a.lidar_dir else None
    if lidar_dir is not None:
        lm = json.loads((lidar_dir / "export.json").read_text()) if (lidar_dir / "export.json").is_file() else {}
        if lm.get("kind") != "lidar" or lm.get("pairs_tag") != pairs_tag(calib):
            raise SystemExit(f"{lidar_dir} is not nuscenes_pairs.py lidar's export for {pairs_dir}")
    elif a.w_lidar:
        raise SystemExit("--w_lidar needs --lidar_dir")
    if a.max_pairs and len(rows) > a.max_pairs:            # a fixed subset, the same on every run
        keep = np.random.default_rng(12345).choice(len(rows), a.max_pairs, replace=False)
        rows = [rows[i] for i in sorted(keep)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max(1, a.workers)) as ex:
        items = list(ex.map(lambda r: load_pair(pairs_dir, depth_dir, calib, r[0], r[1], r[2], a.width,
                                                lidar_dir), rows))
    sizes = {it["src"].shape for it in items}
    if len(sizes) != 1:
        raise SystemExit(f"the pairs come in several sizes {sizes}: one batch needs one")
    excl = set(a.exclude_scenes or [])
    if excl:                                   # leave-scenes-out: they are the held-out set
        unknown = excl - {it["scene"] for it in items}
        if unknown:
            raise SystemExit(f"--exclude_scenes: no pairs from {sorted(unknown)}")
        tr = [it for it in items if it["scene"] not in excl]
        va = [it for it in items if it["scene"] in excl]
    else:
        tr = [it for it in items if not held_out(it["scene"])]
        va = [it for it in items if held_out(it["scene"])] or items[:max(1, len(items) // 10)]
    if a.max_val and len(va) > a.max_val:
        va = [va[i] for i in sorted(np.random.default_rng(54321).choice(len(va), a.max_val, replace=False))]
    print(f"[vsdr] {len(items)} pairs ({len(tr)} train / {len(va)} held out, "
          f"{len({it['scene'] for it in items})} scenes) at {items[0]['src'].shape[1]}x"
          f"{items[0]['src'].shape[0]} loaded in {time.time() - t0:.0f}s; base "
          f"{base_meta.get('model', '?')}"
          + (f"; LiDAR {np.median([float((it['lz'] > 0).sum()) for it in items]):.0f} px a pair (median)"
             if lidar_dir is not None else ""), flush=True)
    backbone = FrozenBackbone(BACKBONES[a.backbone]).to(dev) if BACKBONES[a.backbone] else None
    net = VSDRNet(tuple(a.ch), in_ch=3 + INPUTS[a.inputs],
                  feat_ch=backbone.dim if backbone is not None else 0, delta_max=a.delta_max).to(dev)
    kw = dict(w_smooth=a.w_smooth, w_prior=a.w_prior, backbone=backbone, stride=a.delta_stride,
              zero_mean=a.zero_mean, photo=a.photo, w_photo=a.w_photo, w_lidar=a.w_lidar,
              inputs=a.inputs, photo_mask=a.photo_mask)
    select = "lidar" if lidar_dir is not None else "pe"
    opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=a.lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps,
                                                pct_start=0.05, anneal_strategy="cos")
    amp = dev.type == "cuda"

    def evaluate() -> Dict[str, float]:
        net.eval()
        keys = ("pe_ref", "pe_base") + (("lidar", "lidar_base") if lidar_dir is not None else ())
        acc = {k: 0.0 for k in keys}
        n = 0
        with torch.no_grad():
            for i in range(0, len(va), a.batch):
                b = to_batch(va[i:i + a.batch], dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    _l, p = pair_loss(net, b, train=False, **kw)
                k = len(va[i:i + a.batch])
                for q in keys:
                    acc[q] += p[q] * k
                n += k
        net.train()
        ev = {q: acc[q] / max(1, n) for q in keys}
        ev["score"] = ev["lidar"] if select == "lidar" else ev["pe_ref"]
        return ev

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, hist, run = None, [], {}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        pick = rng.choice(len(tr), size=min(a.batch, len(tr)), replace=len(tr) < a.batch)
        batch_items = [(_flip(tr[j]) if rng.random() < 0.5 else tr[j]) for j in pick]
        b = to_batch(batch_items, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, parts = pair_loss(net, b, **kw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + v
        if step % a.log_every == 0 or step == a.steps:
            ev = evaluate()
            n = a.log_every if step % a.log_every == 0 else step % a.log_every
            msg = {k: round(v / n, 5) for k, v in run.items()}
            run = {}
            hist.append({"step": step, "train": msg, "val": ev})
            gain = ev["pe_base"] - ev["pe_ref"]
            lid = (f"; LiDAR |log err| train {msg['lidar']:.4f} (base {msg['lidar_base']:.4f}), held out "
                   f"{ev['lidar']:.4f} vs base {ev['lidar_base']:.4f}" if lidar_dir is not None else "")
            print(f"[vsdr] step {step}/{a.steps}: train photo {msg['photo']:.4f} (base "
                  f"{msg['pe_base']:.4f}), |delta| {msg['delta_abs']:.3f}; held out photo "
                  f"{ev['pe_ref']:.4f} vs base {ev['pe_base']:.4f} ({gain:+.4f}){lid} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
            if best is None or ev["score"] < best:
                best = ev["score"]
                torch.save({"state_dict": net.state_dict(), "ch": list(a.ch), "width": a.width,
                            "backbone": a.backbone, "delta_stride": a.delta_stride,
                            "zero_mean": bool(a.zero_mean), "mask_from": a.photo_mask, "photo": a.photo,
                            "excluded_scenes": sorted(excl), "inputs": a.inputs,
                            "w_photo": a.w_photo, "w_lidar": a.w_lidar, "select": select,
                            "lidar_dir": str(lidar_dir.resolve()) if lidar_dir is not None else None,
                            "max_pairs": a.max_pairs,
                            "delta_max": a.delta_max, "far_m": FAR_M, "step": step, "val": ev,
                            "history": hist, "base_model": base_meta.get("model"),
                            "train_pairs_dir": str(pairs_dir.resolve()),
                            "train_pairs_tag": pairs_tag(calib), "n_train": len(tr),
                            "n_val": len(va), "format": FORMAT}, out)
    print(f"[vsdr] best held-out {'LiDAR |log err|' if select == 'lidar' else 'photometric error'} "
          f"{best:.4f}; wrote {out}", flush=True)


def load_model(path: str, dev: torch.device) -> Tuple[VSDRNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    name = ck.get("backbone", "none")
    backbone = FrozenBackbone(BACKBONES[name]).to(dev) if BACKBONES.get(name) else None
    net = VSDRNet(tuple(ck["ch"]), in_ch=3 + INPUTS[ck.get("inputs", "v3")],
                  feat_ch=backbone.dim if backbone is not None else 0,
                  delta_max=ck.get("delta_max", DELTA_MAX))
    net.load_state_dict(ck["state_dict"])
    ck["_backbone"] = backbone
    return net.to(dev).eval(), ck


def refine_depth(net: VSDRNet, ck: dict, rgb: np.ndarray, d_full: np.ndarray,
                 dev: torch.device, K: Optional[np.ndarray] = None) -> np.ndarray:
    """The refined depth at the base map's own size: the correction is
    predicted at the training width and brought up bilinearly. K: the
    photo's own intrinsics (inputs ltd needs them)."""
    width = int(ck["width"])
    H0, W0 = rgb.shape[:2]
    h = int(round(H0 * width / W0))
    src = cv2.resize(rgb, (width, h), interpolation=cv2.INTER_AREA)
    d = cv2.resize(d_full, (width, h), interpolation=cv2.INTER_NEAREST)
    kind = ck.get("inputs", "v3")
    if kind != "v3" and K is None:
        raise SystemExit(f"inputs {kind}: the photo's intrinsics are needed")
    Kw = _scaled_K(np.asarray(K), width / W0, h / H0) if K is not None else np.eye(3)
    with torch.no_grad():
        x = torch.from_numpy(src).permute(2, 0, 1)[None].float().div(255).to(dev)
        dt = torch.from_numpy(d)[None, None].float().to(dev)
        kt = torch.from_numpy(Kw)[None].float().to(dev)
        bb = ck.get("_backbone")
        delta = post_delta(net(x, net_inputs(dt, kt, kind), bb(x) if bb is not None else None), dt,
                           int(ck.get("delta_stride", 1)), bool(ck.get("zero_mean", False)))
        delta = F.interpolate(delta, size=d_full.shape, mode="bilinear", align_corners=False)[0, 0]
    return (d_full * np.exp(delta.cpu().numpy())).astype(np.float32)


def export(a) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs_dir, depth_dir, out = Path(a.pairs_dir), Path(a.depth_dir), Path(a.out)
    calib, rows = list_pairs(pairs_dir)
    base_meta = json.loads((depth_dir / "export.json").read_text())
    tag = pairs_tag(calib)
    if base_meta.get("pairs_tag") != tag:
        raise SystemExit(f"{depth_dir} holds the depth of other pairs (pairs_tag "
                         f"{base_meta.get('pairs_tag')}; {pairs_dir}'s is {tag})")
    net, ck = load_model(a.model, dev)
    same = ck.get("train_pairs_tag") == tag
    if same and not a.allow_train_pairs:
        raise SystemExit(f"{a.model} was trained on these very pairs ({pairs_dir}): refusing to "
                         f"export them as a test (--allow_train_pairs: a smoke test only)")
    out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha1(Path(a.model).read_bytes()).hexdigest()[:10]
    tagname = "ltd" if ck.get("w_lidar") else "vsdr"
    tagname += "" if ck.get("backbone", "none") == "none" else "-" + str(ck["backbone"])
    meta = {"format": FORMAT, "kind": "depth", "model": f"{base_meta.get('model')}+{tagname}",
            "pairs_tag": tag, "n": len(rows), "base_depth_dir": str(depth_dir.resolve()),
            "vsdr_checkpoint": str(Path(a.model).resolve()), "vsdr_sha": sha,
            "vsdr_trained_on": ck.get("train_pairs_dir"), "vsdr_step": ck.get("step"),
            "vsdr_backbone": ck.get("backbone", "none"),
            "vsdr_delta_stride": ck.get("delta_stride", 1), "vsdr_zero_mean": ck.get("zero_mean", False),
            "vsdr_mask_from": ck.get("mask_from", "refined"),
            "vsdr_inputs": ck.get("inputs", "v3"), "vsdr_delta_max": ck.get("delta_max", DELTA_MAX),
            "vsdr_w_lidar": ck.get("w_lidar", 0.0), "vsdr_w_photo": ck.get("w_photo", 1.0),
            "lidar_read_at_export": False, "vsdr_val": ck.get("val"), "vsdr_history": ck.get("history"),
            "depth": "float16 metres along the optical axis, the base map's size",
            **({"smoke_test_on_training_pairs": True} if same else {})}
    ratios = []
    t0 = time.time()
    for i, (stem, lp, _rp) in enumerate(rows):
        d0 = _load_depth(depth_dir, stem)
        d = refine_depth(net, ck, _read_rgb(lp), d0, dev, np.asarray(calib["intrinsics"][stem], np.float64))
        ratios.append(float(np.median(d / d0)))
        tmp = out / f"{stem}.tmp.npz"
        np.savez_compressed(tmp, depth=d.astype(np.float16))
        os.replace(tmp, out / f"{stem}.npz")
        if (i + 1) % 100 == 0 or i + 1 == len(rows):
            print(f"[vsdr] export {i + 1}/{len(rows)} ({(time.time() - t0) / (i + 1):.2f} s each; "
                  f"median refined/base {np.median(ratios):.3f})", flush=True)
    meta["median_ratio_to_base"] = round(float(np.median(ratios)), 4)
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    print(f"[vsdr] wrote {len(rows)} refined depth maps and export.json to {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  CHECK: a synthetic plane pair with a known depth error
# ─────────────────────────────────────────────────────────────────────────────
def _synthetic_pair(H: int = 96, W: int = 160, depth_m: float = 8.0, err: float = 1.2,
                    seed: int = 0) -> dict:
    """A fronto-parallel textured plane at depth_m, seen from a source and a
    target 1 m ahead and 0.3 m right (a slight yaw): the target is built by
    ray-casting each target pixel to the plane and sampling the source
    texture there. The base depth is the truth times err."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.random((H, W, 3)).astype(np.float32), (0, 0), 1.2)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    K = np.array([[0.8 * W, 0, (W - 1) / 2], [0, 0.8 * W, (H - 1) / 2], [0, 0, 1.0]])
    yaw = math.radians(2.0)
    R = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]])
    t = np.array([0.3, 0.0, 1.0])
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    rays_t = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
    n = np.array([0.0, 0.0, 1.0])                       # the plane z = depth_m, source frame
    d_s = rays_t @ R                                     # R^T r, the ray in source axes
    s = (depth_m - n @ t) / (d_s @ n)
    Xs = s[..., None] * d_s + t
    us, vs = K[0, 0] * Xs[..., 0] / Xs[..., 2] + K[0, 2], K[1, 1] * Xs[..., 1] / Xs[..., 2] + K[1, 2]
    tgt = cv2.remap(tex, us.astype(np.float32), vs.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # the target pixels that saw the textured plane (the rest are black fill: a
    # real target photo has none, so they play the part of its unscored pixels)
    seen = ((us >= 0) & (us <= W - 1) & (vs >= 0) & (vs <= H - 1)).astype(np.uint8)
    to8 = lambda a: np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)
    return {"stem": "synthetic", "scene": "synthetic", "src": to8(tex), "tgt": to8(tgt),
            "d0": np.full((H, W), depth_m * err, np.float32), "static": seen,
            "K": K, "R": R, "t": t, "true_depth": depth_m}


def check(a) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    p = _synthetic_pair()
    b = to_batch([p], dev)
    net = VSDRNet().to(dev)
    with torch.no_grad():
        delta = net(b["src"], centred_log_depth(b["d0"]))
    assert float(delta.abs().max()) == 0.0, "zero init must reproduce the base exactly"
    print("check 1 PASS: the untrained refiner returns the base depth exactly")
    eye = {"K": b["K"], "R": torch.eye(3, device=dev)[None], "t": torch.zeros(1, 3, device=dev)}
    w, _g, inside = warp_to_source(b["src"], b["d0"], **eye)
    err = float(((w - b["src"]).abs() * inside).sum() / inside.sum().clamp_min(1))
    assert err < 1e-5, f"the identity warp must be exact (mean |err| {err})"
    print(f"check 2 PASS: identity warp exact (mean |err| {err:.2e})")
    wt, _g, ins = warp_to_source(b["tgt"], torch.full_like(b["d0"], p["true_depth"]), b["K"], b["R"], b["t"])
    m = ins & (wt.sum(1, keepdim=True) > 0)
    e_true = float(((wt - b["src"]).abs() * m).sum() / (m.sum() * 3).clamp_min(1))
    wb, _g, insb = warp_to_source(b["tgt"], b["d0"], b["K"], b["R"], b["t"])
    mb = insb & (wb.sum(1, keepdim=True) > 0)
    e_base = float(((wb - b["src"]).abs() * mb).sum() / (mb.sum() * 3).clamp_min(1))
    assert e_true < 0.5 * e_base, f"the true depth must explain the pair (|err| {e_true:.4f} vs base {e_base:.4f})"
    print(f"check 3 PASS: the true depth explains the pair (|err| {e_true:.4f}, the 20% wrong base {e_base:.4f})")
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(300):
        loss, parts = pair_loss(net, b, w_smooth=0.05, w_prior=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        d = b["d0"] * torch.exp(net(b["src"], centred_log_depth(b["d0"])))
    ratio = float(d.median() / p["true_depth"])
    assert abs(ratio - 1.0) < 0.05, f"training must bring the depth to the truth (median ratio {ratio:.3f})"
    print(f"check 4 PASS: 300 steps take the base (x1.20) to x{ratio:.3f} of the true depth "
          f"(photometric {parts['pe_base']:.4f} -> {parts['pe_ref']:.4f})")
    # 5 (v3): a LOCAL error with the base's scale right (as UniDepth's is on
    # nuScenes): log depth off by a smooth bump of zero mean, up to ~25%; the
    # stride-4, zero-mean correction must bring the shape back
    H, W = p["d0"].shape
    vv, uu = np.mgrid[0:H, 0:W]
    bump = np.exp(-(((uu - 0.6 * W) / (0.15 * W)) ** 2 + ((vv - 0.5 * H) / (0.25 * H)) ** 2))
    err = 0.25 * (bump - bump.mean())
    p5 = {**p, "d0": (p["true_depth"] * np.exp(err)).astype(np.float32)}
    b5 = to_batch([p5], dev)
    torch.manual_seed(0)
    net5 = VSDRNet().to(dev)
    opt = torch.optim.Adam(net5.parameters(), lr=2e-3)
    for _ in range(400):
        loss, parts = pair_loss(net5, b5, w_smooth=0.05, w_prior=0.0, stride=4, zero_mean=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        dl = post_delta(net5(b5["src"], centred_log_depth(b5["d0"])), b5["d0"], 4, True)
        d5 = (b5["d0"] * torch.exp(dl))[0, 0].cpu().numpy()
    r0 = np.log(p5["d0"] / p["true_depth"])
    r1 = np.log(d5 / p["true_depth"])
    s0, s1 = float(np.std(r0)), float(np.std(r1))
    assert s1 < 0.5 * s0, f"v3 must undo a local depth error (log-ratio spread {s0:.4f} -> {s1:.4f})"
    print(f"check 5 PASS: v3 (stride 4, zero mean) undoes a local zero-mean bump: the depth's log-ratio "
          f"spread {s0:.4f} -> {s1:.4f} (photometric {parts['pe_base']:.4f} -> {parts['pe_ref']:.4f})")
    # 6 (LTD, 18 Dec): the base 20% too far AND a local bump; the LiDAR (3% of
    # the pixels) alone, with the scale free, must bring the depth to the truth
    rng6 = np.random.default_rng(6)
    lz6 = np.where(rng6.random((H, W)) < 0.03, p["true_depth"], 0.0).astype(np.float16)
    p6 = {**p, "d0": (p["true_depth"] * 1.2 * np.exp(err)).astype(np.float32), "lz": lz6}
    b6 = to_batch([p6, _flip(p6)], dev)
    torch.manual_seed(0)
    net6 = VSDRNet(in_ch=3 + INPUTS["ltd"], delta_max=0.5).to(dev)
    opt = torch.optim.Adam(net6.parameters(), lr=2e-3)
    kw6 = dict(w_smooth=0.05, w_prior=0.0, stride=4, zero_mean=False, w_photo=0.0, w_lidar=1.0,
               inputs="ltd")
    _l, first = pair_loss(net6, b6, **kw6)
    for _ in range(400):
        loss, parts = pair_loss(net6, b6, **kw6)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        dl6 = post_delta(net6(b6["src"], net_inputs(b6["d0"], b6["K"], "ltd")), b6["d0"], 4, False)
        d6 = (b6["d0"] * torch.exp(dl6))[0, 0].cpu().numpy()
    r6 = np.log(d6 / p["true_depth"])
    med6, s6 = float(np.exp(np.median(r6))), float(np.std(r6))
    assert first["lidar_base"] > 0.15 and abs(first["lidar"] - first["lidar_base"]) < 1e-6, first
    assert abs(med6 - 1.0) < 0.03 and s6 < 0.5 * float(np.std(err)), (med6, s6)
    print(f"check 6 PASS: LTD, the LiDAR alone (3% of the pixels, scale free): the base x1.20 with a "
          f"bump -> x{med6:.3f}, log-ratio spread {float(np.std(err)):.4f} -> {s6:.4f} (LiDAR |log err| "
          f"{first['lidar_base']:.4f} -> {parts['lidar']:.4f})")
    lz_full = np.zeros((H, W), np.float16)
    lz_full[5, 7], lz_full[5, W - 1 - 7] = 3.0, 9.0
    pf = _flip({**p, "lz": lz_full})
    kin = net_inputs(to_batch([p], dev)["d0"], to_batch([p], dev)["K"], "ltd")
    kfl = net_inputs(to_batch([pf], dev)["d0"], to_batch([pf], dev)["K"], "ltd")
    assert pf["lz"][5, W - 1 - 7] == 3.0 and pf["lz"][5, 7] == 9.0
    assert torch.allclose(kfl[:, 2], -kin[:, 2].flip(-1), atol=1e-5) and torch.allclose(kfl[:, 3], kin[:, 3])
    print("check 7 PASS: a mirrored pair mirrors its LiDAR and its rays (azimuth negated, elevation kept)")
    print("ALL CHECKS PASS")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("check", help="synthetic tests of the warp, the zero init and the training")
    p = sub.add_parser("train", help="train the refiner on pairs")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--depth_dir", required=True, help="the base depth of each left photo (export_depth)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--ch", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--w_smooth", type=float, default=0.05)
    p.add_argument("--w_prior", type=float, default=0.01)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--delta_stride", type=int, default=4,
                   help="v3: the correction averaged over stride x stride cells (1 = per pixel, v1/v2)")
    p.add_argument("--zero_mean", type=int, default=1, choices=(0, 1),
                   help="v3: remove the correction's per-image mean, keeping the base's scale")
    p.add_argument("--photo", default="l1", choices=("l1", "dssim_l1"),
                   help="v3: the photometric error (dssim_l1 = monodepth2's, v1/v2)")
    p.add_argument("--exclude_scenes", nargs="+", default=None,
                   help="leave these scenes out of training (they become the held-out set)")
    p.add_argument("--backbone", default="none", choices=sorted(BACKBONES),
                   help="v2: frozen pretrained features at the bottleneck (da2s: Depth Anything "
                        "V2 Small's encoder, in the HF cache); none = v1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lidar_dir", default=None,
                   help="LTD: nuscenes_pairs.py lidar's export for these pairs (the source's LiDAR); "
                        "reported, and trained with --w_lidar; the checkpoint is chosen by it")
    p.add_argument("--w_lidar", type=float, default=0.0, help="LTD: weight of the LiDAR |log depth| term")
    p.add_argument("--w_photo", type=float, default=1.0, help="weight of the photometric term (0: LiDAR only)")
    p.add_argument("--inputs", default="v3", choices=sorted(INPUTS),
                   help="the net's inputs besides RGB: v3 = centred log depth; ltd = + absolute log "
                        "depth and the pixel's ray")
    p.add_argument("--delta_max", type=float, default=DELTA_MAX,
                   help="|log depth| correction bound (0.3: x0.74..x1.35; 0.5: x0.61..x1.65)")
    p.add_argument("--photo_mask", default="base", choices=("base", "both"),
                   help="photometric pixels: inside the target under the base warp (v3), or under "
                        "both the base and the refined warp (LTD: a nearer depth is not charged "
                        "for the border it carries out of the frame)")
    p.add_argument("--max_pairs", type=int, default=0, help="train on a fixed random subset of this many pairs")
    p.add_argument("--max_val", type=int, default=0, help="score at most this many held-out pairs")
    p.add_argument("--workers", type=int, default=8, help="threads loading the pairs")
    p = sub.add_parser("export", help="refined depth for pairs, as a --depth_dir export")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--depth_dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow_train_pairs", action="store_true",
                   help="export the refiner's own training pairs (a smoke test, never a result)")
    a = ap.parse_args()
    {"check": check, "train": train, "export": export}[a.mode](a)


if __name__ == "__main__":
    main()
