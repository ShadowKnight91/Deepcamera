"""
amodal_completer.py -- complete each PERSON's hidden part before it is lifted
==============================================================================
The amodal FRONT-END (2026-10-21).

WHY. The renderer lifts a person as a billboard cut to the pixels the photo
shows (PersonModule.build_3d_proxy): when a car hides someone's legs and the
camera moves until the car no longer covers them, the coarse render has a grey
hole there and the target-view labels do not say "person", so nothing
downstream knows legs belong there. Vehicles never had this problem -- they are
lifted as whole 3D boxes -- which fits the parity per-actor result (wins on
vehicles, ties on people and on occluded actors). Job 66229640 tried to carry
the hidden appearance through the actor tokens instead (amod_tgt / amod_enc):
the sampled check fell ~1.5 dB with amod_tgt at 72% of the gradient, and
actor guidance x5/3 moved the parity runs' outputs by < 0.01 VGG -- the tokens
are too weak a channel to paint a body part.

WHAT. A small U-Net that sees one person in a square window sized from their
depth (WIN_BODY x a PERSON_HEIGHT_M body at that distance, centred on the
visible part, so the whole body fits wherever the visible part sits in it) as
RGB + the visible mask + `allowed` (the source shows something NEARER than the
person there, or it is beyond the frame edge), and predicts the person's whole
mask and the colour of the hidden part. Trained on carla_data_amodal's
simulator ground truth (each actor re-rendered with everything in front of it
removed, amodal_data.py) plus synthetic occlusions of people that ground truth
shows whole -- real occlusions are scarce (~0.5 usable hidden actors a pair).
Config.amodal_completer then spans the person's billboard over the completed
body (PersonModule).

THE INVARIANT. A completed pixel is only ever added where `allowed`. So at a
zero camera move every added pixel is behind its occluder or off-screen, and
the coarse render is identical to the uncompleted one; only a move that
uncovers the hidden part shows it. test_amodal_completer.py checks this on the
real renderer.

Blur in the hidden colour is acceptable: the refiner redraws texture. What
the front-end needs is the right extent, the right colours, and the "person"
label in the target view.

Import-light: numpy + torch. The training CLI imports pipeline2_carla_v2 for
the dataset (town split, FOV resampling, label remap) and amodal_data.

  python amodal_completer.py train    --amodal_dir D --output C.pt
  python amodal_completer.py validate --amodal_dir D --checkpoint C.pt [--split val]
  python amodal_completer.py selftest
"""
import argparse
import hashlib
import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("amodal_completer")

COMPLETER_FORMAT = 1
WIN_RES = 128               # the network's window resolution
PERSON_HEIGHT_M = 1.8
WIN_BODY = 2.0              # window side = this x the body height at the person's depth
WIN_MAX_FRAC = 2.0          # ... at most this x the image's larger side
NEAR_ABS_M, NEAR_REL = 0.5, 0.05   # "nearer than the person": the occlusion_cue threshold
MIN_VISIBLE_PX = 100        # PersonModule.extract_instances skips smaller people
MIN_ADDED_PX = 16           # fewer completed pixels than this: keep the plain billboard
HIDDEN_WEIGHT = 3.0
GREY = 128                  # RGB beyond the frame (0 in [-1, 1], as context_crop)
CHANNELS = (24, 48, 96, 192, 192)
# The window geometry is part of what a checkpoint learned; a loader refuses a
# checkpoint trained with different values rather than feed it other windows.
GEOMETRY = {"res": WIN_RES, "person_height_m": PERSON_HEIGHT_M, "win_body": WIN_BODY,
            "near_abs_m": NEAR_ABS_M, "near_rel": NEAR_REL}


def file_tag(path) -> str:
    """First 10 hex of the file's SHA-1. Names the coarse caches a completer
    produced (Config.coarse_cache_key) and lets a run or an evaluation refuse a
    completer file that changed under it."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


# ─────────────────────────────────────────────────────────────────────────────
#  WINDOW GEOMETRY  (numpy)
# ─────────────────────────────────────────────────────────────────────────────
def visible_box(visible: np.ndarray) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1), exclusive, of a non-empty boolean mask."""
    ys, xs = np.nonzero(visible)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def person_window(box: Tuple[int, int, int, int], zc: float, focal: float,
                  image_hw: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Square window (x0, y0, x1, y1), exclusive, in image pixels -- it may
    extend past the frame. Side WIN_BODY x the height a PERSON_HEIGHT_M person
    has at depth zc, centred on the visible box: wherever the visible part sits
    in the body (head only, legs only), the whole body is inside."""
    x0, y0, x1, y1 = box
    body = PERSON_HEIGHT_M * focal / max(float(zc), 0.5)
    side = max(WIN_BODY * body, 1.25 * max(x1 - x0, y1 - y0), 16.0)
    side = int(math.ceil(min(side, WIN_MAX_FRAC * max(image_hw))))
    wx0 = int(math.floor(0.5 * (x0 + x1) - 0.5 * side))
    wy0 = int(math.floor(0.5 * (y0 + y1) - 0.5 * side))
    return wx0, wy0, wx0 + side, wy0 + side


def nearer_than(depth: np.ndarray, zc: float, visible: np.ndarray) -> np.ndarray:
    """Pixels whose depth is below the person's by max(0.5 m, 5%) -- what can
    hide part of them. Not the person's own pixels."""
    return (depth < zc - max(NEAR_ABS_M, NEAR_REL * zc)) & ~visible


def crop_window(arr: np.ndarray, win: Tuple[int, int, int, int], fill) -> np.ndarray:
    """arr (H, W[, C]) -> its window (side, side[, C]), `fill` beyond the frame."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = win
    out = np.full((y1 - y0, x1 - x0) + arr.shape[2:], fill, dtype=arr.dtype)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 > cx0 and cy1 > cy0:
        out[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = arr[cy0:cy1, cx0:cx1]
    return out


def window_maps(rgb: np.ndarray, visible: np.ndarray, depth: np.ndarray, zc: float,
                win: Tuple[int, int, int, int]):
    """Native-resolution maps over `win`: rgb (s, s, 3) uint8 (GREY beyond the
    frame), visible (s, s) bool, and allowed (s, s) bool -- nearer than the
    person or beyond the frame: the only pixels a completion may add."""
    rgb_w = crop_window(rgb, win, GREY)
    vis_w = crop_window(visible, win, False)
    near_w = crop_window(nearer_than(depth, zc, visible), win, False)
    inside = crop_window(np.ones(visible.shape, bool), win, False)
    return rgb_w, vis_w, near_w | ~inside


def _resize(x: np.ndarray, res: int, mode: str = "area") -> np.ndarray:
    """(h, w) or (h, w, c) -> (res, res[, c]) float32, with torch (no cv2:
    this module stays testable on a laptop)."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    t = torch.from_numpy(a)
    t = t[None, None] if a.ndim == 2 else t.permute(2, 0, 1)[None]
    if mode == "area" and (t.shape[-1] < res or t.shape[-2] < res):
        mode = "bilinear"                      # area only shrinks
    kw = {"align_corners": False} if mode == "bilinear" else {}
    t = F.interpolate(t, size=(res, res), mode=mode, **kw)
    return t[0, 0].numpy() if a.ndim == 2 else t[0].permute(1, 2, 0).numpy()


def make_input(rgb_w: np.ndarray, vis_w: np.ndarray, allowed_w: np.ndarray,
               res: int = WIN_RES) -> np.ndarray:
    """(5, res, res) float32 in [-1, 1]: RGB, visible mask, allowed mask."""
    rgb = _resize(rgb_w.astype(np.float32) / 127.5 - 1.0, res)
    vis = _resize(vis_w.astype(np.float32), res)
    alw = _resize(allowed_w.astype(np.float32), res)
    return np.concatenate([rgb.transpose(2, 0, 1), vis[None] * 2.0 - 1.0,
                           alw[None] * 2.0 - 1.0]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────────────────────────────────────
def _blk(i: int, o: int, dil: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, dil, dilation=dil), nn.GroupNorm(8, o), nn.SiLU())


class CompleterNet(nn.Module):
    """(N, 5, R, R) -> mask logit (N, 1, R, R) and RGB (N, 3, R, R) in [-1, 1].
    A plain U-Net, R -> R/16 and back with skip connections; the dilated
    bottleneck lets every output pixel see the whole window (legs are decided
    from a torso half a window away)."""

    def __init__(self, ch: Sequence[int] = CHANNELS):
        super().__init__()
        self.ch = tuple(int(c) for c in ch)
        c = self.ch
        self.inp = _blk(5, c[0])
        self.down = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c[i - 1], c[i], 4, 2, 1), nn.GroupNorm(8, c[i]), nn.SiLU(),
                          _blk(c[i], c[i]))
            for i in range(1, len(c)))
        self.mid = nn.Sequential(_blk(c[-1], c[-1], 2), _blk(c[-1], c[-1], 4))
        self.up = nn.ModuleList(
            nn.Sequential(_blk(c[i] + c[i - 1], c[i - 1]), _blk(c[i - 1], c[i - 1]))
            for i in range(len(c) - 1, 0, -1))
        self.out = nn.Conv2d(c[0], 4, 3, 1, 1)

    def forward(self, x: torch.Tensor):
        h = self.inp(x)
        skips = [h]
        for d in self.down:
            h = d(h)
            skips.append(h)
        h = self.mid(h)
        skips.pop()                                   # the bottleneck level itself
        for u in self.up:
            h = u(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"),
                             skips.pop()], 1))
        y = self.out(h)
        return y[:, :1], torch.tanh(y[:, 1:])


def completer_loss(mlogit: torch.Tensor, rgb_p: torch.Tensor, x: torch.Tensor,
                   tgt_mask: torch.Tensor, tgt_rgb: torch.Tensor):
    """All (N, c, R, R); x is the network input. A completion may only add
    pixels that are allowed and not visible (`free`), so the mask is scored
    there alone (hidden pixels x HIDDEN_WEIGHT): BCE + soft Dice. Colour is
    scored on the hidden pixels: L1, plus L1 of 8x8-pooled colour so the
    trousers come out the right colour even where the detail cannot.
    Returns (loss, {name: float})."""
    vis = (x[:, 3:4] > 0).float()
    free = (x[:, 4:5] > 0).float() * (1.0 - vis)
    hid = (tgt_mask > 0.5).float() * free
    w = free * (1.0 + (HIDDEN_WEIGHT - 1.0) * hid)
    bce = ((F.binary_cross_entropy_with_logits(mlogit, hid, reduction="none") * w).sum()
           / w.sum().clamp(min=1.0))
    p = torch.sigmoid(mlogit) * free
    dice = (1.0 - (2.0 * (p * hid).sum((1, 2, 3)) + 1.0)
            / (p.sum((1, 2, 3)) + hid.sum((1, 2, 3)) + 1.0)).mean()
    l1 = ((rgb_p - tgt_rgb).abs() * hid).sum() / (3.0 * hid.sum()).clamp(min=1.0)
    den = F.avg_pool2d(hid, 8)
    mp = F.avg_pool2d(rgb_p * hid, 8) / den.clamp(min=1e-6)
    mt = F.avg_pool2d(tgt_rgb * hid, 8) / den.clamp(min=1e-6)
    l1c = ((mp - mt).abs() * den).sum() / (3.0 * den.sum()).clamp(min=1e-6)
    loss = bce + 0.5 * dice + l1 + l1c
    return loss, {k: float(v.detach()) for k, v in
                  (("bce", bce), ("dice", dice), ("l1", l1), ("l1c", l1c))}


# ─────────────────────────────────────────────────────────────────────────────
#  INFERENCE  (what the front-end calls)
# ─────────────────────────────────────────────────────────────────────────────
def _pick_device() -> torch.device:
    """AMODAL_COMPLETER_DEVICE (cpu / cuda / cuda:1), else the GPU when there is
    one -- but never inside a DataLoader worker, where a forked process cannot
    initialise CUDA."""
    want = os.environ.get("AMODAL_COMPLETER_DEVICE", "auto")
    if want != "auto":
        return torch.device(want)
    in_worker = torch.utils.data.get_worker_info() is not None
    return torch.device("cuda" if torch.cuda.is_available() and not in_worker else "cpu")


def save_completer(net: CompleterNet, path, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ck = {"format": COMPLETER_FORMAT, "arch": {"ch": list(net.ch), **GEOMETRY},
          "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **meta}
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(ck, tmp)
    os.replace(tmp, path)


class AmodalCompleter:
    """A trained CompleterNet behind the front-end's one call, complete()."""

    def __init__(self, path, device: Optional[torch.device] = None):
        ck = torch.load(path, map_location="cpu")
        if int(ck.get("format", -1)) != COMPLETER_FORMAT:
            raise SystemExit(f"{path}: amodal completer format {ck.get('format')}, "
                             f"this code reads {COMPLETER_FORMAT}")
        arch = ck["arch"]
        bad = {k: (arch.get(k), v) for k, v in GEOMETRY.items() if arch.get(k) != v}
        if bad:
            raise SystemExit(f"{path} was trained with window geometry {bad} "
                             f"(checkpoint, this code): retrain it, or restore the "
                             f"constants in amodal_completer.py")
        self.path, self.tag = str(path), file_tag(path)
        self.device = device or _pick_device()
        self.net = CompleterNet(arch["ch"])
        self.net.load_state_dict(ck["state"])
        self.net.to(self.device).eval()
        self.res = int(arch["res"])
        self.val = ck.get("val", {})
        self._lock = threading.Lock()

    @torch.no_grad()
    def complete(self, rgb: np.ndarray, depth: np.ndarray,
                 people: List[Tuple[np.ndarray, float]], focal: float,
                 force: Optional[List[Optional[np.ndarray]]] = None,
                 free: bool = False) -> List[Optional[dict]]:
        """rgb (H, W, 3) uint8, depth (H, W) metres, people = [(visible mask
        (H, W) bool, median depth)]. Per person, None (nothing to complete) or
          box      (x0, y0, x1, y1) exclusive image pixels of the WHOLE person
                   (may extend past the frame)
          texture  (h, w, 3) uint8: the photo where visible, the completion
                   where hidden
          alpha    (h, w) uint8: the whole-person mask
          hidden   (h, w) bool: the completed part (alpha minus visible) --
                   always inside `allowed`, see the module docstring.
        force (2026-10-29, eval_amodal's oracle ceiling): one entry per person,
        None or a whole-body mask (H, W) bool, e.g. the simulator's ground
        truth. A person given one is completed over THAT mask's pixels instead
        of the predicted ones -- still only inside `allowed`, the window and
        beyond the visible part -- in the network's colours.
        free (2026-10-30, the oracle's B2): a forced mask is used outside
        `allowed` too, to measure what that rule costs. The zero-move
        invariant then does not hold, so it needs force; people whose entry is
        None keep the rule."""
        H, W = depth.shape
        if force is not None and len(force) != len(people):
            raise ValueError(f"force has {len(force)} entries for {len(people)} people")
        if free and force is None:
            raise ValueError("free needs force: only a given mask may go outside `allowed`")
        items, xs = [], []
        for idx, (vis, zc) in enumerate(people):
            if int(vis.sum()) < MIN_VISIBLE_PX:
                items.append(None)
                continue
            win = person_window(visible_box(vis), zc, focal, (H, W))
            rgb_w, vis_w, alw_w = window_maps(rgb, vis, depth, zc, win)
            f_w = (crop_window(np.asarray(force[idx], bool), win, False)
                   if force is not None and force[idx] is not None else None)
            room_w = np.ones_like(alw_w) if free and f_w is not None else alw_w
            if not (room_w & ~vis_w).any():
                items.append(None)                    # nothing could hide any of them
                continue
            xs.append(make_input(rgb_w, vis_w, alw_w, self.res))
            items.append((win, rgb_w, vis_w, room_w, f_w))
        out: List[Optional[dict]] = [None] * len(people)
        if not xs:
            return out
        with self._lock:                              # one forward at a time per model
            ml, rp = self.net(torch.from_numpy(np.stack(xs)).to(self.device))
        prob = torch.sigmoid(ml).float().cpu().numpy()[:, 0]
        rgbp = rp.float().cpu().numpy().transpose(0, 2, 3, 1)
        k = 0
        for i, it in enumerate(items):
            if it is None:
                continue
            win, rgb_w, vis_w, room_w, f_w = it
            s = vis_w.shape[0]
            pred = (_resize(prob[k], s, "bilinear") > 0.5) if f_w is None else f_w
            add = pred & room_w & ~vis_w
            if int(add.sum()) >= MIN_ADDED_PX:
                col = _resize(rgbp[k], s, "bilinear")
                whole = vis_w | add
                bx0, by0, bx1, by1 = visible_box(whole)
                tex = rgb_w.copy()
                tex[add] = np.clip(np.rint((col[add] + 1.0) * 127.5), 0, 255).astype(np.uint8)
                out[i] = {"box": (win[0] + bx0, win[1] + by0, win[0] + bx1, win[1] + by1),
                          "texture": tex[by0:by1, bx0:bx1].copy(),
                          "alpha": whole[by0:by1, bx0:bx1].astype(np.uint8),
                          "hidden": add[by0:by1, bx0:bx1].copy()}
            k += 1
        return out


_CACHE: Dict[Tuple[str, str], AmodalCompleter] = {}
_CACHE_LOCK = threading.Lock()


def get_completer(path, tag: Optional[str] = None) -> AmodalCompleter:
    """The process's one copy of the completer at `path` (per device). `tag`
    (Config.amodal_completer_tag, recorded with the run) must match the file:
    a completer retrained under the same name would otherwise render a
    different scene from the one the run was trained on."""
    dev = _pick_device()
    key = (str(Path(path).resolve()), str(dev))
    with _CACHE_LOCK:
        c = _CACHE.get(key)
        if c is None:
            c = AmodalCompleter(path, device=dev)
            _CACHE[key] = c
            log.info(f"amodal completer {path} (hash {c.tag}) on {dev}"
                     + (f" | val hidden IoU {c.val.get('iou_hidden')}" if c.val else ""))
    if tag and c.tag != tag:
        raise SystemExit(f"amodal completer {path} has hash {c.tag}, but this run expects "
                         f"{tag}: the file changed after the run was trained. Restore that "
                         f"file, or retrain the run on the new one.")
    return c


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING EXAMPLES  (numpy)
# ─────────────────────────────────────────────────────────────────────────────
def _targets(mask_w: np.ndarray, rgb_w: np.ndarray, res: int) -> dict:
    return {"mask": (_resize(mask_w.astype(np.float32), res) > 0.5)[None].astype(np.float32),
            "rgb": (_resize(rgb_w.astype(np.float32) / 127.5 - 1.0, res)
                    .transpose(2, 0, 1).astype(np.float32))}


def example_from_record(rgb: np.ndarray, depth: np.ndarray, visible: np.ndarray,
                        amodal: np.ndarray, amodal_rgb: np.ndarray, focal: float,
                        res: int = WIN_RES) -> Optional[dict]:
    """A REAL example: the photo as it is, against the simulator's whole person.
    amodal (H, W) bool is that person's full mask, amodal_rgb (H, W, 3) the
    frame with their occluder-free re-render pasted inside it."""
    if int(visible.sum()) < MIN_VISIBLE_PX:
        return None
    zc = float(np.median(depth[visible]))
    win = person_window(visible_box(visible), zc, focal, visible.shape)
    rgb_w, vis_w, alw_w = window_maps(rgb, visible, depth, zc, win)
    return {"x": make_input(rgb_w, vis_w, alw_w, res),
            **_targets(crop_window(amodal | visible, win, False),
                       crop_window(amodal_rgb, win, GREY), res)}


SYNTH_KINDS = ("bottom", "side", "pole", "blob", "frame")
SYNTH_P = (0.4, 0.2, 0.1, 0.15, 0.15)


def synthetic_example(rgb: np.ndarray, depth: np.ndarray, visible: np.ndarray,
                      focal: float, rng: np.random.Generator,
                      res: int = WIN_RES) -> Optional[dict]:
    """A person the ground truth shows WHOLE, occluded on purpose. The occluder
    is a car-like band across the bottom, a side, a pole, an ellipse (another
    pedestrian, a post box) -- textured with a patch of the same frame from
    somewhere else -- or the frame edge (everything beyond a line is outside:
    grey, allowed). The target is the person as photographed. None when the
    draw hides < 10% or > 75% of them, or they are already cut by the frame."""
    if int(visible.sum()) < 4 * MIN_VISIBLE_PX:
        return None
    H, W = visible.shape
    bx0, by0, bx1, by1 = visible_box(visible)
    if bx0 <= 1 or by0 <= 1 or bx1 >= W - 1 or by1 >= H - 1:
        return None
    zc = float(np.median(depth[visible]))
    win = person_window((bx0, by0, bx1, by1), zc, focal, (H, W))
    rgb_w, vis_w, alw_w = window_maps(rgb, visible, depth, zc, win)
    s = vis_w.shape[0]
    px0, py0, px1, py1 = bx0 - win[0], by0 - win[1], bx1 - win[0], by1 - win[1]
    pw, ph = px1 - px0, py1 - py0
    yy, xx = np.mgrid[0:s, 0:s]
    kind = SYNTH_KINDS[int(rng.choice(len(SYNTH_KINDS), p=SYNTH_P))]
    if kind == "bottom":
        top = py0 + rng.uniform(0.3, 0.8) * ph
        occ = ((yy >= top) & (xx >= px0 - rng.uniform(0.1, 1.5) * pw)
               & (xx < px1 + rng.uniform(0.1, 1.5) * pw))
    elif kind == "side":
        f = rng.uniform(0.25, 0.6)
        occ = (xx < px0 + f * pw) if rng.random() < 0.5 else (xx >= px1 - f * pw)
        occ &= (yy >= py0 - rng.uniform(0, 0.3) * ph) & (yy < py1 + rng.uniform(0, 0.3) * ph)
    elif kind == "pole":
        c, hw = px0 + rng.uniform(0.2, 0.8) * pw, 0.5 * rng.uniform(0.15, 0.35) * pw
        occ = np.abs(xx - c) < max(hw, 1.0)
    elif kind == "blob":
        cx_, cy_ = px0 + rng.uniform(0, 1) * pw, py0 + rng.uniform(0.3, 1.0) * ph
        ax, ay = max(rng.uniform(0.3, 0.8) * pw, 2.0), max(rng.uniform(0.2, 0.5) * ph, 2.0)
        occ = ((xx - cx_) / ax) ** 2 + ((yy - cy_) / ay) ** 2 < 1.0
    else:                                             # frame edge
        side = rng.integers(3)
        occ = (xx < px0 + rng.uniform(0.2, 0.6) * pw if side == 0 else
               xx >= px1 - rng.uniform(0.2, 0.6) * pw if side == 1 else
               yy >= py0 + rng.uniform(0.4, 0.8) * ph)
    frac = (vis_w & occ).sum() / max(1, int(vis_w.sum()))
    vis_in = vis_w & ~occ
    if not 0.10 <= frac <= 0.75 or int(vis_in.sum()) < MIN_VISIBLE_PX:
        return None
    rgb_in = rgb_w.copy()
    if kind == "frame":
        rgb_in[occ] = GREY
    else:
        dx, dy = int(rng.integers(-W // 2, W // 2 + 1)), int(rng.integers(-H // 4, H // 4 + 1))
        patch = crop_window(rgb, (win[0] + dx, win[1] + dy, win[2] + dx, win[3] + dy), GREY)
        rgb_in[occ] = patch[occ]
    return {"x": make_input(rgb_in, vis_in, alw_w | occ, res), **_targets(vis_w, rgb_w, res)}


def collate(items):
    """Dataset items are LISTS of examples (a frame holds several people)."""
    flat = [e for it in items for e in it]
    if not flat:
        return None
    return {k: torch.from_numpy(np.stack([e[k] for e in flat])) for k in ("x", "mask", "rgb")}


class CompleterData(torch.utils.data.Dataset):
    """Training / validation examples from a carla_data_amodal split, both
    views of every pair. Walkers only (riders share an id with their bicycle).
      hidden >= 5% of the person:   a REAL example, always
      whole person (< 2% hidden):   a SYNTHETIC occlusion (p = synthetic), and
                                    the real, unoccluded view (p = real_whole)
                                    so the network also learns not to add
    train=False: real examples of people >= 10% hidden only (the validation
    set), with a fixed per-sample seed."""

    def __init__(self, amodal_dir: str, split: str, train: bool = True, synthetic: float = 0.7,
                 real_whole: float = 0.3, max_per_sample: int = 12, cfg=None):
        from pipeline2_carla_v2 import CARLADataset, Config
        from amodal_data import AmodalGate, has_amodal
        self.cfg = cfg or Config()
        self.root = Path(amodal_dir)
        self.base = CARLADataset(amodal_dir, self.cfg, split=split,
                                 val_split=self.cfg.val_split, lean=False)
        self.base.samples = [d for d in self.base.samples if has_amodal(d)]
        if not self.base.samples:
            raise SystemExit(f"{amodal_dir}: no {split} samples with amodal.npz")
        self.train, self.synthetic, self.real_whole = train, synthetic, real_whole
        self.max_per_sample = max_per_sample
        self.gate = AmodalGate()
        self.focal = float(self.cfg.focal_length)

    def __len__(self):
        return len(self.base.samples)

    def __getitem__(self, i: int) -> List[dict]:
        from amodal_data import CLS_PERSON, KIND_WALKER, hidden_fraction, load_amodal
        rng = (np.random.default_rng([int(torch.initial_seed() % (2 ** 32)), i]) if self.train
               else np.random.default_rng([12345, i]))
        s = self.base[i]
        rec = load_amodal(self.root / s["sample_name"])
        out = []
        for view in ("src", "tgt"):
            rgb = ((s[f"{view}_rgb"].permute(1, 2, 0).numpy() + 1.0) * 127.5
                   ).round().clip(0, 255).astype(np.uint8)
            depth = s[f"{view}_depth"][0].numpy().astype(np.float32)
            inst = s[f"{view}_instance"][0].numpy()
            seg = s[f"{view}_seg"][0].numpy()
            H, W = depth.shape
            for j in range(rec.n):
                if (int(rec["cls"][j]) != CLS_PERSON or int(rec["kind"][j]) != KIND_WALKER
                        or not self.gate.usable(rec, j, view)):
                    continue
                c = rec.crop(j, view)
                (x0, y0, x1, y1), crgb, cmask, _d = c
                if x1 > W or y1 > H:
                    continue                          # recorded at another resolution
                vis = (inst == int(rec["inst_id"][j])) & (seg == 1)
                if int(vis.sum()) < MIN_VISIBLE_PX:
                    continue
                hf = hidden_fraction(rec, j, view)
                if hf >= (0.05 if self.train else 0.10):
                    amodal = np.zeros((H, W), bool)
                    amodal[y0:y1, x0:x1] = cmask
                    full = rgb.copy()
                    full[y0:y1, x0:x1][cmask] = crgb[cmask]
                    ex = example_from_record(rgb, depth, vis, amodal, full, self.focal)
                elif self.train and hf < 0.02:
                    ex = None
                    if rng.random() < self.synthetic:
                        ex = synthetic_example(rgb, depth, vis, self.focal, rng)
                    if ex is None and rng.random() < self.real_whole:
                        ex = example_from_record(rgb, depth, vis, vis, rgb, self.focal)
                else:
                    ex = None
                if ex is not None:
                    out.append(ex)
        if len(out) > self.max_per_sample:
            out = [out[k] for k in rng.choice(len(out), self.max_per_sample, replace=False)]
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  REAL PEOPLE WITH PASTED OCCLUDERS (2026-11-14, idea 3: the "why a simulator"
#  evidence). Any folder of real street photos, no annotations: the scene's
#  own estimators find people who stand WHOLE in the photo, and
#  synthetic_example hides part of each behind a pasted occluder, the target
#  being the person as photographed (pix2gestalt / WALT-style supervision).
#  Train with it, without it, or with it alone, and score all three on the
#  simulator's natural occlusions AND on held-out real people: what the
#  simulator buys over pasted occluders, measured.
# ─────────────────────────────────────────────────────────────────────────────
REAL_PREP_FORMAT = 1
REAL_VAL_EVERY = 5          # the last fifth of the photos (by name) is held out for validation
REAL_MIN_ASPECT = 1.5       # standing: this many times taller than wide
REAL_MAX_NEAR_RIM = 0.10    # at most this share of a person's outline touches something nearer
REAL_GROUND = (3, 4, 6)     # road, sidewalk, terrain under the feet


def whole_people(rgb: np.ndarray, depth: np.ndarray, labels: np.ndarray, inst: np.ndarray,
                 valid: Optional[np.ndarray] = None, ground: bool = True) -> List[int]:
    """Instance ids of the people a photo shows WHOLE, as far as its own maps
    can tell: at least 4 x MIN_VISIBLE_PX pixels, standing-shaped, the box
    inside the valid rows with a pixel to spare, ground under the feet (unless
    ground=False), and at most REAL_MAX_NEAR_RIM of the outline against
    something nearer (another person or a car in front would make the target
    an incomplete body)."""
    H, W = labels.shape
    valid = np.ones((H, W), bool) if valid is None else valid
    out = []
    for iid in np.unique(inst[labels == 1]):
        if iid <= 0:
            continue
        m = (inst == iid) & (labels == 1)
        if int(m.sum()) < 4 * MIN_VISIBLE_PX:
            continue
        x0, y0, x1, y1 = visible_box(m)
        if (y1 - y0) < REAL_MIN_ASPECT * (x1 - x0):
            continue
        rows = np.nonzero(valid.any(1))[0]
        if x0 <= 1 or x1 >= W - 1 or rows.size == 0 or y0 <= rows[0] + 1 or y1 >= rows[-1]:
            continue
        below = labels[y1:min(H, y1 + 3), x0:x1]
        if below.size == 0 or (ground and float(np.isin(below, REAL_GROUND).mean()) < 0.5):
            continue
        zc = float(np.median(depth[m]))
        rim = (np.pad(m, 1)[2:, 1:-1] | np.pad(m, 1)[:-2, 1:-1]
               | np.pad(m, 1)[1:-1, 2:] | np.pad(m, 1)[1:-1, :-2]) & ~m
        if float(nearer_than(depth, zc, m)[rim].mean()) > REAL_MAX_NEAR_RIM:
            continue
        out.append(int(iid))
    return out


def prepare_real_people(image_dir: str, out_dir: str, parse_scale: int = 2,
                        every: int = 1, ground: bool = True) -> dict:
    """Run the estimators once over a folder of photos (pipeline2_provenance's
    letterbox_photo: the canvas, people-as-rulers depth) and keep, per photo
    with at least one whole person, <out_dir>/<photo>.npz: rgb, depth, labels,
    instances, valid, and the ids of the whole people. every > 1 keeps every
    N-th photo by name (video frames: consecutive ones repeat the same people);
    ground=False drops the ground-underfoot test (an indoor floor is not a
    Cityscapes road)."""
    from pipeline2_carla_v2 import Config, Pipeline2
    from pipeline2_provenance import letterbox_photo, default_band, _read_photo
    cfg = Config()
    band = default_band(cfg)
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in Path(image_dir).iterdir()
                   if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))[::max(1, int(every))]
    kept = people = 0
    for f in files:
        rgb = _read_photo(f)
        if rgb is None:
            continue
        canvas, parsed = letterbox_photo(rgb, cfg, band, parts, parse_scale)
        lab = np.asarray(parsed["label_map"]).astype(np.int32)
        inst = np.asarray(parsed["instance_map"]).astype(np.int32)
        depth = np.asarray(parsed["depth_map"]).astype(np.float32)
        ids = whole_people(canvas, depth, lab, inst, parsed.get("valid"), ground=ground)
        if not ids:
            continue
        np.savez_compressed(out / f"{f.stem}.npz", format=np.int32(REAL_PREP_FORMAT),
                            rgb=canvas, depth=depth.astype(np.float16), labels=lab.astype(np.uint8),
                            inst=inst, valid=np.asarray(parsed["valid"]), people=np.asarray(ids, np.int32),
                            focal=np.float32(cfg.focal_length))
        kept += 1
        people += len(ids)
    info = {"photos": len(files), "kept": kept, "whole_people": people, "every": int(every),
            "ground": bool(ground)}
    (out / "prepared.json").write_text(json.dumps(info, indent=2))
    log.info(f"prepare_real_people: {json.dumps(info)} -> {out}")
    return info


class RealPeopleData(torch.utils.data.Dataset):
    """prepare_real_people's photos, the LAST 1/REAL_VAL_EVERY of them by name
    held out for validation: a contiguous block, so frames of one video (the
    Mall dataset: the same people in consecutive frames) never put a person in
    both splits. Each whole person behind a synthetic occluder
    (synthetic_example); train draws new occluders every epoch, val a fixed
    draw per photo."""

    def __init__(self, prep_dir: str, split: str = "train", max_per_sample: int = 12):
        files = sorted(Path(prep_dir).glob("*.npz"))
        n_val = max(1, len(files) // REAL_VAL_EVERY) if len(files) > 1 else 0
        self.files = files[len(files) - n_val:] if split == "val" else files[:len(files) - n_val]
        if not self.files:
            raise SystemExit(f"{prep_dir}: no prepared {split} photos (run prepare_real first)")
        self.train, self.max_per_sample = split == "train", max_per_sample

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i: int) -> List[dict]:
        rng = (np.random.default_rng([int(torch.initial_seed() % (2 ** 32)), i]) if self.train
               else np.random.default_rng([54321, i]))
        with np.load(self.files[i]) as z:
            rgb, depth, inst = z["rgb"], z["depth"].astype(np.float32), z["inst"]
            ids, focal = z["people"], float(z["focal"])
        out = []
        for iid in ids:
            ex = None
            for _try in range(4):             # a draw can hide too little or too much
                ex = synthetic_example(rgb, depth, inst == int(iid), focal, rng)
                if ex is not None:
                    break
            if ex is not None:
                out.append(ex)
        if len(out) > self.max_per_sample:
            out = [out[k] for k in rng.choice(len(out), self.max_per_sample, replace=False)]
        return out


class _Mixed(torch.utils.data.Dataset):
    """The simulator's frames plus real photos at `frac` of the items (the real
    ones cycled), or the real ones alone (frac 1)."""

    def __init__(self, sim, real, frac: float):
        self.sim, self.real = sim, real
        n_sim = 0 if (sim is None or frac >= 1.0) else len(sim)
        self.n_sim = n_sim
        self.n_real = len(real) if n_sim == 0 else int(round(n_sim * frac / (1.0 - frac)))

    def __len__(self):
        return self.n_sim + self.n_real

    def __getitem__(self, i: int):
        return self.sim[i] if i < self.n_sim else self.real[(i - self.n_sim) % len(self.real)]


# ─────────────────────────────────────────────────────────────────────────────
#  TRAIN / VALIDATE
# ─────────────────────────────────────────────────────────────────────────────
def _psnr(sse: float, n: float) -> Optional[float]:
    if n <= 0 or sse <= 0:
        return None
    return round(10.0 * math.log10(4.0 / (sse / n)), 3)     # [-1, 1]: peak-to-peak 2


@torch.no_grad()
def evaluate(net: CompleterNet, loader, device) -> dict:
    """On the completable hidden pixels (hidden in the photo, allowed): mask
    IoU / precision / recall, and PSNR of the completion against two do-nothing
    fills -- grey (today's coarse-render hole) and the person's mean visible
    colour (what a vehicle's unseen faces get)."""
    net.eval()
    t = dict(inter=0.0, union=0.0, pred=0.0, gt=0.0, sse=0.0, sse_flat=0.0, sse_grey=0.0,
             n=0.0, examples=0)
    for b in loader:
        if b is None:
            continue
        x, m, tgt = b["x"].to(device), b["mask"].to(device), b["rgb"].to(device)
        ml, rp = net(x)
        vis = x[:, 3:4] > 0
        free = (x[:, 4:5] > 0) & ~vis
        hid = (m > 0.5) & free
        pred = (torch.sigmoid(ml) > 0.5) & free
        t["inter"] += float((pred & hid).sum())
        t["union"] += float((pred | hid).sum())
        t["pred"] += float(pred.sum())
        t["gt"] += float(hid.sum())
        hf = hid.float()
        flat = (x[:, :3] * vis).sum((2, 3), keepdim=True) / vis.sum((2, 3), keepdim=True).clamp(min=1)
        t["sse"] += float((((rp - tgt) ** 2) * hf).sum())
        t["sse_flat"] += float((((flat - tgt) ** 2) * hf).sum())
        t["sse_grey"] += float(((tgt ** 2) * hf).sum())
        t["n"] += 3.0 * float(hf.sum())
        t["examples"] += int(x.shape[0])
    return {"examples": t["examples"], "hidden_px": int(t["gt"]),
            "iou_hidden": round(t["inter"] / max(t["union"], 1.0), 4),
            "precision": round(t["inter"] / max(t["pred"], 1.0), 4),
            "recall": round(t["inter"] / max(t["gt"], 1.0), 4),
            "psnr_hidden": _psnr(t["sse"], t["n"]),
            "psnr_hidden_flat": _psnr(t["sse_flat"], t["n"]),
            "psnr_hidden_grey": _psnr(t["sse_grey"], t["n"])}


def _loader(ds, batch, workers, shuffle):
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                                       collate_fn=collate, drop_last=shuffle,
                                       persistent_workers=workers > 0)


def train(amodal_dir: str, output: str, epochs: int = 20, batch_samples: int = 8,
          lr: float = 2e-4, workers: int = 8, seed: int = 0, max_steps: int = 0,
          real_people: Optional[str] = None, real_frac: float = 0.0) -> dict:
    """Train on the train towns, validate on Town02 every epoch, keep the
    epoch with the best hidden-part IoU at `output` (+ output.json).
    real_people (prepare_real_people's folder) with real_frac in (0, 1): that
    share of the items are real people behind pasted occluders; real_frac 1:
    real people only (the simulator-free control). Model selection stays on
    the simulator's natural occlusions (Town02)."""
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = CompleterData(amodal_dir, "train", train=True)
    if real_people and real_frac > 0:
        if not 0.0 < real_frac <= 1.0:
            raise SystemExit("--real_frac must be in (0, 1]")
        tr = _Mixed(tr, RealPeopleData(real_people, "train"), real_frac)
        log.info(f"completer: real people behind pasted occluders at {real_frac:.0%} of the items "
                 f"({tr.n_real} real / {tr.n_sim} simulator)")
    va = CompleterData(amodal_dir, "val", train=False)
    tl, vl = _loader(tr, batch_samples, workers, True), _loader(va, batch_samples, workers, False)
    net = CompleterNet().to(dev)
    log.info(f"completer: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M params | "
             f"{len(tr)} train / {len(va)} val samples | {dev}")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    total = max_steps or epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (0.05 + 0.95 * 0.5
                                                  * (1 + math.cos(math.pi * min(1.0, s / total)))))
    best, best_val, step, t0 = -1.0, {}, 0, time.time()
    for ep in range(1, epochs + 1):
        net.train()
        run, nb = {}, 0
        for b in tl:
            if b is None:
                continue
            x, m, tgt = b["x"].to(dev), b["mask"].to(dev), b["rgb"].to(dev)
            ml, rp = net(x)
            loss, parts = completer_loss(ml, rp, x, m, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            nb += 1
            for k, v in parts.items():
                run[k] = run.get(k, 0.0) + v
            if step % 100 == 0:
                log.info(f"  E{ep} step {step} | loss {float(loss):.4f} "
                         + " ".join(f"{k}={v:.4f}" for k, v in parts.items())
                         + f" | {x.shape[0]} examples | lr {sched.get_last_lr()[0]:.2e}")
            if max_steps and step >= max_steps:
                break
        met = evaluate(net, vl, dev)
        log.info(f"E{ep} ({(time.time() - t0) / 60:.1f} min) train "
                 + " ".join(f"{k}={v / max(nb, 1):.4f}" for k, v in run.items())
                 + f" | VAL {json.dumps(met)}")
        if met["iou_hidden"] > best:
            best, best_val = met["iou_hidden"], dict(met, epoch=ep)
            save_completer(net, output, epoch=ep, val=best_val, amodal_dir=str(amodal_dir),
                           created=time.strftime("%Y-%m-%d %H:%M:%S"))
            log.info(f"  -> {output} (best hidden IoU {best:.4f}, hash {file_tag(output)})")
        if max_steps and step >= max_steps:
            break
    with open(str(output) + ".json", "w") as f:
        json.dump({"checkpoint": str(output), "hash": file_tag(output), "val": best_val,
                   "real_people": real_people, "real_frac": real_frac}, f, indent=2)
    return best_val


def validate(checkpoint: str, amodal_dir: Optional[str], split: str = "val", workers: int = 8,
             output: Optional[str] = None, real_people: Optional[str] = None) -> dict:
    """On the simulator's natural occlusions (amodal_dir's split), or with
    real_people on the held-out real photos behind pasted occluders."""
    c = AmodalCompleter(checkpoint, device=torch.device("cuda" if torch.cuda.is_available()
                                                        else "cpu"))
    ds = (RealPeopleData(real_people, "val") if real_people
          else CompleterData(amodal_dir, split, train=False))
    met = evaluate(c.net, _loader(ds, 8, workers, False), c.device)
    met.update(checkpoint=checkpoint, hash=c.tag,
               split=f"real_people:{real_people}" if real_people else split)
    log.info(f"completer on {split}: {json.dumps(met)}")
    if output:
        with open(output, "w") as f:
            json.dump(met, f, indent=2)
    return met


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST  (CPU, no data, a few seconds)
# ─────────────────────────────────────────────────────────────────────────────
def toy_frame(H: int = 256, W: int = 256, focal: float = 180.0):
    """A wall at 20 m, one person at 10 m (red shirt, blue trousers) and a box
    at 5 m hiding their lower 40%. Returns rgb, depth, visible, whole person."""
    rgb = np.full((H, W, 3), 90, np.uint8)
    depth = np.full((H, W), 20.0, np.float32)
    whole = np.zeros((H, W), bool)
    h = int(round(PERSON_HEIGHT_M * focal / 10.0))          # 32 px tall
    y0, x0 = 100, 120
    whole[y0:y0 + h, x0:x0 + 10] = True
    rgb[y0:y0 + h // 2, x0:x0 + 10] = (200, 30, 30)
    rgb[y0 + h // 2:y0 + h, x0:x0 + 10] = (30, 30, 200)
    depth[whole] = 10.0
    occ = np.zeros((H, W), bool)
    occ[y0 + int(0.6 * h):, x0 - 20:x0 + 30] = True
    rgb_o = rgb.copy()
    rgb_o[occ] = (40, 160, 40)
    depth_o = depth.copy()
    depth_o[occ] = 5.0
    return rgb_o, depth_o, whole & ~occ, whole, rgb, depth


def selftest() -> int:
    fails = []

    def check(name, ok):
        print(("  PASS  " if ok else "  FAIL  ") + name)
        if not ok:
            fails.append(name)

    torch.manual_seed(0)
    focal = 180.0
    rgb, depth, vis, whole, rgb_whole, depth_whole = toy_frame(focal=focal)
    zc = float(np.median(depth[vis]))
    win = person_window(visible_box(vis), zc, focal, vis.shape)
    wx0, wy0, wx1, wy1 = win
    bx0, by0, bx1, by1 = visible_box(whole)
    check("window is square", wx1 - wx0 == wy1 - wy0)
    check("window holds the WHOLE person from its visible top part alone",
          wx0 <= bx0 and wy0 <= by0 and wx1 >= bx1 and wy1 >= by1)
    rgb_w, vis_w, alw_w = window_maps(rgb, vis, depth, zc, win)
    hid_w = crop_window(whole & ~vis, win, False)
    check("every hidden pixel is allowed (the box is nearer)", bool(alw_w[hid_w].all()))
    check("the wall behind is not allowed", not bool(alw_w[crop_window(depth >= 19.0, win, False)].any()))
    check("nothing visible is allowed", not bool((alw_w & vis_w).any()))
    x = make_input(rgb_w, vis_w, alw_w)
    check("input is (5, R, R) in [-1, 1]",
          x.shape == (5, WIN_RES, WIN_RES) and x.min() >= -1.0001 and x.max() <= 1.0001)
    edge = crop_window(np.ones_like(vis), (-50, -50, 50, 50), False)
    check("crop_window fills beyond the frame", (~edge[:50, :]).all() and edge[50:, 50:].all())

    net = CompleterNet()
    ml, rp = net(torch.from_numpy(x[None]))
    check("network output shapes", ml.shape == (1, 1, WIN_RES, WIN_RES) and rp.shape == (1, 3, WIN_RES, WIN_RES))

    # the invariant, with a network that wants to add EVERYTHING
    comp = AmodalCompleter.__new__(AmodalCompleter)
    comp.net, comp.res, comp.device, comp._lock = net, WIN_RES, torch.device("cpu"), threading.Lock()
    with torch.no_grad():
        net.out.bias[0] = 50.0
        net.out.weight[0].zero_()
    res = comp.complete(rgb, depth, [(vis, zc)], focal)[0]
    check("an always-on network still completes only INSIDE allowed", res is not None)
    if res is not None:
        box = res["box"]
        near_b = crop_window(nearer_than(depth, zc, vis), box, True)   # beyond the frame: allowed
        check("  completed pixels are nearer-than or beyond the frame", bool(near_b[res["hidden"]].all()))
        vis_b = crop_window(vis, box, False)
        check("  the whole mask keeps every visible pixel", bool(res["alpha"][vis_b].all()))
        check("  visible pixels keep the photo's colour", bool((res["texture"][vis_b] == rgb[vis]).all()))
    lone = np.zeros_like(vis)
    lone[30:70, 30:40] = True
    d2 = np.full_like(depth, 20.0)
    d2[lone] = 10.0
    check("a person nothing is in front of gets None (plain billboard)",
          comp.complete(rgb, d2, [(lone, 10.0)], focal)[0] is None)

    # examples
    rng = np.random.default_rng(0)
    ex = example_from_record(rgb, depth, vis, whole, rgb_whole, focal)
    check("real example: target mask covers the hidden legs",
          ex is not None and float(ex["mask"].sum()) > float((ex["x"][3] > 0).sum()))
    big_vis = np.zeros((256, 256), bool)
    big_vis[60:200, 110:150] = True
    big_d = np.full((256, 256), 20.0, np.float32)
    big_d[big_vis] = 3.0
    got = [synthetic_example(rgb_whole, big_d, big_vis, focal, rng) for _ in range(40)]
    got = [g for g in got if g is not None]
    check("synthetic occlusions are produced", len(got) >= 10)
    if got:
        g = got[0]
        check("  synthetic target is the whole person, input sees less of them",
              float(g["mask"].sum()) > float((g["x"][3] > 0).sum()))

    # a few steps on one example must learn its legs (res 64: fast on a laptop)
    torch.manual_seed(0)
    net2 = CompleterNet()
    rgb_w64 = make_input(rgb_w, vis_w, alw_w, 64)
    tg = _targets(crop_window(whole, win, False), crop_window(rgb_whole, win, GREY), 64)
    xb = torch.from_numpy(rgb_w64[None]).repeat(4, 1, 1, 1)
    mb = torch.from_numpy(tg["mask"][None]).repeat(4, 1, 1, 1)
    tb = torch.from_numpy(tg["rgb"][None]).repeat(4, 1, 1, 1)
    opt = torch.optim.Adam(net2.parameters(), lr=2e-3)
    first = None
    for _ in range(100):
        loss, _p = completer_loss(*net2(xb), xb, mb, tb)
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    loader = [{"x": xb, "mask": mb, "rgb": tb}]
    met = evaluate(net2, loader, torch.device("cpu"))
    check(f"overfits one person (loss {first:.3f} -> {float(loss):.3f}, hidden IoU {met['iou_hidden']})",
          float(loss) < 0.5 * first and met["iou_hidden"] > 0.5)
    check("  and beats the grey fill on the hidden colour",
          (met["psnr_hidden"] or 0) > (met["psnr_hidden_grey"] or 99))

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.pt"
        save_completer(net2, p, val=met)
        tag = file_tag(p)
        c2 = AmodalCompleter(p, device=torch.device("cpu"))
        with torch.no_grad():
            a, _ = net2.eval()(xb[:1])
            b, _ = c2.net(xb[:1])
        check("save / load round trip", torch.allclose(a, b) and c2.tag == tag and len(tag) == 10)
        check("get_completer refuses a changed file",
              _raises(lambda: get_completer(p, tag="0123456789")))
    print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'}")
    return 0 if not fails else 1


def _raises(fn) -> bool:
    try:
        fn()
    except SystemExit:
        return True
    return False


def main():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train", help="train on --amodal_dir's train towns, validate on val")
    t.add_argument("--amodal_dir", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch_samples", type=int, default=8, help="frames per batch (~4 people each)")
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max_steps", type=int, default=0, help="stop early (a smoke run)")
    t.add_argument("--real_people", default=None,
                   help="prepare_real's folder: real people behind pasted occluders")
    t.add_argument("--real_frac", type=float, default=0.0,
                   help="share of the items that are real people (1 = real only, the control)")
    v = sub.add_parser("validate", help="score a checkpoint on a split")
    v.add_argument("--checkpoint", required=True)
    v.add_argument("--amodal_dir", default=None)
    v.add_argument("--split", default="val", choices=["val", "test"])
    v.add_argument("--workers", type=int, default=8)
    v.add_argument("--output", default=None)
    v.add_argument("--real_people", default=None,
                   help="score on prepare_real's held-out photos instead")
    r = sub.add_parser("prepare_real", help="find whole people in a folder of street photos")
    r.add_argument("--image_dir", required=True)
    r.add_argument("--out_dir", required=True)
    r.add_argument("--every", type=int, default=1,
                   help="keep every N-th photo by name (video frames repeat their people)")
    r.add_argument("--no_ground", action="store_true",
                   help="do not require ground under the feet (indoor floors)")
    sub.add_parser("selftest", help="CPU, no data")
    a = ap.parse_args()
    if a.mode == "train":
        train(a.amodal_dir, a.output, epochs=a.epochs, batch_samples=a.batch_samples, lr=a.lr,
              workers=a.workers, seed=a.seed, max_steps=a.max_steps,
              real_people=a.real_people, real_frac=a.real_frac)
    elif a.mode == "validate":
        if not (a.amodal_dir or a.real_people):
            raise SystemExit("validate needs --amodal_dir or --real_people")
        validate(a.checkpoint, a.amodal_dir, a.split, workers=a.workers, output=a.output,
                 real_people=a.real_people)
    elif a.mode == "prepare_real":
        prepare_real_people(a.image_dir, a.out_dir, every=a.every, ground=not a.no_ground)
    else:
        raise SystemExit(selftest())


if __name__ == "__main__":
    main()
