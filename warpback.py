"""
Warp-back samples: real street photos as training data for the refiner's
holes (29 Nov 2026; new_weekly_plan.txt PUSH h).

On real photos the refiner's hole fill is the weak spot: on nuScenes Telea
beats it in every hole width, and on the Queen St photo GEN3C fills the
unseen parts with far more detail. The refiner has only ever seen CARLA.
This module makes real training samples from single photos, no second view:

  1. Photo A is lifted exactly as real_stereo lifts it (UniDepth as is, the
     segmenter, the amodal completer, the vehicle carve).
  2. A camera B is drawn (wb_move): half the time the inverse of the pair's
     own move, else a declared real-photo move at a random size and sign,
     inverted the same way. B is to A what the test's source is to its
     target.
  3. A's scene is rendered from B, keeping the depth. Every pixel of A that
     B cannot see (off B's frame, or behind something nearer there) is
     blanked in A's own zero-move render, as the renderer blanks a hole:
     grey 128, label 0 (warp_hole).
  4. The refiner's input is that render and its target is the photo.

The holes are where this pipeline makes them (behind people; out of frame on
turns), and the truth is real. This is the warp-back of InfiniteNature-Zero
and AdaMPI, on our own geometry.

  python warpback.py check
  python warpback.py prepare --pairs_dir real_stereo/nuscenes_train10 --out warpback/nuscenes_train10 \\
      --depth_dir flash3d_carla/depth_nuscenes_train10_unidepth \\
      --amodal_completer amodal_completer/completer.pt [--every 2] [--shard i --n_shards k] [--n 20]
  python pipeline2_compositional.py train ... --warpback_dir warpback/nuscenes_train10 --warpback_frac 0.5

(nuscenes_train10: all 633 training scenes, 11,440 photos, the 145 test scenes
left out; real_stereo/nuscenes_train is the first 99 scenes only.)

TRUE-TARGET ROWS (17 Dec; plan REAL-SIDE, step R3): prepare --true_target
makes rows from a pairs folder's REAL second photo instead of a warp-back.
Photo A is lifted as above and rendered at the pair's own move; the target is
the pair's right photo on the canvas (real_stereo's placement), and the loss
mask is its view AND its static region (masks/<stem>.png bit 2: no annotated
object that moved, at either time). The holes are the move's own
disocclusions and the truth there is real. Side-camera pairs
(nuscenes_pairs.py --cameras CAM_FRONT_LEFT CAM_FRONT_RIGHT) make these real
sideways steps. Same file format, so the trainer reads them through
--warpback_dir unchanged; the actor-weighted loss falls on each lifted actor's
target box, and a mover's box is masked out at both of its places.
  python warpback.py prepare --true_target --pairs_dir real_stereo/nuscenes_side_train \
      --out warpback/nuscenes_side_train --depth_dir flash3d_carla/depth_nuscenes_side_train_unidepth \
      --amodal_completer amodal_completer/completer.pt

Author: Vishnu
"""
import argparse
import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import cv2
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("warpback")

FORMAT = 1
HOLE_GREY = 128          # CoarseRenderer: a hole that is not sky is 0.5 (128), label 0
MIN_HOLE_PX = 8          # smaller blobs are rounding at depth edges, not holes
PAIR_SHARE = 0.5         # of the draws: the inverse of the pair's own move


def inverse_move(m):
    """The move back (B -> A for A -> B): rotation R^T, translation -R t.
    CameraMove rotates Rx(pitch) @ Ry(yaw), so this is exact for pitch or yaw
    alone; with both it swaps their order, an error second order in the
    angles (nuScenes' pairs barely pitch)."""
    from pipeline2_carla_v2 import CameraMove
    R = m.rotation().astype(np.float64)
    t = -(R @ m.translation().astype(np.float64))
    return CameraMove(pitch_down_deg=-float(m.pitch_down_deg), yaw_right_deg=-float(m.yaw_right_deg),
                      tx=float(t[0]), ty=float(t[1]), tz=float(t[2]), move_type=m.move_type)


def wb_move(rng: np.random.Generator, pair_move, pivot_m: float):
    """Camera B for one photo, and its kind. Half the time the inverse of the
    pair's own move (nuScenes' test pairs), else one of real_moves' kinds at a
    random size and sign (the Queen St moves), also inverted:
      turn  4-12 deg | step 0.4-1.2 m sideways | orbit 8-28 deg about the
      subject (pivot_m) | rise 0.5-1.2 m with a 4-10 deg tilt down."""
    from pipeline2_carla_v2 import CameraMove
    if pair_move is not None and rng.random() < PAIR_SHARE:
        return inverse_move(pair_move), "pair"
    kind = ("turn", "step", "orbit", "rise")[int(rng.integers(4))]
    s = 1.0 if rng.random() < 0.5 else -1.0
    if kind == "turn":
        m = CameraMove(yaw_right_deg=s * rng.uniform(4.0, 12.0), move_type="inplace")
    elif kind == "step":
        m = CameraMove(tx=s * rng.uniform(0.4, 1.2), move_type="lateral")
    elif kind == "orbit":
        r = math.radians(s * rng.uniform(8.0, 28.0))
        m = CameraMove(yaw_right_deg=math.degrees(r), tx=-pivot_m * math.sin(r),
                       tz=pivot_m * (1.0 - math.cos(r)), move_type="orbit")
    else:
        m = CameraMove(pitch_down_deg=rng.uniform(4.0, 10.0), ty=-rng.uniform(0.5, 1.2),
                       move_type="inplace")
    return inverse_move(m), kind


def stem_rng(stem: str, seed: int) -> np.random.Generator:
    """One generator per photo: the same photo draws the same B in every run
    and shard (Python's hash() is salted per process; md5 is not)."""
    h = int(hashlib.md5(f"{seed}:{stem}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def warp_hole(depth_a: np.ndarray, covered: np.ndarray, move_b, depth_b: np.ndarray, cfg,
              tol: Optional[float] = None) -> np.ndarray:
    """The pixels of view A that camera B cannot see, (H, W) bool. Each pixel
    A's render covers is lifted at its depth (depth_a: the zero-move render's
    target Z), moved into B (move_b.to_target) and projected as the renderer
    projects (rint, cfg's focal and centre). It is lost if it lands off B's
    frame or behind B, or where B's own render (depth_b, 0 = nothing landed)
    holds something nearer by more than tol (CoarseRenderer.SEEN_DEPTH_TOL,
    the seen render's "same surface")."""
    from pipeline2_carla_v2 import CoarseRenderer
    tol = CoarseRenderer.SEEN_DEPTH_TOL if tol is None else float(tol)
    H, W = depth_a.shape
    f, cx, cy = float(cfg.focal_length), float(cfg.cx), float(cfg.cy)
    vv, uu = np.nonzero(covered & (depth_a > 0))
    d = depth_a[vv, uu].astype(np.float64)
    X = np.stack([(uu - cx) / f * d, (vv - cy) / f * d, d], axis=1)
    Xb = np.asarray(move_b.to_target(X), np.float64)
    z = Xb[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ub = np.rint(cx + f * Xb[:, 0] / z)
        vb = np.rint(cy + f * Xb[:, 1] / z)
    inside = ((z > 1e-3) & np.isfinite(ub) & np.isfinite(vb)
              & (ub >= 0) & (ub < W) & (vb >= 0) & (vb < H))
    ui = np.where(inside, ub, 0).astype(np.int64)
    vi = np.where(inside, vb, 0).astype(np.int64)
    db = np.where(inside, np.asarray(depth_b, np.float64)[vi, ui], 0.0)
    hidden = inside & (db > 0) & (z > db * (1.0 + tol))
    lost = ~inside | hidden
    hole = np.zeros((H, W), bool)
    hole[vv[lost], uu[lost]] = True
    return hole


def clean_hole(hole: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Blobs under MIN_HOLE_PX dropped (rounding at depth edges), then one
    pixel of seam added around the rest, inside the covered pixels."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= MIN_HOLE_PX
    h = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return h & covered


def blank(coarse: np.ndarray, hole: np.ndarray, seg: np.ndarray,
          wb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A's render with the warp-back hole made a hole as the renderer makes
    one that is not sky: grey 128, label 0, hole 1."""
    c, s = coarse.copy(), seg.copy()
    c[wb] = HOLE_GREY
    s[wb] = 0
    return c, ((hole > 0) | wb).astype(np.uint8), s


def splat_depth(depth_a: np.ndarray, covered: np.ndarray, move_b, cfg) -> np.ndarray:
    """check()'s stand-in for the renderer's depth at B: A's pixels projected
    into B, each to the pixel it rounds to as the renderer's points land
    (nearest wins), 0 where nothing landed. (A 2 x 2 footprint would fatten
    every silhouette by a pixel and call the wall beside it hidden.)"""
    H, W = depth_a.shape
    f, cx, cy = float(cfg.focal_length), float(cfg.cx), float(cfg.cy)
    vv, uu = np.nonzero(covered & (depth_a > 0))
    d = depth_a[vv, uu].astype(np.float64)
    Xb = np.asarray(move_b.to_target(np.stack([(uu - cx) / f * d, (vv - cy) / f * d, d], 1)),
                    np.float64)
    z = Xb[:, 2]
    ok = z > 1e-3
    ub, vb, z = cx + f * Xb[ok, 0] / z[ok], cy + f * Xb[ok, 1] / z[ok], z[ok]
    zb = np.full(H * W, np.inf)
    u, v = np.rint(ub).astype(np.int64), np.rint(vb).astype(np.int64)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    np.minimum.at(zb, v[m] * W + u[m], z[m])
    zb = zb.reshape(H, W)
    return np.where(np.isfinite(zb), zb, 0.0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  PREPARE  [Sol, deepcamera env, GPU]
# ─────────────────────────────────────────────────────────────────────────────
def prepare(pairs_dir: str, out_dir: str, completer: Optional[str], depth_dir: Optional[str] = None,
            pretrained_model: Optional[str] = None, n: int = 0, every: int = 1,
            shard: int = 0, n_shards: int = 1, seed: int = 2026,
            true_target: bool = False) -> None:
    """One warp-back sample per left photo of pairs_dir (nuscenes_pairs.py
    prep --exclude_scenes_from <the test pairs>, so no test scene), each
    lifted as real_stereo and prov_decoder.prepare_real lift it: depth_dir's
    depth AS IS (UniDepth, flash3d_carla.py export_depth of these pairs) or,
    without it, Depth Anything with real_stereo's calibration.
    <out>/<stem>.npz holds the refiner's row (coarse, hole, seg; the photo as
    the target; its latent's posterior; the zero move; the actors at the zero
    move, as _compositional_inputs extracts them), valid (the photo's pixels
    in the band: the loss mask), wb_hole and B. every k: every k-th photo;
    n > 0: the first n of this shard (a smoke test).
    true_target (17 Dec): the row is the pair itself -- the render at the
    pair's move, the right photo as the target, valid = its view AND its
    static mask; wb_hole holds the move's own holes, kind "true"."""
    import pipeline2_provenance as P
    import pipeline2_compositional as pcomp
    from pipeline2_carla_v2 import CoarseRenderer, CameraMove
    root = Path(pairs_dir)
    calib = json.loads((root / "calib.json").read_text())
    moves, intr = calib.get("moves") or {}, calib.get("intrinsics") or {}
    heights = calib.get("camera_heights_m") or {}
    cfg = P.Config()
    P.apply_saved_frontend(cfg, {"amodal_completer": completer},
                           source=f"warpback prepare ({completer})")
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
    slc.actor_crop, slc.max_actors = "whole", 24          # R1's: what est_sft was trained with
    renderer = CoarseRenderer(cfg)
    zero = CameraMove(0.0, 0.0, 0.0, 0.0, 0.0, "inplace")
    delta = zero.encode(cfg).numpy().astype(np.float32)
    lefts = sorted(p for p in (root / "left").iterdir()
                   if p.suffix.lower() in P.STEREO_SUFFIXES and p.stem in moves and p.stem in intr)
    if true_target:                             # 17 Dec: each pair's own second photo
        rights = {p.stem: p for p in (root / "right").iterdir()
                  if p.suffix.lower() in P.STEREO_SUFFIXES}
        lacking = [p.stem for p in lefts
                   if p.stem not in rights or not (root / "masks" / f"{p.stem}.png").is_file()]
        if lacking:
            raise SystemExit(f"--true_target: {len(lacking)} of {root}'s pairs lack right/<stem> "
                             f"or masks/<stem>.png (the motion mask), e.g. {lacking[:3]}")
    lefts = lefts[::max(1, int(every))][shard::max(1, n_shards)]
    if n and n > 0:
        lefts = lefts[:n]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in lefts if not (out / f"{p.stem}.npz").exists()]
    log.info(f"warpback prepare: {len(lefts)} photos from {root} (every {every}, shard {shard} "
             f"of {n_shards}), {len(lefts) - len(todo)} already there; depth "
             f"{'from ' + str(depth_dir) + ' as is' if as_is else 'Depth Anything, calibrated'}"
             f"{'; TRUE targets (the pairs right photos, motion-masked)' if true_target else ''}")
    done, t0, fr, kinds = 0, time.time(), [], {}
    for lp in todo:
        stem = lp.stem
        rgb = P._read_photo(lp)
        if rgb is None:
            log.warning(f"warpback prepare: {stem} unreadable -- skipped")
            continue
        if not as_is:
            cfg.real_camera_height_m = heights.get(stem, 1.5) or None
        K = np.asarray(intr[stem], np.float64)
        canvas, parsed, view = P.place_photo_parsed(
            rgb, K, cfg, band, parts, 2, depth=P._export_depth(depth_dir, stem) if as_is else None)
        assets = P._assemble(parts, parsed, canvas, cfg)
        if true_target:                         # the pair itself: its move, its second photo
            mb, kind = CameraMove.from_camera_json({"move": moves[stem]}), "true"
            r_rgb = P._read_photo(rights[stem])
            if r_rgb is None or r_rgb.shape != rgb.shape:
                log.warning(f"warpback prepare: {stem}'s right photo unreadable or another size "
                            f"-- skipped")
                continue
            tgt_canvas, view_t = P.place_photo(r_rgb, K, cfg, band)
            flags = P._pair_flags(root / "masks" / f"{stem}.png", K, cfg)
            view = view_t & flags["static"]     # the loss mask: what did not move
            coarse, hole, _inst, _sky, seg = P.render_provenance(assets, mb)[:5]
            wb = (hole > 0) & view_t
            canvas = tgt_canvas                 # the target (and the latent's image)
            act_move = mb
        else:
            coarse0, hole0, _inst0, _sky0, seg0, depth0 = P.render_provenance(assets, zero,
                                                                                with_depth=True)
            mb, kind = wb_move(stem_rng(stem, seed),
                               CameraMove.from_camera_json({"move": moves[stem]}),
                               P._real_pivot(assets, cfg))
            depth_b = P.render_provenance(assets, mb, with_depth=True)[-1]
            covered = (hole0 == 0) & view
            wb = clean_hole(warp_hole(depth0, covered, mb, depth_b, cfg), covered)
            coarse, hole, seg = blank(coarse0, hole0, seg0, wb)
            act_move = zero
        x = torch.from_numpy(canvas).permute(2, 0, 1)[None].float().div(127.5).sub(1.0)
        with torch.no_grad():
            dist = vae.encode(x.to(vb.device, vb.weight_dtype)).latent_dist
        pp = assets.parsed
        pinst = pp.get("instance_map")
        pinst = (np.zeros_like(pp["label_map"]) if pinst is None else np.asarray(pinst)).astype(np.int32)
        act = pcomp.extract_actor_assets(
            assets.image, np.asarray(pp["label_map"]).astype(np.int32), pinst,
            np.asarray(pp["depth_map"]).astype(np.float32), act_move, cfg, renderer, slc)
        np.savez_compressed(
            out / f"{stem}.npz", format=np.int32(FORMAT), target=canvas, coarse=coarse,
            hole=hole, seg=seg.astype(np.uint8), valid=view.astype(np.uint8),
            wb_hole=wb.astype(np.uint8),
            delta=act_move.encode(cfg).numpy().astype(np.float32) if true_target else delta,
            lat_mean=(dist.mean[0].float() * sf).cpu().numpy().astype(np.float16),
            lat_std=(dist.std[0].float() * sf).cpu().numpy().astype(np.float16),
            a_crops=act["crops"].astype(np.float16), a_cls=act["class_id"].astype(np.int64),
            a_pose=act["pose"].astype(np.float32), a_uv=act["tgt_uv"].astype(np.float32),
            a_iz=act["tgt_iz"].astype(np.float32), a_box=act["tgt_box"].astype(np.float32),
            a_rank=act["rank"].astype(np.int64), a_n=np.int32(act["n_actors"]),
            move=json.dumps(mb.as_dict()), kind=kind)
        fr.append(float(wb.sum()) / max(1.0, float(view.sum())))
        kinds[kind] = kinds.get(kind, 0) + 1
        done += 1
        if done % 100 == 0:
            log.info(f"  warpback prepare: {done}/{len(todo)} ({(time.time() - t0) / done:.2f} s each)")
    (out / f"prepare_shard{shard}of{n_shards}.json").write_text(json.dumps({
        "format": FORMAT, "pairs_dir": str(root.resolve()), "pairs_tag": P._pairs_tag(calib),
        "n": len(lefts), "written": done, "every": int(every), "seed": int(seed),
        "depth_dir": str(Path(depth_dir).resolve()) if as_is else None, "depth_as_is": as_is,
        "excluded_scenes": (calib.get("counts") or {}).get("scenes_excluded"),
        "actor_crop": slc.actor_crop, "max_actors": slc.max_actors,
        "pair_share": None if true_target else PAIR_SHARE, "true_target": bool(true_target),
        "wb_hole_frac_mean": round(float(np.mean(fr)), 4) if fr else None, "kinds": kinds,
        "amodal_completer_tag": getattr(cfg, "amodal_completer_tag", "") or ""}, indent=2))
    log.info(f"warpback prepare: -> {out} ({done} written; the warp-back hole covers "
             f"{np.mean(fr) if fr else float('nan'):.3f} of the photo on average; kinds {kinds})")


# ─────────────────────────────────────────────────────────────────────────────
#  THE TRAINER'S DATASET  (pipeline2_compositional.py train --warpback_dir)
# ─────────────────────────────────────────────────────────────────────────────
class RealNPZSet(torch.utils.data.Dataset):
    """prepare's samples as the trainer's rows: (cond, tgt, delta, assets,
    name, latent, valid). cond, tgt, delta and assets are what
    _build_carla_batch makes of a CARLA row. The latent is drawn from the
    stored posterior, as the latent cache draws it. valid (1, H, W) is the
    loss mask: the photo's own pixels."""

    ASSET_FIELDS = (("crops", "a_crops", torch.float32), ("class_id", "a_cls", torch.long),
                    ("pose", "a_pose", torch.float32), ("tgt_uv", "a_uv", torch.float32),
                    ("tgt_iz", "a_iz", torch.float32), ("tgt_box", "a_box", torch.float32),
                    ("rank", "a_rank", torch.long))

    def __init__(self, root: str, slc):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npz"))
        metas = [json.loads(p.read_text()) for p in sorted(self.root.glob("prepare_shard*.json"))]
        if not self.files or not metas:
            raise SystemExit(f"--warpback_dir {root}: no warpback.py prepare samples there")
        for m in metas:
            for k in ("actor_crop", "max_actors"):
                if m.get(k) != getattr(slc, k):
                    raise SystemExit(f"--warpback_dir {root}: prepared with {k}={m.get(k)}, this "
                                     f"run has {getattr(slc, k)}")
            if m.get("format") != FORMAT:
                raise SystemExit(f"--warpback_dir {root}: format {m.get('format')}, this code "
                                 f"reads {FORMAT}")
        self.slc = slc

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        import pipeline2_compositional as pcomp
        z = np.load(self.files[i])
        seg = z["seg"].astype(np.int32)
        cond = pcomp.conditioning_image(self.slc, z["coarse"], z["hole"], seg, seg).float()
        tgt = torch.from_numpy(z["target"]).permute(2, 0, 1).float().div(127.5).sub(1.0)
        mean = torch.from_numpy(z["lat_mean"].astype(np.float32))
        lat = mean + torch.from_numpy(z["lat_std"].astype(np.float32)) * torch.randn_like(mean)
        assets = {k: torch.as_tensor(z[f], dtype=dt) for k, f, dt in self.ASSET_FIELDS}
        assets["n_actors"] = torch.tensor(int(z["a_n"]), dtype=torch.long)
        valid = torch.from_numpy(z["valid"].astype(np.float32))[None]
        return (cond, tgt, torch.from_numpy(z["delta"].astype(np.float32)), assets,
                f"wb_{self.files[i].stem}", lat, valid)


# ─────────────────────────────────────────────────────────────────────────────
#  CHECK  (CPU, seconds; the dataset check imports the trainer)
# ─────────────────────────────────────────────────────────────────────────────
def check() -> bool:
    from pipeline2_carla_v2 import Config, CameraMove
    cfg = Config()
    H, W = cfg.image_h, cfg.image_w
    f, cx, cy = float(cfg.focal_length), float(cfg.cx), float(cfg.cy)
    fails = []

    def chk(name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        if not ok:
            fails.append(name)

    def iou(a, b):
        return float((a & b).sum()) / max(1.0, float((a | b).sum()))

    # A wall at 10 m, a person-sized box at 3 m in front of it.
    depth = np.full((H, W), 10.0, np.float32)
    r0, r1, c0, c1 = 200, 400, 230, 283
    depth[r0:r1, c0:c1] = 3.0
    cov = np.ones((H, W), bool)
    hole_of = lambda m: warp_hole(depth, cov, m, splat_depth(depth, cov, m, cfg), cfg)
    zero = CameraMove(0.0, 0.0, 0.0, 0.0, 0.0, "inplace")
    chk("the zero move hides nothing", not hole_of(zero).any())

    # 1 m to the right: the wall slides f/10 px left, the box f/3. Lost: the
    # wall's left border (off B's frame) and the wall the box now covers.
    m = CameraMove(tx=1.0, move_type="lateral")
    vv, uu = np.mgrid[0:H, 0:W]
    wall = depth > 5.0
    ub = uu - f / 10.0
    want = wall & ((ub < -0.5) | ((vv >= r0) & (vv < r1) & (ub >= c0 - f / 3.0 - 0.5)
                                  & (ub < c1 - 1 - f / 3.0 + 0.5)))
    got = hole_of(m)
    chk("a 1 m step right: the left border and the wall the box slides over (IoU > 0.95)",
        iou(got, want) > 0.95 and not (got & ~wall).any(),
        f"IoU {iou(got, want):.3f}, {int(got.sum())} px against {int(want.sum())}")

    # A pure turn has no parallax: only what leaves B's frame is lost.
    m = CameraMove(yaw_right_deg=10.0, move_type="inplace")
    d_t = np.stack([(uu - cx) / f, (vv - cy) / f, np.ones((H, W))], -1)
    d_b = d_t @ m.rotation().astype(np.float64).T
    u2, v2 = cx + f * d_b[..., 0] / d_b[..., 2], cy + f * d_b[..., 1] / d_b[..., 2]
    want = ~((np.rint(u2) >= 0) & (np.rint(u2) < W) & (np.rint(v2) >= 0) & (np.rint(v2) < H))
    got = hole_of(m)
    # (the top and bottom rows a little right of centre leave it too: a ray
    # turned toward the frame's left edge tilts off the frame vertically)
    chk("a 10 deg turn right: what leaves B's frame, nearly all on the left (IoU > 0.98)",
        iou(got, want) > 0.98 and got[:, :W // 2].sum() > 0.99 * got.sum(),
        f"IoU {iou(got, want):.3f}, {int(got.sum())} px")

    part = cov.copy()
    part[:, :100] = False
    chk("uncovered pixels are never warp-back holes",
        not (warp_hole(depth, part, CameraMove(tx=1.0, move_type="lateral"),
                       splat_depth(depth, part, CameraMove(tx=1.0, move_type="lateral"), cfg),
                       cfg) & ~part).any())

    rng = np.random.default_rng(0)
    X = rng.uniform([-5, -2, 2], [5, 2, 30], (200, 3))
    ok = True
    for mv in (CameraMove(yaw_right_deg=10.0, move_type="inplace"),
               CameraMove(tx=1.0, move_type="lateral"),
               CameraMove(yaw_right_deg=-25.0, tx=6 * math.sin(math.radians(25)),
                          tz=6 * (1 - math.cos(math.radians(25))), move_type="orbit"),
               CameraMove(pitch_down_deg=8.0, ty=-1.0, move_type="inplace")):
        back = inverse_move(mv).to_target(np.asarray(mv.to_target(X), np.float64))
        ok &= np.abs(np.asarray(back, np.float64) - X).max() < 1e-3
    chk("inverse_move undoes turns, steps, orbits and the rise", ok)

    pair = CameraMove(yaw_right_deg=3.0, tz=4.0, move_type="lateral")
    draws = [wb_move(stem_rng(f"s{k}", 2026), pair, 6.0) for k in range(400)]
    kinds = {}
    for _m, k in draws:
        kinds[k] = kinds.get(k, 0) + 1
    same = wb_move(stem_rng("s7", 2026), pair, 6.0)[0].as_dict() == draws[7][0].as_dict()
    chk("wb_move: about half the pair's inverse, the four declared kinds otherwise, and the "
        "same photo draws the same B", same and set(kinds) == {"pair", "turn", "step", "orbit",
                                                                "rise"}
        and 150 <= kinds["pair"] <= 250, str(kinds))
    pm = [m_ for m_, k in draws if k == "pair"][0]
    chk("the pair's draw puts B behind A by the pair's step (the test's source behind its target)",
        abs(pm.tz + 4.0 * math.cos(math.radians(3.0))) < 1e-3 and abs(pm.yaw_right_deg + 3.0) < 1e-9,
        str(pm.as_dict()))

    hole = np.zeros((40, 40), bool)
    hole[5, 5] = True                                   # a speck
    hole[20:24, 20:24] = True                           # a hole of 16 px
    c = clean_hole(hole, np.ones((40, 40), bool))
    chk("clean_hole drops specks and adds one pixel of seam",
        not c[5, 5] and c[19:25, 19:25].all() and int(c.sum()) == 36)
    coarse = np.full((4, 4, 3), 200, np.uint8)
    hl, sg = np.zeros((4, 4), np.uint8), np.full((4, 4), 3, np.int32)
    wbm = np.zeros((4, 4), bool)
    wbm[1, 2] = True
    c2, h2, s2 = blank(coarse, hl, sg, wbm)
    chk("blank: grey 128, label 0, hole 1 there and nowhere else",
        (c2[1, 2] == HOLE_GREY).all() and s2[1, 2] == 0 and h2[1, 2] == 1
        and int(h2.sum()) == 1 and (c2[0, 0] == 200).all())

    try:
        import pipeline2_compositional as pcomp
        slc = pcomp.SLConfig()
        slc.actor_crop, slc.max_actors = "whole", 24
        A = 24
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            np.savez_compressed(
                d / "x.npz", format=np.int32(FORMAT), target=np.full((H, W, 3), 255, np.uint8),
                coarse=np.zeros((H, W, 3), np.uint8), hole=np.ones((H, W), np.uint8),
                seg=np.zeros((H, W), np.uint8), valid=np.ones((H, W), np.uint8),
                wb_hole=np.zeros((H, W), np.uint8),
                delta=zero.encode(cfg).numpy().astype(np.float32),
                lat_mean=np.zeros((4, H // 8, W // 8), np.float16),
                lat_std=np.zeros((4, H // 8, W // 8), np.float16),
                a_crops=np.zeros((A, 4, pcomp.CROP_RES, pcomp.CROP_RES), np.float16),
                a_cls=np.zeros(A, np.int64), a_pose=np.zeros((A, pcomp.POSE_DIM), np.float32),
                a_uv=np.zeros((A, 2), np.float32), a_iz=np.zeros(A, np.float32),
                a_box=np.zeros((A, 4), np.float32), a_rank=np.zeros(A, np.int64),
                a_n=np.int32(0), move=json.dumps(zero.as_dict()), kind="pair")
            (d / "prepare_shard0of1.json").write_text(json.dumps(
                {"format": FORMAT, "actor_crop": "whole", "max_actors": 24}))
            cond, tgt, dl, assets, name, lat, valid = RealNPZSet(str(d), slc)[0]
            chk("RealNPZSet: a trainer row (12-channel cond, target in [-1, 1], the latent, "
                "the mask, every asset field)",
                tuple(cond.shape) == (12, H, W) and float(tgt.min()) == 1.0
                and tuple(lat.shape) == (4, H // 8, W // 8) and tuple(valid.shape) == (1, H, W)
                and set(assets) == set(pcomp.ASSET_KEYS) and name == "wb_x"
                and tuple(dl.shape) == tuple(zero.encode(cfg).shape))
            slc2 = pcomp.SLConfig()
            slc2.actor_crop, slc2.max_actors = "box", 24
            try:
                RealNPZSet(str(d), slc2)
                refused = False
            except SystemExit:
                refused = True
            chk("RealNPZSet refuses samples prepared for another actor crop", refused)
    except ImportError as e:
        chk(f"RealNPZSet (needs pipeline2_compositional: {e})", False)
    print("\n" + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
    return not fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("check", help="the synthetic checks (CPU, seconds)")
    p = sub.add_parser("prepare", help="warp-back samples from a pairs folder's left photos")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--depth_dir", default=None,
                   help="flash3d_carla.py export_depth of these pairs: UniDepth as is (the "
                        "adopted real-photo setting); without it Depth Anything, calibrated")
    p.add_argument("--amodal_completer", default=None)
    p.add_argument("--pretrained_model", default=None)
    p.add_argument("--every", type=int, default=1, help="every k-th photo")
    p.add_argument("--n", type=int, default=0, help="the first n of this shard (a smoke test)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--true_target", action="store_true",
                   help="17 Dec: rows from each pair's own second photo (motion-masked), not a "
                        "warp-back; needs right/ and masks/")
    a = ap.parse_args(argv)
    if a.mode == "check":
        sys.exit(0 if check() else 1)
    prepare(a.pairs_dir, a.out, a.amodal_completer, a.depth_dir, a.pretrained_model, a.n,
            a.every, a.shard, a.n_shards, a.seed, a.true_target)


if __name__ == "__main__":
    main()
