"""
IDEA 1's PREMISE (new_weekly_plan.txt, "IDEAS AFTER SPRINT 4"; the reading
was declared on 16 Nov 2026 before any result): can a pretrained multi-person
body-mesh model find CARLA's people, place them in depth and cover their
hidden bodies better than the estimators the pipeline uses now? No training.

    python report/body_check.py --data_dir carla_data_amodal --out report/inputs/body_check \
        --mhr_repo C:/Users/vishn/deepcamera_external/multi-hmr \
        --mhr_ckpt C:/Users/vishn/deepcamera_external/models/multiHMR/multiHMR_672_L_anny.pt

Run it with the Python layer Multi-HMR is installed in (its pinned packages
would break this project's environment; the layer sees this project's own
packages). Without --mhr_repo only the segmenter is scored.

GROUND TRUTH, per person in the val split's SOURCE view (carla_data_amodal is
Town02; only the amodal gate's usable people): the visible part (the instance
map), the WHOLE body and its depth (amodal.npz, from the occluder-free
render), its height in pixels, and its STRICT hidden part: the whole body
minus the visible part where the photo shows something nearer than the body
(BAND_ABS_TOL + BAND_REL_TOL, eval_amodal's definition; the rest is the
1-2 px rim the re-render draws wider, nothing in front).

THE METHODS:
  segmenter  Mask2Former panoptic person instances (Config.seg_model_id), each
             placed at Depth Anything's (Config.depth_model_id) median depth
             over its mask: the estimated-geometry pipeline with the base
             models (the fine-tuned depth is on Sol, not here).
  mesh       Multi-HMR with the Anny body model on the whole photo, at its
             demo threshold 0.3, given the camera's true field of view; each
             person's mesh is rendered into the frame (a z-buffer of its
             triangles: its whole silhouette and its depth) and placed at the
             median of that rendered depth. THE DECLARED READING IS ON THIS.
  mesh_t01   EXPLORATORY: the same at threshold 0.1.
  mesh_zoom  EXPLORATORY: the whole photo plus four overlapping windows of
             half the model's input (336 px of a 512 photo: a 2x zoom), each
             with its own true camera; where two bodies overlap (IoU >= 0.5)
             the one farthest inside its window is kept.
  (Added after a 6-frame smoke test in which the whole-photo pass detected
  nobody under ~50 px.)

FOUND: one-to-one by mask IoU >= 0.5, greedily by IoU: the segmenter's mask
against the visible part (all it can see), a mesh's silhouette against the
whole body. A prediction under 80 px is dropped first (extract_actor_assets'
floor). PLACED: |z / z_true - 1| on found people, z_true = the median true
depth over the whole body. The comparison the reading names ("below Depth
Anything's even after its best single scale, over the same people") is made
on the people the mesh found, with Depth Anything's median over each one's
TRUE visible part (so finding does not enter it) and its best single scale
= the median ratio over those people. HIDDEN BODY: on mesh-found people
whose strict hidden part is >= 20% of the body, the share of that part the
silhouette covers, and the silhouette's IoU with the whole body (medians).
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MATCH_IOU = 0.5
MIN_PRED_PX = 80                   # extract_actor_assets' floor: a smaller actor gets no token
MIN_VIS_PX = 20                    # Depth Anything at the true visible part needs a few pixels
SIZE_BINS = ((0, 40), (40, 80), (80, 10 ** 6))
HIDDEN_MIN = 0.2
SUB = 4                            # sub-pixel bits of the triangle fill: 2 (= x4)
# (key, threshold (None = --det_thresh), zoom); the first is the declared one
VARIANTS = (("mesh", None, False), ("mesh_t01", 0.1, False), ("mesh_zoom", None, True))
READING = {"found_min": 0.80, "found_gain": 0.15, "placed_max": 0.10,
           "cover_min": 0.50, "whole_iou_min": 0.60}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def match(gt_masks: list, pred_masks: list, thr: float = MATCH_IOU) -> dict:
    """{gt index: (pred index, IoU)} one-to-one, greedily by IoU >= thr."""
    pairs = []
    for gi, g in enumerate(gt_masks):
        ys, xs = np.nonzero(g)
        if not ys.size:
            continue
        for pi, p in enumerate(pred_masks):
            if not p[ys.min():ys.max() + 1, xs.min():xs.max() + 1].any():
                continue
            v = iou(g, p)
            if v >= thr:
                pairs.append((v, gi, pi))
    out, used = {}, set()
    for v, gi, pi in sorted(pairs, reverse=True):
        if gi not in out and pi not in used:
            out[gi] = (pi, v)
            used.add(pi)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  THE BODY-MESH MODEL (Multi-HMR, Anny)
# ─────────────────────────────────────────────────────────────────────────────
def load_mhr(repo: str, ckpt_path: str, device: str):
    """Multi-HMR's Anny model, built as its demo builds it. Its rendering-only
    imports (pyrender, pyvista), the SMPL-X layer and the debugger are stubbed:
    none of them is used for inference with the Anny body model. The
    checkpoint is read with weights_only (its one non-tensor object is the
    argparse Namespace of the model's settings)."""
    import argparse as _ap
    for name in ("pyrender", "pyvista", "smplx", "smplx.joint_names", "ipdb"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "smplx.joint_names":
                mod.JOINT_NAMES = []
            sys.modules[name] = mod
    sys.modules["smplx"].joint_names = sys.modules["smplx.joint_names"]
    sys.path.insert(0, repo)
    from multi_hmr_anny.multi_hmr import Multi_HMR
    from utils.image import normalize_rgb
    torch.serialization.add_safe_globals([_ap.Namespace])
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = Multi_HMR(**vars(ck["args"])).to(device)
    missing = model.load_state_dict(ck["model_state_dict"], strict=False)
    model.eval()
    # anny 0.6.2's output has no "blendshape_coeffs", which Multi-HMR copies
    # into its training outputs only; inference never reads it.
    body_forward = model.body_model.forward

    def with_coeffs(*args, **kw):
        o = body_forward(*args, **kw)
        if "blendshape_coeffs" not in o:
            o = dict(o)
            o["blendshape_coeffs"] = None
        return o
    model.body_model.forward = with_coeffs
    faces = model.body_model.faces.cpu().numpy().astype(np.int64)
    return model, faces, normalize_rgb, missing


def render_body(u: np.ndarray, v: np.ndarray, z: np.ndarray, faces: np.ndarray,
                H: int, W: int) -> np.ndarray:
    """(H, W) float32 depth of the mesh, 0 off it: each triangle filled on its
    own, far to near (cv2.fillPoly over many polygons fills by the even-odd
    rule, so overlapping front and back faces would cut holes)."""
    lim = 8.0 * max(H, W)
    tri = np.clip(np.stack([u, v], -1)[faces], -lim, lim)          # (F, 3, 2)
    lo, hi = tri.min(1), tri.max(1)
    keep = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < W) & (lo[:, 1] < H)
    tz = z[faces].mean(1)
    pts = np.round(tri * SUB).astype(np.int32)
    depth = np.zeros((H, W), np.float32)
    idx = np.nonzero(keep)[0]
    for t in idx[np.argsort(-tz[idx])]:
        cv2.fillConvexPoly(depth, pts[t], float(tz[t]), lineType=cv2.LINE_8, shift=2)
    return depth


def _detect(model, normalize_rgb, img: np.ndarray, f: float, cx: float, cy: float,
            box: tuple, device: str, det_thresh: float, nms_kernel_size: int) -> list:
    """Multi-HMR on the photo window box = (x0, y0, w, h), fitted into its
    square input and padded as its demo does, with that window's true camera.
    The people come back in the PHOTO's camera frame (one camera, cropped)."""
    from PIL import Image, ImageOps
    S = int(model.img_size)
    x0, y0, w, h = box
    pil = ImageOps.contain(Image.fromarray(img[y0:y0 + h, x0:x0 + w]), (S, S))
    sx, sy = pil.width / w, pil.height / h
    pad_x, pad_y = round((S - pil.width) * 0.5), round((S - pil.height) * 0.5)
    pil = ImageOps.pad(pil, size=(S, S))
    x = torch.from_numpy(normalize_rgb(np.asarray(pil))).unsqueeze(0).to(device)
    K = torch.tensor([[f * sx, 0, (cx - x0) * sx + pad_x],
                      [0, f * sy, (cy - y0) * sy + pad_y],
                      [0, 0, 1.0]], dtype=torch.float32, device=device)[None]
    with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        humans = model(x, is_training=False, nms_kernel_size=nms_kernel_size,
                       det_thresh=det_thresh, K=K)
    return humans[1] if isinstance(humans, tuple) else humans     # nobody: ({}, [])


@torch.no_grad()
def run_mhr(model, faces, normalize_rgb, img: np.ndarray, fov_deg: float, device: str,
            det_thresh: float = 0.3, zoom: bool = False, nms_kernel_size: int = 3) -> list:
    """[(whole silhouette (H, W) bool, median rendered depth m, pelvis depth
    m)] per person found, in the photo's own pixels and camera."""
    H, W = img.shape[:2]
    f = (W / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    cx, cy = W / 2.0, H / 2.0
    boxes = [(0, 0, W, H)]
    if zoom:
        w, h = min(W, int(model.img_size) // 2), min(H, int(model.img_size) // 2)
        boxes += [(x0, y0, w, h) for y0 in (0, H - h) for x0 in (0, W - w)]
    found = []
    for box in boxes:
        for person in _detect(model, normalize_rgb, img, f, cx, cy, box, device,
                              det_thresh, nms_kernel_size):
            vtx = person["v3d"].float().cpu().numpy()
            z = vtx[:, 2]
            if not (z > 0.05).all():
                continue
            u, v = f * vtx[:, 0] / z + cx, f * vtx[:, 1] / z + cy
            if (u.max() - u.min()) * (v.max() - v.min()) < MIN_PRED_PX:
                continue
            d = render_body(u, v, z, faces, H, W)
            sil = d > 0
            n = int(sil.sum())
            if n < MIN_PRED_PX:
                continue
            ys, xs = np.nonzero(sil)
            x0, y0, w, h = box
            margin = min(xs.min() - x0, x0 + w - 1 - xs.max(), ys.min() - y0, y0 + h - 1 - ys.max())
            pel = person.get("transl_pelvis")
            found.append((sil, float(np.median(d[sil])),
                          float(pel.float().reshape(-1)[2].cpu()) if pel is not None else float("nan"),
                          margin, n))
    if len(boxes) > 1:               # one body per person: the one farthest inside its window
        kept = []
        for b in sorted(found, key=lambda b: (-b[3], -b[4])):
            if all(iou(b[0], k[0]) < MATCH_IOU for k in kept):
                kept.append(b)
        found = kept
    return [b[:3] for b in found]


# ─────────────────────────────────────────────────────────────────────────────
#  THE CHECK
# ─────────────────────────────────────────────────────────────────────────────
def people_of(rec, gate, seg: np.ndarray, inst: np.ndarray, depth_gt: np.ndarray) -> list:
    """The frame's usable people: visible and whole masks, the strict hidden
    part, true depth (the whole body's median, from the occluder-free render)
    and height."""
    from amodal_data import BAND_ABS_TOL, BAND_REL_TOL, hidden_fraction
    H, W = seg.shape
    out = []
    for j in range(rec.n):
        if int(rec["cls"][j]) != 0 or not gate.usable(rec, j, "src"):
            continue
        c = rec.crop(j, "src")
        if c is None or not c[2].any():
            continue
        (x0, y0, x1, y1), _rgb, m, d = c
        iid = int(rec["inst_id"][j])
        vis = (inst == iid) & (seg == 1)
        amo = np.zeros((H, W), bool)
        amo[y0:y1, x0:x1] = m
        whole = amo | vis
        dfull = np.full((H, W), np.inf, np.float32)
        dfull[y0:y1, x0:x1][m] = d[m]
        strict = whole & ~vis & (depth_gt < dfull - (BAND_ABS_TOL + BAND_REL_TOL * dfull))
        ys = np.nonzero(whole.any(1))[0]
        out.append({"iid": iid, "vis": vis, "whole": whole, "strict": strict,
                    "z_true": float(np.median(d[m])),
                    "hidden": float(hidden_fraction(rec, j, "src")),
                    "hidden_strict": float(strict.sum()) / float(whole.sum()),
                    "height_px": int(ys.max() - ys.min() + 1)})
    return out


def placed(ratio: np.ndarray) -> dict:
    err = np.abs(ratio - 1.0)
    s = float(np.median(ratio))
    return {"n": int(ratio.size), "median_rel_err": float(np.median(err)),
            "within_10pct": float(np.mean(err <= 0.10)),
            "within_20pct": float(np.mean(err <= 0.20)),
            "median_ratio": s,
            "median_rel_err_best_scale": float(np.median(np.abs(ratio / s - 1.0)))}


def summarise(rows: list, key: str) -> dict:
    """Recall by size and by strict hidden share, placement on the found people."""
    def rec(sel):
        n = len(sel)
        return {"n": n, "recall": (sum(r[f"{key}_found"] for r in sel) / n) if n else None}
    out = {"all": rec(rows)}
    for lo, hi in SIZE_BINS:
        out[f"h{lo}-{hi if hi < 10 ** 6 else 'up'}"] = rec([r for r in rows if lo <= r["height_px"] < hi])
    out["h40_up"] = rec([r for r in rows if r["height_px"] >= 40])
    out["strict_hidden_lt20"] = rec([r for r in rows if r["hidden_strict"] < HIDDEN_MIN])
    out["strict_hidden_ge20"] = rec([r for r in rows if r["hidden_strict"] >= HIDDEN_MIN])
    found = [r for r in rows if r[f"{key}_found"]]
    if found:
        out["placed"] = placed(np.array([r[f"{key}_z"] / r["z_true"] for r in found]))
    return out


def mesh_summary(rows: list, key: str, seg_found_40: float) -> dict:
    """A mesh variant's numbers and the declared reading applied to them."""
    out = summarise(rows, key)
    mf = [r for r in rows if r[f"{key}_found"] and r["da_z_true_vis"] is not None]
    if mf:
        out["placed_vs_depth_anything"] = {
            "mesh": placed(np.array([r[f"{key}_z"] / r["z_true"] for r in mf])),
            "depth_anything_at_true_visible": placed(
                np.array([r["da_z_true_vis"] / r["z_true"] for r in mf]))}
    hid = [r for r in rows if r[f"{key}_found"] and r["hidden_strict"] >= HIDDEN_MIN
           and r.get(f"{key}_strict_cover") is not None]
    if hid:
        out["hidden_body"] = {
            "n": len(hid),
            "strict_cover_median": float(np.median([r[f"{key}_strict_cover"] for r in hid])),
            "strict_cover_mean": float(np.mean([r[f"{key}_strict_cover"] for r in hid])),
            "whole_iou_median": float(np.median([r[f"{key}_iou"] for r in hid]))}
    f40 = out["h40_up"]["recall"]
    pv = out.get("placed_vs_depth_anything")
    hb = out.get("hidden_body")
    out["reading"] = {
        "FOUND": bool(f40 is not None and seg_found_40 is not None and f40 >= READING["found_min"]
                      and f40 - seg_found_40 >= READING["found_gain"]),
        "PLACED": bool(pv and pv["mesh"]["median_rel_err"] <= READING["placed_max"]
                       and pv["mesh"]["median_rel_err"]
                       < pv["depth_anything_at_true_visible"]["median_rel_err_best_scale"]),
        "HIDDEN_BODY": bool(hb and hb["strict_cover_median"] >= READING["cover_min"]
                            and hb["whole_iou_median"] >= READING["whole_iou_min"])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data_dir", default="carla_data_amodal")
    ap.add_argument("--out", default="report/inputs/body_check")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=0, help="0 = every frame")
    ap.add_argument("--mhr_repo", default=None)
    ap.add_argument("--mhr_ckpt", default=None)
    ap.add_argument("--det_thresh", type=float, default=0.3)
    ap.add_argument("--declared_only", action="store_true",
                    help="only the declared variant (no threshold 0.1, no zoom)")
    a = ap.parse_args()
    if a.split == "fresh" or "fresh" in Path(a.data_dir).name:
        raise SystemExit("the fresh town is blind: no scores on it")
    import pipeline2_carla_v2 as pc
    from amodal_data import AmodalGate, has_amodal, load_amodal
    cfg = pc.Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.device = device
    parser = pc.SceneParser(cfg)
    mhr = load_mhr(a.mhr_repo, a.mhr_ckpt, device) if a.mhr_repo else None
    variants = [] if mhr is None else list(VARIANTS[:1] if a.declared_only else VARIANTS)
    if mhr is not None:
        print(f"[body_check] Multi-HMR {Path(a.mhr_ckpt).name}: input {mhr[0].img_size} px, "
              f"{len(mhr[1])} faces; missing keys {len(mhr[3].missing_keys)}, "
              f"unexpected {len(mhr[3].unexpected_keys)}", flush=True)
    ds = pc.CARLADataset(a.data_dir, cfg, split=a.split, lean=True)
    gate = AmodalGate()
    rows, n_frames = [], 0
    preds = {k: {"predictions": 0, "unmatched": 0, "off_person": 0}
             for k in ["segmenter"] + [v[0] for v in variants]}
    secs = {v[0]: 0.0 for v in variants}
    t0 = time.time()

    def count(key, masks, matched, person_px):
        preds[key]["predictions"] += len(masks)
        used = {pi for pi, _ in matched.values()}
        for pi, m in enumerate(masks):
            if pi not in used:
                preds[key]["unmatched"] += 1
                if float((m & person_px).sum()) < 0.5 * float(m.sum()):
                    preds[key]["off_person"] += 1

    for k, sdir in enumerate(ds.samples):
        if a.n and n_frames >= a.n:
            break
        if not has_amodal(sdir):
            continue
        item = ds[k]
        img = pc.photo_from_tensor(item["src_rgb"])
        seg = item["src_seg"][0].numpy().astype(np.int32)
        inst = item["src_instance"][0].numpy().astype(np.int64)
        depth_gt = item["src_depth"][0].numpy().astype(np.float32)
        rec = load_amodal(sdir)
        people = people_of(rec, gate, seg, inst, depth_gt)
        H, W = seg.shape
        person_px = seg == 1
        for j in range(rec.n):
            if int(rec["cls"][j]) == 0:
                person_px |= rec.full_mask(j, "src", H, W)
        n_frames += 1
        # the segmenter + Depth Anything (the pipeline's estimators)
        lab, pins = parser.segment(img)
        depth = parser.estimate_depth(img)
        smasks = [(pins == i) & (lab == 1) for i in np.unique(pins[lab == 1]) if i > 0]
        smasks = [m for m in smasks if int(m.sum()) >= MIN_PRED_PX]
        sm = match([p["vis"] for p in people], smasks)
        count("segmenter", smasks, sm, person_px)
        # the body-mesh model, each variant
        res = {}
        for key, thr, zoom in variants:
            t1 = time.time()
            bodies = run_mhr(*mhr[:3], img, cfg.fov_deg, device,
                             a.det_thresh if thr is None else thr, zoom)
            secs[key] += time.time() - t1
            bm = match([p["whole"] for p in people], [b[0] for b in bodies])
            count(key, [b[0] for b in bodies], bm, person_px)
            res[key] = (bodies, bm)
        for gi, p in enumerate(people):
            r = {"sample": sdir.name, "iid": p["iid"], "height_px": p["height_px"],
                 "hidden": round(p["hidden"], 4), "hidden_strict": round(p["hidden_strict"], 4),
                 "z_true": round(p["z_true"], 3), "segmenter_found": gi in sm,
                 "da_z_true_vis": (round(float(np.median(depth[p["vis"]])), 3)
                                   if int(p["vis"].sum()) >= MIN_VIS_PX else None)}
            if gi in sm:
                m = smasks[sm[gi][0]]
                r.update(segmenter_iou=round(sm[gi][1], 4),
                         segmenter_z=round(float(np.median(depth[m])), 3))
            for key, (bodies, bm) in res.items():
                r[f"{key}_found"] = gi in bm
                if gi in bm:
                    sil, z, zp = bodies[bm[gi][0]]
                    st = p["strict"]
                    r[f"{key}_iou"] = round(bm[gi][1], 4)
                    r[f"{key}_z"] = round(z, 3)
                    r[f"{key}_pelvis_z"] = round(zp, 3)
                    r[f"{key}_strict_cover"] = (round(float((sil & st).sum()) / int(st.sum()), 4)
                                                if st.any() else None)
            rows.append(r)
        if n_frames % 50 == 0:
            print(f"[body_check] {n_frames} frames, {len(rows)} people, "
                  f"{(time.time() - t0) / n_frames:.2f} s a frame "
                  f"(mesh variants {', '.join(f'{k} {s / n_frames:.2f}' for k, s in secs.items())})",
                  flush=True)
    seg_sum = summarise(rows, "segmenter")
    out = {"data_dir": str(a.data_dir), "split": a.split, "frames": n_frames,
           "people": len(rows), "match_iou": MATCH_IOU, "min_pred_px": MIN_PRED_PX,
           "seconds_a_frame": (time.time() - t0) / max(1, n_frames),
           "segmenter": {"seg_model": cfg.seg_model_id, "depth_model": cfg.depth_model_id,
                         **seg_sum, **preds["segmenter"]}}
    for key, thr, zoom in variants:
        out[key] = {"checkpoint": Path(a.mhr_ckpt).name,
                    "det_thresh": a.det_thresh if thr is None else thr, "zoom": zoom,
                    "declared": key == VARIANTS[0][0],
                    "seconds_a_frame": secs[key] / max(1, n_frames),
                    **mesh_summary(rows, key, seg_sum["h40_up"]["recall"]), **preds[key]}
    if variants:
        key = VARIANTS[0][0]
        both = [r for r in rows if r["segmenter_found"] and r[f"{key}_found"]]
        if both:
            out["placed_on_both_found"] = {
                "mesh": placed(np.array([r[f"{key}_z"] / r["z_true"] for r in both])),
                "segmenter": placed(np.array([r["segmenter_z"] / r["z_true"] for r in both]))}
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "body_check.json").write_text(json.dumps({**out, "rows": rows}, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
