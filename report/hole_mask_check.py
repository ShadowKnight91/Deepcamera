"""E7 of the thesis proposal: is the hole mask right? (21 Dec 2026)

The protocol calls a target pixel "invented" when the lift of the photo left it
empty. Here that mask is compared with the exact answer: CARLA's depth of the
target view says which surface each target pixel shows, and its depth of the
source view says whether the photo saw that surface. True geometry, val
(Town02), no completer, no diffusion, no trained model.

Exact label of a target pixel (sky apart): its surface point is taken into the
source camera. VISIBLE if it lands in the frame and the photo's depth at one of
the four pixels around it is within 5% of its own; OUTSIDE if it leaves the
frame; BEHIND if everything there is nearer; OTHER if the photo saw past it.

READING, fixed before the first run: the mask passes if, over all views,
  (a) at least 95% of the pixels filled by the photo's own points are VISIBLE;
  (b) at least 90% of the holes that are not sky are OUTSIDE or BEHIND.
Reported beside it: what the vehicle boxes and billboards add (a front-end
guess the protocol counts as "not a hole"), the sky label, and turn sizes.

RESULT, 21 Dec (792 views): (a) fails, (b) holds; see new_weekly_plan.txt, E7.
Added after it, to explain (a), not part of the reading: the points that are
not visible are split into COVERED (the true surface is nearer than the point
drawn: an object the photo never saw stands in front), SPILL (within 3 px of a
truly visible pixel: the 2 px splat discs) and REST.

    python report/hole_mask_check.py <data_dir> <out.json> [step] [workers]
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 0.05                     # the renderer's own "same surface" tolerance (SEEN_DEPTH_TOL)
FAR = 500.0                    # beyond this the target pixel is sky (CARLA's far plane is 1000 m)
PRED = ("points", "proxy", "hole_outside", "hole_inside", "hole_sky")
TRUE = ("visible", "outside", "behind", "other", "sky")
G = {}


def quarantined(data_dir):
    """Names in <data_dir>_quarantine.tsv: on Sol those folders are moved away."""
    f = Path(str(data_dir).rstrip("/\\") + "_quarantine.tsv")
    if not f.exists():
        return set()
    return {l.split("\t")[0].strip() for l in f.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")}


def _init(data_dir):
    sys.path.insert(0, str(HERE.parent))
    import run_provenance_selftest  # noqa: F401  (stubs diffusers etc. where absent)
    import torch
    torch.set_num_threads(1)
    import check_geometry as cg
    import pipeline2_carla_v2 as p
    import pipeline2_provenance as pv
    cfg = p.Config()
    G.update(cg=cg, p=p, pv=pv, cfg=cfg,
             ds=p.CARLADataset(data_dir, cfg, split="val", val_split=cfg.val_split, lean=False),
             parts=p.Pipeline2(refinement_model=None, cfg=cfg, device="cpu"),
             renderer=p.CoarseRenderer(cfg))


def one(i):
    import cv2
    import numpy as np
    from torch.utils.data import default_collate
    cg, p, pv, cfg = G["cg"], G["p"], G["pv"], G["cfg"]
    d = Path(G["ds"].samples[i])
    raw = cg.load_raw(d, cfg)
    aux = cfg.legacy_aux_fov_deg if "sensor_fov" not in raw["camera"] else None
    rs = lambda a: p.fov_resample(a, aux, cfg.fov_deg)
    zs, zt = rs(raw["src_depth"]).astype(np.float64), rs(raw["tgt_depth"]).astype(np.float64)
    move = p.CameraMove.from_camera_json(raw["camera"])
    assets = pv.scene_from_carla_batch(default_collate([G["ds"][i]]), 0, cfg, G["parts"])
    _, hole, _, sky, _, outside, drawn = pv.render_provenance(assets, move, with_outside=True,
                                                             with_depth=True)
    pts_hole = G["renderer"].render([], [], assets.background, None, move=move)[1]
    hole, sky, outside = hole > 0, sky > 0, outside > 0
    pred = np.where(sky, 4, np.where(hole & outside, 2, np.where(hole, 3,
                    np.where(pts_hole > 0, 1, 0))))
    # the exact label
    H, W = zt.shape
    vv, uu = np.mgrid[0:H, 0:W]
    f = cfg.focal_length
    pt = np.stack([(uu - cfg.cx) / f * zt, (vv - cfg.cy) / f * zt, zt], -1).reshape(-1, 3)
    ps = pt @ move.rotation().astype(np.float64) + move.translation().astype(np.float64)   # R^T p + t
    Z = ps[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = cfg.cx + f * ps[:, 0] / Z, cfg.cy + f * ps[:, 1] / Z
    ins = (Z > 0.05) & (u > -0.5) & (u < W - 0.5) & (v > -0.5) & (v < H - 0.5)
    u0, v0 = np.where(ins, np.floor(u), 0).astype(int), np.where(ins, np.floor(v), 0).astype(int)
    vis, nearer = np.zeros(H * W, bool), np.ones(H * W, bool)
    for dy in (0, 1):
        for dx in (0, 1):
            dep = zs[np.clip(v0 + dy, 0, H - 1), np.clip(u0 + dx, 0, W - 1)]
            vis |= np.abs(dep - Z) <= TOL * np.abs(Z)
            nearer &= dep < Z * (1 - TOL)
    true = np.where(~ins, 1, np.where(vis, 0, np.where(nearer, 2, 3))).reshape(H, W)
    true[zt >= FAR] = 4
    m = np.bincount((pred * 5 + true).ravel(), minlength=25)
    wrong = (pred == 0) & ((true == 1) | (true == 2))
    covered = wrong & (drawn > zt * (1 + TOL))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    spill = wrong & ~covered & (cv2.dilate((true == 0).astype(np.uint8), disc) > 0)
    why = [int(wrong.sum()), int(covered.sum()), int(spill.sum())]
    R = move.rotation()
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2))))
    return d.name, move.move_type, round(ang, 2), m.tolist(), why


def table(ms):
    import numpy as np
    m = np.array(ms, dtype=np.float64).sum(0).reshape(5, 5)
    g = lambda r: m[r, :4]                                  # non-sky target pixels
    holes = g(2) + g(3)
    share = lambda a, k: round(100 * float(a[list(k)].sum() / max(a.sum(), 1)), 2)
    return {
        "a_points_truly_visible_pct": share(g(0), (0,)),
        "b_holes_truly_unseen_pct": share(holes, (1, 2)),
        "holes_outside_label_right_pct": share(g(2), (1,)),
        "holes_inside_label_right_pct": share(g(3), (2,)),
        "proxy_truly_visible_pct": share(g(1), (0,)),
        "not_holes_truly_visible_pct": share(g(0) + g(1), (0,)),
        "unseen_pixels_caught_as_holes_pct": round(100 * float(
            holes[1:3].sum() / max(m[:4, 1:3].sum(), 1)), 2),
        "agreement_seen_vs_unseen_pct": round(100 * float(
            (g(0)[0] + g(1)[0] + holes[1:3].sum()) / max(m[:4, :3].sum(), 1)), 2),
        "sky_label_right_pct": round(100 * float(m[4, 4] / max(m[4].sum(), 1)), 2),
        "frame_share_pct": {k: round(100 * float(m[r].sum() / m.sum()), 2) for r, k in enumerate(PRED)},
        "confusion_pixels": {k: dict(zip(TRUE, map(int, m[r]))) for r, k in enumerate(PRED)}}


def main():
    data_dir, out = sys.argv[1], Path(sys.argv[2])
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    sys.path.insert(0, str(HERE.parent))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data_dir,)) as ex:
        names, bad = ex.submit(_names).result(), quarantined(data_dir)
        idx = [i for i, x in enumerate(names) if x not in bad]
        n = len(idx)
        rows = list(ex.map(one, idx[::step], chunksize=4))
    res = {"what": "hole mask against exact visibility, true geometry, val", "views": len(rows),
           "of": n, "step": step, "tol": TOL, "all": table([r[3] for r in rows])}
    for lo, hi in ((0, 20), (20, 40), (40, 70)):
        sub = [r[3] for r in rows if lo <= r[2] < hi]
        if sub:
            res[f"turn_{lo}_{hi}"] = {"views": len(sub), **table(sub)}
    a, b = res["all"]["a_points_truly_visible_pct"], res["all"]["b_holes_truly_unseen_pct"]
    w = [sum(r[4][k] for r in rows) for k in range(3)]
    res["wrong_points_pct"] = {"covered": round(100 * w[1] / max(w[0], 1), 1), "spill": round(100 * w[2] / max(w[0], 1), 1),
                               "rest": round(100 * (w[0] - w[1] - w[2]) / max(w[0], 1), 1)}
    res["verdict"] = f"(a) {a} >= 95: {a >= 95}; (b) {b} >= 90: {b >= 90}"
    res["rows"] = rows
    out.write_text(json.dumps(res))
    for k in ("all", "turn_0_20", "turn_20_40", "turn_40_70"):
        if k in res:
            print(k, json.dumps({x: y for x, y in res[k].items() if x != "confusion_pixels"}))
    print(json.dumps(res["all"]["confusion_pixels"]))
    print("why (a) misses, % of the wrong points:", res["wrong_points_pct"])
    print("VERDICT", res["verdict"], "|", len(rows), "views")


def _names():
    return [Path(d).name for d in G["ds"].samples]


if __name__ == "__main__":
    main()
