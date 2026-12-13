"""
Geometry and data-path tests for pipeline2_carla_v2.py.

Runs on CPU in well under a minute with synthetic data -- no CARLA server, no
GPU, no downloaded model, no collected data -- so it belongs in every sbatch
sanity block. Unlike test_compositional.py this imports the real module:
the whole point is to exercise the shipped geometry end to end.

WHAT IT GUARDS (each one was a real, silent bug before 2026-09-23):

  camera move    One definition (CameraMove) of "source camera -> target
                 camera". The data used CARLA's +pitch = UP while the
                 renderer used +pitch = DOWN, so every coarse render was
                 tilted the wrong way. Checked three ways: round-trips of the
                 network encoding, the documented sign semantics, and --
                 when the carla package is importable -- a point-by-point
                 projection comparison against CARLA's own transform
                 matrices for all three move types.

  renderer       (a) A zero move must reproduce the source image, labels and
                 instance ids. (b) A real move of a textured plane must match
                 an independent analytic warp -- and a pitch-flipped render
                 must NOT, so the test can actually catch the old bug.

  FOV resample   Legacy depth/seg/instance maps were captured at 90 deg
                 while RGB was 70 deg. fov_resample must turn a 90 deg map
                 into the 70 deg one.

  labels         CARLA >= 0.9.14 tags (the old table read walls as people and
                 terrain as vehicles) and the Mask2Former-Cityscapes class
                 names (the old table mixed id schemes, and keyed instances
                 on a field HF never emits).

  dataset        Town splits (val/test towns never in train), legacy dirs,
                 the legacy pitch / FOV / tag fixes applied at load, and the
                 coarse-render cache returning TARGET-view labels.

Usage:  python test_geometry.py        exit 0 = all pass, 1 = regression
"""
import json
import math
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2                                   # noqa: E402
import torch                                 # noqa: E402
import pipeline2_carla_v2 as p               # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


cfg = p.Config()
cfg.device = "cpu"
H, W = cfg.image_h, cfg.image_w
F, CX, CY = cfg.focal_length, cfg.cx, cfg.cy


# ─────────────────────────────────────────────────────────────────────────────
def test_camera_move():
    print("CameraMove")
    rng = np.random.default_rng(0)
    worst_ang, worst_t = 0.0, 0.0
    for _ in range(2000):
        m = p.CameraMove(rng.uniform(-85, 85), rng.uniform(-179, 179),
                         *rng.uniform(-7, 7, 3), "orbit")
        v = m.encode(cfg)
        m2 = p.CameraMove.decode(v, cfg, "orbit")
        worst_ang = max(worst_ang, abs(m2.pitch_down_deg - m.pitch_down_deg),
                        abs(p._wrap_deg(m2.yaw_right_deg - m.yaw_right_deg)))
        worst_t = max(worst_t, abs(m2.tx - m.tx), abs(m2.ty - m.ty), abs(m2.tz - m.tz))
    check("encode/decode round trip", worst_ang < 1e-3 and worst_t < 1e-5,
          f"max angle err {worst_ang:.2e} deg, max t err {worst_t:.2e} m")
    check("DELTA_DIM matches encode()", p.CameraMove().encode(cfg).numel() == p.DELTA_DIM)

    try:
        p.CameraMove.decode(torch.zeros(5), cfg)
        check("5-value (legacy) delta is refused", False)
    except ValueError:
        check("5-value (legacy) delta is refused", True)

    legacy = p.CameraMove.from_camera_json({"delta": {"pitch": 12.0, "yaw": -7.0, "height": 2.5}})
    check("legacy camera.json: CARLA +pitch(up) -> pitch_down negated",
          legacy.pitch_down_deg == -12.0 and legacy.yaw_right_deg == -7.0
          and legacy.ty == -2.5 and legacy.tx == 0.0 and legacy.tz == 0.0)
    m = p.CameraMove(8.25, -13.5, 1.25, -0.75, 2.5, "lateral")
    back = p.CameraMove.from_camera_json({"move": m.as_dict(), "delta": {"pitch": 99, "yaw": 99, "height": 99}})
    check("new camera.json 'move' record wins and round-trips", back == m)

    # Documented sign semantics.
    ahead = p.CameraMove(pitch_down_deg=20.0).to_target(np.array([[0.0, 0.0, 10.0]]))[0]
    check("pitch_down>0: a point straight ahead moves UP in the image", ahead[1] < -1.0)
    right = p.CameraMove(yaw_right_deg=90.0).to_target(np.array([[10.0, 0.0, 0.0]]))[0]
    check("yaw_right=+90: a point 10 m to the right is dead ahead",
          np.allclose(right, [0.0, 0.0, 10.0], atol=1e-4))
    ground = np.array([[0.0, 1.5, 10.0]])
    lifted = p.CameraMove.from_pitch_yaw_height(0, 0, 2.0).to_target(ground)[0]
    check("lifting the camera pushes a ground point DOWN the frame", lifted[1] > ground[0, 1])

    # A true orbit keeps its pivot at the same pixel (level camera, no lift).
    worst = 0.0
    for th in (-60.0, -25.0, 10.0, 40.0):
        for px, pz in ((0.0, 12.0), (3.0, 20.0), (-4.0, 8.0)):
            m = p.CameraMove.orbit_about(th, px, pz)
            q = m.to_target(np.array([[px, 0.7, pz]]))[0]
            worst = max(worst, abs(q[0] / q[2] - px / pz), abs(q[1] / q[2] - 0.7 / pz))
    check("orbit_about keeps the pivot's image position", worst < 1e-5, f"{worst:.2e}")
    m = p.CameraMove.orbit_about(30.0, 0.0, 10.0)
    check("orbit_about(+theta) swings the camera LEFT and turns it RIGHT",
          m.tx < 0 and m.yaw_right_deg == 30.0 and m.tz > 0)

    try:
        p.check_delta_dim({"k": torch.zeros(128, 5)}, "old.pt", "k")
        check("check_delta_dim refuses a 5-value checkpoint", False)
    except RuntimeError:
        check("check_delta_dim refuses a 5-value checkpoint", True)
    p.check_delta_dim({"k": torch.zeros(128, p.DELTA_DIM)}, "new.pt", "k")


# ─────────────────────────────────────────────────────────────────────────────
def test_against_carla_matrices():
    print("CameraMove vs CARLA transform matrices")
    try:
        import carla
    except ImportError:
        print("  SKIP  carla package not importable")
        return
    col = object.__new__(p.CARLACollector)
    col.carla = carla
    col.cfg = p.Config()
    rng = np.random.default_rng(1)
    C = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)  # UE -> cam

    def to_cam(tf, P):
        q = np.linalg.inv(np.asarray(tf.get_matrix(), dtype=np.float64)) @ np.append(P, 1.0)
        return C @ q[:3]

    for mtype in ("inplace", "orbit", "lateral"):
        col.cfg.move_type_weights = {mtype: 1.0}
        worst_px, worst_t, worst_bearing = 0.0, 0.0, 0.0
        for _ in range(200):
            src = carla.Transform(
                carla.Location(x=float(rng.uniform(-200, 200)), y=float(rng.uniform(-200, 200)),
                               z=float(rng.uniform(2, 8))),
                carla.Rotation(pitch=0.0, yaw=float(rng.uniform(-180, 180)), roll=0.0))
            r = math.radians(src.rotation.yaw)
            fwd, side = rng.uniform(6, 20), rng.uniform(-4, 4)   # < orbit_max_pivot_m
            pivot = carla.Location(x=src.location.x + fwd * math.cos(r) - side * math.sin(r),
                                   y=src.location.y + fwd * math.sin(r) + side * math.cos(r),
                                   z=src.location.z - rng.uniform(1, 5))
            move, tgt = col._sample_move(src, pivot)
            if move.move_type != mtype:
                check(f"{mtype}: sampled the requested move type", False, move.move_type)
                return
            rel = np.asarray(col._relative_pose_ue(src, tgt), dtype=np.float64)
            t_ue = C @ rel[:3, 3]
            worst_t = max(worst_t, float(np.abs(t_ue - move.translation()).max()))
            # Random world points in front of the TARGET camera.
            for _k in range(20):
                P_cam = np.array([rng.uniform(-8, 8), rng.uniform(-4, 4), rng.uniform(3, 60)])
                M = np.asarray(tgt.get_matrix(), dtype=np.float64)
                P_world = (M @ np.append(C.T @ P_cam, 1.0))[:3]
                a = to_cam(tgt, P_world)                       # CARLA's answer
                b = move.to_target(to_cam(src, P_world)[None])[0].astype(np.float64)
                ua, va = F * a[0] / a[2] + CX, F * a[1] / a[2] + CY
                ub, vb = F * b[0] / b[2] + CX, F * b[1] / b[2] + CY
                worst_px = max(worst_px, abs(ua - ub), abs(va - vb))
            if mtype == "orbit":
                # Horizontal bearing of the pivot relative to each heading
                # (the camera-frame angle would mix in the pitch).
                def bearing(tf):
                    dx, dy = pivot.x - tf.location.x, pivot.y - tf.location.y
                    return math.degrees(math.atan2(dy, dx)) - tf.rotation.yaw
                d = p._wrap_deg(bearing(tgt) - bearing(src))
                worst_bearing = max(worst_bearing, abs(d))
        check(f"{mtype}: projections agree with CARLA to < 0.05 px",
              worst_px < 0.05, f"worst {worst_px:.4f} px")
        check(f"{mtype}: hand-derived translation == CARLA relative pose",
              worst_t < 1e-3, f"worst {worst_t:.2e} m")
        if mtype == "orbit":
            check("orbit keeps the targeted actor's bearing (within jitter)",
                  worst_bearing <= col.cfg.move_yaw_jitter_deg + 0.5,
                  f"worst {worst_bearing:.2f} deg")
    col.cfg.move_type_weights = {"orbit": 1.0}
    src = carla.Transform(carla.Location(x=0.0, y=0.0, z=5.0), carla.Rotation(yaw=0.0))
    far, _ = col._sample_move(src, carla.Location(x=col.cfg.orbit_max_pivot_m + 10.0, y=0.0, z=0.0))
    check("orbit about a far actor falls back to a lateral move", far.move_type == "lateral")


# ─────────────────────────────────────────────────────────────────────────────
def synthetic_street(rng):
    """Sky strip, a wall at 25 m, a ground plane 3 m below the camera, and one
    person (instance 7) at 9 m. Returns (image, parsed, person_mask)."""
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    v = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    ground_z = np.where(v > CY + 0.5, 3.0 * F / np.maximum(v - CY, 1e-3), np.inf)
    depth = np.where(ground_z < 25.0, ground_z, 25.0).astype(np.float32)
    label = np.where(ground_z < 25.0, 3, 5).astype(np.int32)
    label[:40] = 7
    depth[:40] = 100.0
    person = np.zeros((H, W), dtype=bool)
    person[230:331, 240:271] = True
    label[person] = 1
    depth[person] = 9.0
    inst = np.zeros((H, W), dtype=np.int32)
    inst[person] = 7
    parsed = {"depth_map": depth, "label_map": label, "instance_map": inst,
              "confidence": np.ones_like(depth)}
    return img, parsed, person


def test_renderer_identity():
    print("CoarseRenderer: zero move reproduces the source")
    rng = np.random.default_rng(2)
    img, parsed, person = synthetic_street(rng)
    pipe = p.Pipeline2(None, cfg)
    scene = pipe.build_scene(parsed, img)
    check("person extracted as one instance",
          len(scene["persons"]) == 1 and scene["persons"][0]["instance_id"] == 7)
    coarse, hole, inst, sky, seg = pipe.render_scene(
        scene, p.CameraMove(), return_instance_map=True, return_sky_mask=True,
        return_seg=True)
    non_sky = parsed["label_map"] != 7
    exact = (coarse == img).all(-1)
    frac = exact[non_sky].mean()
    check("coarse == source on >= 98% of non-sky pixels", frac >= 0.98, f"{frac:.4f}")
    check("person pixels reproduced exactly", exact[person].mean() == 1.0,
          f"{exact[person].mean():.4f}")
    r = cfg.splat_radius
    check("holes = the sky strip, minus the splat's r-px fringe",
          not hole[non_sky].any() and hole[:40 - r].all(),
          f"{int(hole[non_sky].sum())} holes on geometry")
    check("sky mask == holes at zero move", (sky == hole).all())
    agree = (seg == parsed["label_map"]).mean()
    check("target seg == source labels on >= 98% (sky filled as 7)", agree >= 0.98, f"{agree:.4f}")
    check("instance map owns every person pixel", (inst[person] == 7).all())

    # The billboard alone must cover the person's mask exactly (box fit,
    # alpha cut-out, rasteriser pixel convention).
    empty_bg = {"point_cloud": np.zeros((0, 3), np.float32),
                "colours": np.zeros((0, 3), np.float32)}
    r_img, _h, solo = pipe.renderer.render(scene["persons"], [], empty_bg, None,
                                           move=p.CameraMove(), return_instance_map=True)
    check("billboard alone covers exactly the person mask", ((solo == 7) == person).all(),
          f"IoU {((solo == 7) & person).sum() / max(1, ((solo == 7) | person).sum()):.4f}")
    check("billboard texture lands on the right pixels", (r_img[person] == img[person]).all())


def smooth_texture():
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    chans = []
    for ph in (0.0, 1.7, 3.1):
        chans.append(128 + 90 * np.sin(2 * np.pi * uu / 57 + ph) * np.cos(2 * np.pi * vv / 43 + ph / 2))
    return np.clip(np.stack(chans, -1), 0, 255).astype(np.uint8)


def analytic_plane_warp(img, move, Zp):
    R = move.rotation().astype(np.float64)
    t = move.translation().astype(np.float64)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d_t = np.stack([(uu - CX) / F, (vv - CY) / F, np.ones_like(uu)], -1)
    d_s = d_t @ R                                   # R^T d for row vectors
    lam = (Zp - t[2]) / d_s[..., 2]
    P = lam[..., None] * d_s + t
    us = np.round(P[..., 0] * F / P[..., 2] + CX).astype(np.int64)
    vs = np.round(P[..., 1] * F / P[..., 2] + CY).astype(np.int64)
    ok = (lam > 0) & (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
    out = np.zeros_like(img)
    out[ok] = img[vs[ok], us[ok]]
    return out, ok


def test_renderer_vs_analytic():
    print("CoarseRenderer: real move vs analytic plane warp")
    img = smooth_texture()
    Zp = 15.0
    parsed = {"depth_map": np.full((H, W), Zp, np.float32),
              "label_map": np.full((H, W), 5, np.int32),
              "instance_map": np.zeros((H, W), np.int32),
              "confidence": np.ones((H, W), np.float32)}
    bg = p.BackgroundModule(cfg).build(parsed, img)
    rend = p.CoarseRenderer(cfg)
    move = p.CameraMove(pitch_down_deg=10.0, yaw_right_deg=-15.0,
                        tx=1.5, ty=-1.0, tz=2.0, move_type="lateral")
    coarse, hole = rend.render([], [], bg, None, move=move)
    exp, ok = analytic_plane_warp(img, move, Zp)
    both = ok & (hole == 0)
    mae = np.abs(coarse[both].astype(float) - exp[both].astype(float)).mean()
    check("co-visible pixels match the analytic warp (MAE < 6)", mae < 6.0, f"MAE {mae:.2f}")
    cover = (hole[ok] == 0).mean()
    check("splat covers >= 97% of the co-visible region", cover >= 0.97, f"{cover:.4f}")
    # Beyond the splat radius (+1 px of rounding) from the co-visible region,
    # nothing may be drawn.
    k = 2 * (cfg.splat_radius + 1) + 1
    far = cv2.dilate(ok.astype(np.uint8), np.ones((k, k), np.uint8)) == 0
    outside = (hole[far] == 1).mean() if far.any() else 1.0
    check("nothing drawn outside the source frustum", outside == 1.0, f"{outside:.4f}")

    flipped = p.CameraMove(-move.pitch_down_deg, move.yaw_right_deg,
                           move.tx, move.ty, move.tz)
    c2, h2 = rend.render([], [], bg, None, move=flipped)
    both2 = ok & (h2 == 0)
    mae2 = np.abs(c2[both2].astype(float) - exp[both2].astype(float)).mean()
    check("a pitch-FLIPPED render does not match (test has power)", mae2 > 25.0,
          f"MAE {mae2:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
def ray_pattern(fov_deg, size=None):
    """Raw CARLA tags as a piecewise-constant function of ray direction, as
    a camera with this fov would see them (pixel centres at i - (W-1)/2)."""
    Hs, Ws = size or (H, W)
    f = (Ws / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    uu, vv = np.meshgrid(np.arange(Ws), np.arange(Hs))
    x = (uu - (Ws - 1) / 2.0) / f
    y = (vv - (Hs - 1) / 2.0) / f
    tags = np.array([1, 2, 3, 12, 14, 9, 11], dtype=np.uint8)
    idx = (np.floor(3 * x).astype(int) + 7 * np.floor(3 * y).astype(int)) % len(tags)
    return tags[idx]


def test_fov_resample():
    print("fov_resample (legacy 90 deg maps -> 70 deg RGB grid)")
    a90, a70 = ray_pattern(90.0), ray_pattern(70.0)
    got = p.fov_resample(a90, 90.0, 70.0)
    agree = (got == a70).mean()
    check("90->70 resample matches a native 70 deg capture (>= 99%)", agree >= 0.99, f"{agree:.4f}")
    check("dtype preserved", got.dtype == a90.dtype)
    i32 = p.fov_resample(a90.astype(np.int32) * 1000 + 7, 90.0, 70.0)
    check("int32 instance ids survive exactly (no blending)",
          set(np.unique(i32)) <= set(np.unique(a90.astype(np.int32) * 1000 + 7)))
    check("same fov is a no-op", p.fov_resample(a70, 70.0, 70.0) is a70)


# ─────────────────────────────────────────────────────────────────────────────
def test_labels():
    print("Label tables")
    raw = np.arange(29)
    got = p.carla_tags_to_simple(raw)
    want = {0: 0, 1: 3, 2: 4, 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5, 9: 6, 10: 6, 11: 7,
            12: 1, 13: 1, 14: 2, 15: 2, 16: 2, 17: 2, 18: 2, 19: 2, 20: 5, 21: 0,
            22: 0, 23: 0, 24: 3, 25: 3, 26: 5, 27: 3, 28: 5}
    check("CARLA >= 0.9.14 tags -> simple labels", all(got[k] == v for k, v in want.items()))
    check("walls (4) are NOT people, terrain (10) is NOT a vehicle", got[4] != 1 and got[10] != 2)

    # HF facebook/mask2former-swin-small-cityscapes-panoptic config.id2label
    names = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
             "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
             "truck", "bus", "train", "motorcycle", "bicycle"]
    idmap = p.SceneParser.class_id_map({i: n for i, n in enumerate(names)})
    want = [3, 4, 5, 5, 5, 5, 5, 5, 6, 6, 7, 1, 1, 2, 2, 2, 2, 2, 2]
    check("Cityscapes class names -> simple labels", [idmap[i] for i in range(19)] == want)

    class Proc:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(1)}

        def post_process_panoptic_segmentation(self, outputs, target_sizes):
            h, w = target_sizes[0]
            seg = torch.zeros((h, w), dtype=torch.int32)
            seg[:10] = 1
            seg[10:20, :5] = 2
            seg[10:20, 5:] = 3
            seg[20:] = 4
            info = [{"id": 1, "label_id": 10}, {"id": 2, "label_id": 11},
                    {"id": 3, "label_id": 11}, {"id": 4, "label_id": 0}]
            return [{"segmentation": seg, "segments_info": info}]

    class Model:
        config = types.SimpleNamespace(id2label={i: n for i, n in enumerate(names)})

        def __call__(self, **kw):
            return None

    sp = p.SceneParser(cfg)
    sp._seg_model, sp._seg_processor, sp._seg_id_to_simple = Model(), Proc(), idmap
    lab, ins = sp.segment(np.zeros((30, 12, 3), np.uint8))
    check("panoptic -> labels (sky / person / road)",
          (lab[:10] == 7).all() and (lab[10:20] == 1).all() and (lab[20:] == 3).all())
    check("two adjacent people -> two instances, stuff -> none",
          len(np.unique(ins[10:20])) == 2 and (ins[:10] == 0).all() and (ins[20:] == 0).all())

    sp._depth_model = lambda img: {"predicted_depth": torch.full((1, 40, 50), 7.5),
                                   "depth": None}
    d = sp.estimate_depth(np.zeros((30, 12, 3), np.uint8))
    check("estimate_depth uses predicted_depth (metres), resized to the image",
          d.shape == (30, 12) and np.allclose(d, 7.5))

    check("town names", p.town_base_name("Carla/Maps/Town10HD_Opt") == "Town10HD"
          and p.sample_town("Town05_000123") == "Town05"
          and p.sample_town("Town10HD_000001") == "Town10HD"
          and p.sample_town("Town10HD_Opt_000001") == "Town10HD"
          and p.sample_town("000123") is None)


# ─────────────────────────────────────────────────────────────────────────────
def write_sample(d, camera, seg_raw, depth, rng):
    os.makedirs(d, exist_ok=True)
    for view in ("src", "tgt"):
        cv2.imwrite(os.path.join(d, f"{view}_rgb.png"),
                    rng.integers(0, 256, (H, W, 3), dtype=np.uint8))
        np.save(os.path.join(d, f"{view}_depth.npy"), depth.astype(np.float16))
        np.save(os.path.join(d, f"{view}_seg.npy"), seg_raw.astype(np.uint8))
        np.save(os.path.join(d, f"{view}_instance.npy"),
                (seg_raw.astype(np.uint16) * 3 + 1) * (np.isin(seg_raw, (12, 14))))
    with open(os.path.join(d, "camera.json"), "w") as fh:
        json.dump(camera, fh)
    with open(os.path.join(d, "actors.json"), "w") as fh:
        json.dump([], fh)


def test_dataset():
    print("CARLADataset: town splits, legacy fixes, render cache")
    rng = np.random.default_rng(3)
    root = tempfile.mkdtemp(prefix="scenelift_ds_")
    try:
        intr = {"fx": F, "fy": F, "cx": CX, "cy": CY}
        depth = np.full((H, W), 12.0, np.float32)
        legacy_cam = {"delta": {"pitch": 12.0, "yaw": -7.0, "height": 2.5}, "intrinsics": intr}
        for name in ("000000", "000001"):
            write_sample(os.path.join(root, name), legacy_cam, ray_pattern(90.0), depth, rng)
        new_move = p.CameraMove(6.0, 20.0, 2.0, -1.0, 1.0, "orbit")
        new_cam = {"format": 2, "move": new_move.as_dict(),
                   "sensor_fov": {"rgb": 70.0, "depth": 70.0, "seg": 70.0, "instance": 70.0},
                   "intrinsics": intr}
        for town in ("Town01", "Town02", "Town05"):
            write_sample(os.path.join(root, f"{town}_000000"), new_cam, ray_pattern(70.0), depth, rng)
        os.makedirs(os.path.join(root, "_coarse_cache"))

        names = {sp: sorted(x.name for x in p.CARLADataset(root, cfg, split=sp).samples)
                 for sp in ("train", "val", "test")}
        check("train = train towns + legacy dirs (as Town10HD)",
              names["train"] == ["000000", "000001", "Town01_000000"], str(names["train"]))
        check("val = Town02 only, test = Town05 only",
              names["val"] == ["Town02_000000"] and names["test"] == ["Town05_000000"])
        check("_coarse_cache is not a sample", all("_coarse_cache" not in v for v in names.values()))

        ds = p.CARLADataset(root, cfg, split="train")
        leg = ds[0]
        m = p.CameraMove.decode(leg["delta"], cfg)
        check("legacy delta: pitch negated, yaw kept, lift -> ty",
              abs(m.pitch_down_deg + 12.0) < 1e-3 and abs(m.yaw_right_deg + 7.0) < 1e-3
              and abs(m.ty + 2.5) < 1e-4, f"{m}")
        check("legacy town/move_type", leg["town"] == "Town10HD" and leg["move_type"] == "inplace")
        want70 = p.carla_tags_to_simple(ray_pattern(70.0))
        agree = (leg["src_seg"][0].numpy() == want70).mean()
        check("legacy 90 deg seg resampled onto the 70 deg grid + relabelled",
              agree >= 0.99, f"{agree:.4f}")
        new = ds[2]
        agree_new = (new["src_seg"][0].numpy() == want70).mean()
        check("new-format seg loads without resampling", agree_new == 1.0, f"{agree_new:.4f}")
        check("new-format move decodes exactly",
              p.CameraMove.decode(new["delta"], cfg, "orbit").shift_m() - new_move.shift_m() < 1e-4
              and new["move_type"] == "orbit")
        lean = p.CARLADataset(root, cfg, split="train", lean=True)[0]
        check("lean=True drops target-view maps", "tgt_seg" not in lean and "tgt_seg" in leg)

        only_legacy = tempfile.mkdtemp(prefix="scenelift_legacy_")
        try:
            for name in ("000000", "000001"):
                shutil.copytree(os.path.join(root, name), os.path.join(only_legacy, name))
            try:
                p.CARLADataset(only_legacy, cfg, split="test")
                check("legacy-only dataset refuses split='test'", False)
            except ValueError:
                check("legacy-only dataset refuses split='test'", True)
            check("legacy-only dataset keeps the old val split",
                  len(p.CARLADataset(only_legacy, cfg, split="val")) == 1)
        finally:
            shutil.rmtree(only_legacy, ignore_errors=True)

        # Coarse cache round trip returns TARGET-view labels.
        from torch.utils.data import DataLoader
        batch = next(iter(DataLoader(p.CARLADataset(root, cfg, split="test"), batch_size=1)))
        pipe = p.Pipeline2(None, cfg)
        cb = p.CoarseBatchBuilder(cfg, pipe, root, cache_dir=os.path.join(root, "_cc"))
        c1, h1, s1 = cb.render_raw(batch, 0)
        c2, h2, s2 = cb.render_raw(batch, 0)
        check("render_raw: cache hit returns identical arrays",
              (c1 == c2).all() and (h1 == h2).all() and (s1 == s2).all())
        src_seg = batch["src_seg"][0, 0].numpy()
        check("render_raw returns the TARGET-view seg, not the source's",
              s1.shape == (H, W) and (s1 != src_seg).mean() > 0.05,
              f"{(s1 != src_seg).mean():.3f} of pixels differ from the source seg")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_refinement_unet():
    print("RefinementUNet")
    net = p.RefinementUNet(cfg)
    check("delta embedding takes DELTA_DIM values",
          net.delta_embed[0].in_features == p.DELTA_DIM)


# ─────────────────────────────────────────────────────────────────────────────
#  Large moves: camera paths, move profiles, growing the scene
# ─────────────────────────────────────────────────────────────────────────────
def _bearing(move, pt):
    """Image column of a source-frame point, seen from `move`."""
    q = move.to_target(np.asarray(pt, np.float32)[None])[0]
    return CX + F * q[0] / q[2]


def _close(a, b, tol=1e-4):
    return all(abs(getattr(a, k) - getattr(b, k)) < tol
               for k in ("pitch_down_deg", "yaw_right_deg", "tx", "ty", "tz"))


def test_move_paths():
    print("CameraMove paths (splitting a 40-60 deg move into small steps)")
    moves = {
        "inplace 55":  p.CameraMove.from_pitch_yaw_height(12.0, 55.0, 2.0, "inplace"),
        "orbit -60":   p.CameraMove.orbit_about(-60.0, 2.0, 12.0, 8.0, 1.5),
        "orbit +45":   p.CameraMove.orbit_about(45.0, -3.0, 18.0, 0.0, 0.0),
        "lateral":     p.CameraMove(5.0, 6.0, 3.5, -1.0, 0.2, "lateral"),
        "translation": p.CameraMove(0.0, 0.0, 2.0, -1.0, 4.0, "lateral"),
    }
    for name, m in moves.items():
        check(f"{name}: s=0 is the source camera", _close(m.interpolate(0.0), p.CameraMove()))
        check(f"{name}: s=1 is exactly the move", _close(m.interpolate(1.0), m))
        path = m.path(20.0, 4.0)
        check(f"{name}: path ends exactly at the move", _close(path[-1], m))
        ok = True
        prev = p.CameraMove()
        for q in path:
            d_ang = math.hypot(q.pitch_down_deg - prev.pitch_down_deg,
                               q.yaw_right_deg - prev.yaw_right_deg)
            d_pos = math.dist((q.tx, q.ty, q.tz), (prev.tx, prev.ty, prev.tz))
            ok &= d_ang <= 20.0 + 1e-6
            ok &= d_pos <= 4.0 + 1e-6 or q.move_type != "lateral"
            prev = q
        check(f"{name}: every step within 20 deg", ok, f"{len(path)} steps")

    m = moves["inplace 55"]
    check("in-place turn stays on the spot horizontally at every step",
          all(abs(q.tx) < 1e-6 and abs(q.tz) < 1e-6 for q in m.path(10.0)))

    # The orbit arc must keep the pivot at the SAME image column at every
    # step. A straight chord between the endpoints must not -- otherwise this
    # test could not tell the two apart.
    pivot = (-3.0, 0.0, 18.0)
    m = moves["orbit +45"]
    u0 = _bearing(p.CameraMove(), pivot)
    drift = max(abs(_bearing(m.interpolate(k / 8), pivot) - u0) for k in range(9))
    check("orbit: pivot keeps its image column along the whole arc", drift < 0.05,
          f"max drift {drift:.4f} px")
    # s = 0.25, not 0.5: at the midpoint the chord point lies on the line from
    # the pivot through the arc midpoint, so its bearing is right by symmetry.
    chord = p.CameraMove(0.0, 45.0 * 0.25, m.tx * 0.25, 0.0, m.tz * 0.25, "orbit")
    chord_drift = abs(_bearing(chord, pivot) - u0)
    check("...while a straight-line chord would drift it (test is sensitive)",
          chord_drift > 1.0, f"chord drift {chord_drift:.1f} px vs arc {drift:.4f} px")

    check("steps_for: 60 deg / 20 = 3", moves["orbit -60"].steps_for(25.0, 0) == 3
          and p.CameraMove.from_pitch_yaw_height(0, 60.0).steps_for(20.0) == 3)
    check("steps_for: 61 deg / 20 = 4",
          p.CameraMove.from_pitch_yaw_height(0, 61.0).steps_for(20.0) == 4)
    check("steps_for: small move = 1, disabled = 1",
          p.CameraMove.from_pitch_yaw_height(5, 10.0).steps_for(20.0) == 1
          and moves["orbit -60"].steps_for(0.0) == 1)
    check("steps_for: 10 m shift / 4 m = 3", moves["translation"].steps_for(20.0, 4.0) == 2
          and p.CameraMove(0, 0, 10.0, 0, 0).steps_for(20.0, 4.0) == 3)


def test_move_profiles():
    print("collector move profiles (the real _sample_move, with a fake carla)")
    std = p.Config()
    before = dict(vars(std))
    p.apply_move_profile(std, "standard")
    after = dict(vars(std))
    after.pop("move_profile")
    before.pop("move_profile")
    check("standard profile leaves every range untouched", before == after)
    try:
        p.apply_move_profile(p.Config(), "huge")
        check("unknown profile is refused", False)
    except ValueError:
        check("unknown profile is refused", True)

    class Loc:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = x, y, z

    class Rot:
        def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
            self.pitch, self.yaw, self.roll = pitch, yaw, roll

    class Tf:
        def __init__(self, location, rotation):
            self.location, self.rotation = location, rotation

    fake_carla = types.SimpleNamespace(Location=Loc, Rotation=Rot, Transform=Tf)
    base = Tf(Loc(10.0, 5.0, 3.0), Rot(0.0, 30.0, 0.0))
    near_pivot = Loc(10.0 + 12.0 * math.cos(math.radians(30)),
                     5.0 + 12.0 * math.sin(math.radians(30)), 0.0)   # 12 m ahead

    def draw(profile, n=600, pivot=near_pivot):
        c = p.apply_move_profile(p.Config(), profile)
        me = types.SimpleNamespace(cfg=c, carla=fake_carla)
        import random as _r
        _r.seed(0)
        return [p.CARLACollector._sample_move(me, base, pivot)[0] for _ in range(n)]

    big = draw("large")
    inp = [abs(m.yaw_right_deg) for m in big if m.move_type == "inplace"]
    orb = [abs(m.yaw_right_deg) for m in big if m.move_type == "orbit"]
    check("large: in-place turns are 40-60 deg", inp and min(inp) >= 40 and max(inp) <= 60,
          f"n={len(inp)} range {min(inp):.1f}-{max(inp):.1f}")
    jit = p.Config().move_yaw_jitter_deg
    check("large: orbits are 40-60 deg (+ heading jitter)",
          orb and min(orb) >= 40 - jit and max(orb) <= 60 + jit,
          f"n={len(orb)} range {min(orb):.1f}-{max(orb):.1f}")
    check("large: no lateral slides", all(m.move_type != "lateral" for m in big))
    far = draw("large", n=200, pivot=Loc(200.0, 200.0, 0.0))
    check("large: too-far actor falls back to a large in-place turn",
          all(m.move_type == "inplace" and abs(m.yaw_right_deg) >= 40 for m in far))
    # each drawn move must reproduce the collector's own target position
    # The targeted actor is 12 m dead ahead of the source camera, i.e. at
    # (0, *, 12) in the source frame. Its HORIZONTAL bearing from each orbit
    # target (pitch dropped, since pitch rotates about x and mixes y into z)
    # must be within the heading jitter -- a sign slip between the
    # collector's CARLA maths and CameraMove would put it near 2*theta.
    worst = 0.0
    n_orb = 0
    for m in big:
        if m.move_type != "orbit":
            continue
        n_orb += 1
        level = p.CameraMove(0.0, m.yaw_right_deg, m.tx, m.ty, m.tz)
        q = level.to_target(np.array([[0.0, 0.0, 12.0]], np.float32))[0]
        worst = max(worst, abs(math.degrees(math.atan2(q[0], q[2]))))
    check("large orbits keep the targeted actor at its bearing (+- jitter)",
          n_orb > 0 and worst <= jit + 1e-3, f"worst bearing {worst:.2f} deg over {n_orb}")

    std_moves = draw("standard")
    s_inp = [abs(m.yaw_right_deg) for m in std_moves if m.move_type == "inplace"]
    s_orb = [abs(m.yaw_right_deg) for m in std_moves if m.move_type == "orbit"]
    check("standard: in-place turns stay within 25 deg", max(s_inp) <= 25.0)
    check("standard: orbits stay within 40 deg (+ jitter)", max(s_orb) <= 40.0 + jit)
    check("standard: lateral slides still drawn",
          any(m.move_type == "lateral" for m in std_moves))


def test_grow_scene():
    print("growing the scene: ground plane, hole depth, lift and re-render")
    rng = np.random.default_rng(5)
    img, parsed, _person = synthetic_street(rng)
    pipe = p.Pipeline2(None, cfg)
    scene = pipe.build_scene(parsed, img)
    bg = scene["background"]

    g = p.fit_ground_plane(bg)
    check("ground plane found", g is not None)
    check("ground plane is 3 m below the camera and level",
          g is not None and abs(g[2] - 3.0) < 0.05 and abs(g[0]) < 0.01 and abs(g[1]) < 0.01,
          "" if g is None else f"a={g[0]:.4f} b={g[1]:.4f} c={g[2]:.3f}")
    check("no ground -> None, not a bad plane",
          p.fit_ground_plane({"point_cloud": bg["point_cloud"][:50],
                              "labels": np.full(50, 5)}) is None)

    move = p.CameraMove.from_pitch_yaw_height(0.0, 40.0, 0.0, "inplace")
    coarse, hole, sky, seg, depth = pipe.renderer.render(
        scene["persons"], scene["vehicles"], bg, scene["graph"], move=move,
        return_sky_mask=True, return_seg=True, return_depth=True)
    fill = hole.astype(bool) & ~sky.astype(bool)
    check("a 40 deg turn opens a large non-sky hole", fill.mean() > 0.15,
          f"{100 * fill.mean():.1f}% of the frame")
    full, on_ground = p.complete_hole_depth(depth, fill, move, cfg, g)
    check("known pixels keep their rendered depth",
          np.array_equal(full[~fill], depth[~fill]))
    check("every hole pixel below the horizon gets a depth",
          (full[fill & (np.arange(H)[:, None] > CY + 2)] > 0).all())
    # In this synthetic street ground inverse-depth is constant along each
    # image row, so row-wise inpainting alone would already get the ground
    # right and could mask a broken ray/plane intersection. Isolate the plane:
    # a depth map where ONLY a wall at 25 m is known. Inpainting then says
    # "25 m" everywhere below it, and the plane has to win wherever the
    # ground is nearer. The reference is derived independently of the code's
    # ray casting: a LEVEL camera at height h above flat ground sees
    # Z = h f / (v - cy) at every column and every yaw.
    lifted_cam = p.CameraMove.from_pitch_yaw_height(0.0, 40.0, 1.5, "inplace")
    rows = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    wall_only = np.where(rows < CY - 5, 25.0, 0.0).astype(np.float32)
    below = rows > CY + 2
    full2, on_g2 = p.complete_hole_depth(wall_only, below, lifted_cam, cfg, g)
    truth = 4.5 * F / np.maximum(rows - CY, 1e-3)          # 3 m + 1.5 m lift
    ground_wins = below & (truth < 24.0)
    rel = np.abs(full2[ground_wins] - truth[ground_wins]) / truth[ground_wins]
    check("ray/plane depth matches the analytic ground (lifted, turned camera)",
          ground_wins.sum() > 10000 and float(rel.max()) < 0.002,
          f"{int(ground_wins.sum())} px, max rel err {float(rel.max()):.5f}")
    check("...and is flagged as ground", bool(on_g2[ground_wins].all()))
    wall_wins = below & (truth > 26.0)
    check("where the wall is nearer than the ground, the wall depth stays",
          bool(np.allclose(full2[wall_wins], 25.0, rtol=0.02)) and not on_g2[wall_wins].any())

    gen = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)     # a fake generation
    labels = np.where(on_ground, p.LIFTED_GROUND_LABEL, p.LIFTED_STRUCTURE_LABEL)
    grown = p.lift_view_into_background(bg, gen, full, fill, labels, move, cfg)
    n_new = len(grown["point_cloud"]) - len(bg["point_cloud"])
    check("lifted one point per filled pixel with a depth",
          n_new == int((fill & (full > 0)).sum()))
    check("original background is not mutated",
          len(bg["point_cloud"]) == len(scene["background"]["point_cloud"])
          and len(grown["labels"]) == len(grown["point_cloud"])
          and len(grown["instance_ids"]) == len(grown["point_cloud"]))
    c2, h2, s2 = pipe.renderer.render(scene["persons"], scene["vehicles"], grown,
                                      scene["graph"], move=move, return_sky_mask=True)
    lifted = fill & (full > 0)
    back = (c2 == gen).all(-1)[lifted].mean()
    check("re-rendering at the same camera puts the generation back", back > 0.97,
          f"{back:.4f} of lifted pixels exact")
    check("...and those pixels are no longer holes", not h2[lifted].any())

    far = p.CameraMove.from_pitch_yaw_height(0.0, 60.0, 0.0, "inplace")
    _c, h_orig = pipe.renderer.render(scene["persons"], scene["vehicles"], bg,
                                      scene["graph"], move=far)
    _c, h_grown = pipe.renderer.render(scene["persons"], scene["vehicles"], grown,
                                       scene["graph"], move=far)
    check("the next step (60 deg) sees fewer holes than a one-shot 60 deg",
          h_grown.mean() < h_orig.mean() - 0.1,
          f"{100 * h_orig.mean():.1f}% -> {100 * h_grown.mean():.1f}%")


def test_parse_is_deterministic():
    """Parsing the same photo twice must build the same scene graph. Vehicle
    proxies took +-10% random dims from the GLOBAL np.random and the ground
    plane an unseeded RANSAC, so two evaluation runs (one per backend) built
    different vehicles, and pipeline2_provenance.compare could not pair
    actors across them."""
    print("scene parsing is deterministic (vehicle proxies, ground plane)")
    rng = np.random.default_rng(9)
    img, parsed, _person = synthetic_street(rng)
    car = np.zeros((H, W), dtype=bool)
    car[300:360, 330:450] = True                      # a car-sized blob at 11 m
    parsed["label_map"][car] = 2
    parsed["depth_map"][car] = 11.0
    parsed["instance_map"][car] = 21
    runs = []
    for seed in (1, 987654):
        np.random.seed(seed)                          # disturb the global state
        sc = p.Pipeline2(None, cfg).build_scene(parsed, img)
        runs.append(sc)
    v0 = [np.asarray(v["vertices"]) for v in runs[0]["vehicles"]]
    v1 = [np.asarray(v["vertices"]) for v in runs[1]["vehicles"]]
    check("the synthetic car becomes a vehicle proxy", len(v0) == 1, f"{len(v0)} built")
    check("identical vehicle geometry across parses",
          len(v0) == len(v1) and all(np.array_equal(a, b) for a, b in zip(v0, v1)))
    mv = p.CameraMove.from_pitch_yaw_height(5.0, 20.0, 1.0)
    maps = [p.CoarseRenderer(cfg).render(sc["persons"], sc["vehicles"], sc["background"],
                                         sc["graph"], move=mv, return_instance_map=True)[2]
            for sc in runs]
    check("identical rendered instance maps across parses", np.array_equal(*maps))


def test_lean_cache():
    """lean="cache" (Sol's --lean_data): placeholders collate, a warm cache
    serves exactly what a full load would, and a cold one fails LOUDLY."""
    print("CARLADataset(lean='cache'): cache-only loading")
    from torch.utils.data import default_collate
    rng = np.random.default_rng(11)
    root = tempfile.mkdtemp(prefix="scenelift_lean_")
    try:
        intr = {"fx": F, "fy": F, "cx": CX, "cy": CY}
        depth = np.full((H, W), 12.0, np.float32)
        mv = p.CameraMove(4.0, 15.0, 0.5, -1.0, 0.5, "orbit")
        cam = {"format": 2, "move": mv.as_dict(),
               "sensor_fov": {"rgb": 70.0, "depth": 70.0, "seg": 70.0, "instance": 70.0},
               "intrinsics": intr}
        write_sample(os.path.join(root, "Town01_000000"), cam, ray_pattern(70.0), depth, rng)
        full = p.CARLADataset(root, cfg, split="train")
        lean = p.CARLADataset(root, cfg, split="train", lean="cache")
        a, b = full[0], lean[0]
        mid = p.CARLADataset(root, cfg, split="train", lean=True)[0]
        check("lean='cache' has lean=True's keys, placeholders included",
              set(b) == set(mid) and b["src_depth"].shape == mid["src_depth"].shape
              and b["src_seg"].dtype == mid["src_seg"].dtype)
        check("...marks its source maps as placeholders",
              a["src_maps_loaded"] is True and b["src_maps_loaded"] is False)
        check("...but src_rgb, tgt_rgb and the move are real",
              torch.equal(a["src_rgb"], b["src_rgb"]) and torch.equal(a["tgt_rgb"], b["tgt_rgb"])
              and torch.equal(a["delta"], b["delta"]))
        try:
            p.CARLADataset(root, cfg, split="train", lean="yes")
            check("an unknown lean value is refused", False)
        except ValueError:
            check("an unknown lean value is refused", True)

        cache = os.path.join(root, "_cache")
        cb = p.CoarseBatchBuilder(cfg, p.Pipeline2(None, cfg), root, cache_dir=cache,
                                  use_cache=True)
        try:
            cb.render_raw(default_collate([b]), 0)
            check("cold cache + lean='cache' raises instead of rendering zeros", False)
        except RuntimeError as e:
            check("cold cache + lean='cache' raises instead of rendering zeros",
                  "lean" in str(e))
        warm = cb.render_raw(default_collate([a]), 0)         # full load warms it
        hit = cb.render_raw(default_collate([b]), 0)          # lean now hits
        check("warm cache: lean='cache' gets exactly the full-load render",
              all(np.array_equal(x, y) for x, y in zip(warm, hit)))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_blocked_camera_and_quarantine():
    """The collector's near-geometry rule (both views) and check_geometry's
    quarantine step."""
    print("\n== blocked-camera rule + quarantine ==")
    cfg = p.Config()
    H = W = 64
    far = np.full((H, W), 20.0, np.float32)
    check("open view is not blocked", not p.camera_blocked(far, cfg))
    road = far.copy()
    road[-1:, :] = 1.8                                    # 1.6% of the view: road below
    check("a sliver of road within 2 m is not blocked", not p.camera_blocked(road, cfg))
    sign = far.copy()
    sign[:, :W // 3] = 1.1                                # a sign ~1 m away, 1/3 of the view
    check("a sign 1 m away over 1/3 of the view is blocked (0.75 m rule alone missed it)",
          p.camera_blocked(sign, cfg)
          and float((sign < cfg.near_depth_m).mean()) <= cfg.max_target_near_frac)
    inside = far.copy()
    inside[: H // 4, :] = 0.4                             # inside a vehicle
    check("a camera inside something is blocked", p.camera_blocked(inside, cfg))
    bonnet = far.copy()
    bonnet[-H // 6:, :] = 1.5                             # a car bonnet across the bottom
    check("a car bonnet across the bottom sixth is not blocked",
          not p.camera_blocked(bonnet, cfg))

    import check_geometry as cg
    root = tempfile.mkdtemp(prefix="quarantine_test_")
    try:
        for i in range(6):                                # 000000-000004 finished,
            d = os.path.join(root, f"Town05_{i:06d}")     # 000005 a crashed write
            os.makedirs(d)
            if i < 5:
                open(os.path.join(d, "actors.json"), "w").close()
        lst = os.path.join(root, "list.tsv")
        with open(lst, "w") as f:
            f.write("sample\tcause\n# comment\nTown05_000001\tsrc_blocked\n"
                    "Town05_000002\ttgt_near\nTown05_404404\tother\n")
        n1 = cg.quarantine(Path(root), Path(lst))
        n2 = cg.quarantine(Path(root), Path(lst))
        q = os.path.join(root, "_quarantine")
        check("quarantine moves the listed samples and skips unknown names",
              n1 == 2 and sorted(os.listdir(q)) == ["QUARANTINE_LOG.tsv", "Town05_000001",
                                                    "Town05_000002"])
        check("quarantine is idempotent", n2 == 0)
        check("the loader no longer sees quarantined samples",
              [d for d in sorted(os.listdir(root)) if not d.startswith("_")
               and os.path.isdir(os.path.join(root, d))]
              == ["Town05_000000", "Town05_000003", "Town05_000004", "Town05_000005"])
        with open(os.path.join(q, "QUARANTINE_LOG.tsv")) as f:
            log_lines = f.read().splitlines()
        check("every move is logged with its cause",
              len(log_lines) == 2 and "src_blocked" in log_lines[0])
        # The collector used to name the next sample by the finished COUNT
        # (3 here -> Town05_000003, overwriting a finished sample).
        taken, finished = p.reserved_sample_ids(Path(root), "Town05")
        free = next(i for i in range(100) if i not in taken)
        check("after a quarantine the collector resumes at a free id, not the count",
              finished == 3 and taken == {0, 1, 2, 3, 4} and free == 5,
              f"finished {finished}, taken {sorted(taken)}, next {free}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def flat_street(cfg, height_m, pitch_down_deg, size=256):
    """Planar depth of a level road seen from height_m (camera pitched down),
    with a facade 25 m away above the horizon. -> (depth, labels)."""
    f = (size / 2.0) / math.tan(math.radians(cfg.fov_deg / 2.0))
    th = math.radians(pitch_down_deg)
    v = (np.arange(size, dtype=np.float64)[:, None] - size / 2.0) / f
    denom = np.repeat(v * math.cos(th) + math.sin(th), size, axis=1)
    ground = denom > 1e-6
    depth = np.full((size, size), 25.0)
    depth[ground] = height_m / denom[ground]
    ground &= depth < 25.0
    depth[~ground] = 25.0
    labels = np.where(ground, 3, 5).astype(np.int32)
    return depth.astype(np.float32), labels


def test_camera_height_calibration():
    """Config.real_camera_height_m: predicted real-photo depth rescaled so the
    fitted ground lies at the given height; CARLA GT depth never touched."""
    print("\n== camera-height calibration (real photos) ==")
    cfg = p.Config()
    parser = p.SceneParser(cfg)
    for pitch in (0.0, 8.0):
        true_depth, labels = flat_street(cfg, 1.5, pitch)
        pred = true_depth * 1.4                          # the model's scale error
        out, info = parser.scale_to_camera_height(pred, labels, 1.5)
        err = float(np.median(np.abs(out / true_depth - 1.0)))
        check(f"a 1.4x-too-far depth map is rescaled to a 1.5 m camera (pitch {pitch:g} deg)",
              err < 0.01 and abs(info["depth_scale"] - 1 / 1.4) < 0.01
              and abs(info["camera_height_est_m"] - 2.1) < 0.03,
              f"median |ratio-1| {err:.4f}, scale {info['depth_scale']}, "
              f"height est {info['camera_height_est_m']}")
    facade = np.full((256, 256), 30.0, np.float32)
    out, info = parser.scale_to_camera_height(facade, np.full((256, 256), 5, np.int32), 1.5)
    check("no ground in view: depth left unscaled", np.array_equal(out, facade)
          and info["depth_scale"] == 1.0 and info["camera_height_est_m"] is None)

    # Through parse(), with the estimators stubbed out.
    true_depth, labels = flat_street(cfg, 1.5, 5.0)
    pred = true_depth * 1.4
    img = np.zeros((256, 256, 3), np.uint8)
    parser.estimate_depth = lambda image: pred.copy()
    parser.segment = lambda image: (labels.copy(), np.zeros_like(labels))
    off = parser.parse(img)
    check("off by default: parse() keeps the model's scale",
          np.array_equal(off["depth_map"], pred) and off["depth_scale"] == 1.0)
    cfg.real_camera_height_m = 1.5
    on = parser.parse(img)
    check("real_camera_height_m=1.5: parse() returns depth at the photo's scale",
          float(np.median(np.abs(on["depth_map"] / true_depth - 1.0))) < 0.01
          and abs(on["depth_scale"] - 1 / 1.4) < 0.01)
    gt = parser.parse(img, gt_depth=true_depth * 3.0, gt_seg=labels, gt_seg_is_simple=True)
    check("ground-truth depth is never rescaled",
          np.array_equal(gt["depth_map"], true_depth * 3.0) and gt["depth_scale"] == 1.0)


def test_depth_ruler_and_global():
    """Config.real_depth_ruler_m / real_depth_global_scale (2026-10-31): people
    as rulers, one global factor, and calibrate_depth's order and fallbacks."""
    print("\n== depth calibration without a known camera height: ruler, global factor ==")
    cfg = p.Config()
    n, f, cam_h = cfg.image_w, cfg.focal_length, 3.0
    true_depth, labels = flat_street(cfg, cam_h, 0.0, size=n)
    inst = np.zeros_like(labels)

    def stand(iid, z, xc, height=1.75, width=0.5, at_edge=False):
        """A person `height` m tall at depth z, feet on the road; returns the
        height ruler_heights should measure at the true scale."""
        feet = int(round(n / 2 + f * cam_h / z))           # the road's row at depth z
        y0 = int(round(feet - f * height / z))
        x0 = 0 if at_edge else int(round(xc - f * width / z / 2))
        x1 = int(round(xc + f * width / z / 2))
        labels[y0:feet, x0:x1], inst[y0:feet, x0:x1], true_depth[y0:feet, x0:x1] = 1, iid, z
        return (feet - 1 - y0) * z / f, feet, x0, x1

    meas = [stand(1, 8.0, 150)[0], stand(2, 12.0, 260)[0], stand(3, 16.0, 380)[0]]
    _h, feet, x0, x1 = stand(4, 10.0, 440)                 # legs behind a car
    labels[feet:feet + 3, x0:x1] = 2
    stand(5, 9.0, 0, at_edge=True)                         # cut by the frame
    stand(6, 14.0, 330, height=0.6, width=1.2)             # a fragment, wider than tall
    stand(7, 22.0, 60, height=0.3, width=0.2)              # under RULER_MIN_PX
    pred = true_depth * 1.4                                # the model's scale error
    hs = p.ruler_heights(pred, labels, inst, f)
    check("ruler_heights measures the three standing people, not the hidden-legs, "
          "frame-cut, fragment or tiny ones",
          len(hs) == 3 and abs(np.median(hs) / np.median(meas) - 1.4) < 1e-6,
          f"{len(hs)} people, median {np.median(hs) if hs else 0:.3f} vs {1.4 * np.median(meas):.3f}")

    parser = p.SceneParser(cfg)
    cfg.real_depth_ruler_m = float(np.median(meas))
    out, info = parser.calibrate_depth(pred, labels, inst)
    err = float(np.median(np.abs(out / true_depth - 1.0)))
    check("real_depth_ruler_m: the median person is made that tall -> depth at the true scale",
          err < 1e-4 and info["depth_calibration"] == "ruler" and info["ruler_people"] == 3
          and abs(info["depth_scale"] - 1 / 1.4) < 1e-3, f"{err:.5f} {info}")

    nobody = np.where(labels == 1, 3, labels)
    out, info = parser.calibrate_depth(pred, nobody, inst)
    check("...nobody to measure and no global factor: depth left as it is",
          out is pred and info["depth_calibration"] == "none" and info["ruler_people"] == 0)
    cfg.real_depth_global_scale = 1.4
    out, info = parser.calibrate_depth(pred, nobody, inst)
    check("...nobody to measure: falls through to real_depth_global_scale (depth / 1.4)",
          np.allclose(out, np.clip(pred / 1.4, 0.1, 100.0)) and info["depth_calibration"] == "global"
          and abs(info["depth_scale"] - 1 / 1.4) < 1e-3, str(info))

    cfg.real_camera_height_m = cam_h
    out, info = parser.calibrate_depth(pred, labels, inst)
    check("a camera height, when the ground fits, wins over the ruler and the global factor",
          info["depth_calibration"] == "height"
          and float(np.median(np.abs(out / true_depth - 1.0))) < 0.01, str(info))
    facade = np.full((n, n), 30.0, np.float32)
    walls = np.full((n, n), 5, np.int32)
    out, info = parser.calibrate_depth(facade, walls, np.zeros_like(walls))
    check("...no ground and nobody to measure: on to the global factor",
          info["depth_calibration"] == "global" and np.allclose(out, facade / 1.4), str(info))

    cfg.real_camera_height_m = None
    cfg.real_depth_global_scale = None
    parser.estimate_depth = lambda image: pred.copy()
    parser.segment = lambda image: (labels.copy(), inst.copy())
    on = parser.parse(np.zeros((n, n, 3), np.uint8))
    check("parse(): predicted depth goes through calibrate_depth (the ruler here)",
          float(np.median(np.abs(on["depth_map"] / true_depth - 1.0))) < 1e-4
          and on["depth_calibration"] == "ruler", str({k: on[k] for k in ("depth_scale",
                                                                          "depth_calibration")}))
    gt = parser.parse(np.zeros((n, n, 3), np.uint8), gt_depth=pred, gt_seg=labels,
                      gt_seg_is_simple=True, gt_instance=inst)
    check("...and ground-truth depth never does", np.array_equal(gt["depth_map"], pred)
          and gt["depth_scale"] == 1.0)


def test_depth_edges():
    """Config.real_depth_edge_tau (2026-11-01): depth_edges finds the ramp a
    predicted depth map puts across an occlusion edge, and no plane; the lift
    leaves those pixels out, so a move opens a hole there instead of a smear;
    actors take their depth off them; ground-truth depth is never filtered."""
    print("\n== depth edges: the smear a smooth depth map makes, and the filter ==")
    import scipy.ndimage as ndi
    cfg = p.Config()
    n, f = cfg.image_w, cfg.focal_length
    for cam_h in (2.3, 5.0):
        d, _lab = flat_street(cfg, cam_h, 0.0, size=n)
        e = p.depth_edges(d, 0.005)
        check(f"a street seen from {cam_h:g} m has no depth edge, even at tau 0.005",
              not e.any(), f"{e.mean():.4f}")

    d, lab = flat_street(cfg, 3.0, 0.0, size=n)
    inst = np.zeros_like(lab)
    feet = int(round(n / 2 + f * 3.0 / 10.0))              # a person 10 m away, on the road
    y0, x0 = int(round(feet - f * 1.8 / 10.0)), 200
    x1 = x0 + int(round(f * 0.6 / 10.0))
    d[y0:feet, x0:x1], lab[y0:feet, x0:x1], inst[y0:feet, x0:x1] = 10.0, 1, 7
    pred = (1.0 / ndi.gaussian_filter(1.0 / d, 1.5)).astype(np.float32)   # the model's smooth edge
    e = p.depth_edges(pred, 0.01)
    person = inst > 0
    band = ndi.binary_dilation(person, iterations=5) & ~ndi.binary_erosion(person, iterations=5)
    ring = ndi.binary_dilation(person) & ~ndi.binary_erosion(person)
    check("round a person 10 m in front of a wall 25 m away, the edges are the ramp at the rim "
          "and nothing else", e.any() and not (e & ~band).any() and e[ring].mean() > 0.7,
          f"{int(e.sum())} px, {e[ring].mean():.2f} of the rim")

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (n, n, 3)).astype(np.uint8)
    parts = p.Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    move = p.CameraMove(tx=2.0, move_type="lateral")

    def holes(depth, edges=None):
        parsed = {"depth_map": depth, "label_map": lab, "instance_map": inst,
                  "confidence": np.ones_like(depth)}
        if edges is not None:
            parsed["depth_edges"] = edges
        people = [parts.person_mod.build_3d_proxy(q)
                  for q in parts.person_mod.extract_instances(parsed, img)]
        return parts.renderer.render(people, [], parts.bg_mod.build(parsed, img), None,
                                     move=move)[1]
    hg = holes(d)
    smear = lambda h: int(((h == 0) & (hg > 0)).sum())
    s_raw, s_cut = smear(holes(pred)), smear(holes(pred, e))
    check("a 2 m lateral move: the smooth edge smears over the hole the true edge opens; "
          "left out of the lift, it does not", s_raw > 200 and s_cut < s_raw / 10,
          f"{s_raw} -> {s_cut} px")

    lift, _sky = p.BackgroundModule.lift_mask({"label_map": lab, "depth_edges": e}, True)
    check("BackgroundModule.lift_mask leaves the edges out, and only them",
          not (lift & e).any() and np.array_equal(lift | e, lab != 7))

    m = np.zeros((1, 10), bool)
    m[0, :] = True
    dm = np.array([[10.0] * 4 + [15.0] * 6], np.float32)
    rim = np.array([[False] * 4 + [True] * 6])
    check("actor_depth: the median off the edges when a quarter of the mask is left, else of "
          "the whole mask",
          p.actor_depth(dm, m) == 15.0 and p.actor_depth(dm, m, rim) == 10.0
          and p.actor_depth(dm, m, np.ones_like(m)) == 15.0)

    parser = p.SceneParser(cfg)
    parser.estimate_depth = lambda image: pred.copy()
    parser.segment = lambda image: (lab.copy(), inst.copy())
    off = parser.parse(img)
    cfg.real_depth_edge_tau = 0.01
    on = parser.parse(img)
    gt = parser.parse(img, gt_depth=pred, gt_seg=lab, gt_seg_is_simple=True, gt_instance=inst)
    check("parse(): depth_edges only with real_depth_edge_tau, only for predicted depth",
          "depth_edges" not in off and np.array_equal(on["depth_edges"], e)
          and "depth_edges" not in gt)


def _crossfit_folder(root: Path, folds: dict) -> Path:
    """A finished cross-fit folder as finetune_depth.py leaves it, records only:
    {fold: training towns}."""
    for k, (fold, towns) in enumerate(folds.items()):
        (root / fold).mkdir(parents=True, exist_ok=True)
        (root / fold / p.CROSSFIT_RECORD).write_text(json.dumps({
            "fold": fold, "train_towns": list(towns), "base_model": p.Config().depth_model_id,
            "weights_sha256": f"{k + 1:x}" * 64}))
    return root


def test_crossfit_depth():
    """Config.depth_crossfit_dir (2026-11-10, plan Week 2 C (d)): a frame takes
    its depth from the fine-tune that never saw its town; parse() predicts with
    the checkpoint it is given and leaves Config.depth_model_id's alone."""
    print("\n== cross-fitted depth: each frame from the fold that never saw its town ==")
    root = Path(tempfile.mkdtemp(prefix="crossfit_test_"))
    try:
        xf = _crossfit_folder(root / "depth_ft", {
            "holdout_Town01": ["Town03", "Town04"], "holdout_Town03": ["Town01", "Town04"],
            "holdout_Town04": ["Town01", "Town03"], "all": ["Town01", "Town03", "Town04"]})
        pick = lambda town: Path(p.crossfit_depth_model(str(xf), town)).name
        check("a training town's frames: the fold that held that town out",
              [pick(t) for t in ("Town01", "Town03", "Town04")]
              == ["holdout_Town01", "holdout_Town03", "holdout_Town04"])
        check("val, test and a fresh town: all/", {pick(t) for t in ("Town02", "Town05", "Town07")}
              == {"all"})
        rec = xf / "holdout_Town03" / p.CROSSFIT_RECORD
        rec.rename(rec.with_suffix(".pending"))
        try:
            pick("Town03")
            refused = False
        except ValueError:
            refused = True
        check("an unfinished fold (no finetune.json yet) is refused for its town, not replaced "
              "by all/, which trained on it", refused)
        rec.with_suffix(".pending").rename(rec)
        sig = p.crossfit_signature(str(xf))
        check("the signature: the base model and each finished fold's weights, by name",
              sig["base"] == p.Config().depth_model_id and len(sig["folds"]) == 4
              and sig["folds"]["all"] == "4" * 12, sig)
        (xf / "all" / p.CROSSFIT_RECORD).unlink()
        try:
            p.crossfit_signature(str(xf))
            no_all = False
        except FileNotFoundError:
            no_all = True
        check("a folder without a finished all/ is refused", no_all)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    sp = p.SceneParser(p.Config())
    sp._depth_model = lambda img: {"predicted_depth": torch.full((1, 40, 50), 7.5)}
    sp._depth_models["ft/holdout_Town01"] = lambda img: {"predicted_depth": torch.full((1, 40, 50), 3.0)}
    img = np.zeros((30, 12, 3), np.uint8)
    seg = np.full((30, 12), 3, np.int32)
    own = sp.parse(img, gt_seg=seg, gt_seg_is_simple=True, calibrate=False)
    ft = sp.parse(img, gt_seg=seg, gt_seg_is_simple=True, calibrate=False,
                  depth_model="ft/holdout_Town01")
    check("parse(depth_model=...) predicts with that checkpoint; without it, with "
          "Config.depth_model_id's", np.allclose(ft["depth_map"], 3.0)
          and np.allclose(own["depth_map"], 7.5))
    check("...and naming Config.depth_model_id itself is the default model",
          np.allclose(sp.estimate_depth(img, p.Config().depth_model_id), 7.5))

    # 2026-11-16: the segmenter, cross-fitted the same way (finetune_seg.py).
    root = Path(tempfile.mkdtemp(prefix="crossfit_seg_test_"))
    try:
        sxf = _crossfit_folder(root / "seg_ft", {
            "holdout_Town01": ["Town03", "Town04"], "holdout_Town03": ["Town01", "Town04"],
            "holdout_Town04": ["Town01", "Town03"], "all": ["Town01", "Town03", "Town04"]})
        cfg2 = p.Config()
        base_tag = p.geometry_tag(cfg2)
        cfg2.seg_crossfit_dir = str(sxf)
        check("seg_model_for: a training town's frame gets its holdout fold, a val frame all/",
              Path(p.seg_model_for(cfg2, "Town03_000007")).name == "holdout_Town03"
              and Path(p.seg_model_for(cfg2, "Town02_000001")).name == "all")
        tag2 = p.geometry_tag(cfg2)
        check("geometry_tag names the segmenter folds (a new estimator cache); without them "
              "the tag is as before", "seg_crossfit" in tag2 and "seg_crossfit" not in base_tag
              and {k: v for k, v in tag2.items() if k != "seg_crossfit"} == base_tag)
        try:
            p.enable_estimated_geometry(p.Config(), "gt", seg_crossfit=str(sxf))
            refused = False
        except SystemExit:
            refused = True
        check("--seg_crossfit with ground-truth geometry is refused", refused)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    calls = []

    def seg_stub(image_np, model_id=None):
        calls.append(model_id)
        return np.full(image_np.shape[:2], 3, np.int32), np.zeros(image_np.shape[:2], np.int32)
    sp.segment = seg_stub
    sp.parse(img, calibrate=False)
    sp.parse(img, calibrate=False, seg_model="ft/holdout_Town01")
    check("parse(seg_model=...) segments with that checkpoint; without it, with "
          "Config.seg_model_id's", calls == [None, "ft/holdout_Town01"], calls)


# ─────────────────────────────────────────────────────────────────────────────
def _estimator_maps():
    """What the estimators could say about a street photo, raw (depth at the
    model's own scale, 1.4x too far): a wall, a road seen from 3 m, a sky strip
    and one person, with the smooth ramp a predicted depth map has at their rim."""
    depth = np.full((H, W), 25.0, np.float32)
    label = np.full((H, W), 5, np.int32)
    label[: H // 8] = 7
    top = H * 3 // 4
    label[top:] = 3
    depth[top:] = np.clip(F * 3.0 / np.maximum(np.arange(top, H) - CY, 1.0), 0.1, 100.0)[:, None]
    inst = np.zeros((H, W), np.int32)
    label[200:330, 240:280], inst[200:330, 240:280], depth[200:330, 240:280] = 1, 5, 10.0
    depth = cv2.GaussianBlur(depth, (0, 0), 3.0) * 1.4
    return {"depth_map": depth.astype(np.float32), "label_map": label, "instance_map": inst,
            "confidence": np.ones((H, W), np.float32), "depth_scale": 1.0,
            "camera_height_est_m": None}


def test_estimated_training():
    """Config.source_geometry = "estimated" (2026-11-11, plan Week 3 C): a
    training batch's source maps are the estimators', read from the estimator
    cache through the code the evaluation reads it with, and the coarse render
    built from them is the one the evaluation's estimated scene renders."""
    print("\n== training on estimated geometry: the cache, the dataset, the render ==")
    import hashlib
    from torch.utils.data import default_collate
    rng = np.random.default_rng(23)
    root = tempfile.mkdtemp(prefix="scenelift_est_")

    def raises(fn, exc):
        try:
            fn()
        except exc as e:
            return str(e) or True
        return False
    try:
        intr = {"fx": F, "fy": F, "cx": CX, "cy": CY}
        mv = p.CameraMove(4.0, 15.0, 1.5, -1.0, 0.5, "orbit")
        cam = {"format": 2, "move": mv.as_dict(),
               "sensor_fov": {"rgb": 70.0, "depth": 70.0, "seg": 70.0, "instance": 70.0},
               "intrinsics": intr}
        for name in ("Town01_000000", "Town01_000001", "Town02_000000"):
            write_sample(os.path.join(root, name), cam, ray_pattern(70.0),
                         np.full((H, W), 12.0, np.float32), rng)
        cache = os.path.join(root, "_estgeo")
        gt_ds = p.CARLADataset(root, cfg, split="train")
        g = gt_ds[0]
        photo = p.photo_from_tensor(g["src_rgb"])
        raw = _estimator_maps()

        # The cache: its folder is named by the RAW estimators' tag, by the
        # formula every cache on Sol was written under.
        base = p.Config()
        base.device = "cpu"
        legacy = hashlib.sha1(json.dumps(
            {"mode": "estimated", "depth_model": base.depth_model_id,
             "seg_model": base.seg_model_id, "fov_deg": float(base.fov_deg),
             "camera_height_m": None, "version": 1}, sort_keys=True).encode()).hexdigest()[:10]
        folder = p.estimator_cache_folder(cache, base)
        cal = p.Config()
        cal.real_depth_global_scale, cal.real_depth_edge_tau = 1.4, 0.01
        check("the cache folder is the raw estimators' hash, as before the move, whatever the "
              "calibration", folder.name == legacy
              and p.estimator_cache_folder(cache, cal) == folder, folder.name)

        check("--geometry estimated refuses a cache that was never filled, and calibration "
              "flags without it",
              raises(lambda: p.enable_estimated_geometry(p.Config(), "estimated", cache),
                     SystemExit)
              and raises(lambda: p.enable_estimated_geometry(p.Config(), "estimated", None),
                         SystemExit)
              and raises(lambda: p.enable_estimated_geometry(p.Config(), "gt", None,
                                                             depth_global_scale=1.4), SystemExit)
              and raises(lambda: p.enable_estimated_geometry(p.Config(), "lidar", cache),
                         SystemExit))

        f = p.write_estimator_cache(folder, "Town01_000000", raw, p.photo_sha1(photo),
                                    p.geometry_tag(p.raw_geometry_cfg(base)))
        back = p.read_estimator_cache(f, p.photo_sha1(photo))
        check("the cache file round-trips, and is refused for another photo",
              all(np.array_equal(back[k], raw[k]) for k in p.EST_KEYS)
              and back["camera_height_est_m"] is None
              and p.read_estimator_cache(f, "0" * 16) is None
              and (folder / "geometry.json").is_file())

        cfg_e = p.Config()
        cfg_e.device = "cpu"
        p.enable_estimated_geometry(cfg_e, "estimated", cache, depth_global_scale=1.4,
                                    depth_edge_tau=0.01)
        cfg_gt = p.Config()
        p.enable_estimated_geometry(cfg_gt, "gt")
        check("the coarse cache is keyed by the geometry: unchanged on ground truth, its own "
              "under each estimated setting",
              cfg_gt.coarse_cache_key() == str(cfg_gt.coarse_cache_version)
              and cfg_e.coarse_cache_key() == f"{cfg_e.coarse_cache_version}g{cfg_e.source_geometry_key}"
              and len(cfg_e.source_geometry_key) == 10
              and cfg_e.coarse_cache_key() == cfg_e.coarse_cache_key(),
              f"{cfg_gt.coarse_cache_key()} / {cfg_e.coarse_cache_key()}")
        other = p.Config()
        other.device = "cpu"
        p.enable_estimated_geometry(other, "estimated", cache, depth_global_scale=1.4)
        key_no_edge = other.coarse_cache_key()
        other.real_depth_global_scale = 1.3
        check("...and the key follows the calibration and the edge filter",
              len({cfg_e.coarse_cache_key(), key_no_edge, other.coarse_cache_key()}) == 3)

        est_ds = p.CARLADataset(root, cfg_e, split="train")
        e = est_ds[0]
        want_depth = np.clip(raw["depth_map"] / 1.4, 0.1, 100.0)
        check("the dataset hands out the estimators' source maps: depth at the calibrated "
              "scale, the labels and instances as they are",
              np.allclose(e["src_depth"][0].numpy(), want_depth, atol=1e-5)
              and np.array_equal(e["src_seg"][0].numpy(), raw["label_map"])
              and np.array_equal(e["src_instance"][0].numpy(), raw["instance_map"])
              and e["src_depth"].dtype == g["src_depth"].dtype
              and e["src_seg"].dtype == g["src_seg"].dtype
              and e["src_depth"].shape == g["src_depth"].shape)
        check("...the photo, the target view and the move stay the simulator's",
              all(torch.equal(e[k], g[k]) for k in ("src_rgb", "tgt_rgb", "tgt_seg",
                                                    "tgt_depth", "delta"))
              and set(e) == set(g))
        check("...and a ground-truth dataset is untouched",
              not np.array_equal(g["src_seg"][0].numpy(), raw["label_map"]))
        miss = raises(lambda: est_ds[1], RuntimeError)
        check("a sample the cache does not hold is an error that names the precompute, not a "
              "silent ground-truth fallback", miss and "precompute_geometry" in miss, str(miss)[:60])
        shutil.copy(f, folder / "Town01_000001.npz")       # another sample's maps under its name
        wrong = raises(lambda: est_ds[1], RuntimeError)
        check("...and so is a cache file that holds another photo",
              wrong and "DIFFERENT photo" in wrong, str(wrong)[:60])
        lean = p.CARLADataset(root, cfg_e, split="train", lean="cache")[0]
        check("lean='cache' still skips the source maps (the warm coarse cache serves them)",
              lean["src_maps_loaded"] is False and float(lean["src_depth"].abs().sum()) == 0.0)

        # The render: what CoarseBatchBuilder makes of the batch is what the
        # evaluation renders from the same cache file (pipeline2_provenance:
        # _estimated_parse -> _assemble -> the renderer).
        pipe = p.Pipeline2(None, cfg_e)
        cb = p.CoarseBatchBuilder(cfg_e, pipe, root, cache_dir=os.path.join(root, "_cc"))
        batch = default_collate([e])
        c1, h1, s1 = cb.render_raw(batch, 0)
        parsed = p.calibrate_estimated(p.read_estimator_cache(f, p.photo_sha1(photo)), cfg_e)
        scene = pipe.build_scene(parsed, photo, None)
        c2, h2, s2 = p.CoarseRenderer(cfg_e).render(
            scene["persons"], scene["vehicles"], scene["background"], scene["graph"],
            move=p.CameraMove.decode(batch["delta"][0], cfg_e), return_seg=True)
        check("a training batch renders exactly what the evaluation's estimated scene renders",
              np.array_equal(c1, c2) and np.array_equal(h1, h2) and np.array_equal(s1, s2)
              and "depth_edges" in parsed and parsed["depth_edges"].any(),
              f"{(c1 != c2).mean():.4f} of the pixels differ")
        check("...with a person lifted from the estimators' mask",
              len(scene["persons"]) == 1 and (s1 == 1).any())
        pipe2 = p.Pipeline2(None, other)                   # the same maps, no edge filter
        other.real_depth_global_scale = 1.4
        c3, h3, _ = p.CoarseBatchBuilder(other, pipe2, root,
                                         cache_dir=os.path.join(root, "_cc")).render_raw(
            default_collate([p.CARLADataset(root, other, split="train")[0]]), 0)
        check("...the depth edges are left out of the lift there too (without the filter the "
              "render differs, and has fewer holes)",
              (c1 != c3).any() and int(h1.sum()) > int(h3.sum()),
              f"holes {int(h1.sum())} vs {int(h3.sum())}")
        names = sorted(x.name for x in Path(root, "_cc").iterdir())
        check("...and each setting has its own coarse cache files, apart from ground truth's",
              names == sorted([f"Town01_000000_v{cfg_e.coarse_cache_key()}.npz",
                               f"Town01_000000_v{other.coarse_cache_key()}.npz"]), str(names))
        hit = cb.render_raw(default_collate([lean]), 0)
        check("the warm coarse cache serves a lean batch the same render",
              np.array_equal(hit[0], c1) and np.array_equal(hit[1], h1))

        saved_e = dict(cfg_e.__dict__)
        check("a resume may not change the geometry: estimated -> the same key only; "
              "ground truth stays ground truth (old checkpoints have no field)",
              not raises(lambda: p.check_resume_frontend(cfg_e, saved_e, "ck.pt"), SystemExit)
              and not raises(lambda: p.check_resume_frontend(cfg_gt, {}, "ck.pt"), SystemExit)
              and raises(lambda: p.check_resume_frontend(cfg_gt, saved_e, "ck.pt"), SystemExit)
              and raises(lambda: p.check_resume_frontend(cfg_e, {}, "ck.pt"), SystemExit)
              and raises(lambda: p.check_resume_frontend(other, saved_e, "ck.pt"), SystemExit))
        loaded = p.Config()
        p.apply_saved_frontend(loaded, saved_e, source="ck.pt")
        plain = p.Config()
        p.apply_saved_frontend(plain, {}, source="old.pt")
        check("a checkpoint records what it was trained on; loading it does not change how the "
              "evaluation lifts a photo",
              loaded._trained_geometry == cfg_e.source_geometry_key
              and loaded.source_geometry == "gt" and plain._trained_geometry == "")

        ap = __import__("argparse").ArgumentParser()
        p.add_geometry_args(ap)
        a = ap.parse_args(["--geometry", "estimated", "--geometry_cache", cache,
                           "--depth_global_scale", "1.4", "--depth_edge_tau", "0.01"])
        cli = p.Config()
        p.enable_estimated_geometry(
            cli, a.geometry, a.geometry_cache, depth_crossfit=a.depth_crossfit,
            depth_global_scale=a.depth_global_scale, depth_ruler=a.depth_ruler,
            depth_edge_tau=a.depth_edge_tau, camera_height=a.camera_height)
        check("the trainers' flags give the same key as the settings above",
              cli.coarse_cache_key() == cfg_e.coarse_cache_key()
              and ap.parse_args([]).geometry == "gt")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def street_with_car(rng):
    """synthetic_street with its person replaced by a walker 12 m away (instance
    9) whose legs a car 6 m away (instance 21) hides. Returns (image, parsed,
    the walker's visible pixels, the car's pixels)."""
    img, parsed, _person = synthetic_street(rng)
    old = parsed["instance_map"] == 7
    v = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    gz = np.where(v > CY + 0.5, 3.0 * F / np.maximum(v - CY, 1e-3), np.inf)
    parsed["depth_map"][old] = np.where(gz < 25.0, gz, 25.0)[old]
    parsed["label_map"][old] = np.where(gz < 25.0, 3, 5)[old]
    parsed["instance_map"][old] = 0
    walker = np.zeros((H, W), dtype=bool)
    walker[295:348, 318:335] = True
    car = np.zeros((H, W), dtype=bool)
    car[320:381, 200:330] = True
    for m, lab, d, iid in ((walker, 1, 12.0, 9), (car, 2, 6.0, 21)):
        parsed["label_map"][m], parsed["depth_map"][m], parsed["instance_map"][m] = lab, d, iid
    return img, parsed, walker & ~car, car


def test_proxy_carve():
    print()
    print("== the vehicle-proxy cut: a mesh point the photo saw past is not drawn ==")
    import copy

    def raises(fn, exc=SystemExit):
        try:
            fn()
        except exc as e:
            return str(e) or True
        return False

    img, parsed, _walker, car = street_with_car(np.random.default_rng(5))
    off, on = copy.deepcopy(cfg), copy.deepcopy(cfg)
    on.proxy_carve = True
    scenes = {}
    for name, c in (("off", off), ("on", on)):
        pipe = p.Pipeline2(None, c)
        scenes[name] = (pipe, pipe.build_scene(parsed, img))
    veh_off, veh_on = scenes["off"][1]["vehicles"][0], scenes["on"][1]["vehicles"][0]
    bg_off, bg_on = scenes["off"][1]["background"], scenes["on"][1]["background"]
    check("off by default, and then nothing is added to the scene",
          p.Config().proxy_carve is False and "carve_vertices" not in veh_off
          and not any(k.startswith("carve") for k in bg_off))
    check("on: the mesh keeps a copy of where it was fitted, and the background the photo's "
          "depth, trusted pixels and instance ids",
          np.array_equal(veh_on["carve_vertices"], veh_on["vertices"])
          and veh_on["carve_vertices"] is not veh_on["vertices"]
          and np.array_equal(bg_on["carve_depth"], parsed["depth_map"])
          and bool(bg_on["carve_ok"].all())
          and np.array_equal(bg_on["carve_inst"], parsed["instance_map"]))
    edged = dict(parsed, depth_edges=car, valid=parsed["label_map"] != 7)
    bg_e = p.Pipeline2(None, on).build_scene(edged, img)["background"]
    check("...trusted = inside the photo and off the predicted depth's edge ramps",
          np.array_equal(bg_e["carve_ok"], ~car & (parsed["label_map"] != 7)))

    renders = {}
    for name, (pipe, sc) in scenes.items():
        renders[name] = pipe.render_scene(sc, p.CameraMove(), return_instance_map=True)
    ring = cv2.dilate(car.astype(np.uint8), np.ones((2 * cfg.splat_radius + 1,) * 2, np.uint8)) > 0
    beyond = {k: int(((r[2] == 21) & ~ring).sum()) for k, r in renders.items()}
    non_sky = parsed["label_map"] != 7
    exact = {k: float((r[0] == img).all(-1)[non_sky].mean()) for k, r in renders.items()}
    check("zero move, without the cut: the box is drawn far outside the car (the test has power)",
          beyond["off"] > 10000 and exact["off"] < 0.90, f"{beyond['off']} px, {exact['off']:.4f} exact")
    check("zero move, with it: the vehicle owns nothing beyond its own pixels and their splat",
          beyond["on"] == 0, f"{beyond['on']} px")
    check("...and the photo is reproduced on >= 99% of the non-sky pixels",
          exact["on"] >= 0.99, f"{exact['on']:.4f}")
    moved = {k: pipe.render_scene(sc, p.CameraMove(tx=2.0, move_type="lateral"),
                                  return_instance_map=True)
             for k, (pipe, sc) in scenes.items()}
    check("a move: holes are the same with and without it wherever the box did not stand "
          "(only proxy pixels change)",
          bool(((moved["on"][0] == moved["off"][0]).all(-1) | (moved["off"][2] == 21)).all()))

    # The rule itself, on one triangle 6 m away that fills the frame's middle.
    # Columns of the photo's evidence: what it shows at the point's pixel.
    r = p.CoarseRenderer(on)
    tri = np.array([[-2.0, -1.0, 6.0], [2.0, -1.0, 6.0], [-2.0, 1.5, 6.0]], np.float64)
    u, v, z = r._project_points(tri, np.eye(3), np.zeros(3))
    pts = np.stack([u, v], axis=1).astype(np.float64)
    depth = np.full((H, W), 6.0, np.float32)
    inst = np.zeros((H, W), np.int32)
    ok = np.ones((H, W), dtype=bool)
    cols = {"other, far behind": (slice(140, 160), 25.0, 0, True, False),
            "other, at the point": (slice(160, 180), 6.05, 0, True, False),
            "other, clearly nearer": (slice(180, 200), 5.0, 0, True, True),
            "own, just behind the point": (slice(200, 220), 6.2, 21, True, True),
            "own, far behind": (slice(220, 240), 7.0, 21, True, False),
            "own, nearer": (slice(240, 260), 5.0, 21, True, True),
            "no trusted depth": (slice(260, 280), 25.0, 0, False, True)}
    for sl, d, iid, trust, _keep in cols.values():
        depth[:, sl], inst[:, sl], ok[:, sl] = d, iid, trust

    def draw(pts_2d, carve):
        buf = dict(render=np.zeros((H, W, 3), np.float32), z_buf=np.full((H, W), np.inf, np.float32),
                   filled=np.zeros((H, W), dtype=bool))
        r._fill_triangle(buf["render"], buf["z_buf"], buf["filled"], pts_2d, z.astype(np.float64),
                         W, H, inst_id=21, carve=carve, tri_src=tri if carve else None)
        return buf["filled"]

    base, cut = draw(pts, None), draw(pts, (depth, ok, inst, False))
    rows = slice(200, 216)                               # where the triangle spans every column
    got = {k: bool(cut[rows, sl].all()) if keep else not bool(cut[rows, sl].any())
           for k, (sl, _d, _i, _t, keep) in cols.items()}
    check("the fixture's triangle covers every column of evidence", bool(base[rows, 140:280].all()))
    check("cut: the photo shows something else at or beyond the point, or the car's own "
          "surface well behind it. Kept: a point behind what the photo shows, just outside "
          "the bodywork, or without trusted depth",
          all(got.values()), str({k: v for k, v in got.items() if not v}))
    shifted = draw(pts + np.array([40.0, 0.0]), (depth, ok, inst, False))
    check("an edit that moves the vehicle takes the cut with it (decided where the mesh was fitted)",
          np.array_equal(shifted[:, 40:], cut[:, :-40]))
    # Predicted depth cannot say "at the point": one cautious rule for every
    # pixel, cut only when the photo is farther by more than max(0.3 m, 15%).
    pred = draw(pts, (depth, ok, inst, True))
    kept = {k: bool(pred[rows, sl].all()) for k, (sl, _d, _i, _t, _keep) in cols.items()}
    check("with predicted depth only a clear gap cuts: far behind is cut (25 m, and the "
          "vehicle's own surface 1 m behind); at the point, nearer, or untrusted is kept",
          kept == {"other, far behind": False, "other, at the point": True,
                   "other, clearly nearer": True, "own, just behind the point": True,
                   "own, far behind": False, "own, nearer": True, "no trusted depth": True},
          str(kept))
    est_parse = p.calibrate_estimated({"depth_map": parsed["depth_map"].copy(),
                                       "label_map": parsed["label_map"],
                                       "instance_map": parsed["instance_map"],
                                       "confidence": parsed["confidence"]}, on)
    bg_p = p.Pipeline2(None, on).build_scene(est_parse, img)["background"]
    check("...and the scene knows which depth it has: the estimators' is marked predicted, "
          "the simulator's is not",
          est_parse.get("depth_predicted") is True and bg_p["carve_predicted"] is True
          and bg_on["carve_predicted"] is False and "depth_predicted" not in parsed)

    # Bookkeeping: its own cache key, saved with the run, restored for evaluation.
    c = p.Config()
    keys = [c.coarse_cache_key()]
    c.proxy_carve = True
    keys.append(c.coarse_cache_key())
    c.amodal_completer, c.amodal_completer_tag = "completer.pt", "abc"
    keys.append(c.coarse_cache_key())
    c.source_geometry = "estimated"
    keys.append(c.coarse_cache_key())
    check("the coarse cache key: unchanged without it, its own with it, before the geometry's",
          keys[:3] == ["6", f"6p{p.PROXY_CARVE_VERSION}", f"7acabcp{p.PROXY_CARVE_VERSION}"]
          and keys[3].startswith(keys[2] + "g"), str(keys))
    a, b = p.Config(), p.Config()
    p.apply_saved_frontend(a, {"proxy_carve": True}, source="new.pt")
    p.apply_saved_frontend(b, {}, source="old.pt")
    check("a checkpoint trained with the cut is evaluated with it; one from before, without",
          a.proxy_carve is True and b.proxy_carve is False)
    check("...and two checkpoints that differ in it cannot share one process",
          bool(raises(lambda: p.apply_saved_frontend(a, {}, source="old.pt"))))
    with_cut = p.Config()
    with_cut.proxy_carve = True
    check("a resume may not add or drop the cut",
          bool(raises(lambda: p.check_resume_frontend(with_cut, {}, "ck.pt")))
          and bool(raises(lambda: p.check_resume_frontend(p.Config(), {"proxy_carve": True}, "ck.pt")))
          and not raises(lambda: p.check_resume_frontend(with_cut, {"proxy_carve": True}, "ck.pt"))
          and not raises(lambda: p.check_resume_frontend(p.Config(), {}, "ck.pt")))
    ap = __import__("argparse").ArgumentParser()
    p.add_renderer_args(ap)
    cli = p.Config()
    p.enable_proxy_carve(cli, ap.parse_args(["--proxy_carve"]).proxy_carve)
    check("--proxy_carve on a trainer gives that key",
          cli.coarse_cache_key() == keys[1] and ap.parse_args([]).proxy_carve is False)
    grown = p.lift_view_into_background(bg_on, img, np.full((H, W), 5.0, np.float32),
                                        np.ones((H, W), dtype=bool), parsed["label_map"],
                                        p.CameraMove(tx=1.0, move_type="lateral"), on)
    check("a background grown from a generated view keeps the photo's evidence",
          grown["carve_depth"] is bg_on["carve_depth"] and grown["carve_ok"] is bg_on["carve_ok"])


if __name__ == "__main__":
    for fn in (test_camera_move, test_against_carla_matrices, test_renderer_identity,
               test_renderer_vs_analytic, test_fov_resample, test_labels, test_dataset,
               test_refinement_unet, test_move_paths, test_move_profiles,
               test_grow_scene, test_parse_is_deterministic, test_lean_cache,
               test_blocked_camera_and_quarantine, test_camera_height_calibration,
               test_depth_ruler_and_global, test_depth_edges, test_crossfit_depth,
               test_estimated_training, test_proxy_carve):
        try:
            fn()
        except Exception as e:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} raised {type(e).__name__}: {e}", False)
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for n in FAILS:
            print("  - " + n)
        sys.exit(1)
    print("all geometry tests passed")
