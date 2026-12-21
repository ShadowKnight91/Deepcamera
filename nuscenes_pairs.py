"""
NUSCENES PAIRS (2026-11-20; new_weekly_plan.txt NEXT 4, the real dataset G2
chose): real_stereo's pairs_dir from nuScenes. A pair is a real photo, a real
later photo from the same camera, and the true camera move between them, read
straight from nuScenes' JSON tables (no devkit). G4's real-image test with a
true target.

  prep      CAM_FRONT pairs from the listed scenes:
              left/<stem>.jpg, right/<stem>.jpg   the two photos as recorded
              masks/<stem>.png                    in the target photo: 2 = the
                                                  static region, 4 = the boxes
                                                  of pedestrians who stayed
              calib.json   per pair: the move (CameraMove), the photo's
                           intrinsics, the camera height, the LiDAR checks;
                           and the rules it was made with
            --counts_only counts the pairs and writes counts.json, nothing else.
  selftest  a synthetic nuScenes scene (a textured ground and wall, a car that
            drives and turns, people standing and walking, a parked and an
            oncoming car, LiDAR) through prep; and real_stereo's placement of
            a photo with known intrinsics on the canvas camera.

A PAIR. The source is a CAM_FRONT keyframe (its boxes annotated, not
interpolated) with at least --min_peds pedestrians in view at >= 40%
visibility. For each D in --distances the target is the first later CAM_FRONT
frame, keyframe or sweep, whose camera centre is at least D m from the
source's, at most --max_dt s later. A CameraMove turns by pitch, then yaw, and
has no roll: what its fit leaves must be under --max_roll degrees, and the
turn under --max_yaw. Per scene and distance: sources at least --min_gap s
apart, at most --per_scene. A pair whose photos are not on disk is skipped
(trainval's blobs come in parts); counts.json then also gives the pairs the
tables would give with every photo on disk (if_all_on_disk).

WHAT MOVED. The boxes at the target's time are the devkit's get_boxes: a
keyframe's own; else each instance interpolated between the keyframes around
the frame (centre linear, rotation slerp), and one that only one of them
annotates taken from it and flagged. A box whose centre moves more than
--still_m between the two times, or that is annotated at only one of them, is
cut out of the target photo where it is at either time (dilated by
--dilate_px photo pixels): bit 2 is the rest. Bit 4 is the target-time boxes
of the pedestrians who stayed; real_stereo intersects it with its segmenter's
people and with bit 2.

THE LIDAR CHECKS (every pair). The source keyframe's LIDAR_TOP points, seen
from the source camera and moved by the pair's CameraMove onto the target's
static region, must land on the target photo's colours: the median RGB
difference, beside the same points under the inverse move (the check's
power). The camera height: the calibrated camera's height in the ego frame,
less the road's, read from the LiDAR points ahead of the car (the calibrated
height alone when too few).

CONVENTIONS. Quaternions are [w, x, y, z]. calibrated_sensor takes sensor-frame
points into the ego frame and ego_pose ego into global, both p -> R p + t.
Cameras are x right, y down, z forward, CameraMove's frames. A box's size is
[w, l, h], l along its x axis. nuScenes' photos are undistorted. Licence: CC
BY-NC-SA 4.0, non-commercial; the data and these pairs stay out of git.

    python nuscenes_pairs.py prep --dataroot nuscenes --version v1.0-mini --out real_stereo/nuscenes_mini
    python nuscenes_pairs.py prep ... --split val --splits_py <devkit>/nuscenes/utils/splits.py
    python nuscenes_pairs.py prep ... --counts_only
    # 27 Nov, TRAINING pairs for prov_decoder.py prepare --pairs_dir: every scene
    # the test pairs do not use, any frame (no pedestrian rule), more per scene
    python nuscenes_pairs.py prep ... --out real_stereo/nuscenes_train \
        --exclude_scenes_from real_stereo/nuscenes_tv3 --min_peds 0 --per_scene 10 --min_gap 1
    python nuscenes_pairs.py selftest

SIDE CAMERAS (17 Dec; plan REAL-SIDE): --cameras picks the ring cameras the
pairs come from (default CAM_FRONT alone, so every earlier folder rebuilds to
the same stems). The rules are the same per camera; a camera other than
CAM_FRONT adds _fl, _fr, _bl, _br or _b to the stem. The car's forward drive
is a sideways step for a camera turned 55 deg off its axis (CAM_FRONT_LEFT
sees the street side move right by about 0.8 D and come 0.6 D closer), the
move that reveals what people and parked cars hide. Each pair records its
camera.
    python nuscenes_pairs.py prep --dataroot nuscenes --version v1.0-mini --out real_stereo/nuscenes_mini_side \
        --cameras CAM_FRONT_LEFT CAM_FRONT_RIGHT
"""
import argparse
import bisect
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
TABLES = ("scene", "sample", "sample_data", "ego_pose", "calibrated_sensor", "sensor",
          "sample_annotation", "instance", "category", "visibility")
VISIBLE = ("v40-60", "v60-80", "v80-100")          # at least 40% of the object seen
PEDESTRIAN = "human.pedestrian."
CAMERA, LIDAR = "CAM_FRONT", "LIDAR_TOP"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
           "CAM_BACK")
STEM_TAG = {"CAM_FRONT": "", "CAM_FRONT_LEFT": "_fl", "CAM_FRONT_RIGHT": "_fr",
            "CAM_BACK_LEFT": "_bl", "CAM_BACK_RIGHT": "_br", "CAM_BACK": "_b"}
STATIC, STILL_PERSON = 2, 4                        # masks/<stem>.png bits (real_stereo's)
RULES = {"distances": [1.0, 3.0], "max_dt": 1.0, "min_peds": 3, "per_scene": 2,
         "min_gap": 2.0, "max_yaw": 10.0, "max_roll": 0.5, "still_m": 0.2, "dilate_px": 8}
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))


# ─────────────────────────────────────────────────────────────────────────────
#  ROTATIONS
# ─────────────────────────────────────────────────────────────────────────────
def quat_R(q: Sequence[float]) -> np.ndarray:
    """[w, x, y, z] -> 3x3 rotation (normalised first)."""
    q = np.asarray(q, np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_quat(R: np.ndarray) -> List[float]:
    """3x3 rotation -> [w, x, y, z], w >= 0."""
    R = np.asarray(R, np.float64)
    tr = float(np.trace(R))
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return [float(v) for v in (q if q[0] >= 0 else -q)]


def slerp(q0: Sequence[float], q1: Sequence[float], a: float) -> np.ndarray:
    """[w, x, y, z] quaternions interpolated on the sphere, the short way."""
    q0 = np.asarray(q0, np.float64) / np.linalg.norm(q0)
    q1 = np.asarray(q1, np.float64) / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def angle_deg(R: np.ndarray) -> float:
    """A rotation's angle, stable near 0 (acos of the trace is not: float32
    rounding alone reads as 0.03 deg there)."""
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    return math.degrees(math.atan2(float(np.linalg.norm(w)), (float(np.trace(R)) - 1.0) / 2.0))


def fit_move(Rs: np.ndarray, ts: np.ndarray, Rt: np.ndarray, tt: np.ndarray, pc):
    """The target camera (Rt, tt: camera -> global) relative to the source
    (Rs, ts) as a CameraMove, and the rotation its pitch-then-yaw fit leaves
    (degrees). CameraMove maps a source-frame point p to R (p - t): here
    R = Rt^T Rs and t = Rs^T (tt - ts), the target camera seen from the source."""
    R = Rt.T @ Rs
    t = Rs.T @ (tt - ts)
    yaw = math.degrees(math.atan2(-R[0, 2], R[0, 0]))
    pitch = math.degrees(math.atan2(R[2, 1], R[1, 1]))
    move = pc.CameraMove(pitch, yaw, float(t[0]), float(t[1]), float(t[2]), "drive")
    return move, angle_deg(R @ move.rotation().astype(np.float64).T)


# ─────────────────────────────────────────────────────────────────────────────
#  THE TABLES
# ─────────────────────────────────────────────────────────────────────────────
def why_no_tables(root: Path, version: str) -> str:
    """Tables' error: what the dataroot holds, and nuScenes' tables found near it (another
    version; a metadata archive extracted a folder off). Globs one or two levels down."""
    r = Path(root).resolve()
    d = r / version
    lines = [f"{d}: no nuScenes tables there (the job ran in {Path.cwd()})"]
    if not r.is_dir():
        lines.append(f"  {r} does not exist")
    else:
        held = sorted(p.name + ("/" if p.is_dir() else "") for p in r.iterdir())
        lines.append(f"  {r} holds: {' '.join(held[:24]) or 'nothing'}"
                     + (" ..." if len(held) > 24 else ""))
        if d.is_dir():
            lines.append(f"  {version}/ is missing {[n for n in TABLES if not (d / f'{n}.json').is_file()]}"
                         " (an extraction cut short?)")
    found = []
    for base, pats in ((r, ("*/scene.json", "*/*/scene.json")), (r.parent, ("*/scene.json",)),
                       (r.parent.parent, ("*/scene.json",))):
        for pat in pats if base.is_dir() else ():
            for t in sorted(p.parent for p in base.glob(pat)):
                if t != d and t not in found:
                    found.append(t)
                    lines.append(f"  tables found at {t} (samples/ "
                                 f"{'beside them' if (t.parent / 'samples').is_dir() else 'not beside them'})")
    if not found:
        lines.append("  no nuScenes tables found near it")
    meta = "v1.0-mini.tgz" if version == "v1.0-mini" else f"{version}_meta.tgz"
    lines.append(f"  The tables come from {meta}: extract it in the folder that holds samples/ "
                 f"and sweeps/ (it makes {version}/ there), and pass that folder as --dataroot")
    return "\n".join(lines)


class Tables:
    """nuScenes' JSON tables (<dataroot>/<version>/<table>.json), indexed."""

    def __init__(self, dataroot: str, version: str):
        self.root = Path(dataroot)
        self.version = version
        d = self.root / version
        if any(not (d / f"{n}.json").is_file() for n in TABLES):
            raise SystemExit(why_no_tables(self.root, version))
        rows = {n: json.loads((d / f"{n}.json").read_text()) for n in TABLES}
        self.by = {n: {r["token"]: r for r in rs} for n, rs in rows.items()}
        self.scenes = rows["scene"]
        chan = {s["token"]: s["channel"] for s in rows["sensor"]}
        self.channel = {c["token"]: chan[c["sensor_token"]] for c in rows["calibrated_sensor"]}
        self.keyframes: Dict[str, Dict[str, dict]] = {}
        for sd in rows["sample_data"]:
            if sd["is_key_frame"]:
                self.keyframes.setdefault(sd["sample_token"], {})[
                    self.channel[sd["calibrated_sensor_token"]]] = sd
        self.anns: Dict[str, List[dict]] = {}
        for a in rows["sample_annotation"]:
            self.anns.setdefault(a["sample_token"], []).append(a)
        cats = {c["token"]: c["name"] for c in rows["category"]}
        self.category = {i["token"]: cats[i["category_token"]] for i in rows["instance"]}
        self.visibility = {v["token"]: v["level"] for v in rows["visibility"]}

    def get(self, table: str, token: str) -> dict:
        return self.by[table][token]

    def samples(self, scene: dict) -> List[dict]:
        out, tok = [], scene["first_sample_token"]
        while tok:
            out.append(self.get("sample", tok))
            tok = out[-1]["next"]
        return out

    def chain(self, sd: dict) -> List[dict]:
        """sd, then every later record of its sensor, in time order."""
        out = [sd]
        while out[-1]["next"]:
            out.append(self.get("sample_data", out[-1]["next"]))
        return out

    def pose(self, sd: dict) -> Tuple[np.ndarray, np.ndarray]:
        """The sensor's (R, t), sensor frame -> global, at sd's time."""
        cs = self.get("calibrated_sensor", sd["calibrated_sensor_token"])
        ep = self.get("ego_pose", sd["ego_pose_token"])
        Re, te = quat_R(ep["rotation"]), np.asarray(ep["translation"], np.float64)
        Rc, tc = quat_R(cs["rotation"]), np.asarray(cs["translation"], np.float64)
        return Re @ Rc, Re @ tc + te

    def intrinsics(self, sd: dict) -> np.ndarray:
        cs = self.get("calibrated_sensor", sd["calibrated_sensor_token"])
        return np.asarray(cs["camera_intrinsic"], np.float64)

    def boxes(self, anns: List[dict]) -> Dict[str, dict]:
        return {a["instance_token"]: {
            "center": np.asarray(a["translation"], np.float64),
            "size": [float(v) for v in a["size"]], "q": np.asarray(a["rotation"], np.float64),
            "category": self.category[a["instance_token"]],
            "visibility": self.visibility.get(a["visibility_token"], ""), "one_side": False}
            for a in anns}

    def boxes_at(self, samples: List[dict], sd: dict) -> Dict[str, dict]:
        """The devkit's get_boxes for one sample_data: a keyframe's own boxes;
        a sweep's interpolated at its time between the keyframes around it
        (centre linear, rotation slerp), with any instance that only one of
        them annotates taken from it and flagged one_side."""
        if sd["is_key_frame"]:
            return self.boxes(self.anns.get(sd["sample_token"], []))
        ts = sd["timestamp"]
        times = [s["timestamp"] for s in samples]
        i = bisect.bisect_right(times, ts)
        before = samples[i - 1] if i > 0 else None
        after = samples[i] if i < len(samples) else None
        A = self.boxes(self.anns.get(before["token"], [])) if before else {}
        B = self.boxes(self.anns.get(after["token"], [])) if after else {}
        if before is None or after is None:
            out = A or B
            for b in out.values():
                b["one_side"] = True
            return out
        a = (ts - before["timestamp"]) / float(after["timestamp"] - before["timestamp"])
        out = {}
        for inst in set(A) | set(B):
            if inst in A and inst in B:
                b = dict(B[inst])
                b["center"] = (1 - a) * A[inst]["center"] + a * B[inst]["center"]
                b["q"] = slerp(A[inst]["q"], B[inst]["q"], a)
            else:
                b = dict(A.get(inst) or B[inst])
                b["one_side"] = True
            out[inst] = b
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  BOXES IN A CAMERA
# ─────────────────────────────────────────────────────────────────────────────
def box_corners(b: dict) -> np.ndarray:
    """(8, 3) global corners; size [w, l, h], l along the box's x axis."""
    w, l, h = b["size"]
    x = l / 2 * np.array([1, 1, 1, 1, -1, -1, -1, -1])
    y = w / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
    z = h / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
    return (quat_R(b["q"]) @ np.stack([x, y, z])).T + b["center"]


def box_outline(b: dict, R: np.ndarray, t: np.ndarray, K: np.ndarray,
                near: float = 0.1) -> Optional[np.ndarray]:
    """The box in a camera (R, t: camera -> global): the pixels of its corners
    in front of the camera and of its edges' crossings of the near plane, whose
    convex hull is its outline; None when it is all behind."""
    P = (box_corners(b) - t) @ R
    front = P[:, 2] > near
    if not front.any():
        return None
    pts = [P[i] for i in range(8) if front[i]]
    for i, j in BOX_EDGES:
        if front[i] != front[j]:
            a = (near - P[i, 2]) / (P[j, 2] - P[i, 2])
            pts.append(P[i] + a * (P[j] - P[i]))
    Q = np.asarray(pts) @ K.T
    return Q[:, :2] / Q[:, 2:3]


def centre_pixel(b: dict, R: np.ndarray, t: np.ndarray, K: np.ndarray,
                 hw: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    """(u, v) of the box's centre when it is over 1 m in front and in frame."""
    c = (b["center"] - t) @ R
    if c[2] <= 1.0:
        return None
    u, v = (K @ c)[:2] / c[2]
    if not (0 <= u < hw[1] and 0 <= v < hw[0]):
        return None
    return int(u), int(v)


def _fill(mask: np.ndarray, uv: Optional[np.ndarray]) -> None:
    import cv2
    if uv is not None:
        pts = np.clip(np.rint(uv), -1e6, 1e6).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)


def pair_masks(boxes_s: Dict[str, dict], boxes_t: Dict[str, dict], Rt: np.ndarray,
               tt: np.ndarray, K: np.ndarray, hw: Tuple[int, int], still_m: float,
               dilate_px: int) -> Tuple[np.ndarray, dict]:
    """masks/<stem>.png for a target camera (Rt, tt) and photo size hw: bit 2
    where no box that moved is, at either time; bit 4 on the target-time boxes
    of the pedestrians who stayed. And the counts."""
    import cv2
    moving = np.zeros(hw, np.uint8)
    still = np.zeros(hw, np.uint8)
    n_moving = n_still = 0
    for inst in sorted(set(boxes_s) | set(boxes_t)):
        bs, bt = boxes_s.get(inst), boxes_t.get(inst)
        moved = (bs is None or bt is None or bt["one_side"]
                 or float(np.linalg.norm(bt["center"] - bs["center"])) > still_m)
        if moved:
            n_moving += 1
            for b in (bs, bt):
                if b is not None:
                    _fill(moving, box_outline(b, Rt, tt, K))
        elif bt["category"].startswith(PEDESTRIAN):
            _fill(still, box_outline(bt, Rt, tt, K))
            n_still += centre_pixel(bt, Rt, tt, K, hw) is not None
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        moving = cv2.dilate(moving, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    flags = (np.where(moving > 0, 0, STATIC) | np.where(still > 0, STILL_PERSON, 0)).astype(np.uint8)
    return flags, {"moved": n_moving, "still_pedestrians_in_view": int(n_still),
                   "static_frac": round(float(((flags & STATIC) > 0).mean()), 4)}


# ─────────────────────────────────────────────────────────────────────────────
#  THE LIDAR CHECKS
# ─────────────────────────────────────────────────────────────────────────────
def read_lidar(path: Path) -> np.ndarray:
    """A .pcd.bin sweep's (N, 3) points in the LiDAR frame (5 floats a point)."""
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(N, 3) colours of img at float pixel positions (pixel i's centre at i)."""
    H, W = img.shape[:2]
    u = np.clip(u, 0.0, W - 1.001)
    v = np.clip(v, 0.0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    I = img.astype(np.float64)
    return (I[v0, u0] * (1 - du) * (1 - dv) + I[v0, u0 + 1] * du * (1 - dv)
            + I[v0 + 1, u0] * (1 - du) * dv + I[v0 + 1, u0 + 1] * du * dv)


def lidar_checks(tabs: Tables, sample: dict, sd_s: dict, move, K: np.ndarray,
                 img_s: np.ndarray, img_t: np.ndarray, flags: np.ndarray) -> dict:
    """The move against the photos, through the source keyframe's LiDAR (see
    the module's docstring), and the road's height in the ego frame."""
    lid = tabs.keyframes.get(sample["token"], {}).get(LIDAR)
    if lid is None or not (tabs.root / lid["filename"]).is_file():
        return {"points": 0, "err": None, "err_inverse": None, "ground_z_m": None}
    pts = read_lidar(tabs.root / lid["filename"])
    cs = tabs.get("calibrated_sensor", lid["calibrated_sensor_token"])
    ego = pts @ quat_R(cs["rotation"]).T + np.asarray(cs["translation"], np.float64)
    ahead = (ego[:, 0] > 3.0) & (ego[:, 0] < 20.0) & (np.abs(ego[:, 1]) < 1.5)
    ground = None
    if int(ahead.sum()) >= 30:
        z = np.sort(ego[ahead, 2])
        ground = float(np.median(z[:max(10, len(z) // 3)]))
    Rl, tl = tabs.pose(lid)
    Rs, ts = tabs.pose(sd_s)
    P = (pts @ Rl.T + tl - ts) @ Rs                    # the source camera's frame
    H, W = img_s.shape[:2]

    def project(Q):
        ok = (Q[:, 2] > 1.0) & (Q[:, 2] < 60.0)
        uv = np.zeros((len(Q), 2))
        uv[ok] = (Q[ok] @ K.T)[:, :2] / Q[ok, 2:3]
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
        return uv, ok

    Rm, tm = move.rotation().astype(np.float64), move.translation().astype(np.float64)
    us, ok = project(P)
    ut, ok_t = project((P - tm) @ Rm.T)                # CameraMove.to_target
    ok &= ok_t
    ti = np.rint(ut).astype(int)
    ok[ok] &= (flags[ti[ok, 1], ti[ok, 0]] & STATIC) > 0
    ui, ok_i = project(P @ Rm + tm)                    # the inverse move, the control
    diff = lambda m, uv: np.abs(_bilinear(img_s, us[m, 0], us[m, 1])
                                - _bilinear(img_t, uv[m, 0], uv[m, 1])).mean(1)
    err = float(np.median(diff(ok, ut))) if ok.sum() >= 50 else None
    both = ok & ok_i
    err_i = float(np.median(diff(both, ui))) if both.sum() >= 50 else None
    return {"points": int(ok.sum()), "err": None if err is None else round(err, 2),
            "err_inverse": None if err_i is None else round(err_i, 2),
            "ground_z_m": None if ground is None else round(ground, 3)}


# ─────────────────────────────────────────────────────────────────────────────
#  LIDAR DEPTH AND THE DEPTH CHECK (18 Dec; plan GEOMETRY)
# ─────────────────────────────────────────────────────────────────────────────
LIDAR_FORMAT = 1
Z_RANGE = (1.0, 80.0)          # metres along the optical axis: the range a depth is judged on
EGO_RADIUS_M = 3.0             # LiDAR returns this near the sensor are the car's own body
Z_BINS = ((1.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))
OCCLUSION = {"cell_px": 4, "window_cells": 5, "ratio": 1.25, "gap_m": 3.0}


def pairs_tag(calib: dict) -> str:
    """real_stereo's _pairs_tag: the moves and intrinsics, hashed (a LiDAR or
    depth folder made for other pairs is refused)."""
    key = {"moves": calib.get("moves") or {}, "intrinsics": calib.get("intrinsics") or {}}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def occlusion_filter(u: np.ndarray, v: np.ndarray, z: np.ndarray, hw: Sequence[int],
                     cell: int = OCCLUSION["cell_px"], win: int = OCCLUSION["window_cells"],
                     ratio: float = OCCLUSION["ratio"], gap_m: float = OCCLUSION["gap_m"]) -> np.ndarray:
    """The points no nearer surface hides from the camera. LIDAR_TOP sits above
    and behind the cameras, so it sees ground and walls past the edge of a car
    or a person that the camera does not see; such a return projects onto the
    nearer object. A point is kept when its depth is within ratio (or gap_m)
    of the nearest point among the cells of cell x cell pixels win wide
    around it, on its own row of cells and the win // 2 rows above: an
    occluded return lies on the nearer object, which has points beside it and
    above it, while the ground only gets nearer below a point (a full window
    dropped 9% of a bare ground's far points)."""
    import cv2
    H, W = int(hw[0]), int(hw[1])
    gh, gw = -(-H // cell), -(-W // cell)
    ci = np.clip((v / cell).astype(int), 0, gh - 1)
    cj = np.clip((u / cell).astype(int), 0, gw - 1)
    grid = np.full((gh, gw), 1e6, np.float32)
    np.minimum.at(grid, (ci, cj), z.astype(np.float32))
    half = win // 2
    zm = cv2.erode(grid, np.ones((half + 1, win), np.uint8), anchor=(half, half),
                   borderType=cv2.BORDER_CONSTANT, borderValue=1e6)[ci, cj].astype(np.float64)
    return z <= np.maximum(zm * ratio, zm + gap_m)


def lidar_points(tabs: "Tables", sample_token: str, camera: str, K: np.ndarray,
                 hw: Sequence[int], source: Optional[str] = None):
    """The keyframe's LIDAR_TOP returns as the camera's keyframe photo sees
    them: (u, v, z, n_in_view) -- pixel positions (pixel i's centre at i), the
    depth along the optical axis in metres, and how many fell in the frame
    before occlusion_filter. Both sensors go through the global frame at their
    own times (lidar_checks' convention). None when the sweep is not on disk."""
    kf = tabs.keyframes.get(sample_token, {})
    lid, cam = kf.get(LIDAR), kf.get(camera)
    if lid is None or cam is None or not (tabs.root / lid["filename"]).is_file():
        return None
    if source is not None and cam["filename"] != source:
        raise SystemExit(f"{sample_token} {camera}: the keyframe photo is {cam['filename']}, the pair's "
                         f"source is {source}")
    pts = read_lidar(tabs.root / lid["filename"])
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) > EGO_RADIUS_M]
    Rl, tl = tabs.pose(lid)
    Rs, ts = tabs.pose(cam)
    P = (pts @ Rl.T + tl - ts) @ Rs
    z = P[:, 2]
    ok = (z > Z_RANGE[0]) & (z < Z_RANGE[1])
    P, z = P[ok], z[ok]
    uv = (P @ np.asarray(K, np.float64).T)[:, :2] / z[:, None]
    H, W = int(hw[0]), int(hw[1])
    ok = (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
    u, v, z = uv[ok, 0], uv[ok, 1], z[ok]
    keep = occlusion_filter(u, v, z, (H, W))
    return u[keep], v[keep], z[keep], int(ok.sum())


def _left_photo(pairs_dir: Path, stem: str) -> Path:
    for suf in (".jpg", ".jpeg", ".png", ".webp"):
        p = pairs_dir / "left" / f"{stem}{suf}"
        if p.is_file():
            return p
    raise SystemExit(f"{pairs_dir}: no left/{stem}.*")


def lidar_export(a) -> dict:
    """[this project's environment] <out>/<stem>.npz for every pair: u, v, z
    (float32) of the source keyframe's LiDAR in the left photo (lidar_points),
    and <out>/export.json (kind lidar, the pairs' tag). A rerun writes only
    the missing ones. The depth refiner's --lidar_dir and depth_check read it."""
    from PIL import Image
    pairs_dir = Path(a.pairs_dir)
    calib = json.loads((pairs_dir / "calib.json").read_text())
    if calib.get("source") != "nuscenes":
        raise SystemExit(f"{pairs_dir}: not nuScenes pairs")
    tabs = Tables(a.dataroot or calib["dataroot"], a.version or calib["version"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = pairs_tag(calib)
    mf = out / "export.json"
    if mf.is_file():
        if json.loads(mf.read_text()).get("pairs_tag") != tag:
            raise SystemExit(f"{out} holds the LiDAR of other pairs: export into a new folder")
    elif any(out.glob("*.npz")):
        raise SystemExit(f"{out} holds .npz files but no export.json: export into a new folder")
    stems = sorted(calib["pairs"])
    missing, n_in, n_kept, t0 = [], [], [], time.time()
    for i, stem in enumerate(stems):
        f = out / f"{stem}.npz"
        if f.is_file():
            continue
        rec = calib["pairs"][stem]
        with Image.open(_left_photo(pairs_dir, stem)) as im:
            W, H = im.size
        got = lidar_points(tabs, rec["sample"], rec.get("camera", CAMERA),
                           np.asarray(calib["intrinsics"][stem], np.float64), (H, W), rec.get("source"))
        if got is None:
            missing.append(stem)
            continue
        u, v, z, n = got
        n_in.append(n)
        n_kept.append(len(z))
        tmp = out / f"{stem}.tmp.npz"
        np.savez_compressed(tmp, u=u.astype(np.float32), v=v.astype(np.float32), z=z.astype(np.float32))
        os.replace(tmp, f)
        if (i + 1) % 1000 == 0:
            print(f"[nuscenes_pairs] lidar {i + 1}/{len(stems)} "
                  f"({(time.time() - t0) / (i + 1):.3f} s each)", flush=True)
    meta = {"format": LIDAR_FORMAT, "kind": "lidar", "pairs_tag": tag,
            "pairs_dir": str(pairs_dir.resolve()), "n": len(stems),
            "n_written": sum((out / f"{s}.npz").is_file() for s in stems), "missing": missing,
            "z_range_m": list(Z_RANGE), "ego_radius_m": EGO_RADIUS_M, "occlusion": OCCLUSION,
            "points": "u, v: the left photo's pixels (pixel i's centre at i); z: metres along the "
                      "optical axis; the source keyframe's LIDAR_TOP only"}
    if n_kept:
        meta["median_points"] = int(np.median(n_kept))
        meta["median_dropped_as_occluded"] = round(float(np.median(1 - np.asarray(n_kept) /
                                                                np.maximum(n_in, 1))), 4)
    mf.write_text(json.dumps(meta, indent=2))
    print(f"[nuscenes_pairs] lidar: {meta['n_written']}/{len(stems)} pairs in {out}"
          f"{'; median ' + str(meta.get('median_points')) + ' points' if n_kept else ''}"
          f"{'; ' + str(len(missing)) + ' without a sweep on disk' if missing else ''}", flush=True)
    return meta


def _cluster_ci(diffs: Sequence[float], groups: Sequence[str], n_boot: int = 5000,
                seed: int = 0) -> Tuple[float, float, float]:
    """The mean and a scene-resampled 95% interval (real_stereo's bootstrap)."""
    arr = np.asarray(diffs, np.float64)
    rng = np.random.RandomState(seed)
    codes: Dict[str, int] = {}
    gi = np.asarray([codes.setdefault(g, len(codes)) for g in groups])
    sums = np.bincount(gi, weights=arr, minlength=len(codes))
    cnts = np.bincount(gi, minlength=len(codes)).astype(np.float64)
    idx = rng.randint(0, len(codes), size=(n_boot, len(codes)))
    draws = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(arr.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def depth_check(a) -> dict:
    """[this project's environment] Each --depth_dirs depth of the left photos
    against their LiDAR (lidar_export), and what it does to the view. On the
    LiDAR points that land, under the pair's move, inside the target photo and
    on its static region (by every geometry checked, so one set of points),
    the source colour is compared with the target photo's where the point
    lands: through the LiDAR's own depth (the geometry's ceiling: what time,
    light and the move leave), through each depth, and through each depth
    rescaled by its per-photo median ratio to the LiDAR (@scale: what a right
    scale alone would buy). Also the depth's own error (AbsRel, delta < 1.25)
    on every kept point, and how far (pixels at --width) each depth sends a
    point from where the LiDAR sends it. Numbers only; no image is written."""
    import cv2
    sys.path.insert(0, str(HERE))
    import pipeline2_carla_v2 as pc
    pairs_dir, lidar_dir = Path(a.pairs_dir), Path(a.lidar_dir)
    calib = json.loads((pairs_dir / "calib.json").read_text())
    tag = pairs_tag(calib)
    lmeta = json.loads((lidar_dir / "export.json").read_text())
    if lmeta.get("pairs_tag") != tag:
        raise SystemExit(f"{lidar_dir} is the LiDAR of other pairs ({lmeta.get('pairs_tag')} vs {tag})")
    depths: Dict[str, Path] = {}
    for spec in a.depth_dirs:
        name, _, d = spec.partition("=")
        if not d:
            name, d = Path(spec).name, spec
        meta = json.loads((Path(d) / "export.json").read_text()) if (Path(d) / "export.json").is_file() else {}
        if meta.get("pairs_tag") not in (None, tag):
            raise SystemExit(f"{d} holds the depth of other pairs (pairs_tag {meta.get('pairs_tag')})")
        depths[name] = Path(d)
    names = list(depths)
    geoms = ["lidar"] + names + [n + "@scale" for n in names]
    per: Dict[str, dict] = {}
    pooled = {g: {"se": [], "z": [], "disp": []} for g in geoms + ["identity"]}
    for stem in sorted(calib["pairs"]):
        lf = lidar_dir / f"{stem}.npz"
        if not lf.is_file():
            continue
        with np.load(lf) as L:
            u, v, z = (np.asarray(L[k], np.float64) for k in ("u", "v", "z"))
        if len(z) < a.min_points:
            continue
        rd = lambda p: cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR),
                                    cv2.COLOR_BGR2RGB)
        src = rd(_left_photo(pairs_dir, stem))
        rp = next(pairs_dir / "right" / f"{stem}{s}" for s in (".jpg", ".jpeg", ".png", ".webp")
                  if (pairs_dir / "right" / f"{stem}{s}").is_file())
        tgt = rd(rp)
        H, W = src.shape[:2]
        flags = cv2.imdecode(np.fromfile(str(pairs_dir / "masks" / f"{stem}.png"), np.uint8),
                             cv2.IMREAD_UNCHANGED)
        K = np.asarray(calib["intrinsics"][stem], np.float64)
        mv = pc.CameraMove.from_camera_json({"move": calib["moves"][stem]})
        R, t = mv.rotation().astype(np.float64), mv.translation().astype(np.float64)
        ui, vi = np.clip(np.rint(u), 0, W - 1).astype(int), np.clip(np.rint(v), 0, H - 1).astype(int)
        cs = (a.color_width / W) if a.color_width else 1.0      # colours at the scoring width
        if cs != 1.0:
            hc = int(round(H * cs))
            src_c = cv2.resize(src, (a.color_width, hc), interpolation=cv2.INTER_AREA)
            tgt_c = cv2.resize(tgt, (a.color_width, hc), interpolation=cv2.INTER_AREA)
        else:
            src_c, tgt_c = src, tgt
        at = lambda img, x, y: _bilinear(img, (x + 0.5) * cs - 0.5, (y + 0.5) * cs - 0.5) / 255.0
        zd, scale = {}, {}
        for n, d in depths.items():
            with np.load(d / f"{stem}.npz") as Z:
                D = np.asarray(Z["depth"], np.float32)
            if D.shape != (H, W):
                raise SystemExit(f"{d}/{stem}.npz is {D.shape}, the photo {H}x{W}")
            zd[n] = np.maximum(D[vi, ui].astype(np.float64), 1e-3)
            scale[n] = float(np.exp(np.median(np.log(z) - np.log(zd[n]))))
        zz = {"lidar": z, **zd, **{n + "@scale": zd[n] * scale[n] for n in names}}
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], 1)
        land, inside = {}, np.ones(len(z), bool)
        for g in geoms:
            Xt = (rays * zz[g][:, None] - t) @ R.T
            ok = Xt[:, 2] > 0.1
            uvt = np.full((len(z), 2), -1.0)
            uvt[ok] = (Xt[ok] @ K.T)[:, :2] / Xt[ok, 2:3]
            ok &= (uvt[:, 0] >= 0) & (uvt[:, 0] <= W - 1) & (uvt[:, 1] >= 0) & (uvt[:, 1] <= H - 1)
            land[g] = uvt
            inside &= ok
        li = np.rint(land["lidar"][inside]).astype(int)
        sel = inside.copy()
        sel[inside] = (flags[li[:, 1], li[:, 0]] & STATIC) > 0
        if sel.sum() < a.min_points:
            continue
        c_src = at(src_c, u[sel], v[sel])
        scene = str(calib["pairs"][stem].get("scene", stem))
        row = {"scene": scene, "points": int(sel.sum()), "points_all": int(len(z)), "depth": {}}
        for n in names:
            r = zd[n] / z
            row["depth"][n] = {"absrel_median": float(np.median(np.abs(r - 1))),
                               "absrel_mean": float(np.mean(np.abs(r - 1))),
                               "delta1": float(np.mean(np.maximum(r, 1 / r) < 1.25)),
                               "scale_to_lidar": scale[n]}
        for g in geoms + ["identity"]:
            uvt = np.stack([u, v], 1)[sel] if g == "identity" else land[g][sel]
            c_t = at(tgt_c, uvt[:, 0], uvt[:, 1])
            se = ((c_src - c_t) ** 2).mean(1)
            rec = {"psnr": float(10 * np.log10(1.0 / max(float(se.mean()), 1e-12))),
                   "mad255": float(np.median(np.abs(c_src - c_t).mean(1)) * 255)}
            pooled[g]["se"].append(se)
            pooled[g]["z"].append(z[sel])
            if g not in ("lidar", "identity"):
                disp = np.linalg.norm(land[g][sel] - land["lidar"][sel], axis=1) * a.width / W
                rec.update({"disp_median_px": float(np.median(disp)),
                            "disp_over_2px": float(np.mean(disp > 2)),
                            "disp_over_5px": float(np.mean(disp > 5))})
                pooled[g]["disp"].append(disp)
            row[g] = rec
        per[stem] = row
    if not per:
        raise SystemExit("depth_check: no pair has enough LiDAR points on the target's static region")
    stems = list(per)
    groups = [per[s]["scene"] for s in stems]
    summary: Dict[str, dict] = {}
    for g in geoms + ["identity"]:
        se, zc = np.concatenate(pooled[g]["se"]), np.concatenate(pooled[g]["z"])
        s = {"psnr_mean_over_pairs": float(np.mean([per[x][g]["psnr"] for x in stems])),
             "mad255_median_over_pairs": float(np.median([per[x][g]["mad255"] for x in stems])),
             "psnr_pooled_by_depth": {f"{lo:g}-{hi:g}m": (float(10 * np.log10(1 / se[(zc >= lo) & (zc < hi)].mean()))
                                                          if ((zc >= lo) & (zc < hi)).any() else None)
                                      for lo, hi in Z_BINS}}
        if pooled[g]["disp"]:
            dp = np.concatenate(pooled[g]["disp"])
            s.update({"disp_median_px": float(np.median(dp)), "disp_over_2px": float(np.mean(dp > 2)),
                      "disp_over_5px": float(np.mean(dp > 5)),
                      "disp_median_px_by_depth": {f"{lo:g}-{hi:g}m": (float(np.median(dp[(zc >= lo) & (zc < hi)]))
                                                                      if ((zc >= lo) & (zc < hi)).any() else None)
                                                  for lo, hi in Z_BINS}})
        if g in names:
            s.update({k: float(np.mean([per[x]["depth"][g][k] for x in stems]))
                      for k in ("absrel_median", "absrel_mean", "delta1")})
            ls = np.log([per[x]["depth"][g]["scale_to_lidar"] for x in stems])
            s["scale_to_lidar_median"] = float(np.exp(np.median(ls)))
            s["scale_to_lidar_spread_log"] = float(np.std(ls))
        summary[g] = s
    paired = {}
    pairs_of = [("lidar", n) for n in names] + [(n + "@scale", n) for n in names] + \
               [(n, "identity") for n in names] + [(n2, n1) for i, n1 in enumerate(names) for n2 in names[i + 1:]]
    for g1, g2 in pairs_of:
        m, lo, hi = _cluster_ci([per[x][g1]["psnr"] - per[x][g2]["psnr"] for x in stems], groups)
        paired[f"{g1} - {g2}"] = {"psnr_diff": m, "ci": [lo, hi]}
    splits = {}
    for tagname, test in (("d1", lambda x: "_d1" in x), ("d3", lambda x: "_d3" in x),
                          ("fl", lambda x: x.endswith("_fl")), ("fr", lambda x: x.endswith("_fr"))):
        ss = [x for x in stems if test(x)]
        if ss:
            splits[tagname] = {"pairs": len(ss), **{g: {"psnr": float(np.mean([per[x][g]["psnr"] for x in ss])),
                                                        **({"disp_median_px": float(np.median([per[x][g]["disp_median_px"] for x in ss]))}
                                                           if g not in ("lidar", "identity") else {})}
                                                    for g in geoms + ["identity"]}}
    res = {"pairs_dir": str(pairs_dir.resolve()), "lidar_dir": str(lidar_dir.resolve()), "pairs_tag": tag,
           "depth_dirs": {n: str(d.resolve()) for n, d in depths.items()}, "width": a.width,
           "color_width": a.color_width or None,
           "n_pairs": len(stems), "n_scenes": len(set(groups)), "summary": summary, "paired": paired,
           "splits": splits, "pairs": per}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"[depth_check] {len(stems)} pairs, {len(set(groups))} scenes; points on the target's static "
          f"region, PSNR there (dB) and the shift each depth adds (px at width {a.width}):")
    for g in geoms + ["identity"]:
        s = summary[g]
        extra = (f"  shift median {s['disp_median_px']:.2f} px, >2 px {s['disp_over_2px']:.2f}, >5 px "
                 f"{s['disp_over_5px']:.2f}" if "disp_median_px" in s else "")
        dep = (f"  AbsRel {s['absrel_median']:.3f} (median per photo), delta1 {s['delta1']:.3f}, scale to "
               f"LiDAR x{s['scale_to_lidar_median']:.3f} (spread {s['scale_to_lidar_spread_log']:.3f} log)"
               if "absrel_median" in s else "")
        print(f"   {g:28s} PSNR {s['psnr_mean_over_pairs']:6.2f} (|RGB| {s['mad255_median_over_pairs']:.1f}/255){extra}{dep}")
        print(f"   {'':28s} by depth " + "  ".join(f"{k} {v:.2f}" for k, v in s["psnr_pooled_by_depth"].items()
                                                    if v is not None))
    for k, v in paired.items():
        print(f"   {k:40s} {v['psnr_diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    for k, v in splits.items():
        print(f"   {k} ({v['pairs']}): " + "  ".join(f"{g} {v[g]['psnr']:.2f}" for g in geoms + ["identity"]))
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  THE PAIRS
# ─────────────────────────────────────────────────────────────────────────────
def excluded_scenes(pairs_dirs: Sequence[str]) -> set:
    """27 Nov: the scenes other pairs folders use (their calib.json "pairs"),
    for --exclude_scenes_from: training pairs made from the rest share no scene
    with those test pairs."""
    names = set()
    for d in pairs_dirs:
        f = Path(d) / "calib.json"
        if not f.is_file():
            raise SystemExit(f"--exclude_scenes_from {d}: no calib.json")
        pairs = json.loads(f.read_text()).get("pairs") or {}
        got = {str(v.get("scene")) for v in pairs.values() if v.get("scene")}
        if not got:
            raise SystemExit(f"{f}: its pairs name no scene")
        names |= got
    return names


def scene_fold(name: str, k: int) -> int:
    """17 Dec: a scene's fold of k, from its name alone (SHA-1, not Python's
    salted hash), so a split is the same on every machine and every run."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:12], 16) % int(k)


def pick_scenes(tabs: Tables, scenes: str = "all", split: Optional[str] = None,
                splits_py: Optional[str] = None) -> List[dict]:
    """The scenes to search: all of them; a comma list or a file of names; or
    --split's list from the devkit's splits.py, read as text (nothing there is
    imported, so the devkit need not be installed)."""
    names = {s["name"]: s for s in tabs.scenes}
    if split:
        if not splits_py:
            raise SystemExit("--split needs --splits_py: the devkit's nuscenes/utils/splits.py")
        import ast
        lists = {t.id: n.value for n in ast.parse(Path(splits_py).read_text()).body
                 if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        if split not in lists:
            raise SystemExit(f"{splits_py} has no list named '{split}'")
        try:
            wanted = [str(v) for v in ast.literal_eval(lists[split])]
        except ValueError:
            raise SystemExit(f"{splits_py}: '{split}' is not a plain list of names")
    elif scenes and scenes != "all":
        p = Path(scenes)
        wanted = p.read_text().split() if p.is_file() else [s for s in scenes.split(",") if s]
    else:
        return sorted(tabs.scenes, key=lambda s: s["name"])
    missing = [n for n in wanted if n not in names]
    if missing:
        print(f"[nuscenes_pairs] {len(missing)} of the {len(wanted)} scenes listed are not in "
              f"{tabs.version}, e.g. {missing[:3]}", flush=True)
    present = [names[n] for n in wanted if n in names]
    if not present:
        raise SystemExit(f"none of the {len(wanted)} scenes listed is in {tabs.version}")
    return sorted(present, key=lambda s: s["name"])


def find_pairs(tabs: Tables, scenes: List[dict], pc, distances: Sequence[float], max_dt: float,
               min_peds: int, per_scene: int, min_gap: float, max_yaw: float,
               max_roll: float, need_files: bool = True,
               camera: str = CAMERA) -> Tuple[List[dict], dict]:
    """The pairs, by the rules in the module's docstring; and why the others
    were not (counts). need_files=False: as if every photo were on disk.
    camera (17 Dec): the ring camera both photos come from."""
    found, why = [], {"few_pedestrians": 0, "no_target_in_time": 0, "turn_or_roll": 0,
                      "not_on_disk": 0}
    for sc in scenes:
        samples = tabs.samples(sc)
        keys = [tabs.keyframes.get(s["token"], {}).get(camera) for s in samples]
        first = next((sd for sd in keys if sd), None)
        if first is None:
            continue
        chain = tabs.chain(first)
        where = {sd["token"]: i for i, sd in enumerate(chain)}
        poses = [tabs.pose(sd) for sd in chain]
        for D in distances:
            taken, last = 0, None
            for k, (s, sd) in enumerate(zip(samples, keys)):
                if taken >= per_scene:
                    break
                if sd is None or sd["token"] not in where:
                    continue
                if last is not None and sd["timestamp"] - last < min_gap * 1e6:
                    continue
                i = where[sd["token"]]
                Rs, ts = poses[i]
                K = tabs.intrinsics(sd)
                hw = (int(sd["height"]), int(sd["width"]))
                n_peds = sum(1 for b in tabs.boxes(tabs.anns.get(s["token"], [])).values()
                             if b["category"].startswith(PEDESTRIAN) and b["visibility"] in VISIBLE
                             and centre_pixel(b, Rs, ts, K, hw) is not None)
                if n_peds < min_peds:
                    why["few_pedestrians"] += 1
                    continue
                j = next((j for j in range(i + 1, len(chain))
                          if np.linalg.norm(poses[j][1] - ts) >= D
                          or chain[j]["timestamp"] - sd["timestamp"] > max_dt * 1e6), None)
                if j is None or chain[j]["timestamp"] - sd["timestamp"] > max_dt * 1e6:
                    why["no_target_in_time"] += 1
                    continue
                move, left = fit_move(Rs, ts, *poses[j], pc)
                if abs(move.yaw_right_deg) > max_yaw or left > max_roll:
                    why["turn_or_roll"] += 1
                    continue
                if need_files and not ((tabs.root / sd["filename"]).is_file()
                                       and (tabs.root / chain[j]["filename"]).is_file()):
                    why["not_on_disk"] += 1
                    continue
                found.append({"stem": f"{sc['name']}_{k:02d}_d{D:g}{STEM_TAG[camera]}",
                              "scene": sc["name"], "camera": camera,
                              "k": k, "D": float(D), "sample": s, "samples": samples,
                              "src": sd, "tgt": chain[j], "move": move, "roll_left": left,
                              "dt": (chain[j]["timestamp"] - sd["timestamp"]) / 1e6,
                              "dist": float(np.linalg.norm(poses[j][1] - ts)),
                              "pedestrians": n_peds, "K": K, "hw": hw})
                taken += 1
                last = sd["timestamp"]
    return found, why


def prep(a) -> dict:
    """[this project's environment] The pairs folder (see the module's docstring)."""
    import cv2
    sys.path.insert(0, str(HERE))
    import pipeline2_carla_v2 as pc
    tabs = Tables(a.dataroot, a.version)
    scenes = pick_scenes(tabs, a.scenes, a.split, a.splits_py)
    only = getattr(a, "scenes_from", None) or []
    if only:                             # 17 Dec: exactly the scenes other pairs folders use
        keep = excluded_scenes(only)
        n0 = len(scenes)
        scenes = [s for s in scenes if s["name"] in keep]
        print(f"[nuscenes_pairs] {len(scenes)} of {n0} scenes kept: those of "
              f"{', '.join(only)}", flush=True)
    fold = getattr(a, "scene_fold", None)
    if fold:                             # 17 Dec: one fold of k, by the scene's name
        k, i = int(fold[0]), int(fold[1])
        if not (k >= 2 and 0 <= i < k):
            raise SystemExit(f"--scene_fold {k} {i}: k >= 2 and 0 <= i < k")
        n0 = len(scenes)
        scenes = [s for s in scenes if scene_fold(s["name"], k) == i]
        print(f"[nuscenes_pairs] fold {i} of {k}: {len(scenes)} of {n0} scenes", flush=True)
    excluded = sorted(excluded_scenes(getattr(a, "exclude_scenes_from", None) or []))
    if excluded:                         # 27 Nov: training pairs share no scene with a test set
        n0 = len(scenes)
        scenes = [s for s in scenes if s["name"] not in set(excluded)]
        print(f"[nuscenes_pairs] {n0 - len(scenes)} of {n0} scenes left out: the pairs of "
              f"{', '.join(a.exclude_scenes_from)} use them", flush=True)
    rules = {k: getattr(a, k) for k in RULES}
    cameras = list(getattr(a, "cameras", None) or [CAMERA])
    bad = [c for c in cameras if c not in CAMERAS]
    if bad or len(set(cameras)) != len(cameras):
        raise SystemExit(f"--cameras {cameras}: each once, from {CAMERAS}")
    args = (tabs, scenes, pc, [float(d) for d in a.distances], a.max_dt, a.min_peds,
            a.per_scene, a.min_gap, a.max_yaw, a.max_roll)

    def find_all(need_files: bool = True) -> Tuple[List[dict], dict]:
        """find_pairs per camera, in --cameras' order; the reasons summed."""
        found, why = [], {}
        for cam in cameras:
            got, w = find_pairs(*args, need_files=need_files, camera=cam)
            found += got
            for k, v in w.items():
                why[k] = why.get(k, 0) + v
        return found, why
    pairs, why = find_all()
    if a.limit and a.limit > 0:
        pairs = pairs[:a.limit]

    def tally(ps: List[dict]) -> dict:
        return {"pairs": len(ps), "scenes_with_pairs": len({p["scene"] for p in ps}),
                "by_distance": {f"{d:g}": sum(1 for p in ps if p["D"] == float(d))
                                for d in a.distances},
                **({"by_camera": {c: sum(1 for p in ps if p["camera"] == c) for c in cameras}}
                   if cameras != [CAMERA] else {})}

    counts = {"version": a.version, "scenes_searched": len(scenes), **tally(pairs),
              "sources_left_out": why, "rules": rules,
              **({"scenes_excluded": {"from": [str(Path(d).resolve()) for d in a.exclude_scenes_from],
                                      "n": len(excluded)}} if excluded else {}),
              **({"scenes_from": [str(Path(d).resolve()) for d in only]} if only else {}),
              **({"scene_fold": [int(fold[0]), int(fold[1])]} if fold else {})}
    print(f"[nuscenes_pairs] {len(pairs)} pairs from {counts['scenes_with_pairs']} of "
          f"{len(scenes)} scenes, by distance {counts['by_distance']}; left out: {why}",
          flush=True)
    if why["not_on_disk"]:
        counts["if_all_on_disk"] = tally(find_all(need_files=False)[0])
        print(f"[nuscenes_pairs] with every photo on disk: {counts['if_all_on_disk']}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    short = [f"{counts[k]} {k.replace('_', ' ')} (the gate is {g})"
             for k, g in (("scenes_with_pairs", getattr(a, "min_scenes", 0) or 0),
                          ("pairs", getattr(a, "min_pairs", 0) or 0)) if counts[k] < g]
    (out / "counts.json").write_text(json.dumps(counts, indent=2))
    if a.counts_only or short:
        if short:
            raise SystemExit(f"[nuscenes_pairs] below the gate: {'; '.join(short)}. Only "
                             f"{out / 'counts.json'} is written; more scenes (blob parts) first")
        return {"counts": counts, "stems": [p["stem"] for p in pairs]}
    if not pairs:
        raise SystemExit("no pair passes the rules: nothing written")
    for d in ("left", "right", "masks"):
        (out / d).mkdir(exist_ok=True)
    calib = {"source": "nuscenes", "version": a.version, "dataroot": str(tabs.root.resolve()),
             "camera": cameras[0] if len(cameras) == 1 else cameras,
             "rules": rules, "counts": counts, "moves": {}, "intrinsics": {},
             "camera_heights_m": {}, "pairs": {},
             "masks": "masks/<stem>.png in the target photo: 2 = the static region (no "
                      "annotated box that moved, at either time), 4 = a still pedestrian's box"}
    for p in pairs:
        stem = p["stem"]
        imgs = []
        for side, sd in (("left", p["src"]), ("right", p["tgt"])):
            src = tabs.root / sd["filename"]
            dst = out / side / f"{stem}{src.suffix.lower()}"
            if not (dst.is_file() and dst.stat().st_size == src.stat().st_size):
                shutil.copyfile(src, dst)
            bgr = cv2.imread(str(dst), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"{src}: unreadable photo")
            imgs.append(bgr[:, :, ::-1])
        Rt, tt = tabs.pose(p["tgt"])
        flags, mstats = pair_masks(tabs.boxes(tabs.anns.get(p["sample"]["token"], [])),
                                   tabs.boxes_at(p["samples"], p["tgt"]), Rt, tt, p["K"],
                                   p["hw"], a.still_m, a.dilate_px)
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), flags)
        lc = lidar_checks(tabs, p["sample"], p["src"], p["move"], p["K"], imgs[0], imgs[1], flags)
        cam_z = float(tabs.get("calibrated_sensor", p["src"]["calibrated_sensor_token"])
                      ["translation"][2])
        h = cam_z - (lc["ground_z_m"] or 0.0)
        calib["moves"][stem] = p["move"].as_dict()
        calib["intrinsics"][stem] = np.round(p["K"], 4).tolist()
        calib["camera_heights_m"][stem] = round(h, 3)
        calib["pairs"][stem] = {
            "scene": p["scene"], "camera": p["camera"], "sample": p["sample"]["token"],
            "source": p["src"]["filename"],
            "target": p["tgt"]["filename"], "target_is_keyframe": bool(p["tgt"]["is_key_frame"]),
            "dt_s": round(p["dt"], 4), "distance_m": round(p["dist"], 4),
            "roll_left_deg": round(p["roll_left"], 4), "pedestrians": p["pedestrians"],
            **mstats, "lidar": lc,
            "camera_height_from": "LiDAR road" if lc["ground_z_m"] is not None else "calibration"}
    dists = [p["dist"] for p in pairs]
    calib["baseline_m"] = round(float(np.median(dists)), 4)     # real_stereo's summary line
    calib["camera_height_m"] = round(float(np.median(list(calib["camera_heights_m"].values()))), 3)
    (out / "calib.json").write_text(json.dumps(calib, indent=2))
    lcs = [v["lidar"] for v in calib["pairs"].values()]
    e = [x["err"] for x in lcs if x["err"] is not None]
    wins = [x["err"] < x["err_inverse"] for x in lcs
            if x["err"] is not None and x["err_inverse"] is not None]
    print(f"[nuscenes_pairs] wrote {len(pairs)} pairs to {out}. LiDAR check: median |RGB| "
          f"{np.median(e) if e else float('nan'):.1f} / 255 with the move, the inverse move worse "
          f"on {sum(wins)} of {len(wins)}; camera height {calib['camera_height_m']} m (median)",
          flush=True)
    return calib


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST: a synthetic nuScenes
# ─────────────────────────────────────────────────────────────────────────────
SKY = np.array([170.0, 190.0, 220.0])


def _synthetic(root: Path, seed: int = 0, side: bool = False) -> dict:
    """A one-scene nuScenes at root (v1.0-mini's layout): CAM_FRONT at 12 Hz and
    LIDAR_TOP at the 2 Hz keyframes for 4 s; a level car at 6.5 m/s turning
    left at 3 deg/s; a textured ground (z = 0) and a wall 45 m ahead; two
    pedestrians standing, one walking across, a parked car and an oncoming
    one. Only the ground and the wall are drawn. Returns what the checks need.
    side (17 Dec): also a CAM_FRONT_LEFT turned 55 deg left, at the same times."""
    import cv2
    rng = np.random.default_rng(seed)
    hw = (360, 640)
    K = np.array([[506.6, 0.0, 326.4], [0.0, 506.6, 186.2], [0.0, 0.0, 1.0]])
    v, om, x0, y0, psi0 = 6.5, math.radians(3.0), 100.0, 50.0, math.radians(20.0)
    fwd = np.array([math.cos(psi0), math.sin(psi0), 0.0])
    lft = np.array([-math.sin(psi0), math.cos(psi0), 0.0])
    start = np.array([x0, y0, 0.0])

    def ego(tau):
        psi = psi0 + om * tau
        return (rot_z(psi), np.array([x0 + v / om * (math.sin(psi) - math.sin(psi0)),
                                      y0 - v / om * (math.cos(psi) - math.cos(psi0)), 0.0]))
    base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # camera axes in ego
    R_cam, t_cam = rot_z(math.radians(0.5)) @ rot_y(math.radians(1.5)) @ base, np.array([1.70, 0.02, 1.52])
    R_lid, t_lid = rot_z(math.radians(-90.0)), np.array([0.94, 0.0, 1.84])
    R_side, t_side = rot_z(math.radians(55.0)) @ rot_y(math.radians(1.0)) @ base, np.array([1.50, 0.49, 1.52])
    wall_p, wall_n = start + 45.0 * fwd, -fwd
    waves = rng.uniform([18, 0.25, 0.25, 0], [40, 0.9, 0.9, 2 * math.pi], (2, 3, 3, 4))

    def tex(a, b, which):
        out = np.full((len(a), 3), 128.0)
        for c in range(3):
            for A, fa, fb, ph in waves[which, c]:
                out[:, c] += A * np.sin(2 * math.pi * (fa * a + fb * b) + ph)
        return np.clip(out, 0, 255)

    def cast(o, d):
        n = len(d)
        tg = np.full(n, np.inf)
        m = d[:, 2] < -1e-9
        tg[m] = -o[2] / d[m, 2]
        tw = np.full(n, np.inf)
        dn = d @ wall_n
        m = dn < -1e-9
        tw[m] = float((wall_p - o) @ wall_n) / dn[m]
        tg[tg <= 0] = np.inf
        tw[tw <= 0] = np.inf
        t = np.minimum(tg, tw)
        hit = np.isfinite(t)
        P = np.zeros((n, 3))
        P[hit] = o + t[hit, None] * d[hit]
        col = np.tile(SKY, (n, 1))
        g, w = hit & (tg <= tw), hit & (tw < tg)
        col[g] = tex(P[g, 0], P[g, 1], 0)
        col[w] = tex((P[w] - wall_p) @ lft, P[w, 2], 1)
        return col, P, hit

    objects = [  # name, category, size [w, l, h], ground point at t = 0, velocity
        # what stays is on the right of the road, what moves on the left, so
        # no moving box hides a still one in the image and the checks are clean
        ("ped_a", "human.pedestrian.adult", [0.6, 0.7, 1.75], start + 30 * fwd - 4.0 * lft, 0 * fwd),
        ("ped_b", "human.pedestrian.adult", [0.6, 0.7, 1.75], start + 34 * fwd - 6.0 * lft, 0 * fwd),
        ("ped_c", "human.pedestrian.adult", [0.6, 0.7, 1.75], start + 22 * fwd + 1.5 * lft, 1.4 * lft),
        ("car_d", "vehicle.car", [1.9, 4.5, 1.5], start + 38 * fwd + 3.5 * lft, -5.0 * fwd),
        ("car_e", "vehicle.car", [1.9, 4.5, 1.5], start + 26 * fwd - 7.5 * lft, 0 * fwd)]
    centre = lambda o, tau: o[3] + o[4] * tau + np.array([0, 0, o[2][2] / 2])
    T0 = 1_532_402_927_000_000
    frames = 49
    taus = [k / 12.0 for k in range(frames)]
    tabs = {n: [] for n in TABLES}
    tabs["sensor"] = [{"token": "s_cam", "channel": CAMERA, "modality": "camera"},
                      {"token": "s_lid", "channel": LIDAR, "modality": "lidar"}]
    if side:
        tabs["sensor"].append({"token": "s_side", "channel": "CAM_FRONT_LEFT", "modality": "camera"})
    tabs["calibrated_sensor"] = [
        {"token": "cs_cam", "sensor_token": "s_cam", "translation": t_cam.tolist(),
         "rotation": R_quat(R_cam), "camera_intrinsic": K.tolist()},
        {"token": "cs_lid", "sensor_token": "s_lid", "translation": t_lid.tolist(),
         "rotation": R_quat(R_lid), "camera_intrinsic": []}]
    if side:
        tabs["calibrated_sensor"].append(
            {"token": "cs_side", "sensor_token": "s_side", "translation": t_side.tolist(),
             "rotation": R_quat(R_side), "camera_intrinsic": K.tolist()})
    tabs["category"] = [{"token": "c_ped", "name": "human.pedestrian.adult", "description": ""},
                        {"token": "c_car", "name": "vehicle.car", "description": ""}]
    tabs["visibility"] = [{"token": "1", "level": "v0-40", "description": ""},
                          {"token": "4", "level": "v80-100", "description": ""}]
    tabs["instance"] = [{"token": f"i_{o[0]}", "category_token": "c_ped" if "ped" in o[0] else "c_car",
                         "nbr_annotations": 9, "first_annotation_token": "",
                         "last_annotation_token": ""} for o in objects]
    keys = list(range(0, frames, 6))
    tabs["scene"] = [{"token": "sc1", "name": "scene-0001", "log_token": "log1",
                      "nbr_samples": len(keys), "first_sample_token": "smp0",
                      "last_sample_token": f"smp{len(keys) - 1}", "description": "synthetic"}]
    for i, k in enumerate(keys):
        ts = T0 + int(round(taus[k] * 1e6)) - 5000          # the LiDAR's time, 5 ms early
        tabs["sample"].append({"token": f"smp{i}", "timestamp": ts, "scene_token": "sc1",
                               "prev": f"smp{i - 1}" if i else "",
                               "next": f"smp{i + 1}" if i + 1 < len(keys) else ""})
        for o in objects:
            tabs["sample_annotation"].append({
                "token": f"a_{o[0]}_{i}", "sample_token": f"smp{i}", "instance_token": f"i_{o[0]}",
                "visibility_token": "4", "attribute_tokens": [], "size": o[2],
                "translation": centre(o, (ts - T0) / 1e6).tolist(), "rotation": R_quat(rot_z(psi0)),
                "prev": "", "next": "", "num_lidar_pts": 10, "num_radar_pts": 0})
    cams, side_cams = [], []
    for d in ("samples/CAM_FRONT", "sweeps/CAM_FRONT", "samples/LIDAR_TOP") + (
            ("samples/CAM_FRONT_LEFT", "sweeps/CAM_FRONT_LEFT") if side else ()):
        (root / d).mkdir(parents=True, exist_ok=True)
    v_, u_ = np.mgrid[0:hw[0], 0:hw[1]]
    rays = np.stack([(u_ - K[0, 2]) / K[0, 0], (v_ - K[1, 2]) / K[1, 1],
                     np.ones(hw)], -1).reshape(-1, 3)
    for k in range(frames):
        Re, te = ego(taus[k])
        Rc, tc = Re @ R_cam, Re @ t_cam + te
        cams.append((Rc, tc))
        key = k % 6 == 0
        name = f"{'samples' if key else 'sweeps'}/CAM_FRONT/f{k:03d}.jpg"
        col, _, _ = cast(tc, rays @ Rc.T)
        cv2.imwrite(str(root / name), col.reshape(hw[0], hw[1], 3)[:, :, ::-1].astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        tabs["ego_pose"].append({"token": f"ep_c{k}", "timestamp": T0 + int(round(taus[k] * 1e6)),
                                 "rotation": R_quat(Re), "translation": te.tolist()})
        tabs["sample_data"].append({
            "token": f"sd_c{k}", "sample_token": f"smp{(k + 5) // 6}", "ego_pose_token": f"ep_c{k}",
            "calibrated_sensor_token": "cs_cam", "timestamp": T0 + int(round(taus[k] * 1e6)),
            "fileformat": "jpg", "is_key_frame": key, "height": hw[0], "width": hw[1],
            "filename": name, "prev": f"sd_c{k - 1}" if k else "",
            "next": f"sd_c{k + 1}" if k + 1 < frames else ""})
        if side:
            Rc, tc = Re @ R_side, Re @ t_side + te
            side_cams.append((Rc, tc))
            name = f"{'samples' if key else 'sweeps'}/CAM_FRONT_LEFT/s{k:03d}.jpg"
            col, _, _ = cast(tc, rays @ Rc.T)
            cv2.imwrite(str(root / name), col.reshape(hw[0], hw[1], 3)[:, :, ::-1].astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            tabs["sample_data"].append({
                "token": f"sd_s{k}", "sample_token": f"smp{(k + 5) // 6}", "ego_pose_token": f"ep_c{k}",
                "calibrated_sensor_token": "cs_side", "timestamp": T0 + int(round(taus[k] * 1e6)),
                "fileformat": "jpg", "is_key_frame": key, "height": hw[0], "width": hw[1],
                "filename": name, "prev": f"sd_s{k - 1}" if k else "",
                "next": f"sd_s{k + 1}" if k + 1 < frames else ""})
    az, el = np.meshgrid(np.radians(np.arange(-70, 70, 0.7)), np.radians(np.arange(-24, 8, 0.6)))
    d_ego = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    for i, k in enumerate(keys):
        ts = T0 + int(round(taus[k] * 1e6)) - 5000
        Re, te = ego((ts - T0) / 1e6)
        Rl, tl = Re @ R_lid, Re @ t_lid + te
        _, P, hit = cast(tl, d_ego @ Re.T)
        pl = (P[hit] - tl) @ Rl
        pts = np.zeros((len(pl), 5), np.float32)
        pts[:, :3] = pl
        name = f"samples/LIDAR_TOP/l{k:03d}.pcd.bin"
        pts.tofile(str(root / name))
        tabs["ego_pose"].append({"token": f"ep_l{i}", "timestamp": ts, "rotation": R_quat(Re),
                                 "translation": te.tolist()})
        tabs["sample_data"].append({
            "token": f"sd_l{i}", "sample_token": f"smp{i}", "ego_pose_token": f"ep_l{i}",
            "calibrated_sensor_token": "cs_lid", "timestamp": ts, "fileformat": "pcd",
            "is_key_frame": True, "height": 0, "width": 0, "filename": name,
            "prev": f"sd_l{i - 1}" if i else "", "next": f"sd_l{i + 1}" if i + 1 < len(keys) else ""})
    (root / "v1.0-mini").mkdir(parents=True, exist_ok=True)
    for n, rows in tabs.items():
        (root / "v1.0-mini" / f"{n}.json").write_text(json.dumps(rows))
    return {"K": K, "hw": hw, "cams": cams, "taus": taus, "keys": keys, "T0": T0,
            "objects": objects, "centre": centre, "cam_z": float(t_cam[2]), "side_cams": side_cams,
            "cast": cast, "rays": rays}


def selftest() -> int:
    import tempfile
    import types
    import cv2
    sys.path.insert(0, str(HERE))
    import pipeline2_carla_v2 as pc
    fails = []

    def check(name, ok, info=""):
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{info}]" if info else ""))
        if not ok:
            fails.append(name)

    print("nuscenes_pairs: rotations and the CameraMove fit")
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        q = rng.normal(size=4)
        R = quat_R(q)
        worst = max(worst, float(np.abs(quat_R(R_quat(R)) - R).max()), abs(np.linalg.det(R) - 1))
    check("quaternions [w, x, y, z] <-> R, 200 random", worst < 1e-9, f"{worst:.1e}")
    half = quat_R(slerp([1, 0, 0, 0], R_quat(rot_z(math.pi / 2)), 0.5))
    check("slerp: halfway to a 90 deg turn is 45 deg", np.abs(half - rot_z(math.pi / 4)).max() < 1e-9)
    worst_ang, worst_left = 0.0, 0.0
    for _ in range(200):
        mv = pc.CameraMove(float(rng.uniform(-20, 20)), float(rng.uniform(-60, 60)),
                           *(float(x) for x in rng.uniform(-5, 5, 3)))
        Rs, ts = quat_R(rng.normal(size=4)), rng.uniform(-50, 50, 3)
        Rt = Rs @ mv.rotation().astype(np.float64).T        # Rt^T Rs = R
        tt = ts + Rs @ mv.translation().astype(np.float64)
        got, left = fit_move(Rs, ts, Rt, tt, pc)
        worst_ang = max(worst_ang, abs(got.pitch_down_deg - mv.pitch_down_deg),
                        abs(got.yaw_right_deg - mv.yaw_right_deg),
                        float(np.abs(got.translation() - mv.translation()).max()))
        worst_left = max(worst_left, left)
    check("fit_move recovers a CameraMove from two camera poses, 200 random", worst_ang < 1e-3
          and worst_left < 1e-3, f"max err {worst_ang:.1e}, rotation left {worst_left:.1e} deg")
    roll = np.array([[math.cos(0.035), -math.sin(0.035), 0], [math.sin(0.035), math.cos(0.035), 0],
                     [0, 0, 1.0]])                          # 2 deg about the optical axis
    _, left = fit_move(np.eye(3), np.zeros(3), roll.T, np.zeros(3), pc)
    check("...and leaves a roll as the rotation left over", abs(left - 2.005) < 0.01, f"{left:.3f} deg")

    print("nuscenes_pairs: a synthetic scene through prep")
    tmp = Path(tempfile.mkdtemp(prefix="nuscenes_pairs_test_"))
    truth = _synthetic(tmp / "nuscenes")
    base = dict(dataroot=str(tmp / "nuscenes"), version="v1.0-mini", scenes="all", split=None,
                splits_py=None, limit=0, counts_only=False, **RULES)
    calib = prep(types.SimpleNamespace(**base, out=str(tmp / "pairs")))
    cams, taus = truth["cams"], truth["taus"]
    want = {}
    for si, ks in enumerate(truth["keys"]):
        if ks not in (0, 24):
            continue
        for D in RULES["distances"]:
            j = next(j for j in range(ks + 1, len(cams)) if np.linalg.norm(cams[j][1] - cams[ks][1]) >= D)
            want[f"scene-0001_{si:02d}_d{D:g}"] = (ks, j)
    got_pairs = calib["pairs"]
    check("the pairs: sources 2 s apart, each distance's first frame far enough",
          set(got_pairs) == set(want) and all(
              got_pairs[s]["target"].endswith(f"f{j:03d}.jpg") for s, (_, j) in want.items()),
          f"{sorted(got_pairs)} -> {[got_pairs[s]['target'] for s in sorted(got_pairs)]}")
    worst_t, worst_left, worst_p = 0.0, 0.0, 0.0
    for s, (ks, j) in want.items():
        (Rs, ts), (Rt, tt) = cams[ks], cams[j]
        mv = pc.CameraMove.from_camera_json({"move": calib["moves"][s]})
        p = rng.uniform(-10, 10, (50, 3)) + np.array([0, 0, 25.0])
        true_q = ((p @ Rs.T + ts) - tt) @ Rt               # straight through the world
        worst_t = max(worst_t, float(np.abs(mv.translation() - Rs.T @ (tt - ts)).max()))
        worst_left = max(worst_left, angle_deg((Rt.T @ Rs) @ mv.rotation().astype(np.float64).T))
        worst_p = max(worst_p, float(np.abs(mv.to_target(p) - true_q).max()))
    check("the moves: the true target camera seen from the source; only a sliver of roll "
          "left (the camera is mounted 1.5 deg down)", worst_t < 1e-3 and worst_left < 0.1
          and worst_p < 0.05, f"translation err {worst_t:.1e} m, rotation left "
          f"{worst_left:.3f} deg, points 25 m out moved within {worst_p:.3f} m")
    lid = [v["lidar"] for v in got_pairs.values()]
    check("the LiDAR check: the move puts the source's colours on the target's",
          all(x["err"] is not None and x["err"] < 12 and x["points"] >= 200 for x in lid),
          [(x["points"], x["err"]) for x in lid])
    check("...and the inverse move does not (the check has power)",
          all(x["err_inverse"] is not None and x["err_inverse"] > 1.5 * x["err"] for x in lid),
          [x["err_inverse"] for x in lid])
    check("camera height: the calibrated camera above the LiDAR's road",
          all(abs(h - truth["cam_z"]) < 0.02 for h in calib["camera_heights_m"].values())
          and all(v["camera_height_from"] == "LiDAR road" for v in got_pairs.values()),
          list(calib["camera_heights_m"].values()))
    objs = {o[0]: o for o in truth["objects"]}
    T0, K, hw = truth["T0"], truth["K"], truth["hw"]
    seen = {"still": 0, "moved": 0, "parked": 0}
    ok_masks = True
    for s, (ks, j) in want.items():
        flags = cv2.imread(str(tmp / "pairs" / "masks" / f"{s}.png"), cv2.IMREAD_UNCHANGED)
        Rt, tt = cams[j]
        t_src = (T0 + int(round(taus[ks] * 1e6)) - 5000 - T0) / 1e6      # the source sample's
        t_tgt = taus[j]
        for name, kind in (("ped_a", "still"), ("ped_b", "still"), ("ped_c", "moved"),
                           ("car_d", "moved"), ("car_e", "parked")):
            o = objs[name]
            for when in ((t_tgt, t_src) if kind == "moved" else (t_tgt,)):
                px = centre_pixel({"center": truth["centre"](o, when)}, Rt, tt, K, hw)
                if px is None:
                    continue
                f = int(flags[px[1], px[0]])
                good = {"still": f & 6 == 6, "moved": f & STATIC == 0,
                        "parked": f & STATIC == STATIC and f & STILL_PERSON == 0}[kind]
                ok_masks &= bool(good)
                seen[kind] += 1
        ok_masks &= flags.shape == hw and int(flags[5, 5]) & STATIC == STATIC
    check("the masks: still people static and marked, what moved cut out where it is and "
          "where it was, a parked car static and unmarked", ok_masks and min(seen.values()) >= 2,
          seen)
    tabs = Tables(str(tmp / "nuscenes"), "v1.0-mini")
    try:
        Tables(str(tmp / "nuscenes"), "v1.0-trainval")
        said = ""
    except SystemExit as e:
        said = str(e)
    check("tables not where --version says: the error names what the folder holds, the tables "
          "found beside it and the archive they come from",
          "v1.0-mini/" in said and f"tables found at {(tmp / 'nuscenes' / 'v1.0-mini').resolve()}" in said
          and "v1.0-trainval_meta.tgz" in said, said.splitlines()[1:3])
    samples = tabs.samples(tabs.scenes[0])
    sweep = next(v for v in want.values() if v[1] % 6)[1]
    b = tabs.boxes_at(samples, tabs.get("sample_data", f"sd_c{sweep}"))["i_ped_c"]
    err = float(np.linalg.norm(b["center"] - truth["centre"](objs["ped_c"], taus[sweep])))
    check("a sweep's boxes are interpolated to its time (a walker on a straight line: exact)",
          err < 1e-6 and not b["one_side"], f"{err:.1e} m at frame {sweep}")
    counted = prep(types.SimpleNamespace(**{**base, "counts_only": True}, out=str(tmp / "counts")))
    check("--counts_only: the same pairs, and no photo written",
          set(counted["stems"]) == set(want) and not (tmp / "counts" / "left").exists()
          and (tmp / "counts" / "counts.json").is_file())
    photo = tmp / "nuscenes" / got_pairs[sorted(want)[0]]["target"]
    photo.rename(photo.with_suffix(".hidden"))
    hid = prep(types.SimpleNamespace(**{**base, "counts_only": True}, out=str(tmp / "hidden")))["counts"]
    photo.with_suffix(".hidden").rename(photo)
    check("a photo not on disk: its pair is left out, and if_all_on_disk counts the pairs as if "
          "it were there (absent when every photo is)",
          hid["sources_left_out"]["not_on_disk"] >= 1
          and hid.get("if_all_on_disk", {}).get("pairs") == len(want)
          and "if_all_on_disk" not in counted["counts"],
          {k: hid.get(k) for k in ("pairs", "if_all_on_disk")})
    bites = {}
    for k, v in (("min_peds", 4), ("max_dt", 0.1), ("max_yaw", 1.0)):
        r = prep(types.SimpleNamespace(**{**base, k: v, "counts_only": True}, out=str(tmp / f"x_{k}")))
        bites[k] = sorted(r["stems"])
    check("the rules bite: 4 pedestrians wanted -> none; 0.1 s -> none; a 1 deg turn -> the 1 m "
          "pairs only", bites["min_peds"] == [] and bites["max_dt"] == []
          and bites["max_yaw"] == sorted(s for s in want if s.endswith("_d1")), bites)
    (tmp / "splits.py").write_text("from nuscenes import NuScenes\nval = ['scene-0001', 'scene-9999']\n"
                                   "train = train_detect + train_track\n")
    picked = [s["name"] for s in pick_scenes(tabs, split="val", splits_py=str(tmp / "splits.py"))]
    try:
        pick_scenes(tabs, split="train", splits_py=str(tmp / "splits.py"))
        refused = False
    except SystemExit:
        refused = True
    check("--split reads the devkit's list as text (no import); a list it cannot read is refused",
          picked == ["scene-0001"] and refused, picked)
    print("nuscenes_pairs: a side camera (17 Dec)")
    tmp2 = Path(tempfile.mkdtemp(prefix="nuscenes_pairs_side_"))
    truth2 = _synthetic(tmp2 / "nuscenes", side=True)
    base2 = {**base, "dataroot": str(tmp2 / "nuscenes"), "min_peds": 0}
    front_again = prep(types.SimpleNamespace(**{**base2, "counts_only": True}, out=str(tmp2 / "front")))
    side_cal = prep(types.SimpleNamespace(**base2, cameras=["CAM_FRONT", "CAM_FRONT_LEFT"],
                                          out=str(tmp2 / "pairs")))
    scams = truth2["side_cams"]
    want2 = {}
    for si, ks in enumerate(truth2["keys"]):
        if ks not in (0, 24):
            continue
        for D in RULES["distances"]:
            j = next(j for j in range(ks + 1, len(scams))
                     if np.linalg.norm(scams[j][1] - scams[ks][1]) >= D)
            want2[f"scene-0001_{si:02d}_d{D:g}_fl"] = (ks, j)
    side_pairs = {s: v for s, v in side_cal["pairs"].items() if v["camera"] == "CAM_FRONT_LEFT"}
    check("--cameras: CAM_FRONT's stems as before, the side camera's tagged _fl, each pair its "
          "camera; CAM_FRONT alone is the default",
          set(side_pairs) == set(want2) and all(side_pairs[s]["target"].endswith(f"s{j:03d}.jpg")
                                               for s, (_, j) in want2.items())
          and {s for s, v in side_cal["pairs"].items() if v["camera"] == CAMERA}
          == set(front_again["stems"]) == set(want)
          and side_cal["camera"] == ["CAM_FRONT", "CAM_FRONT_LEFT"]
          and side_cal["counts"]["by_camera"] == {"CAM_FRONT": len(want), "CAM_FRONT_LEFT": len(want2)},
          sorted(side_pairs))
    worst_t, worst_left, side_share = 0.0, 0.0, 1.0
    for s, (ks, j) in want2.items():
        (Rs, ts), (Rt, tt) = scams[ks], scams[j]
        mv = pc.CameraMove.from_camera_json({"move": side_cal["moves"][s]})
        worst_t = max(worst_t, float(np.abs(mv.translation() - Rs.T @ (tt - ts)).max()))
        worst_left = max(worst_left, angle_deg((Rt.T @ Rs) @ mv.rotation().astype(np.float64).T))
        side_share = min(side_share, mv.tx / float(np.linalg.norm(mv.translation())))
    check("the side camera's move: the forward drive seen as a step to its right (tx most of "
          "the distance, as sin 55 deg), only a sliver of roll left",
          worst_t < 1e-3 and worst_left < 0.1 and 0.75 < side_share < 0.9,
          f"translation err {worst_t:.1e} m, rotation left {worst_left:.3f} deg, "
          f"tx / |t| >= {side_share:.2f}")
    lid2 = [v["lidar"] for v in side_pairs.values()]
    check("...and its LiDAR check: the move fits the side photos, the inverse does not",
          all(x["err"] is not None and x["err"] < 12 and x["err_inverse"] is not None
              and x["err_inverse"] > 1.5 * x["err"] for x in lid2),
          [(x["points"], x["err"], x["err_inverse"]) for x in lid2])
    try:
        prep(types.SimpleNamespace(**{**base2, "counts_only": True},
                                   cameras=["CAM_FRONT_LEFT", "CAM_FRONT_LEFT"], out=str(tmp2 / "twice")))
        refused2 = False
    except SystemExit:
        refused2 = True
    check("a camera named twice is refused", refused2)
    print("nuscenes_pairs: the LiDAR depth and the depth check (18 Dec)")
    uu = np.array([100.0, 101.0, 102.0, 300.0, 103.0])
    vv = np.array([50.0, 51.0, 50.0, 50.0, 52.0])
    zz = np.array([10.0, 10.2, 30.0, 30.0, 12.4])
    kept = occlusion_filter(uu, vv, zz, (200, 400))
    check("occlusion_filter drops a far return beside a near surface, keeps a far one with no "
          "near neighbour and the near ones (within x1.25 or 3 m)",
          kept.tolist() == [True, True, False, True, True], kept.tolist())
    lmeta = lidar_export(types.SimpleNamespace(pairs_dir=str(tmp2 / "pairs"), out=str(tmp2 / "lidar"),
                                               dataroot=None, version=None))
    tag2 = pairs_tag(side_cal)
    for name, factor in (("truth", 1.0), ("x1.2", 1.2)):
        d = tmp2 / f"depth_{name}"
        d.mkdir()
        for stem, rec in side_cal["pairs"].items():
            k = int(Path(rec["source"]).stem[1:])
            Rc, tc = (truth2["side_cams"] if rec["camera"] == "CAM_FRONT_LEFT" else truth2["cams"])[k]
            _c, Pw, hit = truth2["cast"](tc, truth2["rays"] @ Rc.T)
            zc = np.full(len(Pw), 1000.0)
            zc[hit] = ((Pw[hit] - tc) @ Rc)[:, 2]
            np.savez_compressed(d / f"{stem}.npz",
                                depth=(zc.reshape(truth2["hw"]) * factor).astype(np.float16))
        (d / "export.json").write_text(json.dumps({"kind": "depth", "model": name, "pairs_tag": tag2}))
    dc = depth_check(types.SimpleNamespace(
        pairs_dir=str(tmp2 / "pairs"), lidar_dir=str(tmp2 / "lidar"), out=str(tmp2 / "dc.json"),
        depth_dirs=[f"truth={tmp2 / 'depth_truth'}", f"x1.2={tmp2 / 'depth_x1.2'}"], width=512,
        min_points=50, color_width=0))
    S = dc["summary"]
    check("lidar: every pair's keyframe sweep in its left photo, hundreds of points, almost none "
          "dropped as occluded (nothing but ground and a wall is drawn)",
          lmeta["n_written"] == len(side_cal["pairs"]) and lmeta["median_points"] > 200
          and lmeta["median_dropped_as_occluded"] < 0.05 and dc["n_pairs"] == len(side_cal["pairs"]),
          (lmeta["n_written"], lmeta.get("median_points"), lmeta.get("median_dropped_as_occluded")))
    check("depth_check: the ray-cast depth agrees with the LiDAR (AbsRel < 1%), lands where it "
          "lands (< 0.25 px at 512) and matches its colours (within 0.3 dB)",
          S["truth"]["absrel_median"] < 0.01 and S["truth"]["delta1"] > 0.98
          and S["truth"]["disp_median_px"] < 0.25
          and abs(S["truth"]["psnr_mean_over_pairs"] - S["lidar"]["psnr_mean_over_pairs"]) < 0.3,
          (round(S["truth"]["absrel_median"], 4), round(S["truth"]["disp_median_px"], 3),
           round(S["truth"]["psnr_mean_over_pairs"], 2), round(S["lidar"]["psnr_mean_over_pairs"], 2)))
    check("...a depth 20% too far: AbsRel 0.2, scale to the LiDAR 1/1.2, shifted by pixels and "
          "worse in colour; @scale undoes it exactly",
          abs(S["x1.2"]["absrel_median"] - 0.2) < 0.01
          and abs(S["x1.2"]["scale_to_lidar_median"] * 1.2 - 1) < 0.01
          and S["x1.2"]["disp_median_px"] > 1.0 and S["x1.2@scale"]["disp_median_px"] < 0.25
          and dc["paired"]["lidar - x1.2"]["psnr_diff"] > 1.0
          and abs(dc["paired"]["x1.2@scale - x1.2"]["psnr_diff"] - dc["paired"]["lidar - x1.2"]["psnr_diff"]) < 0.3,
          (round(S["x1.2"]["absrel_median"], 4), round(S["x1.2"]["scale_to_lidar_median"], 4),
           round(S["x1.2"]["disp_median_px"], 2), round(dc["paired"]["lidar - x1.2"]["psnr_diff"], 2)))
    try:
        (tmp2 / "lidar_other").mkdir()
        (tmp2 / "lidar_other" / "export.json").write_text(json.dumps({"kind": "lidar", "pairs_tag": "x"}))
        lidar_export(types.SimpleNamespace(pairs_dir=str(tmp2 / "pairs"), out=str(tmp2 / "lidar_other"),
                                           dataroot=None, version=None))
        refused3 = False
    except SystemExit:
        refused3 = True
    check("a LiDAR folder made for other pairs is refused", refused3)
    k3 = scene_fold("scene-0001", 3)
    got_in = prep(types.SimpleNamespace(**{**base2, "counts_only": True}, scene_fold=[3, k3],
                                        out=str(tmp2 / "fold_in")))["stems"]
    got_out = prep(types.SimpleNamespace(**{**base2, "counts_only": True},
                                         scene_fold=[3, (k3 + 1) % 3], out=str(tmp2 / "fold_out")))["stems"]
    got_from = prep(types.SimpleNamespace(**{**base2, "counts_only": True},
                                          scenes_from=[str(tmp2 / "pairs")], out=str(tmp2 / "from")))["stems"]
    (tmp2 / "other").mkdir()
    (tmp2 / "other" / "calib.json").write_text(json.dumps({"pairs": {"x": {"scene": "scene-0777"}}}))
    got_none = prep(types.SimpleNamespace(**{**base2, "counts_only": True},
                                          scenes_from=[str(tmp2 / "other")], out=str(tmp2 / "none")))["stems"]
    check("--scene_fold keeps a scene in its own fold only (SHA-1 of the name, stable); "
          "--scenes_from keeps exactly another folder's scenes",
          set(got_in) == set(front_again["stems"]) and got_out == [] and scene_fold("scene-0001", 3) == k3
          and set(got_from) == set(front_again["stems"]) and got_none == [],
          f"fold {k3} of 3: {len(got_in)} / {len(got_out)}; from: {len(got_from)} / {len(got_none)}")
    files = sorted(p.name for p in (tmp / "pairs" / "left").iterdir())
    check("the folder real_stereo reads: left/ and right/ under the same stems, masks at the "
          "photos' size, one move, intrinsics and height a pair",
          files == sorted(f"{s}.jpg" for s in want)
          and sorted(p.name for p in (tmp / "pairs" / "right").iterdir()) == files
          and set(calib["moves"]) == set(calib["intrinsics"]) == set(want)
          and 0.01 <= calib["baseline_m"] <= 5.0)

    print("real_stereo's placement of a photo on the canvas camera")
    import pipeline2_provenance as pp
    cfg = pp.Config()
    band = pp.default_band(cfg)
    M = pp.photo_on_canvas(K, cfg)
    P = rng.uniform(-8, 8, (100, 3)) + np.array([0, 0, 20.0])
    uv = (P @ K.T)[:, :2] / P[:, 2:3]
    placed = uv @ M[:, :2].T + M[:, 2]
    canon = np.stack([cfg.focal_length * P[:, 0] / P[:, 2] + cfg.cx,
                      cfg.focal_length * P[:, 1] / P[:, 2] + cfg.cy], 1)
    check("a pixel lands where the canvas camera sees its ray", np.abs(placed - canon).max() < 1e-6,
          f"{np.abs(placed - canon).max():.1e} px")
    dot = np.zeros((hw[0], hw[1], 3), np.uint8)
    cy, cx = int(round(K[1, 2])), int(round(K[0, 2]))
    dot[cy - 3:cy + 4, cx - 3:cx + 4] = 255
    canvas, view = pp.place_photo(dot, K, cfg, band)
    yy, xx = np.nonzero(canvas[:, :, 0] > 0)
    w_view = int(view.any(0).sum())
    check("the photo's principal point lands on the canvas centre; its view is the photo's "
          "width at the canvas focal, inside the band",
          abs(float(np.average(xx, weights=canvas[yy, xx, 0])) - cfg.cx) < 0.6
          and abs(float(np.average(yy, weights=canvas[yy, xx, 0])) - cfg.cy) < 0.6
          and abs(w_view - hw[1] * cfg.focal_length / K[0, 0]) < 3
          and not view[:band[0]].any() and not view[band[1]:].any(),
          f"centre ({np.average(xx, weights=canvas[yy, xx, 0]):.2f}, "
          f"{np.average(yy, weights=canvas[yy, xx, 0]):.2f}), view {w_view} px wide")
    flags = np.zeros(hw, np.uint8)
    flags[:, : hw[1] // 2] = STATIC
    flags[cy - 20:cy + 20, cx - 20:cx + 20] |= STILL_PERSON
    fp = tmp / "flags.png"
    cv2.imwrite(str(fp), flags)
    fl = pp._pair_flags(fp, K, cfg)
    check("real_stereo places masks/<stem>.png the same way (bit 2 static, bit 4 still people)",
          fl is not None and bool(fl["static"][int(cfg.cy), int(cfg.cx) - 20])
          and not fl["static"][int(cfg.cy), int(cfg.cx) + 20] and bool(fl["still"][int(cfg.cy), int(cfg.cx)])
          and pp.PAIR_STATIC == STATIC and pp.PAIR_STILL_PERSON == STILL_PERSON)
    print(f"\n{len(fails)} FAILED: {fails}" if fails else "\nALL PASS")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--dataroot", required=True, help="nuScenes' folder (samples/, sweeps/, v1.0-*/)")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--out", required=True)
    p.add_argument("--scenes", default="all", help="all, a comma list, or a file of scene names")
    p.add_argument("--split", default=None, help="a list in the devkit's splits.py: val, mini_val")
    p.add_argument("--splits_py", default=None, help="the devkit's nuscenes/utils/splits.py")
    p.add_argument("--cameras", nargs="+", default=[CAMERA], choices=CAMERAS,
                   help="17 Dec: the ring cameras the pairs come from (default CAM_FRONT; any "
                        "other adds _fl/_fr/_bl/_br/_b to the stem)")
    p.add_argument("--distances", type=float, nargs="+", default=RULES["distances"])
    p.add_argument("--max_dt", type=float, default=RULES["max_dt"])
    p.add_argument("--min_peds", type=int, default=RULES["min_peds"])
    p.add_argument("--per_scene", type=int, default=RULES["per_scene"])
    p.add_argument("--min_gap", type=float, default=RULES["min_gap"])
    p.add_argument("--max_yaw", type=float, default=RULES["max_yaw"])
    p.add_argument("--max_roll", type=float, default=RULES["max_roll"])
    p.add_argument("--still_m", type=float, default=RULES["still_m"])
    p.add_argument("--dilate_px", type=int, default=RULES["dilate_px"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--counts_only", action="store_true")
    p.add_argument("--min_scenes", type=int, default=0,
                   help="stop (exit 1, counts.json only) if fewer scenes give a pair: a chain "
                        "of jobs ends here before any model sees a pair")
    p.add_argument("--min_pairs", type=int, default=0, help="the same for pairs")
    p.add_argument("--exclude_scenes_from", nargs="*", default=[], metavar="PAIRS_DIR",
                   help="27 Nov: leave out every scene these pairs folders use (training pairs "
                        "that share no scene with a test set)")
    p.add_argument("--scenes_from", nargs="*", default=[], metavar="PAIRS_DIR",
                   help="17 Dec: only the scenes these pairs folders use (e.g. the front test "
                        "pairs' scenes for their side cameras)")
    p.add_argument("--scene_fold", type=int, nargs=2, default=None, metavar=("K", "I"),
                   help="17 Dec: only scenes in fold I of K (SHA-1 of the scene's name)")
    p = sub.add_parser("lidar", help="18 Dec: the source keyframe's LiDAR in each pair's left photo")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dataroot", default=None, help="default: the one calib.json records")
    p.add_argument("--version", default=None, help="default: the one calib.json records")
    p = sub.add_parser("depth_check", help="18 Dec: depth maps against the LiDAR, and what they do to the view")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--lidar_dir", required=True, help="nuscenes_pairs.py lidar's output for these pairs")
    p.add_argument("--depth_dirs", nargs="+", required=True, metavar="[NAME=]DIR",
                   help="depth exports (flash3d_carla.py export_depth, depth_refiner.py export)")
    p.add_argument("--out", default=None, help="the JSON (per pair and the summary)")
    p.add_argument("--width", type=int, default=512, help="shifts are given in pixels at this width")
    p.add_argument("--min_points", type=int, default=50)
    p.add_argument("--color_width", type=int, default=512,
                   help="compare colours on the photos resized to this width (real_stereo scores at "
                        "512); 0 = the photos' own size")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.mode == "prep":
        prep(a)
        return 0
    if a.mode == "lidar":
        lidar_export(a)
        return 0
    if a.mode == "depth_check":
        depth_check(a)
        return 0
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
