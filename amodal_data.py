"""
amodal_data.py -- the amodal ground-truth format, and the training targets
built from it.
==========================================================================
Option 3 of the paper plan ("amodal supervision harvested from the
simulator"). For each actor the source photo shows, the collector
(amodal_capture.py) re-renders the SAME simulation frame with everything in
front of that actor removed, from both the source and the target camera. What
that render shows inside the actor's own instance id is its AMODAL appearance:
the whole person or car, including every part another object hid. No real
dataset has this for a crowd of mutually occluding people and vehicles.

This module is deliberately import-light (numpy + cv2 only): the trainer, the
provenance evaluation, the inspector and the tests all read the format through
it, and none of them should need CARLA or torch to do so.

FILE: <sample_dir>/amodal.npz   (np.savez_compressed, no pickled objects)

  format        ()      int32   AMODAL_FORMAT
  meta_json     ()      str     capture settings, per-layer timings, counts
  inst_id       (N,)    int32   the actor's id in src_instance.npy /
                                tgt_instance.npy (CARLA's opaque Unreal object
                                id -- the SAME id in the original maps, the
                                amodal renders and both views)
  cls           (N,)    int8    0 person, 1 vehicle (the simple-label class of
                                the actor's visible pixels; riders count as
                                people, like extract_actor_assets)
  kind          (N,)    int8    0 walker, 1 vehicle actor, 2 parked vehicle
                                (a map object, not a carla.Actor)
  obj_key       (N,)    uint64  carla.Actor.id (kind 0/1) or EnvironmentObject
                                id (kind 2, a 64-bit hash); 0 = matched to
                                nothing. Two ids with one key are one object
                                (a bicycle and its rider).
  layer         (N,)    int16   which re-render captured it
  status        (N,)    int8    STATUS_* below; only STATUS_OK rows are
                                training targets

  and for v in ("src", "tgt"):
  {v}_box       (N,4)   int32   x0, y0, x1, y1 (exclusive) of the AMODAL mask,
                                all -1 when the actor is not in that view
  {v}_amodal_px (N,)    int32   amodal mask area
  {v}_visible_px(N,)    int32   area of the actor in the ORIGINAL frame
  {v}_contain   (N,)    float32 |visible & amodal| / |visible| -- 1.0 means the
                                original visible pixels all lie inside the
                                amodal mask, as they must (the QA that the
                                instance id was matched to the right object)
  {v}_agree_psnr(N,)    float32 PSNR of the re-render against the original on
                                the visible pixels (nan if none). Low values
                                mean the actor moved or was re-lit between
                                the two renders (a removed occluder also takes
                                its shadow with it)
  {v}_residual  (N,)    float32 pixels still in front of the actor after the
                                removal, / amodal area (something the
                                collector could not hide)
  {v}_off       (N+1,)  int64   pixel offsets into the flat arrays below
  {v}_rgb       (P,3)   uint8   crop pixels, row-major per box
  {v}_mask      (P,)    bool    amodal mask inside the box
  {v}_depth     (P,)    float16 depth of the re-render inside the box (metres)

  OPTIONAL, written by captures from 2026-10-30 on (older files lack them;
  check with has_band_qa). The band QA: on val, 39% of "hidden" person pixels
  were a 1-2 px rim where the re-render draws the actor wider than the
  original photo, with nothing in front (amodal_strategy.md, B2).
  {v}_hidden_px (N,)    int32   |amodal & ~visible|
  {v}_band_px   (N,)    int32   hidden pixels where the ORIGINAL frame shows
                                nothing nearer than the re-rendered actor
                                (depth >= its depth - BAND_ABS_TOL - BAND_REL_TOL
                                * depth, the tolerance of the evaluation's
                                band label) or shows ground or sky, which are
                                never removed. Not an occlusion: the rim.
  {v}_band_edge_px (N,) int32   ...of them within BAND_EDGE_PX of the visible
                                mask (square neighbourhood)

"Visible" throughout means visible in the ORIGINAL frame of that view.
"Hidden" = amodal minus visible: the part another object covered.
"Strictly hidden" = hidden minus band (strict_hidden_fraction).
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

AMODAL_FILE = "amodal.npz"
AMODAL_FORMAT = 1
VIEWS = ("src", "tgt")

# Hard failures only. Soft quality (agreement, residual occluders) is
# recorded as numbers and judged by AmodalGate at load time, so thresholds can
# change without recollecting.
STATUS_OK = 0
STATUS_ID_MISMATCH = 1      # visible pixels not inside the re-rendered mask
STATUS_NOT_RENDERED = 2     # the id never appeared in its layer's render
STATUS_NO_MATCH = 3         # no carla object could be matched to the id, so
                            # it was never isolated (views left empty)
STATUS_NAMES = {STATUS_OK: "ok", STATUS_ID_MISMATCH: "id_mismatch",
                STATUS_NOT_RENDERED: "not_rendered", STATUS_NO_MATCH: "no_match"}

CLS_PERSON, CLS_VEHICLE = 0, 1
KIND_WALKER, KIND_VEHICLE, KIND_PARKED = 0, 1, 2

# Band QA (see the file note). The tolerance is classify_actor_pixels' in
# pipeline2_provenance, so the capture's band and the evaluation's label 4
# agree except where ground or sky is nearer by more than it.
BAND_ABS_TOL, BAND_REL_TOL = 0.15, 0.03
BAND_EDGE_PX = 2
BAND_QA_KEYS = ("hidden_px", "band_px", "band_edge_px")


# ─────────────────────────────────────────────────────────────────────────────
#  WRITE
# ─────────────────────────────────────────────────────────────────────────────
def empty_view_record() -> dict:
    """Per-view record for an actor that is not in that view."""
    return dict(box=(-1, -1, -1, -1), rgb=None, mask=None, depth=None,
                amodal_px=0, visible_px=0, contain=1.0,
                agree_psnr=float("nan"), residual=0.0,
                hidden_px=0, band_px=0, band_edge_px=0)


def save_amodal(path, members: List[dict], meta: dict) -> None:
    """members: dicts with inst_id, cls, kind, obj_key, layer, status and
    "src"/"tgt" view records (see empty_view_record; rgb (h,w,3) uint8,
    mask (h,w) bool, depth (h,w) float, all the box's size).

    Written to a temp name and renamed, so a crash never leaves a truncated
    amodal.npz that a loader would half-read."""
    path = Path(path)
    N = len(members)
    out = dict(
        format=np.int32(AMODAL_FORMAT),
        meta_json=np.array(json.dumps(meta)),
        inst_id=np.array([m["inst_id"] for m in members], np.int32).reshape(N),
        cls=np.array([m["cls"] for m in members], np.int8).reshape(N),
        kind=np.array([m["kind"] for m in members], np.int8).reshape(N),
        obj_key=np.array([max(0, int(m["obj_key"])) for m in members], np.uint64).reshape(N),
        layer=np.array([m["layer"] for m in members], np.int16).reshape(N),
        status=np.array([m["status"] for m in members], np.int8).reshape(N),
    )
    for v in VIEWS:
        boxes, off = [], [0]
        rgbs, masks, depths = [], [], []
        scal = {k: [] for k in ("amodal_px", "visible_px", "contain",
                                "agree_psnr", "residual")}
        for m in members:
            r = m[v]
            x0, y0, x1, y1 = (int(c) for c in r["box"])
            if r["mask"] is None or x1 <= x0 or y1 <= y0:
                boxes.append((-1, -1, -1, -1))
                off.append(off[-1])
            else:
                h, w = y1 - y0, x1 - x0
                if r["mask"].shape != (h, w) or r["rgb"].shape != (h, w, 3):
                    raise ValueError(f"crop shape {r['mask'].shape}/{r['rgb'].shape} "
                                     f"does not match box {r['box']}")
                boxes.append((x0, y0, x1, y1))
                rgbs.append(r["rgb"].reshape(-1, 3).astype(np.uint8))
                masks.append(r["mask"].reshape(-1).astype(bool))
                depths.append(r["depth"].reshape(-1).astype(np.float16))
                off.append(off[-1] + h * w)
            for k in scal:
                scal[k].append(r[k])
        out[f"{v}_box"] = np.array(boxes, np.int32).reshape(N, 4)
        out[f"{v}_off"] = np.array(off, np.int64)
        out[f"{v}_rgb"] = (np.concatenate(rgbs) if rgbs else np.zeros((0, 3), np.uint8))
        out[f"{v}_mask"] = (np.concatenate(masks) if masks else np.zeros((0,), bool))
        out[f"{v}_depth"] = (np.concatenate(depths) if depths else np.zeros((0,), np.float16))
        out[f"{v}_amodal_px"] = np.array(scal["amodal_px"], np.int32).reshape(N)
        out[f"{v}_visible_px"] = np.array(scal["visible_px"], np.int32).reshape(N)
        for k in ("contain", "agree_psnr", "residual"):
            out[f"{v}_{k}"] = np.array(scal[k], np.float32).reshape(N)
        # the band QA only when every record carries it (older callers don't)
        if all(k in m[v] for m in members for k in BAND_QA_KEYS):
            for k in BAND_QA_KEYS:
                out[f"{v}_{k}"] = np.array([m[v][k] for m in members], np.int32).reshape(N)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)


# ─────────────────────────────────────────────────────────────────────────────
#  READ
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AmodalRecord:
    """One sample's amodal.npz, fully in memory (a few hundred KB)."""
    arrays: Dict[str, np.ndarray]
    meta: dict

    @property
    def n(self) -> int:
        return int(self.arrays["inst_id"].shape[0])

    def __getitem__(self, k: str) -> np.ndarray:
        return self.arrays[k]

    def index_of(self, inst_id: int) -> Optional[int]:
        hits = np.nonzero(self.arrays["inst_id"] == int(inst_id))[0]
        return int(hits[0]) if hits.size else None

    def ok(self, i: int) -> bool:
        return int(self.arrays["status"][i]) == STATUS_OK

    def has_view(self, i: int, view: str) -> bool:
        return int(self.arrays[f"{view}_box"][i, 0]) >= 0

    def crop(self, i: int, view: str) -> Optional[Tuple[Tuple[int, int, int, int],
                                                         np.ndarray, np.ndarray,
                                                         np.ndarray]]:
        """(box, rgb (h,w,3) uint8, mask (h,w) bool, depth (h,w) float32) or
        None when the actor is not in that view."""
        if not self.has_view(i, view):
            return None
        x0, y0, x1, y1 = (int(c) for c in self.arrays[f"{view}_box"][i])
        h, w = y1 - y0, x1 - x0
        a, b = int(self.arrays[f"{view}_off"][i]), int(self.arrays[f"{view}_off"][i + 1])
        rgb = self.arrays[f"{view}_rgb"][a:b].reshape(h, w, 3)
        mask = self.arrays[f"{view}_mask"][a:b].reshape(h, w)
        depth = self.arrays[f"{view}_depth"][a:b].reshape(h, w).astype(np.float32)
        return (x0, y0, x1, y1), rgb, mask, depth

    def full_mask(self, i: int, view: str, H: int, W: int) -> np.ndarray:
        """The amodal mask painted into an (H, W) frame."""
        out = np.zeros((H, W), bool)
        c = self.crop(i, view)
        if c is not None:
            (x0, y0, x1, y1), _rgb, mask, _d = c
            out[y0:y1, x0:x1] = mask
        return out


def load_amodal(path) -> AmodalRecord:
    """Read an amodal.npz (a sample dir is accepted too)."""
    path = Path(path)
    if path.is_dir():
        path = path / AMODAL_FILE
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    fmt = int(arrays.get("format", -1))
    if fmt != AMODAL_FORMAT:
        raise ValueError(f"{path}: amodal format {fmt}, this code reads {AMODAL_FORMAT}")
    meta = json.loads(str(arrays.pop("meta_json")))
    return AmodalRecord(arrays=arrays, meta=meta)


def has_amodal(sample_dir) -> bool:
    return (Path(sample_dir) / AMODAL_FILE).is_file()


# ─────────────────────────────────────────────────────────────────────────────
#  QUALITY GATE
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AmodalGate:
    """Which captured actors are trustworthy enough to be targets. The
    collector records the evidence; the trainer applies the gate, so the
    thresholds can be tightened without recollecting."""
    min_contain: float = 0.90
    min_agree_psnr: float = 24.0     # on the visible part, dB
    max_residual: float = 0.03
    min_amodal_px: int = 80          # extract_actor_assets drops < 80 px too
    # Optional: drop an actor whose hidden part is more than this share band
    # (band_fraction). None = off, as for every caller before the band QA;
    # records without the QA always pass it.
    max_band_frac: Optional[float] = None

    def usable(self, rec: AmodalRecord, i: int, view: str) -> bool:
        a = rec.arrays
        if int(a["status"][i]) != STATUS_OK or not rec.has_view(i, view):
            return False
        if int(a[f"{view}_amodal_px"][i]) < self.min_amodal_px:
            return False
        if float(a[f"{view}_residual"][i]) > self.max_residual:
            return False
        if int(a[f"{view}_visible_px"][i]) > 0:
            if float(a[f"{view}_contain"][i]) < self.min_contain:
                return False
            p = float(a[f"{view}_agree_psnr"][i])
            if np.isfinite(p) and p < self.min_agree_psnr:
                return False
        if self.max_band_frac is not None:
            b = band_fraction(rec, i, view)
            if np.isfinite(b) and b > self.max_band_frac:
                return False
        return True


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING TARGETS
# ─────────────────────────────────────────────────────────────────────────────
def _resize(arr: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    import cv2
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    if arr.dtype == bool:
        return cv2.resize(arr.astype(np.uint8), (size, size),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return cv2.resize(arr, (size, size), interpolation=interp)


def encoder_target(rec: AmodalRecord, i: int, visible_src: np.ndarray,
                   crop_res: int) -> Optional[dict]:
    """Target for the asset code's amodal decoder: the actor's WHOLE
    appearance in the source view, in the frame of its amodal box.

    visible_src: (H, W) bool, the actor's visible pixels in the source photo
    (what extract_actor_assets cropped). Returns
      rgb    (3, R, R) float32 [-1, 1]   amodal appearance
      mask   (1, R, R) float32 {0, 1}    amodal mask
      hidden (1, R, R) float32 {0, 1}    amodal AND NOT visible: the part the
                                         photo never showed -- what this
                                         supervision exists for
      geom   (5,) float32                the VISIBLE box inside the amodal box
                                         (x0, y0, x1, y1 as fractions) and
                                         log(w/h) of the amodal box. The decoder
                                         gets it, the encoder does not: it says
                                         where the observed part sits and the
                                         box's shape, so the code only has to
                                         carry appearance.
    or None when the actor has no usable source-view record."""
    c = rec.crop(i, "src")
    if c is None:
        return None
    (x0, y0, x1, y1), rgb, mask, _d = c
    vis = visible_src[y0:y1, x0:x1]
    hidden = mask & ~vis
    ys, xs = np.nonzero(visible_src)
    if ys.size == 0:
        return None
    w, h = float(x1 - x0), float(y1 - y0)
    geom = np.clip(np.array([(xs.min() - x0) / w, (ys.min() - y0) / h,
                             (xs.max() + 1 - x0) / w, (ys.max() + 1 - y0) / h],
                            np.float32), -0.5, 1.5)
    geom = np.append(geom, np.float32(np.log(w / h))).astype(np.float32)
    rgb_r = _resize(rgb, crop_res).astype(np.float32) / 127.5 - 1.0
    return dict(rgb=rgb_r.transpose(2, 0, 1).copy(),
                mask=_resize(mask, crop_res)[None].astype(np.float32),
                hidden=_resize(hidden, crop_res)[None].astype(np.float32),
                geom=geom)


def target_view_target(rec: AmodalRecord, i: int, visible_tgt: np.ndarray,
                       crop_res: int) -> Optional[dict]:
    """The same actor's WHOLE appearance in the TARGET view, in the frame of
    its target-view amodal box -- for decoding the SOURCE code at the new
    viewpoint ("one code, the whole actor, any view"). Same keys as
    encoder_target; geom is (0, 0, 1, 1, log w/h): there is no observed part
    to anchor on, the box and the camera move are all the decoder gets.
    `hidden` = amodal minus visible in the real target frame (reported, not
    used to weight: at the target view every pixel is new to the code)."""
    c = rec.crop(i, "tgt")
    if c is None:
        return None
    (x0, y0, x1, y1), rgb, mask, _d = c
    w, h = float(x1 - x0), float(y1 - y0)
    hidden = mask & ~visible_tgt[y0:y1, x0:x1]
    rgb_r = _resize(rgb, crop_res).astype(np.float32) / 127.5 - 1.0
    return dict(rgb=rgb_r.transpose(2, 0, 1).copy(),
                mask=_resize(mask, crop_res)[None].astype(np.float32),
                hidden=_resize(hidden, crop_res)[None].astype(np.float32),
                geom=np.array([0.0, 0.0, 1.0, 1.0, np.log(w / h)], np.float32))


def target_view_composite(rec: AmodalRecord, i: int, tgt_rgb: np.ndarray,
                          tgt_instance: np.ndarray) -> Optional[dict]:
    """The target view with ONE actor brought to the front: its amodal
    re-render pasted over the real target frame. This is the counterfactual
    "nothing in front of actor i" image, and it is a real image of the scene
    everywhere except where actor i's occluders were.

      image    (H, W, 3) uint8
      amodal   (H, W) bool   actor i's full mask in the target view
      hidden   (H, W) bool   amodal AND NOT visible in the real target frame:
                             pixels ONLY this data can supervise
    """
    c = rec.crop(i, "tgt")
    if c is None:
        return None
    (x0, y0, x1, y1), rgb, mask, _d = c
    H, W = tgt_rgb.shape[:2]
    image = tgt_rgb.copy()
    region = image[y0:y1, x0:x1]
    region[mask] = rgb[mask]
    amodal = np.zeros((H, W), bool)
    amodal[y0:y1, x0:x1] = mask
    visible = tgt_instance == int(rec["inst_id"][i])
    return dict(image=image, amodal=amodal, hidden=amodal & ~visible)


def hidden_fraction(rec: AmodalRecord, i: int, view: str) -> float:
    """1 - visible/amodal: how much of the actor that view's ORIGINAL frame
    hid. The source-view number is the stratification the amodal claim needs
    (eval_identity used the target view's)."""
    amo = int(rec[f"{view}_amodal_px"][i])
    if amo <= 0:
        return float("nan")
    return float(max(0.0, 1.0 - rec[f"{view}_visible_px"][i] / amo))


def has_band_qa(rec: AmodalRecord, view: str = "src") -> bool:
    return f"{view}_band_px" in rec.arrays


def strict_hidden_fraction(rec: AmodalRecord, i: int, view: str) -> float:
    """(hidden - band) / amodal: the share something in front really hid.
    nan for records without the band QA. For a small person the 1-2 px rim
    alone can pass 20%, so selections by "at least 20% hidden" use this."""
    amo = int(rec[f"{view}_amodal_px"][i])
    if amo <= 0 or not has_band_qa(rec, view):
        return float("nan")
    return float(max(0, int(rec[f"{view}_hidden_px"][i]) - int(rec[f"{view}_band_px"][i])) / amo)


def band_fraction(rec: AmodalRecord, i: int, view: str) -> float:
    """band / hidden: how much of the actor's "hidden" part is the rim. nan
    without the QA or without hidden pixels."""
    if not has_band_qa(rec, view):
        return float("nan")
    hid = int(rec[f"{view}_hidden_px"][i])
    return float(rec[f"{view}_band_px"][i]) / hid if hid > 0 else float("nan")


def summarize(rec: AmodalRecord, gate: Optional[AmodalGate] = None) -> dict:
    """Counts for the inspector / audit."""
    gate = gate or AmodalGate()
    st = rec["status"]
    out = {"n": rec.n, "layers": int(rec["layer"].max() + 1) if rec.n else 0}
    for code, name in STATUS_NAMES.items():
        out[f"status_{name}"] = int((st == code).sum())
    for v in VIEWS:
        use = [i for i in range(rec.n) if gate.usable(rec, i, v)]
        out[f"{v}_usable"] = len(use)
        hf = [hidden_fraction(rec, i, v) for i in use]
        out[f"{v}_hidden_frac_mean"] = float(np.mean(hf)) if hf else float("nan")
        out[f"{v}_occluded_usable"] = int(sum(h > 0.1 for h in hf))
        if has_band_qa(rec, v):
            sh = [strict_hidden_fraction(rec, i, v) for i in use]
            out[f"{v}_strict_hidden_frac_mean"] = float(np.mean(sh)) if sh else float("nan")
            out[f"{v}_hid20_strict_usable"] = int(sum(h >= 0.2 for h in sh))
            hid = int(sum(int(rec[f"{v}_hidden_px"][i]) for i in use))
            out[f"{v}_band_share"] = (float(sum(int(rec[f"{v}_band_px"][i]) for i in use)) / hid
                                      if hid else float("nan"))
    return out
