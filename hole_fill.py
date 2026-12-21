"""HOLE FILL (Track 2; 18 Dec 2026, plan GEOMETRY -> FILL).

WHY. The 18 Dec depth checks (plan GEOMETRY, RESULT 18 Dec) put a ceiling on
geometry: even the LiDAR's own depth scores only +0.69 dB over UniDepth at the
static points, and blur wins real-pair PSNR. A gain the eye can see on real
photos has to come from the pixels the camera never saw: the holes of the
+seen views (12.5% of a side view) and their seams. RS1 fills them with a
refiner trained mostly on CARLA; on the Queen St photos its holes held 0.40-0.44
of the photo's detail against GEN3C's 0.75. This tool asks whether a strong
prior trained on real photos fills the SAME holes better, with every camera
pixel left exactly as it is.

MODES
  fill   a real_stereo run made with --keep_seen -> <out>/<pid>_<name>.png: the
         run's seen render with its holes filled by --fill:
           telea  cv2 Telea, radius 5, as real_stereo's seen_inpaint. A check:
                  it must give back <pid>_seen_inpaint.png to the bit.
           lama   big-lama, TorchScript (--lama_model), on the band.
           sdxl   SDXL inpainting 0.1 (diffusers, --sdxl_model), the band
                  resized to ~1 MP (768 x 1344 for the 288 x 512 band, an SDXL
                  training size), brought back by area resize; its colours
                  matched to the camera's on a 4 px ring outside the mask (one
                  median offset per channel: the VAE's drift).
           lama_sdxl  LaMa's fill as SDXL's start (SDEdit; added 18 Dec after
                  LaMa's val score): SDXL re-draws the mask from LaMa's fill
                  noised to --strength (required), so the layout stays LaMa's and
                  the texture is SDXL's. Name lama_sdxl<strength x 100>.
           mix    no model (added 19 Dec, after the FILL rule closed FILL): two
                  finished views of the same holes mixed by frequency, the
                  layout of --low (a Gaussian low-pass, --sigma px) and the
                  texture of --high (what its own low-pass leaves):
                  G(low) + high - G(high). E.g. LaMa's layout, RS1's texture.
                  Name mix_<low's name>.
         --obj_aware: people and vehicles touching a hole join the mask the prior
         fills (Mask2Former on the run's seen_inpaint), so it continues the
         background behind them instead of smearing them into the hole. Only
         hole pixels are ever written: the objects come back from the copy.
         A finished fill with the same parameters is not redone.
  score  views from runs or fill folders, scored as real_stereo scores them
         (all, dis, people, static, static_people, lpips, vgg) plus four hole
         rows:
           hole_detail      Laplacian energy of the luma inside the holes
                            (eroded 2 px, so no seam pixel counts) over the
                            target's there, clipped to [0, 2]: 1 = as sharp as
                            the photo (pipeline2_controlnet.sharpness_ratio);
           hole_detail_err  |ln| of that ratio (unclipped, capped at ln 16):
                            0 = the photo's own detail; blur and noise both
                            score high;
           hole_lpips       the calibrated LPIPS map averaged over the holes;
           hole_vgg         the uncalibrated VGG distance over the holes.
         Each view is paired with each --bases view by pair id, scenes
         resampled (real_stereo's _cluster_bootstrap_ci: 5000 draws, seed 0),
         and the FILL rule (RULE below, declared 18 Dec before any fill
         existed) is read for every fill-folder view against --rule_base.
         Rows of a view that is also in the reference run's real_stereo.json
         must reproduce the file's (else the job stops); other runs' rows are
         checked and reported.
  sheet  one PNG per pair for the user's own eyes: the band of the target (its
         holes outlined) beside each view, for the --n pairs with the largest
         hole shares, one per scene. Nothing here reads them back.
  verdict  the side test (plan REAL-SIDE, R4; SIDE_TEST below, added 19 Dec)
         read on a score JSON of the test pairs: each hypothesis's rows with
         scene-resampled CIs and two-sided p, Holm over the family, and which
         hold; beside them, rows reported as found (no claim) and the d1 / d3
         splits. Its means must equal the score's own paired means. With
         SIDE_TEST_DECLARED unset it is a dry run, not the test.
  selftest  synthetic arrays and stand-in models, no download.

THE HOLES are the reference run's own, rebuilt from its PNGs: a pixel is a hole
where the run's seen_inpaint or any <model>+seen view differs from
<pid>_seen.png (each of those changes only the holes). Inside the band and the
target's view the count must equal real_stereo.json's shares["dis"] exactly, or
the pair is left out (more than 2% left out stops the job). Views from other
runs share these holes only if those runs lifted the same depth: score stops on
a run whose shares differ.

Numbers only: nothing here shows a photo to anyone. The views stay where the run
put them (Sol for nuScenes).
"""

import argparse
import hashlib
import json
import logging
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("hole_fill")

TELEA_RADIUS = 5            # real_stereo's seen_inpaint
DETAIL_ERODE = 2            # px kept off the hole's edge for the detail rows
DETAIL_ERR_CAP = math.log(16.0)
MIN_HOLE_PX = 64            # as real_stereo's extra rows
MAX_LEFT_OUT = 0.02         # pairs whose holes cannot be rebuilt: more stops the job
OBJ_TOUCH_PX = 2            # an object this close to a hole is its occluder
OBJ_GROW_PX = 3             # its mask grown this much before it joins the fill mask
OBJ_LABELS = (1, 2)         # SceneParser: 1 person/rider, 2 vehicle
RING_PX = 4                 # sdxl colour match: the ring outside the mask
SDXL_PX = 1024 * 1024       # sdxl working size (pixels), sides multiples of 64
SDXL_PROMPT = "a photograph of a city street, photorealistic, natural light, sharp detail"
SDXL_NEGATIVE = ("person, people, pedestrian, car, vehicle, text, watermark, blurry, "
                 "painting, cartoon, smooth, low quality")
FILLS = ("telea", "lama", "sdxl", "lama_sdxl", "mix")
SCORE_KEYS = ("all", "dis", "people", "static", "static_people", "lpips", "vgg",
              "hole_detail", "hole_detail_err", "hole_lpips", "hole_vgg")
CHECK_KEYS = ("all", "dis", "people", "static", "static_people", "lpips", "vgg")
_LAPLACE = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])

# THE FILL RULE (plan FILL, declared 18 Dec 2026 before any fill existed): a fill
# view against RS1+seen on the same holes, side val, scenes resampled. Each row:
# (key, test, bound). "ci_below": the CI's upper end < bound; "at_least" /
# "at_most": the mean difference (fill - base) against the bound.
RULE = (("hole_lpips", "ci_below", 0.0),         # (a) perceptually closer in the holes
        ("hole_detail_err", "at_most", 0.10),    # (b) no win by blur: detail no further off
        ("dis", "at_least", -0.50),              # (c) guards: distortion costs the eye cannot see
        ("all", "at_least", -0.10),
        ("people", "at_least", -0.10),
        ("lpips", "at_most", 0.002))

# THE SIDE TEST (plan REAL-SIDE, R4): drafted 19 Dec 2026, before any test pair was
# built or scored, and declared by the user as drafted on 19 Dec 2026 (18:08 IST),
# before the test pairs' first use. Nothing below changes after it.
# A hypothesis: (id, view a, view b, ((row, side), ...), guard). side +1 wants
# a - b > 0 and -1 wants a - b < 0. Two rows make an intersection-union test:
# both must hold, and its p is the larger of the two. guard (row, bound): the
# mean of a - b on that row must be at most bound. p is two-sided, from
# real_stereo's scene bootstrap (5000 draws, seed 0; the CI at the outer order
# statistics, so it excludes 0 exactly when p < 0.05); Holm over the family. A
# hypothesis holds when its Holm p < SIDE_TEST_ALPHA, every row's mean is on its
# side, its guard holds, and each row has at least ACTOR_CLUSTER_MIN_FRAMES
# (pipeline2_provenance: 30) scenes.
SIDE_TEST_DECLARED: Optional[str] = "2026-12-19"
SIDE_TEST = (
    ("H1", "a1", "a2", (("people", +1),), None),                  # C1 on real photos (raw views)
    ("H2", "mix_lama", "rs1", (("hole_lpips", -1), ("dis", +1)),  # the hole completion, both ends,
     ("hole_detail_err", 0.10)),                                  # and not won by blur
    ("H3", "mix_lama", "re10k", (("all", +1),), None),            # Flash3D RE10K at equal input (+seen)
    ("H4", "mix_lama", "re10k_raw", (("lpips", -1),), None))      # Flash3D RE10K's own output
SIDE_TEST_ALPHA = 0.05
# Reported beside the verdict as found: no claim, no correction.
SIDE_TEST_REPORT = (
    ("mix_lama", "re10k_raw", "all"), ("mix_lama", "re10k_raw", "dis"),
    ("mix_lama", "re10k_raw", "people"), ("mix_lama", "re10k_raw", "static_people"),
    ("mix_lama", "run1_raw", "all"), ("mix_lama", "run1", "all"),
    ("mix_lama", "telea", "all"), ("mix_lama", "telea", "dis"),
    ("mix_lama", "lama", "dis"), ("mix_lama", "lama", "hole_lpips"),
    ("rs1", "re10k_raw", "all"), ("rs1_raw", "re10k_raw", "all"),
    ("m8", "telea", "dis"), ("m8", "re10k_raw", "all"), ("m8_raw", "re10k_raw", "all"),
    ("mix_m8", "rs1", "dis"), ("mix_m8", "rs1", "hole_lpips"),
    ("a1", "a2", "all"), ("a1", "a2", "static_people"), ("a1", "a2", "lpips"))


# ── images and runs ──────────────────────────────────────────────────────────
def imread(p) -> Optional[np.ndarray]:
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if bgr is None else np.ascontiguousarray(bgr[:, :, ::-1])


def imwrite(p, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(p), np.ascontiguousarray(rgb[:, :, ::-1])):
        raise SystemExit(f"could not write {p}")


class Run:
    """A real_stereo output folder made with --keep_seen: its JSON and PNGs."""

    def __init__(self, d):
        self.dir = Path(d)
        f = self.dir / "real_stereo.json"
        if not f.is_file():
            raise SystemExit(f"{self.dir}: no real_stereo.json")
        self.meta = json.loads(f.read_text())
        if not self.meta.get("keep_seen"):
            raise SystemExit(f"{self.dir}: not a --keep_seen run (no holes to fill)")
        self.pairs = {p: r for p, r in self.meta["pairs"].items() if "error" not in r}
        self.band = tuple(int(v) for v in self.meta["band"])

    def img(self, pid: str, who: str) -> Optional[np.ndarray]:
        return imread(self.dir / f"{pid}_{who}.png")

    def fills_of(self, pid: str) -> List[str]:
        """The run's views that differ from seen only in the holes."""
        return ["seen_inpaint"] + sorted(w for w in self.pairs[pid]["scores"] if w.endswith("+seen"))

    def value(self, pid: str, who: str, k: str):
        r = self.pairs.get(pid)
        if r is None:
            return None
        return (r["scores"].get(who) or r["reference"].get(who) or {}).get(k)


def rebuild_holes(seen: np.ndarray, fills: List[np.ndarray]) -> np.ndarray:
    """(H, W) bool: where any fill differs from seen (every fill changes only
    the holes, so their union is the holes; a hole pixel is missed only if every
    fill happened to give back seen's own colour there)."""
    if not fills:
        raise ValueError("no fill to rebuild the holes from")
    dis = np.zeros(seen.shape[:2], bool)
    for f in fills:
        if f.shape != seen.shape:
            raise ValueError(f"a fill of shape {f.shape} beside a seen of {seen.shape}")
        dis |= (f != seen).any(axis=2)
    return dis


def telea(seen: np.ndarray, dis: np.ndarray) -> np.ndarray:
    """real_stereo's seen_inpaint, given its holes."""
    return np.where(dis[..., None], cv2.inpaint(seen, dis.astype(np.uint8), TELEA_RADIUS,
                                                 cv2.INPAINT_TELEA), seen)


def compose(seen: np.ndarray, dis: np.ndarray, fill_band: np.ndarray,
            band: Tuple[int, int]) -> np.ndarray:
    """The camera's pixels everywhere; fill_band (the band's rows) in the holes
    inside the band. Outside the band seen stays as it is (never scored)."""
    y0, y1 = band
    out = seen.copy()
    out[y0:y1] = np.where(dis[y0:y1, :, None], fill_band, seen[y0:y1])
    return out


def freq_mix(low: np.ndarray, high: np.ndarray, sigma: float) -> np.ndarray:
    """low's frequencies below the Gaussian's (sigma px) plus high's above them:
    G(low) + high - G(high), uint8."""
    def g(x):
        return cv2.GaussianBlur(x, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    lo, hi = low.astype(np.float32), high.astype(np.float32)
    return np.clip(np.rint(g(lo) + hi - g(hi)), 0, 255).astype(np.uint8)


def _disk(r: int) -> np.ndarray:
    return np.ones((2 * r + 1, 2 * r + 1), np.uint8)


def object_context(dis_band: np.ndarray, labels: np.ndarray, inst: np.ndarray) -> np.ndarray:
    """The people and vehicles that touch a hole, grown by OBJ_GROW_PX: the
    occluders whose colours must not leak into what the hole continues."""
    near = cv2.dilate(dis_band.astype(np.uint8), _disk(OBJ_TOUCH_PX)) > 0
    out = np.zeros(dis_band.shape, bool)
    for i in np.unique(inst[near & np.isin(labels, OBJ_LABELS)]):
        if i == 0:
            continue
        out |= inst == i
    if out.any():
        out = cv2.dilate(out.astype(np.uint8), _disk(OBJ_GROW_PX)) > 0
    return out


def ring_match(out: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, list]:
    """Shift out's colours by one median offset per channel so that, on the
    RING_PX ring just outside mask, they match ref's (the camera's)."""
    ring = (cv2.dilate(mask.astype(np.uint8), _disk(RING_PX)) > 0) & ~mask
    if int(ring.sum()) < MIN_HOLE_PX:
        return out, [0.0, 0.0, 0.0]
    d = np.median(out[ring].astype(np.int16) - ref[ring].astype(np.int16), axis=0)
    return np.clip(out.astype(np.int16) - np.rint(d).astype(np.int16), 0, 255).astype(np.uint8), \
        [float(v) for v in d]


# ── the hole rows ────────────────────────────────────────────────────────────
def _luma(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def hole_detail(img: np.ndarray, tgt: np.ndarray, m: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """(ratio clipped to [0, 2], |ln ratio| capped at ln 16) of the Laplacian
    energy inside m eroded by DETAIL_ERODE, img over tgt; (None, None) when
    fewer than MIN_HOLE_PX pixels are left."""
    mm = cv2.erode(m.astype(np.uint8), _disk(DETAIL_ERODE)) > 0
    if int(mm.sum()) < MIN_HOLE_PX:
        return None, None
    li = cv2.filter2D(_luma(img), cv2.CV_64F, _LAPLACE, borderType=cv2.BORDER_REFLECT)
    lt = cv2.filter2D(_luma(tgt), cv2.CV_64F, _LAPLACE, borderType=cv2.BORDER_REFLECT)
    ei, et = float((li[mm] ** 2).mean()), float((lt[mm] ** 2).mean())
    r = ei / max(et, 1e-12)
    return float(np.clip(r, 0.0, 2.0)), float(min(abs(math.log(max(r, 1e-12))), DETAIL_ERR_CAP))


def score_view(img, tgt, dis, people, mask, band, percep, psnr, lpcal, min_people_px) -> dict:
    """real_stereo's score() for the rows that can differ between fills of the
    same holes (covered and sky are the copy's, the same in every view), plus
    the hole rows. mask: {"view"[, "static", "still"]}."""
    y0, y1 = band
    band_m = np.zeros(img.shape[:2], bool)
    band_m[y0:y1] = True
    band_m &= mask["view"]
    img = np.where(mask["view"][..., None], img, tgt)
    ppl = band_m & people
    res = {"all": psnr(img, tgt, band_m),
           "people": psnr(img, tgt, ppl) if int(ppl.sum()) >= min_people_px else None,
           "vgg": percep.distance(img[y0:y1], tgt[y0:y1])}
    lpc = lpcal(percep, img[y0:y1], tgt[y0:y1])
    if lpc is not None:
        res["lpips"] = lpc
    hm = band_m & dis
    big = int(hm.sum()) >= MIN_HOLE_PX
    res["dis"] = psnr(img, tgt, hm) if big else None
    if "static" in mask:
        st = band_m & mask["static"]
        sp = st & mask["still"] & people
        res["static"] = psnr(img, tgt, st) if st.any() else None
        res["static_people"] = psnr(img, tgt, sp) if int(sp.sum()) >= min_people_px else None
    res["hole_detail"], res["hole_detail_err"] = hole_detail(img, tgt, hm)
    res["hole_vgg"] = percep.distance(img[y0:y1], tgt[y0:y1], hm[y0:y1]) if big else None
    hl = lpcal(percep, img[y0:y1], tgt[y0:y1], hm[y0:y1]) if big else None
    if hl is not None:
        res["hole_lpips"] = hl
    return res


def rule_verdict(paired_vs_base: dict) -> dict:
    """The FILL rule read on one view's paired rows against the rule base:
    {"pass": True / False / None (a row missing, nothing failed),
     "rows": {key: [value, bound, ok]}}."""
    rows, verdict = {}, True
    for k, test, bound in RULE:
        r = paired_vs_base.get(k)
        if r is None or r.get("diff") is None:
            rows[k] = [None, bound, None]
            if verdict is True:
                verdict = None
            continue
        v = r["ci"][1] if test == "ci_below" else r["diff"]
        ok = (v is not None and v < bound) if test == "ci_below" else \
            (v >= bound if test == "at_least" else v <= bound)
        rows[k] = [v, bound, bool(ok)]
        if not ok:
            verdict = False
    return {"pass": verdict, "rows": rows}


# ── the pairs' geometry (real_stereo's own placement) ────────────────────────
class Geometry:
    """Per pair: the target's view on the canvas and its static/still flags,
    exactly as real_stereo placed them."""

    def __init__(self, pairs_dir):
        from pipeline2_provenance import Config, place_photo, _pair_flags, _pairs_tag
        self.root = Path(pairs_dir)
        self.calib = json.loads((self.root / "calib.json").read_text())
        self.tag = _pairs_tag(self.calib)
        self.cfg = Config()
        self._place, self._flags = place_photo, _pair_flags

    def mask(self, left_name: str, band) -> dict:
        stem = Path(left_name).stem
        K = (self.calib.get("intrinsics") or {}).get(stem)
        if K is None:
            raise SystemExit(f"{stem}: no intrinsics in calib.json (real_stereo pairs with K only)")
        photo = imread(self.root / "left" / left_name)
        if photo is None:
            raise SystemExit(f"{self.root / 'left' / left_name}: unreadable")
        _, view = self._place(np.zeros_like(photo), np.asarray(K, np.float64), self.cfg, band)
        flags = self._flags(self.root / "masks" / f"{stem}.png", np.asarray(K, np.float64), self.cfg)
        return {"view": view, **(flags or {})}


def pair_holes(run: Run, pid: str, view: np.ndarray):
    """(seen, holes (H, W) bool, holes inside the band and view), or a string
    saying why not: the count must be real_stereo.json's shares["dis"] exactly."""
    seen = run.img(pid, "seen")
    if seen is None:
        return f"no {pid}_seen.png"
    fills = [f for f in (run.img(pid, w) for w in run.fills_of(pid)) if f is not None]
    if not fills:
        return "no fill PNG to rebuild the holes from"
    dis = rebuild_holes(seen, fills)
    y0, y1 = run.band
    bm = np.zeros(dis.shape, bool)
    bm[y0:y1] = True
    bm &= view
    nb = max(1, int(bm.sum()))
    n = int((dis & bm).sum())
    want = int(round(float(run.pairs[pid]["shares"]["dis"]) * nb))
    if n != want:
        return f"{n} hole pixels rebuilt, real_stereo.json says {want} (of {nb})"
    return seen, dis, n


def _left_out_guard(left_out: dict, n: int, what: str) -> None:
    if left_out:
        log.warning(f"{what}: {len(left_out)} of {n} pairs left out: "
                    + "; ".join(f"{p}: {r}" for p, r in list(left_out.items())[:5]))
    if len(left_out) > MAX_LEFT_OUT * max(1, n):
        raise SystemExit(f"{what}: {len(left_out)} of {n} pairs left out (> {MAX_LEFT_OUT:.0%}): "
                         f"these are not that run's files")


# ── the priors ───────────────────────────────────────────────────────────────
def _sha(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


class Lama:
    """big-lama as TorchScript (IOPaint's export of advimman/lama):
    model(image (1,3,H,W) RGB in [0,1], mask (1,1,H,W) in {0,1}) -> (1,3,H,W)
    in [0,1]; H, W padded to multiples of 8 (symmetric), as IOPaint does."""

    def __init__(self, path, device):
        import torch
        self.torch, self.dev = torch, device
        self.path = Path(path)
        if not self.path.is_file():
            raise SystemExit(f"--lama_model {path}: no such file")
        self.model = torch.jit.load(str(self.path), map_location=device).eval()
        self.meta = {"model": str(self.path), "sha256_16": _sha(self.path)}

    def __call__(self, img: np.ndarray, mask: np.ndarray, seed: int):
        torch = self.torch
        h, w = mask.shape
        ph, pw = (-h) % 8, (-w) % 8
        im = np.pad(np.where(mask[..., None], 0, img), ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        mk = np.pad(mask, ((0, ph), (0, pw)), mode="symmetric")
        x = torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.dev)
        m = torch.from_numpy(mk.astype(np.float32))[None, None].to(self.dev)
        with torch.no_grad():
            y = self.model(x, m)[0].permute(1, 2, 0).float().cpu().numpy()
        return np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint8)[:h, :w], {}


def sdxl_size(h: int, w: int) -> Tuple[int, int]:
    """(H, W) near SDXL_PX pixels with the band's aspect, sides multiples of 64."""
    s = math.sqrt(SDXL_PX / float(h * w))
    return max(64, int(round(h * s / 64.0)) * 64), max(64, int(round(w * s / 64.0)) * 64)


class Sdxl:
    """SDXL inpainting 0.1 (diffusers), fp16, at sdxl_size, colour ring-matched."""

    def __init__(self, path, device, steps=30, guidance=8.0, strength=0.99, dtype=None):
        import torch
        from diffusers import StableDiffusionXLInpaintPipeline
        self.torch, self.dev = torch, device
        dtype = dtype or (torch.float16 if device.type == "cuda" else torch.float32)
        try:
            self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(path, variant="fp16",
                                                                         torch_dtype=dtype)
            variant = "fp16"
        except (OSError, ValueError):          # a folder without the fp16 files
            self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(path, torch_dtype=dtype)
            variant = None
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.guidance, self.strength = int(steps), float(guidance), float(strength)
        self.meta = {"model": str(path), "variant": variant, "steps": self.steps,
                     "guidance": self.guidance, "strength": self.strength, "work_px": SDXL_PX,
                     "ring_px": RING_PX, "prompt": SDXL_PROMPT, "negative": SDXL_NEGATIVE}

    def __call__(self, img: np.ndarray, mask: np.ndarray, seed: int):
        from PIL import Image
        h, w = mask.shape
        H, W = sdxl_size(h, w)
        im = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
        mk = cv2.resize(mask.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
        g = self.torch.Generator(device=self.dev).manual_seed(int(seed))
        res = self.pipe(prompt=SDXL_PROMPT, negative_prompt=SDXL_NEGATIVE,
                        image=Image.fromarray(im), mask_image=Image.fromarray(mk),
                        height=H, width=W, num_inference_steps=self.steps,
                        guidance_scale=self.guidance, strength=self.strength,
                        generator=g).images[0]
        out = cv2.resize(np.asarray(res.convert("RGB")), (w, h), interpolation=cv2.INTER_AREA)
        out, d = ring_match(out, img, mask)
        return out, {"ring_offset": d, "work_size": [H, W]}


class LamaSdxl:
    """LaMa's fill as SDXL's start: the image SDXL noises to its strength and
    re-draws is LaMa's fill inside the mask and the camera's pixels outside it
    (so the colour ring is still the camera's)."""

    def __init__(self, lama, sdxl):
        self.lama, self.sdxl = lama, sdxl
        self.meta = {**sdxl.meta, "lama": lama.meta}

    def __call__(self, img: np.ndarray, mask: np.ndarray, seed: int):
        lam, _ = self.lama(img, mask, seed)
        return self.sdxl(np.where(mask[..., None], lam, img), mask, seed)


# ── fill ─────────────────────────────────────────────────────────────────────
def fill(a) -> dict:
    run = Run(a.run)
    geo = Geometry(a.pairs_dir)
    if run.meta.get("pairs_tag") != geo.tag:
        raise SystemExit(f"{a.run} holds other pairs (tag {run.meta.get('pairs_tag')}, "
                         f"{a.pairs_dir} is {geo.tag})")
    if a.strength is None:
        if a.fill == "lama_sdxl":
            raise SystemExit("--fill lama_sdxl needs --strength (how far SDXL re-draws LaMa's fill)")
        a.strength = 0.99
    if not 0.0 < a.strength <= 1.0 or int(a.steps * a.strength) < 1:
        raise SystemExit(f"--strength {a.strength} with --steps {a.steps}: no denoising step left")
    mix = None
    if a.fill == "mix":
        if not (a.low and a.high and a.sigma and a.sigma > 0) or a.obj_aware:
            raise SystemExit("--fill mix needs --low, --high and --sigma > 0 (and no --obj_aware)")
        (lo_name, lo), (hi_name, hi) = (next(iter(_parse_views([s]).items())) for s in (a.low, a.high))
        mix = {"low": (lo_name,) + lo, "high": (hi_name,) + hi}
    base = a.fill + (f"{round(a.strength * 100):02d}" if a.fill == "lama_sdxl" else
                     f"_{mix['low'][0]}" if mix else "")
    name = a.name or (base + ("_obj" if a.obj_aware else ""))
    if name in ("seen", "seen_inpaint", "target", "coarse", "left") or "+" in name:
        raise SystemExit(f"--name {name}: taken by real_stereo's own files")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pids = sorted(run.pairs)[: a.limit] if a.limit else sorted(run.pairs)
    params = {"fill": a.fill, "obj_aware": bool(a.obj_aware), "run": str(run.dir.resolve()),
              "seed": a.seed, "limit": a.limit,
              "lama_model": str(Path(a.lama_model).resolve()) if a.fill in ("lama", "lama_sdxl") else None,
              "sdxl": ([a.sdxl_model, a.steps, a.guidance, a.strength]
                       if a.fill in ("sdxl", "lama_sdxl") else None)}
    if mix:                                    # (a key the older fills' parameters never had)
        params["mix"] = [[n, str(Path(d).resolve()), w] for n, d, w in (mix["low"], mix["high"])] + [a.sigma]
    done = out / f"fill_{name}.json"
    if done.is_file():
        old = json.loads(done.read_text())
        if old.get("params") == params and all((out / f"{p}_{name}.png").is_file()
                                               for p in old.get("pairs", {})):
            log.info(f"fill {name}: already done with these parameters ({done}); kept")
            return old
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior, meta = None, {}
    if a.fill == "lama":
        prior = Lama(a.lama_model, dev)
    elif a.fill == "sdxl":
        prior = Sdxl(a.sdxl_model, dev, a.steps, a.guidance, a.strength)
    elif a.fill == "lama_sdxl":
        prior = LamaSdxl(Lama(a.lama_model, dev), Sdxl(a.sdxl_model, dev, a.steps, a.guidance, a.strength))
    if prior is not None:
        meta = prior.meta
    parser = None
    if a.obj_aware:
        from pipeline2_provenance import Pipeline2
        parser = Pipeline2(refinement_model=None, cfg=geo.cfg, device="cpu").parser
    y0, y1 = run.band
    rows, left_out, t0 = {}, {}, time.time()
    for i, pid in enumerate(pids):
        view = geo.mask(run.pairs[pid]["left"], run.band)["view"]
        got = pair_holes(run, pid, view)
        if isinstance(got, str):
            left_out[pid] = got
            continue
        seen, dis, n_dis = got
        row = {"dis_px": n_dis}
        if a.fill == "telea":
            img = telea(seen, dis)
            ref = run.img(pid, "seen_inpaint")
            row["differs_from_seen_inpaint_px"] = int((img != ref).any(axis=2).sum())
        elif mix:
            ins = [imread(Path(d) / f"{pid}_{w}.png") for _, d, w in (mix["low"], mix["high"])]
            if any(x is None or x.shape != seen.shape for x in ins):
                left_out[pid] = "a mix input is missing or of another size"
                continue
            bv = np.zeros(dis.shape, bool)
            bv[y0:y1] = view[y0:y1]
            for k, x in zip(("low", "high"), ins):     # do the inputs carry these holes?
                row[f"{k}_off_seen_px"] = int(((x != seen).any(axis=2) & ~dis & bv).sum())
            # Outside the holes both inputs are the camera's pixels, so the
            # low-pass near a hole's edge sees the same surround in both.
            lo, hi = (np.where(dis[..., None], x, seen) for x in ins)
            filled = freq_mix(lo[y0:y1], hi[y0:y1], a.sigma)
            hb = dis[y0:y1] & view[y0:y1]
            if hb.any():
                for k, x in (("low", lo), ("high", hi)):
                    row[f"mad_vs_{k}"] = round(float(np.abs(filled[hb].astype(np.int16)
                                                            - x[y0:y1][hb]).mean()), 3)
            img = compose(seen, dis, filled, run.band)
            if ((img != seen).any(axis=2) & ~dis).any():
                raise SystemExit(f"{pid}: the mix wrote outside the holes")
        else:
            dis_b = dis[y0:y1]
            # The run's Telea view is the prior's input: the camera's pixels and,
            # in the holes, a neutral guess (LaMa zeroes it; SDXL keeps ~1% of
            # its input latents at strength 0.99; lama_sdxl swaps in LaMa's fill).
            ctx = np.ascontiguousarray(run.img(pid, "seen_inpaint")[y0:y1])
            fm = dis_b | ~view[y0:y1]          # off the photo: no context, never scored
            if parser is not None:
                labels, inst = parser.segment(ctx)
                obj = object_context(dis_b, labels, inst)
                row["object_px"] = int((obj & ~dis_b).sum())
                fm |= obj
            row["mask_px"] = int(fm.sum())
            filled, info = prior(ctx, fm, a.seed + i)
            row.update(info)
            img = compose(seen, dis, filled, run.band)
            if ((img != seen).any(axis=2) & ~dis).any():
                raise SystemExit(f"{pid}: the fill wrote outside the holes")
        imwrite(out / f"{pid}_{name}.png", img)
        rows[pid] = row
        if i % 25 == 0 or i == len(pids) - 1:
            log.info(f"fill {name}: {i + 1}/{len(pids)} pairs, {time.time() - t0:.0f} s")
    _left_out_guard(left_out, len(pids), f"fill {name}")
    res = {"kind": "hole_fill", "fill": a.fill, "name": name, "obj_aware": bool(a.obj_aware),
           "params": params, "run": str(run.dir.resolve()),
           "pairs_dir": str(Path(a.pairs_dir).resolve()), "pairs_tag": geo.tag,
           "band": list(run.band), "n": len(rows), "left_out": left_out, "seed": a.seed,
           "seconds": round(time.time() - t0, 1), **meta, "pairs": rows}
    if a.fill == "telea":
        bad = sum(1 for r in rows.values() if r["differs_from_seen_inpaint_px"])
        res["telea_pairs_not_bit_exact"] = bad
        log.info(f"telea: {len(rows) - bad} of {len(rows)} pairs give back seen_inpaint to the bit")
        if bad:
            raise SystemExit(f"telea: {bad} pairs differ from the run's seen_inpaint: the holes "
                             f"are not the run's")
    done.write_text(json.dumps(res, indent=1))
    log.info(f"wrote {len(rows)} views {name} -> {out}")
    return res


# ── score ────────────────────────────────────────────────────────────────────
def _parse_views(specs: List[str]) -> Dict[str, Tuple[Path, str]]:
    views = {}
    for s in specs:
        if "=" not in s or ":" not in s.split("=", 1)[1]:
            raise SystemExit(f"--views {s}: want NAME=FOLDER:WHO (the file FOLDER/<pid>_WHO.png)")
        name, rest = s.split("=", 1)
        d, who = rest.rsplit(":", 1)
        if name in views:
            raise SystemExit(f"--views: {name} named twice")
        views[name] = (Path(d), who)
    return views


def score(a) -> dict:
    from pipeline2_provenance import (Pipeline2, PerceptualScorer, REAL_MIN_PEOPLE_PX, _lpcal,
                                      _masked_psnr_uint8, _cluster_bootstrap_ci)
    import torch
    ref = Run(a.ref_run)
    geo = Geometry(a.pairs_dir)
    if ref.meta.get("pairs_tag") != geo.tag:
        raise SystemExit(f"{a.ref_run} holds other pairs")
    views = _parse_views(a.views)
    bases = a.bases or [next(iter(views))]
    for b in bases + ([a.rule_base] if a.rule_base else []):
        if b not in views:
            raise SystemExit(f"--bases / --rule_base {b}: not among --views")
    runs, fill_views = {}, []                # folders that are real_stereo runs; fill views
    for d in sorted({d for d, _ in views.values()}):
        if (d / "real_stereo.json").is_file():
            r = Run(d)
            if r.meta.get("pairs_tag") != geo.tag:
                raise SystemExit(f"{d} holds other pairs")
            if any(r.pairs.get(p, {}).get("shares") != ref.pairs[p]["shares"] for p in ref.pairs):
                raise SystemExit(f"{d}: its holes are not {a.ref_run}'s (another depth?), so its "
                                 f"views cannot be scored on these holes")
            runs[d] = r
            continue
        fj = sorted(d.glob("fill_*.json"))
        if not fj:
            raise SystemExit(f"{d}: neither a real_stereo run nor a hole_fill folder")
        for f in fj:
            m = json.loads(f.read_text())
            if m.get("pairs_tag") != geo.tag or Path(m.get("run", "")).resolve() != ref.dir.resolve():
                raise SystemExit(f"{f}: filled from another run ({m.get('run')}), not {a.ref_run}")
        fill_views += [n for n, (dd, _) in views.items() if dd == d]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = Pipeline2(refinement_model=None, cfg=geo.cfg, device="cpu").parser
    percep = PerceptualScorer(dev)
    pids = sorted(ref.pairs)[: a.limit] if a.limit else sorted(ref.pairs)
    rows, check, left_out, t0 = {}, {}, {}, time.time()
    for i, pid in enumerate(pids):
        m = geo.mask(ref.pairs[pid]["left"], ref.band)
        got = pair_holes(ref, pid, m["view"])
        if isinstance(got, str):
            left_out[pid] = got
            continue
        imgs = {n: imread(d / f"{pid}_{w}.png") for n, (d, w) in views.items()}
        miss = [n for n, v in imgs.items() if v is None]
        if miss:
            left_out[pid] = f"no view {', '.join(miss)}"
            continue
        _, dis, _ = got
        tgt = ref.img(pid, "target")
        people = parser.segment(tgt)[0] == 1
        rows[pid] = {}
        for name, (d, who) in views.items():
            r = score_view(imgs[name], tgt, dis, people, m, ref.band, percep, _masked_psnr_uint8,
                           _lpcal, REAL_MIN_PEOPLE_PX)
            rows[pid][name] = r
            if d in runs:
                for k in CHECK_KEYS:
                    x, y = r.get(k), runs[d].value(pid, who, k)
                    if x is not None and y is not None:
                        c = check.setdefault(f"{name}:{k}", {"n": 0, "max_abs": 0.0,
                                                             "ref_run": d == ref.dir})
                        c["n"] += 1
                        c["max_abs"] = max(c["max_abs"], abs(x - y))
        if i % 25 == 0 or i == len(pids) - 1:
            log.info(f"score: {i + 1}/{len(pids)} pairs, {time.time() - t0:.0f} s")
    _left_out_guard(left_out, len(pids), "score")
    ok = sorted(rows)
    n_chk = sum(v["n"] for v in check.values())
    worst = max((v["max_abs"] for v in check.values()), default=0.0)
    log.info(f"rows checked against the runs' own real_stereo.json: {n_chk}, largest difference "
             f"{worst:.2e}")
    bad = {k: v for k, v in check.items() if v["max_abs"] > a.check_tol}
    if any(v["ref_run"] for v in bad.values()):
        raise SystemExit(f"rows of the reference run do not reproduce its real_stereo.json: {bad}")
    if bad:
        log.warning(f"rows of other runs differ from their real_stereo.json: {bad}")
    names = list(views)
    clus = {p: ref.pairs[p]["cluster"] for p in ok}
    summary = {n: {} for n in names}
    for n in names:
        for k in SCORE_KEYS:
            v = [rows[p][n].get(k) for p in ok if rows[p][n].get(k) is not None]
            summary[n][k] = {"n": len(v), "mean": float(np.mean(v)) if v else None}
    paired = {}
    for b in bases:
        for x in names:
            if x == b:
                continue
            res = {}
            for k in SCORE_KEYS:
                d = [(rows[p][x][k] - rows[p][b][k], p) for p in ok
                     if rows[p][x].get(k) is not None and rows[p][b].get(k) is not None]
                if not d:
                    continue
                mu, lo, hi = _cluster_bootstrap_ci([v for v, _ in d], [clus[p] for _, p in d])
                res[k] = {"n": len(d), "diff": mu, "ci": [lo, hi]}
            paired[f"{x} - {b}"] = res
    rule = {}
    if a.rule_base:
        verdicts = {x: rule_verdict(paired[f"{x} - {a.rule_base}"]) for x in fill_views
                    if f"{x} - {a.rule_base}" in paired}
        passing = [x for x, v in verdicts.items() if v["pass"]]
        adopt = (min(passing, key=lambda x: paired[f"{x} - {a.rule_base}"]["hole_lpips"]["diff"])
                 if passing else None)
        rule = {"declared": "plan FILL, 18 Dec 2026", "base": a.rule_base,
                "rows": [list(r) for r in RULE], "views": verdicts, "adopt": adopt}
    out = {"kind": "hole_fill_score", "ref_run": str(ref.dir.resolve()),
           "pairs_dir": str(Path(a.pairs_dir).resolve()), "pairs_tag": geo.tag,
           "band": list(ref.band), "views": {n: [str(d), w] for n, (d, w) in views.items()},
           "n_pairs": len(ok), "n_clusters": len(set(clus.values())), "left_out": left_out,
           "detail_erode_px": DETAIL_ERODE, "checked_against_runs": check, "bases": bases,
           "summary": summary, "paired": paired, "rule": rule,
           "pairs": {p: {"cluster": clus[p], "views": rows[p]} for p in ok}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    w = max(len(n) for n in names) + 2
    log.info(f"{'':{w}}" + "".join(f"{k[:13]:>14}" for k in SCORE_KEYS))
    for n in names:
        log.info(f"{n:{w}}" + "".join(f"{summary[n][k]['mean']:14.4f}" if summary[n][k]["mean"] is not None
                                      else f"{'-':>14}" for k in SCORE_KEYS))
    for x, v in (rule.get("views") or {}).items():
        word = "PASS" if v["pass"] else ("no verdict" if v["pass"] is None else "FAIL")
        log.info(f"RULE {x} - {a.rule_base}: {word} | " + " | ".join(
            (f"{k} {r[0]:+.4f}" + ("" if r[2] else " (x)")) if r[0] is not None else f"{k} -"
            for k, r in v["rows"].items()))
    if rule:
        log.info(f"RULE: adopt {rule['adopt']}")
    log.info(f"wrote {a.out}")
    return out


# ── verdict: the declared side test ─────────────────────────────────────────
def _boot_fns():
    from pipeline2_provenance import _boot_mean_draws, _boot_p, _boot_ci95
    return _boot_mean_draws, _boot_p, _boot_ci95


def _boot_row(pairs: dict, pids: List[str], a: str, b: str, key: str, fns) -> Optional[dict]:
    """a - b on one row over the pairs holding both, scenes resampled with
    real_stereo's draws (5000, seed 0, pairs in sorted order as score uses):
    n, scenes, mean, CI at the outer order statistics, two-sided p."""
    draws_fn, p_fn, ci_fn = fns
    d = [(pairs[p]["views"].get(a, {}).get(key), pairs[p]["views"].get(b, {}).get(key), p) for p in pids]
    d = [(x - y, p) for x, y, p in d if x is not None and y is not None]
    if len(d) < 2:
        return None
    diffs = [v for v, _ in d]
    groups = [pairs[p]["cluster"] for _, p in d]
    draws = draws_fn(diffs, groups, 5000, 0)
    lo, hi = ci_fn(draws)
    return {"n": len(d), "n_clusters": len(set(groups)), "diff": float(np.mean(diffs)),
            "ci95": [float(lo), float(hi)], "p": float(p_fn(draws))}


def _side_test_decide(res: dict, alpha: float, holm) -> dict:
    """Holm over the hypotheses' p (in res's order); a hypothesis holds when its
    Holm p < alpha and nothing else stopped it (res[h]["why_not"] empty)."""
    ids = list(res)
    for hid, pa in zip(ids, holm([res[i]["p"] for i in ids])):
        h = res[hid]
        h["p_holm"] = float(pa)
        if not pa < alpha:
            h["why_not"].append(f"Holm p {pa:.4f} >= {alpha}")
        h["holds"] = not h["why_not"]
    return res


def side_test_verdict(pairs: dict, hyps=SIDE_TEST, alpha: float = SIDE_TEST_ALPHA,
                      min_clusters: Optional[int] = None) -> dict:
    """The hypotheses read on a score's per-pair rows -> {id: {a, b, rows, guard,
    p, p_holm, holds, why_not}}."""
    from pipeline2_provenance import _holm, ACTOR_CLUSTER_MIN_FRAMES
    fns = _boot_fns()
    min_cl = ACTOR_CLUSTER_MIN_FRAMES if min_clusters is None else min_clusters
    pids = sorted(pairs)
    res = {}
    for hid, a, b, rows, guard in hyps:
        h = {"a": a, "b": b, "rows": {}, "guard": None, "why_not": []}
        ps = []
        for key, side in rows:
            r = _boot_row(pairs, pids, a, b, key, fns)
            if r is None:
                h["rows"][key] = None
                h["why_not"].append(f"{key}: fewer than 2 pairs hold both views")
                ps.append(1.0)
                continue
            r["side"] = side
            r["on_side"] = bool(r["diff"] * side > 0)
            if not r["on_side"]:
                h["why_not"].append(f"{key}: the mean {r['diff']:+.4f} is on the wrong side")
            if r["n_clusters"] < min_cl:
                h["why_not"].append(f"{key}: {r['n_clusters']} scenes < {min_cl}")
            h["rows"][key] = r
            ps.append(r["p"])
        if guard is not None:
            gk, bound = guard
            g = _boot_row(pairs, pids, a, b, gk, fns)
            gd = None if g is None else g["diff"]
            ok = gd is not None and gd <= bound
            h["guard"] = {"row": gk, "bound": bound, "diff": gd, "ok": bool(ok)}
            if not ok:
                h["why_not"].append(f"guard {gk}: " + ("no pairs" if gd is None else f"{gd:+.4f} > {bound}"))
        h["p"] = float(max(ps))
        res[hid] = h
    return _side_test_decide(res, alpha, _holm)


def verdict(a) -> dict:
    """The declared side test read on a hole_fill score JSON -> --out."""
    src = Path(a.score)
    raw = src.read_bytes()
    sc = json.loads(raw)
    if sc.get("kind") != "hole_fill_score":
        raise SystemExit(f"{a.score}: not a hole_fill score")
    need = sorted({v for _, x, y, _, _ in SIDE_TEST for v in (x, y)})
    missing = [v for v in need if v not in sc["views"]]
    if missing:
        raise SystemExit(f"{a.score}: no view {', '.join(missing)} (the side test reads {need})")
    if SIDE_TEST_DECLARED is None:
        log.warning("SIDE_TEST_DECLARED is unset: a DRY RUN of the side test's reading, not the test")
    pairs = sc["pairs"]
    res = side_test_verdict(pairs)
    for hid, h in res.items():                     # the score's own paired means, where it has them
        for key, r in h["rows"].items():
            q = (sc.get("paired") or {}).get(f"{h['a']} - {h['b']}", {}).get(key)
            if r is not None and q is not None and abs(q["diff"] - r["diff"]) > 1e-9:
                raise SystemExit(f"{hid} {key}: mean {r['diff']} here, {q['diff']} in the score's "
                                 f"paired rows: these are not the score's pairs")
    fns, pids = _boot_fns(), sorted(pairs)
    report = {f"{x} - {y}: {k}": _boot_row(pairs, pids, x, y, k, fns)
              for x, y, k in SIDE_TEST_REPORT if x in sc["views"] and y in sc["views"]}
    splits = {}
    for s in ("d1", "d3"):
        sub = sorted(p for p in pids if f"_{s}_" in p)
        splits[s] = {f"{hid} {h['a']} - {h['b']}: {key}": _boot_row(pairs, sub, h["a"], h["b"], key, fns)
                     for hid, h in res.items() for key in h["rows"]}
    out = {"kind": "hole_fill_side_test", "declared": SIDE_TEST_DECLARED,
           "dry_run": SIDE_TEST_DECLARED is None, "score": str(src.resolve()),
           "score_sha256_16": hashlib.sha256(raw).hexdigest()[:16],
           "pairs_dir": sc.get("pairs_dir"), "pairs_tag": sc.get("pairs_tag"),
           "n_pairs": sc.get("n_pairs"), "n_clusters": sc.get("n_clusters"),
           "views": {v: sc["views"][v] for v in need}, "alpha": SIDE_TEST_ALPHA,
           "hypotheses": [[hid, x, y, [list(r) for r in rows], list(g) if g else None]
                          for hid, x, y, rows, g in SIDE_TEST],
           "results": res, "all_hold": all(h["holds"] for h in res.values()),
           "reported_as_found": report, "splits": splits, "fill_rule_on_test": sc.get("rule")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    log.info(f"SIDE TEST ({'declared ' + SIDE_TEST_DECLARED if SIDE_TEST_DECLARED else 'DRY RUN'}): "
             f"{sc.get('n_pairs')} pairs, {sc.get('n_clusters')} scenes, Holm over {len(res)}")
    for hid, h in res.items():
        rows = " & ".join(f"{k} {r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p {r['p']:.4f}"
                          if r else f"{k} -" for k, r in h["rows"].items())
        g = h["guard"]
        gtxt = f" | guard {g['row']} {g['diff']:+.4f} <= {g['bound']}" if g and g["diff"] is not None else ""
        log.info(f"{hid} {h['a']} - {h['b']}: {rows}{gtxt} | Holm p {h['p_holm']:.4f} -> "
                 + ("HOLDS" if h["holds"] else "does not hold (" + "; ".join(h["why_not"]) + ")"))
    for k, r in report.items():
        if r:
            log.info(f"  as found  {k}: {r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                     f"p {r['p']:.4f} n {r['n']}")
    log.info(f"wrote {a.out}")
    return out


# ── sheet: side-by-side crops for the user's eyes ────────────────────────────
SHEET_LABEL_PX = 22


def outline(img: np.ndarray, m: np.ndarray, colour=(255, 0, 255)) -> np.ndarray:
    """img with m's 1 px border drawn in colour."""
    edge = m & ~(cv2.erode(m.astype(np.uint8), _disk(1)) > 0)
    out = img.copy()
    out[edge] = colour
    return out


def labelled(img: np.ndarray, text: str) -> np.ndarray:
    strip = np.full((SHEET_LABEL_PX, img.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, text, (6, SHEET_LABEL_PX - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1,
                cv2.LINE_AA)
    return np.concatenate([strip, img], axis=0)


def pick_pairs(run: Run, n: int) -> List[str]:
    """The n pairs with the largest hole shares, one per scene."""
    picked, clusters = [], set()
    for p in sorted(run.pairs, key=lambda q: (-run.pairs[q]["shares"]["dis"], q)):
        c = run.pairs[p]["cluster"]
        if c not in clusters:
            clusters.add(c)
            picked.append(p)
        if len(picked) == n:
            break
    return picked


def sheet(a) -> dict:
    """One PNG per picked pair: the band of the target (holes outlined) and of
    each view, side by side at the pipeline's own resolution. For the user to
    look at; nothing here reads them back."""
    ref = Run(a.ref_run)
    geo = Geometry(a.pairs_dir)
    views = _parse_views(a.views)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    y0, y1 = ref.band
    written = []
    for rank, pid in enumerate(pick_pairs(ref, a.n)):
        got = pair_holes(ref, pid, geo.mask(ref.pairs[pid]["left"], ref.band)["view"])
        if isinstance(got, str):
            log.warning(f"sheet: {pid} left out ({got})")
            continue
        _, dis, _ = got
        tiles = [labelled(outline(ref.img(pid, "target"), dis)[y0:y1], "target (holes outlined)")]
        for name, (d, who) in views.items():
            im = imread(d / f"{pid}_{who}.png")
            if im is None:
                raise SystemExit(f"{d / (pid + '_' + who + '.png')}: missing")
            tiles.append(labelled(im[y0:y1], name))
        gap = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
        row = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], axis=1)
        f = out / f"{rank:02d}_{pid}.png"
        imwrite(f, row)
        written.append({"file": f.name, "pair": pid, "cluster": ref.pairs[pid]["cluster"],
                        "hole_share": ref.pairs[pid]["shares"]["dis"]})
    (out / "sheet.json").write_text(json.dumps(
        {"ref_run": str(ref.dir.resolve()), "columns": ["target"] + list(views),
         "views": {n: [str(d), w] for n, (d, w) in views.items()}, "rows": written}, indent=1))
    log.info(f"sheet: {len(written)} rows -> {out}")
    return {"rows": written}


# ── selftest ─────────────────────────────────────────────────────────────────
class _StubPercep:
    """Checks the masks it is given; distances from the pixels."""
    cal = True

    def distance(self, a, b, mask=None):
        assert a.shape == b.shape and (mask is None or mask.shape == a.shape[:2])
        d = np.abs(a.astype(float) - b.astype(float)).mean(axis=2)
        return float(d.mean() if mask is None else d[mask].mean()) / 255.0

    def distance_cal(self, a, b, mask=None):
        return 2.0 * self.distance(a, b, mask)


def _psnr_test(a, b, m):
    e = ((a.astype(float) - b.astype(float)) ** 2).mean(axis=2)[m].mean()
    return 100.0 if e == 0 else 10.0 * math.log10(255.0 ** 2 / e)


def selftest() -> None:
    rng = np.random.RandomState(0)
    ok = True

    def check(cond, what):
        nonlocal ok
        log.info(f"{'PASS' if cond else 'FAIL'}  {what}")
        ok &= bool(cond)

    H, W, band = 64, 96, (16, 48)
    tgt = (rng.rand(H, W, 3) * 255).astype(np.uint8)
    tgt = cv2.GaussianBlur(tgt, (0, 0), 1.0)
    seen = tgt.copy()
    hole = np.zeros((H, W), bool)
    hole[20:40, 30:44] = True                  # a disocclusion
    hole[16:48, 88:] = True                    # off the frame's side
    hole[:4] = True                            # outside the band too
    seen[hole] = 128
    inp = telea(seen, hole)
    model = seen.copy()
    model[hole] = (rng.rand(int(hole.sum()), 3) * 255).astype(np.uint8)
    rebuilt = rebuild_holes(seen, [inp, model])
    check((rebuilt == hole).all(), "the holes rebuilt from seen_inpaint and a +seen view are the holes")
    check((telea(seen, rebuilt) == inp).all(), "telea on the rebuilt holes gives seen_inpaint back to the bit")
    check((rebuild_holes(seen, [model]) == hole).all(), "one fill alone rebuilds them too")
    fb = np.full((band[1] - band[0], W, 3), 7, np.uint8)
    out = compose(seen, hole, fb, band)
    changed = (out != seen).any(axis=2)
    check(not (changed & ~hole).any() and (out[band[0]:band[1]][hole[band[0]:band[1]]] == 7).all()
          and (out[:band[0]] == seen[:band[0]]).all(),
          "compose writes the holes inside the band and nothing else")
    m = np.zeros((H, W), bool)
    m[18:46, 26:60] = True
    d1, e1 = hole_detail(tgt, tgt, m)
    check(abs(d1 - 1.0) < 1e-12 and e1 < 1e-12, "the target itself: detail 1, detail error 0")
    blur = cv2.GaussianBlur(tgt, (0, 0), 3.0)
    db, eb = hole_detail(blur, tgt, m)
    check(db < 0.2 and eb > 1.5, f"a blurred fill: low detail ({db:.3f}), high error ({eb:.2f})")
    noisy = np.clip(tgt.astype(int) + rng.randint(-120, 120, tgt.shape), 0, 255).astype(np.uint8)
    dn, en = hole_detail(noisy, tgt, m)
    check(dn == 2.0 and en > 0.69, f"noise: detail clipped at 2, error high too ({en:.2f})")
    check(hole_detail(np.full_like(tgt, 90), tgt, m)[1] == DETAIL_ERR_CAP, "a flat fill: the capped error")
    flat = np.full_like(tgt, 90)
    flat[:, 40:] = 200                          # a seam on the mask's edge only
    edge = np.zeros((H, W), bool)
    edge[18:46, 30:40] = True
    check(hole_detail(flat, tgt, edge)[0] == 0.0, "an edge just outside the eroded hole adds no detail")
    check(hole_detail(tgt, tgt, np.zeros((H, W), bool)) == (None, None), "no hole, no row")
    labels = np.zeros((H, W), np.int32)
    inst = np.zeros((H, W), np.int32)
    labels[20:40, 22:30], inst[20:40, 22:30] = 1, 5      # a person beside the hole
    labels[50:58, 2:8], inst[50:58, 2:8] = 2, 9          # a car far from every hole
    labels[50:60, 60:70] = 5                             # a building touching nothing
    obj = object_context(hole, labels, inst)
    check(obj[25, 25] and not obj[54, 4] and obj[25, 30 - 1 + OBJ_GROW_PX] and not obj[55, 65],
          "object_context takes the person touching the hole, grown, and not the far car")
    shifted = np.clip(tgt.astype(int) + np.array([9, -6, 3]), 0, 255).astype(np.uint8)
    fixed, d = ring_match(shifted, tgt, m)
    check(d == [9.0, -6.0, 3.0] and np.abs(fixed.astype(int) - tgt)[~m].mean() < 0.5,
          f"ring_match finds and removes a colour drift ({d})")
    check(sdxl_size(288, 512) == (768, 1344), f"sdxl works the 288 x 512 band at {sdxl_size(288, 512)}")
    # freq_mix: a smooth ramp's layout plus a checkerboard's texture
    yy, xx = np.mgrid[0:40, 0:60]
    ramp = np.repeat((60 + 2 * xx)[..., None], 3, axis=2).astype(np.uint8)
    chk = np.repeat((((yy + xx) % 2) * 40 - 20)[..., None], 3, axis=2)
    mixed = freq_mix(ramp, (100 + chk).astype(np.uint8), 1.5)
    inner = (slice(6, -6), slice(6, -6))
    check(np.abs(mixed[inner].astype(int) - (ramp.astype(int) + chk)[inner]).max() <= 1,
          "freq_mix: the low view's layout, the high view's texture")
    rnd = (rng.rand(31, 47, 3) * 255).astype(np.uint8)
    check((freq_mix(rnd, rnd, 1.5) == rnd).all(), "freq_mix of a view with itself gives it back")
    # score_view: masks, rows, outside-view pixels
    view = np.ones((H, W), bool)
    view[:, :3] = False
    people = np.zeros((H, W), bool)
    people[20:34, 50:60] = True
    mk = {"view": view, "static": np.ones((H, W), bool), "still": np.ones((H, W), bool)}
    lpcal = lambda p, a, b, mm=None: p.distance_cal(a, b, mm)
    r = score_view(tgt, tgt, hole, people, mk, band, _StubPercep(), _psnr_test, lpcal, 64)
    check(r["all"] == 100.0 and r["hole_lpips"] == 0.0 and r["hole_detail"] == 1.0
          and r["hole_detail_err"] == 0.0 and r["lpips"] == 0.0, "score_view: the target scores perfect")
    wrong_outside = tgt.copy()
    wrong_outside[:, :3] = 0
    r2 = score_view(wrong_outside, tgt, hole, people, mk, band, _StubPercep(), _psnr_test, lpcal, 64)
    check(r2["all"] == 100.0, "score_view: pixels off the target's view are not scored")
    r3 = score_view(model, tgt, hole, people, mk, band, _StubPercep(), _psnr_test, lpcal, 64)
    hm = hole & view
    hm[:band[0]] = hm[band[1]:] = False
    exp = np.abs(model.astype(float) - tgt).mean(axis=2)[band[0]:band[1]][hm[band[0]:band[1]]].mean() / 255 * 2
    check(abs(r3["hole_lpips"] - exp) < 1e-12 and r3["dis"] < 20 and r3["people"] == 100.0,
          "score_view: hole rows are the band's holes only")
    # the rule
    good = {"hole_lpips": {"diff": -0.02, "ci": [-0.03, -0.01]},
            "hole_detail_err": {"diff": -0.3, "ci": [-0.4, -0.2]},
            "dis": {"diff": -0.1, "ci": [-0.2, 0.0]}, "all": {"diff": 0.0, "ci": [-0.01, 0.01]},
            "lpips": {"diff": 0.001, "ci": [0.0, 0.002]}, "people": {"diff": 0.0, "ci": [0, 0]}}
    check(rule_verdict(good)["pass"] is True, "rule: a fill meeting every row passes")
    bad = json.loads(json.dumps(good))
    bad["hole_lpips"]["ci"] = [-0.03, 0.001]
    check(rule_verdict(bad)["pass"] is False, "rule: a hole LPIPS CI touching 0 fails")
    bad = json.loads(json.dumps(good))
    bad["all"]["diff"] = -0.11
    check(rule_verdict(bad)["pass"] is False, "rule: whole PSNR -0.11 fails the guard")
    bad = json.loads(json.dumps(good))
    bad["hole_detail_err"]["diff"] = 0.11
    check(rule_verdict(bad)["pass"] is False, "rule: detail further off by 0.11 fails")
    gone = json.loads(json.dumps(good))
    del gone["lpips"]
    check(rule_verdict(gone)["pass"] is None, "rule: no calibrated LPIPS, no verdict")
    gone["all"]["diff"] = -0.11
    check(rule_verdict(gone)["pass"] is False, "rule: a failed row still fails with a row missing")
    # the sheet's helpers
    o = outline(tgt, m)
    edge = m & ~(cv2.erode(m.astype(np.uint8), _disk(1)) > 0)
    check((o[edge] == (255, 0, 255)).all() and (o[~edge] == tgt[~edge]).all() and edge.sum() == 2 * (28 + 34) - 4,
          "outline draws the holes' 1 px border and nothing else")
    check(labelled(tgt, "x").shape == (H + SHEET_LABEL_PX, W, 3), "labelled adds the label strip")

    class _FakeRun:
        pairs = {"p1": {"shares": {"dis": 0.3}, "cluster": "A"}, "p2": {"shares": {"dis": 0.2}, "cluster": "A"},
                 "p3": {"shares": {"dis": 0.1}, "cluster": "B"}, "p4": {"shares": {"dis": 0.05}, "cluster": "C"}}
    check(pick_pairs(_FakeRun(), 2) == ["p1", "p3"], "pick_pairs: largest holes first, one per scene")
    # the LaMa wrapper on a stand-in TorchScript model, odd sizes
    import torch

    class _Stand(torch.nn.Module):
        def forward(self, img, mask):
            return img * (1 - mask) + 0.25 * mask

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "stand.pt"
        torch.jit.script(_Stand()).save(str(p))
        lama = Lama(p, torch.device("cpu"))
        im = (rng.rand(61, 83, 3) * 255).astype(np.uint8)
        mm = np.zeros((61, 83), bool)
        mm[10:30, 40:70] = True
        o, _ = lama(im, mm, 0)
        check(o.shape == im.shape and (o[mm] == 64).all() and (o[~mm] == im[~mm]).all(),
              "Lama: padded to 8, cropped back, masked pixels zeroed in, [0, 1] out")

        class _Rec:                                  # an SDXL stand-in that keeps its input
            meta = {"model": "rec"}

            def __call__(self, img, mask, seed):
                self.got = img.copy()
                return 255 - img, {}

        rec = _Rec()
        o2, _ = LamaSdxl(lama, rec)(im, mm, 0)
        check((rec.got[mm] == 64).all() and (rec.got[~mm] == im[~mm]).all() and (o2 == 255 - rec.got).all(),
              "lama_sdxl: SDXL starts from LaMa's fill in the mask, the camera's pixels outside it")
    # verdict: the side test's reading, on synthetic pairs (3 a scene) with clear effects
    from pipeline2_provenance import _holm

    def _syn(shift=None, n_scenes=40):
        g = np.random.RandomState(1)
        pr = {}
        for i in range(3 * n_scenes):
            base = {"people": 15.0, "hole_lpips": 0.40, "dis": 16.0, "all": 18.0, "lpips": 0.30,
                    "hole_detail_err": 0.45}
            v = {n: {k: x + g.randn() * (0.02 if "lpips" in k else 0.2) for k, x in base.items()}
                 for n in ("a1", "a2", "mix_lama", "rs1", "re10k", "re10k_raw")}
            v["a1"]["people"] += 0.5
            v["mix_lama"]["hole_lpips"] -= 0.03
            v["mix_lama"]["dis"] += 1.5
            v["mix_lama"]["all"] += 0.5
            v["mix_lama"]["lpips"] -= 0.03
            for (n, k), dv in (shift or {}).items():
                v[n][k] += dv
            pr[f"scene-{i:04d}_00_d{1 + 2 * (i % 2)}_fl"] = {"cluster": f"s{i // 3:03d}", "views": v}
        return pr

    r = side_test_verdict(_syn())
    check(all(h["holds"] for h in r.values()) and list(r) == ["H1", "H2", "H3", "H4"],
          "verdict: clear effects on every row -> H1-H4 hold")
    r = side_test_verdict(_syn({("mix_lama", "all"): -1.0}))
    check(not r["H3"]["holds"] and r["H3"]["p"] < 0.05 and "wrong side" in r["H3"]["why_not"][0]
          and r["H1"]["holds"] and r["H2"]["holds"] and r["H4"]["holds"],
          "verdict: a strong effect on the wrong side does not hold")
    r = side_test_verdict(_syn({("mix_lama", "dis"): -3.0}))
    check(not r["H2"]["holds"] and r["H2"]["rows"]["hole_lpips"]["on_side"]
          and not r["H2"]["rows"]["dis"]["on_side"],
          "verdict: H2 needs both rows (LPIPS alone does not carry it)")
    r = side_test_verdict(_syn({("mix_lama", "hole_detail_err"): 0.3}))
    check(not r["H2"]["holds"] and len(r["H2"]["why_not"]) == 1 and r["H2"]["why_not"][0].startswith("guard")
          and r["H3"]["holds"], "verdict: H2's texture guard stops a win by blur")
    r = side_test_verdict(_syn(n_scenes=10))
    check(not any(h["holds"] for h in r.values()) and "scenes < 30" in r["H1"]["why_not"][0],
          "verdict: fewer than 30 scenes gives no verdict")
    d = _side_test_decide({h: {"p": p, "why_not": []} for h, p in
                           zip("abcd", (0.001, 0.03, 0.04, 0.0001))}, 0.05, _holm)
    d2 = _side_test_decide({h: {"p": p, "why_not": []} for h, p in
                            zip("abcd", (0.001, 0.03, 0.0001, 0.0002))}, 0.05, _holm)
    check([d[h]["holds"] for h in "abcd"] == [True, False, False, True]
          and abs(d["b"]["p_holm"] - 0.06) < 1e-12 and abs(d["a"]["p_holm"] - 0.003) < 1e-12
          and all(d2[h]["holds"] for h in "abcd") and abs(d2["b"]["p_holm"] - 0.03) < 1e-12,
          "verdict: Holm step-down (two raw p < 0.05 fail together; one alone passes)")
    with tempfile.TemporaryDirectory() as td:
        pr = _syn()
        true = float(np.mean([pr[p]["views"]["mix_lama"]["dis"] - pr[p]["views"]["rs1"]["dis"]
                              for p in sorted(pr)]))
        sc = {"kind": "hole_fill_score", "pairs_dir": "x", "pairs_tag": "t", "n_pairs": len(pr),
              "n_clusters": 40, "views": {n: ["d", n] for n in ("a1", "a2", "mix_lama", "rs1", "re10k",
                                                                "re10k_raw")},
              "paired": {"mix_lama - rs1": {"dis": {"diff": true}}}, "pairs": pr}
        f, fo = Path(td) / "score.json", Path(td) / "v.json"
        f.write_text(json.dumps(sc))
        v = verdict(argparse.Namespace(score=str(f), out=str(fo)))
        back = json.loads(fo.read_text())
        check(back["all_hold"] and back["dry_run"] == (SIDE_TEST_DECLARED is None)
              and set(back["splits"]) == {"d1", "d3"} and "a1 - a2: all" in back["reported_as_found"]
              and "mix_lama - run1_raw: all" not in back["reported_as_found"] and v["n_pairs"] == 120,
              "verdict: end to end (JSON written, splits, only rows whose views exist)")
        sc["paired"]["mix_lama - rs1"]["dis"]["diff"] = true + 0.01
        f.write_text(json.dumps(sc))
        try:
            verdict(argparse.Namespace(score=str(f), out=str(fo)))
            stopped = False
        except SystemExit:
            stopped = True
        del sc["views"]["a2"]
        f.write_text(json.dumps(sc))
        try:
            verdict(argparse.Namespace(score=str(f), out=str(fo)))
            stopped2 = False
        except SystemExit:
            stopped2 = True
        check(stopped and stopped2, "verdict: stops on a mean that is not the score's, and on a missing view")
    log.info("selftest: " + ("ALL PASS" if ok else "FAILED"))
    if not ok:
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("fill", help="fill a real_stereo run's holes with another prior")
    p.add_argument("--run", required=True, help="a real_stereo --keep_seen output folder")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--fill", required=True, choices=FILLS)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=None, help="default: <fill>[_obj]")
    p.add_argument("--obj_aware", action="store_true")
    p.add_argument("--lama_model", default="models/big-lama.pt")
    p.add_argument("--sdxl_model", default="models/sdxl-inpaint-0.1")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=8.0)
    p.add_argument("--strength", type=float, default=None,
                   help="sdxl: 0.99 if not given; lama_sdxl: required")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--low", default=None, help="mix: NAME=FOLDER:WHO, the view giving the layout")
    p.add_argument("--high", default=None, help="mix: NAME=FOLDER:WHO, the view giving the texture")
    p.add_argument("--sigma", type=float, default=None, help="mix: the Gaussian's sigma, px")
    p.add_argument("--limit", type=int, default=0, help="the first N pairs (a smoke test)")
    p = sub.add_parser("score", help="score views on a run's holes, real_stereo's rows + hole rows")
    p.add_argument("--ref_run", required=True, help="the run whose holes and targets are used")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--views", nargs="+", required=True, help="NAME=FOLDER:WHO, FOLDER/<pid>_WHO.png")
    p.add_argument("--bases", nargs="*", default=None,
                   help="views every other view is paired with (default: the first)")
    p.add_argument("--rule_base", default=None, help="read the FILL rule against this view")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--check_tol", type=float, default=1e-3,
                   help="largest allowed difference from the reference run's real_stereo.json rows")
    p = sub.add_parser("sheet", help="side-by-side band crops of the views, for the user's eyes")
    p.add_argument("--ref_run", required=True)
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--views", nargs="+", required=True, help="NAME=FOLDER:WHO, FOLDER/<pid>_WHO.png")
    p.add_argument("--n", type=int, default=12, help="pairs: the largest hole shares, one per scene")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verdict", help="the declared side test (SIDE_TEST) read on a score JSON")
    p.add_argument("--score", required=True, help="hole_fill score's JSON, with the views SIDE_TEST names")
    p.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.mode == "fill":
        fill(a)
    elif a.mode == "score":
        score(a)
    elif a.mode == "sheet":
        sheet(a)
    elif a.mode == "verdict":
        verdict(a)
    else:
        selftest()


if __name__ == "__main__":
    main()
