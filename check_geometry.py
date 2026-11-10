"""
Ground-truth-depth warp test: is the source -> target geometry right?

For every sample, lift the SOURCE view with CARLA's ground-truth depth (every
non-sky pixel, actors included, no proxies -- pure reprojection), render it
from the recorded TARGET camera, and compare with what the target camera
actually saw:

  depth agreement   target-frame Z of the warped points vs CARLA's target
                    depth map, on pixels both have. Lighting-independent and
                    exact for a correct geometry (up to moving actors in
                    legacy async data): the sharpest test there is.
  co-visible PSNR   warped source RGB vs target RGB on the same pixels.

under four hypotheses, so the answer is a comparison rather than a number:

  fixed     pipeline as of 2026-09-23: legacy pitch negated (CARLA +up ->
            renderer +down), legacy 90 deg depth/seg resampled to 70 deg
  old-pitch pitch read with the renderer's sign as-is (the old pipeline)
  old-fov   no depth/seg resample (the old pipeline)
  old-both  both, i.e. what every coarse render before 2026-09-23 did

On a correct pipeline "fixed" wins by a wide margin on legacy data. On data
collected after the fixes the FOV hypotheses coincide (all cameras share one
fov) and "fixed" should be near-perfect: median relative depth error well
under 1%. (On such data old-fov / old-both are copied from fixed / old-pitch
instead of rendered twice: they are the same render.)

PER-SAMPLE VERDICT. A sample is listed when either
  - its median depth error under "fixed" is above --bad_depth_err: images
    that do not belong to the recorded cameras, or a camera that sees almost
    nothing of the other's scene; or
  - the collector's near-geometry rule (pipeline2_carla_v2.camera_blocked,
    both views since 2026-09-26) rejects it: such pairs can pass the warp
    test on a sliver of overlap while one view is mostly a bus window or a
    van roof a metre away. --warp_only skips this.
Each listed sample gets a CAUSE:

  src_blocked / tgt_blocked  the collector's rule fires for that view.
  src_near    warp test failed, and >= 10% of the SOURCE view is closer than
              2 m (a bus it was placed in, a tree canopy). The collector
              never checked the source view before 2026-09-26.
  tgt_near    the same for the TARGET view (a hanging sign, a pole, a
              facade the orbit swung into).
  no_overlap  warp test failed with under 500 co-visible pixels.
  tgt_occluded  warp test failed because the TARGET sees something in front
              of the warped surface on >= 25% of the "co-visible" pixels: an
              occluder the source never saw, 2-5 m from the target camera (a
              tree, a wall, a bus roof). The geometry is right, but those
              pixels would be scored as co-visible (observed) when they are
              not, so the pair is excluded.
  other       warp test failed for none of the above reasons, e.g. the
              stale-frame bug found on 2026-09-24 (all eight cameras
              returned one frame captured BEFORE the sensors moved). Look at
              the strip.

On the full v4 collection (2026-09-26, 15,095 samples): 161 warp failures
(66 src_near, 36 tgt_near, 59 tgt_occluded, no stale frames) and 117 more
pairs the near-geometry rule rejects -- 278 listed, 1.8%.

Those samples are listed in <out>/bad_samples.txt (names) and
<out>/bad_samples.tsv (name, cause, error, ...). Move them into a
"_quarantine/" folder inside the data dir (CARLADataset ignores directories
starting with "_") rather than training or testing on them:

  python check_geometry.py --data_dir ./carla_data_v4 --quarantine LIST

LIST is bad_samples.txt / .tsv, or the committed carla_data_v4_quarantine.tsv
that the sbatch jobs apply on Sol. Idempotent; every move is appended to
_quarantine/QUARANTINE_LOG.tsv, and moving a folder back undoes it.

Usage:
  python check_geometry.py --data_dir ./carla_data_v4 --n 40 --out geometry_check/
  python check_geometry.py --data_dir ./carla_data_v4 --n 0 --workers 12 \\
      --hypotheses fixed --out geometry_check_full/      # every sample (~50 min)
  python check_geometry.py --data_dir ./carla_data_v4 \\
      --from_summary geometry_check_full/summary.json --out geometry_check_full/
      # re-derive verdicts and lists after changing a threshold, no rendering
  python check_geometry.py --data_dir ./carla_data_v4 --town Town02 --n 0       --workers 12 --hypotheses fixed --out geometry_check_town02/
      # after topping up one town; then --quarantine its bad_samples.tsv and
      # append those lines to carla_data_v4_quarantine.tsv
Writes <out>/summary.json (with breakdowns by town, move profile, move type
and |turn| bin), a few source | target | fixed | old-both strips, and
source | target | fixed strips of failing samples under <out>/bad/.
No GPU, no model, no network.
"""
import argparse
import datetime
import json
import math
import os
import random
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import pipeline2_carla_v2 as p

HYPOTHESES = {
    "fixed":     dict(pitch_fix=True,  fov_fix=True),
    "old-pitch": dict(pitch_fix=False, fov_fix=True),
    "old-fov":   dict(pitch_fix=True,  fov_fix=False),
    "old-both":  dict(pitch_fix=False, fov_fix=False),
}
# On new-format data (one fov for every camera) the fov fix is a no-op.
SAME_ON_NEW = {"old-fov": "fixed", "old-both": "old-pitch"}

# A failing sample's cause is a near occluder when >= CAUSE_NEAR_FRAC of a
# view is closer than Config.near2_depth_m (2 m): a correct camera 3+ m above
# the road rarely sees anything that close.
CAUSE_NEAR_FRAC = 0.10
# ... and an unseen occluder when the target sees something in front of the
# warped source surface on >= OCCLUDED_FRAC of the co-visible pixels (all 59
# such v4 failures: 0.26-0.69).
OCCLUDED_FRAC = 0.25
# Same fixed |turn| bins as pipeline2_provenance.TURN_BINS, so data and
# results are broken down the same way.
TURN_BINS = ((0, 20), (20, 40), (40, 60), (60, 1000))
QUARANTINE_DIR = "_quarantine"
QUARANTINE_LOG = "QUARANTINE_LOG.tsv"


def load_raw(d: Path, cfg: p.Config) -> dict:
    """One sample's files, untouched except for resizing to the config."""
    H, W = cfg.image_h, cfg.image_w

    def img(name):
        a = cv2.cvtColor(cv2.imread(str(d / name)), cv2.COLOR_BGR2RGB)
        return a if a.shape[:2] == (H, W) else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)

    def arr(name, dtype):
        a = np.load(d / name).astype(dtype)
        return a if a.shape[:2] == (H, W) else cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST)

    inst_path = d / "src_instance.npy"
    return {
        "camera": json.loads((d / "camera.json").read_text()),
        "src_rgb": img("src_rgb.png"), "tgt_rgb": img("tgt_rgb.png"),
        "src_depth": arr("src_depth.npy", np.float32),
        "tgt_depth": arr("tgt_depth.npy", np.float32),
        "src_seg": arr("src_seg.npy", np.uint8),
        "src_inst": (arr("src_instance.npy", np.int32) if inst_path.exists()
                     else np.zeros((H, W), np.int32)),
    }


def move_for(camera: dict, pitch_fix: bool) -> p.CameraMove:
    m = p.CameraMove.from_camera_json(camera)
    if not pitch_fix:
        # The old pipeline fed the stored number to the renderer unchanged:
        # legacy files store CARLA's +up, which the renderer reads as +down.
        m = p.CameraMove(-m.pitch_down_deg, m.yaw_right_deg, m.tx, m.ty, m.tz, m.move_type)
    return m


def warp(raw: dict, hyp: dict, cfg: p.Config, bg_mod, renderer):
    legacy = "sensor_fov" not in raw["camera"]
    aux_fov = (cfg.legacy_aux_fov_deg
               if (legacy and hyp["fov_fix"]) else None)
    rs = lambda a: p.fov_resample(a, aux_fov, cfg.fov_deg)
    depth = np.clip(rs(raw["src_depth"]), 0.1, 1000.0)
    seg = p.carla_tags_to_simple(rs(raw["src_seg"])).astype(np.int32)
    inst = rs(raw["src_inst"])
    tgt_depth = rs(raw["tgt_depth"])
    parsed = {"depth_map": depth, "label_map": seg,
              "instance_map": np.where((seg == 1) | (seg == 2), inst, 0)}
    bg = bg_mod.build(parsed, raw["src_rgb"])
    move = move_for(raw["camera"], hyp["pitch_fix"])
    coarse, hole, zr = renderer.render([], [], bg, None, move=move, return_depth=True)
    return coarse, hole, zr, tgt_depth, move


def score(coarse, hole, zr, tgt_depth, tgt_rgb) -> dict:
    both = (hole == 0) & (tgt_depth < 500.0) & (zr > 0)     # skip sky / far plane
    if both.sum() < 500:
        return {"covis_frac": float(both.mean()), "psnr": None,
                "depth_rel_median": None, "depth_inlier_5pct": None}
    rel = np.abs(zr[both] - tgt_depth[both]) / np.maximum(tgt_depth[both], 0.1)
    # The target sees something IN FRONT of the warped source surface: an
    # occluder the source never saw (a tree beside the target camera).
    nearer = (zr[both] - tgt_depth[both]) > 0.05 * np.maximum(tgt_depth[both], 0.1)
    mse = float(np.mean((coarse[both].astype(np.float64) - tgt_rgb[both]) ** 2))
    return {"covis_frac": round(float(both.mean()), 4),
            "psnr": round(10 * math.log10(255.0 ** 2 / max(mse, 1e-9)), 3),
            "depth_rel_median": round(float(np.median(rel)), 5),
            "depth_inlier_5pct": round(float((rel < 0.05).mean()), 4),
            "tgt_nearer_frac": round(float(nearer.mean()), 4)}


def near_fractions(raw: dict, cfg: p.Config) -> dict:
    """Share of each view closer than the collector's near_depth_m (0.75 m)
    and near2_depth_m (2 m, stored as lt_2m)."""
    return {view: {"lt_near_depth_m": round(float((raw[f"{view}_depth"] < cfg.near_depth_m).mean()), 4),
                   "lt_2m": round(float((raw[f"{view}_depth"] < cfg.near2_depth_m).mean()), 4)}
            for view in ("src", "tgt")}


def view_blocked(frac: dict, cfg: p.Config) -> bool:
    """pipeline2_carla_v2.camera_blocked, on the fractions near_fractions stored."""
    return (frac["lt_near_depth_m"] > cfg.max_target_near_frac
            or frac["lt_2m"] > cfg.max_near2_frac)


def warp_ok(row: dict, bad_depth_err: float) -> bool:
    err = row["fixed"]["depth_rel_median"]
    return err is not None and err <= bad_depth_err


def verdict(row: dict, bad_depth_err: float, cfg: p.Config, warp_only: bool = False):
    """None for a usable sample, else its cause (see the module docstring)."""
    near = row["near"]
    if not warp_only:
        if view_blocked(near["src"], cfg):
            return "src_blocked"
        if view_blocked(near["tgt"], cfg):
            return "tgt_blocked"
    if warp_ok(row, bad_depth_err):
        return None
    if near["src"]["lt_2m"] >= CAUSE_NEAR_FRAC:
        return "src_near"
    if near["tgt"]["lt_2m"] >= CAUSE_NEAR_FRAC:
        return "tgt_near"
    if row["fixed"]["depth_rel_median"] is None:
        return "no_overlap"
    if (row["fixed"].get("tgt_nearer_frac") or 0.0) >= OCCLUDED_FRAC:
        return "tgt_occluded"
    return "other"


def turn_bin(turn_deg: float) -> str:
    for lo, hi in TURN_BINS:
        if lo <= turn_deg < hi:
            return f"turn_{int(lo):02d}_{int(hi):02d}" if hi < 1000 else f"turn_{int(lo):02d}_up"
    return "turn_unknown"


# ── per-sample work (runs in worker processes when --workers > 1) ──────────
_W = {}


def _init_worker(single_thread: bool = False):
    if single_thread:                   # N workers x 16 BLAS/torch threads each
        import torch                    # oversubscribed the CPU ~12x
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
    cfg = p.Config()
    cfg.device = "cpu"
    _W.update(cfg=cfg, bg=p.BackgroundModule(cfg), renderer=p.CoarseRenderer(cfg))


def check_sample(job) -> dict:
    d, hyp_names = job
    cfg, bg_mod, renderer = _W["cfg"], _W["bg"], _W["renderer"]
    try:
        raw = load_raw(d, cfg)
    except Exception as e:              # unreadable files are a verdict too
        return {"sample": d.name, "error": f"{type(e).__name__}: {e}"}
    cam = raw["camera"]
    legacy = "sensor_fov" not in cam
    row = {"sample": d.name, "legacy": legacy,
           "town": cam.get("town") or p.sample_town(d.name) or "legacy",
           "profile": cam.get("move_profile", "standard")}
    for name in hyp_names:              # dict order: fixed / old-pitch come first
        alias = SAME_ON_NEW.get(name)
        if not legacy and alias in row:
            row[name] = dict(row[alias])
            continue
        coarse, hole, zr, tgt_depth, _ = warp(raw, HYPOTHESES[name], cfg, bg_mod, renderer)
        row[name] = score(coarse, hole, zr, tgt_depth, raw["tgt_rgb"])
    move = move_for(cam, True)
    row["move"] = move.as_dict()
    row["turn_deg"] = round(abs(move.yaw_right_deg), 2)
    row["near"] = near_fractions(raw, cfg)
    return row


def write_strip(d: Path, path: Path, names=("fixed", "old-both"), jpg: bool = False):
    """source | target | <one warp per hypothesis in names>."""
    cfg, bg_mod, renderer = _W["cfg"], _W["bg"], _W["renderer"]
    raw = load_raw(d, cfg)
    panels = [raw["src_rgb"], raw["tgt_rgb"]]
    panels += [warp(raw, HYPOTHESES[n], cfg, bg_mod, renderer)[0] for n in names]
    strip = np.concatenate(panels, axis=1)[:, :, ::-1]
    if jpg:
        strip = cv2.resize(strip, (strip.shape[1] // 2, strip.shape[0] // 2),
                           interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), strip, [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        cv2.imwrite(str(path), strip)


# ── quarantine ─────────────────────────────────────────────────────────────
def read_list(path: Path) -> list:
    """(name, reason) pairs from bad_samples.txt or a TSV whose first column
    is the sample name. '#' lines and a 'sample' header are skipped."""
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if cols[0] == "sample":
            continue
        out.append((cols[0], "\t".join(cols[1:3]) or "listed"))
    return out


def quarantine(data_dir: Path, list_path: Path) -> int:
    """Move every listed sample into <data_dir>/_quarantine/. Returns how many
    moved. Safe to run twice, and from two jobs at once (rename is atomic)."""
    qdir = data_dir / QUARANTINE_DIR
    qdir.mkdir(exist_ok=True)
    moved, already, missing = [], 0, []
    for name, reason in read_list(list_path):
        src, dst = data_dir / name, qdir / name
        if dst.exists():
            already += 1
            continue
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            if dst.exists():            # another job moved it meanwhile
                already += 1
            else:
                missing.append(name)
            continue
        moved.append((name, reason))
    if moved:
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        with open(qdir / QUARANTINE_LOG, "a") as f:
            for name, reason in moved:
                f.write(f"{stamp}\t{name}\t{reason}\t{list_path.name}\n")
    print(f"quarantine: moved {len(moved)}, already there {already}, "
          f"not found {len(missing)} ({list_path} -> {qdir})")
    if missing:
        print(f"  not found (collected elsewhere or renamed?): {missing[:10]}"
              + (" ..." if len(missing) > 10 else ""))
    if moved:
        print(f"  logged in {qdir / QUARANTINE_LOG}; to undo, move a folder back "
              f"out of {QUARANTINE_DIR}/")
    return len(moved)


# ── reporting ──────────────────────────────────────────────────────────────
def breakdown(rows: list, key_fn, flagged: set) -> dict:
    out = {}
    for key in sorted({key_fn(r) for r in rows}):
        sub = [r for r in rows if key_fn(r) == key]
        errs = [r["fixed"]["depth_rel_median"] for r in sub
                if r["fixed"]["depth_rel_median"] is not None]
        psnr = [r["fixed"]["psnr"] for r in sub if r["fixed"]["psnr"] is not None]
        out[key] = {"n": len(sub),
                    "n_bad": sum(r["sample"] in flagged for r in sub),
                    "fixed_depth_rel_median": round(float(np.median(errs)), 5) if errs else None,
                    "fixed_psnr_median": round(float(np.median(psnr)), 3) if psnr else None,
                    "covis_median": round(float(np.median(
                        [r["fixed"]["covis_frac"] for r in sub])), 4)}
    return out


def print_breakdown(title: str, table: dict):
    print(f"\n{title:<16}{'n':>7}{'bad':>6}{'bad %':>7}{'depth err':>11}{'PSNR':>8}{'co-vis':>8}")
    for key, v in table.items():
        print(f"  {key:<14}{v['n']:>7}{v['n_bad']:>6}{100 * v['n_bad'] / max(v['n'], 1):>6.1f}%"
              f"{str(v['fixed_depth_rel_median']):>11}{str(v['fixed_psnr_median']):>8}"
              f"{v['covis_median']:>8.3f}")


def scan(dirs: list, hyp_names: list, workers: int, bad_depth_err: float) -> tuple:
    """Render and score every sample dir -> (rows, unreadable)."""
    jobs = [(d, hyp_names) for d in dirs]
    verbose = len(dirs) <= 500
    t0 = time.time()
    pool = None
    if workers > 1:
        # Inherited by the worker processes before they import numpy.
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = "1"
        pool = Pool(workers, initializer=_init_worker, initargs=(True,))
    results = pool.imap(check_sample, jobs, chunksize=8) if pool else map(check_sample, jobs)
    rows, unreadable = [], []
    for k, row in enumerate(results):
        if "error" in row:
            unreadable.append(row)
            print(f"[{k + 1}/{len(dirs)}] {row['sample']}: UNREADABLE {row['error']}")
            continue
        rows.append(row)
        f = row["fixed"]
        if verbose:
            old = row.get("old-both", {}).get("psnr", "-")
            print(f"[{k + 1}/{len(dirs)}] {row['sample']} ({row['move']['type']}, "
                  f"{'legacy' if row['legacy'] else 'new'}): fixed PSNR {f['psnr']} "
                  f"depth err {f['depth_rel_median']} | old-both PSNR {old}")
        elif (k + 1) % 500 == 0 or k + 1 == len(dirs):
            n_bad = sum(not warp_ok(r, bad_depth_err) for r in rows)
            rate = (k + 1) / max(time.time() - t0, 1e-6)
            print(f"[{k + 1}/{len(dirs)}] {n_bad} fail the warp test so far | "
                  f"{rate:.1f} samples/s, ~{(len(dirs) - k - 1) / rate / 60:.0f} min left",
                  flush=True)
    if pool:
        pool.close()
        pool.join()
    return rows, unreadable


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n", type=int, default=40, help="samples to check (0 = all)")
    ap.add_argument("--out", default="geometry_check")
    ap.add_argument("--n_strips", type=int, default=6)
    ap.add_argument("--bad_strips", type=int, default=24,
                    help="source | target | fixed strips of this many listed samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bad_depth_err", type=float, default=0.02,
                    help="median relative depth error above which a sample is "
                         "listed as inconsistent (default 0.02 = 2%%)")
    ap.add_argument("--warp_only", action="store_true",
                    help="list only warp-test failures, not samples the collector's "
                         "near-geometry rule would reject")
    ap.add_argument("--hypotheses", nargs="+", default=list(HYPOTHESES),
                    choices=list(HYPOTHESES),
                    help="which to score; 'fixed' alone is enough for the verdict "
                         "and ~2x faster on legacy data")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    ap.add_argument("--town", nargs="+", help="only these towns' samples (e.g. after a top-up)")
    ap.add_argument("--from_summary", metavar="SUMMARY_JSON",
                    help="re-use the per-sample rows of an earlier run instead of "
                         "rendering (verdicts, lists and tables are re-derived)")
    ap.add_argument("--quarantine", metavar="LIST",
                    help="do not check: move the samples named in LIST into "
                         "<data_dir>/_quarantine/ and exit")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if args.quarantine:
        quarantine(data_dir, Path(args.quarantine))
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _init_worker()
    cfg = _W["cfg"]
    if args.from_summary:
        prev = json.loads(Path(args.from_summary).read_text())
        rows, unreadable = prev["rows"], prev.get("unreadable", [])
        hyp_names = [n for n in HYPOTHESES if rows and n in rows[0]]
        by_name = {r["sample"]: data_dir / r["sample"] for r in rows}
        print(f"{len(rows)} rows from {args.from_summary} (no rendering)")
    else:
        hyp_names = [n for n in HYPOTHESES if n in args.hypotheses]
        if "fixed" not in hyp_names:
            raise SystemExit("--hypotheses must include 'fixed' (the verdict uses it)")
        dirs = sorted(d for d in data_dir.iterdir()
                      if d.is_dir() and not d.name.startswith(("_", "."))
                      and (d / "camera.json").exists()
                      and (not args.town or p.sample_town(d.name) in args.town))
        if not dirs:
            raise SystemExit(f"no samples under {args.data_dir}")
        random.Random(args.seed).shuffle(dirs)
        if args.n > 0:
            dirs = dirs[:args.n]
        rows, unreadable = scan(dirs, hyp_names, args.workers, args.bad_depth_err)
        by_name = {d.name: d for d in dirs}

    for k, row in enumerate(rows[:args.n_strips]):
        if by_name[row["sample"]].is_dir():
            write_strip(by_name[row["sample"]], out / f"strip_{k:02d}_{row['sample']}.png")

    def agg(key, name):
        v = [r[name][key] for r in rows if r[name][key] is not None]
        return round(float(np.median(v)), 4) if v else None

    summary = {name: {key: agg(key, name)
                      for key in ("psnr", "depth_rel_median", "depth_inlier_5pct", "covis_frac")}
               for name in hyp_names}
    print("\nMEDIAN over samples          PSNR   depth-err  inliers<5%  co-visible")
    for name, s_ in summary.items():
        print(f"  {name:<10} {str(s_['psnr']):>18} {str(s_['depth_rel_median']):>10} "
              f"{str(s_['depth_inlier_5pct']):>11} {str(s_['covis_frac']):>11}")
    best = min((n for n in hyp_names if summary[n]["depth_rel_median"] is not None),
               key=lambda n: summary[n]["depth_rel_median"], default=None)

    bad_rows = []
    for r in rows:
        r.pop("cause", None)
        cause = verdict(r, args.bad_depth_err, cfg, args.warp_only)
        if cause:
            r["cause"] = cause
            bad_rows.append(r)
    bad_rows += [{"sample": r["sample"], "cause": "unreadable", "error": r["error"]}
                 for r in unreadable]
    flagged = {r["sample"] for r in bad_rows}
    (out / "bad_samples.txt").write_text("".join(f"{r['sample']}\n" for r in bad_rows))
    with open(out / "bad_samples.tsv", "w") as f:
        f.write("sample\tcause\tdepth_rel_median\tcovis_frac\tsrc_lt_2m\ttgt_lt_2m"
                "\tmove_type\tprofile\tturn_deg\n")
        for r in bad_rows:
            if r["cause"] == "unreadable":
                f.write(f"{r['sample']}\tunreadable\t\t\t\t\t\t\t\n")
                continue
            f.write(f"{r['sample']}\t{r['cause']}\t{r['fixed']['depth_rel_median']}"
                    f"\t{r['fixed']['covis_frac']}\t{r['near']['src']['lt_2m']}"
                    f"\t{r['near']['tgt']['lt_2m']}\t{r['move']['type']}\t{r['profile']}"
                    f"\t{r['turn_deg']}\n")
    n_total = len(rows) + len(unreadable)
    n_warp = sum(warp_ok(r, args.bad_depth_err) for r in rows)
    print(f"\nPass the warp test (fixed depth error <= {args.bad_depth_err:.0%}): "
          f"{n_warp}/{n_total}")
    print(f"Listed (warp failures{'' if args.warp_only else ' + near-geometry rule'}): "
          f"{len(bad_rows)}/{n_total} in {out / 'bad_samples.txt'} (causes in bad_samples.tsv)")
    print(f"Best-matching geometry: {best}"
          + ("  (as expected)" if best == "fixed" else "  <-- NOT the fixed pipeline: investigate"))
    causes = Counter(r["cause"] for r in bad_rows)
    if causes:
        print(f"Causes: {dict(causes.most_common())}")

    tables = {
        "by_town": breakdown(rows, lambda r: r["town"], flagged),
        "by_profile": breakdown(rows, lambda r: r["profile"], flagged),
        "by_move_type": breakdown(rows, lambda r: r["move"]["type"], flagged),
        "by_turn_bin": breakdown(rows, lambda r: turn_bin(r["turn_deg"]), flagged),
    }
    for title, table in tables.items():
        print_breakdown(title.replace("by_", "by "), table)
    by_type = {t: {"n": v["n"], "fixed_depth_rel_median": v["fixed_depth_rel_median"]}
               for t, v in tables["by_move_type"].items()}

    # How close to the camera do samples that PASS the warp test get?
    # Calibrates the collector's near-geometry rule (Config.max_near2_frac).
    good = [r for r in rows if warp_ok(r, args.bad_depth_err)]
    near_pct = {}
    for view in ("src", "tgt"):
        for thr in ("lt_near_depth_m", "lt_2m"):
            v = np.array([r["near"][view][thr] for r in good]) if good else np.zeros(1)
            near_pct[f"{view}_{thr}"] = {q: round(float(np.percentile(v, q)), 4)
                                         for q in (50, 99, 99.9)}
    print("\nPassing the warp test: share of the view closer than 0.75 m / 2 m "
          "(percentiles 50 / 99 / 99.9)")
    for key, v in near_pct.items():
        print(f"  {key:<20} {v[50]:.4f} / {v[99]:.4f} / {v[99.9]:.4f}")

    bad_dir = out / "bad"
    shown = [r for r in bad_rows if r["cause"] != "unreadable"
             and by_name[r["sample"]].is_dir()][:args.bad_strips]
    if shown:
        bad_dir.mkdir(exist_ok=True)
        for r in shown:
            write_strip(by_name[r["sample"]], bad_dir / f"{r['cause']}_{r['sample']}.jpg",
                        names=("fixed",), jpg=True)

    (out / "summary.json").write_text(json.dumps(
        {"n": len(rows), "summary": summary, "by_move_type": by_type,
         "best": best, "n_bad": len(bad_rows), "bad_depth_err": args.bad_depth_err,
         "warp_only": args.warp_only, "n_warp_ok": n_warp,
         "near_rule": {"near_depth_m": cfg.near_depth_m, "max_frac": cfg.max_target_near_frac,
                       "near2_depth_m": cfg.near2_depth_m, "max_near2_frac": cfg.max_near2_frac},
         "causes": dict(causes), "breakdowns": tables, "near_percentiles_warp_ok": near_pct,
         "unreadable": unreadable, "rows": rows}, indent=1))
    print(f"\nWrote {out / 'summary.json'}, {min(args.n_strips, len(rows))} strips "
          f"(source | target | fixed | old-both) and {len(shown)} listed-sample strips in {bad_dir}")


if __name__ == "__main__":
    main()
