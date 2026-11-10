"""The declared reading of the fine-tuned depth (new_weekly_plan.txt Week 2 C (d),
written 10 Nov 2026 before any result): val, coarse renders, the 200 frames of
job 855731.
    python report/depth_ft_reading.py [--crossfit <its inspect_geometry.json>]
Default inputs: report/inputs/geometry_diag_855731/ (the off-the-shelf model, its
scale_ruler the deployable baseline) and report/inputs/geometry_diag_ft/ (the
crossfit_<name> set of pipeline2_geometry_diag.sbatch DEPTH_CROSSFIT=...).

The rule, as declared:
  - The fine-tuned depth, under its own calibration -- whichever of none, global
    and ruler leaves the least scale error on its out-of-fold training frames
    (inspect_geometry --edge_base auto picks it there, never on val) -- replaces
    the ruler for the retrain if it beats the off-the-shelf scale_ruler on the
    fill pixels, paired by frame, with the 95% CI above 0.
  - Its edge filter: tau* = the edge variant (on that calibration) with the best
    fill PSNR; it goes on top if its paired gain over the calibration alone has
    the CI above 0.
  - A gain >= 1 dB makes it a fix the retrain must wait for (the 1 dB rule).
The fill pixels are defined by the ground truth (the GT render plus its
disocclusions), so the two runs' frames pair exactly; the script checks that."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

IN = Path(__file__).resolve().parent / "inputs"
DEFAULT = IN / "geometry_diag_855731" / "inspect_geometry.json"
CROSSFIT = IN / "geometry_diag_ft" / "inspect_geometry.json"
PREFIX = {"scale_ruler": "ruler_edge", "scale_global": "global_edge", "est": "est_edge"}
N_BOOT = 4000


def frame_psnr(x: dict, rg: str):
    px, sse = x.get(f"px_{rg}"), x.get(f"sse_{rg}", 0)
    return 10 * math.log10(255.0 ** 2 * 3 * px / sse) if px and sse > 0 else None


def paired(pairs, rg: str, rng) -> tuple:
    """Mean per-frame PSNR(a) - PSNR(b) over (a, b) variant records, 95% bootstrap CI, n."""
    d = np.asarray([pa - pb for a, b in pairs
                    if (pa := frame_psnr(a, rg)) is not None and (pb := frame_psnr(b, rg)) is not None])
    if not len(d):
        return None, None, None, 0
    boot = [rng.choice(d, len(d)).mean() for _ in range(N_BOOT)]
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(d)


def pooled(recs, rg: str):
    px = sum(r.get(f"px_{rg}", 0) for r in recs)
    sse = sum(r.get(f"sse_{rg}", 0) for r in recs)
    return 10 * math.log10(255.0 ** 2 * 3 * px / sse) if px and sse > 0 else None


def fmt(m, lo, hi) -> str:
    if m is None:
        return "--"
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("*" if lo > 0 or hi < 0 else " ")


def reading(default: dict, ft: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d_rows = {r["sample"]: r["variants"] for r in default["rows"] if r.get("variants")}
    f_rows = {r["sample"]: r["variants"] for r in ft["rows"] if r.get("variants")}
    common = sorted(set(d_rows) & set(f_rows))
    if not common:
        raise SystemExit("the two runs share no frame")
    mismatch = [s for s in common
                if d_rows[s]["gt"].get("px_fill_all") != f_rows[s]["gt"].get("px_fill_all")]
    if mismatch:
        raise SystemExit(f"{len(mismatch)} frames have different fill pixels in the two runs, "
                         f"e.g. {mismatch[:3]}: not the same frames or not the same moves")
    cal = ft.get("calibration") or {}
    base = cal.get("edge_base") or "scale_ruler"
    out = {"n_common": len(common), "n_default": len(d_rows), "n_ft": len(f_rows),
           "base": base, "base_from": cal.get("edge_base_from"),
           "fit_err": ((ft.get("fit") or {}).get("scale_err_left") or {})}
    pair = lambda a_rows, a, b_rows, b: [(a_rows[s][a], b_rows[s][b]) for s in common
                                         if a in a_rows[s] and b in b_rows[s]]
    # 1. The fine-tuned depth under its calibration vs the off-the-shelf ruler.
    p1 = pair(f_rows, base, d_rows, "scale_ruler")
    out["vs_ruler"] = {rg: paired(p1, rg, rng) for rg in ("fill_all", "fill_person")}
    out["vs_ruler_pooled"] = {rg: pooled([a for a, _ in p1], rg) - pooled([b for _, b in p1], rg)
                              for rg in ("fill_all", "fill_person")}
    m, lo, _hi, _n = out["vs_ruler"]["fill_all"]
    out["replaces_ruler"] = bool(lo is not None and lo > 0)
    out["one_db"] = bool(m is not None and m >= 1.0)
    # 2. Its edge filter.
    taus = [float(t) for t in cal.get("edge_taus") or ()]
    names = [f"{PREFIX[base]}{t:g}" for t in taus]
    have = [n for n in names if n in (ft["summary"].get("variants") or {})]
    if have:
        sv = ft["summary"]["variants"]
        best = max(have, key=lambda n: sv[n]["psnr_fill"])
        p2 = pair(f_rows, best, f_rows, base)
        e = paired(p2, "fill_all", rng)
        out["edge"] = {"fill": {n: sv[n]["psnr_fill"] for n in have}, "tau_star": best,
                       "vs_base": e, "on_top": bool(e[1] is not None and e[1] > 0)}
    # 3. Context: what is left to the true depth, in each run.
    out["left_to_depth_gt"] = {
        "default (from scale_ruler)": paired(pair(d_rows, "depth_gt", d_rows, "scale_ruler"),
                                             "fill_all", rng),
        f"fine-tuned (from {base})": paired(pair(f_rows, "depth_gt", f_rows, base),
                                            "fill_all", rng)}
    out["depth"] = {"default": default["summary"].get("depth"), "ft": ft["summary"].get("depth")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--default", default=str(DEFAULT))
    ap.add_argument("--crossfit", default=str(CROSSFIT))
    a = ap.parse_args()
    default, ft = (json.loads(Path(p).read_text()) for p in (a.default, a.crossfit))
    r = reading(default, ft)
    xf = (ft.get("geometry") or {}).get("depth_crossfit")
    print(f"default: job {default.get('slurm_job_id')}, {r['n_default']} frames; fine-tuned: job "
          f"{ft.get('slurm_job_id')}, {r['n_ft']} frames; {r['n_common']} paired")
    if xf:
        print("  folds: " + ", ".join(f"{k} {v}" for k, v in xf["folds"].items()))
    dd, df = r["depth"]["default"] or {}, r["depth"]["ft"] or {}
    g = lambda d, k: "--" if d.get(k) is None else f"{d[k]:.3f}"
    print(f"  depth on val: scale {g(dd, 'scale_median')} -> {g(df, 'scale_median')}, AbsRel "
          f"{g(dd, 'absrel')} -> {g(df, 'absrel')}, after the scale {g(dd, 'absrel_scaled')} -> "
          f"{g(df, 'absrel_scaled')}, delta<1.25 {g(dd, 'delta1')} -> {g(df, 'delta1')}")
    fe = r["fit_err"]
    if fe:
        print("  scale error left on its training frames (median |log|): " + ", ".join(
            f"{k} {v['median']:.3f}" for k, v in fe.items() if v.get("median") is not None))
    print(f"  its calibration: {r['base']} ({r['base_from']})")
    print("\nTHE DECLARED READING (fill pixels, paired by frame; * = 95% CI excludes 0)")
    v = r["vs_ruler"]
    print(f"  1. fine-tuned ({r['base']}) - off-the-shelf scale_ruler: {fmt(*v['fill_all'][:3])} "
          f"(pooled {r['vs_ruler_pooled']['fill_all']:+.2f}); people {fmt(*v['fill_person'][:3])}")
    print("     -> " + ("REPLACES the ruler for the retrain" if r["replaces_ruler"]
                        else "does NOT replace the ruler (CI not above 0)")
          + ("; >= 1 dB: the retrain waits for it" if r["one_db"] else "; < 1 dB"))
    e = r.get("edge")
    if e:
        print("  2. edge filter on it, fill PSNR: " + ", ".join(f"{n} {x:.2f}" for n, x in e["fill"].items()))
        print(f"     tau* {e['tau_star']}: {fmt(*e['vs_base'][:3])} over {r['base']} alone -> "
              + ("ON TOP" if e["on_top"] else "not on top"))
    else:
        print("  2. no edge variants on its calibration in this run")
    print("  context, left to the true depth:")
    for k, x in r["left_to_depth_gt"].items():
        print(f"     {k:28s} {fmt(*x[:3])}")


if __name__ == "__main__":
    main()
