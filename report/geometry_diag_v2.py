"""Val, estimated geometry, coarse renders: the declared reading of the depth-shape
diagnostic (job 855731, the 1 Nov code: remap, lowfreq_oracle, edge_oracle,
ruler_edge<tau>), new_weekly_plan.txt Week 2 C, "Declared reading of (b)".
    python report/geometry_diag_v2.py
Reads report/inputs/geometry_diag_855731/inspect_geometry.json and, as a check,
report/inputs/geometry_diag_3801/default/ (the 9 original variants must match it
exactly: the common pixel set comes from them alone).

Every contrast is A minus B over the same 200 val frames: the mean per-frame PSNR
difference with a 95% bootstrap CI over frames (what inspect_geometry prints as
"vs ruler"), and the difference of the pooled PSNRs (the "fill" columns).
"fill" = the pixels the source could have seen, every hole Telea-filled alike."""
import json
import math
from pathlib import Path

import numpy as np

IN = Path(__file__).resolve().parent / "inputs"
NEW = IN / "geometry_diag_855731" / "inspect_geometry.json"
OLD = IN / "geometry_diag_3801" / "default" / "inspect_geometry.json"
ORIG = ("est", "scale_oracle", "scale_global", "scale_ruler", "scale_height",
        "scale_height_true", "labels_gt", "depth_gt", "gt")
TAUS = ("ruler_edge0.005", "ruler_edge0.01", "ruler_edge0.02")
N_BOOT = 4000


def frame_psnr(x: dict, rg: str):
    px, sse = x.get(f"px_{rg}"), x.get(f"sse_{rg}", 0)
    return 10 * math.log10(255.0 ** 2 * 3 * px / sse) if px and sse > 0 else None


def paired(rows, a, b, rg, rng):
    """Mean per-frame PSNR(a) - PSNR(b), 95% bootstrap CI, n frames."""
    d = [pa - pb for v in rows
         if (pa := frame_psnr(v[a], rg)) is not None and (pb := frame_psnr(v[b], rg)) is not None]
    d = np.asarray(d)
    boot = [rng.choice(d, len(d)).mean() for _ in range(N_BOOT)]
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(d)


def pooled(rows, a, b, rg, rng):
    """Pooled PSNR(a) - pooled PSNR(b), frames resampled for the CI."""
    get = lambda n, k: np.array([v[n].get(f"{k}_{rg}", 0) for v in rows], float)
    pa, sa, pb, sb = get(a, "px"), get(a, "sse"), get(b, "px"), get(b, "sse")
    f = lambda i: 10 * math.log10(pa[i].sum() / sa[i].sum()) - 10 * math.log10(pb[i].sum() / sb[i].sum())
    idx = np.arange(len(rows))
    boot = [f(rng.choice(idx, len(idx))) for _ in range(N_BOOT)]
    return f(idx), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fmt(m, lo, hi):
    star = "*" if lo > 0 or hi < 0 else " "
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}"


def check_unchanged(new: dict) -> str:
    """The 9 original variants, per frame, against job 3801."""
    if not OLD.exists():
        return "job 3801 inputs missing: not checked"
    old = {r["sample"]: r for r in json.loads(OLD.read_text())["rows"]}
    keys = ("hole", "px_all", "sse_all", "px_person", "sse_person", "px_vehicle", "sse_vehicle",
            "scale", "factor")
    bad = sum(1 for r in new["rows"] for v in ORIG for k in keys
              if r["variants"].get(v, {}).get(k) != old.get(r["sample"], {}).get("variants", {})
              .get(v, {}).get(k))
    same = set(old) == {r["sample"] for r in new["rows"]}
    return (f"the 9 original variants match job 3801 frame for frame ({len(old)} frames)"
            if same and not bad else f"MISMATCH with job 3801: {bad} values, same frames {same}")


def main():
    new = json.loads(NEW.read_text())
    rows = [r["variants"] for r in new["rows"] if r.get("variants")]
    sv = new["summary"]["variants"]
    rng = np.random.default_rng(0)
    print(f"job {new['slurm_job_id']}, {new['split']}, {len(rows)} frames; "
          f"{new['geometry']['depth_model']}")
    print(f"check: {check_unchanged(new)}")

    print("\nTHE DECLARED READING (fill, paired; pooled where shown)")
    tau = max(TAUS, key=lambda t: sv[t]["psnr_fill"])
    m, lo, hi, _ = paired(rows, tau, "scale_ruler", "fill_all", rng)
    print(f"  1. tau* = {tau[len('ruler_edge'):]} (fill PSNR "
          + ", ".join(f"{t[len('ruler_edge'):]} {sv[t]['psnr_fill']:.2f}" for t in TAUS) + ")")
    print(f"     {tau} - scale_ruler          {fmt(m, lo, hi)}  -> "
          + ("CI above 0: full eval with DEPTH_EDGE" if lo > 0 else "CI not above 0: no full eval")
          + f"; {'>=' if m >= 1 else '<'} 1 dB coarse")
    lf = paired(rows, "lowfreq_oracle", "scale_oracle", "fill_all", rng)
    rm = paired(rows, "remap", "scale_global", "fill_all", rng)
    print(f"  2. lowfreq_oracle - scale_oracle   {fmt(*lf[:3])}  pooled {fmt(*pooled(rows, 'lowfreq_oracle', 'scale_oracle', 'fill_all', rng))}"
          f"  -> {'>=' if lf[0] >= 1 else '<'} 1 dB")
    print(f"     remap - scale_global            {fmt(*rm[:3])}  -> {'>=' if rm[0] >= 0.5 else '<'} 0.5 dB: "
          + ("remap" if rm[0] >= 0.5 else "fine-tune the depth model (cross-fitted by town)"))
    hf = paired(rows, "depth_gt", "lowfreq_oracle", "fill_all", rng)
    eo = paired(rows, "edge_oracle", "scale_oracle", "fill_all", rng)
    print(f"  3. depth_gt - lowfreq_oracle       {fmt(*hf[:3])}  pooled {fmt(*pooled(rows, 'depth_gt', 'lowfreq_oracle', 'fill_all', rng))}"
          f"  -> {'>=' if hf[0] >= 1 else '<'} 1 dB")
    print(f"     edge_oracle - scale_oracle      {fmt(*eo[:3])}; {tau} recovers {m:+.2f}, "
          + ("LESS than half of it: edge snapping" if m < eo[0] / 2
             else "not less than half of it: edge snapping not triggered"))

    print("\nCONTRASTS by region (paired mean [95% CI]; * = CI excludes 0)")
    pairs = [(t, "scale_ruler") for t in TAUS] + [
        ("scale_oracle", "scale_ruler"), ("lowfreq_oracle", "scale_oracle"),
        ("depth_gt", "lowfreq_oracle"), ("edge_oracle", "scale_oracle"),
        ("remap", "scale_global"), ("labels_gt", "scale_oracle"), ("depth_gt", "scale_ruler")]
    print(f"  {'A - B':34s} {'fill':>22s} {'fill, people':>22s} {'common px':>22s}")
    for a, b in pairs:
        cells = [fmt(*paired(rows, a, b, rg, rng)[:3]) for rg in ("fill_all", "fill_person", "all")]
        print(f"  {a + ' - ' + b:34s} " + " ".join(f"{c:>22s}" for c in cells))

    print("\nSTREAKS AND HOLES (means over frames)")
    print(f"  {'variant':18s} {'streak':>7s} {'edges':>6s} {'holes':>6s}  "
          f"{'fill':>6s} {'people':>6s}")
    for name in ("scale_ruler",) + TAUS + ("scale_oracle", "edge_oracle", "lowfreq_oracle", "depth_gt"):
        e = sv[name]
        ef = "--" if e["edge_frac"] is None else f"{e['edge_frac']:.3f}"
        print(f"  {name:18s} {e['streak']:7.3f} {ef:>6s} {e['hole']:6.3f}  "
              f"{e['psnr_fill']:6.2f} {e['psnr_fill_person']:6.2f}")


if __name__ == "__main__":
    main()
