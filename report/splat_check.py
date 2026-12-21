"""The SPLAT check of 12 Nov 2026 (new_weekly_plan.txt, AMODAL TRACK), read by its
declared rule.

Does the coarse renderer's splat radius, rather than the flat billboard, keep
an oracle completion from being drawn? Six coarse-only eval_amodal runs on the
same val frames, ground-truth geometry: a front-end that completes nothing
("none") and --oracle mask_rgb ("oracle"), at Config.splat_radius 2 (the
renderer every model was trained on), 1 and 0.

    python report/splat_check.py [--inputs report/inputs/splat_check] [--data_dir DIR]

--data_dir: the val dataset the runs were scored on; with it the intervals
resample whole camera positions (the 9 Nov rule), without it frames.
Reads <inputs>/{none,oracle}_r{2,1,0}.json(.gz). Needs numpy and the project's
pipeline2_provenance (its diffusion imports are stubbed when missing).
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_provenance_selftest  # noqa: F401,E402  (stubs diffusers / accelerate / peft if absent)
import pipeline2_provenance as pv  # noqa: E402

RADII = (2, 1, 0)
PART = "occluded_strict"


def load(folder: Path, name: str) -> dict:
    for p, op in ((folder / f"{name}.json", open), (folder / f"{name}.json.gz", gzip.open)):
        if p.exists():
            with op(p, "rt") as f:
                return json.load(f)
    raise SystemExit(f"missing {folder / name}.json(.gz)")


def psnr(r: dict, key: str, err: str = "sse"):
    n, sse = r.get(f"{key}_px", 0), r.get(f"{key}_{err}_model")
    if not n or sse is None or sse <= 0:
        return None
    return 10.0 * math.log10(255.0 ** 2 / (sse / (3.0 * n)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=str(HERE / "inputs" / "splat_check"))
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()
    folder = Path(a.inputs)
    runs = {(f, r): load(folder, f"{f}_r{r}") for f in ("none", "oracle") for r in RADII}
    keyed = {k: {(x["sample"], x["instance_id"]): x for x in v["records"]} for k, v in runs.items()}
    common = sorted(set.intersection(*(set(v) for v in keyed.values())))
    pos, unit = pv.position_groups({k[0] for k in common}, a.data_dir, "auto")
    grp = (lambda s: pos[s]) if pos else (lambda s: s)
    n_samples = {v["n_samples"] for v in runs.values()}
    print(f"{len(common)} actors in all six runs, {sorted(n_samples)} samples each; intervals "
          f"resample whole {'camera positions' if pos else 'frames'} ({unit})")

    def people(hid20: bool):
        return [k for k in common if keyed[("none", 2)][k]["category"] == "person"
                and (not hid20 or (keyed[("none", 2)][k].get("src_hidden_frac") or 0.0)
                     >= pv.AMODAL_HID20)]

    def ci(d, g):
        m, lo, hi = pv._cluster_bootstrap_ci(d, g)
        return "--" if m is None else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={len(d)}, {len(set(g))} clusters)"

    for hid20 in (False, True):
        ks = people(hid20)
        title = f"people >= {pv.AMODAL_HID20:.0%} hidden" if hid20 else "all people"
        print(f"\n== person / {PART}, {title} ==")
        print(f"{'run':<12}{'people':>7}{'px':>8}{'PSNR':>8}{'LF PSNR':>9}{'covered':>9}"
              f"{'completed':>11}{'person-labelled':>17}{'sil recall':>12}{'real photo':>12}")
        share = {}
        for front in ("none", "oracle"):
            for r in RADII:
                rs = [keyed[(front, r)][k] for k in ks]
                s = pv._summarise_amodal(rs)["person"][PART]
                share[(front, r)] = s["completed_frac"]
                f = lambda v, w, d=2: f"{v:>{w}.{d}f}" if v is not None else f"{'--':>{w}}"
                p = lambda v, w: f"{v:>{w}.1%}" if v is not None else f"{'--':>{w}}"
                print(f"{front + '_r' + str(r):<12}{s['actors']:>7}{s['px']:>8}"
                      + f(s["psnr_model"], 8) + f(s["psnr_lf_model"], 9) + p(s["covered_frac"], 9)
                      + p(s["completed_frac"], 11) + p(s["labelled_frac"], 17)
                      + p(s["sil_recall_model"], 12) + p(s["sil_recall_target"], 12))
        print("the oracle's gain over no completion, paired per person:")
        gains = {}
        for r in RADII:
            d, g, ds, gs = [], [], [], []
            for k in ks:
                pa, pb = psnr(keyed[("none", r)][k], PART), psnr(keyed[("oracle", r)][k], PART)
                if pa is not None and pb is not None:
                    d.append(pb - pa)
                    g.append(grp(k[0]))
                    gains.setdefault(k, {})[r] = pb - pa
                ra, rb = keyed[("none", r)][k], keyed[("oracle", r)][k]
                n = ra.get(f"{PART}_px", 0)
                if n and f"{PART}_sse_model" in ra and f"{PART}_sil_model" in ra:
                    ds.append((rb[f"{PART}_sil_model"] - ra[f"{PART}_sil_model"]) / n)
                    gs.append(grp(k[0]))
            print(f"  radius {r}: PSNR {ci(d, g)} dB | silhouette recall {ci(ds, gs)}")
        both = [k for k in ks if 0 in gains.get(k, {}) and 2 in gains.get(k, {})]
        dd = [gains[k][0] - gains[k][2] for k in both]
        print(f"  radius 0's gain minus radius 2's: {ci(dd, [grp(k[0]) for k in both])} dB")
        if not hid20:
            s2, s0 = share[("oracle", 2)], share[("oracle", 0)]
            m = pv._cluster_bootstrap_ci(dd, [grp(k[0]) for k in both])[0]
            print("\nDECLARED READING (new_weekly_plan.txt, SPLAT):")
            print(f"  the oracle's completed share of the hidden pixels: radius 2 {s2:.1%}, "
                  f"radius 0 {s0:.1%} -> x{s0 / s2 if s2 else float('nan'):.2f} "
                  f"(rule: at least x2) -> {'YES' if s2 and s0 >= 2 * s2 else 'NO'}")
            print(f"  radius 0's oracle gain minus radius 2's: {m:+.2f} dB (rule: >= 1 dB) -> "
                  f"{'YES' if m is not None and m >= 1.0 else 'NO'}")

    # what the radius does to everything the photo DID show (the price of a small splat)
    print("\n== the parts the photo showed (observed), no completion ==")
    print(f"{'run':<12}{'category':<10}{'actors':>7}{'px':>10}{'PSNR':>8}{'covered':>9}"
          f"{'sil recall':>12}{'real photo':>12}")
    for r in RADII:
        s = pv._summarise_amodal([keyed[("none", r)][k] for k in common])
        for cat in ("person", "vehicle"):
            o = s[cat]["observed"]
            print(f"{'none_r' + str(r):<12}{cat:<10}{o['actors']:>7}{o['px']:>10}"
                  f"{o['psnr_model']:>8.2f}{o['covered_frac']:>9.1%}"
                  f"{o['sil_recall_model']:>12.1%}{o['sil_recall_target']:>12.1%}")


if __name__ == "__main__":
    main()
