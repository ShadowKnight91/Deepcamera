"""The PROXY check of 12 Nov 2026 (new_weekly_plan.txt, AMODAL TRACK), read by its
declared rule.

report/hidden_cover.py found the vehicles' proxy meshes drawn over a large share
of the hidden-part pixels the oracle completion should fill. This scores the
same val frames (eval_amodal, coarse render, ground-truth geometry, splat radius
2) with those meshes left out -- a bound on what cutting the proxy can buy, not
a candidate renderer: without a mesh a vehicle has no unseen sides.

    python report/proxy_check.py [--inputs report/inputs/splat_check] [--data_dir DIR]

Reads <inputs>/{none,oracle}_r2.json(.gz) and {none,oracle}_r2_noveh.json(.gz).
--data_dir: the val dataset; with it the intervals resample camera positions.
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

PART = "occluded_strict"


def load(folder: Path, name: str) -> dict:
    for p, op in ((folder / f"{name}.json", open), (folder / f"{name}.json.gz", gzip.open)):
        if p.exists():
            with op(p, "rt") as f:
                return json.load(f)
    raise SystemExit(f"missing {folder / name}.json(.gz)")


def psnr(r: dict, key: str):
    n, sse = r.get(f"{key}_px", 0), r.get(f"{key}_sse_model")
    if not n or sse is None or sse <= 0:
        return None
    return 10.0 * math.log10(255.0 ** 2 / (sse / (3.0 * n)))


def sil(r: dict, key: str):
    n = r.get(f"{key}_px", 0)
    if not n or f"{key}_sil_model" not in r or f"{key}_sse_model" not in r:
        return None
    return r[f"{key}_sil_model"] / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=str(HERE / "inputs" / "splat_check"))
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()
    folder = Path(a.inputs)
    names = ("none_r2", "oracle_r2", "none_r2_noveh", "oracle_r2_noveh")
    runs = {n: load(folder, n) for n in names}
    keyed = {n: {(x["sample"], x["instance_id"]): x for x in v["records"]} for n, v in runs.items()}
    common = sorted(set.intersection(*(set(v) for v in keyed.values())))
    pos, unit = pv.position_groups({k[0] for k in common}, a.data_dir, "auto")
    grp = (lambda s: pos[s]) if pos else (lambda s: s)
    print(f"{len(common)} actors in all four runs; intervals resample whole "
          f"{'camera positions' if pos else 'frames'} ({unit})")

    def paired(keys, a_name, b_name, value, key):
        d, g = [], []
        for k in keys:
            va, vb = value(keyed[a_name][k], key), value(keyed[b_name][k], key)
            if va is not None and vb is not None:
                d.append(vb - va)
                g.append(grp(k[0]))
        m, lo, hi = pv._cluster_bootstrap_ci(d, g)
        return m, lo, hi, len(d), len(set(g))

    def show(m, lo, hi, n, cl, unit_=""):
        return "--" if m is None else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{unit_} (n={n}, {cl} clusters)"

    people = [k for k in common if keyed["none_r2"][k]["category"] == "person"]
    vehicles = [k for k in common if keyed["none_r2"][k]["category"] != "person"]
    print(f"\n== person / {PART} ==")
    print(f"{'run':<18}{'people':>7}{'px':>8}{'PSNR':>8}{'LF PSNR':>9}{'completed':>11}"
          f"{'sil recall':>12}{'real photo':>12}")
    for n in names:
        s = pv._summarise_amodal([keyed[n][k] for k in people])["person"][PART]
        print(f"{n:<18}{s['actors']:>7}{s['px']:>8}{s['psnr_model']:>8.2f}{s['psnr_lf_model']:>9.2f}"
              f"{s['completed_frac']:>11.1%}{s['sil_recall_model']:>12.1%}"
              f"{s['sil_recall_target']:>12.1%}")
    pm = paired(people, "oracle_r2", "oracle_r2_noveh", psnr, PART)
    ps = paired(people, "oracle_r2", "oracle_r2_noveh", sil, PART)
    print("without the vehicles' proxy meshes minus with them, paired per person:")
    print(f"  the oracle:      PSNR {show(*pm, ' dB')} | silhouette recall {show(*ps)}")
    print(f"  no completion:   PSNR "
          f"{show(*paired(people, 'none_r2', 'none_r2_noveh', psnr, PART), ' dB')} | silhouette "
          f"recall {show(*paired(people, 'none_r2', 'none_r2_noveh', sil, PART))}")
    for nm, tail in (("with the meshes", ""), ("without them", "_noveh")):
        g = paired(people, "none_r2" + tail, "oracle_r2" + tail, psnr, PART)
        print(f"  the oracle's gain over no completion, {nm}: {show(*g, ' dB')}")
    print("\nDECLARED READING (new_weekly_plan.txt, PROXY), the oracle run:")
    ok_p = pm[0] is not None and pm[0] >= 1.0
    ok_s = ps[0] is not None and ps[0] >= 0.10
    print(f"  PSNR {pm[0]:+.2f} dB (rule: >= 1 dB) -> {'YES' if ok_p else 'NO'}; silhouette recall "
          f"{ps[0]:+.3f} (rule: >= 0.10) -> {'YES' if ok_s else 'NO'}  => "
          f"{'the proxy cut is worth building' if ok_p or ok_s else 'not worth building on this evidence'}")

    print("\n== what the meshes are for: every other part, no completion ==")
    print(f"{'category / part':<24}{'px':>10}{'with':>8}{'without':>9}{'covered with':>14}"
          f"{'without':>9}   paired PSNR, without - with")
    for cat, keys in (("person", people), ("vehicle", vehicles)):
        for part in ("observed", "unseen", PART):
            sa = pv._summarise_amodal([keyed["none_r2"][k] for k in keys])[cat][part]
            sb = pv._summarise_amodal([keyed["none_r2_noveh"][k] for k in keys])[cat][part]
            if not sa["px"] or sa["psnr_model"] is None:
                continue
            d = paired(keys, "none_r2", "none_r2_noveh", psnr, part)
            print(f"{cat + ' / ' + part:<24}{sa['px']:>10}{sa['psnr_model']:>8.2f}"
                  f"{sb['psnr_model']:>9.2f}{sa['covered_frac']:>14.1%}{sb['covered_frac']:>9.1%}"
                  f"   {show(*d, ' dB')}")


if __name__ == "__main__":
    main()
