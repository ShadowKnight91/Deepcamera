"""The CUT check of 12 Nov 2026 (new_weekly_plan.txt, AMODAL TRACK), read by its
declared rule.

Config.proxy_carve cuts each vehicle's proxy mesh wherever the source photo saw
past it. This scores all of val (eval_amodal, coarse render, splat radius 2)
with and without the cut: ground-truth geometry with no completion and with
the oracle completion, and estimated geometry (the base depth model, ruler
2.033 m, global factor 1.327) with no completion.

    python report/cut_check.py [--inputs report/inputs/cut_check] [--data_dir DIR]

Reads <inputs>/{none,oracle}_r2[_carve].json(.gz) and none_r2[_carve]_est.json(.gz).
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

STRICT = "occluded_strict"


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


def lf(r: dict, key: str):
    return psnr(r, key, "lfsse")


def sil(r: dict, key: str):
    n = r.get(f"{key}_px", 0)
    if not n or f"{key}_sil_model" not in r or f"{key}_sse_model" not in r:
        return None
    return r[f"{key}_sil_model"] / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=str(HERE / "inputs" / "cut_check"))
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()
    folder = Path(a.inputs)
    names = ("none_r2", "none_r2_carve", "oracle_r2", "oracle_r2_carve")
    est_names = ("none_r2_est", "none_r2_carve_est")
    has_est = all((folder / f"{n}.json").exists() or (folder / f"{n}.json.gz").exists()
                  for n in est_names)
    if has_est:
        names += est_names
    else:
        print("(the estimated-geometry pair is not in the inputs yet: ground truth only)")
    runs = {n: load(folder, n) for n in names}
    keyed = {n: {(x["sample"], x["instance_id"]): x for x in v["records"]} for n, v in runs.items()}
    common = sorted(set.intersection(*(set(v) for v in keyed.values())))
    pos, unit = pv.position_groups({k[0] for k in common}, a.data_dir, "auto")
    grp = (lambda s: pos[s]) if pos else (lambda s: s)
    print(f"{len(common)} actors in all {len(runs)} runs, {sorted({v['n_samples'] for v in runs.values()})} "
          f"samples; intervals resample whole {'camera positions' if pos else 'frames'} ({unit})")
    cat_of = {k: keyed["none_r2"][k]["category"] for k in common}
    people = [k for k in common if cat_of[k] == "person"]
    vehicles = [k for k in common if cat_of[k] != "person"]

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

    def part_rows(title, off, on, rows):
        print(f"\n== {title}: cut minus no cut, paired per actor ==")
        print(f"{'category / part':<26}{'px':>10}{'no cut':>8}{'cut':>8}{'covered':>9}{'cut':>8}   PSNR")
        out = {}
        for cat, keys, part in rows:
            sa = pv._summarise_amodal([keyed[off][k] for k in keys])[cat][part]
            sb = pv._summarise_amodal([keyed[on][k] for k in keys])[cat][part]
            if not sa["px"] or sa["psnr_model"] is None:
                continue
            d = paired(keys, off, on, psnr, part)
            out[(cat, part)] = d
            print(f"{cat + ' / ' + part:<26}{sa['px']:>10}{sa['psnr_model']:>8.2f}{sb['psnr_model']:>8.2f}"
                  f"{sa['covered_frac']:>9.1%}{sb['covered_frac']:>8.1%}   {show(*d, ' dB')}")
        return out

    rows = [("person", people, "observed"), ("person", people, "unseen"),
            ("person", people, STRICT), ("vehicle", vehicles, "observed"),
            ("vehicle", vehicles, "unseen"), ("vehicle", vehicles, STRICT)]
    gt = part_rows("ground-truth geometry, no completion", "none_r2", "none_r2_carve", rows)
    est = part_rows("ESTIMATED geometry (base depth, ruler + global), no completion",
                    "none_r2_est", "none_r2_carve_est", rows) if has_est else {}

    print(f"\n== ground-truth geometry, the oracle completion, person / {STRICT} ==")
    print(f"{'run':<18}{'people':>7}{'px':>8}{'PSNR':>8}{'LF PSNR':>9}{'completed':>11}"
          f"{'sil recall':>12}{'real photo':>12}")
    for n in ("none_r2", "none_r2_carve", "oracle_r2", "oracle_r2_carve"):
        s = pv._summarise_amodal([keyed[n][k] for k in people])["person"][STRICT]
        print(f"{n:<18}{s['actors']:>7}{s['px']:>8}{s['psnr_model']:>8.2f}{s['psnr_lf_model']:>9.2f}"
              f"{s['completed_frac']:>11.1%}{s['sil_recall_model']:>12.1%}"
              f"{s['sil_recall_target']:>12.1%}")
    o_p = paired(people, "oracle_r2", "oracle_r2_carve", psnr, STRICT)
    o_l = paired(people, "oracle_r2", "oracle_r2_carve", lf, STRICT)
    o_s = paired(people, "oracle_r2", "oracle_r2_carve", sil, STRICT)
    print("the oracle, cut minus no cut, paired per person:")
    print(f"  PSNR {show(*o_p, ' dB')} | low-frequency PSNR {show(*o_l, ' dB')}")
    print(f"  silhouette recall {show(*o_s)}")
    for nm, tail in (("no cut", ""), ("cut", "_carve")):
        g = paired(people, "none_r2" + tail, "oracle_r2" + tail, psnr, STRICT)
        print(f"  the oracle's gain over no completion, {nm}: {show(*g, ' dB')}")

    yes = lambda b: "YES" if b else "NO"
    v_un, p_ob = gt[("vehicle", "unseen")], gt[("person", "observed")]
    c1 = v_un[0] is not None and v_un[0] >= -0.15
    c2a = p_ob[0] is not None and p_ob[0] >= 0.3 and p_ob[1] > 0
    c2b = o_s[0] is not None and o_s[0] >= 0.05 and o_s[1] > 0
    print("\nDECLARED READING (new_weekly_plan.txt, CUT), ground-truth geometry:")
    print(f"  (1) vehicles' unseen sides lose at most 0.15 dB: {v_un[0]:+.2f} dB -> {yes(c1)}")
    print(f"  (2) people's visible parts gain >= 0.3 dB, interval above 0: {p_ob[0]:+.2f} "
          f"[{p_ob[1]:+.2f}, {p_ob[2]:+.2f}] -> {yes(c2a)}")
    print(f"      or the oracle's hidden-part silhouette recall gains >= 0.05, interval above 0: "
          f"{o_s[0]:+.3f} [{o_s[1]:+.3f}, {o_s[2]:+.3f}] -> {yes(c2b)}")
    print(f"  (3) => on ground-truth geometry {'the cut is worth having' if c1 and (c2a or c2b) else 'the cut stays off' if c1 else 'fix the rule first: it cuts real car'}")
    e_un, e_ob = est.get(("vehicle", "unseen")), est.get(("person", "observed"))
    if e_un and e_ob:
        e1 = e_un[0] >= -0.15
        e2 = e_ob[0] >= 0.3 and e_ob[1] > 0
        print("\nDECLARED READING (new_weekly_plan.txt, CUT (4) and TOLERANCE), estimated geometry "
              "(base depth, ruler + global factor), the cautious rule:")
        print(f"  (1) vehicles' unseen sides lose at most 0.15 dB: {e_un[0]:+.2f} "
              f"[{e_un[1]:+.2f}, {e_un[2]:+.2f}] -> {yes(e1)}")
        print(f"  people's visible parts gain >= 0.3 dB, interval above 0: {e_ob[0]:+.2f} "
              f"[{e_ob[1]:+.2f}, {e_ob[2]:+.2f}] -> {yes(e2)}")
        print("  => " + ("fix the tolerance first: it still cuts real car" if not e1 else
                       "the Sol check with the fine-tuned depth comes first, then the decision"
                       if e2 else
                       "harmless and useless under this depth: the cut stays off for the "
                       "estimated pair (revisit only if pipeline2_cut_check.sbatch shows "
                       ">= 0.3 dB with the fine-tuned depth)"))


if __name__ == "__main__":
    main()
