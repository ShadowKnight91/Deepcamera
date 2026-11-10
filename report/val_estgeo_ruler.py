"""Val, estimated geometry: the raw depth scale (job 66967277) against the
people-as-rulers calibration (job 40438: DEPTH_RULER=2.033, DEPTH_SCALE=1.327).
    python report/val_estgeo_ruler.py
Reads report/inputs/val_estgeo/ (the raw run's geo_*.json and its .err, which
holds its head-to-heads) and report/inputs/val_estgeo_ruler/ (the ruler run's
compare JSONs). Every row is A minus B, per actor with frame-cluster CIs."""
import json
import re
from pathlib import Path

IN = Path(__file__).resolve().parent / "inputs"
RAW, RUL = IN / "val_estgeo", IN / "val_estgeo_ruler"
M, MA, C, CA = ("compositional_parity_grounded", "compositional_parity_grounded_alift",
                "controlnet", "controlnet_alift")
PAIRS = [("method vs ControlNet, both with the completer", MA, CA),
         ("method vs ControlNet, no completer", M, C),
         ("method + completer vs plain ControlNet", MA, C),
         ("completer on the method", MA, M),
         ("completer on ControlNet", CA, C)]
ROWS = [("psnr_all", None), ("psnr_disocc", None), ("psnr_model", "all"),
        ("psnr_model", "person"), ("psnr_model", "vehicle"), ("percep_model", "person")]


def raw_h2h() -> dict:
    """{(A, B): {(metric, stratum): (mean, lo, hi)}} from the raw run's .err."""
    out, cur = {}, None
    head = re.compile(r"PAIRED HEAD-TO-HEAD: (\S+) \(ep \d+\) MINUS (\S+) \(ep \d+\)")
    img = re.compile(r"\[INFO\] (psnr_all|psnr_disocc)\s+([+-]\d+\.\d+)\s+\[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]")
    act = re.compile(r"\[INFO\] (psnr_model|percep_model)\s*(all|person|vehicle)\s+\d+\s+\d+\s+"
                     r"([+-]\d+\.\d+)\s+\[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]")
    for line in (RAW / "slurm.66967277.err").read_text().splitlines():
        if (h := head.search(line)):
            cur = out.setdefault((h[1], h[2]), {}) if h[1] != h[2] else None
        elif cur is not None and (m := img.search(line)) and (m[1], None) not in cur:
            cur[(m[1], None)] = tuple(float(x) for x in m.groups()[1:])
        elif cur is not None and (m := act.search(line)):
            cur.setdefault((m[1], m[2]), tuple(float(x) for x in m.groups()[2:]))
    return out


def ruler_h2h(a: str, b: str) -> dict:
    d = json.loads((RUL / f"head_to_head_{a}_vs_{b}.json").read_text())
    out = {}
    for metric, stratum in ROWS:
        x = d["metrics"][metric] if stratum is None else d["actor_cluster"][metric][stratum]
        ci = x["ci95"] if stratum is None else x["ci95_cluster"]
        out[(metric, stratum)] = (x["mean_diff"], ci[0], ci[1])
    return out


def geo(root: Path, b: str) -> dict:
    """est MINUS GT for model b: {(metric, stratum): mean}."""
    d = json.loads((root / f"geo_{b}.json").read_text())
    return {(m, s): (d["metrics"][m]["mean_diff"] if s is None
                     else d["actor_cluster"][m][s]["mean_diff"]) for m, s in ROWS}


def fmt(v) -> str:
    if v is None:
        return f"{'--':>26s}"
    m, lo, hi = v
    p = 4 if abs(m) < 0.01 or abs(hi - lo) < 0.01 else 3
    star = "*" if lo > 0 or hi < 0 else " "
    return f"{m:+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]{star}"


def main():
    raw = raw_h2h()
    gr = {b: geo(RAW, b) for b in (M, MA, C, CA)}
    gu = {b: geo(RUL, b) for b in (M, MA, C, CA)}
    print("ESTIMATED MINUS GROUND-TRUTH GEOMETRY, per model (val, 792 frames, seed 0)")
    print(f"  {'model':38s} {'row':22s} {'raw scale':>10s} {'ruler':>8s} {'gained':>8s}")
    for b in (MA, M, CA, C):
        for key in ROWS:
            name = key[0] + (f"/{key[1]}" if key[1] else "")
            print(f"  {b:38s} {name:22s} {gr[b][key]:+10.3f} {gu[b][key]:+8.3f} "
                  f"{gu[b][key] - gr[b][key]:+8.3f}")
    print()
    print("HEAD-TO-HEADS, A minus B (* = 95% CI excludes 0; per-actor CIs frame-clustered).")
    print("GT = the same difference with ground-truth geometry, derived exactly from the")
    print("geo_*.json gaps (no CI): (A-B)_est - (gapA - gapB).")
    for label, a, b in PAIRS:
        u = ruler_h2h(a, b)
        r = raw.get((a, b), {})
        print(f"\n  {label}  ({a} - {b})")
        print(f"    {'row':22s} {'GT':>8s}   {'raw scale':>26s}   {'ruler':>26s}")
        for key in ROWS:
            name = key[0] + (f"/{key[1]}" if key[1] else "")
            gt = u[key][0] - (gu[a][key] - gu[b][key])
            print(f"    {name:22s} {gt:+8.3f}   {fmt(r.get(key))}   {fmt(u[key])}")


if __name__ == "__main__":
    main()
