"""Town05 refined hidden-part rows under the strict definition (job 67007173,
the declared re-score of amodal_strategy.md B2): reproducibility against the
27 Oct run, pooled rows, the 2x2 per person, and refined minus coarse.
    python report/town05_strict.py [folder with the four eval_test_*.json]"""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pipeline2_provenance as pp
D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs" / "town05_strict"
OLD = HERE / "inputs"                       # the 27 Oct run, as first reported
RUNS = {"CN": "cn_v4", "CN+c": "cn_v4_alift", "method": "comp_v4_parity_grounded",
        "method+c": "comp_v4_parity_grounded_alift"}
load = lambda p: {(r["sample"], r["instance_id"]): r for r in json.load(open(p))["records"]}
NEW = {k: load(D / f"eval_test_checkpoints_{v}.json") for k, v in RUNS.items()}
keys = sorted(set.intersection(*(set(v) for v in NEW.values())))
person = [k for k in keys if NEW["CN"][k]["category"] == "person"]
hid20 = [k for k in person if (NEW["CN"][k].get("src_hidden_frac") or 0.0) >= pp.AMODAL_HID20]


def pooled(run, ks, part, err="sse", which="model"):
    rs = [NEW[run][k] for k in ks if f"{part}_{err}_{which}" in NEW[run][k]]   # min_px or more
    n, s = sum(r[f"{part}_px"] for r in rs), sum(r[f"{part}_{err}_{which}"] for r in rs)
    return 10 * math.log10(255 ** 2 * 3 * n / s) if s > 0 else float("nan"), len(rs)


def psnr1(r, part, err="sse", which="model"):
    n, s = r.get(f"{part}_px", 0), r.get(f"{part}_{err}_{which}")
    return None if not n or not s or s <= 0 else 10 * math.log10(255 ** 2 / (s / (3 * n)))


def paired(fa, fb, ks):
    """mean of fb - fa per actor, frame-cluster 95% CI (compare_amodal's)."""
    d, g = [], []
    for k in ks:
        a, b = fa(k), fb(k)
        if a is not None and b is not None:
            d.append(b - a)
            g.append(k[0])
    m, lo, hi = pp._cluster_bootstrap_ci(d, g)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{'*' if lo > 0 or hi < 0 else ' '} n={len(d)}"


# 1. reproducibility: the old definition against the 27 Oct JSONs
print("REPRODUCIBILITY (occluded, the first definition, vs 27 Oct; torch 2.13.0+cu130 now)")
for run, v in RUNS.items():
    old = load(OLD / f"eval_test_checkpoints_{v}.json")
    same = [k for k in keys if k in old and old[k].get("occluded_px")]
    px = sum(old[k]["occluded_px"] != NEW[run][k].get("occluded_px", 0) for k in same)
    same = [k for k in same if "occluded_sse_model" in old[k] and "occluded_sse_model" in NEW[run][k]]
    rel = max(abs(NEW[run][k]["occluded_sse_model"] - old[k]["occluded_sse_model"])
              / max(old[k]["occluded_sse_model"], 1.0) for k in same)
    person_set = set(person)
    po = 10 * math.log10(255 ** 2 * 3 * sum(old[k]["occluded_px"] for k in same if k in person_set)
                         / sum(old[k]["occluded_sse_model"] for k in same if k in person_set))
    print(f"  {run:9s} {len(same)} actors, pixel counts differ for {px}, max relative SSE change "
          f"{rel:.1e}; person pooled {po:.2f} -> {pooled(run, person, 'occluded')[0]:.2f}")

# 2. pooled rows
print(f"\nPOOLED, person hidden parts ({len(person)} people with a record)")
print(f"  {'row':26s} {'run':9s} {'people':>6s} {'model':>6s} {'coarse':>7s} {'LF mdl':>7s} {'LF crs':>7s}")
for name, ks, part in (("occluded (as reported)", person, "occluded"),
                       ("occluded_strict", person, "occluded_strict"),
                       ("strict, >= 20% hidden", hid20, "occluded_strict")):
    for run in RUNS:
        m, n = pooled(run, ks, part)
        print(f"  {name:26s} {run:9s} {n:6d} {m:6.2f} {pooled(run, ks, part, which='coarse')[0]:7.2f} "
              f"{pooled(run, ks, part, 'lfsse')[0]:7.2f} {pooled(run, ks, part, 'lfsse', 'coarse')[0]:7.2f}")
band = sum(NEW["CN"][k].get("occluded_band_px", 0) for k in person) / sum(NEW["CN"][k]["occluded_px"] for k in person)
print(f"  the band is {band:.1%} of person/occluded px")

# 3. the 2x2, per person (B minus A)
PAIRS = (("completer on ControlNet", "CN", "CN+c"), ("completer on the method", "method", "method+c"),
         ("method - CN, no completer", "CN", "method"), ("method - CN, completer", "CN+c", "method+c"),
         ("final - original", "CN", "method+c"))
for name, ks, part in (("person occluded (as reported)", person, "occluded"),
                       ("person occluded_strict", person, "occluded_strict"),
                       ("person >= 20% hidden, strict", hid20, "occluded_strict")):
    print(f"\n2x2 PER PERSON, {name}: PSNR | LF PSNR | VGG gain")
    for label, a, b in PAIRS:
        ps = paired(lambda k: psnr1(NEW[a][k], part), lambda k: psnr1(NEW[b][k], part), ks)
        lf = paired(lambda k: psnr1(NEW[a][k], part, "lfsse"), lambda k: psnr1(NEW[b][k], part, "lfsse"), ks)
        vg = paired(lambda k: NEW[b][k].get(f"{part}_vggp_model"), lambda k: NEW[a][k].get(f"{part}_vggp_model"), ks)
        print(f"  {label:27s} {ps} | {lf} | {vg}")

# 4. what the refiner does to its own coarse input
print("\nREFINED - COARSE, same run, per person")
for name, ks, part in (("occluded_strict", person, "occluded_strict"),
                       ("strict, >= 20% hidden", hid20, "occluded_strict"),
                       ("observed", person, "observed")):
    for run in RUNS:
        ps = paired(lambda k: psnr1(NEW[run][k], part, which="coarse"), lambda k: psnr1(NEW[run][k], part), ks)
        lf = paired(lambda k: psnr1(NEW[run][k], part, "lfsse", "coarse"), lambda k: psnr1(NEW[run][k], part, "lfsse"), ks)
        vg = paired(lambda k: NEW[run][k].get(f"{part}_vggp_model"), lambda k: NEW[run][k].get(f"{part}_vggp_coarse"), ks)
        print(f"  {name:22s} {run:9s} PSNR {ps} | LF {lf} | VGG gain {vg}")
