"""Oracle ceilings (job 66956254, val, coarse render): the declared reading of
amodal_strategy.md B, then where the hidden-part error sits.
    python report/oracle_breakdown.py [folder with coarse_val_{none,completer,mask,mask_rgb}.json]"""
import json, math, sys
from pathlib import Path
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "inputs" / "oracle_val"
RUNS = tuple(k for k in ("none", "completer", "mask", "mask_rgb", "mask_rgb_free")   # B2 when present
             if k != "mask_rgb_free" or (D / f"coarse_val_{k}.json").exists())
J = {k: json.load(open(D / f"coarse_val_{k}.json")) for k in RUNS}
REC = {k: {(r["sample"], r["instance_id"]): r for r in v["records"]} for k, v in J.items()}
P = [k for k, r in REC["none"].items() if r["category"] == "person" and "occluded_sse_model" in r]


def psnr(run, keys, part="occluded"):     # pooled over pixels; SSE is summed over 3 channels
    rs = [REC[run][k] for k in keys if f"{part}_sse_model" in REC[run][k]]
    return 10 * math.log10(255 ** 2 * 3 * sum(r[f"{part}_px"] for r in rs)
                           / sum(r[f"{part}_sse_model"] for r in rs))


def share(run, keys, field):
    rs = [REC[run][k] for k in keys]
    return sum(r[f"occluded_{field}_px"] for r in rs) / sum(r["occluded_px"] for r in rs)


p = {r: psnr(r, P) for r in RUNS}
vis_all = psnr("mask_rgb", [k for k, r in REC["none"].items() if r["category"] == "person"], "observed")
s = J["mask"]["oracle_stats"]
print(f"person / occluded, {len(P)} people, pooled PSNR: " + "  ".join(f"{r} {p[r]:.2f}" for r in RUNS))
print("DECLARED READING")
print(f"  mask - completer      {p['mask'] - p['completer']:+.2f} dB; completed share "
      f"{share('completer', P, 'completed'):.1%} -> {share('mask', P, 'completed'):.1%}   (>= 1 dB or doubling: extent, do C)")
print(f"  mask_rgb - mask       {p['mask_rgb'] - p['mask']:+.2f} dB   (>= 1 dB: colour, do G)")
print(f"  visible - mask_rgb    {vis_all - p['mask_rgb']:.2f} dB (visible parts {vis_all:.2f})   (> 2 dB: billboard, E moves up)")
print(f"  `allowed` keeps {s['allowed_px'] / s['gt_hidden_px']:.1%}, the window "
      f"{s['in_window_px'] / s['gt_hidden_px']:.1%} of {s['gt_hidden_px']} true hidden px   (< 80%: revisit the rules)")
print(f"  completer: recall {s['completer_hit_px'] / s['gt_hidden_px']:.1%} "
      f"({s['completer_hit_px'] / s['allowed_px']:.1%} of what `allowed` lets in), "
      f"precision {s['completer_hit_px'] / s['completer_added_px']:.1%}")
if "mask_rgb_free" in J:
    f = J["mask_rgb_free"]["oracle_stats"]
    ex = f["gt_hidden_px"] - f["allowed_px"]
    print(f"B2  free - mask_rgb      {p['mask_rgb_free'] - p['mask_rgb']:+.2f} dB   (>= 1 dB: loosen `allowed`)")
    print(f"    the {ex} px `allowed` excludes: {f['excl_edge_px'] / ex:.0%} within 2 px of the visible "
          f"part; nearer within the margin {f['excl_nearer_px'] / ex:.0%}, at the person's depth "
          f"{f['excl_level_px'] / ex:.0%}, behind them {f['excl_behind_px'] / ex:.0%}")
same = [k for k in P if "observed_sse_model" in REC["mask_rgb"][k]]
print(f"\nSAME PEOPLE ({len(same)}): visible {psnr('mask_rgb', same, 'observed'):.2f}, hidden "
      f"{psnr('mask_rgb', same):.2f} with the oracle ({psnr('none', same):.2f} without a completer)")
lab, cmp_ = share("mask_rgb", P, "labelled"), share("mask_rgb", P, "completed")
print(f"hidden-part pixels under the oracle: {cmp_:.0%} drawn by the completion, {lab - cmp_:.0%} by "
      f"some person's visible billboard, {1 - lab:.0%} not drawn as a person")


def table(title, groups):
    print(f"\n{title}\n  {'group':10s} {'people':>6s} {'px':>5s} " + "".join(f"{r:>{max(10, len(r) + 2)}s}" for r in RUNS)
          + f"{'visible':>9s}{'by compl.':>11s}{'not pers.':>10s}")
    tot = sum(REC["none"][k]["occluded_px"] for k in P)
    for name, g in groups.items():
        sv = [k for k in g if "observed_sse_model" in REC["mask_rgb"][k]]
        print(f"  {name:10s} {len(g):6d} {sum(REC['none'][k]['occluded_px'] for k in g) / tot:5.0%} "
              + "".join(f"{psnr(r, g):{max(10, len(r) + 2)}.2f}" for r in RUNS)
              + f"{psnr('mask_rgb', sv, 'observed'):9.2f}{share('mask_rgb', g, 'completed'):11.0%}"
              f"{1 - share('mask_rgb', g, 'labelled'):10.0%}")


hf = lambda k: REC["none"][k]["src_hidden_frac"]
table("BY HOW MUCH THE SOURCE PHOTO HID (visible = the same people's visible parts, oracle run)",
      {"< 5%": [k for k in P if hf(k) < .05], "5-20%": [k for k in P if .05 <= hf(k) < .2],
       "20-50%": [k for k in P if .2 <= hf(k) < .5], ">= 50%": [k for k in P if hf(k) >= .5]})
dm = lambda k: REC["none"][k]["delta_mag"]
table("BY ROTATION (deg)", {"< 15": [k for k in P if dm(k) < 15], "15-30": [k for k in P if 15 <= dm(k) < 30],
                            "30-45": [k for k in P if 30 <= dm(k) < 45], ">= 45": [k for k in P if dm(k) >= 45]})
