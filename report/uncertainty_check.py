"""E5 of the thesis proposal, RQ4: can the predicted uncertainty flag wrong
pixels? (21 Dec 2026)

SceneLift's uncertainty head gives every finished view a map of how wrong each
pixel may be. Here the map is scored against the true view. Nothing is trained,
and the pipeline files are only imported. Validation (Town02) only.

AUSE (Ilg et al., ECCV 2018, the proposal's [13]), inside one view and one
region: drop the most uncertain pixels first and follow the mean error of the
pixels left, as a share of the region's mean error; do the same in the order of
the true error; AUSE is the area between the two curves. 0 = the perfect order.
Error = RGB distance to the true view. Beside it, "rmse": the same curves with
the root mean square error, the head's own training target.
  - Ties: equal values are dropped in no particular order, so every pixel of a
    tie counts with the tie's mean error (a mask is one big tie).
  - Nothing is clamped. The true order gives the lowest curve at every step, so
    a negative gap would be a bug. The old compute_ause (ab579f5^) clamped it,
    and it dropped ties by image row, which would score a mask by its layout.

Regions: whole; holes (no pixel of the photo reached them, sky apart: the
protocol's unseen surface); seen (one did); sky (holes the renderer calls sky).

Maps, higher = less certain:
  head       the head's map, as generate_view_full returns it
  mask       the hole mask as the model gets it: sky holes are holes
  mask_best  the same mask at its best: holes first, seen pixels next, sky last
             (earlier validation runs: PSNR 15, 18 and 27 dB there)
  edges      the generated view's gradient over the head's own 7 x 7 window
  spread     per-pixel standard deviation over --samples views of one scene
  random     no order at all (one tie); any mask is this inside its own regions
  mask_best+X  the mask first, X orders the pixels inside each of its groups

THE RULE is in new_weekly_plan.txt ("RQ4, THE UNCERTAINTY MAP"), written before
the first score; RULE below is its code. "calibration" uses the head's raw
log-variance (the map itself is divided by its own maximum in every view); it is
read as found, not part of the rule.

    python report/uncertainty_check.py selftest
    python report/uncertainty_check.py --output OUT.json [--samples 4]
        [--every N] [--check PROVENANCE_EVAL.json] <eval_all's own arguments>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "pipeline2_provenance.py").exists() else HERE
MIN_PX = 1000                            # a smaller region is not scored in that view
DROPPED = np.arange(0, 100, 5) / 100     # the stored curves: share of the pixels dropped
LOGVAR = np.arange(-8, 8.5, 0.5)         # the head clamps its log-variance to [-8, 8]
REGIONS = ("whole", "holes", "seen", "sky")
RULE = (("whole", "mask"), ("whole", "mask_best"), ("holes", "random"), ("seen", "random"))


def curve(err, unc):
    """(2, N): mean error and RMSE of the k least uncertain pixels, k = 1..N,
    each over its value for all N."""
    o = np.argsort(unc, kind="stable")
    u, e = unc[o], np.stack([err, err * err])[:, o]
    first = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    size = np.diff(np.r_[first, len(u)])
    e = np.repeat(np.add.reduceat(e, first, axis=1) / size, size, axis=1)
    c = np.cumsum(e, axis=1) / np.arange(1, len(u) + 1) / e.mean(1, keepdims=True)
    c[1] = np.sqrt(c[1])
    return c


def score_region(err, maps):
    """{map: [AUSE, AUSE rmse]} and {map: its mean-error curve at DROPPED}."""
    best = curve(err, err)
    at = np.round(len(err) * (1 - DROPPED)).astype(int) - 1
    ause, line = {}, {"true error": best[0][at]}
    for k, u in {"random": np.zeros(len(err)), **maps}.items():
        c = curve(err, u)
        ause[k], line[k] = (c - best).mean(1), c[0][at]
    return ause, line


def score_view(gen, tgt, hole, sky, head, spread=None):
    """One view: {region: {map: [AUSE, AUSE rmse]}}, the curves, the error, the regions."""
    err = np.sqrt(((gen.astype(np.float64) - tgt) ** 2).mean(-1))
    hole, sky = hole.astype(bool), hole.astype(bool) & sky.astype(bool)
    where = {"whole": np.ones_like(hole), "holes": hole & ~sky, "seen": ~hole, "sky": sky}
    g = cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    maps = {"head": head, "edges": cv2.blur(grad, (5, 5))}      # Sobel 3 + mean 5 = 7 x 7
    if spread is not None:
        maps["spread"] = spread
    maps = {k: m.astype(np.float64) for k, m in maps.items()}
    level = 2.0 * where["holes"] + where["seen"]
    whole = {"mask": hole.astype(np.float64), "mask_best": level, **maps,
             **{f"mask_best+{k}": level + 0.5 * m / max(m.max(), 1e-12) for k, m in maps.items()}}
    ause, lines = {}, {}
    for r, w in where.items():
        if w.sum() >= MIN_PX:
            ause[r], lines[r] = score_region(err[w], {k: m[w] for k, m in
                                                      (whole if r == "whole" else maps).items()})
    return ause, lines, err, where


def summarise(rows, group, ci):
    """Per region: each map's mean AUSE, how far it gets from random to perfect,
    and "A - B": how much lower B's AUSE is than A's, 95% CI over camera
    positions (positive = B ranks better)."""
    out = {}
    for r in REGIONS:
        rr = [x for x in rows if r in x["ause"]]
        if not rr:
            continue
        a = {m: np.array([x["ause"][r][m] for x in rr]) for m in rr[0]["ause"][r]}
        out[r] = {"views": len(rr), "ause": {m: {
            "mean": float(v[:, 0].mean()), "rmse": float(v[:, 1].mean()),
            "pct_of_perfect": float(100 * (1 - v[:, 0].mean() / a["random"][:, 0].mean()))}
            for m, v in a.items()}, "lower_by": {}}
        single = [m for m in ("head", "edges", "spread") if m in a]
        pairs = [(ref, m) for m in single for ref in ("random", "mask", "mask_best")]
        pairs += [(m, "head") for m in single[1:]]
        pairs += [("mask_best", f"mask_best+{m}") for m in single]
        pairs += [(f"mask_best+{m}", "mask_best+head") for m in single[1:]]
        g = [group[x["sample"]] for x in rr]
        for p, q in pairs:
            if p in a and q in a:
                d = a[p] - a[q]
                out[r]["lower_by"][f"{p} - {q}"] = {k: ci(list(d[:, i]), g)
                                                    for i, k in enumerate(("mean", "rmse"))}
    return out


def verdict(s, m="head", k="mean"):
    """The plan's rule for map m: every part's CI above 0."""
    parts = {f"{r}: beats {ref}": s[r]["lower_by"][f"{ref} - {m}"][k] for r, ref in RULE}
    return {"yes": all(c[1] > 0 for c in parts.values()),
            "parts": {p: [*c, c[1] > 0] for p, c in parts.items()}}


def calibration(table):
    """Predicted against real RMS error, in 0-255 levels: overall and by bin."""
    rms = lambda s, n: round(float(127.5 * np.sqrt(s / n)), 2)
    out = {}
    for r, (n, var, se) in table.items():
        if n.sum():
            out[r] = {"predicted": rms(var.sum(), n.sum()), "real": rms(se.sum(), n.sum()),
                      "bins_logvar_n_predicted_real": [
                          [float(LOGVAR[i]), int(n[i]), rms(var[i], n[i]), rms(se[i], n[i])]
                          for i in np.flatnonzero(n)]}
    return out


def show(res):
    for r, s in res["summary"].items():
        print(f"\n{r} ({s['views']} views)   AUSE   rmse   % of the way from random to perfect")
        for m, v in s["ause"].items():
            print(f"  {m:18s} {v['mean']:.4f} {v['rmse']:.4f} {v['pct_of_perfect']:7.1f}")
        for p, c in s["lower_by"].items():
            print(f"    {p:36s} {c['mean'][0]:+.4f} [{c['mean'][1]:+.4f}, {c['mean'][2]:+.4f}]"
                  f"   rmse {c['rmse'][0]:+.4f} [{c['rmse'][1]:+.4f}, {c['rmse'][2]:+.4f}]")
    print("\ncalibration, RMS error in 0-255 levels:", {
        r: (c["predicted"], c["real"]) for r, c in res["calibration"].items()})
    print("same images as the paper's run:", res["check"])
    for m, v in res["verdict"].items():
        print(f"RULE, {m}: {'YES' if v['yes'] else 'NO'}", {
            p: f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]" for p, c in v["parts"].items()})
    print(f"{res['views']} of {res['of']} views" + ("" if res["views"] == res["of"] else
                                                     ": PARTIAL, no verdict"))


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description="score the uncertainty map")
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples", type=int, default=4, help="views a scene for the spread; 1 = none")
    ap.add_argument("--every", type=int, default=1, help="score every N-th view (a test)")
    ap.add_argument("--check", default=None, help="eval_all's provenance_eval.json for this model")
    mine, rest = ap.parse_known_args()
    sys.path.insert(0, str(ROOT))
    import pipeline2_provenance as pv
    sys.argv = ["pipeline2_provenance.py", "eval_all", *rest]
    a = pv.parse_args()                  # the paper's scoring line, by its own parser
    if a.split != "val":
        raise SystemExit("validation only")
    if a.external_dir or a.band_manifest or a.max_step_deg or a.mean_of != 1 or a.seed:
        raise SystemExit("one-shot views at seed 0 of the whole frame only")
    cfg = pv._calibration_cfg(a) or pv.Config()
    cfg.prov_decoder = a.prov_decoder
    pv._object_levers_onto(cfg, a)
    b = pv.load_bundle(a.checkpoint, a.pretrained_model, a.mixed_precision, cfg,
                       guidance_scale_override=a.guidance_scale, known_blend_override=a.known_blend,
                       use_ema=not a.no_ema, allow_ema_mismatch=a.allow_ema_mismatch,
                       actor_guidance_override=a.actor_guidance,
                       fuse_scene=a.fuse_scene, fuse_mode=a.fuse_mode)
    if b.backend != "compositional":
        raise SystemExit("only the compositional model has an uncertainty head")
    raw = {}                             # the head's last output, before any scaling
    b.unc_head.register_forward_hook(lambda _m, _i, o: raw.update(lv=o[0, 0].float().cpu().numpy()))

    q = Path(str(a.data_dir).rstrip("/\\") + "_quarantine.tsv")      # on Sol: already moved away
    bad = {l.split("\t")[0].strip() for l in q.read_text(encoding="utf-8").splitlines()} if q.exists() else set()
    names = [n for n in pv.band_subset(a.data_dir, cfg, "val", 0, 0) if n not in bad][::mine.every]
    names = names[:a.n_samples] if a.n_samples > 0 else names
    group = pv.position_groups(names, a.data_dir, "position")[0]
    ref = ({r["sample"]: r for r in json.loads(Path(mine.check).read_text())["rows"]}
           if mine.check else {})
    rows, lines, t0 = [], {}, time.time()
    table = {r: np.zeros((3, len(LOGVAR) - 1)) for r in REGIONS}

    def save():
        s = summarise(rows, group, pv._cluster_bootstrap_ci)
        d = [abs(x["psnr"][k] - ref[x["sample"]][k]) for x in rows if x["sample"] in ref
             for k in x["psnr"] if x["psnr"][k] is not None and ref[x["sample"]][k] is not None]
        res = {"what": "RQ4: AUSE of the uncertainty map, validation; see report/uncertainty_check.py",
               "views": len(rows), "of": len(names), "positions": len(set(group.values())),
               "verdict": {m: verdict(s, m) for m in ("head", "edges", "spread")
                           if m in s["whole"]["ause"] and len(rows) == len(names)}, "summary": s, "calibration": calibration(table),
               "check": {"values": len(d), "max_psnr_difference": max(d) if d else None},
               "settings": {"checkpoint": a.checkpoint, "epoch": b.epoch, "ema": b.ema_status,
                            "guidance_scale": b.guidance_scale, "steps": a.num_inference_steps,
                            "precision": a.mixed_precision, "samples": mine.samples,
                            "decoder": pv.prov_decoder_tag(b), "geometry": pv.geometry_tag(cfg)
                            if a.geometry == "estimated" else "gt", **pv._run_stamp(),
                            "seconds_per_view": round((time.time() - t0) / len(rows), 2)},
               "dropped": DROPPED.tolist(),
               "curves": {r: {m: np.round(c / n, 4).tolist() for m, (c, n) in v.items()}
                          for r, v in lines.items()},
               "rows": rows}
        Path(mine.output).parent.mkdir(parents=True, exist_ok=True)
        Path(mine.output).write_text(json.dumps(res))
        return res

    fails = pv._FailureTracker("uncertainty_check")
    for batch, i, parts in pv._split_iter(a.data_dir, cfg, 0, "val", names):
        name = batch["sample_name"][i]
        try:
            move = pv._move_from_batch(batch, i, cfg)
            scene = (pv.scene_from_carla_batch_estimated(batch, i, cfg, parts, a.geometry_cache,
                                                         labels=a.est_labels)
                     if a.geometry == "estimated" else pv.scene_from_carla_batch(batch, i, cfg, parts))
            coarse, hole, _, sky, seg = pv.render_provenance(scene, move)
            view = lambda s: pv.generate_view_full(b, scene, coarse, hole, seg, move,
                                                   a.num_inference_steps, seed=s)
            gen, head = view(0)          # the scored view: the paper's own
            logvar = raw["lv"]
            more = [view(s)[0] for s in range(1, mine.samples)]
            spread = (np.sqrt(np.stack([gen, *more]).astype(np.float32).var(0).mean(-1))
                      if more else None)
            tgt = pv._to_uint8(batch["tgt_rgb"][i])
            ause, line, err, where = score_view(gen, tgt, hole, sky, head, spread)
        except Exception as e:                                       # noqa: BLE001
            fails.record(name, e)
            continue
        fails.succeeded()
        for r, w in where.items():
            x = logvar[w]
            table[r] += [np.histogram(x, LOGVAR, weights=v)[0] for v in
                         (np.ones(len(x)), np.exp(x.astype(np.float64)), (err[w] / 127.5) ** 2)]
        for r, v in line.items():
            for m, c in v.items():
                s, n = lines.setdefault(r, {}).get(m, (0, 0))
                lines[r][m] = (s + c, n + 1)
        rows.append({"sample": name, "turn": round(move.angle_deg(), 1),
                     "psnr": {"psnr_all": pv._psnr_uint8(gen, tgt),
                              "psnr_known": pv._masked_psnr_uint8(gen, tgt, where["seen"]),
                              "psnr_disocc": pv._masked_psnr_uint8(gen, tgt, where["holes"])},
                     "rms": [round(float(127.5 * np.sqrt(np.exp(logvar.astype(np.float64)).mean())), 2),
                             round(float(np.sqrt((err ** 2).mean())), 2)],     # predicted, real
                     "ause": {r: {m: [round(float(z), 5) for z in v] for m, v in y.items()}
                              for r, y in ause.items()}})
        if len(rows) % 100 == 0:
            save()
            print(f"{len(rows)} of {len(names)} views, {(time.time() - t0) / len(rows):.1f} s a view",
                  flush=True)
    if not rows:
        fails.raise_summary()
    show(save())
    print("wrote", mine.output)


# ── selftest: made-up maps, no model, no data ───────────────────────────────
def selftest():
    rng = np.random.default_rng(0)
    n, bad = 0, []

    def check(what, ok):
        nonlocal n
        n += 1
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            bad.append(what)

    err = rng.gamma(1.0, 10.0, 20000)
    level = score_region(err, {})[0]["random"]
    s = score_region(err, {"true": err, "any increasing function of it": np.log1p(err) ** 3,
                           "one tie": np.full(len(err), 0.3), "reversed": -err,
                           "noisy": err * rng.lognormal(0, 1, len(err))})[0]
    check("the true error scores 0, by both errors", np.abs(s["true"]).max() < 1e-12)
    check("only the order counts", np.abs(s["any increasing function of it"]).max() < 1e-12)
    check("one tie scores exactly the random level", np.abs(s["one tie"] - level).max() < 1e-12)
    check("the random level is 1 minus the area under the true order",
          abs(level[0] - (1 - curve(err, err)[0].mean())) < 1e-12)
    r = np.mean([score_region(err, {"r": rng.random(len(err))})[0]["r"] for _ in range(50)], 0)
    check(f"random maps average the random level ({r[0]:.4f} / {level[0]:.4f})",
          np.abs(r - level).max() < 0.002)
    check("a noisy map lies between perfect and random, a reversed one above random",
          0 < s["noisy"][0] < level[0] < s["reversed"][0])

    small, u = rng.gamma(1.0, 10.0, 300), rng.random(300)
    def plain(e, u, p):                  # the definition, one step at a time
        f = lambda o: np.mean([np.mean(e[o[:k]] ** p) ** (1 / p) for k in range(1, len(e) + 1)])
        return (f(np.argsort(u)) - f(np.argsort(e))) / np.mean(e ** p) ** (1 / p)
    got = score_region(small, {"u": u})[0]["u"]
    check("equals the definition worked out step by step",
          np.allclose(got, [plain(small, u, 1), plain(small, u, 2)], atol=1e-12))
    mask = (rng.random(300) < 0.4).astype(float)
    ties = np.mean([plain(small, mask + 1e-6 * rng.random(300), 1) for _ in range(400)])
    check("a mask equals the average over random orders of its ties",
          abs(score_region(small, {"m": mask})[0]["m"][0] - ties) < 0.003)
    gap = min((curve(small, v) - curve(small, small)).min() for v in (u, mask, -small))
    check("no gap below the true order, so nothing to clamp", gap > -1e-12)

    H = 128
    tgt = rng.integers(0, 256, (H, H, 3), np.uint8)
    hole, sky = np.zeros((H, H), np.uint8), np.zeros((H, H), np.uint8)
    hole[:, 60:], sky[:, 100:], sky[:40, :20] = 1, 1, 1          # sky outside a hole is not a sky hole
    amp = np.where(hole > 0, np.where(sky > 0, 2, 40), 12)[..., None]
    gen = np.clip(tgt + rng.normal(0, 1, tgt.shape) * amp, 0, 255).astype(np.uint8)
    true = np.sqrt(((gen.astype(float) - tgt) ** 2).mean(-1))
    a, line, e, w = score_view(gen, tgt, hole, sky, true, rng.random((H, H)))
    check("holes + seen + sky = the whole view, none twice",
          (w["holes"].astype(int) + w["seen"] + w["sky"] == 1).all() and w["sky"].sum() == 28 * H)
    check("a perfect head scores 0 in every region", max(abs(a[r]["head"][0]) for r in REGIONS) < 1e-12)
    check("the mask at its best beats the raw mask when sky is easy",
          a["whole"]["mask_best"][0] < a["whole"]["mask"][0] < a["whole"]["random"][0])
    check("a perfect order inside the groups helps the mask, a random one does not",
          a["whole"]["mask_best+head"][0] < a["whole"]["mask_best"][0] - 0.02
          and abs(a["whole"]["mask_best+spread"][0] - a["whole"]["mask_best"][0]) < 0.01)
    check("inside a region the mask says nothing, so only random is listed",
          set(a["seen"]) == {"random", "head", "edges", "spread"})
    flat = tgt.copy()
    flat[:] = 90
    flat[:, 64:] = 160
    off = np.roll(flat, 3, axis=1)       # the only errors sit at one moved edge
    z = score_view(off, flat, np.zeros((H, H)), np.zeros((H, H)), rng.random((H, H)))[0]["whole"]
    check("the edge map finds a moved edge", z["edges"][0] < 0.35 * z["random"][0])
    check("curves start at 1 and the true order's ends lowest",
          all(abs(c[0] - 1) < 1e-9 for c in line["whole"].values())
          and line["whole"]["true error"][-1] <= min(c[-1] for c in line["whole"].values()) + 1e-12)

    t = {"seen": np.zeros((3, len(LOGVAR) - 1))}
    lv = rng.uniform(-6, -1, 200000)
    se = np.exp(lv) * rng.standard_normal((3, len(lv))).__pow__(2).mean(0)
    t["seen"] += [np.histogram(lv, LOGVAR, weights=v)[0] for v in (np.ones(len(lv)), np.exp(lv), se)]
    c = calibration(t)["seen"]
    check("a calibrated head reads predicted = real, overall and in every bin, in 0-255 levels",
          abs(c["predicted"] - 127.5 * np.exp(lv).mean() ** 0.5) < 0.01
          and abs(c["real"] / c["predicted"] - 1) < 0.02
          and all(abs(y / x - 1) < 0.05 for _, _, x, y in c["bins_logvar_n_predicted_real"]))

    sys.path.insert(0, str(ROOT))
    import pipeline2_provenance as pv
    def rows_for(lead):                  # 200 views from 40 positions; lead = the head's planted margins
        out = []
        for i in range(200):
            j = 0.02 * rng.standard_normal()
            x = {"random": 0.5, "mask": 0.4, "mask_best": 0.35, "head": 0.35 - lead["whole"] + j}
            out.append({"sample": str(i), "ause": {"whole": {k: [v, v] for k, v in x.items()}, **{
                r: {"random": [0.5, 0.5], "head": [0.5 - lead[r] + j] * 2} for r in ("holes", "seen")}}})
        return out
    group = {str(i): i % 40 for i in range(200)}
    v = lambda **k: verdict(summarise(rows_for({"whole": .05, "holes": .05, "seen": .05, **k}),
                                      group, pv._cluster_bootstrap_ci))
    check("the rule says yes when every part holds", v()["yes"])
    check("one part at zero, or the wrong way, makes it no",
          not v(seen=0.0)["yes"] and not v(holes=-0.05)["yes"] and not v(whole=0.0)["yes"])
    part = v(whole=0.0)["parts"]
    check("the failed part is named", not part["whole: beats mask_best"][3]
          and part["whole: beats mask"][3] and part["holes: beats random"][3])
    print(f"{n - len(bad)} of {n} checks pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(selftest() if sys.argv[1:] == ["selftest"] else main())
