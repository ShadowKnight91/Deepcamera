"""What the coarse render shows on a person's hidden-part pixels when the ORACLE
completes them (12 Nov 2026, the follow-up to report/splat_check.py).

For every usable person of a val frame, each target pixel of the strict hidden
part (classify_actor_pixels label 2: the body the photo hid behind something
nearer, now in view) is traced back to its source pixel, and counted by
  - whether the oracle painted that source pixel at all (its rules: `allowed`,
    the window, a usable ground-truth record), and
  - what the coarse render drew at the target pixel: the completion, a hole,
    the same person's own observed points, another person, a vehicle, or
    background (by label).
Ground-truth geometry, --oracle mask_rgb, no diffusion. Variants:
  r<k>        Config.splat_radius = k
  ..._noveh   vehicles' proxy meshes left out (their observed points stay)
  ..._carve   Config.proxy_carve: the meshes cut where the photo saw past them

    python report/hidden_cover.py run <data_dir> <out_dir> <n_samples> <variant> [...]
    python report/hidden_cover.py read <out_dir>

`run` needs the estimators' stack only for imports (diffusers etc. are stubbed
when missing) and writes <out_dir>/cover_<variant>.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATS = ("completion", "own_points", "other_person", "vehicle", "ground", "structure",
        "vegetation", "other", "hole")


def run(data_dir: str, out_dir: Path, n: int, variants):
    sys.path.insert(0, str(HERE.parent))
    import run_provenance_selftest  # noqa: F401  (stubs diffusers / accelerate / peft if absent)
    import numpy as np
    import torch
    import amodal_completer as ac
    import pipeline2_provenance as pv
    from amodal_capture import Camera, tf_matrix
    from amodal_data import AmodalGate, has_amodal, load_amodal

    out_dir.mkdir(parents=True, exist_ok=True)
    none_c = out_dir / "completes_nothing.pt"
    if not none_c.exists():
        torch.manual_seed(0)
        net = ac.CompleterNet()
        with torch.no_grad():
            net.out.weight[0].zero_()
            net.out.bias[0] = -50.0
        try:
            ac.save_completer(net, none_c)
        except OSError:                    # variants started together: another one wrote it
            import time
            for _ in range(20):
                if none_c.exists():
                    break
                time.sleep(0.5)
            else:
                raise

    for variant in variants:
        out = out_dir / f"cover_{variant}.json"
        if out.exists():
            print(f"{variant}: already there", flush=True)
            continue
        cfg = pv.Config()
        cfg.splat_radius = int(variant.split("_")[0][1:])
        no_veh = variant.endswith("_noveh")
        pv.apply_saved_frontend(cfg, {"amodal_completer": str(none_c),
                                      "proxy_carve": variant.endswith("_carve")},
                                source="hidden_cover")
        gate = AmodalGate()
        ostats = {k: 0 for k in pv._ORACLE_STAT_KEYS}
        tot = {"painted": dict.fromkeys(CATS, 0), "unpainted": dict.fromkeys(CATS, 0)}
        people = frames = 0
        for batch, i, parts in pv._val_iter(data_dir, cfg, n, "val"):
            name = batch["sample_name"][i]
            sd = Path(data_dir) / name
            if not has_amodal(sd):
                continue
            rec = load_amodal(sd)
            inner = pv.amodal_oracle_hook(rec, gate, "mask_rgb", cfg, ostats)
            added = {}

            def hook(persons, parsed, image_np):
                inner(persons, parsed, image_np)
                H, W = parsed["depth_map"].shape
                for p in persons:
                    a = p.get("amodal")
                    if a is not None:
                        added[int(p["instance_id"])] = pv._paint_box(a["hidden"], a["box"], H, W)

            move = pv._move_from_batch(batch, i, cfg)
            assets = pv.scene_from_carla_batch(batch, i, cfg, parts, person_hook=hook)
            if no_veh:
                assets.vehicles = [{k: v for k, v in veh.items() if k != "vertices"}
                                   for veh in assets.vehicles]
            _c, hole, inst, _sky, seg_t, completed = pv.render_provenance(
                assets, move, with_completed=True)
            cam = json.loads((sd / "camera.json").read_text())
            tgt_inst = batch["tgt_instance"][i, 0].numpy()
            tgt_depth = batch["tgt_depth"][i, 0].numpy()
            src_inst = batch["src_instance"][i, 0].numpy()
            src_depth = batch["src_depth"][i, 0].numpy()
            H, W = tgt_inst.shape
            cam_src = Camera(tf_matrix(cam["source"]), cfg.focal_length, cfg.cx, cfg.cy, W, H)
            cam_tgt = Camera(tf_matrix(cam["target"]), cfg.focal_length, cfg.cx, cfg.cy, W, H)
            frames += 1
            for j in range(rec.n):
                if int(rec["cls"][j]) != 0 or not gate.usable(rec, j, "src"):
                    continue
                iid = int(rec["inst_id"][j])
                lab = pv.classify_actor_pixels(iid, tgt_inst, tgt_depth, src_inst, src_depth,
                                               rec.crop(j, "src"), cam_src, cam_tgt,
                                               split_band=True)
                ys, xs = np.nonzero(lab == 2)
                if ys.size == 0:
                    continue
                people += 1
                P = cam_tgt.backproject(xs.astype(np.float64), ys.astype(np.float64),
                                        tgt_depth[ys, xs].astype(np.float64))
                u, v, _z = cam_src.project(P)
                ui = np.clip(np.round(u).astype(np.int64), 0, W - 1)
                vi = np.clip(np.round(v).astype(np.int64), 0, H - 1)
                mask = added.get(iid)
                painted = mask[vi, ui] if mask is not None else np.zeros(ys.size, bool)
                owner, label = inst[ys, xs], seg_t[ys, xs]
                cat = np.full(ys.size, CATS.index("other"))
                cat[np.isin(label, (3, 4))] = CATS.index("ground")
                cat[label == 5] = CATS.index("structure")
                cat[label == 6] = CATS.index("vegetation")
                cat[(owner != 0) & (label == 2)] = CATS.index("vehicle")
                cat[(owner != 0) & (label == 1)] = CATS.index("other_person")
                cat[owner == iid] = CATS.index("own_points")
                cat[hole[ys, xs] > 0] = CATS.index("hole")
                cat[completed[ys, xs] > 0] = CATS.index("completion")
                for key, sel in (("painted", painted), ("unpainted", ~painted)):
                    for k, c in enumerate(CATS):
                        tot[key][c] += int((cat[sel] == k).sum())
            if frames % 50 == 0:
                print(f"  {variant}: {frames} frames, {people} people", flush=True)
        out.write_text(json.dumps({"variant": variant, "frames": frames, "people": people,
                                   "counts": tot, "oracle_stats": ostats}, indent=1))
        print(f"{variant}: {frames} frames, {people} people with a strict hidden part",
              flush=True)


def read(out_dir: Path):
    files = sorted(out_dir.glob("cover_*.json"))
    if not files:
        raise SystemExit(f"no cover_*.json in {out_dir}")
    for f in files:
        d = json.loads(f.read_text())
        c = d["counts"]
        n_p, n_u = sum(c["painted"].values()), sum(c["unpainted"].values())
        n = n_p + n_u
        print(f"\n== {d['variant']}: {d['frames']} frames, {d['people']} people, {n} strict "
              f"hidden-part pixels in the target ==")
        print(f"  the oracle painted their source pixel: {n_p} ({n_p / n:.1%}); it did not: "
              f"{n_u} ({n_u / n:.1%})")
        print(f"  {'what the coarse render drew there':<34}{'painted':>10}{'not painted':>13}"
              f"{'all':>9}   (shares of all {n})")
        for k in CATS:
            a, b = c["painted"][k], c["unpainted"][k]
            print(f"  {k:<34}{a / n:>10.1%}{b / n:>13.1%}{(a + b) / n:>9.1%}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "read":
        read(Path(sys.argv[2]))
    elif len(sys.argv) >= 6 and sys.argv[1] == "run":
        run(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
    else:
        raise SystemExit(__doc__)
