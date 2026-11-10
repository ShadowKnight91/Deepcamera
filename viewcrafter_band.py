"""
ViewCrafter on this project's coarse renders (2026-10-27).

Runs ViewCrafter's own video diffusion (setup_diffusion + run_diffusion from
its viewcrafter.py, its default settings) on what
`pipeline2_provenance.py export_band` wrote: per sample, 25 frames at 576x1024,
frame 0 the photo and frames 1..24 the coarse render along the camera path,
holes black. It keeps the LAST generated frame -- the target view -- as
<out>/<sample>.png, which `pipeline2_provenance.py eval_all --external_dir`
then scores on the same band as our own models.

ViewCrafter's DUSt3R point cloud and renderer are NOT used: the comparison is
between refiners given the same geometry. Its class is built without
__init__, which would load DUSt3R and a photo.

Runs in ViewCrafter's own environment (Python 3.9), from anywhere:
    python viewcrafter_band.py --viewcrafter_dir /scratch/vshonnav/ViewCrafter \
        --inputs viewcrafter_band/inputs_alift --out viewcrafter_band/vc_alift_seed0 --seed 0
Resumable: a sample whose PNG exists is skipped. --limit 1 --save_video is the
first check on a GPU node.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np


def sample_seed(seed: int, name: str) -> int:
    """One noise draw per (seed, sample), whatever order or resume."""
    return (seed * 1000003 + zlib.crc32(name.encode())) % (2 ** 31)


def load_frames(d: Path, frames: int, size):
    import cv2
    out = []
    for k in range(frames):
        p = d / f"frame_{k:02d}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"missing frame {p}")
        if img.shape[:2] != tuple(size):
            raise ValueError(f"{p} is {img.shape[:2]}, the manifest says {tuple(size)}")
        out.append(img[:, :, ::-1])
    return np.stack(out).astype(np.float32) / 255.0          # (T, H, W, 3) in [0, 1]


def git_commit(d: Path):
    try:
        return subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--viewcrafter_dir", required=True, help="the ViewCrafter checkout")
    ap.add_argument("--inputs", required=True, help="export_band output (manifest.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt_path", default="checkpoints/model.ckpt",
                    help="relative to --viewcrafter_dir unless absolute")
    ap.add_argument("--config", default="configs/inference_pvd_1024.yaml")
    ap.add_argument("--ddim_steps", type=int, default=50, help="ViewCrafter's default")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many (0 = all)")
    ap.add_argument("--save_video", action="store_true",
                    help="also write the 25 generated frames as <sample>.mp4")
    a = ap.parse_args(argv)
    print(f"[viewcrafter_band] python {sys.version.split()[0]} ({sys.executable})", flush=True)

    inputs, out = Path(a.inputs).resolve(), Path(a.out).resolve()
    vc_dir = Path(a.viewcrafter_dir).resolve()
    man = json.loads((inputs / "manifest.json").read_text())
    frames, size = int(man["frames"]), tuple(man["size"])
    out.mkdir(parents=True, exist_ok=True)
    info_path = out / "run_info.json"
    if info_path.exists():
        prev = json.loads(info_path.read_text())
        if prev.get("subset") != man["subset"] or prev.get("seed") != a.seed:
            raise SystemExit(f"{out} holds a run for subset {prev.get('subset')} seed "
                             f"{prev.get('seed')}; this is {man['subset']} seed {a.seed}. "
                             f"Use a new --out.")

    # ViewCrafter's modules use paths relative to its checkout ('./extern/dust3r').
    os.chdir(vc_dir)
    sys.path.insert(0, str(vc_dir))
    import cv2
    import torch
    from configs.infer_config import get_parser
    from viewcrafter import ViewCrafter
    try:
        from pytorch_lightning import seed_everything
    except ImportError:                                   # ViewCrafter's env has it
        def seed_everything(s):
            import random
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)

    opts = get_parser().parse_args([
        "--ckpt_path", a.ckpt_path, "--config", a.config, "--ddim_steps", str(a.ddim_steps),
        "--video_length", str(frames), "--height", str(size[0]), "--width", str(size[1]),
        "--device", a.device, "--seed", str(a.seed), "--out_dir", str(out)])
    vc = ViewCrafter.__new__(ViewCrafter)                 # no DUSt3R, no photo
    vc.opts, vc.device = opts, opts.device
    t0 = time.time()
    vc.setup_diffusion()
    load_s = time.time() - t0

    ckpt = Path(opts.ckpt_path)
    info = {"seed": a.seed, "subset": man["subset"], "inputs": str(inputs),
            "band": man["band"], "frames": frames, "size": list(size),
            "amodal_completer_tag": man.get("amodal_completer_tag", ""),
            "viewcrafter_dir": str(vc_dir), "viewcrafter_commit": git_commit(vc_dir),
            "ckpt_path": str(ckpt), "ckpt_bytes": ckpt.stat().st_size if ckpt.exists() else None,
            "config": opts.config, "ddim_steps": opts.ddim_steps, "ddim_eta": opts.ddim_eta,
            "unconditional_guidance_scale": opts.unconditional_guidance_scale,
            "guidance_rescale": opts.guidance_rescale, "prompt": opts.prompt,
            "per_sample_seed": "(seed * 1000003 + crc32(name)) % 2**31",
            "kept_frame": man.get("target_frame", frames - 1),
            "model_load_s": round(load_s, 1)}
    info_path.write_text(json.dumps(info, indent=2))

    done, skipped, failed, secs = 0, 0, {}, []
    todo = man["samples"]
    for name in todo:
        if a.limit and done >= a.limit:
            break
        png = out / f"{name}.png"
        if png.exists():
            skipped += 1
            continue
        d = inputs / name
        if not (d / "meta.json").exists():
            failed[name] = "not exported"
            continue
        t = time.time()
        x = torch.from_numpy(load_frames(d, frames, size)).to(opts.device)
        seed_everything(sample_seed(a.seed, name))
        y = vc.run_diffusion(x)                           # (T, H, W, 3) in [-1, 1]
        if tuple(y.shape) != (frames, size[0], size[1], 3):
            raise SystemExit(f"run_diffusion returned {tuple(y.shape)}, expected "
                             f"{(frames, size[0], size[1], 3)}: ViewCrafter's API changed")
        vid = ((y.float().cpu().numpy() + 1.0) * 127.5).clip(0, 255).round().astype(np.uint8)
        tmp = out / f"{name}.tmp.png"
        cv2.imwrite(str(tmp), vid[info["kept_frame"]][:, :, ::-1])
        os.replace(tmp, png)
        if a.save_video:
            vw = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8,
                                 (size[1], size[0]))
            for f in vid:
                vw.write(np.ascontiguousarray(f[:, :, ::-1]))
            vw.release()
        done += 1
        secs.append(time.time() - t)
        print(f"[viewcrafter_band] {name}: {secs[-1]:.0f} s ({done} done, "
              f"{skipped} already there)", flush=True)

    have = sum((out / f"{s}.png").exists() for s in todo)
    info.update(n_samples=len(todo), n_done_this_run=done, n_present=have, failed=failed,
                mean_s_per_sample=round(float(np.mean(secs)), 1) if secs else None)
    info_path.write_text(json.dumps(info, indent=2))
    print(f"[viewcrafter_band] {have}/{len(todo)} outputs in {out}"
          + (f"; {len(failed)} not exported: {sorted(failed)[:3]}" if failed else ""), flush=True)
    return 0 if have == len(todo) or a.limit else 1


if __name__ == "__main__":
    sys.exit(main())
