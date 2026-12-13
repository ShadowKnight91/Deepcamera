"""
GEN3C on this project's coarse renders (2026-11-21; new_weekly_plan.txt NEXT 2,
related_work.md section 5, row 3).

ViewCrafter's protocol (viewcrafter_band.py) with GEN3C's video model (Ren et
al., CVPR 2025; github.com/nv-tlabs/GEN3C, weights nvidia/GEN3C-Cosmos-7B). It
reads what `pipeline2_provenance.py export_band --frames 121 --band 116 396
--size 700 1280` wrote: per sample, frame_00.png is the photo, frame_01 ..
frame_120 are the coarse render along the camera path (holes black), and
hole_<k>.png marks each render's holes. Those renders and masks stand in for
the renders of GEN3C's own 3D cache. Its MoGe depth, cache and camera
trajectory are NOT used: the comparison is between refiners given the same
geometry. GEN3C generates 121 frames; the LAST is the target view, written as
<out>/<sample>.png at the band's 700 x 1280, which `pipeline2_provenance.py
eval_all --external_dir` scores.

THE FRAME. GEN3C's frame is 704 x 1280; the model's config fixes the latent
shape. The band's 700 rows get 2 rows above and 2 below: holes (mask 0) in the
renders, and the photo's edge rows in frame 0 and in the conditioning image.
They are cut off the output. A 704-row band is not possible: 1280 px across
512 columns is 2.5 px a row, and 704 / 2.5 is not whole.

SETTINGS: GEN3C's own, read from its add_common_arguments, as in its README's
single-image command: an empty prompt, its default negative prompt, guidance
1, 35 steps, 24 fps. Its guardrail (Cosmos's, which blurs faces in the
output) and its prompt upsampler are off, as gen3c_single_image.py sets them.
The T5 embeddings are computed once. One noise draw per (seed, sample).

Runs in GEN3C's environment (cosmos-predict1, Python 3.10), from anywhere:
    CUDA_HOME=$CONDA_PREFIX python gen3c_band.py run --gen3c_dir /scratch/vshonnav/GEN3C \
        --inputs gen3c_band/inputs_alift --out gen3c_band/g3_alift_seed0 --seed 0
--limit 3 --save_video is the first check on a GPU node (memory, time).
--shard i --n_shards n splits the samples over parallel jobs. Resumable: a
sample whose PNG exists is skipped.
    python gen3c_band.py selftest   (this project's env, no GEN3C: the inputs
                                     GEN3C is given, and the output's crop)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Tuple

import numpy as np

FRAMES = 121                      # GEN3C's chunk (DiffusionGen3CModel.chunk_size)
GEN3C_HW = (704, 1280)            # its frame: the latent 88 x 160, x8
CHECKPOINT = "Gen3C-Cosmos-7B"


def sample_seed(seed: int, name: str) -> int:
    """One noise draw per (seed, sample), whatever order or resume (viewcrafter_band's)."""
    return (seed * 1000003 + zlib.crc32(name.encode())) % (2 ** 31)


def pad_rows(h: int, out_h: int = GEN3C_HW[0]) -> Tuple[int, int]:
    """Rows above and below that centre an h-row frame in out_h rows."""
    if h > out_h or (out_h - h) % 2:
        raise SystemExit(f"a {h}-row export cannot be centred in GEN3C's {out_h} rows "
                         f"(export with --band 116 396 --size 700 1280)")
    top = (out_h - h) // 2
    return top, out_h - h - top


def load_sample(d: Path, frames: int, size) -> Tuple[np.ndarray, np.ndarray]:
    """(T, H, W, 3) float32 RGB in [0, 1] and (T, H, W) bool holes (frame 0: none)."""
    import cv2
    video, holes = [], []
    for k in range(frames):
        p = d / f"frame_{k:02d}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"missing frame {p}")
        if img.shape[:2] != tuple(size):
            raise ValueError(f"{p} is {img.shape[:2]}, the manifest says {tuple(size)}")
        video.append(img[:, :, ::-1])
        if k == 0:
            holes.append(np.zeros(tuple(size), bool))
            continue
        q = d / f"hole_{k:02d}.png"
        h = cv2.imread(str(q), cv2.IMREAD_GRAYSCALE)
        if h is None:
            raise FileNotFoundError(f"missing {q}: export again with the current export_band, "
                                    f"which writes each render's hole mask")
        holes.append(h > 127)
    return np.stack(video).astype(np.float32) / 255.0, np.stack(holes)


def gen3c_inputs(video: np.ndarray, holes: np.ndarray, out_h: int = GEN3C_HW[0]):
    """GEN3C's conditioning, in the form its Cache3D_Buffer.render_cache returns
    (forward_warp's bilinear_splatting: holes at -1, mask 1 = rendered): the
    renders (T, out_h, W, 3) in [-1, 1], the masks (T, out_h, W), and the
    conditioning photo (out_h, W, 3) in [-1, 1]. The padding rows are holes in
    the renders; frame 0 and the photo repeat the photo's edge rows (frame 0
    is the photo itself, all rendered, as in GEN3C's own cache)."""
    T, H, W, _ = video.shape
    top, bottom = pad_rows(H, out_h)
    x = video * 2.0 - 1.0
    x[holes] = -1.0
    photo = np.pad(x[0], ((top, bottom), (0, 0), (0, 0)), mode="edge")
    renders = np.full((T, out_h, W, 3), -1.0, np.float32)
    renders[:, top:top + H] = x
    renders[0] = photo
    valid = np.zeros((T, out_h, W), np.float32)
    valid[:, top:top + H] = ~holes
    valid[0] = 1.0
    return renders, valid, photo


def crop_output(frame: np.ndarray, h: int) -> np.ndarray:
    """The band's h rows of a GEN3C frame (the padding cut off)."""
    top, _ = pad_rows(h, frame.shape[0])
    return np.ascontiguousarray(frame[top:top + h])


def git_commit(d: Path):
    try:
        return subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def build_pipeline(gen3c_dir: Path, checkpoint_dir: Path, seed: int):
    """GEN3C's Gen3cPipeline at its own defaults; guardrail and upsampler off.
    Neither T5 nor the 7B network is on the GPU yet (run() embeds the prompts,
    then loads the network once), so the two never share it. GEN3C's config
    path is relative to its checkout, so this changes into it."""
    os.chdir(gen3c_dir)
    sys.path.insert(0, str(gen3c_dir))
    import torch
    torch.enable_grad(False)
    from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
    from cosmos_predict1.diffusion.inference.inference_utils import add_common_arguments
    from cosmos_predict1.utils import misc
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    d = vars(p.parse_known_args([])[0])
    misc.set_random_seed(seed)
    pipe = Gen3cPipeline(
        inference_type="video2world", checkpoint_dir=str(checkpoint_dir),
        checkpoint_name=CHECKPOINT, prompt_upsampler_dir="Pixtral-12B",
        enable_prompt_upsampler=False, offload_network=True, offload_tokenizer=False,
        offload_text_encoder_model=True, offload_prompt_upsampler=False,
        offload_guardrail_models=False, disable_guardrail=True, disable_prompt_encoder=False,
        guidance=d["guidance"], num_steps=d["num_steps"], height=GEN3C_HW[0], width=GEN3C_HW[1],
        fps=d["fps"], num_video_frames=FRAMES, seed=seed)
    if pipe.model.chunk_size != FRAMES:
        raise SystemExit(f"GEN3C's chunk is {pipe.model.chunk_size} frames, this driver "
                         f"expects {FRAMES}: its code changed")
    return pipe, d


def run(a) -> int:
    import cv2
    inputs, out = Path(a.inputs).resolve(), Path(a.out).resolve()
    gen3c_dir = Path(a.gen3c_dir).resolve()
    ckpt_dir = Path(a.checkpoint_dir).resolve() if a.checkpoint_dir else gen3c_dir / "checkpoints"
    man = json.loads((inputs / "manifest.json").read_text())
    frames, size = int(man["frames"]), tuple(int(v) for v in man["size"])
    if frames != FRAMES or size[1] != GEN3C_HW[1]:
        raise SystemExit(f"{inputs} has {frames} frames of {size}; GEN3C needs {FRAMES} frames "
                         f"{GEN3C_HW[1]} wide (export_band --frames 121 --band 116 396 --size 700 1280)")
    pad_rows(size[0])
    if not 0 <= a.shard < a.n_shards:
        raise SystemExit(f"--shard must be in 0..{a.n_shards - 1}")
    model_pt = ckpt_dir / CHECKPOINT / "model.pt"
    for f, repo in ((model_pt, "nvidia/GEN3C-Cosmos-7B"),
                    (ckpt_dir / "Cosmos-Tokenize1-CV8x8x8-720p" / "autoencoder.jit",
                     "nvidia/Cosmos-Tokenize1-CV8x8x8-720p"),
                    (ckpt_dir / "google-t5" / "t5-11b" / "pytorch_model.bin", "google-t5/t5-11b")):
        if not f.is_file():
            raise SystemExit(f"MISSING: {f} (huggingface-cli download {repo} --local-dir "
                             f"{f.parent}; new_weekly_plan.txt NEXT 2, GEN3C)")
    out.mkdir(parents=True, exist_ok=True)
    for prev_path in out.glob("run_info*.json"):
        prev = json.loads(prev_path.read_text())
        if prev.get("subset") != man["subset"] or prev.get("seed") != a.seed:
            raise SystemExit(f"{out} holds a run for subset {prev.get('subset')} seed "
                             f"{prev.get('seed')}; this is {man['subset']} seed {a.seed}. Use a new --out.")
    info_path = out / ("run_info.json" if a.n_shards == 1 else
                       f"run_info_shard{a.shard}of{a.n_shards}.json")

    import torch
    print(f"[gen3c_band] python {sys.version.split()[0]} | torch {torch.__version__} "
          f"cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GiB", flush=True)
    t0 = time.time()
    pipe, d = build_pipeline(gen3c_dir, ckpt_dir, a.seed)
    emb, _ = pipe._run_text_embedding_on_prompt_with_offload(["", d["negative_prompt"]])
    pos, neg = emb[0], emb[1]
    t5_peak = torch.cuda.max_memory_allocated() / 2 ** 30
    pipe._load_network()                     # once, and kept: no reload per sample
    pipe.offload_network = False
    load_s = time.time() - t0

    info = {"seed": a.seed, "subset": man["subset"], "inputs": str(inputs),
            "band": man["band"], "frames": frames, "size": list(size),
            "gen3c_frame": list(GEN3C_HW), "pad_rows": list(pad_rows(size[0])),
            "amodal_completer_tag": man.get("amodal_completer_tag", ""),
            "shard": [a.shard, a.n_shards],
            "gen3c_dir": str(gen3c_dir), "gen3c_commit": git_commit(gen3c_dir),
            "checkpoint": str(model_pt), "checkpoint_bytes": model_pt.stat().st_size,
            "prompt": "", "negative_prompt": d["negative_prompt"], "guidance": d["guidance"],
            "num_steps": d["num_steps"], "fps": d["fps"], "guardrail": False,
            "prompt_upsampler": False,
            "conditioning": "our coarse renders + hole masks as condition_state(_mask); "
                            "frame 0 = the photo; GEN3C's cache, MoGe and trajectory unused",
            "per_sample_seed": "(seed * 1000003 + crc32(name)) % 2**31",
            "kept_frame": man.get("target_frame", frames - 1),
            "model_load_s": round(load_s, 1), "t5_peak_gib": round(t5_peak, 1),
            "gpu": torch.cuda.get_device_name(0)}
    info_path.write_text(json.dumps(info, indent=2))

    dev = torch.device("cuda")
    done, skipped, failed, secs = 0, 0, {}, []
    todo = list(man["samples"])[a.shard::a.n_shards]
    for name in todo:
        if a.limit and done >= a.limit:
            break
        png = out / f"{name}.png"
        if png.exists():
            skipped += 1
            continue
        sd = inputs / name
        if not (sd / "meta.json").exists():
            failed[name] = "not exported"
            continue
        t = time.time()
        video, holes = load_sample(sd, frames, size)
        renders, valid, photo = gen3c_inputs(video, holes)
        cs = torch.from_numpy(renders).permute(0, 3, 1, 2)[None, :, None].to(dev)  # B T N C H W
        cm = torch.from_numpy(valid)[None, :, None, None].to(dev)                   # B T N 1 H W
        img = torch.from_numpy(np.ascontiguousarray(photo)).permute(2, 0, 1)[None, :, None].to(dev)
        pipe.seed = sample_seed(a.seed, name)
        with torch.no_grad():
            vid = pipe._run_model_with_offload(pos, image_or_video_path=img,
                                               rendered_warp_images=cs, rendered_warp_masks=cm,
                                               negative_prompt_embedding=neg)
        if tuple(vid.shape) != (frames, GEN3C_HW[0], GEN3C_HW[1], 3):
            raise SystemExit(f"GEN3C returned {tuple(vid.shape)}, expected "
                             f"{(frames, *GEN3C_HW, 3)}: its API changed")
        tmp = out / f"{name}.tmp.png"
        cv2.imwrite(str(tmp), crop_output(vid[info["kept_frame"]], size[0])[:, :, ::-1])
        os.replace(tmp, png)
        if a.save_video:
            vw = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 int(d["fps"]), (2 * size[1], size[0]))
            for k in range(frames):
                given = (video[k] * 255).round().astype(np.uint8)
                vw.write(np.ascontiguousarray(np.concatenate(
                    [given, crop_output(vid[k], size[0])], 1)[:, :, ::-1]))
            vw.release()
        del cs, cm, img, vid
        done += 1
        secs.append(time.time() - t)
        print(f"[gen3c_band] {name}: {secs[-1]:.0f} s ({done} done, {skipped} already there, "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB)", flush=True)

    have = sum((out / f"{s}.png").exists() for s in todo)
    info.update(n_samples=len(todo), n_done_this_run=done, n_present=have, failed=failed,
                mean_s_per_sample=round(float(np.mean(secs)), 1) if secs else None,
                peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    info_path.write_text(json.dumps(info, indent=2))
    print(f"[gen3c_band] {have}/{len(todo)} outputs in {out}"
          + (f"; {len(failed)} not exported: {sorted(failed)[:3]}" if failed else ""), flush=True)
    return 0 if have == len(todo) or a.limit else 1


def selftest() -> int:
    """No GEN3C: a synthetic export through the loader, GEN3C's conditioning and
    the output's crop, with an identity model standing in for GEN3C."""
    import cv2
    fails = []

    def check(name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        if not ok:
            fails.append(name)

    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="gen3c_band_test_"))
    T, H, W, OUT_H = 5, 60, 128, 64
    d = tmp / "Town05_000001"
    d.mkdir()
    frames = rng.integers(1, 256, (T, H, W, 3)).astype(np.uint8)
    holes = np.zeros((T, H, W), bool)
    for k in range(1, T):
        holes[k, 10:20 + 3 * k, 30:50] = True
        frames[k][holes[k]] = 0
        cv2.imwrite(str(d / f"hole_{k:02d}.png"), holes[k].astype(np.uint8) * 255)
    frames[2, 40, 40] = 0                                   # a render's own black pixel
    for k in range(T):
        cv2.imwrite(str(d / f"frame_{k:02d}.png"), frames[k][:, :, ::-1])
    video, hl = load_sample(d, T, (H, W))
    check("the loader: the frames as written, the holes from hole_<k>.png (a render's own "
          "black pixel is not a hole)",
          np.array_equal((video * 255).round().astype(np.uint8), frames)
          and np.array_equal(hl, holes) and not hl[2, 40, 40])
    renders, valid, photo = gen3c_inputs(video, hl, OUT_H)
    top = (OUT_H - H) // 2
    in_band = renders[:, top:top + H]
    check("GEN3C's renders: (T, 64, W, 3) in [-1, 1], holes at -1 with mask 0, rendered "
          "pixels at mask 1",
          renders.shape == (T, OUT_H, W, 3) and renders.min() >= -1 and renders.max() <= 1
          and bool((in_band[hl] == -1).all()) and not valid[:, top:top + H][hl].any()
          and bool(valid[1:, top:top + H][~hl[1:]].all()))
    check("the padding: holes (-1, mask 0) in the renders; frame 0 and the photo repeat "
          "the photo's edge rows, all rendered",
          bool((renders[1:, :top] == -1).all()) and bool((renders[1:, top + H:] == -1).all())
          and not valid[1:, :top].any() and not valid[1:, top + H:].any()
          and np.array_equal(photo[:top], np.repeat(photo[top:top + 1], top, 0))
          and np.array_equal(renders[0], photo) and bool(valid[0].all()))
    ident = ((renders + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)  # an identity model
    back = crop_output(ident[-1], H)
    check("the output's crop: the band's rows of the last frame, exactly (identity model)",
          back.shape == (H, W, 3) and np.array_equal(back, frames[-1]))
    try:
        pad_rows(701)
        refused = False
    except SystemExit:
        refused = True
    check("an export that cannot be centred in 704 rows is refused", refused)
    (d / "hole_03.png").unlink()
    try:
        load_sample(d, T, (H, W))
        named = False
    except FileNotFoundError as e:
        named = "hole_03.png" in str(e)
    check("an export without hole masks is refused, naming the file", named)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import viewcrafter_band
    check("the per-sample seed is viewcrafter_band's",
          all(sample_seed(s, n) == viewcrafter_band.sample_seed(s, n)
              for s in (0, 1, 2) for n in ("Town05_000001", "x")))
    import pipeline2_provenance as pp
    big = rng.integers(0, 256, (700, 1280, 3)).astype(np.uint8)
    cv2.imwrite(str(tmp / "Town05_000002.png"), big[:, :, ::-1])
    got = pp._external_view(str(tmp), "Town05_000002", (280, 512))
    check("eval_all reads a 700 x 1280 output on the 280-row band (116-396)",
          got.shape == (280, 512, 3) and abs(1280 / 512 * (396 - 116) - 700) < 1e-9)
    print(f"\n{len(fails)} FAILED: {fails}" if fails else "\nALL PASS")
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="GEN3C on an export (GEN3C's env, one A100)")
    r.add_argument("--gen3c_dir", required=True, help="the GEN3C checkout")
    r.add_argument("--checkpoint_dir", default=None, help="default: <gen3c_dir>/checkpoints")
    r.add_argument("--inputs", required=True, help="export_band output (manifest.json)")
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int, default=0, help="stop after this many (0 = all)")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--n_shards", type=int, default=1)
    r.add_argument("--save_video", action="store_true",
                   help="also write <sample>.mp4: the renders given beside GEN3C's frames")
    sub.add_parser("selftest", help="this project's env, no GEN3C")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else selftest()


if __name__ == "__main__":
    sys.exit(main())
