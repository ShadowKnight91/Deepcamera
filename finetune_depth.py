"""
Fine-tune the metric depth model on the training towns' ground-truth depth,
cross-fitted by town: new_weekly_plan.txt Week 2 C (d), declared 10 Nov 2026
after job 855731 (the depth's shape costs >= 1 dB both smooth and at edges; a
depth remap buys 0.06 dB; so the declared fix is a fine-tuned depth model).

CROSS-FITTING. One model per training town held out, trained on the other
training towns, and one trained on all of them:
    <output_dir>/holdout_<Town>/   depth for that town's frames, which it never saw
    <output_dir>/all/              depth for every other town (val, test, the fresh town)
So the retrain on estimated geometry sees depth with the error it will have at
test time, not depth fitted on its own frames. Config.depth_crossfit_dir points
the estimated-geometry pipeline at <output_dir> (crossfit_depth_model in
pipeline2_carla_v2.py).

WHAT IT TRAINS. Config.depth_model_id (Depth Anything V2 Metric Outdoor Small),
end to end, on both views of every training sample (src_rgb/src_depth and
tgt_rgb/tgt_depth, loaded like CARLADataset loads them: legacy maps resampled
onto the RGB grid). Pixels that are sky, or beyond the model's max depth (80 m),
are left out. Images go through the model's own image processor, as at
inference (the HF depth-estimation pipeline SceneParser.estimate_depth uses).
Loss: SILog (lambda 0.5, Depth Anything V2's metric fine-tuning loss) plus a
multi-scale gradient-matching term on the log-depth error (weight 0.5), which
rewards edges where the true depth has them: the thin things (fences, poles,
trees, people) job 855731 found lost. AdamW: 5e-6 for the encoder, 10x that
for the neck and head, 200 warm-up steps, then poly decay; 8000 steps of 8
images; random flips and mild colour jitter. A fixed schedule: nothing is
chosen on held-out frames.

At the end the checkpoint is saved, then scored through the HF pipeline exactly
as SceneParser.estimate_depth runs it, against the base model on the same
frames. For holdout_<Town>, the frames are that town's: an honest out-of-town
number. For all/, they are the val split's: reported, not used to choose.
finetune.json is written last and the folder renamed into place in one step,
so a fold without finetune.json is unfinished, and the pipeline never uses it.

    python finetune_depth.py folds --data_dir carla_data_v4
    python finetune_depth.py train --data_dir carla_data_v4 --output_dir depth_ft --fold_index 0
    python finetune_depth.py selftest

Imports only what pipeline2_carla_v2.py has had since 1 Nov (Config,
CARLADataset and its loaders), so it runs beside the code already on Sol.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FOLD_ALL = "all"
FOLD_PREFIX = "holdout_"
RECORD = "finetune.json"
RECORD_VERSION = 1
SKY = 7                  # the simple label of sky (carla_tags_to_simple)
MIN_DEPTH = 0.11         # CARLADataset clips depth to [0.1, 100]: 0.1 is a clipped value
JITTER = 0.2             # brightness / contrast / saturation, +- this fraction
WARMUP = 200


def _carla():
    import pipeline2_carla_v2 as pc
    return pc


def _train_set(data_dir: str, cfg):
    return _carla().CARLADataset(data_dir, cfg, split="train", lean=True)


def folds(data_dir: str, cfg) -> list:
    """['holdout_<Town>' per training town with frames, sorted, then 'all']."""
    ds = _train_set(data_dir, cfg)
    return [FOLD_PREFIX + t for t in sorted(set(ds._town_of.values()))] + [FOLD_ALL]


VIEW_FILES = ("src_rgb.png", "src_depth.npy", "src_seg.npy", "tgt_rgb.png", "tgt_depth.npy",
              "tgt_seg.npy", "camera.json")


def complete(dirs) -> tuple:
    """(the sample dirs with every file a view needs, the names of the rest)."""
    ok, bad = [], []
    for d in dirs:
        (ok if all((Path(d) / f).exists() for f in VIEW_FILES) else bad).append(d)
    return ok, [Path(d).name for d in bad]


def fold_split(data_dir: str, cfg, fold: str):
    """(training sample dirs, scoring sample dirs, training towns, held-out town
    or None, the training CARLADataset). holdout_<T>: train on every training
    town but T, score on T. all: train on every training town, score on val."""
    ds = _train_set(data_dir, cfg)
    town = {d.name: ds._town_of[d.name] for d in ds.samples}
    known = folds(data_dir, cfg)
    if fold not in known:
        raise SystemExit(f"unknown fold {fold!r}; this data has {known}")
    if fold == FOLD_ALL:
        held, train = None, list(ds.samples)
        score = list(_carla().CARLADataset(data_dir, cfg, split="val", lean=True).samples)
    else:
        held = fold[len(FOLD_PREFIX):]
        train = [d for d in ds.samples if town[d.name] != held]
        score = [d for d in ds.samples if town[d.name] == held]
    return train, score, sorted({town[d.name] for d in train}), held, ds


def augment(img: np.ndarray, depth: np.ndarray, valid: np.ndarray, flip: bool,
            gains=(1.0, 1.0, 1.0)):
    """A horizontal flip of all three maps, then brightness, contrast and
    saturation gains on the image alone."""
    if flip:
        img, depth, valid = img[:, ::-1], depth[:, ::-1], valid[:, ::-1]
    b, c, s = gains
    if (b, c, s) != (1.0, 1.0, 1.0):
        x = img.astype(np.float32) * b
        m = x.mean()
        x = (x - m) * c + m
        g = x.mean(axis=2, keepdims=True)
        img = np.clip((x - g) * s + g, 0, 255).astype(np.uint8)
    return (np.ascontiguousarray(img), np.ascontiguousarray(depth),
            np.ascontiguousarray(valid))


class DepthViews(torch.utils.data.Dataset):
    """Both views of each sample: (pixel_values, depth (H, W) metres, valid
    (H, W) bool), loaded as CARLADataset loads them."""

    def __init__(self, ds, dirs, processor, max_depth: float, train: bool,
                 views=("src", "tgt")):
        self.ds, self.proc, self.max_depth, self.train = ds, processor, max_depth, train
        self.items = [(Path(d), v) for d in dirs for v in views]

    def __len__(self):
        return len(self.items)

    def load(self, k: int):
        """(RGB uint8 (H, W, 3), depth (H, W) float32 m, valid (H, W) bool)."""
        import cv2
        d, v = self.items[k]
        aux = self.ds._aux_fov(self.ds._load_camera(d / "camera.json"))
        img = cv2.imread(str(d / f"{v}_rgb.png"))
        if img is None:
            raise FileNotFoundError(d / f"{v}_rgb.png")
        img = self.ds._fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.INTER_AREA)
        depth = self.ds._load_depth(d / f"{v}_depth.npy", aux)[0].numpy()
        seg = self.ds._load_seg(d / f"{v}_seg.npy", aux)[0].numpy()
        valid = (seg != SKY) & (depth > MIN_DEPTH) & (depth < self.max_depth)
        return img, depth.astype(np.float32), valid

    def __getitem__(self, k: int):
        img, depth, valid = self.load(k)
        if self.train:            # torch's RNG: seeded per DataLoader worker
            flip = bool(torch.rand(()) < 0.5)
            gains = tuple((1.0 + (torch.rand(3) * 2 - 1) * JITTER).tolist())
            img, depth, valid = augment(img, depth, valid, flip, gains)
        pv = self.proc(images=img, return_tensors="pt")["pixel_values"][0]
        return pv, torch.from_numpy(depth), torch.from_numpy(valid)


def silog(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor,
          lam: float = 0.5) -> torch.Tensor:
    """sqrt(mean d^2 - lam (mean d)^2), d = log pred - log gt over the valid
    pixels of the batch (Depth Anything V2's SiLogLoss)."""
    d = torch.log(pred[valid]) - torch.log(gt[valid])
    return torch.sqrt(torch.clamp((d ** 2).mean() - lam * d.mean() ** 2, min=1e-8))


def grad_loss(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor,
              scales: int = 4) -> torch.Tensor:
    """Multi-scale gradient matching on the log-depth error r (MegaDepth): r may
    be a constant (the scale term handles that) but should not change between
    neighbouring valid pixels, so pred's edges fall where gt's do."""
    r = torch.where(valid, torch.log(pred) - torch.log(gt), torch.zeros_like(pred))
    total, n = pred.new_zeros(()), 0
    for s in range(scales):
        k = 2 ** s
        rs, vs = r[:, ::k, ::k], valid[:, ::k, ::k]
        mx, my = vs[:, :, 1:] & vs[:, :, :-1], vs[:, 1:, :] & vs[:, :-1, :]
        cnt = mx.sum() + my.sum()
        if cnt > 0:
            gx = (rs[:, :, 1:] - rs[:, :, :-1]).abs()[mx]
            gy = (rs[:, 1:, :] - rs[:, :-1, :]).abs()[my]
            total = total + (gx.sum() + gy.sum()) / cnt
            n += 1
    return total / max(n, 1)


def lr_factor(step: int, steps: int, warmup: int = WARMUP) -> float:
    """Linear warm-up, then poly(0.9) decay to 0 at `steps`."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, 1.0 - (step - warmup) / max(1, steps - warmup)) ** 0.9


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _predict(pipe, img: np.ndarray) -> np.ndarray:
    """Depth for one RGB image through an HF depth-estimation pipeline, exactly
    as SceneParser.estimate_depth turns its output into metres."""
    import cv2
    from PIL import Image
    h, w = img.shape[:2]
    pred = pipe(Image.fromarray(img))["predicted_depth"]
    pred = (pred.detach().float().cpu().numpy() if torch.is_tensor(pred)
            else np.asarray(pred, dtype=np.float32))
    pred = np.squeeze(pred).astype(np.float32)
    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(pred, 0.1, 100.0)


def depth_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict:
    p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
    d = np.log(p) - np.log(g)
    s = float(np.median(p / g))
    return {"absrel": float(np.mean(np.abs(p - g) / g)),
            "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
            "silog": float(100.0 * math.sqrt(max(float(np.mean(d ** 2) - np.mean(d) ** 2), 0.0))),
            "scale": s, "absrel_scaled": float(np.mean(np.abs(p / s - g) / g))}


def score(model_ids: dict, ds, dirs, n: int, device: str, max_depth: float) -> dict:
    """{label: mean metrics over up to n frames (their src view), spread evenly
    over `dirs`} for each {label: model id or folder}, through the HF pipeline."""
    from transformers import pipeline
    if 0 < n < len(dirs):
        dirs = [dirs[k] for k in sorted(set(np.linspace(0, len(dirs) - 1, n).round().astype(int)))]
    views = DepthViews(ds, dirs, None, max_depth, train=False, views=("src",))
    frames = [views.load(k) for k in range(len(views))]
    out = {}
    for label, mid in model_ids.items():
        pipe = pipeline("depth-estimation", model=str(mid),
                        device=0 if device == "cuda" else -1)
        rows = [depth_metrics(_predict(pipe, img), depth, valid)
                for img, depth, valid in frames if valid.any()]
        out[label] = {k: float(np.median([r[k] for r in rows]) if k == "scale"
                               else np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
        out[label]["n_frames"] = len(rows)
        del pipe
    return out


def train(data_dir: str, output_dir: str, fold: str, cfg=None, base_model: str = None,
          steps: int = 8000, batch_size: int = 8, lr: float = 5e-6, head_lr_mult: float = 10.0,
          grad_weight: float = 0.5, silog_lambda: float = 0.5, warmup: int = WARMUP,
          workers: int = 8, eval_n: int = 200, seed: int = 0, device: str = None,
          log_every: int = 200) -> dict:
    import transformers
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    cfg = cfg or _carla().Config()
    base = base_model or cfg.depth_model_id
    train_dirs, score_dirs, train_towns, held, ds = fold_split(data_dir, cfg, fold)
    train_dirs, skipped = complete(train_dirs)
    score_dirs, skipped_score = complete(score_dirs)
    if skipped or skipped_score:
        print(f"[finetune] left out, a view's file missing: {len(skipped)} training and "
              f"{len(skipped_score)} scoring samples, e.g. {(skipped + skipped_score)[:5]}",
              flush=True)
    if not train_dirs:
        raise SystemExit(f"fold {fold}: no training samples")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    proc = AutoImageProcessor.from_pretrained(base)
    model = AutoModelForDepthEstimation.from_pretrained(base)
    if getattr(model.config, "depth_estimation_type", None) != "metric":
        raise SystemExit(f"{base} is not a metric depth model")
    base_rev = getattr(model.config, "_commit_hash", None)
    max_depth = float(getattr(model.config, "max_depth", None) or 80.0)
    model.to(device).train()
    enc = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    lrs = (lr, lr * head_lr_mult)
    opt = torch.optim.AdamW([{"params": enc, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}],
                            weight_decay=0.01)
    data = DepthViews(ds, train_dirs, proc, max_depth, train=True)
    if len(data) < batch_size:
        raise SystemExit(f"fold {fold}: {len(data)} images, fewer than a batch of {batch_size}")
    loader = torch.utils.data.DataLoader(
        data, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True,
        pin_memory=device == "cuda", persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed))
    print(f"[finetune] fold {fold}: {len(train_dirs)} samples / {len(data)} images from "
          f"{train_towns}; scoring on {len(score_dirs)} "
          f"{'held-out ' + held if held else 'val'} samples | {base} on {device}, "
          f"{steps} steps of {batch_size}", flush=True)
    amp = device == "cuda"
    losses, step, t0 = [], 0, time.time()
    while step < steps:
        for pv, gt, valid in loader:
            if step >= steps:
                break
            if not valid.any():
                continue
            for g, base_lr in zip(opt.param_groups, lrs):
                g["lr"] = base_lr * lr_factor(step, steps, warmup)
            pv, gt, valid = (t.to(device, non_blocking=True) for t in (pv, gt, valid))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                pred = model(pixel_values=pv).predicted_depth
            pred = F.interpolate(pred.float()[:, None], size=gt.shape[-2:], mode="bilinear",
                                 align_corners=False)[:, 0].clamp(min=1e-3)
            loss = silog(pred, gt, valid, silog_lambda)
            if grad_weight:
                loss = loss + grad_weight * grad_loss(pred, gt, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            v = float(loss)
            if not math.isfinite(v):
                raise RuntimeError(f"fold {fold}: loss {v} at step {step}")
            losses.append(v)
            step += 1
            if step % log_every == 0 or step == steps:
                print(f"[finetune] {fold} step {step}/{steps} loss "
                      f"{np.mean(losses[-log_every:]):.4f} lr {opt.param_groups[0]['lr']:.2e} "
                      f"{step / (time.time() - t0):.2f} it/s", flush=True)
    secs = time.time() - t0
    win = max(1, min(50, len(losses) // 10))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{fold}.tmp{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    model.eval()
    model.save_pretrained(tmp)                      # model.safetensors (the default since 4.35)
    proc.save_pretrained(tmp)
    weights = tmp / "model.safetensors"
    model.cpu()
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    ev = score({"base": base, "finetuned": tmp}, ds, score_dirs, eval_n, device, max_depth)
    me = Path(__file__).resolve()
    rec = {"finetune_version": RECORD_VERSION, "fold": fold, "holdout_town": held,
           "train_towns": train_towns, "base_model": base, "base_revision": base_rev,
           "n_train_samples": len(train_dirs), "n_train_images": len(data),
           "skipped_incomplete": skipped + skipped_score,
           "data_fingerprint": hashlib.sha1("\n".join(sorted(d.name for d in train_dirs))
                                            .encode()).hexdigest(),
           "data_dir": str(Path(data_dir).resolve()),
           "steps": steps, "batch_size": batch_size, "lr_encoder": lrs[0], "lr_head": lrs[1],
           "warmup": warmup, "silog_lambda": silog_lambda, "grad_weight": grad_weight,
           "max_depth": max_depth, "min_depth": MIN_DEPTH, "jitter": JITTER, "flip": True,
           "seed": seed, "loss_first": float(np.mean(losses[:win])),
           "loss_last": float(np.mean(losses[-win:])), "train_seconds": round(secs, 1),
           "score": {"frames": f"{held} (held out)" if held else "val split", **ev},
           "weights_sha256": _sha256(weights), "script_sha256": _sha256(me),
           "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "slurm_array": os.environ.get("SLURM_ARRAY_JOB_ID"),
           "device": device, "torch": torch.__version__, "transformers": transformers.__version__}
    (tmp / RECORD).write_text(json.dumps(rec, indent=1))
    final = out / fold
    if final.exists():
        old = out / "_replaced" / f"{fold}_{datetime.datetime.now():%Y%m%dT%H%M%S}"
        old.parent.mkdir(parents=True, exist_ok=True)
        os.replace(final, old)
        print(f"[finetune] the earlier {fold} is in {old}")
    os.replace(tmp, final)
    b, f = ev.get("base", {}), ev.get("finetuned", {})
    fmt = lambda m, k: "--" if k not in m else f"{m[k]:.3f}"
    print(f"[finetune] {fold}: loss {rec['loss_first']:.4f} -> {rec['loss_last']:.4f} in "
          f"{secs / 60:.1f} min | on {rec['score']['frames']} ({f.get('n_frames', 0)} frames): "
          f"AbsRel {fmt(b, 'absrel')} -> {fmt(f, 'absrel')}, delta<1.25 {fmt(b, 'delta1')} -> "
          f"{fmt(f, 'delta1')}, scale {fmt(b, 'scale')} -> {fmt(f, 'scale')}, AbsRel after the "
          f"scale {fmt(b, 'absrel_scaled')} -> {fmt(f, 'absrel_scaled')}", flush=True)
    print(f"[finetune] wrote {final} (weights sha256 {rec['weights_sha256'][:12]})", flush=True)
    return rec


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST: a tiny random Depth Anything on a synthetic three-town dataset, CPU
# ─────────────────────────────────────────────────────────────────────────────
def _fake_data(root: Path, size: int = 64) -> None:
    """Three training towns and the val town, three samples each: a sky band
    over a ground plane seen from 2 m, and a red box 12-20 m away."""
    import cv2
    f = size / (2 * math.tan(math.radians(35)))
    rows = np.arange(size, dtype=np.float32)[:, None] * np.ones((1, size), np.float32)
    for t, town in enumerate(("Town01", "Town03", "Town04", "Town02")):
        for k in range(3):
            d = root / f"{town}_{k:06d}"
            d.mkdir(parents=True)
            for v, shift in (("src", 0), ("tgt", 3)):
                hz = size // 3 + k + shift
                ground = np.where(rows > hz, 2.0 * f / np.maximum(rows - hz, 0.5), 1000.0)
                seg = np.where(rows > hz, 1, 11).astype(np.uint8)          # road / sky (CARLA tags)
                x0 = 8 + 6 * k + 4 * t
                box = (rows > hz - 6) & (rows < hz + 10) & (np.arange(size)[None, :] >= x0) \
                    & (np.arange(size)[None, :] < x0 + 14)
                bz = 12.0 + 2.0 * k + t
                depth = np.where(box, bz, ground).astype(np.float32)
                seg = np.where(box, 3, seg).astype(np.uint8)                # building
                g = np.clip(255 - 220 * np.minimum(ground, 60) / 60, 0, 255)
                img = np.stack([g, g, g], -1)
                img[rows <= hz] = (200, 220, 250)
                img[box] = (200, 40, 40)
                cv2.imwrite(str(d / f"{v}_rgb.png"), cv2.cvtColor(img.astype(np.uint8),
                                                                   cv2.COLOR_RGB2BGR))
                np.save(d / f"{v}_depth.npy", depth)
                np.save(d / f"{v}_seg.npy", seg)
                np.save(d / f"{v}_instance.npy", np.zeros((size, size), np.int32))
            (d / "camera.json").write_text(json.dumps({
                "sensor_fov": {"rgb": 70.0, "depth": 70.0},
                "intrinsics": {"fx": f, "fy": f, "cx": size / 2, "cy": size / 2},
                "move": {"pitch_down_deg": 0.0, "yaw_right_deg": 10.0, "tx": 0.0, "ty": 0.0,
                         "tz": 0.0, "move_type": "inplace"}}))
            (d / "actors.json").write_text("[]")


def _tiny_base(path: Path) -> None:
    from transformers import (DepthAnythingConfig, DepthAnythingForDepthEstimation,
                              Dinov2Config, DPTImageProcessor)
    torch.manual_seed(0)
    bb = Dinov2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
                      intermediate_size=64, image_size=56, patch_size=14,
                      out_features=["stage1", "stage2", "stage3", "stage4"],
                      reshape_hidden_states=False)
    mcfg = DepthAnythingConfig(backbone_config=bb, reassemble_hidden_size=32,
                               neck_hidden_sizes=[8, 16, 32, 32], fusion_hidden_size=16,
                               head_hidden_size=8, depth_estimation_type="metric", max_depth=80)
    DepthAnythingForDepthEstimation(mcfg).save_pretrained(path)
    DPTImageProcessor(size={"height": 56, "width": 56}, keep_aspect_ratio=True,
                      ensure_multiple_of=14, resample=3, do_pad=False,
                      image_mean=[0.485, 0.456, 0.406],
                      image_std=[0.229, 0.224, 0.225]).save_pretrained(path)


def selftest() -> int:
    fails = []

    def ok(name, cond, detail=""):
        print(("  PASS  " if cond else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
        if not cond:
            fails.append(name)

    import logging
    logging.getLogger().setLevel(logging.WARNING)
    pc = _carla()
    root = Path(tempfile.mkdtemp(prefix="finetune_depth_test_"))
    try:
        data, base, out = root / "data", root / "base", root / "depth_ft"
        _fake_data(data)
        _tiny_base(base)
        cfg = pc.Config()
        cfg.image_w = cfg.image_h = 64
        fl = folds(str(data), cfg)
        ok("folds: one per training town with frames, then all",
           fl == ["holdout_Town01", "holdout_Town03", "holdout_Town04", "all"], fl)
        tr, sc, towns, held, _ = fold_split(str(data), cfg, "holdout_Town01")
        ok("holdout_Town01 trains on the other towns and scores on Town01 alone",
           towns == ["Town03", "Town04"] and held == "Town01" and len(tr) == 6
           and {d.name.split("_")[0] for d in sc} == {"Town01"}, (towns, len(tr), len(sc)))
        tr, sc, towns, held, ds = fold_split(str(data), cfg, "all")
        ok("all trains on every training town and scores on val",
           towns == ["Town01", "Town03", "Town04"] and held is None
           and {d.name.split("_")[0] for d in sc} == {"Town02"})
        try:
            fold_split(str(data), cfg, "holdout_Town02")
            ok("a fold that is not a training town is refused", False)
        except SystemExit:
            ok("a fold that is not a training town is refused", True)

        ok_, bad_ = complete(tr + [data / "Town01_999999"])
        ok("a sample missing a view's file is left out, not a crash mid-training",
           len(ok_) == len(tr) and bad_ == ["Town01_999999"])
        views = DepthViews(ds, tr[:1], None, 80.0, train=False)
        img, depth, valid = views.load(0)
        ok("a view: sky and the far plane out of the loss, the ground and the box in",
           img.shape == (64, 64, 3) and not valid[:5].any() and valid[-5:].all()
           and not valid[depth >= 80].any())
        a = augment(img, depth, valid, True)
        ok("a flip mirrors the image, its depth and its mask together",
           np.array_equal(a[0], img[:, ::-1]) and np.array_equal(a[1], depth[:, ::-1])
           and np.array_equal(a[2], valid[:, ::-1]))
        j = augment(img, depth, valid, False, (1.2, 0.8, 1.1))
        ok("colour jitter changes the image only",
           not np.array_equal(j[0], img) and np.array_equal(j[1], depth)
           and np.array_equal(j[2], valid))

        g = torch.full((1, 8, 8), 10.0)
        v = torch.ones(1, 8, 8, dtype=torch.bool)
        ok("SILog(lambda 0.5) of a 2x-too-far prediction is sqrt(0.5) log 2; gradient term 0",
           abs(float(silog(g * 2, g, v)) - math.sqrt(0.5) * math.log(2)) < 1e-5
           and float(grad_loss(g * 2, g, v)) < 1e-6)
        step_gt = g.clone()
        step_gt[:, :, 4:] = 30.0
        ok("the gradient term punishes a prediction smooth across a true edge",
           float(grad_loss(torch.full_like(g, 15.0), step_gt, v)) > 0.05)
        ok("lr: warm-up to 1, then decay to 0",
           abs(lr_factor(WARMUP - 1, 1000) - 1.0) < 1e-9 and lr_factor(999, 1000) < 0.01)

        kw = dict(cfg=cfg, base_model=str(base), steps=60, batch_size=4, lr=3e-3, warmup=5,
                  head_lr_mult=1.0, workers=0, eval_n=3, device="cpu", log_every=20)
        rec = train(str(data), str(out), "holdout_Town01", **kw)
        fd = out / "holdout_Town01"
        ok("training lowers the loss by a fifth or more", rec["loss_last"] < 0.8 * rec["loss_first"],
           f"{rec['loss_first']:.3f} -> {rec['loss_last']:.3f}")
        ok("the fold folder: weights, config, processor and finetune.json; nothing left over",
           all((fd / n).exists() for n in ("model.safetensors", "config.json",
                                            "preprocessor_config.json", RECORD))
           and not [p for p in out.iterdir() if p.name.startswith(".")])
        r = json.loads((fd / RECORD).read_text())
        ok("finetune.json: held-out town, training towns, images, weights hash",
           r["holdout_town"] == "Town01" and r["train_towns"] == ["Town03", "Town04"]
           and r["n_train_images"] == 12 and r["weights_sha256"] == _sha256(fd / "model.safetensors"))
        sb, sf = r["score"]["base"], r["score"]["finetuned"]
        ok("scored on the held-out town against the base model",
           r["score"]["frames"] == "Town01 (held out)" and sf["n_frames"] == 3
           and sf["absrel"] < 0.8 * sb["absrel"], f"AbsRel {sb['absrel']:.3f} -> {sf['absrel']:.3f}")
        from transformers import pipeline
        pipe = pipeline("depth-estimation", model=str(fd), device=-1)
        ok("the saved fold loads in the HF pipeline as a metric model, as SceneParser loads it",
           getattr(pipe.model.config, "depth_estimation_type", None) == "metric")
        d = _predict(pipe, img)
        ok("...and gives depth on the image grid, in metres",
           d.shape == (64, 64) and 0.1 <= d.min() and d.max() <= 100.0)
        rec2 = train(str(data), str(out), "holdout_Town01", **kw)
        ok("a rerun replaces the fold and keeps the earlier one under _replaced/",
           json.loads((fd / RECORD).read_text())["written_at"] == rec2["written_at"]
           and len(list((out / "_replaced").iterdir())) == 1)
        train(str(data), str(out), "all", **kw)
        ra = json.loads((out / "all" / RECORD).read_text())
        ok("all/: every training town, scored on val",
           ra["train_towns"] == ["Town01", "Town03", "Town04"] and ra["score"]["frames"] == "val split")
        if hasattr(pc, "crossfit_depth_model"):       # the 10 Nov pipeline2_carla_v2.py
            pick = lambda town: Path(pc.crossfit_depth_model(str(out), town)).name
            ok("pipeline: a Town01 frame gets holdout_Town01, a val frame all",
               pick("Town01") == "holdout_Town01" and pick("Town02") == "all")
            try:
                pick("Town03")
                ok("pipeline: a training town without its fold is refused (no in-sample depth)",
                   False)
            except ValueError:
                ok("pipeline: a training town without its fold is refused (no in-sample depth)",
                   True)
            sig = pc.crossfit_signature(str(out))
            ok("pipeline: the cross-fit signature names each finished fold by its weights",
               set(sig["folds"]) == {"holdout_Town01", "all"}
               and sig["folds"]["all"] == ra["weights_sha256"][:12], sig)
            pcfg = pc.Config()
            pcfg.device = "cpu"
            sp = pc.SceneParser(pcfg)
            dp = sp.estimate_depth(img, pc.crossfit_depth_model(str(out), "Town01"))
            ok("pipeline: SceneParser.estimate_depth loads the fold and predicts what it was "
               "scored on", np.allclose(dp, _predict(pipe, img), atol=1e-4)
               and sp._depth_model is None, f"max diff {np.abs(dp - _predict(pipe, img)).max():.2e}")
        else:
            print("  SKIP  pipeline checks: this pipeline2_carla_v2.py predates crossfit_depth_model")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("folds", help="list the folds this data gives")
    f.add_argument("--data_dir", required=True)
    t = sub.add_parser("train", help="fine-tune one fold")
    t.add_argument("--data_dir", required=True)
    t.add_argument("--output_dir", required=True, help="the cross-fit folder (Config.depth_crossfit_dir)")
    g = t.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", help="holdout_<Town> or all")
    g.add_argument("--fold_index", type=int, help="index into `folds` (a SLURM array task id)")
    t.add_argument("--base_model", default=None, help="default: Config.depth_model_id")
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--batch_size", type=int, default=8)
    t.add_argument("--lr", type=float, default=5e-6, help="the encoder's learning rate")
    t.add_argument("--head_lr_mult", type=float, default=10.0)
    t.add_argument("--grad_weight", type=float, default=0.5)
    t.add_argument("--silog_lambda", type=float, default=0.5)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--eval_n", type=int, default=200, help="frames scored at the end")
    t.add_argument("--seed", type=int, default=0)
    sub.add_parser("selftest", help="a tiny model on synthetic data, CPU, about a minute")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    cfg = _carla().Config()
    if a.mode == "folds":
        for k, name in enumerate(folds(a.data_dir, cfg)):
            print(k, name)
        return 0
    fold = a.fold
    if fold is None:
        fl = folds(a.data_dir, cfg)
        if not 0 <= a.fold_index < len(fl):
            raise SystemExit(f"--fold_index {a.fold_index}: this data has {len(fl)} folds {fl}")
        fold = fl[a.fold_index]
    train(a.data_dir, a.output_dir, fold, cfg=cfg, base_model=a.base_model, steps=a.steps,
          batch_size=a.batch_size, lr=a.lr, head_lr_mult=a.head_lr_mult,
          grad_weight=a.grad_weight, silog_lambda=a.silog_lambda, workers=a.workers,
          eval_n=a.eval_n, seed=a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
