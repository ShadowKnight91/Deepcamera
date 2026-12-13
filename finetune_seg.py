"""
Fine-tune the panoptic segmenter on the training towns' ground-truth labels
and instances, cross-fitted by town: new_weekly_plan.txt SPRINT 4, declared 16
Nov 2026 after the labels oracle (jobs 1572555 / 1572743: with the simulator's
labels and instances in place of the segmenter's, the method's lead on people
under estimated depth came back, +0.12 [+0.04, +0.20] from a tie -- so the
declared fix is a fine-tuned segmenter, cross-fitted as the depth model was).

CROSS-FITTING, as finetune_depth.py (its folds and fold_split are used here):
    <output_dir>/holdout_<Town>/   labels for that town's frames, which it never saw
    <output_dir>/all/              labels for every other town (val, test, the fresh town)
Config.seg_crossfit_dir points the estimated-geometry pipeline at <output_dir>
(crossfit_seg_model / seg_model_for in pipeline2_carla_v2.py).

WHAT IT TRAINS. Config.seg_model_id (Mask2Former Swin-S, Cityscapes panoptic)
end to end, on both views of every training sample. The targets are in the
model's own classes, matched by NAME: CARLA >= 0.9.14 tags 1-19 are the
Cityscapes classes road .. bicycle; road lines, ground and rail track count as
road, static and bridge as building, guard rail as fence; unlabelled, dynamic,
other and water are left out of the loss. Stuff classes are one segment per
image; person, rider and the six vehicle classes are one segment per CARLA
instance id, so the model learns to split a crowd, which is what the pipeline
needs (every actor token, billboard and completion starts from an instance).
Images and targets go through the model's own image processor, as at inference
(SceneParser.segment). Loss: Mask2Former's own (Hungarian-matched mask BCE +
Dice + class CE). AdamW, 1e-5 for the Swin backbone and 1e-4 for the decoders,
weight decay 0.05, gradients clipped at 0.01 over the whole model (Mask2Former's
recipe), 200 warm-up steps, then poly decay; 8000 steps of 8 images; random
flips and mild colour jitter. A fixed schedule: nothing is chosen on
held-out frames.

At the end the checkpoint is saved, then scored THROUGH SceneParser.segment --
the exact inference path the estimator cache is filled with -- against the base
model on the same frames: person and vehicle instance recall and precision at
mask IoU 0.5 (instances of at least 80 px, extract_actor_assets' floor), and the
simple labels' mean IoU. For holdout_<Town>, the frames are that town's: an
honest out-of-town number. For all/, they are the val split's: reported, not
used to choose. finetune.json is written last and the folder renamed into place
in one step, so a fold without finetune.json is unfinished, and the pipeline
never uses it.

    python finetune_seg.py folds --data_dir carla_data_v4
    python finetune_seg.py train --data_dir carla_data_v4 --output_dir seg_ft --fold_index 0
    python finetune_seg.py selftest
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

import finetune_depth as fdp

FOLD_ALL, FOLD_PREFIX, RECORD = fdp.FOLD_ALL, fdp.FOLD_PREFIX, fdp.RECORD
RECORD_VERSION = 1
IGNORE = 255                 # the processor's ignore_index: left out of the loss
WARMUP = fdp.WARMUP
JITTER = fdp.JITTER
MIN_INSTANCE_PX = 80         # extract_actor_assets' floor: a smaller actor gets no token
MATCH_IOU = 0.5
VIEW_FILES = ("src_rgb.png", "src_seg.npy", "src_instance.npy",
              "tgt_rgb.png", "tgt_seg.npy", "tgt_instance.npy", "camera.json")

# CARLA >= 0.9.14 tag -> the Cityscapes class NAME it is (pipeline2_carla_v2's
# tag table has the numbering). Tags not here are left out of the loss.
TAG_TO_NAME = {1: "road", 2: "sidewalk", 3: "building", 4: "wall", 5: "fence", 6: "pole",
               7: "traffic light", 8: "traffic sign", 9: "vegetation", 10: "terrain",
               11: "sky", 12: "person", 13: "rider", 14: "car", 15: "truck", 16: "bus",
               17: "train", 18: "motorcycle", 19: "bicycle",
               24: "road", 25: "road", 27: "road",          # road lines, ground, rail track
               20: "building", 26: "building",              # static, bridge
               28: "fence"}                                 # guard rail
THING_NAMES = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")


def _carla():
    import pipeline2_carla_v2 as pc
    return pc


def _norm(name: str) -> str:
    return str(name).lower().replace("_", " ").replace("-", " ").strip()


def class_tables(id2label: dict):
    """(tag -> model class LUT (256,), IGNORE where a tag is not scored; the
    thing classes' ids), from the model's own class names."""
    by_name = {_norm(n): int(k) for k, n in id2label.items()}
    missing = sorted({n for n in TAG_TO_NAME.values() if n not in by_name})
    if missing:
        raise SystemExit(f"the segmenter has no class named {missing}: not a Cityscapes model")
    lut = np.full(256, IGNORE, np.int64)
    for tag, name in TAG_TO_NAME.items():
        lut[tag] = by_name[name]
    return lut, frozenset(by_name[n] for n in THING_NAMES)


def complete(dirs) -> tuple:
    """(the sample dirs with every file a view needs, the names of the rest)."""
    ok, bad = [], []
    for d in dirs:
        (ok if all((Path(d) / f).exists() for f in VIEW_FILES) else bad).append(d)
    return ok, [Path(d).name for d in bad]


def panoptic_targets(cls: np.ndarray, inst: np.ndarray, things) -> tuple:
    """(segment map (H, W) int32, {segment id: class}) from per-pixel model
    classes and the instance map: one segment per stuff class, one per thing
    instance; pixels of no scored class, or of a thing without an instance id,
    are IGNORE. Segment ids skip IGNORE."""
    seg = np.full(cls.shape, IGNORE, np.int32)
    mapping, nxt = {}, 1
    for c in np.unique(cls):
        if c == IGNORE:
            continue
        m = cls == c
        parts = ([m & (inst == i) for i in np.unique(inst[m]) if i > 0] if int(c) in things
                 else [m])
        for mm in parts:
            if nxt == IGNORE:
                nxt += 1
            seg[mm] = nxt
            mapping[nxt] = int(c)
            nxt += 1
    return seg, mapping


class SegViews(torch.utils.data.Dataset):
    """Both views of each sample, loaded as CARLADataset loads them (resized
    and field-of-view matched to the RGB grid): (pixel_values, pixel_mask,
    mask_labels, class_labels) through the model's processor."""

    def __init__(self, ds, dirs, processor, lut, things, train: bool, views=("src", "tgt")):
        self.ds, self.proc, self.lut, self.things, self.train = ds, processor, lut, things, train
        self.items = [(Path(d), v) for d in dirs for v in views]

    def __len__(self):
        return len(self.items)

    def load(self, k: int):
        """(RGB uint8 (H, W, 3), raw CARLA tags (H, W) uint8, instances (H, W) int64)."""
        import cv2
        pc = _carla()
        d, v = self.items[k]
        aux = self.ds._aux_fov(self.ds._load_camera(d / "camera.json"))
        img = cv2.imread(str(d / f"{v}_rgb.png"))
        if img is None:
            raise FileNotFoundError(d / f"{v}_rgb.png")
        img = self.ds._fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.INTER_AREA)
        tags = self.ds._fit(np.load(str(d / f"{v}_seg.npy")).astype(np.uint8), cv2.INTER_NEAREST)
        tags = pc.fov_resample(tags, aux, self.ds.cfg.fov_deg)
        inst = self.ds._load_instance(d / f"{v}_instance.npy", aux)[0].numpy()
        return img, tags, inst

    def __getitem__(self, k: int):
        img, tags, inst = self.load(k)
        seg, mapping = panoptic_targets(self.lut[tags], inst, self.things)
        if self.train:            # torch's RNG: seeded per DataLoader worker
            flip = bool(torch.rand(()) < 0.5)
            gains = tuple((1.0 + (torch.rand(3) * 2 - 1) * JITTER).tolist())
            img, seg, _ = fdp.augment(img, seg, np.ones(seg.shape, bool), flip, gains)
        if not mapping:
            return None
        enc = self.proc(images=img, segmentation_maps=seg, instance_id_to_semantic_id=mapping,
                        return_tensors="pt")
        return (enc["pixel_values"][0], enc["pixel_mask"][0], enc["mask_labels"][0],
                enc["class_labels"][0])


def collate(items):
    """A batch of the views that kept a scored segment (None items dropped)."""
    items = [x for x in items if x is not None]
    if not items:
        return None
    return (torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items]),
            [x[2] for x in items], [x[3] for x in items])


def instance_match(gt: np.ndarray, pred: np.ndarray, thr: float = MATCH_IOU) -> tuple:
    """(matched, n_gt, n_pred): greedy one-to-one matching by mask IoU >= thr
    between the instances (ids > 0) of two maps, each of at least
    MIN_INSTANCE_PX pixels."""
    g_ids = [i for i in np.unique(gt) if i > 0 and int((gt == i).sum()) >= MIN_INSTANCE_PX]
    p_ids = [i for i in np.unique(pred) if i > 0 and int((pred == i).sum()) >= MIN_INSTANCE_PX]
    pairs = []
    for gi in g_ids:
        gm = gt == gi
        for pi in np.unique(pred[gm]):
            if pi in p_ids:
                pm = pred == pi
                iou = float((gm & pm).sum()) / float((gm | pm).sum())
                if iou >= thr:
                    pairs.append((iou, gi, pi))
    used_g, used_p, matched = set(), set(), 0
    for _iou, gi, pi in sorted(pairs, reverse=True):
        if gi not in used_g and pi not in used_p:
            used_g.add(gi), used_p.add(pi)
            matched += 1
    return matched, len(g_ids), len(p_ids)


def seg_counts(label: np.ndarray, inst: np.ndarray, gt_label: np.ndarray,
               gt_inst: np.ndarray) -> dict:
    """One frame's counts: per simple class the label intersection and union,
    and person / vehicle instance matches, from SceneParser.segment's maps."""
    out = {}
    for c in range(8):
        a, b = label == c, gt_label == c
        out[f"i{c}"], out[f"u{c}"] = int((a & b).sum()), int((a | b).sum())
    for c, name in ((1, "person"), (2, "vehicle")):
        m, g, p = instance_match(np.where(gt_label == c, gt_inst, 0), np.where(label == c, inst, 0))
        out[f"{name}_match"], out[f"{name}_gt"], out[f"{name}_pred"] = m, g, p
    return out


def summarise(rows: list) -> dict:
    """Pooled instance recall / precision per class and the simple labels' mIoU."""
    tot = {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}
    out = {"n_frames": len(rows)}
    for name in ("person", "vehicle"):
        m, g, p = tot.get(f"{name}_match", 0), tot.get(f"{name}_gt", 0), tot.get(f"{name}_pred", 0)
        out[f"{name}_recall"] = m / g if g else None
        out[f"{name}_precision"] = m / p if p else None
        out[f"{name}_instances"] = g
    ious = [tot[f"i{c}"] / tot[f"u{c}"] for c in range(8) if tot.get(f"u{c}")]
    out["miou_simple"] = float(np.mean(ious)) if ious else None
    return out


def score(model_ids: dict, ds, dirs, n: int, device: str, cfg) -> dict:
    """{label: summarise(...) over up to n frames (their src view), spread
    evenly over `dirs`} for each {label: model id or folder}, THROUGH
    SceneParser.segment, as the estimator cache is filled."""
    import copy
    pc = _carla()
    if 0 < n < len(dirs):
        dirs = [dirs[k] for k in sorted(set(np.linspace(0, len(dirs) - 1, n).round().astype(int)))]
    views = SegViews(ds, dirs, None, None, None, train=False, views=("src",))
    frames = []
    for k in range(len(views)):
        img, tags, inst = views.load(k)
        gl = pc.carla_tags_to_simple(tags).astype(np.int32)
        frames.append((img, gl, np.where((gl == 1) | (gl == 2), inst, 0)))
    out = {}
    for label, mid in model_ids.items():
        pcfg = copy.copy(cfg)
        pcfg.device, pcfg.seg_model_id = device, str(mid)
        sp = pc.SceneParser(pcfg)
        out[label] = summarise([seg_counts(*sp.segment(img), gl, gi) for img, gl, gi in frames])
        del sp
        if device == "cuda":
            torch.cuda.empty_cache()
    return out


def train(data_dir: str, output_dir: str, fold: str, cfg=None, base_model: str = None,
          steps: int = 8000, batch_size: int = 8, lr: float = 1e-5, head_lr_mult: float = 10.0,
          weight_decay: float = 0.05, warmup: int = WARMUP, workers: int = 8, eval_n: int = 200,
          seed: int = 0, device: str = None, log_every: int = 200) -> dict:
    import transformers
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    cfg = cfg or _carla().Config()
    base = base_model or cfg.seg_model_id
    train_dirs, score_dirs, train_towns, held, ds = fdp.fold_split(data_dir, cfg, fold)
    train_dirs, skipped = complete(train_dirs)
    score_dirs, skipped_score = complete(score_dirs)
    if skipped or skipped_score:
        print(f"[finetune_seg] left out, a view's file missing: {len(skipped)} training and "
              f"{len(skipped_score)} scoring samples, e.g. {(skipped + skipped_score)[:5]}",
              flush=True)
    if not train_dirs:
        raise SystemExit(f"fold {fold}: no training samples")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    proc = AutoImageProcessor.from_pretrained(base)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(base)
    lut, things = class_tables(model.config.id2label)
    base_rev = getattr(model.config, "_commit_hash", None)
    model.to(device).train()
    enc = [p for n, p in model.named_parameters() if ".pixel_level_module.encoder." in f".{n}"]
    rest = [p for n, p in model.named_parameters() if ".pixel_level_module.encoder." not in f".{n}"]
    if not enc:
        raise SystemExit(f"{base}: no pixel_level_module.encoder parameters (not a Mask2Former?)")
    lrs = (lr, lr * head_lr_mult)
    opt = torch.optim.AdamW([{"params": enc, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}],
                            weight_decay=weight_decay)
    data = SegViews(ds, train_dirs, proc, lut, things, train=True)
    if len(data) < batch_size:
        raise SystemExit(f"fold {fold}: {len(data)} images, fewer than a batch of {batch_size}")
    loader = torch.utils.data.DataLoader(
        data, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True,
        pin_memory=device == "cuda", persistent_workers=workers > 0, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed))
    print(f"[finetune_seg] fold {fold}: {len(train_dirs)} samples / {len(data)} images from "
          f"{train_towns}; scoring on {len(score_dirs)} "
          f"{'held-out ' + held if held else 'val'} samples | {base} on {device}, "
          f"{steps} steps of {batch_size}", flush=True)
    amp = device == "cuda"
    losses, step, t0 = [], 0, time.time()
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            if batch is None:
                continue
            pv, pm, ml, cl = batch
            for g, base_lr in zip(opt.param_groups, lrs):
                g["lr"] = base_lr * fdp.lr_factor(step, steps, warmup)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = model(pixel_values=pv.to(device, non_blocking=True),
                             pixel_mask=pm.to(device, non_blocking=True),
                             mask_labels=[m.to(device) for m in ml],
                             class_labels=[c.to(device) for c in cl]).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Mask2Former's own recipe clips the whole model's gradient at 0.01;
            # under AdamW that only keeps a rare spike out of the moments.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
            opt.step()
            v = float(loss.detach())
            if not math.isfinite(v):
                raise RuntimeError(f"fold {fold}: loss {v} at step {step}")
            losses.append(v)
            step += 1
            if step % log_every == 0 or step == steps:
                print(f"[finetune_seg] {fold} step {step}/{steps} loss "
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
    model.save_pretrained(tmp)                      # model.safetensors
    proc.save_pretrained(tmp)
    weights = tmp / "model.safetensors"
    model.cpu()
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    ev = score({"base": base, "finetuned": tmp}, ds, score_dirs, eval_n, device, cfg)
    me = Path(__file__).resolve()
    rec = {"finetune_version": RECORD_VERSION, "estimator": "segmentation", "fold": fold,
           "holdout_town": held, "train_towns": train_towns, "base_model": base,
           "base_revision": base_rev, "n_train_samples": len(train_dirs),
           "n_train_images": len(data), "skipped_incomplete": skipped + skipped_score,
           "data_fingerprint": hashlib.sha1("\n".join(sorted(d.name for d in train_dirs))
                                            .encode()).hexdigest(),
           "data_dir": str(Path(data_dir).resolve()),
           "steps": steps, "batch_size": batch_size, "lr_backbone": lrs[0], "lr_decoders": lrs[1],
           "weight_decay": weight_decay, "warmup": warmup, "jitter": JITTER, "flip": True,
           "tag_to_class": {str(t): n for t, n in TAG_TO_NAME.items()},
           "min_instance_px": MIN_INSTANCE_PX, "match_iou": MATCH_IOU,
           "seed": seed, "loss_first": float(np.mean(losses[:win])),
           "loss_last": float(np.mean(losses[-win:])), "train_seconds": round(secs, 1),
           "score": {"frames": f"{held} (held out)" if held else "val split", **ev},
           "weights_sha256": fdp._sha256(weights), "script_sha256": fdp._sha256(me),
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
        print(f"[finetune_seg] the earlier {fold} is in {old}")
    os.replace(tmp, final)
    b, f = ev.get("base", {}), ev.get("finetuned", {})
    fmt = lambda m, k: "--" if m.get(k) is None else f"{m[k]:.3f}"
    print(f"[finetune_seg] {fold}: loss {rec['loss_first']:.4f} -> {rec['loss_last']:.4f} in "
          f"{secs / 60:.1f} min | on {rec['score']['frames']} ({f.get('n_frames', 0)} frames): "
          f"person recall {fmt(b, 'person_recall')} -> {fmt(f, 'person_recall')}, precision "
          f"{fmt(b, 'person_precision')} -> {fmt(f, 'person_precision')}; vehicle recall "
          f"{fmt(b, 'vehicle_recall')} -> {fmt(f, 'vehicle_recall')}; label mIoU "
          f"{fmt(b, 'miou_simple')} -> {fmt(f, 'miou_simple')}", flush=True)
    print(f"[finetune_seg] wrote {final} (weights sha256 {rec['weights_sha256'][:12]})", flush=True)
    return rec


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST: a tiny random Mask2Former on synthetic three-town data, CPU
# ─────────────────────────────────────────────────────────────────────────────
CITYSCAPES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
              "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car", "truck",
              "bus", "train", "motorcycle", "bicycle")


def _fake_data(root: Path, size: int = 64) -> None:
    """finetune_depth's synthetic towns (road, sky and a building box), plus two
    pedestrians with their own instance ids and a car, so there is a crowd to
    split."""
    import cv2
    fdp._fake_data(root, size)
    for d in sorted(root.iterdir()):
        for v in ("src", "tgt"):
            img = cv2.imread(str(d / f"{v}_rgb.png"))
            seg = np.load(d / f"{v}_seg.npy")
            inst = np.load(d / f"{v}_instance.npy")
            for k, (x0, colour, tag, iid) in enumerate(((4, (0, 0, 255), 12, 501),
                                                        (12, (0, 255, 0), 12, 502),
                                                        (40, (255, 0, 0), 14, 503))):
                ys, xs = slice(size - 30, size - 6), slice(x0, x0 + (8 if tag == 12 else 18))
                img[ys, xs] = colour
                seg[ys, xs] = tag
                inst[ys, xs] = iid
            cv2.imwrite(str(d / f"{v}_rgb.png"), img)
            np.save(d / f"{v}_seg.npy", seg)
            np.save(d / f"{v}_instance.npy", inst)


def _tiny_base(path: Path, size: int = 64) -> None:
    from transformers import (Mask2FormerConfig, Mask2FormerForUniversalSegmentation,
                              Mask2FormerImageProcessor, SwinConfig)
    torch.manual_seed(0)
    id2label = dict(enumerate(CITYSCAPES))
    bb = SwinConfig(image_size=size, patch_size=4, embed_dim=16, depths=[1, 1, 1, 1],
                    num_heads=[1, 2, 2, 4], window_size=4,
                    out_features=["stage1", "stage2", "stage3", "stage4"])
    mcfg = Mask2FormerConfig(backbone_config=bb, num_labels=len(CITYSCAPES), id2label=id2label,
                             label2id={n: i for i, n in id2label.items()}, feature_size=32,
                             mask_feature_size=32, hidden_dim=32, encoder_feedforward_dim=64,
                             encoder_layers=1, decoder_layers=2, num_attention_heads=2,
                             dim_feedforward=64, num_queries=12, train_num_points=256)
    Mask2FormerForUniversalSegmentation(mcfg).save_pretrained(path)
    Mask2FormerImageProcessor(size={"height": size, "width": size}, ignore_index=IGNORE,
                              do_reduce_labels=False, num_labels=len(CITYSCAPES),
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
    root = Path(tempfile.mkdtemp(prefix="finetune_seg_test_"))
    try:
        data, base, out = root / "data", root / "base", root / "seg_ft"
        _fake_data(data)
        _tiny_base(base)
        cfg = pc.Config()
        cfg.image_w = cfg.image_h = 64
        lut, things = class_tables(dict(enumerate(CITYSCAPES)))
        ok("tags 1-19 are the Cityscapes classes in order; road lines / ground count as road; "
           "unlabelled and dynamic are not scored",
           all(lut[t] == t - 1 for t in range(1, 20)) and lut[24] == lut[25] == 0
           and lut[0] == IGNORE and lut[21] == IGNORE and things == frozenset(range(11, 19)))
        cls = np.array([[0, 0, 11, 11], [0, 0, 11, 11], [10, IGNORE, 13, 13]])
        inst = np.array([[0, 0, 7, 8], [0, 0, 7, 8], [0, 0, 9, 9]])
        seg, mp = panoptic_targets(cls, inst, things)
        ok("targets: one segment per stuff class, one per person / car instance, IGNORE kept",
           sorted(mp.values()) == [0, 10, 11, 11, 13] and seg[2, 1] == IGNORE
           and seg[0, 2] != seg[0, 3] and seg[0, 0] == seg[1, 1], (mp, seg.tolist()))
        crowd = np.full((4, 4), 11)
        cseg, cmp_ = panoptic_targets(crowd, np.arange(16).reshape(4, 4), things)
        ok("...a person pixel without an instance id is not scored, each id its own segment",
           len(cmp_) == 15 and cseg[0, 0] == IGNORE)
        g = np.zeros((40, 40), int); p = np.zeros((40, 40), int)
        g[0:20, 0:20] = 1; g[20:40, 20:40] = 2; p[0:20, 0:18] = 5; p[24:40, 24:40] = 6
        m, ng, npred = instance_match(g, p, 0.5)
        ok("instance matching: IoU >= 0.5 one-to-one (0.9 matches, 0.64 matches)",
           (m, ng, npred) == (2, 2, 2))
        m2, _, _ = instance_match(g, p, 0.7)
        ok("...and a stricter threshold drops the weaker match", m2 == 1)

        fl = fdp.folds(str(data), cfg)
        ok("folds: finetune_depth's, one per training town then all",
           fl == ["holdout_Town01", "holdout_Town03", "holdout_Town04", "all"], fl)
        tr, sc, towns, held, ds = fdp.fold_split(str(data), cfg, "holdout_Town01")
        from transformers import AutoImageProcessor
        views = SegViews(ds, tr[:1], AutoImageProcessor.from_pretrained(str(base)), lut, things,
                         train=False)
        img, tags, inst_ = views.load(0)
        item = views[0]
        ok("a view: the image, its tags and instance ids on the RGB grid; the processor's "
           "targets hold the two pedestrians apart",
           img.shape == (64, 64, 3) and set(np.unique(inst_)) >= {501, 502, 503}
           and int((item[3] == lut[12]).sum()) == 2 and int((item[3] == lut[14]).sum()) == 1,
           item[3].tolist())

        kw = dict(cfg=cfg, base_model=str(base), steps=40, batch_size=4, lr=1e-3, warmup=5,
                  head_lr_mult=1.0, workers=0, eval_n=3, device="cpu", log_every=20)
        rec = train(str(data), str(out), "holdout_Town01", **kw)
        fd = out / "holdout_Town01"
        ok("training lowers the loss", rec["loss_last"] < rec["loss_first"],
           f"{rec['loss_first']:.3f} -> {rec['loss_last']:.3f}")
        ok("the fold folder: weights, config, processor and finetune.json; nothing left over",
           all((fd / n).exists() for n in ("model.safetensors", "config.json",
                                            "preprocessor_config.json", RECORD))
           and not [q for q in out.iterdir() if q.name.startswith(".")])
        r = json.loads((fd / RECORD).read_text())
        sf = r["score"]["finetuned"]
        ok("finetune.json: held-out town, training towns, weights hash, scored through "
           "SceneParser on the held-out frames",
           r["holdout_town"] == "Town01" and r["train_towns"] == ["Town03", "Town04"]
           and r["weights_sha256"] == fdp._sha256(fd / "model.safetensors")
           and r["score"]["frames"] == "Town01 (held out)" and sf["n_frames"] == 3
           and sf["person_instances"] == 6, sf)
        train(str(data), str(out), "all", **kw)
        pick = lambda town: Path(pc.crossfit_seg_model(str(out), town)).name
        ok("pipeline: a Town01 frame gets holdout_Town01, a val frame all",
           pick("Town01") == "holdout_Town01" and pick("Town02") == "all")
        try:
            pick("Town03")
            ok("pipeline: a training town without its fold is refused (no in-sample labels)", False)
        except ValueError as e:
            ok("pipeline: a training town without its fold is refused (no in-sample labels)",
               "finetune_seg.py" in str(e), str(e)[:80])
        pcfg = pc.Config()
        pcfg.device, pcfg.seg_crossfit_dir = "cpu", str(out)
        ok("pipeline: seg_model_for picks the fold that never saw the frame's town",
           Path(pc.seg_model_for(pcfg, sc[0].name)).name == "holdout_Town01"
           and Path(pc.seg_model_for(pcfg, "Town02_000001")).name == "all")
        tag = pc.geometry_tag(pcfg)
        ok("pipeline: the estimator cache is keyed by the segmenter folds' weights",
           tag.get("seg_crossfit", {}).get("folds", {}).get("all") == json.loads(
               (out / "all" / RECORD).read_text())["weights_sha256"][:12], tag.get("seg_crossfit"))
        sp = pc.SceneParser(pcfg)
        lab, ins = sp.segment(img, str(fd))
        ok("pipeline: SceneParser.segment loads a fold and returns simple labels and "
           "instances on the image grid", lab.shape == (64, 64) and ins.shape == (64, 64)
           and sp._seg_model is None and str(fd) in sp._seg_models)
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
    t.add_argument("--output_dir", required=True, help="the cross-fit folder (Config.seg_crossfit_dir)")
    g = t.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", help="holdout_<Town> or all")
    g.add_argument("--fold_index", type=int, help="index into `folds` (a SLURM array task id)")
    t.add_argument("--base_model", default=None, help="default: Config.seg_model_id")
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--batch_size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-5, help="the backbone's learning rate")
    t.add_argument("--head_lr_mult", type=float, default=10.0)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--eval_n", type=int, default=200, help="frames scored at the end")
    t.add_argument("--seed", type=int, default=0)
    sub.add_parser("selftest", help="a tiny model on synthetic data, CPU, about a minute")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    cfg = _carla().Config()
    if a.mode == "folds":
        for k, name in enumerate(fdp.folds(a.data_dir, cfg)):
            print(k, name)
        return 0
    fold = a.fold
    if fold is None:
        fl = fdp.folds(a.data_dir, cfg)
        if not 0 <= a.fold_index < len(fl):
            raise SystemExit(f"--fold_index {a.fold_index}: this data has {len(fl)} folds {fl}")
        fold = fl[a.fold_index]
    train(a.data_dir, a.output_dir, fold, cfg=cfg, base_model=a.base_model, steps=a.steps,
          batch_size=a.batch_size, lr=a.lr, head_lr_mult=a.head_lr_mult, workers=a.workers,
          eval_n=a.eval_n, seed=a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
