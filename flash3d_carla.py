"""
FLASH3D ON CARLA (2026-11-19; new_weekly_plan.txt NEXT 2): the trained
baseline. Flash3D (Szymanowicz et al.; github.com/eldar/flash3d, code with no
stated licence: run for the comparison, never redistributed) fine-tuned on
carla_data_v4's training towns from its RealEstate10K checkpoint, then scored
by this project's evaluation like any other backend.

Flash3D runs in its OWN environment (torch 2.2.2, CUDA 11.8, a Gaussian
rasterizer compiled from git); this project's modules never load there. The
two meet in a manifest (JSON):

  manifest   [this project's environment] every pair of a split -- the town
             split, quarantine and legacy fixes of CARLADataset -- with the
             photo's intrinsics and the target camera's pose, from CameraMove.
  train      [Flash3D's environment] Flash3D's own train.py, with a "carla"
             dataset that reads the manifest and each pair's two photos.
             Its configs are written into <out>/hydra_configs and found
             through hydra.searchpath; nothing in Flash3D's folder changes.
             Flash3D's own configs folder goes to Hydra by absolute path
             (imported, train.py's relative one reads as a package).
             Its evaluate gains the "carla" case (it knows only re10k, nyuv2
             and kitti, and validates at step 0), the model is saved after
             the last epoch too (Flash3D saves only every save_frequency
             steps), and the losses and val scores go to stdout. Neptune
             logging is off here (train.logging=false by default): the
             account file Flash3D's logger imports, misc/neptune_token.py,
             is not in its repository, so empty values stand in for it.
             A second submission into the same <out> starts from the newest
             checkpoint there (weights and optimiser, Flash3D's rule) but
             counts epochs and steps from 0 again: it trains --epochs more.
  export     [Flash3D's environment] a checkpoint's target view of every
             sample an export_band manifest lists (pipeline2_provenance.py),
             rendered at the training size, resized to the evaluation's frame
             and cut to the manifest's band: <out>/<sample>.png, which
             eval_all --external_dir scores like ViewCrafter's images, plus
             <out>/export.json (checkpoint, size, subset). The model is built
             from the training run's saved config (<run>/.hydra/config.yaml);
             the weights are any checkpoint of that model, RE10K's included.
             A folder holds one checkpoint's views; a rerun renders only the
             missing ones.
  export_pairs  [Flash3D's environment] the same for real_stereo's pairs with
             true poses (nuscenes_pairs.py's: calib.json "moves" and
             "intrinsics"): each left photo at the focal length Flash3D trained
             with (pair_input_hw; nuScenes' front camera -> 192 x 352), the
             pair's move, the target camera rendered at that size as
             <out>/<stem>.png. pipeline2_provenance.py real_stereo
             --external_dirs puts it on the canvas as it puts the target photo
             and scores it beside the models. export.json carries the pairs'
             tag (moves and intrinsics hashed); real_stereo refuses a folder
             made for other pairs.
  export_depth  [Flash3D's environment] (2026-11-25) UniDepth's metric depth
             of each pair's left photo, at its own size with its true K, as
             <out>/<stem>.npz: pipeline2_provenance.py real_stereo --depth_dir
             lifts the photos with it instead of Depth Anything. With
             --manifest instead of --pairs_dir, a CARLA manifest's source
             photos (--splits), named by sample, for estimated geometry's
             --depth_dir (eval_all, prov_decoder.py prepare).
  selftest   [this project's environment] the poses against CameraMove, and
             against the photos themselves: the source photo warped into the
             target view with the simulator's depth must match it.

    python flash3d_carla.py manifest --data_dir carla_data_v4 --out flash3d_carla/manifest.json
    python flash3d_carla.py train --flash3d <Flash3D folder> --manifest M --data_dir D --out RUN \
        --init <model_re10k_v2.pth> --unidepth_repo <UniDepth clone> [--size 384] [--batch 8] \
        [--epochs 15] [--workers 8] [hydra overrides ...]
    python flash3d_carla.py export --flash3d <Flash3D folder> --run RUN --checkpoint <.pth> \
        --manifest M --band_manifest <export_band's manifest.json> --data_dir D --out DIR \
        --unidepth_repo <UniDepth clone> [--size <the run's>] [--batch 8] [--workers 4]
    python flash3d_carla.py export_pairs --flash3d <Flash3D folder> --run RUN --checkpoint <.pth> \
        --pairs_dir <real_stereo's pairs> --out DIR --unidepth_repo <UniDepth clone> \
        [--manifest <the run's>] [--batch 8] [--workers 4]
    python flash3d_carla.py export_depth (--pairs_dir <real_stereo's pairs> | --manifest M \
        [--splits val train]) --out DIR --unidepth_repo <UniDepth clone> [--run RUN]
    python flash3d_carla.py selftest [--data_dir carla_data_v4]

CONVENTIONS. Flash3D's camera frame is this project's (x right, y down, z
forward; X = (u - cx) Z / fx). Frame 0 is the source photo and frame 1 the
target. T_c2w[0] = I and T_c2w[1] = [[R^T, t], [0, 1]] for CameraMove's R and
t, so Flash3D's cam_T_cam(0 -> 1) = inv(T_c2w[1]) @ T_c2w[0] maps a
source-frame point p to R (p - t): CameraMove.to_target. The poses are
metric and so is UniDepth's depth, so dataset.scale_pose_by_depth is off.
The intrinsics are the photo's (camera.json), scaled to the training size;
with one scale Flash3D reads them as ("K_src", 0), ("K_tgt", 0) and, for a
dataset name outside its own list, ("K_tgt", frame) -- all the same matrix.
The model settings are layered_re10k's (the checkpoint's), with one novel
frame. UniDepth: Flash3D fetches it through torch.hub with force_reload on
every run; --unidepth_repo points that call at a local clone instead.

The fresh town (Town15) is blind: no manifest or export of it outside the
declared final evaluation, whose job sets SCENELIFT_FRESH_DECLARED to the
declaration's date (declared 2026-12-01; pipeline2_provenance.sbatch's
FRESH-TOWN PLAN).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MANIFEST_FORMAT = 1
NOVEL = 1                                  # the target view's frame id
UNIDEPTH_HUB = "lpiccinelli-eth/unidepth"  # Flash3D's torch.hub repo, lower case


# ─────────────────────────────────────────────────────────────────────────────
#  POSES AND INTRINSICS
# ─────────────────────────────────────────────────────────────────────────────
def intrinsics_matrix(intr: dict) -> np.ndarray:
    """camera.json["intrinsics"] -> 3x3, pixels of the stored photo."""
    return np.array([[float(intr["fx"]), 0.0, float(intr["cx"])],
                     [0.0, float(intr["fy"]), float(intr["cy"])],
                     [0.0, 0.0, 1.0]], np.float64)


def pose_c2w(R, t) -> np.ndarray:
    """Flash3D's T_c2w of the TARGET camera, the source camera being the
    world: target-frame points to source-frame points. CameraMove.to_target
    is p_t = R (p - t), so p = R^T p_t + t."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, np.float64).T
    T[:3, 3] = np.asarray(t, np.float64).reshape(3)
    return T


def cam_T_cam(T_c2w_1, T_c2w_0=None) -> np.ndarray:
    """Flash3D's cam_T_cam(0 -> 1) = inv(T_c2w[1]) @ T_c2w[0]
    (models/model.py, process_gt_poses)."""
    T0 = np.eye(4) if T_c2w_0 is None else np.asarray(T_c2w_0, np.float64)
    return np.linalg.inv(np.asarray(T_c2w_1, np.float64)) @ T0


def scaled_K(K, native_hw: Sequence[int], hw: Sequence[int]) -> np.ndarray:
    """K of the stored photo (native_hw) for the photo resized to hw."""
    K = np.array(K, np.float64)
    K[0] *= float(hw[1]) / float(native_hw[1])
    K[1] *= float(hw[0]) / float(native_hw[0])
    return K


def manifest_row(sample_dir: Path, pc) -> dict:
    """One pair: its name, the photo's K and the target camera's T_c2w."""
    cam = json.loads((Path(sample_dir) / "camera.json").read_text())
    move = pc.CameraMove.from_camera_json(cam)
    return {"sample": Path(sample_dir).name,
            "K": intrinsics_matrix(cam["intrinsics"]).round(6).tolist(),
            "T_c2w_1": pose_c2w(move.rotation(), move.translation()).round(8).tolist(),
            "move_type": move.move_type, "angle_deg": round(float(move.angle_deg()), 3)}


FRESH_ENV = "SCENELIFT_FRESH_DECLARED"        # pipeline2_provenance.FRESH_ENV


def fresh_declared() -> str:
    """The declaration's date when the declared final evaluation runs, else ""."""
    return os.environ.get(FRESH_ENV, "").strip()


def make_manifest(data_dir: str, out: str, splits: Sequence[str] = ("train", "val")) -> dict:
    """[this project's environment] The manifest Flash3D's loader reads."""
    if "fresh" in splits and not fresh_declared():
        raise SystemExit("the fresh town is blind: no manifest of it outside the declared "
                         f"final evaluation (its job sets {FRESH_ENV})")
    sys.path.insert(0, str(HERE))
    import pipeline2_carla_v2 as pc
    cfg = pc.Config()
    res = {"format": MANIFEST_FORMAT, "data_dir": str(Path(data_dir).resolve()),
           "image_hw": [int(cfg.image_h), int(cfg.image_w)], "fov_deg": float(cfg.fov_deg),
           "convention": "camera frame x right, y down, z forward; T_c2w[0] = I; T_c2w[1] "
                         "maps target-camera points to source-camera points",
           "splits": {}}
    if "fresh" in splits:
        res["fresh_declared"] = fresh_declared()
    for split in splits:
        ds = pc.CARLADataset(data_dir, cfg, split=split, lean=True)
        res["splits"][split] = [manifest_row(d, pc) for d in ds.samples]
        print(f"[flash3d_carla] {split}: {len(res['splits'][split])} pairs", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res))
    print(f"[flash3d_carla] wrote {out}")
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  THE DATASET FLASH3D TRAINS ON
# ─────────────────────────────────────────────────────────────────────────────
class CarlaFlash3D(torch.utils.data.Dataset):
    """Flash3D's dataset interface (its KITTIDataset's keys) over a manifest:
    frame 0 the source photo, frame 1 the target, one scale, no padding.

      ("color", f, 0), ("color_aug", f, 0)   (3, H, W) float in [0, 1]
      ("K_src", 0), ("K_tgt", 0), ("K_tgt", 1), ("inv_K_src", 0)   3x3
      ("T_c2w", 0) = I, ("T_c2w", 1)                               4x4 float32
      ("frame_id", 0)                        the sample's name
    `samples`: only these pairs of the split, in this order (export)."""

    def __init__(self, cfg, split: str = "train", samples: Optional[Sequence[str]] = None):
        d = cfg.dataset
        man = json.loads(Path(d.manifest).read_text())
        if man.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"{d.manifest}: manifest format {man.get('format')}, this "
                             f"loader reads {MANIFEST_FORMAT}")
        if split not in man["splits"]:
            raise ValueError(f"{d.manifest} has no '{split}' split (it has "
                             f"{sorted(man['splits'])})")
        if [int(s) for s in cfg.model.scales] != [0]:
            raise ValueError("flash3d_carla serves one scale: model.scales must be [0]")
        if [int(f) for f in cfg.model.gauss_novel_frames] != [NOVEL]:
            raise ValueError(f"flash3d_carla's pairs have one novel frame: "
                             f"model.gauss_novel_frames must be [{NOVEL}]")
        if int(d.pad_border_aug) != 0 or bool(d.scale_pose_by_depth):
            raise ValueError("flash3d_carla: dataset.pad_border_aug 0 and "
                             "dataset.scale_pose_by_depth false (metric poses)")
        rows = man["splits"][split]
        if samples is not None:
            by = {r["sample"]: r for r in rows}
            missing = [s for s in samples if s not in by]
            if missing:
                raise ValueError(f"{d.manifest}'s '{split}' split lacks {len(missing)} of the "
                                 f"pairs asked for, e.g. {missing[:3]}")
            rows = [by[s] for s in samples]
        self.rows: List[dict] = rows
        self.root = Path(d.data_path)
        self.hw = (int(d.height), int(d.width))
        self.native = tuple(int(x) for x in man["image_hw"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict:
        from PIL import Image
        r = self.rows[i]
        H, W = self.hw
        out = {}
        for f, name in ((0, "src_rgb.png"), (NOVEL, "tgt_rgb.png")):
            img = Image.open(self.root / r["sample"] / name).convert("RGB")
            if img.size != (W, H):
                img = img.resize((W, H), Image.LANCZOS)
            t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
            t = t.permute(2, 0, 1).contiguous()
            out[("color", f, 0)] = t
            out[("color_aug", f, 0)] = t
        K = scaled_K(r["K"], self.native, self.hw)
        Kt = torch.from_numpy(K.astype(np.float32))
        out[("K_src", 0)] = Kt
        out[("K_tgt", 0)] = Kt
        out[("K_tgt", NOVEL)] = Kt.clone()
        out[("inv_K_src", 0)] = torch.from_numpy(np.linalg.inv(K).astype(np.float32))
        out[("T_c2w", 0)] = torch.eye(4, dtype=torch.float32)
        out[("T_c2w", NOVEL)] = torch.tensor(r["T_c2w_1"], dtype=torch.float32)
        out[("frame_id", 0)] = r["sample"]
        return out


def carla_create_datasets(orig, collate):
    """Flash3D's datasets.util.create_datasets, with "carla" added; any other
    dataset name goes to the original."""
    def create_datasets(cfg, split="val"):
        if cfg.dataset.name != "carla":
            return orig(cfg, split=split)
        ds = CarlaFlash3D(cfg, split=split)
        shuffle = split == "train"
        loader = torch.utils.data.DataLoader(
            ds, cfg.data_loader.batch_size, shuffle=shuffle,
            num_workers=cfg.data_loader.num_workers, pin_memory=True,
            drop_last=shuffle, collate_fn=collate)
        return ds, loader
    return create_datasets


def carla_evaluate(orig):
    """Flash3D's evaluate.evaluate with "carla" added: every val batch rendered
    at frame 0 (the input, "src") and frame 1 (the target, "tgt"), scored by
    Flash3D's Evaluator, the means returned by name as its own are, and
    printed. Its own evaluate knows only re10k / nyuv2 / kitti: any other name
    stops the first validation (step 0) with an UnboundLocalError. Any other
    name goes to the original."""
    def evaluate(model, cfg, evaluator, dataloader, device=None, save_vis=False):
        if cfg.dataset.name != "carla":
            return orig(model, cfg, evaluator, dataloader, device=device, save_vis=save_vis)
        (model.ema_model if type(model).__name__ == "EMA" else model).set_eval()
        names = {0: "src", NOVEL: "tgt"}
        sums = {f: {} for f in names}
        n = 0
        for inputs in dataloader:
            with torch.no_grad():
                if device is not None:
                    for k, v in inputs.items():
                        if isinstance(v, torch.Tensor):
                            inputs[k] = v.to(device)
                inputs["target_frame_ids"] = [NOVEL]
                outputs = model(inputs)
                for f in names:
                    for m, v in evaluator(outputs[("color_gauss", f, 0)],
                                          inputs[("color", f, 0)]).items():
                        sums[f][m] = sums[f].get(m, 0.0) + float(v)
            n += 1
        if not n:
            raise SystemExit("flash3d_carla: the val split gave no batch")
        out = {names[f]: {m: s / n for m, s in sums[f].items()} for f in names}
        print("[flash3d_carla] val  " + "  ".join(
            f"{name}: " + " ".join(f"{m} {v:.4f}" for m, v in sorted(sc.items()))
            for name, sc in out.items()), flush=True)
        return out
    return evaluate


def stdout_scalars(orig):
    """With train.logging=false (no Neptune account) Flash3D records nothing:
    print the losses every run.log_frequency steps, then make its own call."""
    def log_scalars(self, mode, outputs, losses, lr):
        if self.logger is None and self.step % self.cfg.run.log_frequency == 0:
            t0 = getattr(self, "start_time", None)          # set by Flash3D's main()
            took = f" {(time.time() - t0) / 60:.1f} min" if t0 else ""
            print(f"[flash3d_carla] step {self.step}{took} lr {float(lr):.2e}  " + " ".join(
                f"{k.split('/', 1)[-1]} "
                f"{float(v.detach().mean()) if torch.is_tensor(v) else float(v):.4f}"
                for k, v in losses.items()), flush=True)
        return orig(self, mode, outputs, losses, lr)
    return log_scalars


def save_at_end(orig):
    """Flash3D saves every run.save_frequency steps and never at the end, so a
    run's last steps would be lost (15 epochs of 12,973 pairs at batch 8 end at
    step 24,315; the last save would be 20,000): save once more after the last
    epoch."""
    def run_epoch(fabric, trainer, ema, train_loader, val_loader, optimiser, lr_scheduler,
                  evaluator):
        orig(fabric, trainer, ema, train_loader, val_loader, optimiser, lr_scheduler, evaluator)
        if fabric.is_global_zero and trainer.epoch == trainer.cfg.optimiser.num_epochs - 1:
            trainer.model.save_model(optimiser, trainer.step, ema)
            print(f"[flash3d_carla] saved the final model, step {trainer.step}", flush=True)
    return run_epoch


# ─────────────────────────────────────────────────────────────────────────────
#  THE LAUNCHER
# ─────────────────────────────────────────────────────────────────────────────
DATASET_YAML = """name: carla
data_path: "{data_path}"
manifest: "{manifest}"
height: {size}
width: {size}
znear: 0.01
zfar: 100.0
pad_border_aug: 0
scale_pose_by_depth: false
color_aug: false
crop_border: false
"""

# layered_re10k's model settings (the checkpoint's), one novel frame
EXPERIMENT_YAML = """# @package _global_
config:
  exp_name: flash3d_carla

defaults:
  - override /dataset: carla
  - override /model: gaussian
  - override /loss: [regularization, reconstruction]

data_loader:
  batch_size: {batch}
  num_workers: {workers}

optimiser:
  num_epochs: {epochs}
  scheduler_lambda_step_size: 500000

train:
  logging: false
  use_gt_poses: true
  load_weights_folder: {init}

model:
  name: unidepth
  gauss_novel_frames: [{novel}]
  renderer_w_pose: true
  scale_with_depth: false
  opacity_scale: 1.0
  depth_scale: 0.1
  xyz_scale: 0.2
  max_depth: 20
  depth_cond: true
"""


def write_configs(cfgdir: Path, data_path: str, manifest: str, size: int, batch: int,
                  workers: int, epochs: int, init: str = None) -> None:
    """<cfgdir>/dataset/carla.yaml and <cfgdir>/experiment/layered_carla.yaml."""
    if size % 32:
        raise SystemExit(f"--size {size}: Flash3D's encoder wants a multiple of 32")
    (cfgdir / "dataset").mkdir(parents=True, exist_ok=True)
    (cfgdir / "experiment").mkdir(parents=True, exist_ok=True)
    (cfgdir / "dataset" / "carla.yaml").write_text(DATASET_YAML.format(
        data_path=Path(data_path).resolve().as_posix(),
        manifest=Path(manifest).resolve().as_posix(), size=int(size)))
    (cfgdir / "experiment" / "layered_carla.yaml").write_text(EXPERIMENT_YAML.format(
        batch=int(batch), workers=int(workers), epochs=int(epochs), novel=NOVEL,
        init=f'"{Path(init).resolve().as_posix()}"' if init else "null"))


def pin_unidepth(local_repo: str) -> None:
    """Flash3D builds UniDepth with torch.hub.load("lpiccinelli-eth/UniDepth",
    ..., trust_repo=True, force_reload=True): a fresh download of that
    repository's main branch on every run. Point the call at a local clone
    instead (its weights still come from Hugging Face once, then the cache)."""
    local = str(Path(local_repo).resolve())
    if not (Path(local) / "hubconf.py").is_file():
        raise SystemExit(f"--unidepth_repo {local}: no hubconf.py (clone "
                         f"github.com/lpiccinelli-eth/UniDepth there)")
    orig = torch.hub.load

    def load(repo_or_dir, model, *args, **kw):
        if isinstance(repo_or_dir, str) and repo_or_dir.rstrip("/").lower() == UNIDEPTH_HUB:
            for k in ("force_reload", "trust_repo", "source", "skip_validation"):
                kw.pop(k, None)
            return orig(local, model, *args, source="local", **kw)
        return orig(repo_or_dir, model, *args, **kw)
    torch.hub.load = load


def stub_neptune_token(repo: Path) -> None:
    """Flash3D's misc/logger.py starts with `from misc.neptune_token import
    NEPTUNE_API_TOKEN, USER_NAME, PROJECT_NAME`: the authors' Neptune account
    file, which their repository does not ship, and train.py imports the
    logger whether or not it logs. Without that file, empty values stand in
    for it; a Neptune run (train.logging=true) needs a real one."""
    if (repo / "misc" / "neptune_token.py").is_file() or "misc.neptune_token" in sys.modules:
        return
    import importlib.machinery
    import types
    stub = types.ModuleType("misc.neptune_token")
    stub.__spec__ = importlib.machinery.ModuleSpec("misc.neptune_token", None)
    stub.NEPTUNE_API_TOKEN, stub.USER_NAME, stub.PROJECT_NAME = None, "", ""
    sys.modules["misc.neptune_token"] = stub


def hydra_argv(repo: Path, cfgdir: Path, run: Path, overrides: Sequence[str]) -> List[str]:
    """Flash3D's command line, as Hydra reads it. train.py is imported here,
    not run as __main__, so Hydra would take its @hydra.main(config_path=
    "configs") for a Python package (pkg://configs: "Primary config module
    'configs' not found"). An absolute --config-path comes before that rule."""
    return [str(repo / "train.py"), f"--config-path={(repo / 'configs').as_posix()}",
            "+experiment=layered_carla", f"hydra.searchpath=[file://{cfgdir.as_posix()}]",
            f"hydra.run.dir={run.as_posix()}"] + list(overrides or [])


def flash3d_imports(repo: Path, unidepth_repo: Optional[str] = None):
    """Flash3D's folder first on sys.path, UniDepth pinned to a local clone, the
    Neptune file stubbed. Returns Flash3D's datasets.util, checked to be its own."""
    sys.path.insert(0, str(repo))
    if unidepth_repo:
        pin_unidepth(unidepth_repo)
    stub_neptune_token(repo)
    import datasets.util as du                     # Flash3D's (a namespace package)
    if Path(du.__file__).resolve().parent != repo / "datasets":
        raise SystemExit(f"'datasets.util' resolved to {du.__file__}, not Flash3D's: another "
                         f"package named 'datasets' (Hugging Face's?) is installed in this "
                         f"environment; uninstall it there")
    return du


def train(a) -> None:
    """[Flash3D's environment] Flash3D's train.py on CARLA."""
    repo = Path(a.flash3d).resolve()
    if not all((repo / f).is_file() for f in ("train.py", "datasets/util.py", "configs/config.yaml")):
        raise SystemExit(f"--flash3d {repo}: not a Flash3D folder (train.py, datasets/util.py, "
                         f"configs/config.yaml)")
    run = Path(a.out).resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfgdir = run / "hydra_configs"
    write_configs(cfgdir, a.data_dir, a.manifest, a.size, a.batch, a.workers, a.epochs, a.init)
    du = flash3d_imports(repo, a.unidepth_repo)
    import train as f3d
    import evaluate as f3d_eval
    import trainer as f3d_trainer
    wrapped = carla_create_datasets(du.create_datasets, du.custom_collate)
    du.create_datasets = wrapped
    f3d.create_datasets = wrapped
    ev = carla_evaluate(f3d_eval.evaluate)          # trainer.py imported it by name
    f3d_eval.evaluate = ev
    f3d_trainer.evaluate = ev
    f3d_trainer.Trainer.log_scalars = stdout_scalars(f3d_trainer.Trainer.log_scalars)
    f3d.run_epoch = save_at_end(f3d.run_epoch)       # main() looks it up at call time
    sys.argv = hydra_argv(repo, cfgdir, run, a.overrides)
    print(f"[flash3d_carla] {' '.join(sys.argv[1:])}", flush=True)
    f3d.main()


# ─────────────────────────────────────────────────────────────────────────────
#  EXPORT: Flash3D's views, scored by this project's evaluation
# ─────────────────────────────────────────────────────────────────────────────
EXPORT_FORMAT = 1
EXPORT_KEYS = ("checkpoint", "checkpoint_bytes", "size", "split", "subset", "band", "frame_hw")


def subset_tag(samples: Sequence[str]) -> str:
    """pipeline2_provenance._subset_tag, which does not load in Flash3D's
    environment: the sorted names' SHA-1, first 12 hex digits."""
    import hashlib
    return hashlib.sha1("\n".join(sorted(samples)).encode()).hexdigest()[:12]


def read_band_manifest(path: str) -> dict:
    """An export_band manifest, checked as pipeline2_provenance.load_band_manifest
    checks it, plus its band inside its frame."""
    m = json.loads(Path(path).read_text())
    for k in ("samples", "band", "subset", "frame_hw", "split"):
        if k not in m:
            raise SystemExit(f"{path} is not an export_band manifest (no '{k}')")
    if subset_tag(m["samples"]) != m["subset"]:
        raise SystemExit(f"{path}: its sample list no longer matches its subset tag")
    y0, y1 = (int(v) for v in m["band"])
    if not 0 <= y0 < y1 <= int(m["frame_hw"][0]):
        raise SystemExit(f"{path}: band {m['band']} is outside a {m['frame_hw'][0]}-row frame")
    return m


def export_rows(man: dict, band_man: dict) -> Tuple[str, List[dict]]:
    """The band manifest's split, and the manifest's rows of its samples in its order."""
    split = str(band_man["split"])
    if split == "fresh" and not fresh_declared():
        raise SystemExit("the fresh town is blind: no export of it outside the declared "
                         f"final evaluation (its job sets {FRESH_ENV})")
    if split not in man["splits"]:
        raise SystemExit(f"the band manifest is of the '{split}' split and the manifest has "
                         f"{sorted(man['splits'])}: flash3d_carla.py manifest --splits {split}")
    if [int(v) for v in man["image_hw"]] != [int(v) for v in band_man["frame_hw"]]:
        raise SystemExit(f"the band manifest's frames are {band_man['frame_hw']}, the "
                         f"manifest's photos {man['image_hw']}")
    by = {r["sample"]: r for r in man["splits"][split]}
    missing = [s for s in band_man["samples"] if s not in by]
    if missing:
        raise SystemExit(f"{len(missing)} of the band manifest's {len(band_man['samples'])} "
                         f"samples are not in the manifest's '{split}' split, e.g. {missing[:3]}")
    return split, [by[s] for s in band_man["samples"]]


def band_view(img: np.ndarray, frame_hw: Sequence[int], band: Sequence[int]) -> np.ndarray:
    """A render (h, w, 3) uint8 at Flash3D's size -> the evaluation's frame
    (Lanczos, the filter that brought the photo down) -> the band's rows: the
    (y1 - y0, W) image eval_all --external_dir reads without resizing."""
    from PIL import Image
    H, W = int(frame_hw[0]), int(frame_hw[1])
    if img.shape[:2] != (H, W):
        img = np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((W, H), Image.LANCZOS))
    return np.ascontiguousarray(img[int(band[0]):int(band[1])])


def pad_batch(inputs: dict, batch_size: int) -> int:
    """A short (last) batch made batch_size long by repeating its last item, in
    place: Flash3D's BackprojectDepth is built for exactly
    cfg.data_loader.batch_size and fails on any other count. Returns the real
    count; the copies' renders are dropped."""
    n = len(inputs[("frame_id", 0)])
    if n >= batch_size:
        return n
    for k, v in list(inputs.items()):
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
            inputs[k] = torch.cat([v, v[-1:].expand(batch_size - n, *v.shape[1:])], 0)
        elif isinstance(v, list) and len(v) == n:
            inputs[k] = v + [v[-1]] * (batch_size - n)
    return n


def render_export(model, loader, out: Path, frame_hw: Optional[Sequence[int]],
                  band: Optional[Sequence[int]], device=None, batch_size: Optional[int] = None,
                  post=None) -> int:
    """Each batch's frame-1 render, clamped to [0, 1], through band_view (or
    `post`) to <out>/<name>.png (written whole, then renamed). With batch_size,
    a short batch is padded to it first (pad_batch). Returns how many."""
    from PIL import Image
    model.set_eval()
    n = 0
    for inputs in loader:
        real = pad_batch(inputs, batch_size) if batch_size else len(inputs[("frame_id", 0)])
        with torch.no_grad():
            if device is not None:
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor):
                        inputs[k] = v.to(device)
            inputs["target_frame_ids"] = [NOVEL]
            pred = model(inputs)[("color_gauss", NOVEL, 0)]
        imgs = (pred.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        names = list(inputs[("frame_id", 0)])[:real]
        for name, img in zip(names, imgs.permute(0, 2, 3, 1).cpu().numpy()[:real]):
            tmp = out / f"{name}.png.partial"
            view = post(img) if post is not None else band_view(img, frame_hw, band)
            Image.fromarray(view).save(tmp, format="PNG")
            os.replace(tmp, out / f"{name}.png")
            n += 1
    return n


def guard_export(out: Path, meta: dict, keys: Sequence[str] = EXPORT_KEYS) -> None:
    """One folder holds one checkpoint's views of one subset at one size."""
    old = out / "export.json"
    if old.is_file():
        prev = json.loads(old.read_text())
        for k in keys:
            if prev.get(k) != meta[k]:
                raise SystemExit(f"{old} was written with {k}={prev.get(k)!r}, this run has "
                                 f"{meta[k]!r}: export into a new folder")
    elif any(out.glob("*.png")):
        raise SystemExit(f"{out} holds images but no export.json: export into a new folder")
    old.write_text(json.dumps(meta, indent=2))


def export(a) -> None:
    """[Flash3D's environment] A checkpoint's views of a band manifest's samples."""
    repo = Path(a.flash3d).resolve()
    if not all((repo / f).is_file() for f in ("models/model.py", "datasets/util.py")):
        raise SystemExit(f"--flash3d {repo}: not a Flash3D folder (models/model.py, "
                         f"datasets/util.py)")
    run_cfg = Path(a.run).resolve() / ".hydra" / "config.yaml"
    if not run_cfg.is_file():
        raise SystemExit(f"--run {a.run}: no .hydra/config.yaml (the training run's folder; "
                         f"its saved config builds the model)")
    ckpt = Path(a.checkpoint).resolve()
    if not ckpt.is_file():
        raise SystemExit(f"--checkpoint {ckpt}: no such file")
    if not torch.cuda.is_available():
        raise SystemExit("export needs a GPU: Flash3D's rasterizer runs on CUDA only")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(run_cfg)
    if cfg.dataset.name != "carla":
        raise SystemExit(f"{run_cfg} is not a flash3d_carla run (dataset '{cfg.dataset.name}')")
    size = int(a.size or cfg.dataset.height)
    if size % 32:
        raise SystemExit(f"--size {size}: Flash3D's encoder wants a multiple of 32")
    bm = read_band_manifest(a.band_manifest)
    man = json.loads(Path(a.manifest).read_text())
    if man.get("format") != MANIFEST_FORMAT:
        raise SystemExit(f"{a.manifest}: manifest format {man.get('format')}, this reads "
                         f"{MANIFEST_FORMAT}")
    split, rows = export_rows(man, bm)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"format": EXPORT_FORMAT, "checkpoint": str(ckpt),
            "checkpoint_bytes": ckpt.stat().st_size, "size": size, "split": split,
            "subset": bm["subset"], "band": [int(v) for v in bm["band"]],
            "frame_hw": [int(v) for v in bm["frame_hw"]], "n": len(rows),
            "band_manifest": str(Path(a.band_manifest).resolve()), "run_config": str(run_cfg),
            "flash3d": str(repo),
            "unidepth_repo": str(Path(a.unidepth_repo).resolve()) if a.unidepth_repo else None}
    guard_export(out, meta)
    todo = [r["sample"] for r in rows if not (out / f"{r['sample']}.png").is_file()]
    print(f"[flash3d_carla] export: {len(rows) - len(todo)} of {len(rows)} {split} views already "
          f"in {out}; rendering {len(todo)} at {size}x{size} from {ckpt.name}", flush=True)
    if todo:
        du = flash3d_imports(repo, a.unidepth_repo)
        from models.model import GaussianPredictor
        torch.set_float32_matmul_precision("high")           # as Flash3D's train.py
        cfg.dataset.manifest = Path(a.manifest).resolve().as_posix()
        cfg.dataset.data_path = Path(a.data_dir).resolve().as_posix()
        cfg.dataset.height = cfg.dataset.width = size
        cfg.data_loader.batch_size = int(a.batch)   # BackprojectDepth's size; see pad_batch
        loader = torch.utils.data.DataLoader(
            CarlaFlash3D(cfg, split=split, samples=todo), int(a.batch), shuffle=False,
            num_workers=int(a.workers), pin_memory=True, collate_fn=du.custom_collate)
        model = GaussianPredictor(cfg)
        model.to(torch.device("cuda:0"))
        model.load_model(str(ckpt))           # Flash3D's loader, as its evaluate.py uses it
        t0 = time.time()
        n = render_export(model, loader, out, meta["frame_hw"], meta["band"],
                          torch.device("cuda:0"), batch_size=int(a.batch))
        print(f"[flash3d_carla] export: {n} views in {(time.time() - t0) / 60:.1f} min", flush=True)
    meta["n_written"] = sum((out / f"{r['sample']}.png").is_file() for r in rows)
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    print(f"[flash3d_carla] export: {meta['n_written']}/{len(rows)} views, band rows "
          f"{meta['band'][0]}-{meta['band'][1]} of {meta['frame_hw'][0]}x{meta['frame_hw'][1]}, "
          f"in {out}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
#  REAL PAIRS (2026-11-21): Flash3D's views of real_stereo's pairs with true poses
# ─────────────────────────────────────────────────────────────────────────────
PAIRS_FORMAT = 1
PAIRS_KEYS = ("kind", "checkpoint", "checkpoint_bytes", "input_hw", "native_hw", "pairs_tag")
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png")


def pairs_tag(calib: dict) -> str:
    """The pairs' moves and intrinsics as one tag (the SHA-1 of their sorted
    JSON, first 12 hex digits). real_stereo computes the same tag
    (pipeline2_provenance._pairs_tag; the selftest checks they agree) and
    refuses views exported for other pairs."""
    import hashlib
    key = {"moves": calib.get("moves") or {}, "intrinsics": calib.get("intrinsics") or {}}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def move_pose(m: dict) -> Tuple[np.ndarray, np.ndarray]:
    """CameraMove.rotation() and .translation() of a calib.json move record, in
    float64 (pipeline2_carla_v2 does not load in Flash3D's environment; the
    selftest checks these against CameraMove): R = Rx(pitch_down) Ry(yaw_right),
    a source-frame point p going to R (p - t)."""
    p = math.radians(float(m["pitch_down_deg"]))
    y = math.radians(float(m["yaw_right_deg"]))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)],
                   [0.0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0.0, -math.sin(y)], [0.0, 1.0, 0.0],
                   [math.sin(y), 0.0, math.cos(y)]])
    return Rx @ Ry, np.array([float(m.get(k, 0.0)) for k in ("tx", "ty", "tz")])


def photo_K(K, native_hw: Sequence[int], hw: Sequence[int]) -> np.ndarray:
    """A photo's K (OpenCV's: pixel i's centre at i, as nuScenes gives it) for
    the photo resized to hw, in Flash3D's convention: its principal point
    counts from the image's border (K_to_NDC_pp) and its rays go through pixel
    centres at i + 0.5 (shift_rays_half_pixel: forward), so the centre-aligned
    resize scales (c + 0.5). (CARLA's K is already that: cx = W / 2.)"""
    K = np.array(K, np.float64)
    sy, sx = float(hw[0]) / float(native_hw[0]), float(hw[1]) / float(native_hw[1])
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx
    K[1, 2] = (K[1, 2] + 0.5) * sy
    return K


def train_focal(man: dict, size: int) -> float:
    """The focal length Flash3D trained with: its manifest's photos' fx at the
    training size (one camera for every CARLA pair; the median otherwise)."""
    fx = [float(r["K"][0][0]) for rs in man["splits"].values() for r in rs]
    if not fx:
        raise SystemExit("the training manifest has no pairs: no focal length to match")
    return float(np.median(fx)) * float(size) / float(man["image_hw"][1])


def pair_input_hw(native_hw: Sequence[int], fx: float, focal: float) -> Tuple[int, int]:
    """Flash3D's input size for photos of native_hw at focal length fx: the
    photo at the focal length Flash3D trained with, so a pixel spans the angle
    it did in training (as CARLA's 512 frames went in at 384), each side
    rounded to a multiple of 32 (its encoder's stride), at least 32."""
    s = float(focal) / float(fx)
    return tuple(max(32, int(round(float(n) * s / 32.0)) * 32) for n in native_hw)


def pair_rows(pairs_dir: str) -> Tuple[dict, List[dict]]:
    """calib.json, and one row per pair: its stem, left photo, the photo's size
    and K, and the target camera's T_c2w (from the pair's move)."""
    from PIL import Image
    root = Path(pairs_dir)
    if not (root / "calib.json").is_file():
        raise SystemExit(f"--pairs_dir {root}: no calib.json")
    calib = json.loads((root / "calib.json").read_text())
    moves, intr = calib.get("moves") or {}, calib.get("intrinsics") or {}
    if not moves or set(moves) != set(intr):
        raise SystemExit(f"{root / 'calib.json'}: Flash3D needs every pair's move and intrinsics "
                         f"(nuscenes_pairs.py writes both); it has {len(moves)} moves and "
                         f"{len(intr)} intrinsics")
    lefts = {}
    for p in (root / "left").iterdir() if (root / "left").is_dir() else []:
        if p.suffix.lower() in PHOTO_SUFFIXES:
            lefts.setdefault(p.stem, []).append(p)
    rows = []
    for stem in sorted(moves):
        found = lefts.get(stem, [])
        if len(found) != 1:
            raise SystemExit(f"{root / 'left'}: {len(found)} photos named {stem}, want one")
        with Image.open(found[0]) as im:
            w, h = im.size
        R, t = move_pose(moves[stem])
        rows.append({"stem": stem, "left": str(found[0]), "native_hw": [int(h), int(w)],
                     "K": np.asarray(intr[stem], np.float64).tolist(),
                     "T_c2w_1": pose_c2w(R, t).tolist()})
    return calib, rows


class PairsFlash3D(torch.utils.data.Dataset):
    """CarlaFlash3D's keys for real pairs: frame 0 the left photo resized to hw
    (Lanczos), its K in Flash3D's convention (photo_K), frame 1's pose the
    pair's move, the target rendered with the same K. No target photo goes in."""

    def __init__(self, rows: Sequence[dict], hw: Sequence[int]):
        self.rows, self.hw = list(rows), (int(hw[0]), int(hw[1]))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict:
        from PIL import Image
        r = self.rows[i]
        H, W = self.hw
        img = Image.open(r["left"]).convert("RGB")
        if [img.size[1], img.size[0]] != [int(v) for v in r["native_hw"]]:
            raise ValueError(f"{r['left']} is {img.size[1]}x{img.size[0]}, its row says "
                             f"{r['native_hw']}")
        img = img.resize((W, H), Image.LANCZOS)
        t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        t = t.contiguous()
        K = photo_K(r["K"], r["native_hw"], self.hw)
        Kt = torch.from_numpy(K.astype(np.float32))
        return {("color", 0, 0): t, ("color_aug", 0, 0): t,
                ("K_src", 0): Kt, ("K_tgt", 0): Kt, ("K_tgt", NOVEL): Kt.clone(),
                ("inv_K_src", 0): torch.from_numpy(np.linalg.inv(K).astype(np.float32)),
                ("T_c2w", 0): torch.eye(4, dtype=torch.float32),
                ("T_c2w", NOVEL): torch.tensor(r["T_c2w_1"], dtype=torch.float32),
                ("frame_id", 0): r["stem"]}


def export_pairs(a) -> None:
    """[Flash3D's environment] A checkpoint's view of each pair's target camera:
    <out>/<stem>.png at Flash3D's input size, the target photo's own camera
    resized as the input photo was (real_stereo --external_dirs places it)."""
    repo = Path(a.flash3d).resolve()
    if not all((repo / f).is_file() for f in ("models/model.py", "datasets/util.py")):
        raise SystemExit(f"--flash3d {repo}: not a Flash3D folder (models/model.py, "
                         f"datasets/util.py)")
    run_cfg = Path(a.run).resolve() / ".hydra" / "config.yaml"
    if not run_cfg.is_file():
        raise SystemExit(f"--run {a.run}: no .hydra/config.yaml (the training run's folder; "
                         f"its saved config builds the model)")
    ckpt = Path(a.checkpoint).resolve()
    if not ckpt.is_file():
        raise SystemExit(f"--checkpoint {ckpt}: no such file")
    calib, rows = pair_rows(a.pairs_dir)
    if not torch.cuda.is_available():
        raise SystemExit("export_pairs needs a GPU: Flash3D's rasterizer runs on CUDA only")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(run_cfg)
    if cfg.dataset.name != "carla":
        raise SystemExit(f"{run_cfg} is not a flash3d_carla run (dataset '{cfg.dataset.name}')")
    size = int(cfg.dataset.height)
    natives = sorted({tuple(r["native_hw"]) for r in rows})
    if len(natives) != 1:
        raise SystemExit(f"the pairs' photos come in {len(natives)} sizes ({natives[:3]}); one "
                         f"export renders one input size")
    man_path = Path(a.manifest or cfg.dataset.manifest)
    if not man_path.is_file():
        raise SystemExit(f"{man_path}: no training manifest to take the training focal length "
                         f"from (--manifest)")
    focal = train_focal(json.loads(man_path.read_text()), size)
    fx = float(np.median([r["K"][0][0] for r in rows]))
    hw = pair_input_hw(natives[0], fx, focal)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"format": PAIRS_FORMAT, "kind": "pairs", "checkpoint": str(ckpt),
            "checkpoint_bytes": ckpt.stat().st_size, "input_hw": [int(v) for v in hw],
            "native_hw": [int(v) for v in natives[0]], "train_focal": round(focal, 4),
            "pairs_tag": pairs_tag(calib), "pairs_dir": str(Path(a.pairs_dir).resolve()),
            "n": len(rows), "run_config": str(run_cfg), "flash3d": str(repo),
            "unidepth_repo": str(Path(a.unidepth_repo).resolve()) if a.unidepth_repo else None}
    guard_export(out, meta, PAIRS_KEYS)
    todo = [r for r in rows if not (out / f"{r['stem']}.png").is_file()]
    print(f"[flash3d_carla] export_pairs: {len(rows) - len(todo)} of {len(rows)} views already in "
          f"{out}; rendering {len(todo)} at {hw[0]}x{hw[1]} (the photos' {natives[0][0]}x"
          f"{natives[0][1]} at the training focal {focal:.1f} px) from {ckpt.name}", flush=True)
    if todo:
        du = flash3d_imports(repo, a.unidepth_repo)
        from models.model import GaussianPredictor
        torch.set_float32_matmul_precision("high")
        cfg.dataset.height, cfg.dataset.width = int(hw[0]), int(hw[1])
        cfg.data_loader.batch_size = int(a.batch)
        loader = torch.utils.data.DataLoader(
            PairsFlash3D(todo, hw), int(a.batch), shuffle=False, num_workers=int(a.workers),
            pin_memory=True, collate_fn=du.custom_collate)
        model = GaussianPredictor(cfg)
        model.to(torch.device("cuda:0"))
        model.load_model(str(ckpt))
        t0 = time.time()
        n = render_export(model, loader, out, None, None, torch.device("cuda:0"),
                          batch_size=int(a.batch), post=np.ascontiguousarray)
        print(f"[flash3d_carla] export_pairs: {n} views in {(time.time() - t0) / 60:.1f} min",
              flush=True)
    meta["n_written"] = sum((out / f"{r['stem']}.png").is_file() for r in rows)
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    print(f"[flash3d_carla] export_pairs: {meta['n_written']}/{len(rows)} views at "
          f"{hw[0]}x{hw[1]} in {out}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
#  UNIDEPTH'S DEPTH OF THE PAIRS  [Flash3D's environment] (2026-11-25)
# ─────────────────────────────────────────────────────────────────────────────
# On nuScenes our coarse render is 2.7 dB behind Flash3D on the static region
# before any refiner runs, and the two share only the pose and K
# (new_weekly_plan.txt, 22 Nov). Flash3D lifts the photo with UniDepth; this
# project lifts it with Depth Anything V2 Small. export_depth writes UniDepth's
# depth of every left photo for pipeline2_provenance.py real_stereo
# --depth_dir, which lifts the photo with it instead (the segmenter still runs
# there).
DEPTH_FORMAT = 1
DEPTH_KEYS = ("kind", "model", "pairs_tag")


def subset_keep(stem: str, k: int) -> bool:
    """A fixed ~1/k of the photos, spread over the scenes: those whose name's
    md5 is 0 mod k. export_depth --subset and real_stereo --subset keep the
    same photos whatever else each list holds."""
    k = int(k or 0)
    return k <= 1 or int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) % k == 0


def unidepth_spec(run: Optional[str], version: Optional[str] = None,
                  backbone: Optional[str] = None) -> Tuple[str, str]:
    """UniDepth's version and backbone: as given, else the Flash3D run's own
    (model.depth in <run>/.hydra/config.yaml), else v1 / vitl14."""
    v, b = version, backbone
    cfg_p = Path(run) / ".hydra" / "config.yaml" if run else None
    if cfg_p is not None and cfg_p.is_file() and (v is None or b is None):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(cfg_p)
        v = v or OmegaConf.select(cfg, "model.depth.version")
        b = b or OmegaConf.select(cfg, "model.depth.backbone")
    return str(v or "v1"), str(b or "vitl14")


def load_unidepth(unidepth_repo: str, version: str, backbone: str):
    """UniDepth built as Flash3D builds it (torch.hub, here pinned to the local
    clone; the weights from the Hugging Face cache). Returns (model, the
    backbone name the clone took: its hubconf's casing has changed over time)."""
    pin_unidepth(unidepth_repo)
    names = list(dict.fromkeys([backbone, backbone.lower(), backbone.lower().replace("vit", "ViT")
                                .replace("l14", "L14").replace("s14", "S14")]))
    tried = []
    for bb in names:
        try:
            m = torch.hub.load(UNIDEPTH_HUB, "UniDepth", version=version, backbone=bb,
                               pretrained=True, trust_repo=True, force_reload=True)
            return m, bb
        except (AssertionError, KeyError, ValueError) as e:
            tried.append(f"{bb}: {e}")
    raise SystemExit(f"UniDepth {version} did not load with any backbone name: {tried}")


def depth_rows(a) -> Tuple[dict, List[dict]]:
    """export_depth's photos and what identifies them: a pairs folder's left
    photos (pair_rows; the pairs' tag), or (CARLA, 25 Nov) a manifest's source
    photos for --splits, <data_dir>/<sample>/src_rgb.png with the manifest's K
    at its image_hw (no pairs' tag; estimated geometry names them by sample)."""
    if bool(a.pairs_dir) == bool(a.manifest):
        raise SystemExit("export_depth takes --pairs_dir (real pairs) or --manifest (CARLA), one")
    if a.pairs_dir:
        calib, rows = pair_rows(a.pairs_dir)
        return {"pairs_tag": pairs_tag(calib), "pairs_dir": str(Path(a.pairs_dir).resolve()),
                "input": "the left photo at its own size, uint8, with its calib.json K"}, rows
    man = json.loads(Path(a.manifest).read_text())
    if man.get("format") != MANIFEST_FORMAT:
        raise SystemExit(f"{a.manifest}: manifest format {man.get('format')}, this reads "
                         f"{MANIFEST_FORMAT}")
    data = Path(a.data_dir or man["data_dir"])
    hw = [int(v) for v in man["image_hw"]]
    rows = []
    for split in a.splits:
        if split not in man["splits"]:
            raise SystemExit(f"{a.manifest} has no '{split}' split (it has {sorted(man['splits'])})")
        rows += [{"stem": r["sample"], "left": str(data / r["sample"] / "src_rgb.png"),
                  "native_hw": hw, "K": r["K"]} for r in man["splits"][split]]
    return {"pairs_tag": None, "manifest": str(Path(a.manifest).resolve()),
            "data_dir": str(data.resolve()), "splits": list(a.splits),
            "input": f"each sample's src_rgb.png at {hw[0]}x{hw[1]}, uint8, with the manifest's K"}, rows


def export_depth(a) -> None:
    """[Flash3D's environment] UniDepth's metric depth of every photo
    depth_rows lists, from the photo at its own size with its true K:
    <out>/<stem>.npz, "depth" (H, W) float16 metres along the optical axis, and
    <out>/export.json (the model and, for pairs, their tag: real_stereo refuses
    a folder made for other pairs). A rerun computes only the missing ones.
    1 Dec: --subset k, the ~1/k of the photos subset_keep picks (real_stereo
    --subset k scores the same ones). The plan's depth bake-off (PUSH i) also
    tried MoGe-2/3, Depth Pro and their fuse here; none beat UniDepth v1 and
    they were deleted (commit 7580d5f has them)."""
    ident, rows = depth_rows(a)
    k = int(getattr(a, "subset", 0) or 0)
    if k > 1:
        rows = [r for r in rows if subset_keep(r["stem"], k)]
    if not torch.cuda.is_available():
        raise SystemExit("export_depth needs a GPU")
    if not a.unidepth_repo:
        raise SystemExit("export_depth needs --unidepth_repo (the clone Flash3D is pinned to)")
    version, backbone = unidepth_spec(a.run, a.version, a.backbone)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "export.json").is_file() and any(out.glob("*.npz")):
        raise SystemExit(f"{out} holds depth maps but no export.json: export into a new folder")
    prev = json.loads((out / "export.json").read_text()) if (out / "export.json").is_file() else {}
    meta = {"format": DEPTH_FORMAT, "kind": "depth", "model": f"unidepth-{version}-{backbone.lower()}",
            **ident, "n": len(rows), "unidepth_repo": str(Path(a.unidepth_repo).resolve()),
            "depth": "float16 metres along the optical axis, the photo's size"}
    if k > 1:
        meta["subset"] = k
    if prev.get("splits") and ident.get("splits"):        # a folder filled split by split
        meta["splits"] = sorted(set(prev["splits"]) | set(ident["splits"]))
    guard_export(out, meta, DEPTH_KEYS)
    todo = [r for r in rows if not (out / f"{r['stem']}.npz").is_file()]
    print(f"[flash3d_carla] export_depth: {len(rows) - len(todo)} of {len(rows)} depth maps already "
          f"in {out}; computing {len(todo)} with UniDepth {version} {backbone}", flush=True)
    medians = []
    if todo:
        from PIL import Image
        import torch.nn.functional as F
        model, used = load_unidepth(a.unidepth_repo, version, backbone)
        dev = torch.device("cuda:0")
        model = model.to(dev).eval()
        t0 = time.time()
        for i, r in enumerate(todo):
            with Image.open(r["left"]) as im:
                im = im.convert("RGB")
                nh, nw = (int(v) for v in r["native_hw"])
                if a.manifest and im.size != (nw, nh):     # CARLA: the frame CARLADataset gives
                    im = im.resize((nw, nh), Image.LANCZOS)
                img = np.array(im)
            H, W = img.shape[:2]
            if [H, W] != [nh, nw]:
                raise SystemExit(f"{r['left']} is {H}x{W}, its row says {r['native_hw']}")
            rgb = torch.from_numpy(img).permute(2, 0, 1).to(dev)
            K = torch.tensor(r["K"], dtype=torch.float32, device=dev)
            with torch.no_grad():
                d = model.infer(rgb, K)["depth"].float()
            while d.dim() > 2:
                d = d[0]
            if tuple(d.shape) != (H, W):                 # UniDepth hands back the input's size
                d = F.interpolate(d[None, None], size=(H, W), mode="bilinear",
                                  align_corners=False)[0, 0]
            depth = d.cpu().numpy()
            if not np.isfinite(depth).all() or float(depth.min()) <= 0:
                raise SystemExit(f"{r['stem']}: UniDepth gave a non-positive or non-finite depth")
            tmp = out / f"{r['stem']}.tmp.npz"
            np.savez_compressed(tmp, depth=depth.astype(np.float16))
            os.replace(tmp, out / f"{r['stem']}.npz")
            medians.append(float(np.median(depth)))
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print(f"[flash3d_carla] export_depth: {i + 1}/{len(todo)} "
                      f"({(time.time() - t0) / (i + 1):.2f} s each; median depth so far "
                      f"{float(np.median(medians)):.1f} m)", flush=True)
        meta["backbone_name"] = used
    elif prev.get("backbone_name"):                     # nothing new: keep what the last run found
        meta["backbone_name"] = prev["backbone_name"]
    meta["n_written"] = sum((out / f"{r['stem']}.npz").is_file() for r in rows)
    if medians:
        meta["median_depth_m"] = round(float(np.median(medians)), 3)
    elif prev.get("median_depth_m") is not None:
        meta["median_depth_m"] = prev["median_depth_m"]
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    print(f"[flash3d_carla] export_depth: {meta['n_written']}/{len(rows)} depth maps in {out}",
          flush=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST  [this project's environment]
# ─────────────────────────────────────────────────────────────────────────────
def warp_check(src: np.ndarray, tgt: np.ndarray, z_src: np.ndarray, z_tgt: np.ndarray,
               K: np.ndarray, T01: np.ndarray) -> Tuple[float, float]:
    """The source photo's pixels, lifted with the simulator's depth, moved by
    T01 and projected with K: (mean absolute RGB error against the target
    photo on the pixels both views see, the share of source pixels that are
    such). Seen by both = in front, inside the frame, and at the target's
    own depth there."""
    H, W = z_src.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = np.isfinite(z_src) & (z_src > 0.1) & (z_src < 150.0)
    Z, uu, vv = z_src[ok], u[ok], v[ok]
    P = np.stack([(uu - K[0, 2]) * Z / K[0, 0], (vv - K[1, 2]) * Z / K[1, 1], Z, np.ones_like(Z)])
    Q = (T01 @ P)[:3]
    zq = np.where(Q[2] > 0.1, Q[2], np.nan)
    u2 = np.rint(K[0, 0] * Q[0] / zq + K[0, 2])
    v2 = np.rint(K[1, 1] * Q[1] / zq + K[1, 2])
    inside = np.isfinite(u2) & np.isfinite(v2) & (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
    ui, vi = u2[inside].astype(int), v2[inside].astype(int)
    agree = np.abs(z_tgt[vi, ui] - zq[inside]) < 0.03 * zq[inside] + 0.1
    if not agree.any():
        return float("inf"), 0.0
    a = src[vv[inside][agree], uu[inside][agree]].astype(np.float64)
    b = tgt[vi[agree], ui[agree]].astype(np.float64)
    return float(np.abs(a - b).mean()), float(agree.sum()) / float(ok.sum())


def selftest(data_dir: str) -> int:
    import contextlib
    import io
    import shutil
    import tempfile
    from types import SimpleNamespace
    sys.path.insert(0, str(HERE))
    import pipeline2_carla_v2 as pc
    fails = []

    def check(name, ok, info=""):
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{info}]" if info else ""))
        if not ok:
            fails.append(name)

    print("flash3d_carla: poses")
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        mv = pc.CameraMove(pitch_down_deg=float(rng.uniform(-30, 30)),
                           yaw_right_deg=float(rng.uniform(-65, 65)),
                           tx=float(rng.uniform(-6, 6)), ty=float(rng.uniform(-4, 1)),
                           tz=float(rng.uniform(-6, 6)))
        p = rng.uniform(-20, 20, (50, 3)) + np.array([0, 0, 25.0])
        T = cam_T_cam(pose_c2w(mv.rotation(), mv.translation()))
        q = (T @ np.c_[p, np.ones(len(p))].T)[:3].T
        worst = max(worst, float(np.abs(q - mv.to_target(p)).max()))
    check("inv(T_c2w[1]) @ T_c2w[0] is CameraMove.to_target, 200 random moves", worst < 1e-3,
          f"max err {worst:.2e} m")

    cfg = pc.Config()
    picked = {}
    for split in ("train", "val"):
        ds = pc.CARLADataset(data_dir, cfg, split=split, lean=False)
        idx = list(range(0, len(ds.samples), max(1, len(ds.samples) // 12)))[:12]
        legacy = [i for i, d in enumerate(ds.samples) if not pc.sample_town(d.name)][:3]
        picked[split] = (ds, idx + legacy)
    rows = [manifest_row(ds.samples[i], pc) for ds, ix in picked.values() for i in ix]
    check("manifest rows: K is the photo's, T_c2w[1] a rigid 4x4",
          all(abs(r["K"][0][0] - cfg.focal_length) < 0.5 and
              abs(np.linalg.det(np.asarray(r["T_c2w_1"])[:3, :3]) - 1.0) < 1e-5 for r in rows),
          f"{len(rows)} pairs, fx {rows[0]['K'][0][0]:.1f} vs {cfg.focal_length:.1f}")

    print("flash3d_carla: the photos agree (source warped into the target with the "
          "simulator's depth)")
    good, bad = [], []
    for split, (ds, ix) in picked.items():
        for i in ix:
            it = ds[i]
            src = pc.photo_from_tensor(it["src_rgb"])
            tgt = pc.photo_from_tensor(it["tgt_rgb"])
            zs = it["src_depth"][0].numpy().astype(np.float64)
            zt = it["tgt_depth"][0].numpy().astype(np.float64)
            r = manifest_row(ds.samples[i], pc)
            T01 = cam_T_cam(r["T_c2w_1"])
            e, cov = warp_check(src, tgt, zs, zt, np.asarray(r["K"]), T01)
            ew, covw = warp_check(src, tgt, zs, zt, np.asarray(r["K"]), np.linalg.inv(T01))
            good.append((e, cov, r["sample"], r["angle_deg"]))
            if r["angle_deg"] >= 15.0:
                bad.append((e, cov, ew, covw))
    med_e = float(np.median([g[0] for g in good]))
    med_c = float(np.median([g[1] for g in good]))
    check("the right pose: the warped source matches the target where both see it",
          med_e < 12.0 and med_c > 0.2, f"median |RGB error| {med_e:.1f} / 255 on "
          f"{100 * med_c:.0f}% of the source pixels, {len(good)} pairs")
    worst_pair = max(good, key=lambda g: g[0])
    n_legacy = sum(1 for g in good if not pc.sample_town(g[2]))
    check("...on every pair checked", worst_pair[0] < 25.0,
          f"worst {worst_pair[0]:.1f} on {worst_pair[2]}; {n_legacy} legacy (untagged) "
          f"pairs among them")
    if bad:
        worse = sum(1 for e, cov, ew, covw in bad if (covw < 0.5 * cov) or (ew > 1.5 * e))
        check("the inverted pose does not (the test has power), moves of 15 deg and up",
              worse == len(bad), f"{worse} of {len(bad)} pairs clearly worse")

    print("flash3d_carla: the loader")
    tmp = Path(tempfile.mkdtemp(prefix="flash3d_carla_test_"))
    man = {"format": MANIFEST_FORMAT, "data_dir": str(Path(data_dir).resolve()),
           "image_hw": [cfg.image_h, cfg.image_w], "splits": {"val": rows[-3:]}}
    (tmp / "m.json").write_text(json.dumps(man))
    fake = SimpleNamespace(
        dataset=SimpleNamespace(manifest=str(tmp / "m.json"), data_path=str(data_dir),
                                height=384, width=384, pad_border_aug=0,
                                scale_pose_by_depth=False, name="carla"),
        model=SimpleNamespace(scales=[0], gauss_novel_frames=[1]),
        data_loader=SimpleNamespace(batch_size=2, num_workers=0))
    ds = CarlaFlash3D(fake, split="val")
    it = ds[0]
    K = it[("K_tgt", 0)].numpy()
    check("the colours: (3, 384, 384) in [0, 1], for both frames",
          all(it[("color", f, 0)].shape == (3, 384, 384) for f in (0, 1))
          and float(it[("color", 1, 0)].max()) <= 1.0 and float(it[("color", 0, 0)].min()) >= 0.0)
    check("K scaled to the training size; K_tgt per frame = per scale; inv_K its inverse",
          abs(K[0, 0] - rows[-3]["K"][0][0] * 384 / cfg.image_w) < 1e-3
          and abs(K[0, 2] - 192.0) < 1e-3
          and torch.equal(it[("K_tgt", 0)], it[("K_tgt", 1)])
          and np.allclose(it[("inv_K_src", 0)].numpy() @ K, np.eye(3), atol=1e-5))
    check("poses: float32 4x4, frame 0 the identity, frame 1 the manifest's",
          it[("T_c2w", 0)].dtype == torch.float32 and torch.equal(it[("T_c2w", 0)], torch.eye(4))
          and np.allclose(it[("T_c2w", 1)].numpy(), rows[-3]["T_c2w_1"], atol=1e-6))
    calls = []
    wrapped = carla_create_datasets(lambda cfg, split="val": calls.append(split) or ("orig", None),
                                    torch.utils.data.default_collate)
    d2, loader = wrapped(fake, split="val")
    other = SimpleNamespace(**{**vars(fake), "dataset": SimpleNamespace(name="kitti")})
    check("create_datasets: 'carla' is ours, any other name goes to Flash3D's",
          isinstance(d2, CarlaFlash3D) and loader.batch_size == 2
          and wrapped(other, split="train")[0] == "orig" and calls == ["train"])

    class _Model:                               # renders the input exactly, the target at half
        mode, seen = None, []
        def set_eval(self):
            self.mode = "eval"
        def __call__(self, inputs):
            self.seen.append(list(inputs["target_frame_ids"]))
            return {("color_gauss", 0, 0): inputs[("color", 0, 0)],
                    ("color_gauss", 1, 0): 0.5 * inputs[("color", 1, 0)]}
    g = torch.Generator().manual_seed(0)
    batches = [{("color", f, 0): torch.rand(2, 3, 8, 8, generator=g) for f in (0, 1)}
               for _ in range(3)]
    model, ev = _Model(), carla_evaluate(lambda *a, **k: "orig")
    mae = lambda p, t: {"mae": float((p - t).abs().mean())}
    want = float(np.mean([float((0.5 * b[("color", 1, 0)]).abs().mean()) for b in batches]))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ev(model, fake, mae, batches)
    check("evaluate: 'carla' renders frame 1, scores src and tgt by name; any other name "
          "goes to Flash3D's", res["src"]["mae"] == 0.0 and abs(res["tgt"]["mae"] - want) < 1e-6
          and model.seen == [[1]] * 3 and model.mode == "eval" and "tgt: mae" in buf.getvalue()
          and ev(model, other, mae, batches) == "orig", res)
    made = []
    log = stdout_scalars(lambda self, mode, outputs, losses, lr: made.append(self.step))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for step in (250, 251):
            log(SimpleNamespace(logger=None, step=step, cfg=SimpleNamespace(
                run=SimpleNamespace(log_frequency=250))), "train", {},
                {"loss/total": torch.tensor(0.5)}, 1e-4)
    check("losses on stdout every run.log_frequency steps when nothing logs; Flash3D's call "
          "still made", "step 250 lr 1.00e-04  total 0.5000" in buf.getvalue()
          and "step 251" not in buf.getvalue() and made == [250, 251])
    ran, saved = [], []
    tr = SimpleNamespace(epoch=0, step=0, cfg=SimpleNamespace(optimiser=SimpleNamespace(
        num_epochs=2)), model=SimpleNamespace(save_model=lambda o, s, e: saved.append(s)))
    def _epoch(fabric, trainer, *rest):
        ran.append(trainer.epoch)
        trainer.step += 100
    run_epoch = save_at_end(_epoch)
    with contextlib.redirect_stdout(io.StringIO()):
        for tr.epoch in range(2):
            run_epoch(SimpleNamespace(is_global_zero=True), tr, None, None, None, None, None, None)
    check("a save after the last epoch only, at its step", ran == [0, 1] and saved == [200])
    import importlib
    is_misc = lambda k: k == "misc" or k.startswith("misc.")
    kept = {k: sys.modules.pop(k) for k in [k for k in sys.modules if is_misc(k)]}
    got = []
    try:
        for real in (False, True):                 # Flash3D's logger import, without and with the file
            repo = tmp / f"f3d_token_{int(real)}"
            (repo / "misc").mkdir(parents=True)
            (repo / "misc" / "logger.py").write_text(
                "from misc.neptune_token import NEPTUNE_API_TOKEN, USER_NAME, PROJECT_NAME\n")
            if real:
                (repo / "misc" / "neptune_token.py").write_text(
                    'NEPTUNE_API_TOKEN, USER_NAME, PROJECT_NAME = "tok", "u", "p"\n')
            sys.path.insert(0, str(repo))
            try:
                stub_neptune_token(repo)
                importlib.invalidate_caches()
                lg = importlib.import_module("misc.logger")
                got.append((lg.NEPTUNE_API_TOKEN, lg.USER_NAME, lg.PROJECT_NAME))
            except Exception as e:                  # noqa: BLE001 -- reported by the check
                got.append(repr(e))
            finally:
                sys.path.remove(str(repo))
                for k in [k for k in sys.modules if is_misc(k)]:
                    del sys.modules[k]
    finally:
        sys.modules.update(kept)
    check("no misc/neptune_token.py: Flash3D's logger imports empty values; a real one is "
          "left alone", got == [(None, "", ""), ("tok", "u", "p")], got)
    argv = hydra_argv(Path("/f3d").resolve(), tmp / "cfg", tmp / "run", ["run.log_frequency=20"])
    cp = argv[1].partition("=")[2]
    check("Hydra gets Flash3D's configs folder by absolute path (imported, train.py's relative "
          "one would be read as a package), then the experiment and the overrides",
          argv[1].startswith("--config-path=") and os.path.isabs(cp) and cp.endswith("/f3d/configs")
          and argv[2] == "+experiment=layered_carla" and argv[-1] == "run.log_frequency=20", argv[1])
    for bad_cfg, why in (({"scales": [0, 1]}, "two scales"),
                         ({"gauss_novel_frames": [-1, 1]}, "two novel frames")):
        try:
            CarlaFlash3D(SimpleNamespace(**{**vars(fake), "model": SimpleNamespace(
                **{**vars(fake.model), **bad_cfg})}), split="val")
            check(f"refused: {why}", False)
        except ValueError:
            check(f"refused: {why}", True)
    write_configs(tmp / "cfg", data_dir, str(tmp / "m.json"), 384, 8, 4, 15, None)
    exp = (tmp / "cfg" / "experiment" / "layered_carla.yaml").read_text()
    dsy = (tmp / "cfg" / "dataset" / "carla.yaml").read_text()
    check("configs: the dataset is carla at 384, metric poses; the experiment one novel frame, "
          "layered_re10k's model, no init, Neptune off",
          "name: carla" in dsy and "height: 384" in dsy and "scale_pose_by_depth: false" in dsy
          and "gauss_novel_frames: [1]" in exp and "depth_scale: 0.1" in exp
          and "load_weights_folder: null" in exp and "  logging: false\n" in exp)
    had_fresh = os.environ.pop(FRESH_ENV, None)
    try:
        try:
            make_manifest(data_dir, str(tmp / "x.json"), splits=("val", "fresh"))
            shut = False
        except SystemExit as e:
            shut = "blind" in str(e)
        os.environ[FRESH_ENV] = "2026-12-01"   # the declared job's variable; data_dir holds no Town15
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fm = make_manifest(data_dir, str(tmp / "xf.json"), splits=("fresh",))
            opened = fm.get("fresh_declared") == "2026-12-01"
        except (SystemExit, Exception) as e:                     # noqa: BLE001
            opened = "blind" not in str(e)
    finally:
        os.environ.pop(FRESH_ENV, None)
        if had_fresh is not None:
            os.environ[FRESH_ENV] = had_fresh
    check("the fresh town's manifest is refused, and opens only under the declared job's "
          "SCENELIFT_FRESH_DECLARED (recorded in the manifest)", shut and opened)

    print("flash3d_carla: the export")
    import pipeline2_provenance as pp
    vds, vix = picked["val"]
    vrows = [manifest_row(vds.samples[i], pc) for i in vix]
    vnames = [r["sample"] for r in vrows]
    frame = [int(cfg.image_h), int(cfg.image_w)]
    y0, y1 = (int(v) for v in pp.default_band(cfg))
    check("subset_tag is pipeline2_provenance's", subset_tag(vnames) == pp._subset_tag(vnames))
    bm = {"samples": sorted(vnames[:4]), "subset": subset_tag(vnames[:4]), "split": "val",
          "band": [y0, y1], "frame_hw": frame}
    (tmp / "band.json").write_text(json.dumps(bm))
    fman = {"format": MANIFEST_FORMAT, "image_hw": frame, "splits": {"val": vrows}}
    split, got_rows = export_rows(fman, read_band_manifest(str(tmp / "band.json")))
    check("export_rows: the band manifest's samples, in its order, from its split",
          split == "val" and [r["sample"] for r in got_rows] == bm["samples"])
    refused = []
    for why, b2, m2 in (
            ("a sample list unlike its tag", {**bm, "samples": sorted(vnames[:3])}, fman),
            ("a sample the manifest lacks", {**bm, "samples": sorted(vnames[:4] + ["nope"]),
                                             "subset": subset_tag(vnames[:4] + ["nope"])}, fman),
            ("other frames", {**bm, "frame_hw": [frame[0], 2 * frame[1]]}, fman),
            ("the fresh town", {**bm, "split": "fresh"}, {**fman, "splits": {"fresh": vrows}})):
        (tmp / "band2.json").write_text(json.dumps(b2))
        try:
            export_rows(m2, read_band_manifest(str(tmp / "band2.json")))
            refused.append((why, False))
        except SystemExit:
            refused.append((why, True))
    check("export refuses " + ", ".join(w for w, _ in refused), all(ok for _, ok in refused),
          refused)
    had_fresh = os.environ.pop(FRESH_ENV, None)
    os.environ[FRESH_ENV] = "2026-12-01"
    try:
        (tmp / "band3.json").write_text(json.dumps({**bm, "split": "fresh"}))
        fsplit, frows = export_rows({**fman, "splits": {"fresh": vrows}},
                                    read_band_manifest(str(tmp / "band3.json")))
        fresh_ok = fsplit == "fresh" and [r["sample"] for r in frows] == bm["samples"]
    except SystemExit:
        fresh_ok = False
    finally:
        os.environ.pop(FRESH_ENV, None)
        if had_fresh is not None:
            os.environ[FRESH_ENV] = had_fresh
    check("...and exports the fresh town under the declared job's SCENELIFT_FRESH_DECLARED",
          fresh_ok)
    names3 = [r["sample"] for r in rows[-3:]]              # fake's manifest: rows[-3:] as val
    picked3 = CarlaFlash3D(fake, split="val", samples=names3[::-1])
    try:
        CarlaFlash3D(fake, split="val", samples=names3[:1] + ["nope"])
        lacks = False
    except ValueError:
        lacks = True
    check("the loader takes a sample list: those pairs in that order; one it lacks is refused",
          [r["sample"] for r in picked3.rows] == names3[::-1] and lacks)

    class _Ramp:                       # a 384 x 384 render: rows ramp from -0.2 to 1.2
        def __init__(self):
            self.calls = []
        def set_eval(self):
            self.calls.append("eval")
        def __call__(self, inputs):
            self.calls.append(list(inputs["target_frame_ids"]))
            ramp = torch.linspace(-0.2, 1.2, 384).view(1, 1, 384, 1)
            return {("color_gauss", 1, 0):
                    ramp.expand(inputs[("color", 1, 0)].shape[0], 3, 384, 384).clone()}
    batches = [{("color", 1, 0): torch.zeros(2, 3, 384, 384), ("frame_id", 0): ["s_a", "s_b"]},
               {("color", 1, 0): torch.zeros(1, 3, 384, 384), ("frame_id", 0): ["s_c"]}]
    exp_dir = tmp / "export"
    exp_dir.mkdir()
    ramp = _Ramp()
    n_out = render_export(ramp, batches, exp_dir, frame, (y0, y1))
    back = pp._external_view(str(exp_dir), "s_b", (y1 - y0, frame[1]))
    on = sorted(p.name for p in exp_dir.iterdir())
    check("export writes <sample>.png at the band's size; eval_all's reader takes it as is",
          n_out == 3 and on == ["s_a.png", "s_b.png", "s_c.png"]
          and back.shape == (y1 - y0, frame[1], 3) and ramp.calls == ["eval", [1], [1]],
          f"{on}, {back.shape}")
    want = lambda r: 255.0 * (-0.2 + 1.4 * ((r + 0.5) * 384 / frame[0] - 0.5) / 383)
    check("...cut from the evaluation's frame: band row 0 is frame row y0, not Flash3D's row y0",
          abs(float(back[0].mean()) - want(y0)) < 1.5
          and abs(float(back[-1].mean()) - want(y1 - 1)) < 1.5,
          f"first / last band row {back[0].mean():.1f} / {back[-1].mean():.1f}, want "
          f"{want(y0):.1f} / {want(y1 - 1):.1f}")
    full_dir = tmp / "export_full"
    full_dir.mkdir()
    render_export(_Ramp(), batches[:1], full_dir, frame, (0, frame[0]))
    whole = pp._external_view(str(full_dir), "s_a", (frame[0], frame[1]))
    check("...clamped to [0, 1]: the ramp's ends come out 0 and 255",
          int(whole[0].max()) <= 1 and int(whole[-1].min()) >= 254,
          f"{whole[0].max()} / {whole[-1].min()}")
    g1, g2 = tmp / "guard1", tmp / "guard2"
    g1.mkdir()
    g2.mkdir()
    meta = {"format": EXPORT_FORMAT, "checkpoint": "/a.pth", "checkpoint_bytes": 1, "size": 384,
            "split": "val", "subset": "x", "band": [y0, y1], "frame_hw": frame}
    guard_export(g1, meta)
    guard_export(g1, dict(meta))
    blocked = []
    for d, m in ((g1, {**meta, "checkpoint": "/b.pth"}), (g1, {**meta, "size": 512}), (g2, meta)):
        if d is g2:
            (g2 / "x.png").write_bytes(b"")
        try:
            guard_export(d, m)
            blocked.append(False)
        except SystemExit:
            blocked.append(True)
    check("one export folder, one checkpoint and size; images with no export.json are refused",
          all(blocked) and (g1 / "export.json").is_file(), blocked)
    frepo = tmp / "f3d_export"
    (frepo / "models").mkdir(parents=True)
    (frepo / "datasets").mkdir()
    (frepo / "models" / "model.py").write_text("")
    (frepo / "datasets" / "util.py").write_text("")
    try:
        export(SimpleNamespace(flash3d=str(frepo), run=str(tmp / "no_run")))
        wants_cfg = False
    except SystemExit as e:
        wants_cfg = ".hydra/config.yaml" in str(e)
    check("export needs the training run's saved config before it loads anything", wants_cfg)

    print("flash3d_carla: real pairs (export_pairs)")
    worst = 0.0
    for _ in range(200):
        rec = pc.CameraMove(pitch_down_deg=float(rng.uniform(-10, 10)),
                            yaw_right_deg=float(rng.uniform(-30, 30)),
                            tx=float(rng.uniform(-2, 2)), ty=float(rng.uniform(-1, 1)),
                            tz=float(rng.uniform(0, 5)), move_type="drive").as_dict()
        mv = pc.CameraMove.from_camera_json({"move": rec})
        R, t = move_pose(rec)
        worst = max(worst, float(np.abs(R - mv.rotation()).max()),
                    float(np.abs(t - mv.translation()).max()))
    check("move_pose is CameraMove's rotation and translation (200 random move records)",
          worst < 1e-6, f"max err {worst:.1e}")
    Kn = np.array([[1266.4172, 0.0, 816.267], [0.0, 1266.4172, 491.5071], [0.0, 0.0, 1.0]])
    cal = {"moves": {"s1": rec}, "intrinsics": {"s1": Kn.tolist()}}
    check("pairs_tag is pipeline2_provenance's", pairs_tag(cal) == pp._pairs_tag(cal))
    Kf, Kp = photo_K(Kn, (900, 1600), (192, 352)), pp._resized_K(Kn, (900, 1600), (192, 352))
    check("photo_K is the resized photo's K in Flash3D's convention: real_stereo's placement "
          "K (pixel centres at i) plus half a pixel",
          np.allclose(Kf[:2, :2], Kp[:2, :2]) and abs(Kf[0, 2] - 0.5 - Kp[0, 2]) < 1e-9
          and abs(Kf[1, 2] - 0.5 - Kp[1, 2]) < 1e-9, f"cx {Kf[0, 2]:.3f} vs {Kp[0, 2]:.3f}")
    fman = {"image_hw": [cfg.image_h, cfg.image_w],
            "splits": {"train": [{"K": [[cfg.focal_length, 0.0, cfg.cx],
                                        [0.0, cfg.focal_length, cfg.cy], [0.0, 0.0, 1.0]]}]}}
    f_tr = train_focal(fman, 384)
    check("the input size: the photo at the training focal length, sides in 32s (nuScenes' "
          "front camera 192 x 352; CARLA's own frame its 384 x 384)",
          pair_input_hw((900, 1600), Kn[0, 0], f_tr) == (192, 352)
          and pair_input_hw((cfg.image_h, cfg.image_w), cfg.focal_length, f_tr) == (384, 384),
          f"focal {f_tr:.1f}, {pair_input_hw((900, 1600), Kn[0, 0], f_tr)}")
    from PIL import Image
    pdir = tmp / "pairs"
    (pdir / "left").mkdir(parents=True)
    stems = ["scene-0001_00_d1", "scene-0002_03_d3"]
    recs, lefts = {}, {}
    for i, s in enumerate(stems):
        img = (rng.uniform(0, 255, (90, 160, 3))).astype(np.uint8)
        Image.fromarray(img).save(pdir / "left" / f"{s}.png")
        lefts[s] = img
        recs[s] = pc.CameraMove(yaw_right_deg=2.0 * i, tz=1.0 + 2 * i, move_type="drive").as_dict()
    Ks = np.array([[90.0, 0.0, 79.5], [0.0, 90.0, 44.5], [0.0, 0.0, 1.0]])
    pcal = {"moves": recs, "intrinsics": {s: Ks.tolist() for s in stems}}
    (pdir / "calib.json").write_text(json.dumps(pcal))
    got_cal, prow = pair_rows(str(pdir))
    check("pair_rows: one row per pair, its photo's size, K and the move's T_c2w",
          [r["stem"] for r in prow] == stems and all(r["native_hw"] == [90, 160] for r in prow)
          and np.allclose(prow[1]["T_c2w_1"], pose_c2w(*move_pose(recs[stems[1]]))))
    pds = PairsFlash3D(prow, (32, 64))
    it = pds[1]
    check("PairsFlash3D: frame 0 the left photo at the input size, K in Flash3D's convention "
          "for both frames, frame 1 the move; no target photo",
          it[("color", 0, 0)].shape == (3, 32, 64) and ("color", 1, 0) not in it
          and np.allclose(it[("K_src", 0)].numpy(), photo_K(Ks, (90, 160), (32, 64)), atol=1e-5)
          and torch.equal(it[("K_tgt", 0)], it[("K_tgt", 1)])
          and np.allclose(it[("T_c2w", 1)].numpy(), prow[1]["T_c2w_1"], atol=1e-6)
          and it[("frame_id", 0)] == stems[1])
    bad = []
    for why, mk in (("no intrinsics", lambda d: (d / "calib.json").write_text(
                         json.dumps({"moves": recs}))),
                    ("a pair without its left photo", lambda d: (d / "left" / f"{stems[0]}.png")
                         .unlink())):
        d2 = tmp / f"pairs_bad_{len(bad)}"
        shutil.copytree(pdir, d2)
        mk(d2)
        try:
            pair_rows(str(d2))
            bad.append((why, False))
        except SystemExit:
            bad.append((why, True))
    check("pair_rows refuses " + ", ".join(w for w, _ in bad), all(ok for _, ok in bad), bad)

    class _Fixed:                     # built for exactly 4, as Flash3D's BackprojectDepth is
        def set_eval(self):
            pass

        def __call__(self, inputs):
            n = inputs[("color", 0, 0)].shape[0]
            if n != 4:
                raise RuntimeError(f"a batch of {n}; built for 4")
            return {("color_gauss", 1, 0): inputs[("color", 0, 0)]}
    loader = torch.utils.data.DataLoader(pds, batch_size=4, collate_fn=torch.utils.data.default_collate)
    pout = tmp / "pairs_export"
    pout.mkdir()
    try:
        n_p = render_export(_Fixed(), loader, pout, None, None, batch_size=4,
                            post=np.ascontiguousarray)
    except RuntimeError as e:
        n_p = repr(e)
    back = [np.asarray(Image.open(pout / f"{s}.png")) for s in stems] if n_p == 2 else []
    want = [np.asarray(Image.fromarray(lefts[s]).resize((64, 32), Image.LANCZOS)) for s in stems]
    check("a short last batch is padded to the model's size and the copies dropped; each view "
          "is written at the input size",
          n_p == 2 and sorted(p.name for p in pout.iterdir()) == sorted(f"{s}.png" for s in stems)
          and all(b.shape == (32, 64, 3) and int(np.abs(b.astype(int) - w.astype(int)).max()) <= 1
                  for b, w in zip(back, want)), n_p)
    try:
        export_pairs(SimpleNamespace(flash3d=str(frepo), run=str(tmp / "no_run")))
        wants_cfg = False
    except SystemExit as e:
        wants_cfg = ".hydra/config.yaml" in str(e)
    check("export_pairs needs the training run's saved config before it loads anything", wants_cfg)

    # 1 Dec (plan PUSH i): the selection set (--subset). The bake-off's other
    # depth models and their fuse lost and were deleted (commit 7580d5f).
    names = [f"scene-{i:04d}_{j:02d}_d1" for i in range(300) for j in range(10)]
    keep = [s for s in names if subset_keep(s, 28)]
    check("subset_keep: a fixed ~1/28 of 3000 photos, over 60+ of their 300 scenes; k <= 1 "
          "keeps all",
          abs(len(keep) - 3000 / 28) < 36 and len({s[:10] for s in keep}) > 60
          and keep == [s for s in names if subset_keep(s, 28)]
          and all(subset_keep(s, 0) and subset_keep(s, 1) for s in names[:20]),
          f"{len(keep)} kept, {len({s[:10] for s in keep})} scenes")
    saved = sys.argv
    try:
        sys.argv = ["p", "real_stereo", "--pairs_dir", "x", "--checkpoints", "a.pt",
                    "--output_dir", "o", "--subset", "28"]
        sub_ok = pp.parse_args().subset == 28
    finally:
        sys.argv = saved
    check("real_stereo --subset reaches pipeline2_provenance", sub_ok)
    if torch.cuda.is_available():
        class _UD:                                   # a UniDepth stand-in
            def to(self, dev):
                return self

            def eval(self):
                return self

            def infer(self, rgb, K):
                return {"depth": torch.full((1, 1) + tuple(rgb.shape[-2:]), 7.0,
                                            device=rgb.device)}

        g = globals()
        real_load = g["load_unidepth"]
        g["load_unidepth"] = lambda repo, version, backbone: (_UD(), backbone)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                export_depth(SimpleNamespace(
                    pairs_dir=str(pdir), manifest=None, splits=None, data_dir=None,
                    unidepth_repo=str(tmp), run=None, version=None, backbone=None, subset=2,
                    out=str(tmp / "d_sub")))
        finally:
            g["load_unidepth"] = real_load
        want_sub = sorted(s for s in stems if subset_keep(s, 2))
        got_sub = sorted(p.stem for p in (tmp / "d_sub").glob("*.npz"))
        sj = json.loads((tmp / "d_sub" / "export.json").read_text())
        check("export_depth --subset writes only the photos subset_keep picks (UniDepth "
              "stand-in), named as before",
              got_sub == want_sub and 0 < len(want_sub) < len(stems) and sj["subset"] == 2
              and sj["model"] == "unidepth-v1-vitl14"
              and all(np.allclose(np.load(tmp / "d_sub" / f"{x}.npz")["depth"], 7.0)
                      for x in got_sub), f"{got_sub} vs {want_sub}")
    else:
        print("  SKIP  export_depth --subset (no GPU here)")
    print(f"\n{len(fails)} FAILED: {fails}" if fails else "\nALL PASS")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("manifest")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p = sub.add_parser("train")
    p.add_argument("--flash3d", required=True, help="Flash3D's folder (train.py)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True, help="the run's folder (resumes if it holds one)")
    p.add_argument("--init", default=None, help="model_re10k_v2.pth to start from")
    p.add_argument("--unidepth_repo", default=None, help="a local UniDepth clone (pinned)")
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("overrides", nargs="*", help="more Hydra overrides, key=value")
    p = sub.add_parser("export")
    p.add_argument("--flash3d", required=True, help="Flash3D's folder")
    p.add_argument("--run", required=True,
                   help="the training run's folder: its .hydra/config.yaml builds the model")
    p.add_argument("--checkpoint", required=True,
                   help="the weights: the run's checkpoints/model_*.pth, or model_re10k_v2.pth")
    p.add_argument("--manifest", required=True, help="a manifest holding the band manifest's split")
    p.add_argument("--band_manifest", required=True,
                   help="pipeline2_provenance.py export_band's manifest.json: samples and band")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True, help="the views' folder, one checkpoint per folder")
    p.add_argument("--unidepth_repo", default=None, help="a local UniDepth clone (pinned)")
    p.add_argument("--size", type=int, default=None,
                   help="render size (default: the run's training size)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("export_pairs")
    p.add_argument("--flash3d", required=True, help="Flash3D's folder")
    p.add_argument("--run", required=True,
                   help="the training run's folder: its .hydra/config.yaml builds the model")
    p.add_argument("--checkpoint", required=True,
                   help="the weights: the run's checkpoints/model_*.pth, or model_re10k_v2.pth")
    p.add_argument("--pairs_dir", required=True,
                   help="real_stereo's pairs with true poses: left/, calib.json (moves, intrinsics)")
    p.add_argument("--out", required=True, help="the views' folder, one checkpoint per folder")
    p.add_argument("--manifest", default=None,
                   help="the training manifest, for its focal length (default: the run's)")
    p.add_argument("--unidepth_repo", default=None, help="a local UniDepth clone (pinned)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("export_depth")
    p.add_argument("--pairs_dir", default=None,
                   help="real_stereo's pairs with true poses: left/, calib.json (moves, intrinsics)")
    p.add_argument("--manifest", default=None,
                   help="or (CARLA) a manifest: its --splits' source photos, named by sample")
    p.add_argument("--splits", nargs="+", default=["val", "train"],
                   help="with --manifest: the splits to export (the fresh town is not in it)")
    p.add_argument("--data_dir", default=None,
                   help="with --manifest: the samples' folder (default: the manifest's)")
    p.add_argument("--out", required=True, help="the depth maps' folder")
    p.add_argument("--unidepth_repo", required=True, help="the local UniDepth clone (pinned)")
    p.add_argument("--run", default=None,
                   help="a Flash3D run folder: UniDepth's version and backbone from its config")
    p.add_argument("--version", default=None, help="UniDepth's version (default: the run's, v1)")
    p.add_argument("--backbone", default=None, help="its backbone (default: the run's, vitl14)")
    p.add_argument("--subset", type=int, default=0,
                   help="1 Dec: only the ~1/k of the photos subset_keep picks (real_stereo "
                        "--subset k scores the same ones)")
    p = sub.add_parser("selftest")
    p.add_argument("--data_dir", default="carla_data_v4")
    a = ap.parse_args()
    if a.mode == "manifest":
        make_manifest(a.data_dir, a.out, a.splits)
        return 0
    if a.mode == "train":
        train(a)
        return 0
    if a.mode == "export":
        export(a)
        return 0
    if a.mode == "export_pairs":
        export_pairs(a)
        return 0
    if a.mode == "export_depth":
        export_depth(a)
        return 0
    return selftest(a.data_dir)


if __name__ == "__main__":
    sys.exit(main())
