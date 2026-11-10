"""
Pipeline 2, provenance layer  ("where did each pixel of this view come from?")
=============================================================================
An evaluation + capability layer over BOTH refinement backends --
pipeline2_controlnet.py and pipeline2_compositional.py. It adds no new
training. It exists to make this project's actual contribution measurable
and, bluntly, to stop it being read as a weaker OmniRe.

BACKEND DISPATCH (and why it matters for the paper)
---------------------------------------------------
`--checkpoint` accepts either backend; detect_backend() reads which trainer
wrote the file and load_bundle builds the matching model. Everything
downstream -- the provenance strata, the identity controls, the exported
labels, the counterfactual edits -- is identical for both.

That identity is the point. The compositional backend carries the method
contribution; the ControlNet backend is the ablation that shows the
compositional conditioning is what does the work. A comparison between them
is only worth printing if both sides are measured by the SAME code on the
SAME samples, and today they are not: the ControlNet trainer scores decoded
samples from full reverse diffusion, while CompositionalTrainer.validate
reports val_psnr_x0, which noises the GROUND-TRUTH target and scores a
single-step x0 estimate of it -- an easier task that a model ignoring its
conditioning entirely would still score well on. Those two numbers are not
comparable and should never appear in the same table. Running
`eval_provenance` against both checkpoints is how that gets fixed.

The compositional backend also supplies something the ControlNet one cannot:
a per-pixel learned uncertainty (UncertaintyHead). Paired with the geometric
hole mask it gives two independent provenance signals -- "no source pixel
reached here" and "the model doubts this" -- and their disagreement is
informative on its own. See generate_view_full and export_views.

WHY THIS FILE EXISTS: THE DIFFERENTIATION ARGUMENT
--------------------------------------------------
The honest risk with the current framing is real. "Scene graph of people and
cars, urban street, novel views" describes OmniRe as well as it describes
this. A reviewer who stops at the architecture diagram will say so. The
defence is not a bigger model -- it is being precise about what this system
is asked to do that the neighbours structurally cannot.

  OmniRe / Street Gaussians / NeuRAD  (multi-view reconstruction, 3DGS/NeRF)
    Input is a full on-device driving log: hundreds of posed frames, usually
    LiDAR. Method is per-scene optimisation of a Gaussian scene graph with
    SMPL pedestrians and deformation fields. Two structural consequences,
    neither of which is a quality gap that more training would close:
      - It cannot run on ONE photograph. There is no log to fit.
      - Every surface it renders was OBSERVED from somewhere. It never has
        to invent. So "which pixels are invented, and are they any good?"
        is not a question its output can even express, and disocclusion is
        not a failure mode it has to price.
    On its own turf -- fidelity near a recorded trajectory -- it wins, and
    this project should not compete there.

  StreetCrafter and the video-diffusion NVS family
    Generative, so they CAN invent, and they invent well. But the invention
    is entangled inside a monolithic prior: no per-pixel provenance, no
    per-object handle, and cross-view identity is whatever the video prior
    happens to preserve rather than something the representation enforces.

  DiffDreamer / PanoDreamer (single-image scene extrapolation)
    Single-image like this project, but scene-level and object-agnostic.
    Crowded streets -- where actors occlude each other and swap depth order
    under a 60-degree yaw -- are precisely the case they do not model.

WHAT THIS PROJECT HAS THAT NONE OF THEM DO
    An explicit per-instance 3D scene graph recovered from a SINGLE image,
    and therefore an exact, geometrically-derived answer to "where did this
    pixel come from?" -- reprojected from observed source pixels, or
    invented by the generative prior. The hole mask is not a training
    convenience. It is a PROVENANCE CHANNEL, and it is free.

    CoarseRenderer.render(return_instance_map=True) (added alongside this
    file) extends that from per-pixel provenance to per-pixel OWNERSHIP:
    which actor occupies each pixel of the target view, z-buffer-correct.

    Together those two maps turn four things nobody else in the space can
    report into first-class outputs:

      1. PROVENANCE-STRATIFIED FIDELITY  (eval_provenance)
         Every metric split into co-visible vs. disoccluded pixels, against
         the coarse render as a do-nothing control. The headline number is
         the GENERATIVE LIFT: how much the diffusion prior adds in regions
         where geometry has nothing to say. A reconstruction method's lift
         is undefined; a video-diffusion model's is unmeasurable.

      2. CROSS-VIEW ACTOR IDENTITY  (eval_identity)
         Is the person at 60 degrees the SAME person? Scored per actor,
         against a same-view upper bound and a different-actor negative
         control, stratified by how occluded that actor was in the source.
         OmniRe never faces this question -- it observes each actor from
         many angles. In crowded single-image NVS it is the core failure.

      3. FREE LABELS IN THE NOVEL VIEW  (export_views)
         The camera transform is known exactly, so every generated view
         ships with per-actor boxes, masks, visibility ratios and a
         provenance map -- annotation-free. One unlabelled street photo
         becomes N labelled training views. This is the application claim,
         and it is the one that most cleanly cannot be restated as "OmniRe
         but worse": OmniRe needs the log before it can produce anything.

      4. COUNTERFACTUAL EDITS FROM ONE PHOTO  (edit_scene)
         Remove, duplicate or move an actor in the graph and re-render.
         Evidence that the representation is compositional rather than a
         monolithic image prior that happens to be camera-conditioned.

  Plus `orbit`, which sweeps to the project's stated 60-degree target in one
  command and writes the strip figure.

A NOTE ON WHAT IS AND IS NOT CLAIMED
    None of this claims to beat OmniRe at reconstruction. The claim is that
    single-image, provenance-aware, object-addressable novel views are a
    different and useful product, and that the metrics here are the ones
    that measure it. If eval_provenance shows the generative lift is
    negative -- the model doing WORSE than the coarse render in holes --
    that is a real result and the paper needs to say so, not hide it. The
    tooling is built to be able to report that outcome.

Usage:
  # 1. The headline table (CARLA val split, needs ground-truth targets).
  #    Works on EITHER backend's checkpoint -- same metrics, same samples,
  #    which is what makes the two comparable.
  python pipeline2_provenance.py eval_provenance \\
      --checkpoint checkpoints_comp/best.pt --data_dir ./carla_data --n_samples 100
  python pipeline2_provenance.py eval_provenance \\
      --checkpoint checkpoints_cn/best.pt   --data_dir ./carla_data --n_samples 100

  # 0. ALWAYS run this first -- seconds, no GPU, no model download
  python pipeline2_provenance.py selftest

  # 2. Cross-view identity retention
  python pipeline2_provenance.py eval_identity --checkpoint ckpt/best.pt \\
      --data_dir ./carla_data --n_samples 100

  # 3. One photo -> N labelled novel views + COCO json
  python pipeline2_provenance.py export_views --checkpoint ckpt/best.pt \\
      --image street.jpg --output_dir ./exported --yaws -60 -30 0 30 60

  # 4. Counterfactual edits
  python pipeline2_provenance.py edit_scene --checkpoint ckpt/best.pt \\
      --image street.jpg --edit remove:3 --delta_yaw 40

  # 5. The 60-degree sweep figure
  python pipeline2_provenance.py orbit --checkpoint ckpt/best.pt \\
      --image street.jpg --max_yaw 60 --steps 7

  # 6. Seed-averaged tables (2026-10-19): eval_all --seed k per root, then
  python pipeline2_provenance.py merge_seeds --backends compositional controlnet \\
      --roots results/val results/val_seed1 results/val_seed2 --out_root results/val_seeds3

NOTE on testing: written without a live diffusers/GPU environment, like
pipeline2_controlnet.py's and pipeline2_compositional.py's first versions.
Every diffusers/SD call mirrors pipeline2_controlnet.py's already-proven
usage exactly (same load_frozen_sd / build_controlnet_and_delta_encoder /
add_unet_lora ordering, same sample_novel_view signature). What is NEW and
unproven is the instance-map bookkeeping and the metric definitions. Run
`eval_provenance --n_samples 4` first as a smoke test.

Author: Vishnu
"""

import os
import re
import json
import math
import zlib
import argparse
import logging
import contextlib
from pathlib import Path
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from peft.utils import set_peft_model_state_dict

from pipeline2_carla_v2 import (
    Config,
    apply_saved_frontend,
    CARLADataset,
    Pipeline2,
    SceneParser,
    SceneGraph,
    CoarseRenderer,
    CameraMove,
    check_delta_dim,
    CARLA_PERSON_TAGS,
    CARLA_VEHICLE_TAGS,
    fit_ground_plane,
    ruler_heights,
    depth_edges,
    crossfit_depth_model,
    crossfit_signature,
    sample_town,
    complete_hole_depth,
    lift_view_into_background,
    LIFTED_GROUND_LABEL,
    LIFTED_STRUCTURE_LABEL,
)
from pipeline2_controlnet import (
    DEFAULT_PRETRAINED_MODEL,
    load_frozen_sd,
    build_controlnet_and_delta_encoder,
    add_unet_lora,
    unfreeze_unet_up_blocks,
    build_conditioning_image,
    build_known_anchor,
    sample_novel_view,
    _apply_ema_shadow,
    _psnr_uint8,
    _ssim_uint8,
    _masked_psnr_uint8,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# An actor needs at least this many pixels in the TARGET view before it is
# treated as present there at all. Below it, crops are too small for either
# the identity embedder or a usable detection label, and the visibility
# ratio becomes dominated by rasterisation noise.
MIN_ACTOR_PX = 96

# Visibility (modal area / amodal area) below which an exported label is
# marked `iscrowd`-style ignore rather than a positive box. Mirrors the
# convention detection datasets use for heavily-occluded instances -- a
# label that says "something is here but don't penalise a miss" is more
# honest than either dropping it or asserting it.
IGNORE_VISIBILITY = 0.35

# eval_identity only. An actor whose TARGET-view box is smaller than this on
# its short side is skipped for the identity comparison. MIN_ACTOR_PX (an
# AREA) lets a 12x8 sliver through, and a 12x8 crop upsampled to the
# embedder's 96x96 input is mostly interpolation -- it carries no identity to
# preserve, so including it only adds noise to a metric that job 63445461
# showed has very little signal to spare.
MIN_IDENTITY_BOX = 24
# ...applied to the LONG side, with a small floor on the short side. Job
# 63529983 gated on min(w,h) >= 24 and ended up with 160 vehicles and only 10
# people out of 170 comparisons: a person 40px tall and 13px wide is a
# perfectly usable crop whose SHORT side is 13, so the filter deleted almost
# exactly the class this project is about. Long-side gating keeps them.
MIN_IDENTITY_SHORT_SIDE = 8

# ...and the headroom the whole table depends on. Below this the embedder
# cannot separate a real novel view of an actor from a different actor, so
# `margin` and `norm` are ratios of noise and get suppressed rather than
# printed. 63445461 measured 0.02 overall and NEGATIVE on people.
MIN_IDENTITY_CEILING = 0.05


# ─────────────────────────────────────────────────────────────────────────────
#  CROSS-MODULE CONTRACTS
# ─────────────────────────────────────────────────────────────────────────────
# WHAT THIS REPLACES. The sbatch used to carry a hand-written list of asserts
# checking that the other modules still had the functions and parameters this
# file calls. It kept almost working. Job 63752033 died 40 minutes in because
# Sol's pipeline2_controlnet.py was older than this file and its
# _apply_ema_shadow returned None instead of a status string -- a function
# whose contract had been changed in the SAME edit that extended the assert
# list, and which the extension did not cover. The list grew by whichever
# dependency was on the author's mind, not by which ones actually changed.
#
# So the dependencies are declared here, next to the code that relies on them,
# and `check_contracts` walks the declaration. Adding a cross-module call means
# adding one line; the gate updates itself. It is static -- signatures and
# return annotations only, no model, no GPU, about two seconds -- so it is a
# drift check, not a smoke test, and it runs before anything expensive.
#
# `returns` is checked via the return ANNOTATION. That is a proxy for the real
# contract, but it is exactly the proxy that catches this failure class: a
# function whose meaningful return is newly added gets a new annotation with
# it, and an older copy has neither.
CONTRACT_MANIFEST = [
    # (module, dotted attribute, kind, requirement, why it matters)
    ("pipeline2_carla_v2", "CoarseRenderer.render", "params",
     ["move", "return_instance_map", "return_sky_mask", "return_seg",
      "return_depth", "return_outside", "return_completed"],
     "per-actor labels, the sky/disocclusion/outside split, target-view "
     "labels for the conditioning, depth for stepped generation, and the "
     "amodal front-end's completed pixels (render_provenance always asks)"),
    # 2026-10-21: every evaluation renders with the person completer its
    # checkpoint was trained on; an older pipeline2_carla_v2 would render
    # those checkpoints without it, silently.
    ("pipeline2_carla_v2", "apply_saved_frontend", "exists", None,
     "an evaluation renders with the front-end its checkpoint was trained on"),
    ("pipeline2_carla_v2", "Config.coarse_cache_key", "exists", None,
     "coarse renders made with a person completer are cached apart, by its hash"),
    # 2026-10-25: both trainers take --amodal_completer through these; an
    # older pipeline2_carla_v2 fails their import only after staging.
    ("pipeline2_carla_v2", "enable_amodal_completer", "exists", None,
     "--amodal_completer on either trainer (ControlNet's alift baseline too)"),
    ("pipeline2_carla_v2", "check_resume_frontend", "exists", None,
     "a resume may not add, drop or swap the person completer"),
    ("pipeline2_carla_v2", "CameraMove.encode", "exists", None,
     "the ONE camera encoding (2026-09-23); both backends and the dataset use it"),
    ("pipeline2_carla_v2", "CameraMove.path", "exists", None,
     "stepped generation of 40-60 deg moves (generate_view_progressive)"),
    ("pipeline2_carla_v2", "CameraMove.interpolate", "exists", None,
     "export_band renders ViewCrafter's camera path through it (2026-10-27)"),
    # 2026-10-28: real_photo letterboxes a photo into the square frame; an
    # older copy would lift the rows it does not cover as a wall 1 m away.
    ("pipeline2_carla_v2", "BackgroundModule.lift_mask", "exists", None,
     "real_photo's uncovered rows stay unobserved (parsed['valid'])"),
    # 2026-10-29: coarse_amodal --oracle completes people over a given mask;
    # 2026-10-30: mask_rgb_free also outside `allowed`.
    ("amodal_completer", "AmodalCompleter.complete", "params", ["force", "free"],
     "eval_amodal's oracle ceiling (coarse_amodal --oracle)"),
    ("pipeline2_carla_v2", "complete_hole_depth", "exists", None,
     "depth for invented pixels when a stepped view is fed forward"),
    # 2026-10-31: the depth calibrations without a known camera height, and
    # inspect_geometry's partial-oracle / calibration variants.
    ("pipeline2_carla_v2", "SceneParser.calibrate_depth", "exists", None,
     "--depth_ruler / --depth_global_scale (Config.real_depth_ruler_m / _global_scale)"),
    ("pipeline2_carla_v2", "SceneParser.ground_height", "exists", None,
     "inspect_geometry's height variants and --fit_split"),
    # 2026-11-01: depth edges are left out of the lift (--depth_edge_tau and
    # inspect_geometry's edge variants); an older copy would ignore the mask.
    ("pipeline2_carla_v2", "depth_edges", "exists", None,
     "--depth_edge_tau and inspect_geometry's edge variants"),
    ("pipeline2_carla_v2", "actor_depth", "exists", None,
     "actors' depth off the depth edges"),
    ("pipeline2_carla_v2", "Config.real_depth_edge_tau", "exists", None,
     "--depth_edge_tau (BackgroundModule.lift_mask reads parsed['depth_edges'])"),
    ("pipeline2_carla_v2", "SceneParser.parse", "params", ["calibrate", "depth_model"],
     "the estimator cache holds raw maps, calibrated on load (2026-11-01); a frame's "
     "depth from its cross-fitted fine-tune (2026-11-10)"),
    # 2026-11-10: the depth model fine-tuned on the training towns, cross-fitted
    # by town (finetune_depth.py; --depth_crossfit).
    ("pipeline2_carla_v2", "crossfit_depth_model", "exists", None,
     "--depth_crossfit: each frame's depth from the fold that never saw its town"),
    ("pipeline2_carla_v2", "crossfit_signature", "exists", None,
     "--depth_crossfit: the estimator cache keyed by the folds' weights"),
    ("pipeline2_carla_v2", "Config.depth_crossfit_dir", "exists", None,
     "--depth_crossfit (an older copy predicts every frame with Config.depth_model_id)"),
    ("pipeline2_carla_v2", "lift_view_into_background", "exists", None,
     "feeding a generated view back into the scene"),
    ("pipeline2_carla_v2", "CARLADataset.__init__", "params", ["lean"],
     "lean loading"),
    ("pipeline2_controlnet", "_apply_ema_shadow", "returns", "str",
     "EMA coverage reporting; an older copy returns None and crashed 63752033"),
    ("pipeline2_controlnet", "sample_novel_view", "params",
     ["known_latents", "known_mask", "known_blend", "guidance_scale"],
     "known-region compositing and CFG"),
    ("pipeline2_controlnet", "build_known_anchor", "exists", None,
     "known_blend would silently no-op without it"),
    ("pipeline2_compositional", "_load_bundle", "params", ["use_ema"],
     "without it the eval silently scores raw weights best.pt was not chosen on"),
    ("pipeline2_compositional", "_apply_ema_shadow", "returns", "str",
     "EMA status reporting"),
    # actor_guidance (2026-10-19): _generate_compositional ALWAYS passes it
    # (None = the two-branch sampler), so an older _run_sample would fail on
    # the first sample of a run -- refused here instead, in seconds.
    ("pipeline2_compositional", "_run_sample", "params",
     ["generator", "guidance_scale", "known_blend", "actor_guidance"],
     "seeded, guided sampling; known_blend would silently no-op without it; "
     "actor_guidance is the separate actor-token CFG scale (--actor_guidance)"),
    ("pipeline2_compositional", "blend_known", "exists", None,
     "known-region compositing for the compositional backend"),
    ("pipeline2_compositional", "extract_actor_assets", "exists", None,
     "the compositional conditioning path"),
    ("pipeline2_compositional", "ASSET_KEYS", "exists", None,
     "every per-actor field the model reads (tgt_box for grounded tokens) is packed"),
    ("pipeline2_compositional", "denoise_eps", "params", ["uncond"],
     "eps_by_t: the compositional single-step prediction, null branch included"),
    ("pipeline2_compositional", "with_source_labels", "exists", None,
     "the source_labels ablation's conditioning at evaluation time"),
    # encode_delta_deg was the compositional backend's own copy of the camera
    # encoding. It is gone since the 2026-09-23 CameraMove migration (one
    # definition, in pipeline2_carla_v2); syn_move is what replaced it here.
    ("pipeline2_compositional", "syn_move", "exists", None,
     "synthetic moves in the shared CameraMove convention"),
    ("pipeline2_compositional", "sample_syn_delta_pair", "exists", None,
     "unclamped equivariance composition"),
]


def check_contracts(verbose: bool = True) -> int:
    """Verify every cross-module dependency this file declares. Exit code."""
    import importlib
    import inspect as _inspect
    problems = []
    for mod_name, dotted, kind, req, why in CONTRACT_MANIFEST:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as e:
            problems.append(f"{mod_name}: cannot import ({e})")
            continue
        obj = mod
        try:
            for part in dotted.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            problems.append(f"{mod_name}.{dotted}: MISSING  [{why}]")
            continue
        if kind == "exists":
            pass
        elif kind == "params":
            try:
                have = set(_inspect.signature(obj).parameters)
            except (TypeError, ValueError):
                problems.append(f"{mod_name}.{dotted}: not introspectable")
                continue
            missing = [r for r in req if r not in have]
            if missing:
                problems.append(f"{mod_name}.{dotted}: missing param(s) "
                                f"{missing}  [{why}]")
        elif kind == "returns":
            ann = getattr(obj, "__annotations__", {}).get("return")
            name = getattr(ann, "__name__", str(ann))
            if ann is None or name != req:
                problems.append(f"{mod_name}.{dotted}: return annotation is "
                                f"{name!r}, expected {req!r}  [{why}]")
    if problems:
        log.error("CROSS-MODULE CONTRACT VIOLATIONS -- files on this machine "
                  "are out of step with each other:")
        for pr in problems:
            log.error(f"  - {pr}")
        log.error("Re-sync the named file(s). This check costs seconds; the "
                  "drift it catches has cost this project several multi-hour "
                  "jobs (62606132, 63230997, 63752033).")
        return 1
    if verbose:
        log.info(f"Cross-module contracts OK ({len(CONTRACT_MANIFEST)} checked, "
                 f"all modules in step).")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
#  ARRAY CONTRACTS
# ─────────────────────────────────────────────────────────────────────────────
# Three of this file's first four runs died on a plumbing mismatch rather than
# on anything to do with the research: a CPU/CUDA generator (63376493), then a
# stray batch axis (63427339). Both were one-liners that cost a queue slot and
# a GPU allocation each, and both were invisible until deep inside somebody
# else's library -- cv2.cvtColor complaining about channel counts is a long way
# from "sample_novel_view returns a batch".
#
# The response is not more care. It is making the boundaries assert what they
# require, in this file's own vocabulary, plus the `selftest` subcommand that
# exercises every one of them on a login node in seconds. See selftest().
def _require_hwc3(arr, name: str, cfg: Optional[Config] = None) -> np.ndarray:
    """A single RGB image: (H, W, 3) uint8. Raises with a usable message."""
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(
            f"{name}: expected a single (H, W, 3) RGB image, got shape {a.shape}. "
            f"A leading axis usually means a batched result was passed through "
            f"un-indexed (sample_novel_view returns (B, H, W, 3))."
        )
    if a.dtype != np.uint8:
        raise ValueError(f"{name}: expected uint8, got {a.dtype}")
    if cfg is not None and a.shape[:2] != (cfg.image_h, cfg.image_w):
        raise ValueError(f"{name}: expected {(cfg.image_h, cfg.image_w)}, "
                         f"got {a.shape[:2]}")
    return a


def _require_hw(arr, name: str, cfg: Optional[Config] = None) -> np.ndarray:
    """A single-channel map: (H, W). Used for hole and instance maps."""
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"{name}: expected a single (H, W) map, got shape {a.shape}")
    if cfg is not None and a.shape != (cfg.image_h, cfg.image_w):
        raise ValueError(f"{name}: expected {(cfg.image_h, cfg.image_w)}, got {a.shape}")
    return a


def _require_same(a: np.ndarray, b: np.ndarray, name_a: str, name_b: str):
    """
    Refuse to let two differently-shaped images reach a metric.

    numpy broadcasting is the hazard here, not a friend: (1,H,W,3) against
    (H,W,3) produces a perfectly ordinary number from _psnr_uint8 while
    _ssim_uint8 raises and _masked_psnr_uint8 raises differently again. One
    metric quietly succeeding on malformed input is worse than all three
    failing, because the paper table would still have a value in that cell.
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch between {name_a} {a.shape} and "
                         f"{name_b} {b.shape} -- refusing to score these; "
                         f"numpy would broadcast some metrics and raise on others.")


# ─────────────────────────────────────────────────────────────────────────────
#  FAILURE TRACKING
# ─────────────────────────────────────────────────────────────────────────────
class _FailureTracker:
    """
    Distinguishes "a few awkward samples" from "everything is broken the same
    way", and makes the second case say WHY.

    Job 63376493 is the motivating case. A CPU/CUDA generator mismatch made
    every single sample raise, and the per-sample `except` turned that into
    four identical one-line warnings followed by
    `No samples scored -- check --data_dir and --checkpoint`. Both the data
    dir and the checkpoint were fine; the message sent the reader to the two
    places the bug was not, and the traceback that named the real cause was
    swallowed. A per-sample guard is right for a rasterisation that fails on
    one odd mesh; it is exactly wrong for a systematic error.

    So: tolerate scattered failures, but abort with the ORIGINAL traceback as
    soon as `abort_after` samples fail consecutively without a single success.
    """

    def __init__(self, what: str, abort_after: int = 3):
        self.what = what
        self.abort_after = abort_after
        self.consecutive = 0
        self.total = 0
        self.first_exc: Optional[BaseException] = None
        self.first_sample: Optional[str] = None

    def record(self, sample_name: str, exc: BaseException):
        self.total += 1
        self.consecutive += 1
        if self.first_exc is None:
            self.first_exc, self.first_sample = exc, sample_name
        log.warning(f"sample {sample_name} failed: {exc}")
        if self.consecutive >= self.abort_after:
            log.error(
                f"{self.what}: the first {self.consecutive} samples all failed "
                f"identically -- this is a systematic error, not bad data. "
                f"Re-raising the original exception from sample "
                f"{self.first_sample} instead of scoring nothing and blaming "
                f"the inputs."
            )
            raise self.first_exc

    def succeeded(self):
        self.consecutive = 0

    def raise_summary(self, extra: str = ""):
        if self.first_exc is not None:
            log.error(f"{self.what}: nothing scored; {self.total} sample(s) failed. "
                      f"Re-raising the first exception (sample {self.first_sample}).")
            raise self.first_exc
        raise SystemExit(f"{self.what}: nothing scored and nothing raised. "
                         + (extra or "Check --data_dir points at a dataset with a "
                                     "val split."))


# ─────────────────────────────────────────────────────────────────────────────
#  DELTA ENCODING
# ─────────────────────────────────────────────────────────────────────────────
def encode_move(move: CameraMove, cfg: Config) -> torch.Tensor:
    """
    (1, DELTA_DIM) camera tensor: CameraMove.encode, the ONE encoding that
    CARLADataset, both trainers and this file share. (This used to be a
    hand-copied 5-value encoding "kept bit-identical" to the dataset's --
    and the dataset's pitch sign disagreed with the renderer's.)
    """
    return move.encode(cfg).unsqueeze(0)


# ─────────────────────────────────────────────────────────────────────────────
#  INFERENCE BUNDLE
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Bundle:
    """
    Everything needed to sample a novel view, loaded once.

    Two backends are supported and the difference is confined to this class
    and generate_view():

      "controlnet"    -- pipeline2_controlnet.py. Conditioning is the flat
                         12-channel stack; camera enters through DeltaEncoder
                         tokens. sample_novel_view returns (B,H,W,3) uint8.
      "compositional" -- pipeline2_compositional.py. Conditioning sequence is
                         assembled per-actor by SceneComposer, so generating a
                         view needs the SCENE, not just the rendered maps.
                         _run_sample returns a (B,3,H,W) float tensor in
                         [-1,1] AND a per-pixel log-variance.

    Those two return contracts are different in both shape and range, which
    is precisely the class of mismatch that killed job 63427339. generate_view
    normalises both to (H,W,3) uint8 and asserts it.
    """
    backend: str
    vae: object
    unet: object
    controlnet: object
    noise_scheduler: object
    device: torch.device
    weight_dtype: torch.dtype
    autocast_ctx: Optional[object]
    cfg: Config
    guidance_scale: float
    known_blend: float
    epoch: int
    # WHICH WEIGHTS THESE NUMBERS CAME FROM. Both trainers select best.pt
    # under their EMA weights, so an eval that silently ran on the raw ones is
    # measuring a model that was never chosen -- pipeline2_compositional's
    # _apply_ema_shadow docstring names this file as the place that was
    # happening. Recorded on the Bundle, logged, and written into every result
    # JSON, because "which weights" is not reconstructible after the fact.
    ema_status: str = "unknown"
    # controlnet backend only
    delta_encoder: object = None
    # compositional backend only
    composer: object = None
    unc_head: object = None
    slc: object = None
    comp_bundle: Optional[dict] = None   # the raw dict _run_sample expects
    # Actor-token guidance (2026-10-19, compositional only): a SEPARATE CFG
    # scale for the actor-token stream, handed to _run_sample. None = off, the
    # two-branch sampler every earlier result used. Set only by an explicit
    # --actor_guidance, never inherited from the checkpoint, and written into
    # every result JSON beside guidance_scale.
    actor_guidance: Optional[float] = None


def detect_backend(ckpt: dict) -> str:
    """
    Which trainer wrote this checkpoint.

    Keyed on module names rather than on a version field, because the
    checkpoints that already exist on Sol predate any such field and there is
    no way to add one retroactively. The discriminator is unambiguous:
    CompositionalTrainer._ckpt always writes "composer" (SceneComposer) and
    "unc_head"; ControlNetTrainer._checkpoint_dict always writes
    "delta_encoder" and never writes either of those.

    Guessing wrong here would load the wrong architecture and either crash on
    a state_dict mismatch or -- worse -- load strict=False and silently
    evaluate a half-initialised model, so this refuses rather than defaults.
    """
    if "composer" in ckpt and "unc_head" in ckpt:
        return "compositional"
    if "delta_encoder" in ckpt:
        return "controlnet"
    raise ValueError(
        "Cannot tell which backend wrote this checkpoint: it has neither "
        "'composer'+'unc_head' (compositional) nor 'delta_encoder' "
        f"(controlnet). Top-level keys present: {sorted(ckpt.keys())[:12]}"
    )


def load_bundle(checkpoint_path: str,
                pretrained_model: Optional[str] = None,
                mixed_precision: str = "no",
                cfg: Optional[Config] = None,
                guidance_scale_override: Optional[float] = None,
                known_blend_override: Optional[float] = None,
                use_ema: bool = True,
                allow_ema_mismatch: bool = False,
                actor_guidance_override: Optional[float] = None) -> Bundle:
    """
    Load a ControlNet-backend checkpoint for inference.

    Deliberately mirrors pipeline2_controlnet.infer_single_image's loader
    step for step rather than importing it: that function is a proven
    end-to-end path (load -> parse -> render -> sample -> write) and wrapping
    it would mean either refactoring a working path or inheriting its
    single-image-only control flow. The ordering constraints it documents are
    load-bearing and reproduced exactly -- build_controlnet_and_delta_encoder
    must see a pristine UNet BEFORE add_unet_lora, and unfreeze_unet_up_blocks
    must run so a checkpoint's "unet_unfrozen" keys line up.

    The LoRA rank is read from the checkpoint's own saved config where
    present, not from the live Config. The compositional backend was bitten
    by exactly this (its SLConfig comment records job 62954349 crashing
    because a sibling workstream bumped the shared rank between training and
    probing); there is no reason to repeat it here.
    """
    cfg = cfg or Config()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    backend = detect_backend(ckpt)
    log.info(f"Checkpoint backend: {backend}")
    if backend == "compositional":
        if pretrained_model is not None:
            log.warning(
                f"--pretrained_model {pretrained_model!r} ignored: the "
                f"compositional loader takes the base model id from the "
                f"checkpoint itself. Saying so rather than silently dropping it."
            )
        return _load_compositional_bundle(
            checkpoint_path, ckpt, mixed_precision, cfg,
            guidance_scale_override, known_blend_override,
            use_ema, allow_ema_mismatch,
            actor_guidance_override=actor_guidance_override)
    if actor_guidance_override is not None:
        # ControlNet has no actor-token stream to guide. Bundle.actor_guidance
        # stays None, so its JSONs say "off" rather than echo the request.
        log.warning(f"--actor_guidance {actor_guidance_override} ignored: the "
                    f"controlnet backend has no actor-token stream.")

    saved_cfg = ckpt.get("config", {}) or {}
    apply_saved_frontend(cfg, saved_cfg, source=checkpoint_path)
    model_id = pretrained_model or ckpt.get("pretrained_model", DEFAULT_PRETRAINED_MODEL)

    lora_rank = int(saved_cfg.get("unet_lora_rank", cfg.unet_lora_rank))
    if lora_rank != cfg.unet_lora_rank:
        log.info(f"Using LoRA rank {lora_rank} from the checkpoint "
                 f"(live Config says {cfg.unet_lora_rank}).")

    trained_cond_dropout = float(saved_cfg.get("cond_dropout_prob", 0.0) or 0.0)
    if guidance_scale_override is not None:
        guidance_scale = guidance_scale_override
    else:
        guidance_scale = cfg.cfg_guidance_scale if trained_cond_dropout > 0 else 1.0
    known_blend = (known_blend_override if known_blend_override is not None
                   else cfg.known_blend)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = {"no": torch.float32,
                    "fp16": torch.float16,
                    "bf16": torch.bfloat16}[mixed_precision]
    autocast_ctx = (
        (lambda: torch.autocast(device_type=device.type, dtype=weight_dtype))
        if mixed_precision != "no" else None
    )

    log.info(f"Loading frozen SD components from '{model_id}' ...")
    vae, unet, noise_scheduler = load_frozen_sd(model_id, device, weight_dtype)
    controlnet, delta_encoder = build_controlnet_and_delta_encoder(unet, device)
    add_unet_lora(unet, lora_rank)
    unfreeze_unet_up_blocks(unet)

    controlnet.load_state_dict(ckpt["controlnet"])
    check_delta_dim(ckpt["delta_encoder"], checkpoint_path, "net.0.weight")
    delta_encoder.load_state_dict(ckpt["delta_encoder"], strict=False)
    if "unet_lora" in ckpt:
        try:
            set_peft_model_state_dict(unet, ckpt["unet_lora"])
        except (RuntimeError, ValueError) as e:
            log.warning(f"Skipping saved UNet LoRA ({e}) -- rank mismatch.")
    if ckpt.get("unet_unfrozen"):
        unet.load_state_dict(ckpt["unet_unfrozen"], strict=False)
    ema_status = "skipped (--no_ema)" if not use_ema else "absent"
    if use_ema and ckpt.get("ema"):
        ema_status = _apply_ema_shadow(ckpt["ema"], controlnet, delta_encoder, unet)
        if not isinstance(ema_status, str):
            # An older pipeline2_controlnet.py returns None here. The shadow WAS
            # applied (that code path copies unconditionally) -- what is missing
            # is the coverage report, so record the uncertainty honestly rather
            # than printing "applied" and implying a check that did not happen.
            ema_status = "applied (coverage unknown -- stale pipeline2_controlnet.py)"
    log.info(f"EMA weights: {ema_status}")
    _check_ema(ema_status, allow_ema_mismatch)

    controlnet.eval(); delta_encoder.eval(); unet.eval()
    epoch = int(ckpt.get("epoch", 0))
    log.info(f"Loaded {checkpoint_path} (epoch {epoch}) "
             f"| guidance_scale={guidance_scale} | known_blend={known_blend}")

    return Bundle(backend="controlnet", ema_status=ema_status,
                  vae=vae, unet=unet, controlnet=controlnet,
                  delta_encoder=delta_encoder, noise_scheduler=noise_scheduler,
                  device=device, weight_dtype=weight_dtype,
                  autocast_ctx=autocast_ctx, cfg=cfg,
                  guidance_scale=guidance_scale, known_blend=known_blend,
                  epoch=epoch)


def _check_ema(status: str, allow_mismatch: bool):
    """
    Stop a run whose EMA weights could not be applied.

    Both trainers score and select best.pt under EMA, so a MISMATCH or a NO-OP
    means this evaluation is measuring a different model than the one the
    checkpoint represents. That is not a degraded result, it is a result about
    something else -- and it would enter a paper table looking completely
    normal. The compositional loader already refuses to copy misaligned
    tensors; this refuses to then quietly report the numbers.

    --allow_ema_mismatch exists because "evaluate the raw weights on purpose"
    is a legitimate ablation. It just should not be the accidental default.
    """
    # Defensive on the TYPE, not just the value. Job 63752033 died right here
    # with `argument of type 'NoneType' is not iterable`: Sol was running an
    # older pipeline2_controlnet.py whose _apply_ema_shadow returned nothing,
    # so status was None. A guard that crashes on an unexpected input is worse
    # than useless -- it takes down a run it was meant to protect, 40 minutes
    # after the backend it was checking had already finished.
    if not isinstance(status, str):
        log.warning(
            f"EMA status is {status!r}, not a string -- the loader that produced "
            f"it predates status reporting. Treating as unknown and continuing; "
            f"the result JSONs will say 'unknown' rather than claim EMA was "
            f"applied. Re-sync the backend module to get a real answer."
        )
        return
    bad = ("MISMATCH" in status) or status.startswith("NO-OP")
    if bad and not allow_mismatch:
        raise SystemExit(
            f"EMA weights could not be applied ({status}). Every quality number "
            f"this project reports was measured under EMA, so these results "
            f"would describe a model the checkpoint never represented. Refusing.\n"
            f"  -- architecture drift between the trainer and the loader is the "
            f"thing to look for.\n"
            f"  -- pass --allow_ema_mismatch to evaluate the raw weights "
            f"deliberately, or --no_ema to say so explicitly."
        )
    if bad:
        log.warning(f"CONTINUING on raw weights ({status}) because "
                    f"--allow_ema_mismatch was given. These numbers are NOT "
                    f"comparable to training-time ones.")


def _load_compositional_bundle(checkpoint_path: str, ckpt: dict,
                               mixed_precision: str, cfg: Config,
                               guidance_scale_override: Optional[float],
                               known_blend_override: Optional[float],
                               use_ema: bool = True,
                               allow_ema_mismatch: bool = False,
                               actor_guidance_override: Optional[float] = None
                               ) -> Bundle:
    """
    Wrap pipeline2_compositional._load_bundle rather than reimplementing it.

    That function already encodes two hard-won details this file must not get
    wrong: the UNet LoRA rank is read from the CHECKPOINT (job 62954349
    crashed because the other workstream bumped the shared Config field
    between training and probing), and the composer loads strict=False
    because checkpoints predating CFG lack null_token. Re-deriving either
    here would be re-earning a bug that is already paid for.
    """
    import pipeline2_compositional as pcomp

    # use_ema is threaded through: _load_bundle applies the EMA shadow itself
    # (and verifies count + every shape before copying a single tensor), then
    # reports what it did in b["ema"]. Older copies of that function have
    # neither the parameter nor the key, so both are probed rather than
    # assumed -- this file and that one are edited together and synced to Sol
    # separately, which is how the drift in jobs 62606132 and 63230997 started.
    try:
        b = pcomp._load_bundle(checkpoint_path, mixed_precision=mixed_precision,
                               cfg=cfg, use_ema=use_ema)
    except TypeError:
        if not use_ema:
            raise SystemExit(
                "--no_ema was requested, but pipeline2_compositional._load_bundle "
                "on this machine has no use_ema parameter -- re-sync it, or drop "
                "the flag. Silently evaluating EMA weights when asked not to "
                "would be worse than failing."
            )
        log.warning("pipeline2_compositional._load_bundle has no use_ema "
                    "parameter -- an older copy. Falling back.")
        b = pcomp._load_bundle(checkpoint_path, mixed_precision=mixed_precision,
                               cfg=cfg)
    slc = b["slc"]
    ema_status = b.get("ema", "unknown (loader predates EMA reporting)")
    log.info(f"EMA weights: {ema_status}")
    _check_ema(ema_status, allow_ema_mismatch)

    # Guidance is only meaningful if a null sequence was actually trained --
    # the same rule the ControlNet path applies to cond_dropout_prob. Guiding
    # against an untrained unconditional branch produces garbage, not better
    # tracking, so default to off unless the checkpoint says otherwise.
    trained_drop = float(getattr(slc, "cond_dropout_p", 0.0) or 0.0)
    if guidance_scale_override is not None:
        guidance_scale = guidance_scale_override
    else:
        guidance_scale = cfg.cfg_guidance_scale if trained_drop > 0 else 1.0
    if guidance_scale > 1.0 and trained_drop <= 0:
        log.warning(
            f"guidance_scale={guidance_scale} requested, but this checkpoint was "
            f"trained with cond_dropout_p=0, i.e. it has no trained null "
            f"sequence. Guidance against an untrained unconditional branch "
            f"degrades output. Continuing because it was asked for explicitly."
        )

    # Known-region compositing (2026-10-11): _run_sample takes known_blend and
    # applies pcomp.blend_known, the same rule as ControlNet's
    # sample_novel_view. Off (0) unless asked for, as on the ControlNet path.
    # The contract check below refuses an older _run_sample without the
    # parameter, so the knob can never be silently inert.
    known_blend = float(known_blend_override or 0.0)

    # Actor-token guidance (2026-10-19): explicit only. A checkpoint's own
    # slc.sample_actor_guidance is NOT inherited -- an eval that used the lever
    # must say so on its command line and in its JSON, and a default run stays
    # bit-identical to every earlier one. Checked against the RESOLVED
    # guidance_scale: a value the sampler would ignore comes back None, so
    # the JSON records what actually reached it (2026-10-19).
    actor_guidance = _check_actor_guidance(actor_guidance_override, slc, guidance_scale)

    wd = b["wd"]
    autocast_ctx = ((lambda: torch.autocast(device_type=b["device"].type, dtype=wd))
                    if wd != torch.float32 else None)
    log.info(f"Loaded {checkpoint_path} (epoch {b['epoch']}) "
             f"| backend=compositional | guidance_scale={guidance_scale} "
             f"| actor_guidance={actor_guidance} "
             f"| known_blend={known_blend} "
             f"| max_actors={slc.max_actors} | lora_rank={slc.unet_lora_rank} "
             f"| ema={ema_status}")

    return Bundle(backend="compositional", ema_status=ema_status,
                  vae=b["vae"], unet=b["unet"], controlnet=b["controlnet"],
                  noise_scheduler=b["sched"], device=b["device"], weight_dtype=wd,
                  autocast_ctx=autocast_ctx, cfg=b["cfg"],
                  guidance_scale=guidance_scale, known_blend=known_blend,
                  epoch=(b["epoch"] if isinstance(b["epoch"], int) else -1),
                  composer=b["composer"], unc_head=b["unc_head"], slc=slc,
                  comp_bundle=b, actor_guidance=actor_guidance)


def _actor_guidance_inert(slc, guidance_scale: float, value: float) -> Optional[str]:
    """
    Why the trainer's sampler would IGNORE actor guidance `value` at this
    guidance scale, or None when it takes the actor-guided path.
    pcomp.use_actor_guidance is the single rule (g_a == g, no actor stream
    under abl_no_actor_tokens, ... -> the two-branch sampler, bit for bit),
    asked rather than restated so the two files cannot drift; the reasons
    below only name the likely cause. Added 2026-10-19 after a review found
    inert values written into JSON headers, sweep cells and alias dirs as
    though the lever had run.
    """
    import pipeline2_compositional as pcomp
    rule = getattr(pcomp, "use_actor_guidance", None)
    if rule is not None and rule(slc, guidance_scale, value):
        return None
    if getattr(slc, "abl_no_actor_tokens", False):
        return "this is a no-actor-token ablation (abl_no_actor_tokens): no actor stream to guide"
    if float(value) == float(guidance_scale):
        return f"actor_guidance == guidance_scale ({value}) IS the two-branch sampler"
    if rule is None:
        return "pipeline2_compositional here predates use_actor_guidance (no lever to run)"
    if guidance_scale <= 1.0:
        return (f"pipeline2_compositional.use_actor_guidance runs the two-branch "
                f"sampler at guidance_scale={guidance_scale} (CFG off)")
    return "pipeline2_compositional.use_actor_guidance runs the two-branch sampler"


def _check_actor_guidance(value: Optional[float], slc,
                          guidance_scale: Optional[float] = None) -> Optional[float]:
    """
    Validate an actor-guidance scale for a compositional checkpoint and say
    when it is out of distribution. None passes through (off).

    The third sampler branch (actors dropped, everything else kept) is only
    trained when the checkpoint was trained with actor-stream dropout
    (SLConfig.actor_dropout_p > 0). Without it the branch is the same
    untrained-null problem _load_compositional_bundle already warns about for
    guidance_scale -- so warn, but continue: it was asked for explicitly, and
    "what does it do on a checkpoint never trained for it" is a fair ablation.

    With `guidance_scale` given (2026-10-19), a value the sampler would ignore
    (_actor_guidance_inert) is warned about and returned as None -- what
    reaches the sampler, and so what every JSON header records -- instead of
    being echoed as though the lever had run.
    """
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise SystemExit(f"--actor_guidance must be a finite number >= 0, got {value!r}")
    if guidance_scale is not None:
        why = _actor_guidance_inert(slc, guidance_scale, v)
        if why:
            log.warning(f"actor_guidance={v} requested but INERT: {why}. The sampler "
                        f"runs the two-branch path either way, so it is recorded as "
                        f"actor_guidance=None.")
            return None
    adrop = float(getattr(slc, "actor_dropout_p", 0.0) or 0.0)
    if adrop <= 0:
        log.warning(
            f"actor_guidance={v} requested, but this checkpoint was trained with "
            f"actor_dropout_p=0 (or predates it): the no-actor branch it guides "
            f"against is OUT OF DISTRIBUTION. Continuing because it was asked "
            f"for explicitly; do not read these numbers as the lever's effect.")
    return v


# ─────────────────────────────────────────────────────────────────────────────
#  SCENE ASSETS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SceneAssets:
    """
    A parsed source frame: the per-instance 3D scene graph this whole
    argument rests on. Built ONCE per source image and then re-rendered from
    as many target cameras as you like -- which is exactly why one photo can
    become N labelled views for the cost of one parse.
    """
    image: np.ndarray                  # (H, W, 3) uint8 RGB source
    parsed: dict                       # depth_map / label_map / instance_map
    persons: List[dict] = field(default_factory=list)
    vehicles: List[dict] = field(default_factory=list)
    background: dict = field(default_factory=dict)
    graph: Optional[SceneGraph] = None
    cfg: Config = field(default_factory=Config)

    @property
    def actors(self) -> List[dict]:
        return list(self.persons) + list(self.vehicles)

    def actor_by_id(self, inst_id: int) -> Optional[dict]:
        for a in self.actors:
            if int(a["instance_id"]) == int(inst_id):
                return a
        return None

    def rebuild_graph(self):
        """Re-infer edges after an edit (see edit_scene)."""
        g = SceneGraph(self.cfg)
        for obj in self.actors:
            g.add_node(obj)
        g.infer_edges(self.persons, self.vehicles, self.background)
        self.graph = g


def _assemble(parts: Pipeline2, parsed: dict, image_np: np.ndarray,
              cfg: Config, actors_meta: Optional[list] = None,
              person_hook=None) -> SceneAssets:
    """Shared tail of both scene builders below. person_hook(persons, parsed,
    image_np), when given, may amend the extracted people before they are
    lifted -- eval_amodal's oracle (amodal_oracle_hook) swaps in ground-truth
    completions there."""
    persons_raw = parts.person_mod.extract_instances(parsed, image_np,
                                                     actors_meta=actors_meta)
    if person_hook is not None:
        person_hook(persons_raw, parsed, image_np)
    persons_3d = [parts.person_mod.build_3d_proxy(p) for p in persons_raw]
    # build_3d_proxy drops the 2D mask; every caller in this project copies it
    # back because downstream code (occlusion stats, identity crops) needs the
    # SOURCE-view footprint, not just the 3D proxy.
    for p_raw, p_3d in zip(persons_raw, persons_3d):
        p_3d["mask"] = p_raw["mask"]
        p_3d["depth_m"] = p_raw["depth_m"]
        p_3d["position_3d"] = p_raw["position_3d"]

    vehicles_3d = parts.vehicle_mod.extract_instances(parsed, image_np,
                                                      actors_meta=actors_meta)
    bg = parts.bg_mod.build(parsed, image_np)

    assets = SceneAssets(image=image_np, parsed=parsed, persons=persons_3d,
                         vehicles=vehicles_3d, background=bg, cfg=cfg)
    assets.rebuild_graph()
    return assets


def scene_from_image(image_path: str, cfg: Config) -> SceneAssets:
    """Real photograph: estimator path (Depth-Anything + Mask2Former)."""
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image_np = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                          (cfg.image_w, cfg.image_h))
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    parsed = parts.parser.parse(image_np)     # no gt_* -> estimator models
    return _assemble(parts, parsed, image_np, cfg)


def scene_from_carla_index(data_dir: str, index: int, cfg: Config,
                           split: str = "val") -> SceneAssets:
    """
    The source frame of ONE validation sample, as a SceneAssets.

    Lets export_views / orbit / edit_scene produce their figures without a
    staged real photograph -- job 63445461 skipped all three for want of one
    file. Uses the GT depth/seg/instance path, so the scene graph is cleaner
    than the estimator path would give.

    That cleanliness is also the caveat: these figures demonstrate the
    method, they do NOT demonstrate the "works on an ordinary photograph, no
    driving log required" claim, which is the whole differentiation argument
    against OmniRe. For that the input has to be a real photo through
    scene_from_image's estimator path. Label the figures accordingly.
    """
    ds = CARLADataset(data_dir, cfg, split=split, val_split=cfg.val_split, lean=False)
    if not 0 <= index < len(ds):
        raise SystemExit(f"--sample_index {index} out of range ({split} split has {len(ds)})")
    from torch.utils.data import default_collate
    batch = default_collate([ds[index]])
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    return scene_from_carla_batch(batch, 0, cfg, parts)


def find_crowded_sample(data_dir: str, cfg: Config, scan: int = 120,
                        split: str = "val") -> int:
    """
    Index (within `split`) of the sample with the most distinct
    person+vehicle instances.

    Job 63529983's figures used val sample 0, which contains ZERO people and
    ONE vehicle, and at +/-60 degrees the orbit reported 0 actors visible. A
    paper about crowded multi-actor streets illustrated with an empty road is
    worse than no figure. Index 0 is an arbitrary choice and there is no reason
    to keep making it.

    Reads the two small .npy files per sample directly rather than through
    CARLADataset.__getitem__ (eight files each), so the scan is cheap enough
    to run inline before every figure. The split itself still comes from
    CARLADataset, so the index means the same thing everywhere.
    """
    dirs = CARLADataset(data_dir, cfg, split=split, val_split=cfg.val_split,
                        lean=True).samples
    best_i, best_n, best_people = 0, -1, 0
    for i, d in enumerate(dirs[:scan]):
        try:
            seg = np.load(d / "src_seg.npy")
            inst = np.load(d / "src_instance.npy")
        except Exception:
            continue
        # RAW CARLA tags on disk (CARLADataset relabels on load). Until
        # 2026-09-23 this counted tags 4 and 10 -- walls and terrain.
        def n_ids(tags):
            ids = np.unique(inst[np.isin(seg, tags)])
            return int((ids != 0).sum())
        people, veh = n_ids(CARLA_PERSON_TAGS), n_ids(CARLA_VEHICLE_TAGS)
        total = people + veh
        # Prefer the crowdiest, and break ties toward frames that contain
        # PEOPLE -- they are the harder and more differentiating case.
        if (total, people) > (best_n, best_people):
            best_i, best_n, best_people = i, total, people
    log.info(f"Crowdiest {split} sample in the first {min(scan, len(dirs))}: "
             f"index {best_i} with {best_n} actors ({best_people} people)")
    return best_i


def resolve_scene(cfg: Config, image: Optional[str], data_dir: Optional[str],
                  sample_index: int, split: str = "val") -> Tuple[SceneAssets, str]:
    """
    (scene, a label describing where it came from).

    sample_index < 0 means "pick the crowdiest val sample" -- see
    find_crowded_sample.
    """
    if image:
        return scene_from_image(image, cfg), f"real photo: {os.path.basename(image)}"
    if data_dir:
        if sample_index < 0:
            sample_index = find_crowded_sample(data_dir, cfg, split=split)
        log.info(f"No --image given; using CARLA {split} sample {sample_index} "
                 f"(GT depth/seg -- NOT the real-photo claim, see "
                 f"scene_from_carla_index)")
        return (scene_from_carla_index(data_dir, sample_index, cfg, split),
                f"CARLA {split} sample {sample_index}")
    raise SystemExit("Pass --image <photo.jpg>, or --data_dir to use a CARLA val sample.")


def scene_from_carla_batch(batch: dict, index: int, cfg: Config,
                           parts: Pipeline2, person_hook=None) -> SceneAssets:
    """
    CARLA sample: ground-truth depth/seg/instance path.

    Mirrors CoarseBatchBuilder.render_raw's cache-MISS branch, which is the
    only existing code that turns a CARLADataset batch into scene parts.
    Duplicated rather than reused because render_raw returns only the
    rendered output and discards the parts -- and the parts are the whole
    point here. Note the consequence: this needs a NON-lean CARLADataset
    (src_rgb / src_depth / src_instance / actors_meta), so every command in
    this file constructs one explicitly.
    """
    src_np = ((batch["src_rgb"][index].permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255
              ).astype(np.uint8)
    depth_np = batch["src_depth"][index, 0].numpy()
    seg_np = batch["src_seg"][index, 0].numpy().astype(np.int32)
    instance_np = batch["src_instance"][index, 0].numpy().astype(np.int32)
    actors_meta = json.loads(batch["actors_meta_json"][index])
    instance_actor_meta = actors_meta if cfg.instance_ids_match_actor_ids else None

    thing_mask = (seg_np == 1) | (seg_np == 2)       # person, vehicle
    parsed = {
        "depth_map":    depth_np,
        "label_map":    seg_np,
        "instance_map": np.where(thing_mask, instance_np, 0),
        "confidence":   np.ones_like(depth_np, dtype=np.float32),
    }
    return _assemble(parts, parsed, src_np, cfg, actors_meta=instance_actor_meta,
                     person_hook=person_hook)


# ─────────────────────────────────────────────────────────────────────────────
#  ESTIMATED GEOMETRY (2026-10-28)
# ─────────────────────────────────────────────────────────────────────────────
# Every result before this date lifted the source photo from CARLA's ground
# truth -- depth, labels, instances and actor boxes (scene_from_carla_batch).
# A real photograph has none of them, so the first question about the method
# is what is left of it when the scene comes from estimators. This path asks
# it on the same samples: the photo through SceneParser without gt_* (Depth
# Anything + Mask2Former, as scene_from_image), and nothing else from the
# simulator.
ESTGEO_VERSION = 1
_EST_KEYS = ("depth_map", "label_map", "instance_map", "confidence")


def geometry_tag(cfg: Config) -> dict:
    """What an estimated scene depends on besides the photo. Written into every
    result header (compare and merge_seeds read it); the RAW estimators' tag
    (_raw_cfg) keys the cache. The 2026-10-31 depth calibrations
    (Config.real_depth_ruler_m / real_depth_global_scale) and the 2026-11-01
    edge filter (real_depth_edge_tau) appear only when set, so every earlier
    tag, and the cache directory it names, stays as it was. So does the
    2026-11-10 cross-fitted depth (Config.depth_crossfit_dir): its base model
    and each fold's weights (crossfit_signature), never the folder's path."""
    tag = {"mode": "estimated", "depth_model": cfg.depth_model_id,
           "seg_model": cfg.seg_model_id, "fov_deg": float(cfg.fov_deg),
           "camera_height_m": cfg.real_camera_height_m, "version": ESTGEO_VERSION}
    if getattr(cfg, "real_depth_ruler_m", None):
        tag["depth_ruler_m"] = float(cfg.real_depth_ruler_m)
    if getattr(cfg, "real_depth_global_scale", None):
        tag["depth_global_scale"] = float(cfg.real_depth_global_scale)
    if getattr(cfg, "real_depth_edge_tau", None):
        tag["depth_edge_tau"] = float(cfg.real_depth_edge_tau)
    if getattr(cfg, "depth_crossfit_dir", None):
        tag["depth_crossfit"] = crossfit_signature(cfg.depth_crossfit_dir)
    return tag


# What SceneParser.parse does to the estimators' maps after it runs them: put
# the depth at the photo's scale, find its depth edges. Cheap and
# deterministic, so since 2026-11-01 the estimator cache holds the maps
# WITHOUT them and _estimated_parse applies them on load: every calibration and
# edge setting shares one estimator pass. Every cache written before then held
# raw maps already (no run had used a calibration), under the same key.
_CALIBRATION_CFG = ("real_camera_height_m", "real_depth_ruler_m", "real_depth_global_scale",
                    "real_depth_edge_tau")


def _raw_cfg(cfg: Config) -> Config:
    """cfg without the calibrations and the edge filter: what the raw maps
    depend on."""
    import copy
    c = copy.copy(cfg)
    for k in _CALIBRATION_CFG:
        setattr(c, k, None)
    return c


def _with_edges(parsed: dict, cfg: Config) -> dict:
    """parsed["depth_edges"] from its (calibrated) depth under
    Config.real_depth_edge_tau, as SceneParser.parse adds them."""
    tau = getattr(cfg, "real_depth_edge_tau", None)
    if tau:
        parsed["depth_edges"] = depth_edges(parsed["depth_map"], tau)
    return parsed


def _calibrated(raw: dict, cfg: Config) -> dict:
    """The raw maps at the photo's scale (SceneParser.calibrate_depth under
    cfg) and with their depth edges: what SceneParser.parse returns."""
    depth, calib = SceneParser(cfg).calibrate_depth(raw["depth_map"], raw["label_map"],
                                                    raw["instance_map"])
    return _with_edges({**raw, "depth_map": depth, **calib}, cfg)


def _run_estimators(parts: Pipeline2, image_np: np.ndarray,
                    depth_model: Optional[str] = None) -> dict:
    """Depth Anything + Mask2Former on one RGB image (SceneParser, no gt_*):
    the raw maps, depth at the model's own scale (_calibrated does the rest).
    depth_model: another depth checkpoint (_depth_model_for)."""
    if depth_model is None:
        return parts.parser.parse(image_np, calibrate=False)
    return parts.parser.parse(image_np, calibrate=False, depth_model=depth_model)


def _depth_model_for(cfg: Config, name: str) -> Optional[str]:
    """The depth checkpoint for the frame of sample `name` under
    Config.depth_crossfit_dir: the fold that never saw its town (an un-prefixed
    legacy name counts as Config.legacy_town). None = Config.depth_model_id."""
    root = getattr(cfg, "depth_crossfit_dir", None)
    if not root:
        return None
    town = sample_town(name) or cfg.legacy_town
    if not town:
        raise ValueError(f"--depth_crossfit: sample {name!r} names no town")
    return crossfit_depth_model(root, town)


def _estimated_parse(parts: Pipeline2, image_np: np.ndarray, cfg: Config, name: str,
                     cache_dir: Optional[str] = None) -> dict:
    """The estimators' maps for one photo, through an optional cache:
    <cache_dir>/<hash of the raw geometry_tag>/<name>.npz, checked against the
    photo's own hash. With it every backend and seed sees the SAME estimated
    scene -- GPU nondeterminism cannot hand two backends different masks in a
    paired comparison -- and the estimators run once per photo, not once per
    pass. The cache holds the raw maps; cfg's calibration and edge filter are
    applied after it (_calibrated), so they share it."""
    dm = _depth_model_for(cfg, name)
    run = (lambda: _run_estimators(parts, image_np)) if dm is None else (
        lambda: _run_estimators(parts, image_np, dm))
    if not cache_dir:
        return _calibrated(run(), cfg)
    import hashlib
    tag = geometry_tag(_raw_cfg(cfg))
    d = Path(cache_dir) / hashlib.sha1(json.dumps(tag, sort_keys=True).encode()).hexdigest()[:10]
    f = d / f"{name}.npz"
    img_sha = hashlib.sha1(np.ascontiguousarray(image_np).tobytes()).hexdigest()[:16]
    if f.exists():
        try:
            with np.load(f, allow_pickle=False) as z:
                if str(z["image_sha1"]) == img_sha:
                    h = float(z["camera_height_est_m"])
                    return _calibrated({**{k: z[k] for k in _EST_KEYS},
                                        "depth_scale": float(z["depth_scale"]),
                                        "camera_height_est_m": None if math.isnan(h) else h}, cfg)
            log.warning(f"estimator cache {f} holds a different photo -- recomputing")
        except Exception as e:                                   # noqa: BLE001
            log.warning(f"estimator cache {f} is unreadable ({e}) -- recomputing")
    parsed = run()
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "geometry.json").exists():
        (d / "geometry.json").write_text(json.dumps(tag, indent=2))
    h = parsed.get("camera_height_est_m")
    tmp = d / f".{name}.{os.getpid()}.npz"          # concurrent passes share the cache
    np.savez_compressed(tmp, **{k: parsed[k] for k in _EST_KEYS},
                        depth_scale=np.float64(parsed.get("depth_scale", 1.0)),
                        camera_height_est_m=np.float64(np.nan if h is None else h),
                        image_sha1=np.str_(img_sha))
    os.replace(tmp, f)
    return _calibrated(parsed, cfg)


def scene_from_carla_batch_estimated(batch: dict, index: int, cfg: Config,
                                     parts: Pipeline2,
                                     cache_dir: Optional[str] = None) -> SceneAssets:
    """
    A CARLA sample's source photo through the path a real photograph takes
    (scene_from_image): depth, labels and instances from the estimators,
    actors fitted to their masks without actors_meta. Reads the batch's
    src_rgb and sample_name only -- never src_depth, src_seg, src_instance or
    actors_meta_json.
    """
    src_np = ((batch["src_rgb"][index].permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255
              ).astype(np.uint8)
    parsed = _estimated_parse(parts, src_np, cfg, batch["sample_name"][index], cache_dir)
    return _assemble(parts, parsed, src_np, cfg)


# INSPECTING THE ESTIMATED SCENE (2026-10-30, plan Week 1 C). eval_all
# --geometry estimated says how much a model loses when the scene comes from
# the estimators; inspect_geometry says WHERE the scene goes wrong, sample by
# sample, against the same frame's ground truth:
#   depth   the estimators' metric scale (median of estimated / GT depth), and
#           AbsRel before and after that scale is divided out, and delta < 1.25
#           -- on pixels the GT calls neither sky nor beyond GEO_MAX_DEPTH_M;
#   labels  IoU per class, pooled over pixels;
#   actors  each GT person / vehicle matched to an estimated one by source-mask
#           IoU >= GEO_MATCH_IOU: recall, precision, and for the matches the
#           error in depth (signed: + = placed too far) and in 3D position
#           (people: the billboard's anchor; vehicles: the fitted box's);
#   coarse  both coarse renders of the sample's move: their holes, and PSNR
#           against the real target on the pixels BOTH render.
GEO_IOU_CLASSES = {"person": 1, "vehicle": 2, "road": 3, "building": 5, "sky": 7}
GEO_MATCH_IOU = 0.5
GEO_MAX_DEPTH_M = 80.0
_LABEL_RGB = np.array([[0, 0, 0], [220, 20, 60], [0, 0, 142], [128, 64, 128], [152, 251, 152],
                       [70, 70, 70], [107, 142, 35], [70, 130, 180]], np.uint8)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else float("nan")


def _match_actors(gt: list, est: list, thr: float = GEO_MATCH_IOU) -> List[Tuple[int, int, float]]:
    """One-to-one (gt index, est index, IoU), greedily by source-mask IoU."""
    cand = sorted(((_mask_iou(np.asarray(g["mask"], bool), np.asarray(e["mask"], bool)), i, j)
                   for i, g in enumerate(gt) for j, e in enumerate(est)), reverse=True)
    used_g, used_e, out = set(), set(), []
    for iou, i, j in cand:
        if iou < thr:
            break
        if i not in used_g and j not in used_e:
            used_g.add(i)
            used_e.add(j)
            out.append((i, j, iou))
    return out


def _depth_ok(dg: np.ndarray, de: np.ndarray, lg: np.ndarray) -> np.ndarray:
    """The pixels a depth scale is measured on: not sky in the ground truth,
    GT depth within 0.1-GEO_MAX_DEPTH_M, a finite positive estimate."""
    return ((lg != GEO_IOU_CLASSES["sky"]) & (dg > 0.1) & (dg < GEO_MAX_DEPTH_M)
            & np.isfinite(de) & (de > 0))


def _rel_depth_errors(gt_actors: list, actors: list) -> List[float]:
    """(estimated - true) / true depth of each GT actor matched in `actors`."""
    return [(float(actors[j]["depth_m"]) - float(gt_actors[i]["depth_m"]))
            / max(float(gt_actors[i]["depth_m"]), 1e-3) for i, j, _ in _match_actors(gt_actors, actors)]


def _inspect_sample(batch: dict, i: int, cfg: Config, parts: Pipeline2,
                    cache_dir: Optional[str], calib: Optional[dict] = None
                    ) -> Tuple[dict, list, list]:
    """inspect_geometry's row for one sample and its figure tiles; with
    `calib` (the calibrations' constants) also row["variants"] and that
    figure's tiles (_inspect_variants)."""
    gt = scene_from_carla_batch(batch, i, cfg, parts)
    est = scene_from_carla_batch_estimated(batch, i, cfg, parts, cache_dir)
    dg, de = gt.parsed["depth_map"], np.asarray(est.parsed["depth_map"], np.float64)
    lg, le = gt.parsed["label_map"], est.parsed["label_map"]
    ok = _depth_ok(dg, de, lg)
    row = {"sample": batch["sample_name"][i], "depth_px": int(ok.sum())}
    if ok.any():
        r = de[ok] / dg[ok]
        s = float(np.median(r))
        row.update(depth_scale=s, depth_absrel=float(np.mean(np.abs(r - 1.0))),
                   depth_absrel_scaled=float(np.mean(np.abs(r / s - 1.0))),
                   depth_delta1=float(np.mean(np.maximum(r, 1.0 / r) < 1.25)))
    for k, v in GEO_IOU_CLASSES.items():
        a, b = lg == v, le == v
        row[f"inter_{k}"], row[f"union_{k}"] = int((a & b).sum()), int((a | b).sum())
    for kind in ("persons", "vehicles"):
        G, E = getattr(gt, kind), getattr(est, kind)
        m = _match_actors(G, E)
        row.update({f"{kind}_gt": len(G), f"{kind}_est": len(E), f"{kind}_matched": len(m),
                    f"{kind}_depth_err": [float(E[j]["depth_m"]) - float(G[i]["depth_m"])
                                          for i, j, _ in m],
                    f"{kind}_depth_rel": [(float(E[j]["depth_m"]) - float(G[i]["depth_m"]))
                                          / max(float(G[i]["depth_m"]), 1e-3) for i, j, _ in m],
                    f"{kind}_pos_err": [float(np.linalg.norm(np.asarray(E[j]["position_3d"], float)
                                                             - np.asarray(G[i]["position_3d"], float)))
                                        for i, j, _ in m]})
    move = _move_from_batch(batch, i, cfg)
    tgt = _to_uint8(batch["tgt_rgb"][i])
    rg = render_provenance(gt, move, with_outside=True)
    cg, hg = rg[:2]
    seen = (rg[3] == 0) & (rg[5] == 0)        # not sky, not outside the source frustum
    ce, he = render_provenance(est, move)[:2]
    both = (hg == 0) & (he == 0)
    row.update(hole_gt=float((hg > 0).mean()), hole_est=float((he > 0).mean()),
               both_px=int(both.sum()))
    if both.any():
        for side, c in (("gt", cg), ("est", ce)):
            mse = float(np.mean((c[both].astype(np.float64) - tgt[both]) ** 2))
            row[f"coarse_psnr_{side}"] = 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-10))
    tiles = [gt.image, _depth_rgb(dg), _depth_rgb(de), _LABEL_RGB[np.clip(lg, 0, 7)],
             _LABEL_RGB[np.clip(le, 0, 7)], cg, ce, tgt]
    vtiles = []
    if calib is not None:
        row["variants"], vtiles = _inspect_variants(batch, i, cfg, parts, gt, est, move, tgt,
                                                    {"gt": (cg, hg), "est": (ce, he)}, calib, ok,
                                                    row.get("depth_scale"), seen)
    return row, tiles, vtiles


# PARTIAL ORACLES AND DEPTH CALIBRATIONS (2026-10-31, plan Week 2 C). The
# estimated scene's coarse render loses 4.2 dB against the ground truth's (val:
# 20.34 -> 16.18 where both render), and the depth scale is only part of it:
# the best-scaled third of frames still loses 3.4 dB. So before anything is
# retrained, each frame is rendered again with ONE thing at a time taken from
# the ground truth, and with each calibration a real photo could use:
#   est                the estimators' scene, at the depth model's own scale
#   scale_oracle       est with depth divided by the frame's true scale (median
#                      est / GT): the most any one-factor calibration can buy
#   scale_global       est / one factor fitted on the training towns
#   scale_ruler        est, people as rulers (ruler_heights; the person height
#                      fitted on the training towns)
#   scale_height       est at a FIXED camera height (the training towns' median)
#   scale_height_true  est at the frame's TRUE camera height (the ground fitted
#                      to GT depth): a rig whose height is known
#   labels_gt          scale_oracle's depth with the GT labels and instances: what
#                      is left is the depth's SHAPE (edges, flying pixels)
#   depth_gt           GT depth with the estimators' labels and instances: what
#                      is left is the labels and instances
#   gt                 the ground truth's scene
# A calibration that finds nothing to measure (no ground, nobody standing) is
# applied as calibrate_depth would: the next method, else none, and counted.
# Every variant is scored on the pixels ALL of them render (one pixel set per
# frame, so no variant gains by leaving holes): the whole frame, and the
# target's people and vehicles (tgt_seg).
GEO_VARIANTS = ("est", "scale_oracle", "scale_global", "scale_ruler", "scale_height",
                "scale_height_true", "labels_gt", "depth_gt", "gt")

# THE DEPTH'S SHAPE (2026-11-01, plan Week 2 C). Job 3801 read the variants
# above by the declared rule: the scale is worth 1.3 dB (the ruler, the best
# calibration a photo can use, takes 0.6 of it), the labels 0.2, the depth's
# shape 2.6 -- of which the large Depth Anything buys 0.2 -- and the renders
# show why: the model's depth is smooth across every occlusion edge, so the
# points there land between the two surfaces and smear over what the move
# uncovers. These variants split the shape loss and try the declared fix, the
# edge-aware point filter:
#   remap           est through a depth-dependent factor fitted on the training
#                   towns (_fit_calibration's depth_remap: the median true / est
#                   ratio per est-depth bin): what a non-constant scale buys
#                   over scale_global
#   lowfreq_oracle  scale_oracle's depth times the TRUE ratio smoothed over
#                   GEO_LOWFREQ_SIGMA px: the shape right at the scale of
#                   regions, the edges and fine detail still the model's. Its
#                   gain over scale_oracle is the smooth part of the shape loss
#   edge_oracle     scale_oracle with the pixels the model gets more than
#                   GEO_EDGE_ORACLE_REL wrong left out of the lift: the most a
#                   point filter could buy
#   ruler_edge<T>   scale_ruler with the depth edges at --depth_edge_tau T left
#                   out (depth_edges): the deployable filter, one per --edge_taus
#                   (2026-11-10: global_edge<T> / est_edge<T> instead when
#                   --edge_base puts the filter on another calibration)
# A variant that leaves pixels out has holes where the others render. So every
# variant's holes are filled the same naive way (_fill_holes, Telea
# inpainting), and it is scored twice: on the pixels every GEO_VARIANTS render
# draws (the 31 Oct set: those variants have no holes there, so their numbers
# do not move), and on every pixel the source could have seen -- not outside
# its frustum, not sky -- which adds the ground truth's disocclusions, where
# the smears land ("fill" columns). "streak" is the share of those
# disocclusions a variant paints over.
GEO_SHAPE_VARIANTS = ("remap", "lowfreq_oracle", "edge_oracle")
GEO_EDGE_TAUS = (0.005, 0.01, 0.02)
GEO_LOWFREQ_SIGMA = 16.0
GEO_EDGE_ORACLE_REL = 0.25
# The depth the edge variants filter (2026-11-10, --edge_base): the ruler's
# (ruler_edge<T>, as since 1 Nov), the global factor's (global_edge<T>) or the
# model's own (est_edge<T>: a fine-tuned model may need no calibration). auto:
# whichever of the three leaves the least scale error on the --fit_split frames
# (_auto_edge_base), so the choice is made on the training towns, never on the
# split under inspection.
GEO_EDGE_BASES = ("ruler", "global", "est", "auto")
_EDGE_BASE_VARIANT = {"ruler": "scale_ruler", "global": "scale_global", "est": "est"}
_EDGE_PREFIX = {"scale_ruler": "ruler_edge", "scale_global": "global_edge", "est": "est_edge"}


def _edge_variant(tau: float, base: str = "scale_ruler") -> str:
    return f"{_EDGE_PREFIX[base]}{tau:g}"


def _auto_edge_base(fit: dict) -> Tuple[str, str]:
    """(the edge base, why): none / global / ruler (deployed: the global factor
    where nobody can be measured), whichever leaves the smallest median scale
    error on the fit frames; a tie goes to the simpler."""
    r = fit["scale_err_left"]
    cand = [("est", r.get("none")), ("scale_global", r.get("global")),
            ("scale_ruler", r.get("ruler_deployed"))]
    cand = [(b, x["median"]) for b, x in cand if x and x.get("median") is not None]
    base = min(cand, key=lambda c: c[1])[0]
    return base, (f"auto: the least median scale error left on the {fit['n_samples']} "
                  f"{fit['split']} frames (" + ", ".join(f"{b} {m:.3f}" for b, m in cand) + ")")


def _edge_taus_arg(s: str) -> Tuple[float, ...]:
    """--edge_taus: comma-separated positive numbers, or 'none'."""
    if s.strip().lower() == "none":
        return ()
    try:
        taus = tuple(float(x) for x in s.split(",") if x.strip())
    except ValueError:
        taus = ()
    if not taus or any(not t > 0 for t in taus):
        raise argparse.ArgumentTypeError(f"--edge_taus wants positive numbers like "
                                         f"0.005,0.01 (or none), got {s!r}")
    return taus


def _variant_names(calib: dict) -> Tuple[str, ...]:
    """Every variant inspect_geometry may render, in table order."""
    base = calib.get("edge_base") or "scale_ruler"
    return (GEO_VARIANTS + GEO_SHAPE_VARIANTS
            + tuple(_edge_variant(t, base) for t in calib.get("edge_taus") or ()))


def _variant_tiles(calib: dict) -> Tuple[str, ...]:
    """inspect_variants.png's columns (before the target): the model's scene, the
    deployable fixes, and the oracles that bracket them."""
    taus = list(calib.get("edge_taus") or ())
    mid = ((_edge_variant(sorted(taus)[len(taus) // 2], calib.get("edge_base") or "scale_ruler"),)
           if taus else ())
    return ("est", "scale_ruler") + mid + ("scale_oracle", "lowfreq_oracle", "depth_gt", "gt")


def _fill_holes(c: np.ndarray, h: np.ndarray) -> np.ndarray:
    """A coarse render with its holes inpainted (Telea, 5 px): the naive
    filler every variant gets, so a hole and a smear are scored alike."""
    m = (np.asarray(h) > 0).astype(np.uint8)
    return cv2.inpaint(c, m, 5, cv2.INPAINT_TELEA) if m.any() else c


def _lowfreq_oracle(d: np.ndarray, dg: np.ndarray, ok: np.ndarray,
                    sigma: float = GEO_LOWFREQ_SIGMA) -> np.ndarray:
    """d times the true / d ratio smoothed over `sigma` px (normalised
    convolution of the log ratio over the `ok` pixels): the right shape at the
    scale of regions, the edges and fine detail still d's."""
    lr = np.where(ok, np.log(np.clip(dg, 0.1, None) / np.clip(d, 0.1, None)), 0.0)
    w = cv2.GaussianBlur(ok.astype(np.float64), (0, 0), sigma)
    r = cv2.GaussianBlur(lr.astype(np.float64), (0, 0), sigma) / np.maximum(w, 1e-6)
    r = np.where(w > 1e-3, r, 0.0)
    return np.clip(d * np.exp(r), 0.1, 100.0).astype(np.float32)


def _apply_remap(d: np.ndarray, lut: dict) -> np.ndarray:
    """Predicted depth through _fit_calibration's depth_remap (flat beyond its
    bins)."""
    r = np.interp(np.log(np.clip(d, 0.1, None)), lut["log_est_m"], lut["log_ratio"])
    return np.clip(d * np.exp(r), 0.1, 100.0).astype(np.float32)


def _inspect_variants(batch: dict, i: int, cfg: Config, parts: Pipeline2, gt: SceneAssets,
                      est: SceneAssets, move: CameraMove, tgt: np.ndarray, renders: dict,
                      calib: dict, ok: np.ndarray, s_true: Optional[float],
                      seen: Optional[np.ndarray] = None) -> Tuple[dict, list]:
    """One frame's variants (GEO_VARIANTS, GEO_SHAPE_VARIANTS and the
    ruler_edge ones; see above): {name: scores}, and figure tiles. `seen`: the
    pixels the source could have seen (the fill columns' set)."""
    parser = parts.parser
    dg = np.asarray(gt.parsed["depth_map"], np.float32)
    lg, ig = gt.parsed["label_map"], gt.parsed["instance_map"]
    de = np.asarray(est.parsed["depth_map"], np.float32)
    le, ie = est.parsed["label_map"], est.parsed["instance_map"]
    ce = np.asarray(est.parsed.get("confidence", np.ones_like(de)), np.float32)
    scaled = lambda k: np.clip(de * k, 0.1, 100.0).astype(np.float32)
    usable = lambda k: k is not None and 0.25 <= k <= 4.0      # calibrate_depth's bounds
    G, R, H = calib.get("global_scale"), calib.get("ruler_m"), calib.get("camera_height")
    fallback = (1.0 / G) if G else 1.0
    maps, info, edges = {}, {}, {}
    if s_true:
        maps["scale_oracle"] = (scaled(1.0 / s_true), le, ie, ce)
        maps["labels_gt"] = (scaled(1.0 / s_true), lg, ig, ce)
        info["scale_oracle"] = {"factor": 1.0 / s_true}
    if G:
        maps["scale_global"] = (scaled(1.0 / G), le, ie, ce)
        info["scale_global"] = {"factor": 1.0 / G}
    if R:
        hs = ruler_heights(de, le, ie, cfg.focal_length)
        k = R / float(np.median(hs)) if hs else None
        info["scale_ruler"] = {"factor": k if usable(k) else fallback, "people": len(hs),
                               "fell_back": not usable(k)}
        maps["scale_ruler"] = (scaled(info["scale_ruler"]["factor"]), le, ie, ce)
    ground_est = parser.ground_height(de, le)
    for name, h in (("scale_height", H), ("scale_height_true", parser.ground_height(dg, lg))):
        if name == "scale_height" and not H:
            continue
        k = h / ground_est if (h and ground_est) else None
        info[name] = {"factor": k if usable(k) else 1.0, "fell_back": not usable(k),
                      "height_m": h, "ground_est_m": ground_est}
        maps[name] = (scaled(info[name]["factor"]), le, ie, ce)
    maps["depth_gt"] = (dg, le, ie, np.ones_like(dg))
    # The depth's shape (2026-11-01).
    if calib.get("depth_remap"):
        maps["remap"] = (_apply_remap(de, calib["depth_remap"]), le, ie, ce)
    if s_true:
        d_so = maps["scale_oracle"][0]
        maps["lowfreq_oracle"] = (_lowfreq_oracle(d_so, dg, ok), le, ie, ce)
        maps["edge_oracle"] = (d_so, le, ie, ce)
        edges["edge_oracle"] = ok & (np.abs(np.log(d_so / np.clip(dg, 0.1, None)))
                                     > math.log1p(GEO_EDGE_ORACLE_REL))
    base = calib.get("edge_base") or "scale_ruler"
    bmap = (de, le, ie, ce) if base == "est" else maps.get(base)
    if bmap is not None:
        for t in calib.get("edge_taus") or ():
            name = _edge_variant(t, base)
            maps[name] = bmap
            edges[name] = depth_edges(bmap[0], t)
            b = info.get(base, {})
            info[name] = {"factor": b.get("factor", 1.0), "fell_back": b.get("fell_back", False)}
    for name, e in edges.items():
        info.setdefault(name, {})["edge_frac"] = float(e.mean())
    scenes = {"est": est, "gt": gt}
    for name, (d, lab, ins, conf) in maps.items():
        parsed = {"depth_map": d, "label_map": lab, "instance_map": ins, "confidence": conf}
        if name in edges:
            parsed["depth_edges"] = edges[name]
        scenes[name] = _assemble(parts, parsed, gt.image, cfg)
        renders[name] = render_provenance(scenes[name], move)[:2]
    common = np.logical_and.reduce([h == 0 for k, (_c, h) in renders.items() if k in GEO_VARIANTS])
    regions = {"all": common}
    seen = np.ones_like(common) if seen is None else np.asarray(seen, bool)
    disocc = seen & (renders["gt"][1] > 0)       # what the move uncovers: GT has nothing there
    regions.update(fill_all=seen)
    if batch.get("tgt_seg") is not None:
        ts = batch["tgt_seg"][i, 0].numpy()
        regions.update(person=common & (ts == 1), vehicle=common & (ts == 2),
                       fill_person=seen & (ts == 1))
    out = {}
    for name in _variant_names(calib):
        if name not in scenes:
            continue
        c, h = renders[name]
        filled = _fill_holes(c, h)
        v = {"hole": float((h > 0).mean()), **info.get(name, {})}
        for rg, m in regions.items():
            v[f"px_{rg}"] = int(m.sum())
            if m.any():
                v[f"sse_{rg}"] = float(((filled[m].astype(np.float64) - tgt[m]) ** 2).sum())
        if disocc.any():
            v["streak"] = float(((h == 0) & disocc).sum() / disocc.sum())
        if name not in ("gt", "depth_gt") and ok.any():
            d = np.asarray(scenes[name].parsed["depth_map"], np.float64)
            v["scale"] = float(np.median(d[ok] / dg[ok]))
        for kind in ("persons", "vehicles"):
            v[f"{kind}_depth_rel"] = _rel_depth_errors(getattr(gt, kind), getattr(scenes[name], kind))
        out[name] = v
    return out, [renders[k][0] for k in _variant_tiles(calib) if k in renders] + [tgt]


def _summarise_variants(rows: List[dict], base: str = "scale_ruler") -> Optional[dict]:
    """Per variant over the frames: pooled PSNR on each frame's common pixels
    (whole frame, people, vehicles), the paired per-frame difference from est
    with a 95% bootstrap CI, the share of the est -> gt gap it closes, holes,
    the remaining scale error (|log scale|, median and p90) and the people's /
    vehicles' relative depth error (signed median and median |.|). Since
    2026-11-01 also, on the pixels the source could have seen with every hole
    filled alike (fill_*): pooled PSNR, the paired difference from
    scale_ruler (the deployable baseline the edge filter adds to) with its CI,
    the share of disocclusions painted over (streak) and the share of the
    photo left out as depth edges. Since 2026-11-10, when the edge variants
    filter another depth than the ruler's (`base`, --edge_base), the paired
    fill difference from that base too (vs_base_fill)."""
    have = [r["variants"] for r in rows if r.get("variants")]
    if not have:
        return None

    def pooled(name, rg):
        vs = [v[name] for v in have if name in v and f"sse_{rg}" in v[name]]
        px, sse = sum(x[f"px_{rg}"] for x in vs), sum(x[f"sse_{rg}"] for x in vs)
        return 10.0 * math.log10(255.0 ** 2 * 3 * px / sse) if px and sse > 0 else None

    def frame_psnr(v, name, rg="all"):
        x = v.get(name) or {}
        return (10.0 * math.log10(255.0 ** 2 * 3 * x[f"px_{rg}"] / x[f"sse_{rg}"])
                if x.get(f"px_{rg}") and x.get(f"sse_{rg}", 0) > 0 else None)

    def paired(name, ref, rg):
        d, g = [], []
        for k, v in enumerate(have):
            a, b = frame_psnr(v, ref, rg), frame_psnr(v, name, rg)
            if a is not None and b is not None:
                d.append(b - a)
                g.append(k)
        return _cluster_bootstrap_ci(d, g) if d else (None, None, None)

    med = lambda xs: float(np.median(xs)) if xs else None
    mean = lambda xs: float(np.mean(xs)) if xs else None
    p_est, p_gt = pooled("est", "all"), pooled("gt", "all")
    names = []
    for v in have:
        names += [k for k in v if k not in names]
    out = {}
    for name in names:
        vs = [v[name] for v in have if name in v]
        m, lo, hi = paired(name, "est", "all")
        fm, flo, fhi = paired(name, "scale_ruler", "fill_all")
        logs = [abs(math.log(x["scale"])) for x in vs if x.get("scale")]
        e = {"n": len(vs), "hole": float(np.mean([x["hole"] for x in vs])),
             "psnr": pooled(name, "all"), "psnr_person": pooled(name, "person"),
             "psnr_vehicle": pooled(name, "vehicle"), "vs_est": m, "vs_est_ci": [lo, hi],
             "gap_closed": (None if None in (p_est, p_gt, pooled(name, "all")) or p_gt == p_est
                            else (pooled(name, "all") - p_est) / (p_gt - p_est)),
             "scale_err_median": med(logs),
             "scale_err_p90": float(np.percentile(logs, 90)) if logs else None,
             "fell_back": sum(1 for x in vs if x.get("fell_back")),
             "psnr_fill": pooled(name, "fill_all"), "psnr_fill_person": pooled(name, "fill_person"),
             "vs_ruler_fill": fm, "vs_ruler_fill_ci": [flo, fhi],
             "streak": mean([x["streak"] for x in vs if "streak" in x]),
             "edge_frac": mean([x["edge_frac"] for x in vs if "edge_frac" in x])}
        if base != "scale_ruler":
            bm, blo, bhi = paired(name, base, "fill_all")
            e["vs_base_fill"], e["vs_base_fill_ci"] = bm, [blo, bhi]
        for kind in ("persons", "vehicles"):
            rel = [r for x in vs for r in x[f"{kind}_depth_rel"]]
            e[f"{kind}_depth_rel_median"] = med(rel)
            e[f"{kind}_depth_relabs_median"] = med([abs(r) for r in rel])
        out[name] = e
    return out


def _fit_iter(data_dir: str, cfg: Config, n: int, split: str):
    """_val_iter over n samples spread evenly across `split` -- in name order a
    cap would keep the first town only."""
    names = [p.name for p in CARLADataset(data_dir, cfg, split=split, val_split=cfg.val_split,
                                          lean=True).samples]
    if 0 < n < len(names):
        names = [names[k] for k in sorted(set(np.linspace(0, len(names) - 1, n).round()
                                              .astype(int).tolist()))]
    yield from _val_iter(data_dir, cfg, 0, split, samples=names)


def _fit_calibration(data_dir: str, cfg: Config, split: str, n: int,
                     cache_dir: Optional[str]) -> dict:
    """The constants the calibrations need, fitted on `split` (the training
    towns -- never the split under inspection):
      global_scale     the depth model's median scale, est / GT
                       (Config.real_depth_global_scale);
      ruler_m          the person height that makes the ruler unbiased: per
                       frame, the median ruler's height with the frame's true
                       scale divided out, then the median over frames
                       (Config.real_depth_ruler_m);
      camera_height_m  the median true camera height (the ground fitted to GT
                       depth): what a fixed --camera_height assumes;
      depth_remap      (2026-11-01) a depth-dependent factor: the median true /
                       est ratio in each est-depth bin (GEO_REMAP_BINS), over
                       GEO_REMAP_PER_FRAME pixels a frame -- inspect_geometry's
                       remap variant (_apply_remap).
    And, on these frames, the scale error each leaves (|log scale|: median,
    p90) -- in-sample, so the inspected split's variants are the real test.
    ruler_deployed (2026-11-10): the ruler as eval_all runs it, the global
    factor on the frames it cannot measure (the ruler row leaves those out);
    --edge_base auto compares it with none and global."""
    rows, pairs = [], []
    failures = _FailureTracker("inspect_geometry --fit_split")
    for batch, i, parts in _fit_iter(data_dir, cfg, n, split):
        name = batch["sample_name"][i]
        try:
            src = ((batch["src_rgb"][i].permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).astype(np.uint8)
            est = _estimated_parse(parts, src, cfg, name, cache_dir)
            dg = batch["src_depth"][i, 0].numpy().astype(np.float64)
            lg = batch["src_seg"][i, 0].numpy().astype(np.int32)
            de = np.asarray(est["depth_map"], np.float64)
            ok = _depth_ok(dg, de, lg)
            if not ok.any():
                continue
            hs = ruler_heights(de, est["label_map"], est["instance_map"], cfg.focal_length)
            idx = np.flatnonzero(ok)
            if len(idx) > GEO_REMAP_PER_FRAME:
                idx = np.random.default_rng(len(rows)).choice(idx, GEO_REMAP_PER_FRAME,
                                                               replace=False)
            x = np.log(de.ravel()[idx])
            pairs.append(np.stack([x, np.log(dg.ravel()[idx]) - x], axis=1))
            rows.append({"sample": name, "scale": float(np.median(de[ok] / dg[ok])),
                         "ruler_median_m": float(np.median(hs)) if hs else None,
                         "ruler_people": len(hs),
                         "height_true_m": parts.parser.ground_height(dg, lg),
                         "ground_est_m": parts.parser.ground_height(de, est["label_map"])})
        except Exception as e:                                   # noqa: BLE001
            failures.record(name, e)
            continue
        failures.succeeded()
    if not rows:
        failures.raise_summary(f"inspect_geometry --fit_split {split} measured no sample")
    med = lambda xs: float(np.median(xs)) if xs else None
    G = med([r["scale"] for r in rows])
    R = med([r["ruler_median_m"] / r["scale"] for r in rows if r["ruler_median_m"]])
    H = med([r["height_true_m"] for r in rows if r["height_true_m"]])

    def left(pairs):
        logs = [abs(math.log(r["scale"] * k)) for r, k in pairs if k and k > 0]
        return {"n": len(logs), "median": med(logs),
                "p90": float(np.percentile(logs, 90)) if logs else None}
    usable = lambda k: k is not None and 0.25 <= k <= 4.0      # calibrate_depth's bounds

    def deployed(r):
        """The ruler as eval_all runs it: the global factor where it measures nobody."""
        k = R / r["ruler_median_m"] if (R and r["ruler_median_m"]) else None
        return k if usable(k) else (1.0 / G if G else 1.0)
    resid = {"none": left((r, 1.0) for r in rows),
             "global": left((r, 1.0 / G) for r in rows),
             "ruler": left((r, R / r["ruler_median_m"]) for r in rows if R and r["ruler_median_m"]),
             "ruler_deployed": left((r, deployed(r)) for r in rows),
             "height_fixed": left((r, H / r["ground_est_m"]) for r in rows
                                  if H and r["ground_est_m"]),
             "height_true": left((r, r["height_true_m"] / r["ground_est_m"]) for r in rows
                                 if r["height_true_m"] and r["ground_est_m"])}
    lut = _remap_lut(pairs)
    if lut:
        # per frame: |median of (log est + remap) - log true| over its sampled pixels
        logs = [abs(float(np.median(np.interp(q[:, 0], lut["log_est_m"], lut["log_ratio"])
                                    - q[:, 1]))) for q in pairs]
        resid["remap"] = {"n": len(logs), "median": med(logs),
                          "p90": float(np.percentile(logs, 90))}
    return {"split": split, "n_samples": len(rows), "global_scale": G, "ruler_m": R,
            "camera_height_m": H, "ruler_frames": sum(1 for r in rows if r["ruler_median_m"]),
            "depth_remap": lut, "scale_err_left": resid, "rows": rows}


GEO_REMAP_BINS = np.linspace(0.0, math.log(120.0), 41)    # est depth 1-120 m, log-spaced
GEO_REMAP_MIN_PX = 200                                     # a bin needs this many pixels
GEO_REMAP_PER_FRAME = 4000


def _remap_lut(pairs: List[np.ndarray]) -> Optional[dict]:
    """_fit_calibration's depth_remap from (log est, log true - log est) pixel
    pairs: per GEO_REMAP_BINS bin with GEO_REMAP_MIN_PX pixels, the median of
    each; None with fewer than two such bins."""
    if not pairs:
        return None
    a = np.concatenate(pairs)
    b = np.digitize(a[:, 0], GEO_REMAP_BINS) - 1
    xs, ys, ns = [], [], []
    for k in range(len(GEO_REMAP_BINS) - 1):
        m = b == k
        if int(m.sum()) >= GEO_REMAP_MIN_PX:
            xs.append(float(np.median(a[m, 0])))
            ys.append(float(np.median(a[m, 1])))
            ns.append(int(m.sum()))
    return {"log_est_m": xs, "log_ratio": ys, "n_px": ns} if len(xs) >= 2 else None


def _depth_rgb(d: np.ndarray) -> np.ndarray:
    """Depth as an RGB tile on one fixed scale (inverse depth, 1-80 m), so a
    scale error shows as a colour shift."""
    inv = np.clip((1.0 / np.clip(np.asarray(d, np.float64), 1.0, GEO_MAX_DEPTH_M) - 1.0 / GEO_MAX_DEPTH_M)
                  / (1.0 - 1.0 / GEO_MAX_DEPTH_M), 0.0, 1.0)
    return cv2.cvtColor(cv2.applyColorMap((inv * 255).astype(np.uint8), cv2.COLORMAP_MAGMA),
                        cv2.COLOR_BGR2RGB)


def _summarise_geometry(rows: List[dict]) -> dict:
    med = lambda xs: float(np.median(xs)) if xs else None
    have = [r for r in rows if "depth_scale" in r]
    out = {"n_samples": len(rows),
           "depth": {"scale_median": med([r["depth_scale"] for r in have]),
                     "scale_iqr": ([float(np.percentile([r["depth_scale"] for r in have], q))
                                    for q in (25, 75)] if have else None),
                     "absrel": med([r["depth_absrel"] for r in have]),
                     "absrel_scaled": med([r["depth_absrel_scaled"] for r in have]),
                     "delta1": med([r["depth_delta1"] for r in have])},
           "label_iou": {k: (sum(r[f"inter_{k}"] for r in rows) / u
                             if (u := sum(r[f"union_{k}"] for r in rows)) else None)
                         for k in GEO_IOU_CLASSES}}
    for kind in ("persons", "vehicles"):
        g, e, m = (sum(r[f"{kind}_{x}"] for r in rows) for x in ("gt", "est", "matched"))
        de = [x for r in rows for x in r[f"{kind}_depth_err"]]
        dr = [x for r in rows for x in r[f"{kind}_depth_rel"]]
        pe = [x for r in rows for x in r[f"{kind}_pos_err"]]
        out[kind] = {"gt": g, "est": e, "matched": m, "recall": m / g if g else None,
                     "precision": m / e if e else None,
                     "depth_err_median_m": med(de), "depth_abs_err_median_m": med([abs(x) for x in de]),
                     "depth_rel_median": med(dr), "pos_err_median_m": med(pe)}
    ps = [r for r in rows if "coarse_psnr_gt" in r]
    out["coarse"] = {"hole_gt": float(np.mean([r["hole_gt"] for r in rows])) if rows else None,
                     "hole_est": float(np.mean([r["hole_est"] for r in rows])) if rows else None,
                     "psnr_gt": float(np.mean([r["coarse_psnr_gt"] for r in ps])) if ps else None,
                     "psnr_est": float(np.mean([r["coarse_psnr_est"] for r in ps])) if ps else None}
    return out


def _tile_grid(path: Path, grid: list, names: Tuple[str, ...]):
    """Rows of 192 px tiles under a header naming the columns."""
    head = np.full((24, grid[0].shape[1], 3), 255, np.uint8)
    for k, name in enumerate(names):
        cv2.putText(head, name, (k * 192 + 6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([head] + grid, axis=0), cv2.COLOR_RGB2BGR))


def inspect_geometry(data_dir: str, output_dir: str, cfg: Optional[Config] = None,
                     split: str = "val", n_samples: int = 200, n_figure: int = 6,
                     geometry_cache: Optional[str] = None,
                     camera_height: Optional[float] = None, ruler_m: Optional[float] = None,
                     global_scale: Optional[float] = None, fit_split: Optional[str] = None,
                     fit_n: int = 300, variants: bool = True,
                     depth_model: Optional[str] = None, seg_model: Optional[str] = None,
                     edge_taus: Tuple[float, ...] = GEO_EDGE_TAUS, edge_base: str = "ruler",
                     depth_crossfit: Optional[str] = None) -> dict:
    """Where the estimated scene goes wrong, against the ground truth of the
    same frames (see GEO_IOU_CLASSES above). Writes <output_dir>/
    inspect_geometry.json (per sample + summary) and inspect_geometry.png
    (rows: photo, GT / estimated depth, GT / estimated labels, GT / estimated
    coarse render, the real target).

    2026-10-31: with `variants` (the default) every frame is also rendered as
    each of GEO_VARIANTS -- partial oracles and depth calibrations, scored on
    one pixel set -- into summary["variants"] and inspect_variants.png. The
    calibrations' constants come from the arguments (camera_height, ruler_m,
    global_scale), else from `fit_split` (the training towns, fit_n frames
    spread over them: _fit_calibration), else the ruler uses
    Config.person_height_m and the global / fixed-height variants are skipped.
    The est rows always keep the depth model's own scale: a calibration is a
    variant here, never the baseline (until 31 Oct --camera_height rescaled
    them). depth_model / seg_model swap the estimators (their cache is apart).
    2026-11-01: the depth-shape variants (GEO_SHAPE_VARIANTS; remap needs
    `fit_split`) and one ruler_edge variant per `edge_taus`, with the fill
    columns that score them (see THE DEPTH'S SHAPE above).
    2026-11-10: depth_crossfit, the depth model fine-tuned on the training
    towns and cross-fitted by town (Config.depth_crossfit_dir): the fit frames
    get depth from the folds that never saw their towns, the inspected split
    from all/. edge_base: the calibration the edge variants filter
    (GEO_EDGE_BASES; auto picks it on the fit frames)."""
    import copy
    if edge_base not in GEO_EDGE_BASES:
        raise ValueError(f"edge_base must be one of {GEO_EDGE_BASES}, got {edge_base!r}")
    if edge_base == "auto" and not fit_split:
        raise ValueError("edge_base='auto' picks on the fit frames: give fit_split")
    if depth_crossfit and depth_model:
        raise ValueError("depth_crossfit and depth_model both choose the depth model: give one")
    cfg = copy.copy(cfg or Config())
    if depth_model:
        cfg.depth_model_id = depth_model
    if depth_crossfit:
        sig = crossfit_signature(depth_crossfit)        # refuses an unfinished folder
        cfg.depth_crossfit_dir = depth_crossfit
        log.info(f"depth: {sig['base']} fine-tuned, cross-fitted by town -- folds "
                 + ", ".join(f"{k} {v}" for k, v in sig["folds"].items()))
    if seg_model:
        cfg.seg_model_id = seg_model
    cfg.real_camera_height_m = cfg.real_depth_ruler_m = cfg.real_depth_global_scale = None
    cfg.real_depth_edge_tau = None
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fit = _fit_calibration(data_dir, cfg, fit_split, fit_n, geometry_cache) if fit_split else None
    calib = None
    if variants:
        pick = lambda given, key: (given, "argument") if given is not None else (
            ((fit or {}).get(key), "fit on " + fit_split) if (fit or {}).get(key) is not None
            else (None, None))
        (G, gs), (R, rs), (H, hs) = (pick(global_scale, "global_scale"), pick(ruler_m, "ruler_m"),
                                     pick(camera_height, "camera_height_m"))
        if R is None:
            R, rs = float(cfg.person_height_m), "Config.person_height_m"
        base, base_from = ((_auto_edge_base(fit) if fit else ("scale_ruler", None))
                           if edge_base == "auto"
                           else (_EDGE_BASE_VARIANT[edge_base], "argument"))
        if base == "scale_global" and G is None and edge_taus:
            log.warning("--edge_base global without a global scale (--depth_global_scale or "
                        "--fit_split): no edge variants")
        calib = {"global_scale": G, "ruler_m": R, "camera_height": H,
                 "from": {"global_scale": gs, "ruler_m": rs, "camera_height": hs},
                 "edge_taus": [float(t) for t in edge_taus],
                 "edge_base": base, "edge_base_from": base_from,
                 "depth_remap": (fit or {}).get("depth_remap")}
    rows, grid, vgrid = [], [], []
    failures = _FailureTracker("inspect_geometry")
    for batch, i, parts in _val_iter(data_dir, cfg, n_samples, split):
        try:
            row, tiles, vtiles = _inspect_sample(batch, i, cfg, parts, geometry_cache, calib)
        except Exception as e:                                   # noqa: BLE001
            failures.record(batch["sample_name"][i], e)
            continue
        failures.succeeded()
        rows.append(row)
        if len(grid) < n_figure:
            grid.append(np.concatenate([cv2.resize(t, (192, 192), interpolation=cv2.INTER_AREA)
                                        for t in tiles], axis=1))
            if vtiles:
                vgrid.append(np.concatenate([cv2.resize(t, (192, 192), interpolation=cv2.INTER_AREA)
                                             for t in vtiles], axis=1))
    if not rows:
        failures.raise_summary("inspect_geometry scored no sample")
    s = _summarise_geometry(rows)
    if calib is not None:
        s["variants"] = _summarise_variants(rows, calib.get("edge_base") or "scale_ruler")
    out = {"geometry": geometry_tag(cfg), **_run_stamp(), "split": split, "summary": s,
           "calibration": calib, "fit": fit, "rows": rows}
    (out_dir / "inspect_geometry.json").write_text(json.dumps(out, indent=2))
    if grid:
        _tile_grid(out_dir / "inspect_geometry.png", grid,
                   ("photo", "GT depth", "est depth", "GT labels", "est labels", "GT coarse",
                    "est coarse", "target"))
    if vgrid and len({g.shape[1] for g in vgrid}) == 1:
        _tile_grid(out_dir / "inspect_variants.png", vgrid,
                   tuple(k for k in _variant_tiles(calib) if k in rows[0]["variants"]) + ("target",))
    f = lambda v, p=2: "--" if v is None else f"{v:.{p}f}"
    d, c = s["depth"], s["coarse"]
    log.info("")
    log.info("=" * 88)
    log.info(f"INSPECT GEOMETRY  estimated vs ground truth, {s['n_samples']} {split} samples")
    log.info("=" * 88)
    log.info(f"depth   scale (est / GT, median) {f(d['scale_median'], 3)}  IQR "
             f"{'--' if d['scale_iqr'] is None else '/'.join(f'{x:.3f}' for x in d['scale_iqr'])} | "
             f"AbsRel {f(d['absrel'], 3)}, after the scale {f(d['absrel_scaled'], 3)} | "
             f"delta<1.25 {f(d['delta1'], 3)}")
    log.info("labels  IoU " + ", ".join(f"{k} {f(v, 3)}" for k, v in s["label_iou"].items()))
    for kind in ("persons", "vehicles"):
        a = s[kind]
        log.info(f"{kind:<8}{a['matched']}/{a['gt']} found (recall {f(a['recall'], 3)}, precision "
                 f"{f(a['precision'], 3)}) | depth error median {f(a['depth_err_median_m'])} m "
                 f"(|.| {f(a['depth_abs_err_median_m'])} m, relative {f(a['depth_rel_median'], 3)}) | "
                 f"3D position error median {f(a['pos_err_median_m'])} m")
    log.info(f"coarse  holes GT {f(c['hole_gt'], 3)} vs estimated {f(c['hole_est'], 3)} | PSNR vs "
             f"the target where both render: GT {f(c['psnr_gt'])} dB, estimated {f(c['psnr_est'])} dB")
    if fit:
        r = fit["scale_err_left"]
        log.info("-" * 88)
        log.info(f"FIT on {fit['n_samples']} {fit['split']} frames: global scale "
                 f"{f(fit['global_scale'], 3)} | ruler person {f(fit['ruler_m'], 3)} m "
                 f"({fit['ruler_frames']} frames with a ruler) | camera height median "
                 f"{f(fit['camera_height_m'])} m")
        log.info("  scale error left there (|log|, median / p90): " + ", ".join(
            f"{k} {f(v['median'], 3)}/{f(v['p90'], 3)} (n={v['n']})" for k, v in r.items()))
        lut = fit.get("depth_remap")
        if lut:
            log.info("  depth remap, true / est at est depth: " + ", ".join(
                f"{m:g} m x{math.exp(float(np.interp(math.log(m), lut['log_est_m'], lut['log_ratio']))):.3f}"
                for m in (3, 5, 10, 20, 40, 80)))
    if calib is not None and s.get("variants"):
        log.info("-" * 88)
        log.info("VARIANTS: one thing from the ground truth, or one calibration (see GEO_VARIANTS);")
        log.info(f"  constants: global scale {f(calib['global_scale'], 3)} "
                 f"({calib['from']['global_scale']}), ruler {f(calib['ruler_m'], 3)} m "
                 f"({calib['from']['ruler_m']}), camera height {f(calib['camera_height'])} m "
                 f"({calib['from']['camera_height']})")
        log.info("  coarse PSNR on the pixels every GEO_VARIANTS render draws (the later variants' "
                 "holes there filled alike); vs est = paired per frame, 95% CI")
        log.info(f"  {'variant':18s} {'holes':>5s} {'PSNR':>6s} {'people':>6s} {'vehic.':>6s} "
                 f"{'vs est [95% CI]':>22s} {'gap':>5s} {'|log s|':>7s} {'p90':>5s} "
                 f"{'ppl rel':>7s} {'|.|':>5s} {'veh |.|':>7s} {'fallbk':>6s}")
        for name, e in s["variants"].items():
            ci = e["vs_est_ci"]
            log.info(f"  {name:18s} {f(e['hole'], 3):>5s} {f(e['psnr']):>6s} {f(e['psnr_person']):>6s} "
                     f"{f(e['psnr_vehicle']):>6s} {f(e['vs_est']):>6s} [{f(ci[0])}, {f(ci[1])}] "
                     f"{f(e['gap_closed']):>5s} {f(e['scale_err_median'], 3):>7s} "
                     f"{f(e['scale_err_p90'], 3):>5s} {f(e['persons_depth_rel_median']):>7s} "
                     f"{f(e['persons_depth_relabs_median']):>5s} "
                     f"{f(e['vehicles_depth_relabs_median']):>7s} {e['fell_back']:>6d}")
        log.info("  gap = share of the est -> gt PSNR gap closed; |log s| = scale error left; ppl "
                 "rel = people's signed relative depth error (+ = too far)")
        log.info("-" * 88)
        log.info("DEPTH SHAPE: every hole filled alike (Telea), on the pixels the source could have "
                 "seen (not sky,")
        log.info("  not outside its frustum: the GT render plus its disocclusions); vs ruler = "
                 "paired per frame, 95% CI")
        base = calib.get("edge_base") or "scale_ruler"
        if base != "scale_ruler" or calib.get("edge_base_from") != "argument":
            log.info(f"  the edge variants filter {base}'s depth ({calib.get('edge_base_from')})")
        xb = base != "scale_ruler"
        log.info(f"  {'variant':18s} {'fill':>6s} {'people':>6s} {'vs ruler [95% CI]':>24s} "
                 + (f"{'vs ' + base + ' [95% CI]':>24s} " if xb else "")
                 + f"{'streak':>6s} {'edges':>6s} {'ppl rel':>7s} {'|.|':>5s}")
        for name, e in s["variants"].items():
            ci = e["vs_ruler_fill_ci"]
            bci = e.get("vs_base_fill_ci") or [None, None]
            log.info(f"  {name:18s} {f(e['psnr_fill']):>6s} {f(e['psnr_fill_person']):>6s} "
                     f"{f(e['vs_ruler_fill']):>6s} [{f(ci[0])}, {f(ci[1])}] "
                     + (f"{f(e.get('vs_base_fill')):>9s} [{f(bci[0])}, {f(bci[1])}] " if xb else "")
                     + f"{f(e['streak'], 3):>6s} {f(e['edge_frac'], 3):>6s} "
                     f"{f(e['persons_depth_rel_median']):>7s} {f(e['persons_depth_relabs_median']):>5s}")
        log.info("  streak = share of the GT render's disocclusions a variant paints over; edges = "
                 "share of the photo left out of the lift")
    log.info(f"Wrote {out_dir / 'inspect_geometry.json'}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  RENDER + GENERATE
# ─────────────────────────────────────────────────────────────────────────────
def render_provenance(assets: SceneAssets, move: CameraMove,
                      with_outside: bool = False, with_completed: bool = False) -> tuple:
    """
    Coarse render of the target view, plus the maps that make this project's
    claim measurable:

      hole (H,W) uint8 : 1 where NO observed source geometry reached this
                         pixel -- the provenance channel. Everything the
                         generative prior puts there is invented.
      inst (H,W) int32 : which actor owns each pixel, z-buffer-correct,
                         0 for background.
      sky  (H,W) uint8 : the subset of `hole` that is above the rendered
                         skyline, i.e. sky revealed by the move rather than
                         surface disoccluded by it.
      seg  (H,W) int32 : TARGET-view labels, the conditioning's seg channels.
                         (They used to be the SOURCE view's label map, so 8
                         of the 12 conditioning channels described a
                         different view from the coarse render beside them.)

    with_outside=True appends a sixth map:
      outside (H,W) uint8 : the holes whose viewing ray leaves the source
                         frustum -- never observed from any angle, so the
                         model EXTRAPOLATES there rather than filling in
                         behind something. On carla_data_v4 it is ~24% of the
                         frame against ~5% for disocclusion proper, and it is
                         what grows with the turn angle.

    with_completed=True appends one more (after `outside` when both are asked):
      completed (H,W) uint8 : pixels the amodal front-end painted -- a part of
                         a person the photo showed something in front of
                         (Config.amodal_completer; all zero without one).
                         Not holes: like a vehicle box's unseen faces they are
                         a front-end guess, and this map keeps them labelled.

    hole AND NOT sky is the stratum that carries this project's claim.
    Reporting the two together understates the model badly in one direction
    and flatters it in the other: sky is a large fraction of every hole mask
    (job 63445461: 79.3% hole overall) and it is the easy part -- a flat
    median-sky fill already scores well there, so averaging it in drags the
    measured contribution of the generative prior toward zero.
    """
    renderer = CoarseRenderer(assets.cfg)
    coarse, hole, inst, sky, seg, outside, completed = renderer.render(
        assets.persons, assets.vehicles, assets.background, assets.graph,
        move=move, return_instance_map=True, return_sky_mask=True,
        return_seg=True, return_outside=True, return_completed=True)
    cfg = assets.cfg
    out = (_require_hwc3(coarse, "coarse render", cfg),
           _require_hw(hole, "hole mask", cfg),
           _require_hw(inst, "instance map", cfg),
           _require_hw(sky, "sky mask", cfg),
           _require_hw(seg, "target seg", cfg))
    if with_outside:
        out = out + (_require_hw(outside, "outside mask", cfg),)
    if with_completed:
        out = out + (_require_hw(completed, "completed mask", cfg),)
    return out


def _actor_points(background: dict, aid: int) -> dict:
    """The lifted point cloud restricted to one actor's own observed pixels."""
    ids = background.get("instance_ids")
    if ids is None or len(ids) == 0:
        return {"point_cloud": np.zeros((0, 3), np.float32),
                "colours": np.zeros((0, 3), np.float32)}
    keep = ids == aid
    out = {"point_cloud": background["point_cloud"][keep],
           "colours": background["colours"][keep],
           "instance_ids": ids[keep]}
    if background.get("labels") is not None:
        out["labels"] = background["labels"][keep]
    return out


def amodal_areas(assets: SceneAssets, move: CameraMove) -> Dict[int, int]:
    """
    Per-actor pixel count with ALL other actors and the background removed --
    i.e. how large each actor would be if nothing occluded it: its own
    observed points plus its proxy, rendered alone.

    modal/amodal is then the actor's visibility in the target view, which is
    the quantity crowded-scene work actually needs and which no whole-image
    metric exposes. Costs one solo rasterisation per actor; only eval and
    export call it, never training.
    """
    renderer = CoarseRenderer(assets.cfg)
    out: Dict[int, int] = {}
    for actor in assets.actors:
        aid = int(actor["instance_id"])
        solo_bg = _actor_points(assets.background, aid)
        is_person = actor.get("type") == "person_billboard"
        persons = [actor] if is_person else []
        vehicles = [] if is_person else [actor]
        try:
            _r, _h, solo_inst = renderer.render(persons, vehicles, solo_bg, None,
                                                move=move, return_instance_map=True)
            out[aid] = int((solo_inst == aid).sum())
        except Exception as e:                       # one bad mesh must not
            log.debug(f"amodal render failed for actor {aid}: {e}")
            out[aid] = 0                             # sink the whole report
    return out


@torch.no_grad()
def generate_view_full(bundle: Bundle, scene: SceneAssets,
                       coarse: np.ndarray, hole: np.ndarray, seg: np.ndarray,
                       move: CameraMove,
                       num_inference_steps: int = 30,
                       seed: Optional[int] = 0
                       ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    One novel view plus, where the backend provides one, a per-pixel
    uncertainty map (normalised to [0,1]).

    coarse / hole / seg are render_provenance's TARGET-view maps for `move`.
    Also takes the SCENE because the compositional backend conditions on
    per-actor assets -- crops, poses, target-view projections, depth ranks --
    which can only be derived from the parsed SOURCE view.

    Returns (image (H,W,3) uint8, uncertainty (H,W) float32 in [0,1] or None).
    Both backends are normalised to that contract here; see Bundle's docstring
    for how differently they each return it natively.
    """
    cfg = bundle.cfg
    cond = build_conditioning_image(coarse, hole, seg).unsqueeze(0)
    delta = encode_move(move, cfg)
    # MUST be on the compute device, not CPU. sample_novel_view feeds this
    # straight into torch.randn(..., generator=generator, device=device), and
    # torch requires the generator's device to match the tensor's -- a CPU
    # generator raises "Expected a 'cuda' device type for generator but found
    # 'cpu'" (job 63376493, which failed on every sample for this reason).
    # Every other sampling call site in this project already does it this way:
    # ControlNetTrainer.save_sample_images, infer_single_image, cfg_sweep, and
    # the compositional backend's _run_sample callers.
    generator = (torch.Generator(device=bundle.device).manual_seed(seed)
                 if seed is not None else None)

    if bundle.backend == "compositional":
        return _generate_compositional(bundle, scene, cond, move,
                                       num_inference_steps, generator)

    # sample_novel_view gates known-region compositing on
    # `known_blend > 0 AND known_latents is not None AND known_mask is not
    # None` -- so passing a nonzero blend WITHOUT building the anchor here
    # would silently do nothing, and a --known_blend sweep in this file would
    # report identical numbers at every setting and "prove" the knob is inert.
    # Build the anchor whenever the blend is on, exactly as
    # ControlNetTrainer.save_sample_images and cfg_sweep already do.
    known_latents = known_mask = None
    if bundle.known_blend > 0:
        known_latents, known_mask = build_known_anchor(
            bundle.vae, cond, bundle.device, bundle.weight_dtype,
            (cfg.image_h // 8, cfg.image_w // 8),
        )

    out = sample_novel_view(
        bundle.vae, bundle.unet, bundle.controlnet, bundle.delta_encoder,
        bundle.noise_scheduler, bundle.device, bundle.weight_dtype,
        cfg.image_h, cfg.image_w,
        cond_image=cond, delta=delta,
        num_inference_steps=num_inference_steps,
        generator=generator, autocast_ctx=bundle.autocast_ctx,
        guidance_scale=bundle.guidance_scale,
        known_latents=known_latents, known_mask=known_mask,
        known_blend=bundle.known_blend,
    )
    # sample_novel_view returns a BATCH: (B, H, W, 3) uint8. Every caller in
    # pipeline2_controlnet.py indexes it (save_sample_images does
    # `generated[i]`, cfg_sweep does `img = ...[0]`); this one passes B=1 and
    # wants the single image, so unwrap it here rather than leaking a stray
    # leading axis into every metric and cv2.imwrite downstream.
    #
    # Job 63427339 died exactly here: the (1,H,W,3) array reached
    # _ssim_uint8 -> cv2.cvtColor, which rejected it ("Invalid number of
    # channels ... scn is 1"). _psnr_uint8 had already run on it without
    # complaint, because at B=1 numpy broadcasting pairs the same elements
    # and the MSE comes out identical -- so the shape error was real but
    # only ONE of the three metrics was willing to say so. That is why the
    # contract is now asserted here and re-checked at every consumer
    # (_require_hwc3), instead of trusted.
    out = np.asarray(out)
    if out.ndim == 4:
        if out.shape[0] != 1:
            raise ValueError(f"generate_view expected a batch of 1, got {out.shape}")
        out = out[0]
    # ControlNet backend has no uncertainty head; the hole mask is its only
    # provenance signal. Returning None rather than a zero map keeps "this
    # backend does not estimate uncertainty" distinguishable from "this
    # backend is certain everywhere", which is a distinction the paper's
    # calibration story depends on.
    return _require_hwc3(out, "generate_view output", cfg), None


def _compositional_inputs(bundle: Bundle, scene: SceneAssets, cond: torch.Tensor,
                          move: CameraMove):
    """(cond, assets, delta_v) for the compositional backend: the per-actor
    assets rebuilt from the SAME parsed SOURCE maps the renderer used, via the
    trainer's own extract_actor_assets, packed with its own ASSET_KEYS (so a
    field the trainer adds -- tgt_box for grounded tokens -- reaches the model
    here too). Shared by generation and the eps_by_t diagnostic."""
    import pipeline2_compositional as pcomp

    cfg, slc = bundle.cfg, bundle.slc
    parsed = scene.parsed
    if getattr(slc, "abl_source_labels", False):
        # A source-labels ablation was trained on the SOURCE view's labels;
        # feed it what it was trained on, not the target labels built above.
        cond = pcomp.with_source_labels(cond, parsed["label_map"])
    inst = parsed.get("instance_map")
    inst = (np.zeros_like(parsed["label_map"]) if inst is None
            else np.asarray(inst)).astype(np.int32)

    a = pcomp.extract_actor_assets(
        scene.image, np.asarray(parsed["label_map"]).astype(np.int32), inst,
        np.asarray(parsed["depth_map"]).astype(np.float32),
        move, cfg, bundle.comp_bundle["renderer"], slc,
    )
    keys = getattr(pcomp, "ASSET_KEYS", ("crops", "class_id", "pose", "tgt_uv",
                                         "tgt_iz", "rank", "n_actors"))
    assets = {k: (torch.as_tensor(a[k])[None] if k != "n_actors"
                  else torch.tensor([a[k]]))
              for k in keys if k in a}
    if int(a["n_actors"]) == 0:
        # Not fatal -- the composer's padding mask handles an all-pad actor
        # block and the background/delta tokens still carry the view. But it
        # means the object stream contributed nothing for this frame, which
        # would quietly flatten every per-actor result, so it gets said.
        log.debug("compositional: no actors extracted for this frame; "
                  "conditioning is background + camera tokens only")
    return cond, assets, move.encode(cfg)[None]


@torch.no_grad()
def _generate_compositional(bundle: Bundle, scene: SceneAssets,
                            cond: torch.Tensor, move: CameraMove,
                            num_inference_steps: int,
                            generator) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Sample through pipeline2_compositional's SceneComposer + _run_sample.

    The per-actor assets are rebuilt here from the SAME parsed SOURCE maps
    the renderer used, via the trainer's own extract_actor_assets -- not
    reimplemented. The asset encoding (crop normalisation, POSE_DIM layout,
    target-view projection, depth rank, padding to max_actors) is what the
    composer's weights were trained against, so any divergence would feed the
    model a differently-encoded scene and look like "the object stream is
    ignored" rather than like a bug.

    _run_sample's contract differs from sample_novel_view's in BOTH shape and
    range: it returns a (B,3,H,W) float tensor in [-1,1], not (B,H,W,3) uint8.
    Converting it here, once, is why every consumer downstream can keep
    assuming one contract.
    """
    import pipeline2_compositional as pcomp

    cfg = bundle.cfg
    cond, assets, delta_v = _compositional_inputs(bundle, scene, cond, move)

    img, logvar = pcomp._run_sample(
        bundle.comp_bundle, cond, delta_v, assets,
        steps=num_inference_steps, generator=generator,
        guidance_scale=bundle.guidance_scale,
        known_blend=float(bundle.known_blend or 0.0),
        # Always passed, None included (= the two-branch sampler), so a stale
        # _run_sample fails loudly -- check_contracts refuses it up front.
        actor_guidance=bundle.actor_guidance,
    )

    # (B,3,H,W) float in [-1,1]  ->  (H,W,3) uint8
    arr = img[0].detach().float().cpu().permute(1, 2, 0).numpy()
    arr = np.clip((arr + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
    out = _require_hwc3(arr, "compositional generate_view output", cfg)

    unc = None
    if logvar is not None:
        u = logvar[0, 0].detach().float().exp().sqrt().cpu().numpy()
        unc = (u / max(float(u.max()), 1e-6)).astype(np.float32)
        unc = _require_hw(unc, "compositional uncertainty map", cfg)
    return out, unc


@torch.no_grad()
def generate_view(bundle: Bundle, scene: SceneAssets,
                  coarse: np.ndarray, hole: np.ndarray, seg: np.ndarray,
                  move: CameraMove,
                  num_inference_steps: int = 30,
                  seed: Optional[int] = 0) -> np.ndarray:
    """The image alone -- see generate_view_full when uncertainty is wanted."""
    img, _unc = generate_view_full(bundle, scene, coarse, hole, seg, move,
                                   num_inference_steps, seed)
    return img


# ─────────────────────────────────────────────────────────────────────────────
#  LARGE MOVES: generate along a camera path, growing the scene as we go
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def generate_along_path(bundle: Bundle, scene: SceneAssets,
                        path: List[CameraMove],
                        num_inference_steps: int = 30,
                        seed: Optional[int] = 0,
                        lift_last: bool = False
                        ) -> Tuple[List[dict], SceneAssets]:
    """
    Generate one view per camera on `path` (every move relative to the SOURCE
    camera, in order), feeding each generated view back into the scene before
    the next is rendered.

    Why: in one shot, a 60 deg turn hands the refiner a coarse render that
    is ~84% hole (test_geometry: the synthetic street), i.e. near-
    unconditional generation, far outside the <= 44 deg moves it was trained
    on. Stepped, each step is a move of the size it WAS trained on, and its
    coarse render is mostly the previous step's output (84% -> 34% hole at
    60 deg in the same test). CamTrol++ and DriveExplorer, both in the
    related-work sheet, find the same thing for video diffusion.

    What gets lifted after each step: that step's non-sky holes only, at a
    depth from complete_hole_depth (inverse-depth fill from the surroundings,
    or the fitted ground plane where that is nearer). Two things are
    deliberately NOT lifted:
      * sky -- it is at infinity; the renderer refills it every step;
      * actors -- they stay the proxies built from the source photo, and the
        compositional backend's actor tokens are always encoded from the
        SOURCE crops (generate_view_full is handed `scene`, whose parsed maps
        and image are the source's). An actor's identity therefore cannot
        drift from step to step, which is the failure mode of autoregressive
        video models this design is meant to avoid.

    Returns ([{"move", "image", "unc", "hole_frac"} per step], the grown
    scene). The grown scene is after the LAST step only if lift_last=True
    (orbit uses that to branch both sweep directions off one 0-deg frame).

    Provenance is NOT redefined by stepping: a pixel generated at step 2 and
    carried to step 3 is still invented. Callers score against
    render_provenance(original scene, final move), never against the grown
    scene's maps.
    """
    cfg = scene.cfg
    renderer = CoarseRenderer(cfg)
    ground = fit_ground_plane(scene.background)
    work = scene
    frames: List[dict] = []
    for k, move in enumerate(path):
        coarse, hole, sky, seg, depth = renderer.render(
            work.persons, work.vehicles, work.background, work.graph,
            move=move, return_sky_mask=True, return_seg=True, return_depth=True)
        coarse = _require_hwc3(coarse, "stepped coarse render", cfg)
        hole = _require_hw(hole, "stepped hole mask", cfg)
        img, unc = generate_view_full(bundle, scene, coarse, hole,
                                      _require_hw(seg, "stepped seg", cfg), move,
                                      num_inference_steps, seed)
        frames.append({"move": move, "image": img, "unc": unc,
                       "hole_frac": float(hole.astype(bool).mean())})
        if k < len(path) - 1 or lift_last:
            lift = hole.astype(bool) & ~sky.astype(bool)
            if lift.any():
                full, on_ground = complete_hole_depth(depth, lift, move, cfg, ground)
                labels = np.where(on_ground, LIFTED_GROUND_LABEL,
                                  LIFTED_STRUCTURE_LABEL).astype(np.int32)
                work = _dc_replace(work, background=lift_view_into_background(
                    work.background, img, full, lift, labels, move, cfg))
    return frames, work


@torch.no_grad()
def generate_view_progressive(bundle: Bundle, scene: SceneAssets,
                              move: CameraMove,
                              max_step_deg: float = 20.0,
                              max_step_m: float = 4.0,
                              num_inference_steps: int = 30,
                              seed: Optional[int] = 0
                              ) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    """
    `move` generated as CameraMove.path(max_step_deg, max_step_m) -- equal
    steps along the move's own arc (an orbit follows its circle, an in-place
    turn stays on the spot). A move that already fits in one step is
    generated exactly as generate_view_full would, so small moves are
    unaffected. Returns (image, uncertainty or None, number of steps).
    """
    path = move.path(max_step_deg, max_step_m)
    if len(path) == 1:
        coarse, hole, _inst, _sky, seg = render_provenance(scene, move)
        img, unc = generate_view_full(bundle, scene, coarse, hole, seg, move,
                                      num_inference_steps, seed)
        return img, unc, 1
    frames, _ = generate_along_path(bundle, scene, path, num_inference_steps, seed)
    return frames[-1]["image"], frames[-1]["unc"], len(path)


# ─────────────────────────────────────────────────────────────────────────────
#  ACTOR BOOKKEEPING
# ─────────────────────────────────────────────────────────────────────────────
def _run_stamp() -> dict:
    """
    Who produced this result, and when.

    Job 63752033's ControlNet eval FAILED, so paper_results/controlnet/ still
    held the JSONs from the previous job -- and `compare` paired a fresh
    compositional run against them and printed a complete head-to-head table
    with no indication that half of it was stale. Every number looked normal.
    A result file that cannot say which run wrote it cannot be checked for
    that, so all of them now carry this.
    """
    import datetime
    return {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def _bbox_from_mask(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def actor_records(assets: SceneAssets, inst_map: np.ndarray,
                  move: CameraMove, with_amodal: bool = True) -> List[dict]:
    """
    Per-actor record in the TARGET view: box, area, visibility, category,
    depth, and the source-view occlusion level.

    This is the "free labels" payload. Every field is derived from geometry
    the pipeline already computed -- nothing here was annotated, and nothing
    here required a second view of the scene to exist.
    """
    amodal = amodal_areas(assets, move) if with_amodal else {}
    recs = []
    for actor in assets.actors:
        aid = int(actor["instance_id"])
        tgt_mask = (inst_map == aid)
        modal = int(tgt_mask.sum())
        if modal < MIN_ACTOR_PX:
            continue
        box = _bbox_from_mask(tgt_mask)
        if box is None:
            continue
        amo = int(amodal.get(aid, 0)) or modal
        visibility = float(min(1.0, modal / max(amo, 1)))

        # Source-view occlusion, for stratifying identity results: how much
        # of this actor the SOURCE photo actually showed. An actor that was
        # already half-hidden gives the model far less to carry across.
        src_mask = actor.get("mask")
        src_area = int(src_mask.sum()) if src_mask is not None else 0

        recs.append({
            "instance_id": aid,
            "category": ("person" if actor.get("type") == "person_billboard"
                         else str(actor.get("category", "vehicle"))),
            "bbox_xywh": box,
            "area_px": modal,
            "amodal_px": amo,
            "visibility": round(visibility, 4),
            "ignore": bool(visibility < IGNORE_VISIBILITY),
            "depth_m": float(actor.get("depth_m", 0.0)),
            "source_area_px": src_area,
        })
    recs.sort(key=lambda r: r["depth_m"])
    return recs


# ─────────────────────────────────────────────────────────────────────────────
#  MASKED PERCEPTUAL DISTANCE
# ─────────────────────────────────────────────────────────────────────────────
class PerceptualScorer:
    """
    LPIPS-style VGG16 feature distance, restricted to a mask.

    WHY THIS EXISTS. Job 63529983 measured D-LIFT (model minus coarse render,
    PSNR, disoccluded surface only) at -0.84 dB, and negative in every delta
    stratum. Read naively that says the generative prior is worse than a flat
    grey rectangle. But the implied coarse score is 13.2 dB, which is exactly
    where flat mid-grey lands against a natural image -- and PSNR is minimised
    by the conditional MEAN, so a blurry grey fill beats a sharp-but-wrong
    hallucination by construction. On a stratum that is 100% invented content,
    PSNR is close to the worst available metric: it rewards the one behaviour
    the method exists to avoid.

    So the sign of D-LIFT cannot settle the paper's central claim, and a
    perceptual distance can. If PERCEPTUAL lift is positive while PSNR lift is
    negative, that is the well-understood distortion/perception tradeoff and
    the paper reports both. If BOTH are negative, the prior genuinely is not
    contributing in holes and no amount of further training fixes the framing.

    HONESTY ABOUT WHAT THIS IS: real LPIPS applies learned per-channel linear
    weights on top of these features, fitted to human judgements. The `lpips`
    package is not in the Sol env and its API does not expose the spatial
    feature maps a masked score needs. This is the same construction WITHOUT
    those weights -- unit-normalised features, per-location L2, averaged under
    the mask. It is a legitimate perceptual distance and it is NOT calibrated
    LPIPS; label it that way in the paper, or install `lpips` and replace it.
    Lower is better, and only DIFFERENCES between model and coarse are
    meaningful, never the absolute value.
    """

    def __init__(self, device: torch.device):
        from torchvision.models import vgg16
        try:
            from torchvision.models import VGG16_Weights
            feats = vgg16(weights=VGG16_Weights.DEFAULT).features
        except Exception:
            feats = vgg16(pretrained=True).features
        # relu1_2 / relu2_2 / relu3_3 -- the same slices PerceptualLoss uses,
        # so this project has exactly one notion of "perceptual".
        self.slices = [
            torch.nn.Sequential(*[feats[i] for i in range(4)]).to(device).eval(),
            torch.nn.Sequential(*[feats[i] for i in range(4, 9)]).to(device).eval(),
            torch.nn.Sequential(*[feats[i] for i in range(9, 16)]).to(device).eval(),
        ]
        for sl in self.slices:
            for prm in sl.parameters():
                prm.requires_grad = False
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        # CALIBRATED LPIPS ALONGSIDE (2026-10-07), when `pip install lpips` has
        # been done: its learned linear weights ship inside the package and the
        # VGG backbone is the torchvision one above, so there is no other
        # download. spatial=True returns a full-resolution distance map, so a
        # masked score is that map averaged under the mask -- the reason given
        # above for not using the package does not hold for spatial mode. The
        # uncalibrated distance stays the primary column so every earlier
        # result remains comparable; *_lpcal_* keys and the "cal" lifts are
        # the calibrated version. None when the package is missing.
        self.cal = None
        try:
            import lpips
            self.cal = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
            for prm in self.cal.parameters():
                prm.requires_grad = False
            log.info("calibrated LPIPS (vgg, spatial) loaded -- *_lpcal_* metrics on")
        except Exception as e:
            log.info(f"calibrated LPIPS off ({type(e).__name__}: {e}); "
                     f"`pip install lpips` to add it")

    @torch.no_grad()
    def distance_cal(self, a_uint8: np.ndarray, b_uint8: np.ndarray,
                     mask: Optional[np.ndarray] = None) -> Optional[float]:
        """Masked CALIBRATED LPIPS; None if unavailable or the mask is tiny."""
        if self.cal is None or (mask is not None and int(mask.sum()) < 64):
            return None

        def t(im):
            x = torch.from_numpy(im.astype(np.float32) / 127.5 - 1.0)
            return x.permute(2, 0, 1).unsqueeze(0).to(self.device)
        dmap = self.cal(t(a_uint8), t(b_uint8))                  # (1,1,H,W)
        if mask is None:
            return float(dmap.mean())
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(self.device)
        if m.shape[-2:] != dmap.shape[-2:]:
            m = torch.nn.functional.interpolate(m, size=dmap.shape[-2:], mode="area")
        return float((dmap * m).sum() / m.sum().clamp_min(1e-6))

    def _prep(self, img_uint8: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(img_uint8.astype(np.float32) / 255.0)
        t = t.permute(2, 0, 1).unsqueeze(0).to(self.device)
        return (t - self.mean) / self.std

    @torch.no_grad()
    def distance(self, a_uint8: np.ndarray, b_uint8: np.ndarray,
                 mask: Optional[np.ndarray] = None) -> Optional[float]:
        """Mean masked feature distance. None when the mask is too small."""
        if mask is not None and int(mask.sum()) < 64:
            return None
        x, y = self._prep(a_uint8), self._prep(b_uint8)
        m = None
        if mask is not None:
            m = torch.from_numpy(mask.astype(np.float32))[None, None].to(self.device)
        total, weight = 0.0, 0.0
        for sl in self.slices:
            x, y = sl(x), sl(y)
            # Unit-normalise along channels first -- this is what makes the
            # score a direction comparison rather than a magnitude one, and it
            # is the step that gives LPIPS its stability across layers.
            xn = torch.nn.functional.normalize(x, dim=1)
            yn = torch.nn.functional.normalize(y, dim=1)
            d = ((xn - yn) ** 2).sum(dim=1, keepdim=True)          # (1,1,h,w)
            if m is None:
                total += float(d.mean()); weight += 1.0
            else:
                mm = torch.nn.functional.interpolate(m, size=d.shape[-2:], mode="area")
                denom = float(mm.sum())
                if denom > 1e-6:
                    total += float((d * mm).sum() / denom); weight += 1.0
        return (total / weight) if weight > 0 else None


# ─────────────────────────────────────────────────────────────────────────────
#  IDENTITY EMBEDDER
# ─────────────────────────────────────────────────────────────────────────────
class ActorEmbedder:
    """
    Frozen VGG16 feature embedding of an actor crop, L2-normalised.

    VGG16 specifically because PerceptualLoss already pulls exactly these
    weights, so eval adds no new download and no new dependency on a compute
    node that may be offline. It is a texture/appearance embedding, not a
    trained re-ID model -- which is the honest thing to use here: a re-ID
    network trained on real pedestrians would be measuring its own domain
    gap on CARLA renders as much as it measures identity.

    What makes the number interpretable is not the backbone, it is the
    controls reported alongside it (same-actor upper bound from the real
    target frame, different-actor negative control). A metric with both
    bounds attached is readable regardless of backbone choice.
    """

    def __init__(self, device: torch.device, crop: int = 96):
        from torchvision.models import vgg16
        try:
            from torchvision.models import VGG16_Weights
            feats = vgg16(weights=VGG16_Weights.DEFAULT).features
        except Exception:
            feats = vgg16(pretrained=True).features
        # Through relu3_3: deep enough to encode appearance, shallow enough
        # to stay spatially specific on a ~96px crop.
        self.net = torch.nn.Sequential(*[feats[i] for i in range(16)]).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.device = device
        self.crop = crop
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    @torch.no_grad()
    def embed(self, image_uint8: np.ndarray, box: List[int]) -> Optional[torch.Tensor]:
        x, y, w, h = box
        if w < 4 or h < 4:
            return None
        patch = image_uint8[y:y + h, x:x + w]
        if patch.size == 0:
            return None
        # LETTERBOX, do not stretch. A pedestrian box is tall and narrow --
        # 40x13 is typical -- and squashing that into a 96x96 square applies a
        # ~2.4x horizontal stretch before the embedding sees it. Job 63529983
        # measured a NEGATIVE identity ceiling on people (the real target crop
        # was less similar to its source than a different actor's crop), and an
        # aspect distortion that varies with every box is a strong candidate
        # for why: the distortion itself becomes the dominant signal. Scale the
        # long side to `crop`, pad the short side.
        scale = self.crop / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(patch, (nw, nh))
        canvas = np.zeros((self.crop, self.crop, 3), dtype=resized.dtype)
        oy, ox = (self.crop - nh) // 2, (self.crop - nw) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
        patch = canvas
        t = torch.from_numpy(patch.astype(np.float32) / 255.0)
        t = t.permute(2, 0, 1).unsqueeze(0).to(self.device)
        t = (t - self.mean) / self.std
        f = self.net(t)
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        return torch.nn.functional.normalize(f, dim=1)


def _crop(img: np.ndarray, box: List[int]) -> Optional[np.ndarray]:
    x, y, w, h = box
    c = img[y:y + h, x:x + w]
    return c if c.size else None


def _lpcal(percep, a, b, mask=None) -> Optional[float]:
    """Calibrated LPIPS through any scorer; None when it has none (stubs,
    or `lpips` not installed)."""
    return percep.distance_cal(a, b, mask) if getattr(percep, "cal", None) is not None else None


def actor_fidelity(gen: np.ndarray, tgt: np.ndarray, coarse: np.ndarray,
                   box: List[int], percep: "PerceptualScorer") -> dict:
    """
    Per-actor reconstruction quality: the generated actor crop against the
    REAL target crop, with the coarse render's crop as the baseline.

    WHY THIS REPLACES THE COSINE METRIC. The re-ID-style score asked "is this
    the same actor as in the source?", which needs an embedding that can
    separate one pedestrian from another. Two attempts showed a VGG texture
    embedding cannot do that on CARLA crops: stretched crops gave a NEGATIVE
    ceiling on people (job 63529983), and letterboxed crops made the black
    padding the dominant signal, so model, target and coarse all scored
    identically within each class and the ceiling collapsed to 0.041 overall
    and 0.002 on vehicles (job 63532968).

    But the question only needs re-ID when there is no ground truth. CARLA
    gives us the real target frame, so the honest measurement is direct: how
    close is the actor we rendered to the actor that should be there, and is
    that closer than the coarse render already was. No discrimination
    required, no embedding headroom to establish, and it is stratifiable by
    occlusion -- which is the crowded-scene claim.

    Returns per-actor PSNR and perceptual distance for model and coarse.
    """
    g, t, c = _crop(gen, box), _crop(tgt, box), _crop(coarse, box)
    if g is None or t is None or c is None or g.shape != t.shape:
        return {}
    out = {
        "actor_psnr_model": _psnr_uint8(g, t),
        "actor_psnr_coarse": _psnr_uint8(c, t),
        # "lpips" in these key names is historical: uncalibrated VGG distance
        "actor_lpips_model": percep.distance(g, t),
        "actor_lpips_coarse": percep.distance(c, t),
    }
    if getattr(percep, "cal", None) is not None:
        out["actor_lpcal_model"] = _lpcal(percep, g, t)
        out["actor_lpcal_coarse"] = _lpcal(percep, c, t)
    return out


def _cos(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float((a * b).sum().item())


# ─────────────────────────────────────────────────────────────────────────────
#  SHARED: iterate CARLA val samples
# ─────────────────────────────────────────────────────────────────────────────
def _val_iter(data_dir: str, cfg: Config, n_samples: int, split: str = "val",
              samples: Optional[List[str]] = None):
    """
    Yields (batch, index, parts) over a held-out split: "val" (Config.val_towns)
    or "test" (Config.test_towns -- the one for thesis numbers).
    n_samples <= 0 means the whole split. Samples come in name order, so a cap
    always drops the most recently collected ones -- job 64285497's n=500 on
    the 792-sample val split kept 8 of its 230 turns >= 40 deg, because the
    large-turn top-up was collected last.

    `samples` (2026-10-27): only these sample names, which must all be in the
    split -- a declared subset (export_band's manifest), loaded without
    reading the rest.

    lean=False explicitly: scene_from_carla_batch needs src_rgb / src_depth /
    src_instance / actors_meta, which --lean_data (added for training speed)
    deliberately does not load.
    """
    ds = CARLADataset(data_dir, cfg, split=split, val_split=cfg.val_split, lean=False)
    if samples is not None:
        want = set(samples)
        idx = [k for k, p in enumerate(ds.samples) if p.name in want]
        missing = sorted(want - {ds.samples[k].name for k in idx})
        if missing:
            raise SystemExit(f"{len(missing)} requested sample(s) are not in the {split} "
                             f"split of {data_dir}: {missing[:5]}")
        ds = torch.utils.data.Subset(ds, idx)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    seen = 0
    for batch in loader:
        if 0 < n_samples <= seen:
            return
        yield batch, 0, parts
        seen += 1


def _move_from_batch(batch: dict, index: int, cfg: Config) -> CameraMove:
    move_type = batch["move_type"][index] if "move_type" in batch else "inplace"
    return CameraMove.decode(batch["delta"][index], cfg, move_type)


def _move_row(move: CameraMove) -> dict:
    """The camera columns every per-sample row carries."""
    return {"move_type": move.move_type,
            "delta_pitch": round(move.pitch_down_deg, 2),
            "delta_yaw": round(move.yaw_right_deg, 2),
            "delta_mag": round(move.angle_deg(), 2),
            "shift_m": round(move.shift_m(), 2)}


def _to_uint8(img_m11: torch.Tensor) -> np.ndarray:
    a = ((img_m11.permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255.0)
    return _require_hwc3(np.clip(a, 0, 255).astype(np.uint8), "decoded target frame")


# ─────────────────────────────────────────────────────────────────────────────
#  1. PROVENANCE-STRATIFIED EVALUATION   (the headline table)
# ─────────────────────────────────────────────────────────────────────────────
def _generate_for_eval(bundle: Bundle, assets: SceneAssets,
                       coarse: np.ndarray, hole: np.ndarray, seg: np.ndarray,
                       move: CameraMove, num_inference_steps: int,
                       max_step_deg: float, max_step_m: float,
                       seed: int = 0) -> Tuple[np.ndarray, int]:
    """One generation for the eval loops: one-shot (max_step_deg <= 0, the
    behaviour every earlier result used) or stepped. Either way it is scored
    against the ORIGINAL scene's provenance maps.

    `seed` (2026-10-19) seeds the sampler's noise generator, which
    generate_view_full hands to BOTH backends' samplers alike (ControlNet's
    sample_novel_view and the compositional _run_sample), so a seed-averaged
    eval re-rolls every backend the same way. 0 = every earlier result."""
    if max_step_deg and max_step_deg > 0:
        img, _unc, n = generate_view_progressive(bundle, assets, move, max_step_deg,
                                                 max_step_m, num_inference_steps,
                                                 seed=seed)
        return img, n
    return generate_view(bundle, assets, coarse, hole, seg, move,
                         num_inference_steps=num_inference_steps, seed=seed), 1


def eval_provenance(checkpoint: str, data_dir: str, output: str,
                    n_samples: int = 100, num_inference_steps: int = 30,
                    mixed_precision: str = "no",
                    pretrained_model: Optional[str] = None,
                    guidance_scale: Optional[float] = None,
                    known_blend: Optional[float] = None,
                    cfg: Optional[Config] = None, split: str = "val",
                    max_step_deg: float = 0.0, max_step_m: float = 4.0,
                    use_ema: bool = True,
                    allow_ema_mismatch: bool = False,
                    actor_guidance: Optional[float] = None):
    """
    Split every fidelity number by PROVENANCE and report the coarse render
    as a do-nothing control in each stratum.

    The three numbers that matter, none of which a reconstruction or a
    monolithic-video-diffusion method can produce:

      co-visible PSNR  -- can the model keep the fidelity geometry handed it?
                          If the model scores BELOW coarse here, the
                          diffusion stage is destroying information it was
                          given, and known_blend is the fix, not more epochs.
      disoccluded PSNR -- how good is the invention, where geometry is silent?
      GENERATIVE LIFT  -- disoccluded(model) - disoccluded(coarse). The
                          headline. Positive means the generative prior is
                          genuinely contributing where reconstruction cannot
                          reach. Negative is a real and publishable finding.

    Everything is additionally stratified by camera-delta magnitude, because
    the whole differentiation argument is about behaviour at LARGE deltas,
    and an average over a delta range hides exactly that -- and by move type
    (inplace / orbit / lateral), because only translation creates parallax.
    """
    # cfg is injectable so `selftest` can drive these commands at a
    # cheap resolution with a stubbed network. None keeps the previous
    # behaviour exactly. A command that hardcodes its own global config
    # cannot be tested without a GPU, which is how three plumbing bugs
    # reached the cluster before anyone saw them.
    cfg = cfg or Config()
    bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                         guidance_scale_override=guidance_scale,
                         known_blend_override=known_blend,
                         use_ema=use_ema,
                         allow_ema_mismatch=allow_ema_mismatch,
                         actor_guidance_override=actor_guidance)
    rows = []
    # PSNR alone cannot settle D-LIFT on a 100%-invented stratum -- see
    # PerceptualScorer's docstring for why. Scored alongside, always.
    percep = PerceptualScorer(bundle.device)
    failures = _FailureTracker("eval_provenance")
    for batch, i, parts in _val_iter(data_dir, cfg, n_samples, split):
        try:
            move = _move_from_batch(batch, i, cfg)
            assets = scene_from_carla_batch(batch, i, cfg, parts)
            coarse, hole, inst, sky, seg_t, outside = render_provenance(
                assets, move, with_outside=True)
            gen, n_steps = _generate_for_eval(bundle, assets, coarse, hole, seg_t,
                                              move, num_inference_steps,
                                              max_step_deg, max_step_m)
            tgt = _to_uint8(batch["tgt_rgb"][i])
            _require_same(gen, tgt, "generated view", "target frame")
            _require_same(coarse, tgt, "coarse render", "target frame")
        except Exception as e:
            failures.record(batch["sample_name"][i], e)
            continue
        failures.succeeded()

        hole_b = hole.astype(bool)
        known_b = ~hole_b
        sky_b = hole_b & sky.astype(bool)       # hole, but only sky above the skyline
        disocc_b = hole_b & ~sky_b              # hole, and a genuinely disoccluded SURFACE
        # ...split by WHY it is a hole: beyond the source frame (extrapolation)
        # vs within it but hidden behind something (disocclusion proper).
        outside_b = disocc_b & outside.astype(bool)
        inside_b = disocc_b & ~outside_b
        rows.append({
            "sample": batch["sample_name"][i],
            **_move_row(move),
            "hole_frac": round(float(hole_b.mean()), 4),
            "sky_frac": round(float(sky_b.mean()), 4),
            "disocc_frac": round(float(disocc_b.mean()), 4),
            "psnr_all": _psnr_uint8(gen, tgt),
            "ssim_all": _ssim_uint8(gen, tgt),
            "psnr_known": _masked_psnr_uint8(gen, tgt, known_b),
            "psnr_hole": _masked_psnr_uint8(gen, tgt, hole_b),
            # THE stratum the paper's claim lives in: no observed source
            # pixel reached here AND it is not sky, so the model had to
            # invent a real surface.
            "psnr_disocc": _masked_psnr_uint8(gen, tgt, disocc_b),
            "psnr_sky": _masked_psnr_uint8(gen, tgt, sky_b),
            "coarse_psnr_all": _psnr_uint8(coarse, tgt),
            "coarse_psnr_known": _masked_psnr_uint8(coarse, tgt, known_b),
            "coarse_psnr_hole": _masked_psnr_uint8(coarse, tgt, hole_b),
            "coarse_psnr_disocc": _masked_psnr_uint8(coarse, tgt, disocc_b),
            # Perceptual, same strata. LOWER is better, so lift is
            # coarse MINUS model (opposite sign convention to PSNR) -- handled
            # in the aggregate so the printed LIFT columns always mean
            # "positive = the model is better".
            "lpips_all": percep.distance(gen, tgt),
            "lpips_disocc": percep.distance(gen, tgt, disocc_b),
            "lpips_known": percep.distance(gen, tgt, known_b),
            "coarse_lpips_all": percep.distance(coarse, tgt),
            "coarse_lpips_disocc": percep.distance(coarse, tgt, disocc_b),
            "coarse_lpips_known": percep.distance(coarse, tgt, known_b),
            "n_actors": int(np.count_nonzero(np.unique(inst))),
            "outside_frac": round(float(outside_b.mean()), 4),
            "inside_frac": round(float(inside_b.mean()), 4),
            "lpips_outside": percep.distance(gen, tgt, outside_b),
            "coarse_lpips_outside": percep.distance(coarse, tgt, outside_b),
            "lpips_inside": percep.distance(gen, tgt, inside_b),
            "coarse_lpips_inside": percep.distance(coarse, tgt, inside_b),
            "gen_steps": n_steps,
            **({"lpcal_disocc": _lpcal(percep, gen, tgt, disocc_b),
                "coarse_lpcal_disocc": _lpcal(percep, coarse, tgt, disocc_b),
                "lpcal_known": _lpcal(percep, gen, tgt, known_b),
                "coarse_lpcal_known": _lpcal(percep, coarse, tgt, known_b)}
               if getattr(percep, "cal", None) is not None else {}),
        })
        if len(rows) % 10 == 0:
            log.info(f"  scored {len(rows)} samples ...")

    if not rows:
        failures.raise_summary()

    summary = _summarise_provenance(rows)
    out = {"checkpoint": checkpoint, "epoch": bundle.epoch, "split": split,
           "guidance_scale": bundle.guidance_scale,
           "known_blend": bundle.known_blend,
           "actor_guidance": bundle.actor_guidance,
           "max_step_deg": max_step_deg, "max_step_m": max_step_m,
           "ema": bundle.ema_status, "backend": bundle.backend,
           **_run_stamp(),
           "n_scored": len(rows), "summary": summary, "rows": rows}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    _print_provenance_table(summary, len(rows))
    log.info(f"Wrote {output}")
    return out


def _mean(vals) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 3) if vals else None


def _provenance_strata(rows: List[dict]) -> Dict[str, List[dict]]:
    """
    The strata _summarise_provenance reports besides "all", in its order:
    delta terciles (relative to THESE rows), move types, and the fixed |turn|
    bins (empty bins left out). Factored out 2026-10-19 so compare's paired
    strata table cuts the data exactly as the provenance table does.
    """
    mags = sorted(r["delta_mag"] for r in rows)
    t1 = mags[len(mags) // 3] if len(mags) >= 3 else float("inf")
    t2 = mags[2 * len(mags) // 3] if len(mags) >= 3 else float("inf")
    out = {
        "small_delta": [r for r in rows if r["delta_mag"] <= t1],
        "mid_delta": [r for r in rows if t1 < r["delta_mag"] <= t2],
        "large_delta": [r for r in rows if r["delta_mag"] > t2],
    }
    # By move type: only orbit/lateral moves have parallax, so an in-place
    # average cannot stand in for them (and vice versa).
    for t in sorted({r.get("move_type", "inplace") for r in rows}):
        out[f"move_{t}"] = [r for r in rows if r.get("move_type", "inplace") == t]
    # By |turn| in FIXED bins. The terciles above are relative to whatever mix
    # was scored, so they can never isolate the 40-60 deg range the thesis
    # targets; these can, and they stay comparable across datasets and runs.
    for lo, hi in TURN_BINS:
        sub_ = [r for r in rows if lo <= abs(r.get("delta_yaw", 0.0)) < hi]
        if sub_:
            out[_turn_key(lo, hi)] = sub_
    return out


def _summarise_provenance(rows: List[dict]) -> dict:
    """Overall + per-stratum aggregates (strata: _provenance_strata)."""

    def agg(subset: List[dict]) -> dict:
        if not subset:
            return {}
        lift = _mean([r["psnr_hole"] - r["coarse_psnr_hole"]
                      for r in subset
                      if r["psnr_hole"] is not None and r["coarse_psnr_hole"] is not None])
        dlift = _mean([r["psnr_disocc"] - r["coarse_psnr_disocc"]
                       for r in subset
                       if r["psnr_disocc"] is not None
                       and r["coarse_psnr_disocc"] is not None])
        # coarse MINUS model: perceptual distance is lower-is-better, so this
        # keeps "positive = the model wins" true for both LIFT columns.
        plift = _mean([r["coarse_lpips_disocc"] - r["lpips_disocc"]
                       for r in subset
                       if r["lpips_disocc"] is not None
                       and r["coarse_lpips_disocc"] is not None])
        plift_known = _mean([r["coarse_lpips_known"] - r["lpips_known"]
                             for r in subset
                             if r["lpips_known"] is not None
                             and r["coarse_lpips_known"] is not None])
        keep = _mean([r["psnr_known"] - r["coarse_psnr_known"]
                      for r in subset
                      if r["psnr_known"] is not None and r["coarse_psnr_known"] is not None])

        def plift_of(stratum):
            a, b = f"coarse_lpips_{stratum}", f"lpips_{stratum}"
            return _mean([r[a] - r[b] for r in subset
                          if r.get(a) is not None and r.get(b) is not None])

        def cal_lift(stratum):
            a, b = f"coarse_lpcal_{stratum}", f"lpcal_{stratum}"
            v = [r[a] - r[b] for r in subset if r.get(a) is not None and r.get(b) is not None]
            return _mean(v) if v else None
        return {
            "n": len(subset),
            # Calibrated-LPIPS versions of P-LIFT and its known-region twin;
            # None unless the eval ran with `lpips` installed.
            "perceptual_lift_disocc_cal": cal_lift("disocc"),
            "perceptual_lift_known_cal": cal_lift("known"),
            "delta_mag": _mean([r["delta_mag"] for r in subset]),
            "hole_frac": _mean([r["hole_frac"] for r in subset]),
            "sky_frac": _mean([r["sky_frac"] for r in subset]),
            "disocc_frac": _mean([r["disocc_frac"] for r in subset]),
            "psnr_all": _mean([r["psnr_all"] for r in subset]),
            "ssim_all": _mean([r["ssim_all"] for r in subset]),
            "psnr_known": _mean([r["psnr_known"] for r in subset]),
            "psnr_hole": _mean([r["psnr_hole"] for r in subset]),
            "coarse_psnr_known": _mean([r["coarse_psnr_known"] for r in subset]),
            "coarse_psnr_hole": _mean([r["coarse_psnr_hole"] for r in subset]),
            "psnr_disocc": _mean([r["psnr_disocc"] for r in subset]),
            "psnr_sky": _mean([r["psnr_sky"] for r in subset]),
            "coarse_psnr_disocc": _mean([r["coarse_psnr_disocc"] for r in subset]),
            # The headline deltas-vs-baseline. DISOCC is the one to quote:
            # generative_lift_hole averages in sky, where a flat median-sky
            # fill is already near-optimal and neither method can distinguish
            # itself, which drags the measured contribution toward zero.
            "generative_lift_hole": lift,
            "generative_lift_disocc": dlift,
            "fidelity_kept_known": keep,
            "lpips_disocc": _mean([r["lpips_disocc"] for r in subset]),
            "coarse_lpips_disocc": _mean([r["coarse_lpips_disocc"] for r in subset]),
            # THE tiebreaker. If this is positive while generative_lift_disocc
            # is negative, that is the distortion/perception tradeoff and both
            # belong in the paper. If both are negative, the prior is not
            # contributing in holes.
            "perceptual_lift_disocc": plift,
            "perceptual_lift_known": plift_known,
            # disocc split by why it is a hole (rows written before
            # 2026-09-25 lack these; they come out None, not zero)
            "outside_frac": _mean([r["outside_frac"] for r in subset
                                   if r.get("outside_frac") is not None]),
            "inside_frac": _mean([r["inside_frac"] for r in subset
                                  if r.get("inside_frac") is not None]),
            "perceptual_lift_outside": plift_of("outside"),
            "perceptual_lift_inside": plift_of("inside"),
            "gen_steps": _mean([r["gen_steps"] for r in subset
                                if r.get("gen_steps") is not None]),
        }

    out = {"all": agg(rows)}
    for key, sub_ in _provenance_strata(rows).items():
        out[key] = agg(sub_)
    return out


TURN_BINS = ((0, 20), (20, 40), (40, 60), (60, 1000))


def _turn_key(lo: float, hi: float) -> str:
    return f"turn_{int(lo):02d}_{int(hi):02d}" if hi < 1000 else f"turn_{int(lo):02d}_up"


def _print_provenance_table(summary: dict, n: int):
    log.info("")
    log.info("=" * 78)
    log.info(f"PROVENANCE-STRATIFIED FIDELITY  (n={n})")
    log.info("=" * 78)
    hdr = (f"{'stratum':<14}{'n':>4}{'|d|':>6}{'sky%':>6}{'dis%':>6}"
           f"{'PSNR all':>9}{'known':>8}{'disocc':>8}{'sky':>7}"
           f"{'D-LIFT':>8}{'P-LIFT':>8}{'KEPT':>7}")
    log.info(hdr)
    log.info("-" * 78)
    keys = ["all", "small_delta", "mid_delta", "large_delta"]
    keys += sorted(k for k in summary if k.startswith("move_"))
    keys += [_turn_key(lo, hi) for lo, hi in TURN_BINS if _turn_key(lo, hi) in summary]
    for key in keys:
        s = summary.get(key) or {}
        if not s:
            continue

        def f(v, w, d=2):
            return f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'--':>{w}}"
        log.info(
            f"{key:<14}{s.get('n', 0):>4}"
            + f(s.get("delta_mag"), 6, 1)
            + f((s.get("sky_frac") or 0) * 100, 6, 1)
            + f((s.get("disocc_frac") or 0) * 100, 6, 1)
            + f(s.get("psnr_all"), 9) + f(s.get("psnr_known"), 8)
            + f(s.get("psnr_disocc"), 8) + f(s.get("psnr_sky"), 7)
            + f(s.get("generative_lift_disocc"), 8)
            + f(s.get("perceptual_lift_disocc"), 8, 4)
            + f(s.get("fidelity_kept_known"), 7)
        )
    log.info("-" * 78)
    log.info("sky%/dis% split the hole mask: sky revealed above the skyline vs genuinely")
    log.info("       disoccluded SURFACE. Only the second is the hard case -- a flat")
    log.info("       median-sky fill already scores well on the first.")
    log.info("D-LIFT = model - coarse on DISOCCLUDED SURFACE only. The contribution of")
    log.info("       the generative prior where geometry is silent and the answer is not")
    log.info("       just 'sky'. A reconstruction method has no defined value here.")
    log.info("       Negative = the prior is losing to a flat grey placeholder, which at")
    log.info("       these PSNRs is a real possibility: PSNR rewards the blurry mean, so")
    log.info("       a sharp-but-wrong hallucination scores below flat grey. Read this")
    log.info("       alongside the sample grid, and add LPIPS before quoting it.")
    log.info("P-LIFT = the SAME comparison as D-LIFT but perceptual (VGG feature")
    log.info("       distance, LPIPS-style, sign flipped so positive still means the model")
    log.info("       wins). THIS IS THE TIEBREAKER. PSNR is minimised by the conditional")
    log.info("       mean, so on a 100%-invented stratum a flat grey fill beats a sharp")
    log.info("       wrong guess by construction -- D-LIFT cannot settle the claim there.")
    log.info("       P-LIFT > 0 with D-LIFT < 0 is the distortion/perception tradeoff:")
    log.info("       report both. BOTH negative means the prior is not contributing.")
    log.info("KEPT = model - coarse, co-visible pixels only. Negative means the diffusion")
    log.info("       stage is destroying fidelity it was handed -> raise known_blend.")
    log.info("=" * 78)
    # Where the invention happens: the disoccluded stratum split by WHY each
    # pixel is a hole. Beyond the source frame the model extrapolates; inside
    # it, something hid the surface. Different tasks, different difficulty.
    log.info(f"{'stratum':<14}{'n':>4}{'out%':>7}{'in%':>7}{'P-LIFT out':>12}"
             f"{'P-LIFT in':>11}{'steps':>7}")
    for key in keys:
        s = summary.get(key) or {}
        if not s or s.get("outside_frac") is None:
            continue

        def g(v, w, d=4):
            return f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'--':>{w}}"
        log.info(f"{key:<14}{s.get('n', 0):>4}"
                 + g((s.get("outside_frac") or 0) * 100, 7, 1)
                 + g((s.get("inside_frac") or 0) * 100, 7, 1)
                 + g(s.get("perceptual_lift_outside"), 12)
                 + g(s.get("perceptual_lift_inside"), 11)
                 + g(s.get("gen_steps"), 7, 2))
    log.info("out% = disoccluded pixels BEYOND the source frame (extrapolation);")
    log.info("in%  = disoccluded pixels inside it, hidden behind something.")
    log.info("steps = generation steps per view (1 = one-shot; see --max_step_deg).")
    log.info("=" * 78)


# ─────────────────────────────────────────────────────────────────────────────
#  2. CROSS-VIEW ACTOR IDENTITY
# ─────────────────────────────────────────────────────────────────────────────
def eval_identity(checkpoint: str, data_dir: str, output: str,
                  n_samples: int = 100, min_identity_box: int = MIN_IDENTITY_BOX,
                  num_inference_steps: int = 30,
                  mixed_precision: str = "no",
                  pretrained_model: Optional[str] = None,
                  guidance_scale: Optional[float] = None,
                  known_blend: Optional[float] = None,
                  cfg: Optional[Config] = None, split: str = "val",
                  use_ema: bool = True,
                  allow_ema_mismatch: bool = False,
                  actor_guidance: Optional[float] = None):
    """
    Is the person at +40 degrees the SAME person?

    For every actor visible in both views, embed four crops and compare each
    against the actor's SOURCE crop:

      target  (real CARLA target frame)  -- the upper bound. This is what
                                            "same actor, new view" scores
                                            when the pixels are real.
      model   (generated view)           -- the number under test.
      coarse  (geometry only)            -- the do-nothing control.
      other   (a DIFFERENT actor in the
               generated view)           -- the negative control, without
                                            which a high cosine means nothing
                                            (all pedestrian crops look alike
                                            to a texture embedding).

    Stratified two ways. heavily_occluded / mostly_visible split on the
    actor's visibility in the TARGET view -- what every result up to
    2026-10-05 used, although this docstring used to say "source". The claim
    is about actors the SOURCE frame barely showed (the crowded-scene case,
    and the case OmniRe never meets: it has seen every actor from many
    angles), so src_occluded / src_visible split on SOURCE-view visibility:
    exact from amodal.npz when the sample has one (amodal_capture.py), else
    estimated from the reconstruction's own solo render at the source pose
    (amodal_areas with an identity move -- proxies built from the visible part,
    so it UNDER-estimates what was hidden; src_visibility_exact says which).
    """
    # cfg is injectable so `selftest` can drive these commands at a
    # cheap resolution with a stubbed network. None keeps the previous
    # behaviour exactly. A command that hardcodes its own global config
    # cannot be tested without a GPU, which is how three plumbing bugs
    # reached the cluster before anyone saw them.
    cfg = cfg or Config()
    bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                         guidance_scale_override=guidance_scale,
                         known_blend_override=known_blend,
                         use_ema=use_ema,
                         allow_ema_mismatch=allow_ema_mismatch,
                         actor_guidance_override=actor_guidance)
    embedder = ActorEmbedder(bundle.device)
    percep = PerceptualScorer(bundle.device)
    records = []
    skipped_small = 0
    failures = _FailureTracker("eval_identity")

    for batch, i, parts in _val_iter(data_dir, cfg, n_samples, split):
        try:
            move = _move_from_batch(batch, i, cfg)
            assets = scene_from_carla_batch(batch, i, cfg, parts)
            coarse, hole, inst, sky, seg_t = render_provenance(assets, move)
            gen = generate_view(bundle, assets, coarse, hole, seg_t, move,
                                num_inference_steps=num_inference_steps)
            tgt = _to_uint8(batch["tgt_rgb"][i])
            recs = actor_records(assets, inst, move)
            src_vis = _source_visibility(assets, Path(data_dir) / batch["sample_name"][i])
        except Exception as e:
            failures.record(batch["sample_name"][i], e)
            continue
        failures.succeeded()

        # Source-view embeddings, keyed by actor.
        src_emb = {}
        for r in recs:
            actor = assets.actor_by_id(r["instance_id"])
            sbox = _bbox_from_mask(actor["mask"]) if actor.get("mask") is not None else None
            if sbox is not None:
                src_emb[r["instance_id"]] = embedder.embed(assets.image, sbox)

        gen_emb = {r["instance_id"]: embedder.embed(gen, r["bbox_xywh"]) for r in recs}

        for r in recs:
            aid = r["instance_id"]
            bw, bh = r["bbox_xywh"][2], r["bbox_xywh"][3]
            if max(bw, bh) < min_identity_box or min(bw, bh) < MIN_IDENTITY_SHORT_SIDE:
                skipped_small += 1
                continue
            e_src = src_emb.get(aid)
            if e_src is None:
                continue
            e_gen = gen_emb.get(aid)
            e_tgt = embedder.embed(tgt, r["bbox_xywh"])
            e_cor = embedder.embed(coarse, r["bbox_xywh"])
            # Negative control: the same source actor against a DIFFERENT
            # actor's crop in the generated view.
            other = next((o for o in recs if o["instance_id"] != aid), None)
            e_oth = gen_emb.get(other["instance_id"]) if other else None

            fid = actor_fidelity(gen, tgt, coarse, r["bbox_xywh"], percep)
            records.append({
                **fid,
                "sample": batch["sample_name"][i],
                "instance_id": aid,
                "category": r["category"],
                "delta_mag": round(move.angle_deg(), 2),
                "move_type": move.move_type,
                "tgt_visibility": r["visibility"],
                "source_area_px": r["source_area_px"],
                "src_visibility": src_vis.get(aid, (None, False))[0],
                "src_visibility_exact": src_vis.get(aid, (None, False))[1],
                "box_w": int(bw),
                "box_h": int(bh),
                "cos_model": _cos(e_src, e_gen),
                "cos_target": _cos(e_src, e_tgt),
                "cos_coarse": _cos(e_src, e_cor),
                "cos_other": _cos(e_src, e_oth),
            })
        if len(records) and len(records) % 50 < 2:
            log.info(f"  {len(records)} actor comparisons ...")

    if not records:
        failures.raise_summary(
            "No actors scored. If no sample FAILED, the val split simply has no "
            "actors large enough to compare (MIN_ACTOR_PX)."
        )

    summary = _summarise_identity(records)
    if skipped_small:
        log.info(f"Skipped {skipped_small} actor(s): long side under "
                 f"{min_identity_box}px or short side under "
                 f"{MIN_IDENTITY_SHORT_SIDE}px (see MIN_IDENTITY_BOX)")
    out = {"checkpoint": checkpoint, "epoch": bundle.epoch, "split": split,
           "ema": bundle.ema_status, "backend": bundle.backend,
           "actor_guidance": bundle.actor_guidance,
           **_run_stamp(),
           "n_actors": len(records), "min_identity_box": min_identity_box,
           "skipped_small_boxes": skipped_small,
           "summary": summary, "records": records}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    _print_identity_table(summary, len(records))
    log.info(f"Wrote {output}")
    return out


def _source_visibility(assets: "SceneAssets", sample_dir: Path) -> Dict[int, tuple]:
    """actor id -> (visible/amodal in the SOURCE view, exact?). Exact from
    amodal.npz when the sample carries one; otherwise the reconstruction's
    solo render at the source pose (biased: see eval_identity)."""
    out: Dict[int, tuple] = {}
    rec = None
    try:
        from amodal_data import has_amodal, load_amodal
        if has_amodal(sample_dir):
            rec = load_amodal(sample_dir)
    except Exception as e:                          # never fatal for the eval
        log.debug(f"amodal record unreadable for {sample_dir}: {e}")
    est = amodal_areas(assets, CameraMove())
    for actor in assets.actors:
        aid = int(actor["instance_id"])
        vis = int(actor["mask"].sum()) if actor.get("mask") is not None else 0
        if rec is not None:
            j = rec.index_of(aid)
            if j is not None and rec.ok(j) and int(rec["src_amodal_px"][j]) > 0:
                out[aid] = (round(min(1.0, int(rec["src_visible_px"][j])
                                      / int(rec["src_amodal_px"][j])), 4), True)
                continue
        amo = int(est.get(aid, 0))
        if vis > 0 and amo > 0:
            out[aid] = (round(min(1.0, vis / amo), 4), False)
    return out


def _summarise_identity(records: List[dict]) -> dict:
    def agg(sub):
        if not sub:
            return {}
        m = _mean([r["cos_model"] for r in sub])
        o = _mean([r["cos_other"] for r in sub])
        t = _mean([r["cos_target"] for r in sub])
        # ABSOLUTE margin over the negative control. The only part of the raw
        # cosine that carries information: a texture embedding scores every
        # pedestrian crop highly against every other, so cos_model alone is
        # uninterpretable.
        margin = round(m - o, 4) if m is not None and o is not None else None
        # ...and the same margin as a FRACTION of the one the real target
        # frame achieves. 1.0 = the generated actor is as identifiable as the
        # real novel view of it; 0.0 = no better than a different actor.
        # This is the number to quote, because it is bounded and it carries
        # its own ceiling with it.
        # The CEILING is what the real target frame itself achieves over the
        # negative control. It is the discriminative headroom the embedder has
        # on this data, and it is the precondition for every other number here
        # meaning anything.
        #
        # Job 63445461 measured it at 0.02 overall and NEGATIVE on people --
        # i.e. a real novel view of a person was LESS similar to its source
        # crop than a different actor was. At that point `margin` and `norm`
        # are ratios of noise (that run printed norm=1.20 from 0.024/0.020),
        # and quoting them would be inventing a result. So the ceiling is
        # printed next to them, and norm is suppressed unless the ceiling
        # clears MIN_IDENTITY_CEILING.
        ceiling = (t - o) if (t is not None and o is not None) else None
        norm = (round(margin / ceiling, 4)
                if margin is not None and ceiling is not None
                and ceiling >= MIN_IDENTITY_CEILING else None)
        def flift_psnr(rs):
            v = [r["actor_psnr_model"] - r["actor_psnr_coarse"] for r in rs
                 if r.get("actor_psnr_model") is not None
                 and r.get("actor_psnr_coarse") is not None]
            return _mean(v)

        def flift_percep(rs):
            # coarse MINUS model: lower perceptual distance is better, so this
            # keeps "positive = the model wins" true here too.
            v = [r["actor_lpips_coarse"] - r["actor_lpips_model"] for r in rs
                 if r.get("actor_lpips_model") is not None
                 and r.get("actor_lpips_coarse") is not None]
            return _mean(v)

        return {
            "n": len(sub),
            # ── per-actor fidelity (the quotable block) ──────────────────
            "actor_psnr_model": _mean([r.get("actor_psnr_model") for r in sub]),
            "actor_psnr_coarse": _mean([r.get("actor_psnr_coarse") for r in sub]),
            "actor_lpips_model": _mean([r.get("actor_lpips_model") for r in sub]),
            "actor_lpips_coarse": _mean([r.get("actor_lpips_coarse") for r in sub]),
            "actor_psnr_lift": flift_psnr(sub),
            "actor_percep_lift": flift_percep(sub),
            "actor_percep_lift_cal": _mean([r["actor_lpcal_coarse"] - r["actor_lpcal_model"]
                                            for r in sub
                                            if r.get("actor_lpcal_model") is not None
                                            and r.get("actor_lpcal_coarse") is not None]),
            # ── re-ID style cosines (diagnostic only, see actor_fidelity) ─
            "cos_model": m,
            "cos_target": t,
            "cos_coarse": _mean([r["cos_coarse"] for r in sub]),
            "cos_other": o,
            "identity_margin": margin,
            "identity_margin_norm": norm,
            "ceiling": round(ceiling, 4) if ceiling is not None else None,
            "ceiling_usable": bool(ceiling is not None and ceiling >= MIN_IDENTITY_CEILING),
            "median_box_px": _mean([max(r["box_w"], r["box_h"]) for r in sub]),
        }

    vis = [r["tgt_visibility"] for r in records]
    med_vis = float(np.median(vis)) if vis else 0.5
    out = {
        "all": agg(records),
        "person": agg([r for r in records if r["category"] == "person"]),
        "vehicle": agg([r for r in records if r["category"] != "person"]),
        "heavily_occluded": agg([r for r in records if r["tgt_visibility"] <= med_vis]),
        "mostly_visible": agg([r for r in records if r["tgt_visibility"] > med_vis]),
    }
    sv = [r["src_visibility"] for r in records if r.get("src_visibility") is not None]
    if sv:
        med_sv = float(np.median(sv))
        out["src_occluded"] = agg([r for r in records if r.get("src_visibility") is not None
                                   and r["src_visibility"] <= med_sv])
        out["src_visible"] = agg([r for r in records if r.get("src_visibility") is not None
                                  and r["src_visibility"] > med_sv])
        out["src_split_at"] = round(med_sv, 4)
        out["src_exact_frac"] = round(float(np.mean([bool(r.get("src_visibility_exact"))
                                                     for r in records
                                                     if r.get("src_visibility") is not None])), 4)
    for t in sorted({r.get("move_type", "inplace") for r in records}):
        out[f"move_{t}"] = agg([r for r in records if r.get("move_type", "inplace") == t])
    return out


def _print_identity_table(summary: dict, n: int):
    log.info("")
    log.info("=" * 86)
    log.info(f"PER-ACTOR FIDELITY  (n={n} actors)   <-- the quotable table")
    log.info("=" * 86)
    log.info(f"{'stratum':<18}{'n':>5}{'PSNR mdl':>10}{'PSNR crs':>10}{'PSNR LIFT':>11}"
             f"{'VGGd mdl':>11}{'VGGd crs':>11}{'P-LIFT':>9}{'P-LIFTcal':>10}")
    log.info("-" * 86)
    keys = ["all", "person", "vehicle", "heavily_occluded", "mostly_visible",
            "src_occluded", "src_visible"]
    keys += sorted(k for k in summary if k.startswith("move_"))
    for key in keys:
        st = summary.get(key) or {}
        if not st:
            continue

        def ff(v, w, d=3):
            return f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'--':>{w}}"
        log.info(f"{key:<18}{st.get('n', 0):>5}"
                 + ff(st.get("actor_psnr_model"), 10, 2)
                 + ff(st.get("actor_psnr_coarse"), 10, 2)
                 + ff(st.get("actor_psnr_lift"), 11, 2)
                 + ff(st.get("actor_lpips_model"), 11, 4)
                 + ff(st.get("actor_lpips_coarse"), 11, 4)
                 + ff(st.get("actor_percep_lift"), 9, 4)
                 + ff(st.get("actor_percep_lift_cal"), 10, 4))
    log.info("-" * 86)
    log.info("The generated actor crop vs the REAL target crop, with the coarse render as")
    log.info("  the baseline. VGGd = uncalibrated VGG feature distance (the columns used to")
    log.info("  say LPIPS; they never were). P-LIFTcal = the same lift with calibrated LPIPS,")
    log.info("  '--' unless `lpips` is installed. No embedding, no discrimination headroom -- just")
    log.info("  'did we render this actor where and how it should be'. LIFT columns are")
    log.info("  model minus coarse (sign flipped for LPIPS), so positive always means the")
    log.info("  model wins. heavily_occluded / mostly_visible split on TARGET-view")
    log.info("  visibility; src_occluded / src_visible on what the SOURCE photo showed")
    log.info(f"  (the crowded-scene claim; exact for {100 * summary.get('src_exact_frac', 0):.0f}% "
             f"of actors, the rest estimated).")
    log.info("=" * 86)

    log.info("")
    log.info("=" * 86)
    log.info(f"CROSS-VIEW ACTOR IDENTITY  (n={n})   <-- DIAGNOSTIC ONLY, see below")
    log.info("=" * 86)
    log.info(f"{'stratum':<18}{'n':>5}{'model':>8}{'target':>8}"
             f"{'coarse':>8}{'other':>8}{'margin':>8}{'CEILING':>9}{'norm':>7}{'box':>6}")
    log.info("-" * 78)
    for key in ("all", "person", "vehicle", "heavily_occluded", "mostly_visible"):
        s = summary.get(key) or {}
        if not s:
            continue

        def f(v, w=9):
            return f"{v:>{w}.4f}" if isinstance(v, (int, float)) else f"{'--':>{w}}"
        box = s.get("median_box_px")
        log.info(f"{key:<18}{s.get('n', 0):>5}" + f(s.get("cos_model"), 8)
                 + f(s.get("cos_target"), 8) + f(s.get("cos_coarse"), 8)
                 + f(s.get("cos_other"), 8) + f(s.get("identity_margin"), 8)
                 + f(s.get("ceiling"), 9)
                 + f(s.get("identity_margin_norm"), 7)
                 + (f"{box:>6.0f}" if isinstance(box, (int, float)) else f"{'--':>6}")
                 + ("" if s.get("ceiling_usable") else "   <- ceiling too low, norm suppressed"))
    log.info("-" * 78)
    log.info("CEILING = target - other: how well the embedder separates a REAL novel view")
    log.info(f"       of an actor from a DIFFERENT actor. Below {MIN_IDENTITY_CEILING} it has no")
    log.info("       discriminative power on this data and NOTHING in this table is")
    log.info("       quotable -- margin and norm both become ratios of noise. A NEGATIVE")
    log.info("       ceiling means the real target crop was less similar to the source")
    log.info("       than a different actor's crop: a statement about the embedder, not")
    log.info("       about the model. Raise --min_identity_box, or use a real re-ID")
    log.info("       backbone, before reading anything else here.")
    log.info("norm = margin / ceiling: 1.0 means the generated actor is as identifiable")
    log.info("       as a REAL novel view of it. Only printed when the ceiling is usable.")
    log.info("")
    log.info("THIS TABLE IS NOT QUOTABLE and is kept only as a record of why.")
    log.info("  It asks 'is this the same actor as in the source?', which needs an")
    log.info("  embedding that separates one pedestrian from another. A VGG texture")
    log.info("  embedding cannot, on crops this small: stretching gave a NEGATIVE ceiling")
    log.info("  on people (63529983), and letterboxing made the black padding dominate --")
    log.info("  model, target and coarse then score identically within each class and the")
    log.info("  vehicle ceiling falls to 0.002 (63532968). Two failure modes, same cause.")
    log.info("  The question only needs re-ID when there is no ground truth, and CARLA")
    log.info("  gives us the target frame -- so the table above measures it directly")
    log.info("  instead. Replace this with a real re-ID backbone or drop it.")
    log.info("=" * 86)


# ─────────────────────────────────────────────────────────────────────────────
#  2b. AMODAL EVALUATION  (paper-plan option 3; needs amodal_capture.py data)
# ─────────────────────────────────────────────────────────────────────────────
AMODAL_CATS = ((1, "observed"), (2, "occluded"), (3, "unseen"))
# The hidden-part metric suite (2026-10-30, amodal_strategy.md F, for the
# fresh-town plan). B2 found the amodal ground truth draws each person 1-2 px
# wider than the photo: classify_actor_pixels(split_band=True) labels those
# "occluded" pixels whose source pixel shows nothing nearer as the BAND (4).
#   occluded         as before (band included), for continuity with every
#                    number reported so far;
#   occluded_strict  the band removed: something nearer really hid it;
# every part also gets a LOW-FREQUENCY SSE (both images Gaussian-blurred,
# sigma AMODAL_LF_SIGMA px): colour and shape, not texture -- where the
# refiners trade PSNR for perceptual quality; and the summary a stratum of
# people at least AMODAL_HID20 hidden in the source (power, no slivers).
AMODAL_PARTS = ("observed", "occluded", "unseen", "occluded_strict")
AMODAL_LF_SIGMA = 3.0
AMODAL_HID20 = 0.2


def classify_actor_pixels(inst_id: int, tgt_inst: np.ndarray, tgt_depth: np.ndarray,
                          src_inst: np.ndarray, src_depth: np.ndarray,
                          src_amodal, cam_src, cam_tgt,
                          abs_tol: float = 0.15, rel_tol: float = 0.03,
                          split_band: bool = False) -> np.ndarray:
    """
    Label every pixel of actor `inst_id` in the REAL target frame by what the
    SOURCE photo showed of that same surface point (GT depth both views):

      1 observed  the source photo shows it (same id, same depth)
      2 occluded  it lies inside the actor's source AMODAL mask at the right
                  depth, but something in front hid it -- "what was behind the
                  van". Only simulator amodal ground truth can tell these
                  apart from:
      3 unseen    the actor's own far side, or outside the source frame
      4 band      (split_band=True) an "occluded" pixel whose source pixel
                  shows nothing NEARER than the point -- the amodal ground
                  truth's wider outline (B2), not something in front

    src_amodal: the record's source-view crop (box, rgb, mask, depth) or None
    (then nothing can be called occluded). cam_src / cam_tgt:
    amodal_capture.Camera from camera.json. -> (H, W) uint8, 0 = not the actor.
    """
    H, W = tgt_inst.shape
    lab = np.zeros((H, W), np.uint8)
    ys, xs = np.nonzero(tgt_inst == inst_id)
    if ys.size == 0:
        return lab
    P = cam_tgt.backproject(xs.astype(np.float64), ys.astype(np.float64),
                            tgt_depth[ys, xs].astype(np.float64))
    u, v, z = cam_src.project(P)
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (z > 0.1)
    tol = abs_tol + rel_tol * np.abs(z)
    obs = np.zeros(ys.size, bool)
    occ = np.zeros(ys.size, bool)
    k = np.nonzero(inside)[0]
    obs[k] = ((src_inst[vi[k], ui[k]] == inst_id)
              & (np.abs(src_depth[vi[k], ui[k]] - z[k]) < tol[k]))
    if src_amodal is not None:
        (x0, y0, x1, y1), _rgb, amask, adepth = src_amodal
        kk = k[(ui[k] >= x0) & (ui[k] < x1) & (vi[k] >= y0) & (vi[k] < y1) & ~obs[k]]
        if kk.size:
            yy, xx = vi[kk] - y0, ui[kk] - x0
            occ[kk] = amask[yy, xx] & (np.abs(adepth[yy, xx] - z[kk]) < tol[kk])
    lab[ys, xs] = 3
    lab[ys[obs], xs[obs]] = 1
    lab[ys[occ], xs[occ]] = 2
    if split_band:
        nearer = np.zeros(ys.size, bool)
        nearer[k] = src_depth[vi[k], ui[k]] < z[k] - tol[k]
        band = occ & ~nearer
        lab[ys[band], xs[band]] = 4
    return lab


# ─────────────────────────────────────────────────────────────────────────────
#  AMODAL ORACLE CEILINGS (2026-10-29)
# ─────────────────────────────────────────────────────────────────────────────
# On Town05 the completer paints only ~23% of the hidden person pixels a move
# uncovers. Before building anything to raise that, the oracle says what a
# perfect completer would buy on the coarse render: coarse_amodal --oracle
# replaces the completer's output, for every person with usable ground truth,
#   mask      the TRUE whole-body mask, in the completer's colours;
#   mask_rgb  the true mask and the TRUE hidden colours (the occluder-free
#             re-render amodal_capture.py recorded).
# Completer -> mask is what a better mask can buy, mask -> mask_rgb what better
# colours can buy; what is left is the flat billboard (and the depth it sits
# at). Both obey the completer's own rules -- added pixels only inside
# `allowed` and its window -- so a zero move still renders exactly as without
# a completer.
# B2 (2026-10-30). Job 66956254 found `allowed` keeps only 60% of the true
# hidden pixels, so no completer can paint the other 40%:
#   mask_rgb_free  mask_rgb outside `allowed` too (still inside the window).
#                  The zero-move invariant does not hold; only this
#                  measurement uses it. Paired with mask_rgb, it is what the
#                  rule costs.
# Every oracle run also splits the excluded pixels by what the photo shows
# there -- something nearer by less than the margin, something at the
# person's own depth, something behind them; within 2 px of the visible part;
# the same person, another person, a vehicle -- and counts what a smaller
# margin would let in.
AMODAL_ORACLES = ("mask", "mask_rgb", "mask_rgb_free")
_ORACLE_STAT_KEYS = ("people", "people_gt", "people_no_gt", "gt_hidden_px", "allowed_px",
                     "in_window_px", "oracle_added_px", "completer_added_px",
                     "completer_hit_px",
                     "excl_nearer_px", "excl_level_px", "excl_behind_px", "excl_edge_px",
                     "excl_own_px", "excl_person_px", "excl_vehicle_px",
                     "allowed_m25_px", "allowed_m10_px", "in_window_all_px",
                     "oracle_outside_allowed_px")
EXCL_EDGE_PX = 2                         # "within 2 px of the visible part"
ALLOWED_TRY = {"allowed_m25_px": (0.25, 0.025), "allowed_m10_px": (0.10, 0.01)}


def _paint_box(mask_box: np.ndarray, box, H: int, W: int) -> np.ndarray:
    """A box-space mask (box (x0, y0, x1, y1) exclusive, possibly past the
    frame) painted into an (H, W) frame."""
    x0, y0, x1, y1 = (int(v) for v in box)
    out = np.zeros((H, W), bool)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 > cx0 and cy1 > cy0:
        out[cy0:cy1, cx0:cx1] = mask_box[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def amodal_oracle_hook(rec, gate, mode: str, cfg: Config, stats: dict):
    """A person_hook (_assemble) for one sample: every person whose source-view
    amodal record passes `gate` gets the oracle's completion (see above) in
    place of the completer's -- or none, when nothing hidden is allowed;
    everyone else keeps the completer's own. `stats` (keys _ORACLE_STAT_KEYS)
    accumulates where the ground-truth hidden pixels go in the source view --
    beyond the completer's `allowed`, outside its window, added -- and how many
    of them the completer itself had added."""
    if mode not in AMODAL_ORACLES:
        raise SystemExit(f"oracle must be one of {AMODAL_ORACLES}, got {mode!r}")
    from amodal_completer import (NEAR_ABS_M, NEAR_REL, crop_window, get_completer,
                                  nearer_than, person_window, visible_box)
    comp = get_completer(cfg.amodal_completer, getattr(cfg, "amodal_completer_tag", "") or None)
    free = mode == "mask_rgb_free"
    ring = np.ones((2 * EXCL_EDGE_PX + 1,) * 2, np.uint8)

    def hook(persons, parsed, image_np):
        depth, labels, inst = parsed["depth_map"], parsed["label_map"], parsed["instance_map"]
        H, W = depth.shape
        for p in persons:
            stats["people"] += 1
            j = rec.index_of(p["instance_id"])
            if j is None or int(rec["cls"][j]) != 0 or not gate.usable(rec, j, "src"):
                stats["people_no_gt"] += 1
                continue
            vis, zc = np.asarray(p["mask"], bool), float(p["depth_m"])
            whole = rec.full_mask(j, "src", H, W) | vis
            gt_hidden = whole & ~vis
            near = nearer_than(depth, zc, vis)
            allowed = gt_hidden & near
            wx0, wy0, wx1, wy1 = person_window(visible_box(vis), zc, cfg.focal_length, (H, W))
            in_win = np.zeros((H, W), bool)
            in_win[max(0, wy0):min(H, wy1), max(0, wx0):min(W, wx1)] = True
            stats["people_gt"] += 1
            stats["gt_hidden_px"] += int(gt_hidden.sum())
            stats["allowed_px"] += int(allowed.sum())
            stats["in_window_px"] += int((allowed & in_win).sum())
            stats["in_window_all_px"] += int((gt_hidden & in_win).sum())
            # the hidden pixels `allowed` excludes, by what the photo shows there
            excl, m = gt_hidden & ~near, max(NEAR_ABS_M, NEAR_REL * zc)
            stats["excl_nearer_px"] += int((excl & (depth < zc)).sum())
            stats["excl_level_px"] += int((excl & (depth >= zc) & (depth < zc + m)).sum())
            stats["excl_behind_px"] += int((excl & (depth >= zc + m)).sum())
            stats["excl_edge_px"] += int((excl & cv2.dilate(vis.astype(np.uint8), ring)
                                          .astype(bool)).sum())
            same = inst == int(p["instance_id"])
            stats["excl_own_px"] += int((excl & same).sum())
            stats["excl_person_px"] += int((excl & ~same & (labels == 1)).sum())
            stats["excl_vehicle_px"] += int((excl & ~same & (labels == 2)).sum())
            for key, (ab, rel) in ALLOWED_TRY.items():
                stats[key] += int((gt_hidden & (depth < zc - max(ab, rel * zc))).sum())
            own = p.get("amodal")
            if own is not None:
                done = _paint_box(own["hidden"], own["box"], H, W)
                stats["completer_added_px"] += int(done.sum())
                stats["completer_hit_px"] += int((done & gt_hidden).sum())
            a = comp.complete(image_np, depth, [(vis, zc)], cfg.focal_length, force=[whole],
                              free=free)[0]
            if a is not None and mode in ("mask_rgb", "mask_rgb_free"):
                (x0, y0, x1, y1), rgb, mask, _d = rec.crop(j, "src")
                gt_rgb = np.zeros((H, W, 3), np.uint8)
                gt_rgb[y0:y1, x0:x1][mask] = rgb[mask]
                a["texture"][a["hidden"]] = crop_window(gt_rgb, a["box"], 0)[a["hidden"]]
            if a is None:
                p.pop("amodal", None)
            else:
                p["amodal"] = a
                stats["oracle_added_px"] += int(a["hidden"].sum())
                stats["oracle_outside_allowed_px"] += int(
                    (_paint_box(a["hidden"], a["box"], H, W) & ~near).sum())
    return hook


def _log_oracle_stats(mode: str, s: dict) -> None:
    pct = lambda a, b: f"{100.0 * a / b:.0f}%" if b else "-"
    log.info(f"ORACLE '{mode}' -- source view, the {s['people_gt']} people with usable ground "
             f"truth ({s['people_no_gt']} of {s['people']} without it kept the completer's "
             f"completion):")
    log.info(f"  ground-truth hidden pixels {s['gt_hidden_px']}: {pct(s['allowed_px'], s['gt_hidden_px'])} "
             f"inside `allowed` (something nearer in the photo), "
             f"{pct(s['in_window_px'], s['gt_hidden_px'])} also inside the window, "
             f"{pct(s['oracle_added_px'], s['gt_hidden_px'])} added by the oracle")
    log.info(f"  the completer itself added {s['completer_added_px']} px for these people: recall "
             f"{pct(s['completer_hit_px'], s['gt_hidden_px'])} of the hidden pixels, precision "
             f"{pct(s['completer_hit_px'], s['completer_added_px'])}")
    ex = s["gt_hidden_px"] - s["allowed_px"]
    if ex:
        other = ex - s["excl_own_px"] - s["excl_person_px"] - s["excl_vehicle_px"]
        log.info(f"  the {ex} hidden px OUTSIDE `allowed`, by what the photo shows there: something "
                 f"nearer by less than the margin {pct(s['excl_nearer_px'], ex)}, at the person's "
                 f"own depth {pct(s['excl_level_px'], ex)}, behind them "
                 f"{pct(s['excl_behind_px'], ex)}; within {EXCL_EDGE_PX} px of the visible part "
                 f"{pct(s['excl_edge_px'], ex)}")
        log.info(f"    ... the same person {pct(s['excl_own_px'], ex)}, another person "
                 f"{pct(s['excl_person_px'], ex)}, a vehicle {pct(s['excl_vehicle_px'], ex)}, "
                 f"anything else {pct(other, ex)}")
    hid = s["gt_hidden_px"]
    log.info(f"  a smaller margin would let in: max(0.25 m, 2.5%) {pct(s['allowed_m25_px'], hid)}, "
             f"max(0.1 m, 1%) {pct(s['allowed_m10_px'], hid)}, anything nearer "
             f"{pct(s['allowed_px'] + s['excl_nearer_px'], hid)} of the hidden px (today "
             f"{pct(s['allowed_px'], hid)}); the window holds {pct(s['in_window_all_px'], hid)}"
             + (f"; this oracle painted {s['oracle_outside_allowed_px']} px outside `allowed`"
                if mode == "mask_rgb_free" else ""))


def eval_amodal(checkpoint: Optional[str], data_dir: str, output: str, n_samples: int = 0,
                num_inference_steps: int = 30, mixed_precision: str = "no",
                pretrained_model: Optional[str] = None,
                guidance_scale: Optional[float] = None,
                known_blend: Optional[float] = None,
                cfg: Optional[Config] = None, split: str = "val",
                use_ema: bool = True, allow_ema_mismatch: bool = False,
                min_px: int = 20, actor_guidance: Optional[float] = None,
                coarse_only: bool = False, amodal_completer: Optional[str] = None,
                oracle: Optional[str] = None):
    """
    THE AMODAL MEASUREMENT (plan item G, made exact). For every actor with
    amodal ground truth, its pixels in the real target frame are split by
    classify_actor_pixels into observed / occluded / unseen, and the generated
    view is scored against the real target on each part separately, with the
    coarse render as the do-nothing control.

    The "occluded" row is the one amodal supervision exists for: surface the
    source photo DID contain, behind another object. A model that only copies
    and smears what it saw cannot win there; a model whose actor codes carry
    the hidden appearance can. "unseen" (the far side) is pure invention for
    every method -- a control row: amodal supervision should help it less.

    Needs a dataset collected by amodal_capture.py (val = Town02, test =
    Town05 in carla_data_amodal). Run once per checkpoint on the SAME split,
    then compare_amodal for paired differences with bootstrap CIs.

    coarse_only=True (the amodal front-end's check, 2026-10-21): no checkpoint
    and no diffusion -- the "model" IS the coarse render, rendered with
    `amodal_completer` or without one. Two such runs paired by compare_amodal
    say what the completer alone does to the coarse render, in minutes. Every
    run also records, per part, how many pixels the coarse render covered
    (not a hole), how many the completion painted, and how many the
    target-view labels gave the actor's own class.

    oracle (2026-10-29, coarse_only with a completer): "mask" or "mask_rgb" --
    the completer's output replaced by ground truth for every person who has
    it (amodal_oracle_hook); the run then measures that ceiling.
    "mask_rgb_free" (2026-10-30) is mask_rgb outside `allowed` too: what that
    rule costs.
    """
    from amodal_data import has_amodal, load_amodal, AmodalGate, hidden_fraction
    from amodal_capture import Camera, tf_matrix

    cfg = cfg or Config()
    if oracle is not None:
        if oracle not in AMODAL_ORACLES:
            raise SystemExit(f"oracle must be one of {AMODAL_ORACLES}, got {oracle!r}")
        if not (coarse_only and amodal_completer):
            raise SystemExit("--oracle measures the coarse render with ground truth in place "
                             "of the completer's output: it needs coarse_amodal and "
                             "--amodal_completer (the completer it is compared with)")
    ostats = {k: 0 for k in _ORACLE_STAT_KEYS}
    if coarse_only:
        apply_saved_frontend(cfg, {"amodal_completer": amodal_completer},
                             source=f"--amodal_completer {amodal_completer}" if amodal_completer
                             else "coarse-only, no completer")
        bundle = None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if amodal_completer:
            raise SystemExit("--amodal_completer is for --coarse_only: a checkpoint renders "
                             "with the completer it was trained on (apply_saved_frontend)")
        bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                             guidance_scale_override=guidance_scale,
                             known_blend_override=known_blend,
                             use_ema=use_ema, allow_ema_mismatch=allow_ema_mismatch,
                             actor_guidance_override=actor_guidance)
        device = bundle.device
    percep = PerceptualScorer(device)
    gate = AmodalGate()
    records: List[dict] = []
    n_samples_used = 0
    failures = _FailureTracker("eval_amodal")

    for batch, i, parts in _val_iter(data_dir, cfg, n_samples, split):
        name = batch["sample_name"][i]
        sd = Path(data_dir) / name
        if not has_amodal(sd):
            continue
        try:
            move = _move_from_batch(batch, i, cfg)
            rec = load_amodal(sd)
            hook = amodal_oracle_hook(rec, gate, oracle, cfg, ostats) if oracle else None
            assets = scene_from_carla_batch(batch, i, cfg, parts, person_hook=hook)
            coarse, hole, inst, sky, seg_t, completed = render_provenance(
                assets, move, with_completed=True)
            gen = (coarse if coarse_only else
                   generate_view(bundle, assets, coarse, hole, seg_t, move,
                                 num_inference_steps=num_inference_steps))
            tgt = _to_uint8(batch["tgt_rgb"][i])
            with open(sd / "camera.json") as f:
                cam = json.load(f)
        except Exception as e:
            failures.record(name, e)
            continue
        failures.succeeded()
        n_samples_used += 1
        H, W = tgt.shape[:2]
        cam_src = Camera(tf_matrix(cam["source"]), cfg.focal_length, cfg.cx, cfg.cy, W, H)
        cam_tgt = Camera(tf_matrix(cam["target"]), cfg.focal_length, cfg.cx, cfg.cy, W, H)
        tgt_inst = batch["tgt_instance"][i, 0].numpy()
        tgt_depth = batch["tgt_depth"][i, 0].numpy()
        src_inst = batch["src_instance"][i, 0].numpy()
        src_depth = batch["src_depth"][i, 0].numpy()
        gen_lf, tgt_lf, coarse_lf = (cv2.GaussianBlur(a.astype(np.float32), (0, 0), AMODAL_LF_SIGMA)
                                     for a in (gen, tgt, coarse))
        for j in range(rec.n):
            if not gate.usable(rec, j, "src"):
                continue
            iid = int(rec["inst_id"][j])
            lab = classify_actor_pixels(iid, tgt_inst, tgt_depth, src_inst, src_depth,
                                        rec.crop(j, "src"), cam_src, cam_tgt, split_band=True)
            box = _bbox_from_mask(lab > 0)
            if box is None:
                continue
            x, y, w, h = box
            row = {"sample": name, "instance_id": iid,
                   "category": "person" if int(rec["cls"][j]) == 0 else "vehicle",
                   "src_hidden_frac": round(hidden_fraction(rec, j, "src"), 4),
                   **_move_row(move), "occluded_band_px": int((lab == 4).sum())}
            own_label = 1 if int(rec["cls"][j]) == 0 else 2      # simple labels
            parts_m = {"observed": lab == 1, "occluded": (lab == 2) | (lab == 4),
                       "unseen": lab == 3, "occluded_strict": lab == 2}
            for key in AMODAL_PARTS:
                m = parts_m[key]
                n = int(m.sum())
                row[f"{key}_px"] = n
                row[f"{key}_covered_px"] = int((m & (hole == 0)).sum())
                row[f"{key}_completed_px"] = int((m & (completed > 0)).sum())
                row[f"{key}_labelled_px"] = int((m & (seg_t == own_label)).sum())
                if n < min_px:
                    continue
                g, t, c = gen[m].astype(np.float64), tgt[m].astype(np.float64), coarse[m].astype(np.float64)
                row[f"{key}_sse_model"] = float(((g - t) ** 2).sum())
                row[f"{key}_sse_coarse"] = float(((c - t) ** 2).sum())
                tl = tgt_lf[m].astype(np.float64)
                row[f"{key}_lfsse_model"] = float(((gen_lf[m] - tl) ** 2).sum())
                row[f"{key}_lfsse_coarse"] = float(((coarse_lf[m] - tl) ** 2).sum())
                mc = m[y:y + h, x:x + w]
                row[f"{key}_vggp_coarse"] = percep.distance(coarse[y:y + h, x:x + w],
                                                            tgt[y:y + h, x:x + w], mask=mc)
                row[f"{key}_vggp_model"] = (row[f"{key}_vggp_coarse"] if coarse_only else
                                            percep.distance(gen[y:y + h, x:x + w],
                                                            tgt[y:y + h, x:x + w], mask=mc))
            records.append(row)
        if n_samples_used % 25 == 0:
            log.info(f"  eval_amodal: {n_samples_used} samples, {len(records)} actors ...")

    if not records:
        failures.raise_summary("No actor with amodal ground truth was scored. Is --data_dir "
                               "a dataset collected by amodal_capture.py, with this split's town?")
    summary = _summarise_amodal(records)
    label = (checkpoint if not coarse_only else
             f"coarse render only, {'completer ' + cfg.amodal_completer_tag if cfg.amodal_completer else 'no completer'}"
             + (f", ORACLE {oracle}" if oracle else ""))
    out = {"checkpoint": checkpoint, "epoch": bundle.epoch if bundle else None, "split": split,
           "ema": bundle.ema_status if bundle else "n/a",
           "backend": bundle.backend if bundle else "coarse",
           "actor_guidance": bundle.actor_guidance if bundle else None,
           "coarse_only": coarse_only, "amodal_completer": cfg.amodal_completer,
           "amodal_completer_tag": cfg.amodal_completer_tag,
           **({"oracle": oracle, "oracle_stats": ostats} if oracle else {}),
           **_run_stamp(),
           "n_samples": n_samples_used, "n_actors": len(records),
           "summary": summary, "records": records}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    _print_amodal_table(summary, label)
    if oracle:
        _log_oracle_stats(oracle, ostats)
    log.info(f"Wrote {output}")
    return out


def _summarise_amodal(records: List[dict]) -> dict:
    def pooled_psnr(rs, key, who, err="sse"):
        sse = sum(r.get(f"{key}_{err}_{who}", 0.0) for r in rs if f"{key}_{err}_{who}" in r)
        npx = sum(r[f"{key}_px"] for r in rs if f"{key}_{err}_{who}" in r)
        if npx == 0 or sse <= 0:
            return None
        return round(10.0 * math.log10(255.0 ** 2 / (sse / (3.0 * npx))), 3)

    def agg(rs):
        out = {"n_actors": len(rs)}
        for key in AMODAL_PARTS:
            pm, pc = pooled_psnr(rs, key, "model"), pooled_psnr(rs, key, "coarse")
            vm = _mean([r.get(f"{key}_vggp_model") for r in rs])
            vc = _mean([r.get(f"{key}_vggp_coarse") for r in rs])
            out[key] = {
                "actors": sum(1 for r in rs if f"{key}_sse_model" in r),
                "px": int(sum(r.get(f"{key}_px", 0) for r in rs)),
                "psnr_model": pm, "psnr_coarse": pc,
                "psnr_lift": (round(pm - pc, 3) if pm is not None and pc is not None else None),
                "vggp_model": vm, "vggp_coarse": vc,
                "vggp_lift": (round(vc - vm, 4) if vm is not None and vc is not None else None),
                # 2026-10-30 (None for older records)
                "psnr_lf_model": pooled_psnr(rs, key, "model", "lfsse"),
                "psnr_lf_coarse": pooled_psnr(rs, key, "coarse", "lfsse"),
            }
            # Front-end coverage of this part (records from before 2026-10-21
            # lack the counts: None, not 0).
            npx = out[key]["px"]
            for what in ("covered", "completed", "labelled"):
                have = [r[f"{key}_{what}_px"] for r in rs if f"{key}_{what}_px" in r]
                out[key][f"{what}_frac"] = (round(sum(have) / npx, 4)
                                            if have and npx else None)
        band = [r["occluded_band_px"] for r in rs if "occluded_band_px" in r]
        out["occluded"]["band_frac"] = (round(sum(band) / out["occluded"]["px"], 4)
                                        if band and out["occluded"]["px"] else None)
        return out

    out = {"all": agg(records),
           "person": agg([r for r in records if r["category"] == "person"]),
           "vehicle": agg([r for r in records if r["category"] != "person"]),
           "turn_ge_40": agg([r for r in records if r.get("delta_mag", 0) >= 40]),
           "person_hid20": agg([r for r in records if r["category"] == "person"
                                and (r.get("src_hidden_frac") or 0.0) >= AMODAL_HID20])}
    for t in sorted({r.get("move_type", "inplace") for r in records}):
        out[f"move_{t}"] = agg([r for r in records if r.get("move_type", "inplace") == t])
    return out


def _print_amodal_table(summary: dict, label: str = ""):
    log.info("")
    log.info("=" * 92)
    log.info(f"AMODAL EVALUATION  {label}")
    log.info("  each actor's target-view pixels, split by what the SOURCE photo showed of them")
    log.info("=" * 92)
    log.info(f"{'stratum':<12}{'part':<10}{'actors':>7}{'px':>9}{'PSNR mdl':>10}{'PSNR crs':>10}"
             f"{'LIFT':>8}{'VGG mdl':>9}{'VGG crs':>9}{'P-LIFT':>8}")
    log.info("-" * 92)

    def ff(v, w, d):
        return f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'--':>{w}}"
    for stratum in ("all", "person", "vehicle", "turn_ge_40"):
        st = summary.get(stratum) or {}
        for _c, key in AMODAL_CATS:
            r = st.get(key) or {}
            log.info(f"{stratum:<12}{key:<10}{r.get('actors', 0):>7}{r.get('px', 0):>9}"
                     + ff(r.get("psnr_model"), 10, 2) + ff(r.get("psnr_coarse"), 10, 2)
                     + ff(r.get("psnr_lift"), 8, 2) + ff(r.get("vggp_model"), 9, 4)
                     + ff(r.get("vggp_coarse"), 9, 4) + ff(r.get("vggp_lift"), 8, 4))
        log.info("-" * 92)
    log.info("observed = the photo showed it; occluded = it was there, behind something")
    log.info("  (amodal supervision's target); unseen = far side / out of frame (a control:")
    log.info("  pure invention for every method). PSNR pooled over pixels; VGG is the")
    log.info("  uncalibrated masked feature distance (lower = better). LIFT = model minus")
    log.info("  coarse, sign set so positive = the model wins.")
    log.info("-" * 92)
    log.info("THE FRONT-END on each part: share of its pixels the coarse render covered (not a")
    log.info("hole), the amodal completion painted, and the target-view labels gave the")
    log.info("actor's own class")
    for stratum in ("person", "vehicle"):
        for _c, key in AMODAL_CATS:
            r = (summary.get(stratum) or {}).get(key) or {}
            if r.get("covered_frac") is None:
                continue
            log.info(f"  {stratum:<8}{key:<10} covered {r['covered_frac']:>7.1%}   completed "
                     f"{r['completed_frac']:>7.1%}   labelled {r['labelled_frac']:>7.1%}")
    occ = (summary.get("person") or {}).get("occluded") or {}
    if occ.get("band_frac") is not None:
        h20 = summary.get("person_hid20") or {}
        log.info("-" * 92)
        log.info(f"HIDDEN-PART METRICS (2026-10-30, amodal_strategy.md F), person: the outline band "
                 f"(amodal ground truth, nothing nearer in the photo) is {occ['band_frac']:.1%} of "
                 f"the occluded px")
        log.info(f"  {'':<30}{'actors':>7}{'PSNR mdl':>10}{'PSNR crs':>10}{'LF mdl':>9}"
                 f"{'LF crs':>9}{'VGG mdl':>9}")
        for name, r in (("occluded (as reported so far)", occ),
                        ("occluded_strict (band out)",
                         (summary.get("person") or {}).get("occluded_strict") or {}),
                        (f"  ... people >= {AMODAL_HID20:.0%} hidden",
                         h20.get("occluded_strict") or {})):
            log.info(f"  {name:<30}{r.get('actors', 0):>7}" + ff(r.get("psnr_model"), 10, 2)
                     + ff(r.get("psnr_coarse"), 10, 2) + ff(r.get("psnr_lf_model"), 9, 2)
                     + ff(r.get("psnr_lf_coarse"), 9, 2) + ff(r.get("vggp_model"), 9, 4))
        log.info(f"  LF = PSNR after a Gaussian blur (sigma {AMODAL_LF_SIGMA:g} px) of both images: "
                 f"colour and shape, not texture")
    log.info("=" * 92)


def compare_amodal(paths: List[str], output: Optional[str] = None) -> dict:
    """Paired comparison of eval_amodal runs on the SAME split: per actor
    (sample, instance_id) present in all runs, the difference in per-part
    PSNR and VGG against the FIRST run (run minus first), with a 95% CI.

    2026-10-27, for the test-town numbers: rows for all / person / vehicle
    (the completer only touches people, so pooling hides its effect), and the
    CI resamples whole FRAMES (_cluster_bootstrap_ci), as the per-actor
    provenance table does -- an image's actors share its move and noise draw.
    Actors are visited in sorted order, so the CI is the same on every run.
    `vs_first` keeps its old shape and holds the "all" rows; `by_category`
    has all three."""
    runs = []
    for pth in paths:
        with open(pth) as f:
            runs.append(json.load(f))
    keyed = [{(r["sample"], r["instance_id"]): r for r in run["records"]} for run in runs]
    common_keys = sorted(set(keyed[0]).intersection(*keyed[1:]) if len(keyed) > 1
                         else set(keyed[0]))
    out = {"runs": [{"path": p, "checkpoint": r.get("checkpoint"), "backend": r.get("backend"),
                     "epoch": r.get("epoch"),
                     "amodal_completer_tag": r.get("amodal_completer_tag") or ""}
                    for p, r in zip(paths, runs)],
           "n_paired_actors": len(common_keys), "ci": "frame-cluster bootstrap",
           "vs_first": {}, "by_category": {}}
    log.info(f"compare_amodal: {len(common_keys)} actors present in all {len(runs)} runs")

    def psnr1(r, key, err="sse"):
        n, sse = r.get(f"{key}_px", 0), r.get(f"{key}_{err}_model")
        if not n or sse is None or sse <= 0:
            return None
        return 10.0 * math.log10(255.0 ** 2 / (sse / (3.0 * n)))

    def in_cat(r, cat):
        if cat == "person_hid20":           # 2026-10-30: power, no slivers
            return r.get("category") == "person" and (r.get("src_hidden_frac") or 0.0) >= AMODAL_HID20
        return cat == "all" or r.get("category") == cat

    fmt = lambda v: "--" if v is None else f"{v:+.3f}"
    # the suite's rows (occluded_strict, low-frequency PSNR, person_hid20) only
    # for runs that recorded them, so older pairings print as before
    new = all(any("occluded_strict_px" in r for r in run["records"]) for run in runs)
    for b in range(1, len(runs)):
        by_cat = {}
        for cat in ("all", "person", "vehicle") + (("person_hid20",) if new else ()):
            keys = [k for k in common_keys if in_cat(keyed[0][k], cat)]
            res = {}
            for key in (AMODAL_PARTS if new else tuple(k for _c, k in AMODAL_CATS)):
                dp, gp, dv, gv, dl, gl = [], [], [], [], [], []
                for k in keys:
                    ra, rb = keyed[0][k], keyed[b][k]
                    pa, pb = psnr1(ra, key), psnr1(rb, key)
                    if pa is not None and pb is not None:
                        dp.append(pb - pa)
                        gp.append(k[0])
                    va, vb = ra.get(f"{key}_vggp_model"), rb.get(f"{key}_vggp_model")
                    if va is not None and vb is not None:
                        dv.append(va - vb)          # positive = run b is better
                        gv.append(k[0])
                    la, lb = psnr1(ra, key, "lfsse"), psnr1(rb, key, "lfsse")
                    if la is not None and lb is not None:
                        dl.append(lb - la)
                        gl.append(k[0])
                mp, lp, hp = _cluster_bootstrap_ci(dp, gp)
                mv, lv, hv = _cluster_bootstrap_ci(dv, gv)
                ml, ll, hl = _cluster_bootstrap_ci(dl, gl)
                win = float(np.mean(np.asarray(dp) > 0)) if dp else None
                res[key] = {"n_psnr": len(dp), "n_frames": len(set(gp)), "psnr_diff": mp,
                            "psnr_ci": [lp, hp], "psnr_win": win,
                            "n_vgg": len(dv), "vgg_gain": mv, "vgg_ci": [lv, hv]}
                if new:
                    res[key].update(lf_psnr_diff=ml, lf_psnr_ci=[ll, hl])
                sig = "*" if lp is not None and (lp > 0 or hp < 0) else " "
                lfs = (f" | LF {fmt(ml)} [{fmt(ll)}, {fmt(hl)}]"
                       + ("*" if ll is not None and (ll > 0 or hl < 0) else " ")) if new else ""
                log.info(f"  {Path(paths[b]).name} - {Path(paths[0]).name} | {cat:<7} {key:<8} "
                         f"PSNR {fmt(mp)} [{fmt(lp)}, {fmt(hp)}]{sig} (n={len(dp)}, "
                         f"{len(set(gp))} frames) | VGG gain {fmt(mv)} [{fmt(lv)}, {fmt(hv)}] "
                         f"(n={len(dv)})" + lfs)
            by_cat[cat] = res
        out["vs_first"][paths[b]] = by_cat["all"]
        out["by_category"][paths[b]] = by_cat
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(out, f, indent=2)
        log.info(f"Wrote {output}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  3. FREE LABELS: one photo -> N labelled novel views
# ─────────────────────────────────────────────────────────────────────────────
def export_views(checkpoint: str, image: Optional[str], output_dir: str,
                 yaws: List[float],
                 data_dir: Optional[str] = None, sample_index: int = 0,
                 pitches: Optional[List[float]] = None,
                 height: float = 1.5, num_inference_steps: int = 30,
                 mixed_precision: str = "no",
                 pretrained_model: Optional[str] = None,
                 guidance_scale: Optional[float] = None,
                 known_blend: Optional[float] = None,
                 cfg: Optional[Config] = None, split: str = "val",
                 use_ema: bool = True,
                 allow_ema_mismatch: bool = False,
                 actor_guidance: Optional[float] = None):
    """
    Turn ONE unlabelled street photograph into N labelled novel views
    (in-place rotations: + pitch = tilt down, + height = up).

    For each requested camera, writes:
      view_<k>.png        the generated novel view
      provenance_<k>.png  per-pixel provenance (white = invented)
      instances_<k>.png   per-pixel actor ownership, colourised
      coarse_<k>.png      the geometry-only render, for the figure
    plus one COCO-style annotations.json over the whole set.

    Why this is the differentiating artifact: the annotations are not
    predicted and not hand-drawn. They fall out of the camera transform,
    which is known exactly because we chose it. A reconstruction pipeline
    can also emit labels -- but only after being given a multi-frame log of
    the scene, which is the input this system does not require. And a
    monolithic video-diffusion model cannot emit them at all, because it has
    no per-object representation to read them off.

    The `visibility` field and the `ignore` flag matter for honesty: an
    actor that the target camera can barely see is exported as an ignore
    region rather than a confident box, the same convention detection
    benchmarks use for heavily-occluded instances.
    """
    # cfg is injectable so `selftest` can drive these commands at a
    # cheap resolution with a stubbed network. None keeps the previous
    # behaviour exactly. A command that hardcodes its own global config
    # cannot be tested without a GPU, which is how three plumbing bugs
    # reached the cluster before anyone saw them.
    cfg = cfg or Config()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                         guidance_scale_override=guidance_scale,
                         known_blend_override=known_blend,
                         use_ema=use_ema,
                         allow_ema_mismatch=allow_ema_mismatch,
                         actor_guidance_override=actor_guidance)
    assets, src_label = resolve_scene(cfg, image, data_dir, sample_index, split)
    log.info(f"Parsed {src_label} (once, reused for all {len(yaws)} views)")
    log.info(f"Scene graph: {len(assets.persons)} people, {len(assets.vehicles)} vehicles")

    pitches = pitches or [0.0] * len(yaws)
    if len(pitches) == 1:
        pitches = pitches * len(yaws)
    if len(pitches) != len(yaws):
        raise SystemExit("--pitches must have the same length as --yaws (or one value)")

    images_json, annotations, ann_id = [], [], 1
    cat_index: Dict[str, int] = {}

    for k, (yaw, pitch) in enumerate(zip(yaws, pitches)):
        move = CameraMove.from_pitch_yaw_height(pitch, yaw, height, "export")
        coarse, hole, inst, sky, seg_t = render_provenance(assets, move)
        gen, unc = generate_view_full(bundle, assets, coarse, hole, seg_t, move,
                                      num_inference_steps=num_inference_steps)
        recs = actor_records(assets, inst, move)

        cv2.imwrite(str(out_dir / f"view_{k:02d}.png"), gen[:, :, ::-1])
        cv2.imwrite(str(out_dir / f"coarse_{k:02d}.png"), coarse[:, :, ::-1])
        cv2.imwrite(str(out_dir / f"provenance_{k:02d}.png"), (hole * 255).astype(np.uint8))
        cv2.imwrite(str(out_dir / f"instances_{k:02d}.png"), _colourise_instances(inst))
        # GEOMETRIC provenance (the hole mask) says which pixels had no observed
        # source content. LEARNED uncertainty, where the backend estimates it,
        # says which pixels the model itself doubts. Different claims, and the
        # pair is more informative than either alone: co-visible AND uncertain
        # is a model failure; invented AND uncertain is the system working.
        unc_name = None
        if unc is not None:
            unc_name = f"uncertainty_{k:02d}.png"
            cv2.imwrite(str(out_dir / unc_name),
                        cv2.applyColorMap((unc * 255).astype(np.uint8),
                                          cv2.COLORMAP_INFERNO))

        images_json.append({
            "id": k,
            "file_name": f"view_{k:02d}.png",
            "width": cfg.image_w, "height": cfg.image_h,
            # Provenance travels WITH the label. Anyone training on this can
            # down-weight invented pixels, which is not a choice the other
            # families can offer their consumers.
            "camera_move": move.as_dict(),
            "hole_fraction": round(float(hole.astype(bool).mean()), 4),
            "provenance_file": f"provenance_{k:02d}.png",
            "instance_file": f"instances_{k:02d}.png",
            "uncertainty_file": unc_name,
            "source_image": src_label,
        })
        for r in recs:
            cat = r["category"]
            if cat not in cat_index:
                cat_index[cat] = len(cat_index) + 1
            annotations.append({
                "id": ann_id, "image_id": k,
                "category_id": cat_index[cat],
                "bbox": r["bbox_xywh"], "area": r["area_px"],
                "iscrowd": 0,
                "ignore": int(r["ignore"]),
                "visibility": r["visibility"],
                "amodal_area": r["amodal_px"],
                "instance_id": r["instance_id"],
                "depth_m": round(r["depth_m"], 3),
            })
            ann_id += 1
        log.info(f"  view {k:02d}: yaw={yaw:+.0f} pitch={pitch:+.0f} "
                 f"| {len(recs)} labelled actors "
                 f"({sum(r['ignore'] for r in recs)} ignore) "
                 f"| {100*hole.astype(bool).mean():.1f}% invented")

    coco = {
        "info": {"description": "Novel views + geometry-derived labels from a "
                                "single source photograph (pipeline2_provenance)",
                 "source_image": src_label, "checkpoint": checkpoint,
                 "epoch": bundle.epoch},
        "images": images_json,
        "annotations": annotations,
        "categories": [{"id": v, "name": k} for k, v in cat_index.items()],
    }
    with open(out_dir / "annotations.json", "w") as f:
        json.dump(coco, f, indent=2)
    log.info(f"Wrote {len(images_json)} labelled views + annotations.json to {out_dir}")
    return coco


def _colourise_instances(inst: np.ndarray) -> np.ndarray:
    """Deterministic per-id colours so figures are comparable across views."""
    out = np.zeros(inst.shape + (3,), dtype=np.uint8)
    for aid in np.unique(inst):
        if aid == 0:
            continue
        rng = np.random.RandomState(int(aid) % (2 ** 31))
        out[inst == aid] = rng.randint(60, 255, size=3)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  4. COUNTERFACTUAL SCENE EDITING
# ─────────────────────────────────────────────────────────────────────────────
def _edit_actor_points(background: dict, aid: int, op: str,
                       shift=(0.0, 0.0, 0.0), new_id: Optional[int] = None) -> dict:
    """
    Apply an edit to the actor's OWN lifted points (BackgroundModule tags
    them with its instance id): drop them (remove), shift them (move), or
    append a shifted copy under new_id (duplicate). Without this, a removed
    actor's observed surface would still be reprojected -- a ghost.
    """
    ids = background.get("instance_ids")
    if ids is None or len(ids) == 0:
        return background
    mine = ids == aid
    if not mine.any():
        return background
    out = dict(background)
    keys = [k for k in ("point_cloud", "colours", "labels", "instance_ids")
            if background.get(k) is not None]
    d = np.asarray(shift, dtype=np.float32)
    if op == "remove":
        for k in keys:
            out[k] = background[k][~mine]
    elif op == "move":
        pc = background["point_cloud"].copy()
        pc[mine] += d
        out["point_cloud"] = pc
    elif op == "duplicate":
        for k in keys:
            extra = background[k][mine].copy()
            if k == "point_cloud":
                extra = extra + d
            elif k == "instance_ids":
                extra[:] = new_id
            out[k] = np.concatenate([background[k], extra])
    return out


def _translate_actor(actor: dict, dx: float, dy: float, dz: float) -> dict:
    """Shift an actor's proxy in camera space. Metres."""
    a = dict(actor)
    a["vertices"] = actor["vertices"] + np.array([dx, dy, dz], dtype=np.float32)
    if "position_3d" in actor and actor["position_3d"] is not None:
        a["position_3d"] = actor["position_3d"] + np.array([dx, dy, dz], dtype=np.float32)
    a["depth_m"] = float(actor.get("depth_m", 0.0)) + dz
    return a


# Simple label scheme (CARLADataset._load_seg): 0=unknown 1=person 2=vehicle
# 3=road 4=sidewalk 5=building 6=vegetation 7=sky.
_ACTOR_LABELS = (1, 2)


def _remove_from_seg(parsed: dict, mask: Optional[np.ndarray]) -> dict:
    """
    Relabel a removed actor's source-view footprint with the dominant
    NON-actor label in a ring around it -- usually road or sidewalk, which is
    what is actually behind a pedestrian or a parked car.

    Falls back to 0 (unknown) when the ring is inconclusive. 0 is a real,
    trained-on label here rather than a sentinel, so the fallback degrades to
    "no strong claim about this region" instead of asserting something wrong.
    """
    if mask is None:
        return parsed
    out = dict(parsed)
    lab = parsed["label_map"].copy()
    m = mask.astype(np.uint8)
    ring = cv2.dilate(m, np.ones((15, 15), np.uint8), iterations=1).astype(bool) & ~m.astype(bool)
    neigh = lab[ring]
    neigh = neigh[~np.isin(neigh, _ACTOR_LABELS)]
    fill = int(np.bincount(neigh.astype(np.int64)).argmax()) if neigh.size else 0
    lab[mask.astype(bool)] = fill
    out["label_map"] = lab
    return out


def apply_edit(assets: SceneAssets, edit: str) -> SceneAssets:
    """
    Apply one edit op and re-infer the scene graph.

      remove:<id>
      move:<id>:<dx>,<dy>,<dz>
      duplicate:<id>:<dx>,<dy>,<dz>

    A duplicate gets a fresh instance_id (id + 10000) so the instance map,
    and therefore the exported labels, stay unambiguous.
    """
    op, _, rest = edit.partition(":")
    id_str, _, vec = rest.partition(":")
    try:
        aid = int(id_str)
    except ValueError:
        raise SystemExit(f"Could not parse an instance id from --edit {edit!r}")
    target = assets.actor_by_id(aid)
    if target is None:
        ids = [int(a['instance_id']) for a in assets.actors]
        raise SystemExit(f"No actor with instance_id {aid}. Present: {ids}")

    def parse_vec():
        try:
            parts = [float(x) for x in vec.split(",")]
        except ValueError:
            raise SystemExit(f"Could not parse a dx,dy,dz vector from {vec!r}")
        while len(parts) < 3:
            parts.append(0.0)
        return parts[:3]

    is_person = target.get("type") == "person_billboard"
    persons = list(assets.persons)
    vehicles = list(assets.vehicles)
    parsed = assets.parsed
    background = assets.background

    if op == "remove":
        persons = [a for a in persons if int(a["instance_id"]) != aid]
        vehicles = [a for a in vehicles if int(a["instance_id"]) != aid]
        # The conditioning's seg channels are now RENDERED (target view), so
        # dropping the actor's proxy and its own lifted points removes it
        # there. The SOURCE label map still feeds the compositional backend's
        # actor assets, so relabel that footprint to whatever surrounds it,
        # or the object stream would re-extract the removed actor.
        parsed = _remove_from_seg(parsed, target.get("mask"))
        background = _edit_actor_points(background, aid, "remove")
    elif op == "move":
        dx, dy, dz = parse_vec()
        moved = _translate_actor(target, dx, dy, dz)
        background = _edit_actor_points(background, aid, "move", (dx, dy, dz))
        if is_person:
            persons = [moved if int(a["instance_id"]) == aid else a for a in persons]
        else:
            vehicles = [moved if int(a["instance_id"]) == aid else a for a in vehicles]
    elif op == "duplicate":
        dx, dy, dz = parse_vec()
        clone = _translate_actor(target, dx, dy, dz)
        clone["instance_id"] = aid + 10000
        (persons if is_person else vehicles).append(clone)
        background = _edit_actor_points(background, aid, "duplicate", (dx, dy, dz),
                                        new_id=aid + 10000)
    else:
        raise SystemExit(f"Unknown edit op {op!r} -- use remove / move / duplicate")

    edited = SceneAssets(image=assets.image, parsed=parsed,
                         persons=persons, vehicles=vehicles,
                         background=background, cfg=assets.cfg)
    edited.rebuild_graph()
    return edited


def edit_scene(checkpoint: str, image: Optional[str], edit: str, output: str,
               data_dir: Optional[str] = None, sample_index: int = 0,
               delta_pitch: float = 0.0, delta_yaw: float = 40.0,
               delta_height: float = 1.5, num_inference_steps: int = 30,
               mixed_precision: str = "no",
               pretrained_model: Optional[str] = None,
               guidance_scale: Optional[float] = None,
               known_blend: Optional[float] = None,
               cfg: Optional[Config] = None, split: str = "val",
               use_ema: bool = True,
               allow_ema_mismatch: bool = False,
               actor_guidance: Optional[float] = None):
    """
    Render the same novel view with and without a scene-graph edit.

    This is the compositionality evidence. If removing one actor changes
    only that actor's region (plus whatever it was occluding, which SHOULD
    change), the conditioning is genuinely object-addressable. If the whole
    image reorganises, the model is treating the conditioning as a texture
    hint and the "compositional" claim does not hold -- which is exactly the
    failure the compositional backend's probe_equivariance was built to
    catch, asked here of the ControlNet backend instead.

    Output is a 4-panel strip: source | before | after | absolute difference.
    """
    # cfg is injectable so `selftest` can drive these commands at a
    # cheap resolution with a stubbed network. None keeps the previous
    # behaviour exactly. A command that hardcodes its own global config
    # cannot be tested without a GPU, which is how three plumbing bugs
    # reached the cluster before anyone saw them.
    cfg = cfg or Config()
    bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                         guidance_scale_override=guidance_scale,
                         known_blend_override=known_blend,
                         use_ema=use_ema,
                         allow_ema_mismatch=allow_ema_mismatch,
                         actor_guidance_override=actor_guidance)
    assets, src_label = resolve_scene(cfg, image, data_dir, sample_index, split)
    log.info(f"Source: {src_label}")
    ids = [int(a["instance_id"]) for a in assets.actors]
    log.info(f"Scene graph actors: {ids}")

    move = CameraMove.from_pitch_yaw_height(delta_pitch, delta_yaw, delta_height, "edit")
    c0, h0, _i0, _s0, g0 = render_provenance(assets, move)

    # THE EDITED ACTOR MUST BE VISIBLE AT THIS CAMERA, or the test measures
    # nothing. Job 63532968 ran `remove:9638` at yaw=+40, where the orbit log
    # shows ZERO actors visible -- so the before/after diff was pure sampling
    # chaos, the inside/outside split silently printed nothing (its mask was
    # empty), and the "89.9% of pixels changed" headline was about a camera
    # that could not see the thing being removed. Refuse instead, and say which
    # cameras would work.
    _edit_id = int(edit.partition(":")[2].partition(":")[0] or -1)
    if not (_i0 == _edit_id).any():
        visible_at = []
        for probe in (0.0, 10.0, 20.0, -10.0, -20.0, 30.0, -30.0):
            _c, _h, pi, _sk, _g = render_provenance(
                assets, CameraMove.from_pitch_yaw_height(delta_pitch, probe, delta_height))
            if (pi == _edit_id).any():
                visible_at.append(probe)
        raise SystemExit(
            f"Actor {_edit_id} is not visible at yaw={delta_yaw:+.0f} "
            f"(pitch={delta_pitch:+.0f}), so removing it cannot be measured there. "
            + (f"It IS visible at yaw in {visible_at} -- rerun with one of those."
               if visible_at else
               "It is not visible at any probed yaw either; pick a different actor.")
        )
    before = generate_view(bundle, assets, c0, h0, g0, move,
                           num_inference_steps=num_inference_steps, seed=0)

    edited = apply_edit(assets, edit)
    c1, h1, _i1, _s1, g1 = render_provenance(edited, move)
    # SAME seed: any difference in the output is then attributable to the
    # edit rather than to sampling noise, which is the only way this figure
    # proves anything.
    after = generate_view(bundle, edited, c1, h1, g1, move,
                          num_inference_steps=num_inference_steps, seed=0)

    diff = np.abs(after.astype(np.int16) - before.astype(np.int16)).astype(np.uint8)
    changed = float((diff.max(axis=2) > 12).mean())

    # ── THE CONTROL THIS TEST WAS MISSING ────────────────────────────────
    # Job 63529983 reported "changed 89.9% of pixels" and the old log line
    # read that as "not compositional". It cannot mean that on its own. The
    # scene was 85% hole, and reverse diffusion is stochastic in exactly those
    # regions -- so a large fraction of the frame is expected to reorganise
    # between ANY two samples, edit or no edit. Without knowing that floor,
    # 89.9% is unreadable.
    #
    # So: resample with NO edit and a DIFFERENT seed. That is the sampling
    # noise floor. The edit only says something about compositionality to the
    # extent it exceeds it. Same idea as the different-actor control that
    # rescued the identity metric -- a number with no null distribution behind
    # it is not evidence.
    noise = generate_view(bundle, assets, c0, h0, g0, move,
                          num_inference_steps=num_inference_steps, seed=1)
    ndiff = np.abs(noise.astype(np.int16) - before.astype(np.int16)).astype(np.uint8)
    noise_floor = float((ndiff.max(axis=2) > 12).mean())

    # And where the change landed: inside the edited actor's own target-view
    # footprint versus everywhere else. A compositional edit concentrates there
    # (plus whatever the actor was occluding, which SHOULD change).
    aid_mask = (_i0 == _edit_id)          # non-empty: checked above
    ch = diff.max(axis=2) > 12
    nch = ndiff.max(axis=2) > 12
    inside = float(ch[aid_mask].mean())
    outside = float(ch[~aid_mask].mean())
    # Outside the footprint, split by what the geometry gave the generator.
    # SEEN = rendered from the photo in BOTH the before and the after
    # conditioning: the coarse render is identical there, so any change is
    # pure leakage from the edit. HOLE = invented in either: a same-seed
    # sampler may legitimately re-roll those pixels when the conditioning
    # changes anywhere.
    hole_any = (np.asarray(h0) > 0) | (np.asarray(h1) > 0)
    seen_out = (~aid_mask) & (~hole_any)
    hole_out = (~aid_mask) & hole_any
    frac = lambda m, a: float(m[a].mean()) if a.any() else float("nan")
    out_seen, out_hole = frac(ch, seen_out), frac(ch, hole_out)
    loc = inside / max(outside, 1e-6)

    # READOUT, rewritten 2026-10-07. The old headline was "EXCESS over the
    # floor" = (pixels the edit changed) - (pixels a reseed changes). In
    # provenance 64738175 it was -33 / -35 / -24 points for the three
    # backends: a reseed re-rolls every invented pixel (27-38% of the frame)
    # while a same-seed edit touches a few percent, so the difference is
    # negative by construction and says nothing. The reseed stays as CONTEXT
    # per region; the evidence is localisation (same seed, inside vs outside)
    # and leakage onto pixels whose conditioning did not change.
    log.info(f"Edit '{edit}' (same seed, before vs after): changed {100*changed:.1f}% of pixels")
    log.info(f"  {'region':<34}{'edit':>8}{'reseed':>9}   (reseed = no edit, other seed)")
    log.info(f"  {'actor footprint':<34}{100*inside:>7.1f}%{100*frac(nch, aid_mask):>8.1f}%")
    log.info(f"  {'outside, seen in both renders':<34}{100*out_seen:>7.1f}%"
             f"{100*frac(nch, seen_out):>8.1f}%   <- leakage: should be ~0")
    log.info(f"  {'outside, invented (hole)':<34}{100*out_hole:>7.1f}%"
             f"{100*frac(nch, hole_out):>8.1f}%")
    log.info(f"  LOCALISATION inside/outside: {loc:.2f}x -- the number to compare across "
             f"backends (64738175: compositional 9.0x, no-token 18.4x, ControlNet 17.8x)")
    if not seen_out.any():
        log.warning("  no seen pixels outside the footprint -- the leakage row is empty; "
                    "pick a view with more co-visible content")

    strip = np.concatenate([assets.image, before, after, diff, ndiff], axis=1)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output, strip[:, :, ::-1])
    log.info(f"Wrote {output}  (source | before | after | edit-diff | noise-diff)")
    return {"changed_fraction": changed,
            "noise_floor": noise_floor,
            # kept for old readers; NOT evidence (see the READOUT note above)
            "excess_over_noise": changed - noise_floor,
            "changed_inside_actor": inside,
            "changed_outside_actor": outside,
            "localisation_ratio": loc,
            "changed_outside_seen": out_seen,
            "changed_outside_hole": out_hole,
            "reseed_inside_actor": frac(nch, aid_mask),
            "reseed_outside_seen": frac(nch, seen_out),
            "actors": ids}


# ─────────────────────────────────────────────────────────────────────────────
#  5. ORBIT -- the 60-degree sweep this project exists to do
# ─────────────────────────────────────────────────────────────────────────────
def _orbit_pivot(assets: SceneAssets) -> Tuple[float, float]:
    """(x, z) in the source camera frame to orbit around: the median actor
    position, or a point 15 m straight ahead when there are no actors."""
    pos = [np.asarray(a["position_3d"], dtype=np.float32) for a in assets.actors
           if a.get("position_3d") is not None]
    if not pos:
        return 0.0, 15.0
    p = np.median(np.stack(pos), axis=0)
    return float(p[0]), float(max(p[2], 2.0))


def _orbit_stepped(bundle: Bundle, assets: SceneAssets, yaws, make_move,
                   max_step_deg: float, num_inference_steps: int) -> Dict[float, np.ndarray]:
    """{round(yaw, 6): image} for every sweep angle, generated outward from 0."""
    out: Dict[float, np.ndarray] = {}
    f0, base = generate_along_path(bundle, assets, [make_move(0.0)],
                                   num_inference_steps, lift_last=True)
    out[0.0] = f0[0]["image"]
    for sign in (1.0, -1.0):
        targets = sorted((float(y) for y in yaws if sign * float(y) > 1e-9), key=abs)
        if not targets:
            continue
        path_yaws, prev = [], 0.0
        for y in targets:
            n = max(1, math.ceil(abs(y - prev) / max_step_deg - 1e-9))
            path_yaws += [prev + (y - prev) * (j + 1) / n for j in range(n)]
            prev = y
        frames, _ = generate_along_path(bundle, base, [make_move(y) for y in path_yaws],
                                        num_inference_steps)
        for y, fr in zip(path_yaws, frames):
            out[round(y, 6)] = fr["image"]
    for y in yaws:                                   # 0 may not be a sweep angle
        out.setdefault(round(float(y), 6), out[0.0])
    return out


def orbit(checkpoint: str, image: Optional[str], output: str,
          data_dir: Optional[str] = None, sample_index: int = 0,
          max_yaw: float = 60.0, steps: int = 7, pitch: float = 0.0,
          height: float = 1.5, num_inference_steps: int = 30,
          mixed_precision: str = "no",
          pretrained_model: Optional[str] = None,
          guidance_scale: Optional[float] = None,
          known_blend: Optional[float] = None,
          save_frames: bool = False,
          cfg: Optional[Config] = None, split: str = "val",
          in_place: bool = False, max_step_deg: float = 0.0,
          use_ema: bool = True,
          allow_ema_mismatch: bool = False,
          actor_guidance: Optional[float] = None):
    """
    Sweep from -max_yaw to +max_yaw and write the strip.

    max_step_deg > 0 generates the sweep STEPPED (generate_along_path): out
    from the 0-deg frame in each direction, each frame built on the one
    before, with extra unshown frames wherever two sweep angles are more than
    max_step_deg apart. Besides getting large angles within the trained
    range, it makes the strip CONSISTENT -- the 40 and 60 deg frames share
    what the 20 deg frame invented instead of inventing three different
    streets.

    By default the camera ORBITS the actors (CameraMove.orbit_about their
    median position), so they stay in frame and the sweep shows them from
    new sides -- the thing this project claims. in_place=True is the old
    behaviour, turning on the spot: at +/-60 deg that looks away from the
    scene, which is why job 63529983's orbit reported 0 actors visible.

    Also prints the hole fraction per angle, which is the most informative
    single curve in the whole project: it is the exact point at which the
    task stops being reprojection and becomes generation. Reconstruction
    methods live at the left of that curve; this system is claiming the
    right of it.
    """
    # cfg is injectable so `selftest` can drive these commands at a
    # cheap resolution with a stubbed network. None keeps the previous
    # behaviour exactly. A command that hardcodes its own global config
    # cannot be tested without a GPU, which is how three plumbing bugs
    # reached the cluster before anyone saw them.
    cfg = cfg or Config()
    bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                         guidance_scale_override=guidance_scale,
                         known_blend_override=known_blend,
                         use_ema=use_ema,
                         allow_ema_mismatch=allow_ema_mismatch,
                         actor_guidance_override=actor_guidance)
    assets, src_label = resolve_scene(cfg, image, data_dir, sample_index, split)
    log.info(f"Source: {src_label}")
    yaws = list(np.linspace(-max_yaw, max_yaw, steps))
    if in_place:
        log.info("Mode: in-place rotation (--in_place)")
    else:
        px, pz = _orbit_pivot(assets)
        log.info(f"Mode: orbit about ({px:.1f}, {pz:.1f}) m in the source frame "
                 f"(median actor position)")

    def make_move(yaw: float) -> CameraMove:
        return (CameraMove.from_pitch_yaw_height(pitch, float(yaw), height, "inplace")
                if in_place else
                CameraMove.orbit_about(float(yaw), px, pz, pitch, height))

    stepped = (_orbit_stepped(bundle, assets, yaws, make_move, max_step_deg,
                              num_inference_steps)
               if max_step_deg and max_step_deg > 0 else None)
    if stepped is not None:
        log.info(f"Mode: STEPPED, <= {max_step_deg:g} deg per step, both directions "
                 f"branching off the 0-deg frame")

    frames, out_dir = [], Path(output).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, yaw in enumerate(yaws):
        move = make_move(yaw)
        coarse, hole, inst, _sky, seg_t = render_provenance(assets, move)
        gen = (stepped[round(float(yaw), 6)] if stepped is not None else
               generate_view(bundle, assets, coarse, hole, seg_t, move,
                             num_inference_steps=num_inference_steps))
        n_actors = int(np.count_nonzero(np.unique(inst)))
        log.info(f"  yaw {yaw:+6.1f} deg | {100*hole.astype(bool).mean():5.1f}% invented "
                 f"| {n_actors} actors visible")
        frames.append(gen)
        if save_frames:
            cv2.imwrite(str(out_dir / f"orbit_{k:02d}.png"), gen[:, :, ::-1])

    cv2.imwrite(output, np.concatenate(frames, axis=1)[:, :, ::-1])
    log.info(f"Wrote {output}  ({steps} views, {-max_yaw:+.0f} to {max_yaw:+.0f} deg)")


# ─────────────────────────────────────────────────────────────────────────────
#  SUMMARISE -- the cross-backend ablation table
# ─────────────────────────────────────────────────────────────────────────────
def summarize(results_root: str, output: Optional[str] = None):
    """
    Read every backend's JSONs under `results_root` and print the comparison.

    This is the table the paper is built on, and it is the whole reason both
    backends are evaluated by the same code on the same samples. The
    compositional backend carries the method contribution; the ControlNet
    backend is the ablation that says whether the compositional conditioning is
    what does the work. Any difference between them is only meaningful because
    neither side got to define its own metric -- which is exactly the trap the
    project was already in, with ControlNet reporting decoded-sample PSNR while
    CompositionalTrainer.validate reported val_psnr_x0 on a noised copy of the
    ground truth.
    """
    root = Path(results_root)
    found = {}
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not d.is_dir():
            continue
        prov, ident = d / "provenance_eval.json", d / "identity_eval.json"
        entry = {}
        if prov.exists():
            entry["prov"] = json.loads(prov.read_text())
        if ident.exists():
            entry["ident"] = json.loads(ident.read_text())
        if entry:
            found[d.name] = entry
    if not found:
        raise SystemExit(f"No backend results under {root}. Expected "
                         f"{root}/<backend>/provenance_eval.json")

    def g(v, w=9, d=2):
        return f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'--':>{w}}"

    log.info("")
    log.info("=" * 92)
    log.info("CROSS-BACKEND ABLATION  (same metrics, same samples, same code)")
    log.info("=" * 92)
    for name, e in found.items():
        pv = e.get("prov")
        if not pv:
            continue
        log.info(f"\n{name.upper()}  | checkpoint epoch {pv.get('epoch')} "
                 f"| n={pv.get('n_scored')} | guidance={pv.get('guidance_scale')} "
                 f"| ema={pv.get('ema', 'unrecorded')}")
        log.info(f"  {'stratum':<14}{'PSNR all':>10}{'disocc':>9}"
                 f"{'D-LIFT':>9}{'P-LIFT':>10}{'KEPT':>8}")
        for k in ("all", "small_delta", "mid_delta", "large_delta"):
            sm = (pv.get("summary") or {}).get(k) or {}
            if not sm:
                continue
            log.info(f"  {k:<14}" + g(sm.get("psnr_all"), 10) + g(sm.get("psnr_disocc"))
                     + g(sm.get("generative_lift_disocc"))
                     + g(sm.get("perceptual_lift_disocc"), 10, 4)
                     + g(sm.get("fidelity_kept_known"), 8))
        idn = e.get("ident")
        if idn:
            a = (idn.get("summary") or {}).get("all") or {}
            pr = (idn.get("summary") or {}).get("person") or {}
            log.info(f"  identity: n={idn.get('n_actors')} "
                     f"ceiling={a.get('ceiling')} norm={a.get('identity_margin_norm')} "
                     f"| person n={pr.get('n')} ceiling={pr.get('ceiling')}")

    log.info("")
    log.info("-" * 92)
    log.info("HOW TO READ THIS")
    log.info("  P-LIFT is the tiebreaker on disoccluded surface. PSNR is minimised by the")
    log.info("    conditional mean, so D-LIFT < 0 there is expected and does not by itself")
    log.info("    condemn the model; P-LIFT > 0 alongside it is the distortion/perception")
    log.info("    tradeoff. BOTH negative in BOTH backends means the generative stage is")
    log.info("    not earning its place and the framing needs to change.")
    log.info("  KEPT is the cleanest signal so far: fidelity retained where geometry")
    log.info("    exists. If compositional beats ControlNet here, the scene-graph")
    log.info("    conditioning is doing real work and that is the ablation's verdict.")
    log.info("  identity ceiling < 0.05 means that row is not quotable at all.")
    log.info("=" * 92)

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(found, f, indent=2)
        log.info(f"Wrote {output}")
    return found


# ─────────────────────────────────────────────────────────────────────────────
#  EVAL_ALL -- one sampling pass, both evaluations
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
#  EXTERNAL REFINER ON A 16:9 BAND (2026-10-27): ViewCrafter
# ─────────────────────────────────────────────────────────────────────────────
# ViewCrafter (Yu et al., 2024) turns a 25-frame video of point-cloud renders,
# frame 0 the photo itself, into a 576x1024 video. To compare REFINERS on
# equal footing it is handed this project's own coarse renders -- the geometry
# every model here refines -- along the camera path from the source (frame 0)
# to the target (the last frame), with holes black as in its own renders.
# Its frames are 16:9 and ours are square, so every method is scored on the
# same central band of rows (eval_all --band_manifest), on one declared random
# subset of the split. export_band writes both into manifest.json;
# viewcrafter_band.py runs ViewCrafter on the export; eval_all --external_dir
# scores what it wrote next to our own models.
VC_FRAMES = 25
VC_SIZE = (576, 1024)                    # ViewCrafter_25's frame, (H, W)


def default_band(cfg: Config, size: Tuple[int, int] = VC_SIZE) -> Tuple[int, int]:
    """The centred rows of a cfg.image_h x cfg.image_w frame with `size`'s aspect."""
    h = int(round(cfg.image_w * size[0] / size[1]))
    if h > cfg.image_h:
        raise SystemExit(f"a {size[0]}x{size[1]} band does not fit a "
                         f"{cfg.image_h}x{cfg.image_w} frame")
    y0 = (cfg.image_h - h) // 2
    return y0, y0 + h


def band_subset(data_dir: str, cfg: Config, split: str, n: int, seed: int) -> List[str]:
    """n sample names drawn at random (seeded) from the whole split, in name
    order; n <= 0 or n >= the split's size = all of it. Drawn from every
    sample, not the first n, so late-collected large turns are represented."""
    ds = CARLADataset(data_dir, cfg, split=split, val_split=cfg.val_split, lean=False)
    names = sorted(p.name for p in ds.samples)
    if n <= 0 or n >= len(names):
        return names
    pick = np.random.default_rng(seed).choice(len(names), size=n, replace=False)
    return sorted(names[k] for k in pick)


def _split_iter(data_dir: str, cfg: Config, n_samples: int, split: str,
                samples: Optional[List[str]]):
    """_val_iter, passing `samples` only when there is a subset (the test
    stubs, and the selftest's, take the four-argument form)."""
    if samples is None:
        return _val_iter(data_dir, cfg, n_samples, split)
    return _val_iter(data_dir, cfg, n_samples, split, samples=samples)


def _band_up(img: np.ndarray, hole: Optional[np.ndarray], band: Tuple[int, int],
             size: Tuple[int, int]) -> np.ndarray:
    """The band's rows of an (H, W, 3) uint8 frame, resized to `size` (H, W).
    Hole pixels stay exactly black: the mask is resized nearest-neighbour and
    re-applied, so only the edges of a hole blend."""
    y0, y1 = band
    up = cv2.resize(np.ascontiguousarray(img[y0:y1]), (size[1], size[0]),
                    interpolation=cv2.INTER_LINEAR)
    if hole is not None:
        hm = cv2.resize(np.ascontiguousarray(hole[y0:y1]).astype(np.uint8),
                        (size[1], size[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        up[hm] = 0
    return up


def _subset_tag(samples: List[str]) -> str:
    import hashlib
    return hashlib.sha1("\n".join(sorted(samples)).encode()).hexdigest()[:12]


def _write_vc_frames(assets: SceneAssets, move: CameraMove, band: Tuple[int, int],
                     size: Tuple[int, int], frames: int, cfg: Config, out: Path) -> np.ndarray:
    """<out>/frame_00.png (the photo) ... frame_<frames-1>.png (the coarse
    render at `move`), each the band's rows resized to `size`, holes black.
    Returns the target render's hole mask."""
    hole_t = None
    for k in range(frames):
        if k == 0:
            img, hole = assets.image, None
        else:
            mv = move if k == frames - 1 else move.interpolate(k / (frames - 1))
            coarse, hole = render_provenance(assets, mv)[:2]
            img = coarse.copy()
            img[hole.astype(bool)] = 0
            hole_t = hole
        frame = _band_up(_require_hwc3(img, "export frame", cfg), hole, band, size)
        cv2.imwrite(str(out / f"frame_{k:02d}.png"), frame[:, :, ::-1])
    return hole_t


def export_band(data_dir: str, output_dir: str, n: int = 100, select_seed: int = 2026,
                split: str = "test", band: Optional[Tuple[int, int]] = None,
                amodal_completer: Optional[str] = None, frames: int = VC_FRAMES,
                size: Tuple[int, int] = VC_SIZE, cfg: Optional[Config] = None,
                samples: Optional[List[str]] = None) -> dict:
    """
    Write ViewCrafter's inputs for a declared subset: per sample,
    <output_dir>/<sample>/frame_00.png (the source photo) ... frame_<frames-1>
    .png (the coarse render at the target), each the band's rows resized to
    `size`, plus meta.json; and <output_dir>/manifest.json, which fixes the
    subset, the band and the front-end for every later step.

    The intermediate frames render CameraMove.interpolate(k / (frames - 1)),
    the same path stepped generation uses: an orbit stays on its arc, an
    in-place turn turns on the spot. The last frame is the target move itself.
    Resumable: a sample whose meta.json exists is skipped.
    """
    cfg = cfg or Config()
    apply_saved_frontend(cfg, {"amodal_completer": amodal_completer},
                         source=f"--amodal_completer {amodal_completer}" if amodal_completer
                         else "export_band, no completer")
    band = tuple(int(v) for v in (band or default_band(cfg, size)))
    y0, y1 = band
    if not (0 <= y0 < y1 <= cfg.image_h):
        raise SystemExit(f"band {band} is outside a {cfg.image_h}-row frame")
    if abs(size[1] / cfg.image_w * (y1 - y0) - size[0]) > 0.5:
        raise SystemExit(f"band {band} of a {cfg.image_w}-wide frame does not have "
                         f"{size[0]}x{size[1]}'s aspect: it would be stretched")
    if frames < 2:
        raise SystemExit("frames must be >= 2 (the photo, then the target)")
    samples = sorted(samples) if samples else band_subset(data_dir, cfg, split, n, select_seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"samples": samples, "subset": _subset_tag(samples), "n": len(samples),
                "select_seed": select_seed, "split": split, "data_dir": str(data_dir),
                "band": [y0, y1], "frame_hw": [cfg.image_h, cfg.image_w],
                "frames": frames, "size": list(size), "target_frame": frames - 1,
                "amodal_completer": getattr(cfg, "amodal_completer", None),
                "amodal_completer_tag": getattr(cfg, "amodal_completer_tag", "") or "",
                "holes": "black (0), as in ViewCrafter's point-cloud renders",
                "path": "CameraMove.interpolate(k / (frames - 1)); last frame = the target move",
                **_run_stamp()}
    old = out / "manifest.json"
    if old.exists():
        prev = json.loads(old.read_text())
        for k in ("subset", "band", "frames", "size", "amodal_completer_tag", "split"):
            if prev.get(k) != manifest[k]:
                raise SystemExit(f"{old} was written with {k}={prev.get(k)!r}, this run has "
                                 f"{manifest[k]!r}: export into a new directory")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    import shutil
    done, failed = 0, {}
    failures = _FailureTracker("export_band")
    for batch, i, parts in _split_iter(data_dir, cfg, 0, split, samples):
        name = batch["sample_name"][i]
        d = out / name
        if (d / "meta.json").exists():
            done += 1
            continue
        tmp = out / f"{name}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            move = _move_from_batch(batch, i, cfg)
            assets = scene_from_carla_batch(batch, i, cfg, parts)
            tmp.mkdir(parents=True)
            hole_t = _write_vc_frames(assets, move, band, size, frames, cfg, tmp)
            (tmp / "meta.json").write_text(json.dumps({
                "sample": name, "move": move.as_dict(), **_move_row(move),
                "band": [y0, y1], "frames": frames, "size": list(size),
                "target_hole_frac_band": round(float(hole_t[y0:y1].mean()), 4)}, indent=2))
            shutil.rmtree(d, ignore_errors=True)
            tmp.rename(d)
        except Exception as e:
            shutil.rmtree(tmp, ignore_errors=True)
            failed[name] = f"{type(e).__name__}: {e}"
            failures.record(name, e)
            continue
        failures.succeeded()
        done += 1
        if done % 10 == 0:
            log.info(f"  export_band: {done}/{len(samples)} samples")
    manifest.update(n_exported=done, failed=failed)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info(f"export_band: {done}/{len(samples)} samples, band rows {y0}-{y1} -> "
             f"{size[0]}x{size[1]}, {frames} frames, front-end "
             f"{manifest['amodal_completer_tag'] or 'none'} -> {out}")
    if failed:
        log.warning(f"export_band: {len(failed)} sample(s) failed: {sorted(failed)[:5]}")
    return manifest


def load_band_manifest(path: str) -> dict:
    m = json.loads(Path(path).read_text())
    for k in ("samples", "band", "subset", "frame_hw"):
        if k not in m:
            raise SystemExit(f"{path} is not an export_band manifest (no '{k}')")
    if _subset_tag(m["samples"]) != m["subset"]:
        raise SystemExit(f"{path}: its sample list no longer matches its subset tag")
    return m


def _recs_in_band(recs: List[dict], band: Tuple[int, int]) -> List[dict]:
    """The actors whose whole target-view box lies inside the band's rows, with
    the box moved into band coordinates. An actor the band cuts is dropped for
    every method alike, so its per-actor scores keep their full-frame meaning."""
    y0, y1 = band
    out = []
    for r in recs:
        x, y, w, h = r["bbox_xywh"]
        if y >= y0 and y + h <= y1:
            out.append({**r, "bbox_xywh": [x, y - y0, w, h]})
    return out


def _external_view(external_dir: str, name: str, shape_hw: Tuple[int, int]) -> np.ndarray:
    """<external_dir>/<name>.png as (H, W, 3) uint8 RGB at `shape_hw`, resized
    (area) from whatever resolution the external model wrote, if the aspect
    matches."""
    p = Path(external_dir) / f"{name}.png"
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"no readable image at {p}")
    h, w = img.shape[:2]
    if abs(w / h - shape_hw[1] / shape_hw[0]) > 0.01:
        raise ValueError(f"{p} is {h}x{w}; the scored band is {shape_hw[0]}x{shape_hw[1]}")
    if (h, w) != tuple(shape_hw):
        img = cv2.resize(img, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img[:, :, ::-1])


def _ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> Optional[float]:
    """Normalised cross-correlation of two (H, W, 3) images under mask m,
    averaged over the channels. Blind to any per-channel gain and offset, so
    an alignment search is not fooled by a colour cast. None under 64 pixels."""
    if int(m.sum()) < 64:
        return None
    vals = []
    for c in range(3):
        x = a[..., c][m].astype(np.float64)
        y = b[..., c][m].astype(np.float64)
        x -= x.mean()
        y -= y.mean()
        den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
        vals.append(float((x * y).sum()) / den if den > 0 else 0.0)
    return float(np.mean(vals))


def _overlap(dx: int, dy: int, h: int, w: int):
    """Slices pairing img[y + dy, x + dx] with ref[y, x] wherever both exist."""
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    return (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx)), (slice(y0, y1), slice(x0, x1))


def _best_shift(img: np.ndarray, ref: np.ndarray, mask: np.ndarray,
                max_shift: int) -> Tuple[int, int, float, Optional[float]]:
    """The integer (dx, dy) by which img's content sits displaced from ref's --
    img[y + dy, x + dx] best matches ref[y, x], by NCC under ref's mask --
    over |dx|, |dy| <= max_shift. Returns (dx, dy, its NCC, the NCC at 0, 0)."""
    h, w = ref.shape[:2]
    best, at0 = (0, 0, -2.0), None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            si, sr = _overlap(dx, dy, h, w)
            s = _ncc(img[si], ref[sr], mask[sr])
            if s is None:
                continue
            if dx == 0 and dy == 0:
                at0 = s
            if s > best[2] + 1e-12:
                best = (dx, dy, s)
    return best[0], best[1], best[2], at0


def _colour_fit(img: np.ndarray, ref: np.ndarray, mask: np.ndarray):
    """Per-channel least-squares gain and offset mapping img onto ref under mask
    (six numbers fitted on the masked pixels themselves)."""
    gains, offs = [], []
    for c in range(3):
        x = img[..., c][mask].astype(np.float64)
        y = ref[..., c][mask].astype(np.float64)
        (g, o), *_ = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)
        gains.append(float(g))
        offs.append(float(o))
    return np.array(gains), np.array(offs)


def _apply_colour(img: np.ndarray, gains: np.ndarray, offs: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img.astype(np.float64) * gains + offs), 0, 255).astype(np.uint8)


def _frame_offset(out_full: np.ndarray, frames_dir: Path, frames: int,
                  look_back: int = 4) -> Tuple[Optional[int], Dict[int, float]]:
    """Which exported input frame the kept output matches best, by NCC on that
    frame's rendered (non-black) pixels: 0 = the target frame, -1 the one
    before it. A video model that lagged behind the path would match an
    earlier one. Frame 0 (the photo) is not a candidate."""
    scores = {}
    last = frames - 1
    for k in range(max(1, last - look_back), last + 1):
        f = cv2.imread(str(frames_dir / f"frame_{k:02d}.png"), cv2.IMREAD_COLOR)
        if f is None or f.shape[:2] != out_full.shape[:2]:
            continue
        f = f[:, :, ::-1]
        s = _ncc(out_full, f, f.max(axis=2) > 0)
        if s is not None:
            scores[k - last] = s
    return (max(scores, key=scores.get) if scores else None), scores


def diagnose_external(data_dir: str, band_manifest: str, external_dir: str, output: str,
                      grid: Optional[str] = None, n_grid: int = 6, max_shift: int = 8,
                      cfg: Optional[Config] = None) -> dict:
    """
    WHERE AN EXTERNAL MODEL LOSES (2026-10-28). ViewCrafter's paired deficit
    on Town05 is largest on pixels its own input render already had: KEPT
    4.6 dB behind both our refiners, in all 100 images. Before that is quoted,
    this separates the ways it can arise, per sample, on the band's KNOWN
    pixels (where the coarse render is not a hole):
      * misalignment in space: the integer shift (|dx|, |dy| <= max_shift band
        pixels) that best aligns the output with the coarse render it was
        given, by NCC (blind to colour casts), and the PSNR that shift gains;
      * misalignment in time: which exported input frame the kept output
        matches best (0 = the target frame);
      * a colour cast: a per-channel gain and offset fitted to the target,
        and the PSNR it gains, on known pixels and on the whole band (an upper
        bound: least squares also gains on any imperfect image, cast or not);
      * the rest: after shift and colour, what is left is texture the model
        redrew rather than kept.
    Also writes a grid -- source | coarse input | output | target | error x4
    -- for n_grid samples spread over the size of the camera move.
    """
    cfg = cfg or Config()
    man = load_band_manifest(band_manifest)
    apply_saved_frontend(cfg, {"amodal_completer": man.get("amodal_completer"),
                               "amodal_completer_tag": man.get("amodal_completer_tag")},
                         source=f"diagnose_external (front-end from {band_manifest})")
    y0, y1 = (int(v) for v in man["band"])
    samples = man["samples"]
    missing = [s for s in samples if not (Path(external_dir) / f"{s}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(samples)} images are missing from "
                         f"{external_dir}, e.g. {missing[:3]}")
    inputs = Path(band_manifest).parent
    rows, strips = [], {}
    failures = _FailureTracker("diagnose_external")
    for batch, i, parts in _split_iter(data_dir, cfg, 0, man.get("split", "test"), samples):
        name = batch["sample_name"][i]
        try:
            move = _move_from_batch(batch, i, cfg)
            assets = scene_from_carla_batch(batch, i, cfg, parts)
            coarse, hole = render_provenance(assets, move)[:2]
            coarse, hole = coarse[y0:y1], hole[y0:y1].astype(bool)
            tgt = _to_uint8(batch["tgt_rgb"][i])[y0:y1]
            known = ~hole
            out = _external_view(external_dir, name, (y1 - y0, cfg.image_w))
            full = cv2.imread(str(Path(external_dir) / f"{name}.png"), cv2.IMREAD_COLOR)[:, :, ::-1]
            dx, dy, ncc, ncc0 = _best_shift(out, coarse, known, max_shift)
            si, sr = _overlap(dx, dy, *tgt.shape[:2])
            g, o = _colour_fit(out, tgt, known)
            gs, os_ = _colour_fit(out[si], tgt[sr], known[sr])
            k_best, k_scores = _frame_offset(np.ascontiguousarray(full), inputs / name,
                                             int(man["frames"]))
        except Exception as e:
            failures.record(name, e)
            continue
        failures.succeeded()
        rows.append({
            "sample": name, **_move_row(move), "known_frac": round(float(known.mean()), 4),
            "psnr_known": _masked_psnr_uint8(out, tgt, known),
            "coarse_psnr_known": _masked_psnr_uint8(coarse, tgt, known),
            "psnr_known_vs_input": _masked_psnr_uint8(out, coarse, known),
            "shift_dx": dx, "shift_dy": dy, "shift_ncc": ncc, "ncc_unshifted": ncc0,
            "psnr_known_shifted": _masked_psnr_uint8(out[si], tgt[sr], known[sr]),
            "colour_gain": [round(v, 4) for v in g], "colour_offset": [round(v, 2) for v in o],
            "psnr_known_colour": _masked_psnr_uint8(_apply_colour(out, g, o), tgt, known),
            "shift_colour_gain": [round(v, 4) for v in gs],
            "shift_colour_offset": [round(v, 2) for v in os_],
            "psnr_known_shift_colour": _masked_psnr_uint8(_apply_colour(out[si], gs, os_),
                                                          tgt[sr], known[sr]),
            "psnr_all": _psnr_uint8(out, tgt),
            "psnr_all_colour": _psnr_uint8(_apply_colour(out, g, o), tgt),
            "frame_best_offset": k_best,
            "frame_ncc": {str(k): round(v, 5) for k, v in sorted(k_scores.items())},
        })
        if grid:
            shown = coarse.copy()
            shown[hole] = 0
            err = np.clip(4.0 * np.abs(out.astype(np.float64) - tgt).mean(axis=2), 0, 255)
            tiles = [assets.image[y0:y1], shown, out, tgt,
                     np.repeat(err.astype(np.uint8)[..., None], 3, axis=2)]
            strip = np.concatenate([cv2.resize(np.ascontiguousarray(t), (cfg.image_w // 2,
                                    (y1 - y0) // 2), interpolation=cv2.INTER_AREA)
                                    for t in tiles], axis=1)
            cv2.putText(strip, f"{name}  {move.angle_deg():.0f} deg {move.move_type}",
                        (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            strips[name] = strip
    if not rows:
        failures.raise_summary()

    def mean(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(v)) if v else None
    n = len(rows)
    shifts = [(r["shift_dx"], r["shift_dy"]) for r in rows]
    offsets = [r["frame_best_offset"] for r in rows if r["frame_best_offset"] is not None]
    summary = {
        "n": n, "band": [y0, y1], "max_shift": max_shift,
        "psnr_known": {
            "coarse_input_vs_target": mean("coarse_psnr_known"),
            "output_vs_target": mean("psnr_known"),
            "after_shift": mean("psnr_known_shifted"),
            "after_colour": mean("psnr_known_colour"),
            "after_shift_and_colour": mean("psnr_known_shift_colour"),
            "output_vs_its_input": mean("psnr_known_vs_input")},
        "psnr_all": {"output": mean("psnr_all"), "after_colour": mean("psnr_all_colour")},
        "shift": {"frac_zero": sum(s == (0, 0) for s in shifts) / n,
                  "frac_within_1px": sum(max(abs(a), abs(b)) <= 1 for a, b in shifts) / n,
                  "frac_at_search_edge": sum(max(abs(a), abs(b)) == max_shift
                                             for a, b in shifts) / n,
                  "mean_abs_dx": float(np.mean([abs(a) for a, _ in shifts])),
                  "mean_abs_dy": float(np.mean([abs(b) for _, b in shifts]))},
        "frame": {"frac_target_frame_best": (sum(k == 0 for k in offsets) / len(offsets)
                                             if offsets else None),
                  "best_offset_counts": {str(k): offsets.count(k) for k in sorted(set(offsets))}},
        "colour": {"mean_gain_rgb": [float(v) for v in np.mean([r["colour_gain"] for r in rows], 0)],
                   "mean_offset_rgb": [float(v) for v in
                                       np.mean([r["colour_offset"] for r in rows], 0)]},
    }
    res = {"external_dir": str(external_dir), "band_manifest": str(band_manifest),
           "amodal_completer_tag": man.get("amodal_completer_tag", ""), **_run_stamp(),
           "summary": summary, "rows": rows}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(res, f, indent=2)

    pk = summary["psnr_known"]
    base = pk["output_vs_target"]
    gain = lambda v: f"({v - base:+.2f})" if v is not None and base is not None else ""
    log.info("")
    log.info("=" * 88)
    log.info(f"DIAGNOSE EXTERNAL: {external_dir} on {n} samples, band rows {y0}-{y1}")
    log.info("=" * 88)
    log.info("Known pixels (where the coarse render is not a hole), mean PSNR vs the target:")
    log.info(f"  the coarse input itself          {pk['coarse_input_vs_target']:7.2f} dB   "
             f"<- what copying the input would score")
    log.info(f"  the external output              {base:7.2f} dB")
    log.info(f"  ... after the best shift         {pk['after_shift']:7.2f} dB   {gain(pk['after_shift'])}")
    log.info(f"  ... after a colour fit           {pk['after_colour']:7.2f} dB   {gain(pk['after_colour'])}")
    log.info(f"  ... after shift + colour         {pk['after_shift_and_colour']:7.2f} dB   "
             f"{gain(pk['after_shift_and_colour'])}")
    log.info(f"  the output against its own input {pk['output_vs_its_input']:7.2f} dB   "
             f"<- how much of what it was given it redrew")
    pa = summary["psnr_all"]
    log.info(f"Whole band: output {pa['output']:.2f} dB, after a colour fit "
             f"{pa['after_colour']:.2f} dB ({pa['after_colour'] - pa['output']:+.2f})")
    sh = summary["shift"]
    log.info(f"Space: best shift (0, 0) in {100 * sh['frac_zero']:.0f}% of samples, within 1 px "
             f"in {100 * sh['frac_within_1px']:.0f}%; mean |dx| {sh['mean_abs_dx']:.2f}, |dy| "
             f"{sh['mean_abs_dy']:.2f} band px; at the search edge in "
             f"{100 * sh['frac_at_search_edge']:.0f}%")
    fr = summary["frame"]
    if fr["frac_target_frame_best"] is not None:
        log.info(f"Time: the kept frame matches the TARGET input frame best in "
                 f"{100 * fr['frac_target_frame_best']:.0f}% of samples "
                 f"(best-offset counts {fr['best_offset_counts']})")
    co = summary["colour"]
    log.info("Colour: mean gain r/g/b " + " ".join(f"{v:.3f}" for v in co["mean_gain_rgb"])
             + ", offset " + " ".join(f"{v:+.1f}" for v in co["mean_offset_rgb"]))
    log.info("READ: a shift or frame offset that is common and gains several dB means the")
    log.info("  comparison is misaligned -- fix that before quoting anything. What is left")
    log.info("  after shift + colour, against the coarse input's own score, is texture the")
    log.info("  model redrew instead of keeping. The colour row is an UPPER BOUND on a colour")
    log.info("  or contrast mismatch: the fit is in-sample (six numbers on the known pixels),")
    log.info("  and least squares shrinks ANY imperfect image toward its mean -- with equal")
    log.info("  contrast and correlation r that alone gains 10*log10(2/(1+r)) dB (0.7 at")
    log.info("  r = 0.7). A gain below 1 is that shrinkage as often as a cast.")
    log.info("=" * 88)
    log.info(f"Wrote {output}")

    if grid and strips:
        order = sorted(rows, key=lambda r: r["delta_mag"])
        pick = sorted({int(round(v)) for v in np.linspace(0, len(order) - 1,
                                                           min(n_grid, len(order)))})
        body = np.concatenate([strips[order[k]["sample"]] for k in pick], axis=0)
        head = np.zeros((16, body.shape[1], 3), np.uint8)
        tw = body.shape[1] // 5
        for c, lab in enumerate(("source", "coarse input", "external output", "target",
                                 "|output - target| x4")):
            cv2.putText(head, lab, (c * tw + 4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1, cv2.LINE_AA)
        Path(grid).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(grid), np.concatenate([head, body], axis=0)[:, :, ::-1])
        log.info(f"Wrote {grid} ({len(pick)} samples, smallest to largest camera move)")
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  REAL PHOTO vs VIEWCRAFTER (2026-10-28)
# ─────────────────────────────────────────────────────────────────────────────
# A first look at real images, before a real dataset: one street photo, a few
# declared camera moves, our refiners and ViewCrafter on the SAME coarse
# renders. The photo is LETTERBOXED: its width spans the frame's horizontal
# field of view (Config.fov_deg, 70 deg -- a phone's main camera is close), so
# a 16:9 photo fills exactly the centred 16:9 band (default_band), the rows
# ViewCrafter is given and every model is shown on. The rows above and below
# are unobserved (parsed["valid"]), like the beyond-the-frame holes of every
# training render. A single photo has no target view, so nothing here is
# scored against ground truth; the one number is how much of its own input
# each model kept.
REAL_PIVOT_DEFAULT_M = 6.0


def real_moves(pivot_m: float) -> Dict[str, CameraMove]:
    """The declared moves for a real photo, small to large. An orbit circles a
    point pivot_m straight ahead (the subject) and keeps it centred."""
    def orbit(deg: float) -> CameraMove:         # + = the camera circles LEFT, turns right
        r = math.radians(deg)
        return CameraMove(yaw_right_deg=deg, tx=-pivot_m * math.sin(r),
                          tz=pivot_m * (1.0 - math.cos(r)), move_type="orbit")
    return {"turn_r10": CameraMove(yaw_right_deg=10.0, move_type="inplace"),
            "step_r1m": CameraMove(tx=1.0, move_type="lateral"),
            "orbit_l15": orbit(15.0),
            "rise1m_tilt8": CameraMove(pitch_down_deg=8.0, ty=-1.0, move_type="inplace"),
            "orbit_r25": orbit(-25.0)}


def _real_pivot(assets: SceneAssets, cfg: Config) -> float:
    """The subject's distance: the largest person centred in the middle third
    of the frame, else REAL_PIVOT_DEFAULT_M; clamped to 2-20 m."""
    best = None
    for p in assets.persons:
        m, d = p.get("mask"), p.get("depth_m")
        if m is None or not d or not np.any(m):
            continue
        xs = np.nonzero(m)[1]
        if (cfg.image_w / 3 <= xs.mean() <= 2 * cfg.image_w / 3
                and (best is None or xs.size > best[0])):
            best = (xs.size, float(d))
    return float(min(max(best[1] if best else REAL_PIVOT_DEFAULT_M, 2.0), 20.0))


def _nearest(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nearest-neighbour resize of any dtype: labels and ids stay ids, and depth
    gets no blended values between a person and the street behind."""
    ys = np.minimum(((np.arange(h) + 0.5) * a.shape[0] / h).astype(int), a.shape[0] - 1)
    xs = np.minimum(((np.arange(w) + 0.5) * a.shape[1] / w).astype(int), a.shape[1] - 1)
    return a[np.ix_(ys, xs)]


def letterbox_photo(rgb: np.ndarray, cfg: Config, band: Tuple[int, int], parts: Pipeline2,
                    parse_scale: int = 2) -> Tuple[np.ndarray, dict]:
    """The photo in a cfg.image_h x cfg.image_w canvas: centre-cropped to the
    band's aspect, resized into the band's rows, black elsewhere. The
    estimators see the photo alone, at parse_scale x the band's size (more
    pixels per person than the canvas has); their maps come back by nearest
    neighbour into the band, and parsed["valid"] marks those rows as the only
    observed ones."""
    y0, y1 = band
    bh, bw = y1 - y0, cfg.image_w
    h, w = rgb.shape[:2]
    if w * bh > h * bw:                          # wider than the band: crop the sides
        cw = int(round(h * bw / bh))
        rgb = rgb[:, (w - cw) // 2:(w - cw) // 2 + cw]
    else:                                        # taller: crop top and bottom
        ch = int(round(w * bh / bw))
        rgb = rgb[(h - ch) // 2:(h - ch) // 2 + ch]
    strip = cv2.resize(rgb, (bw, bh), interpolation=cv2.INTER_AREA)
    hi = (cv2.resize(rgb, (bw * parse_scale, bh * parse_scale), interpolation=cv2.INTER_AREA)
          if parse_scale > 1 else strip)
    est = _run_estimators(parts, np.ascontiguousarray(hi))
    H, W = cfg.image_h, cfg.image_w
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[y0:y1] = strip
    parsed = {"depth_map": np.ones((H, W), np.float32), "label_map": np.zeros((H, W), np.int32),
              "instance_map": np.zeros((H, W), np.int32),
              "confidence": np.zeros((H, W), np.float32), "valid": np.zeros((H, W), bool),
              "depth_scale": float(est.get("depth_scale", 1.0)),
              "camera_height_est_m": est.get("camera_height_est_m")}
    for k in _EST_KEYS:
        parsed[k][y0:y1] = _nearest(np.asarray(est[k]), bh, bw)
    parsed["valid"][y0:y1] = True
    return canvas, parsed


def real_photo(image: str, checkpoints: List[str], inputs_dir: str, output_dir: str,
               names: Optional[List[str]] = None, camera_height: Optional[float] = 1.5,
               pivot_m: Optional[float] = None, frames: int = VC_FRAMES,
               size: Tuple[int, int] = VC_SIZE, seed: int = 0,
               num_inference_steps: int = 30, mixed_precision: str = "no",
               pretrained_model: Optional[str] = None, parse_scale: int = 2,
               cfg: Optional[Config] = None) -> dict:
    """
    One real photo through the declared moves (real_moves):
      <inputs_dir>/<move>/frame_00..NN.png + meta.json and manifest.json --
          export_band's layout, so viewcrafter_band.py (the sbatch's
          STAGE=generate) runs on it unchanged;
      <output_dir>/<name>/<move>.png -- each checkpoint's view, the full frame;
      <output_dir>/coarse|hole/<move>.png -- what every model was given;
      <output_dir>/canvas.png, real_photo.json -- the letterboxed photo, what
          the estimators found, and the settings.
    The person completer is the first checkpoint's; a checkpoint trained with
    another is refused (apply_saved_frontend). The scene is built once, so
    every model, ViewCrafter included, gets identical renders.
    """
    if not checkpoints:
        raise SystemExit("real_photo needs at least one checkpoint")
    names = list(names) if names else [Path(c).parent.name for c in checkpoints]
    if len(names) != len(checkpoints) or len(set(names)) != len(names):
        raise SystemExit(f"--names must give one distinct name per checkpoint, got {names}")
    if {"coarse", "hole"} & set(names):
        raise SystemExit("--names may not be 'coarse' or 'hole' (output folders)")
    cfg = cfg or Config()
    cfg.real_camera_height_m = camera_height or None
    bgr = cv2.imread(image)
    if bgr is None:
        raise SystemExit(f"cannot read the photo {image}")
    import hashlib
    sha = hashlib.sha1(Path(image).read_bytes()).hexdigest()[:16]
    band = default_band(cfg, size)
    y0, y1 = band

    # The front-end first: the scene is built with the completer the
    # checkpoints were trained on.
    bundle = load_bundle(checkpoints[0], pretrained_model, mixed_precision, cfg)
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    canvas, parsed = letterbox_photo(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg, band, parts,
                                     parse_scale)
    assets = _assemble(parts, parsed, canvas, cfg)
    if render_provenance(assets, CameraMove())[1].astype(bool)[~parsed["valid"]].mean() < 0.9:
        raise SystemExit("the rows outside the photo render as geometry from the source view: "
                         "this pipeline2_carla_v2.py predates parsed['valid'] "
                         "(BackgroundModule.lift_mask) -- sync it")
    pivot = float(pivot_m) if pivot_m else _real_pivot(assets, cfg)
    moves = real_moves(pivot)
    samples = sorted(moves)

    inp, out = Path(inputs_dir), Path(output_dir)
    manifest = {"samples": samples, "subset": _subset_tag(samples), "n": len(samples),
                "split": "real", "image": str(Path(image).resolve()), "image_sha1": sha,
                "band": [y0, y1], "frame_hw": [cfg.image_h, cfg.image_w],
                "frames": frames, "size": list(size), "target_frame": frames - 1,
                "amodal_completer": getattr(cfg, "amodal_completer", None),
                "amodal_completer_tag": getattr(cfg, "amodal_completer_tag", "") or "",
                "geometry": geometry_tag(cfg), "pivot_m": round(pivot, 3),
                "moves": {k: m.as_dict() for k, m in moves.items()},
                "holes": "black (0), as in ViewCrafter's point-cloud renders",
                "path": "CameraMove.interpolate(k / (frames - 1)); last frame = the target move",
                **_run_stamp()}
    old = inp / "manifest.json"
    if old.exists():
        prev = json.loads(old.read_text())
        for k in ("image_sha1", "subset", "band", "frames", "size", "amodal_completer_tag",
                  "geometry", "moves"):
            if prev.get(k) != manifest[k]:
                raise SystemExit(f"{old} was written with another {k}: use a new directory "
                                 f"(ViewCrafter's outputs for it would no longer match)")
    for d in (inp, out / "coarse", out / "hole"):
        d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "canvas.png"), canvas[:, :, ::-1])
    renders = {}
    for name in samples:
        mv = moves[name]
        (inp / name).mkdir(exist_ok=True)
        hole_t = _write_vc_frames(assets, mv, band, size, frames, cfg, inp / name)
        coarse, hole, _inst, _sky, seg_t = render_provenance(assets, mv)
        renders[name] = (coarse, hole, seg_t)
        (inp / name / "meta.json").write_text(json.dumps({
            "sample": name, "move": mv.as_dict(), **_move_row(mv), "band": [y0, y1],
            "frames": frames, "size": list(size),
            "target_hole_frac_band": round(float(hole_t[y0:y1].mean()), 4)}, indent=2))
        cv2.imwrite(str(out / "coarse" / f"{name}.png"), coarse[:, :, ::-1])
        cv2.imwrite(str(out / "hole" / f"{name}.png"), hole.astype(np.uint8) * 255)
    old.write_text(json.dumps(manifest, indent=2))

    models = {}
    for ci, (ck, nm) in enumerate(zip(checkpoints, names)):
        if ci:
            del bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            bundle = load_bundle(ck, pretrained_model, mixed_precision, cfg)
        (out / nm).mkdir(exist_ok=True)
        models[nm] = {"checkpoint": ck, "backend": bundle.backend, "epoch": bundle.epoch,
                      "ema": bundle.ema_status}
        for name in samples:
            coarse, hole, seg_t = renders[name]
            gen, _n = _generate_for_eval(bundle, assets, coarse, hole, seg_t, moves[name],
                                         num_inference_steps, 0.0, 4.0, seed=seed)
            cv2.imwrite(str(out / nm / f"{name}.png"),
                        _require_hwc3(gen, "generated view", cfg)[:, :, ::-1])
        log.info(f"real_photo: {nm} ({bundle.backend}, epoch {bundle.epoch}) -> {out / nm}")

    info = {"image": manifest["image"], "image_sha1": sha, "band": [y0, y1],
            "fov_deg": cfg.fov_deg, "camera_height_m": cfg.real_camera_height_m,
            "depth_scale": parsed["depth_scale"],
            "camera_height_est_m": parsed["camera_height_est_m"],
            "persons": len(assets.persons), "vehicles": len(assets.vehicles),
            "pivot_m": round(pivot, 3), "moves": manifest["moves"],
            "target_hole_frac_band": {n: round(float(renders[n][1][y0:y1].mean()), 4)
                                      for n in samples},
            "models": models, "seed": seed, "num_inference_steps": num_inference_steps,
            "amodal_completer_tag": manifest["amodal_completer_tag"],
            "geometry": manifest["geometry"], "inputs_dir": str(inp), **_run_stamp()}
    (out / "real_photo.json").write_text(json.dumps(info, indent=2))
    log.info(f"real_photo: {info['persons']} people and {info['vehicles']} vehicles found; "
             f"depth x{info['depth_scale']} (ground {info['camera_height_est_m']} m below the "
             f"camera before scaling); orbit pivot {pivot:.1f} m; {len(samples)} moves -> "
             f"{inp} (ViewCrafter's inputs) and {out}")
    return info


def real_photo_figure(inputs_dir: str, output_dir: str, output: str,
                      external_dir: Optional[str] = None,
                      external_name: str = "viewcrafter") -> dict:
    """
    The real-photo comparison in one image: a row per move -- the photo, the
    coarse render every model was given (holes black), each checkpoint's view
    and the external model's, all cut to the band -- and per model and move
    the PSNR against that coarse render on the pixels it had: how much of its
    own input the model kept. A single photo has no target view, so that is
    the one number it allows (on Town05 it showed ViewCrafter redrawing what
    it was given). Writes <output> (PNG) and the same name with .json.
    """
    inp, out = Path(inputs_dir), Path(output_dir)
    man = load_band_manifest(str(inp / "manifest.json"))
    info = json.loads((out / "real_photo.json").read_text())
    y0, y1 = (int(v) for v in man["band"])
    canvas = cv2.imread(str(out / "canvas.png"))[:, :, ::-1]
    names = list(info["models"]) + ([external_name] if external_dir else [])
    cols = ["photo", "coarse input"] + names
    kept = {m: {} for m in names}
    rows = []
    for s in man["samples"]:
        coarse = cv2.imread(str(out / "coarse" / f"{s}.png"))[:, :, ::-1][y0:y1]
        known = cv2.imread(str(out / "hole" / f"{s}.png"), cv2.IMREAD_GRAYSCALE)[y0:y1] == 0
        shown = coarse.copy()
        shown[~known] = 0
        views = [cv2.imread(str(out / m / f"{s}.png"))[:, :, ::-1][y0:y1]
                 for m in info["models"]]
        if external_dir:
            views.append(_external_view(external_dir, s, (y1 - y0, canvas.shape[1])))
        for m, v in zip(names, views):
            kept[m][s] = _masked_psnr_uint8(v, coarse, known)
        rows.append((s, [canvas[y0:y1], shown] + views))

    th, tw = y1 - y0, canvas.shape[1]
    head = 28
    grid = np.zeros((head + th * len(rows), tw * len(cols), 3), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for c, label in enumerate(cols):
        scale = 0.6                              # long checkpoint names shrink to their tile
        while scale > 0.3 and cv2.getTextSize(label, font, scale, 1)[0][0] > tw - 12:
            scale -= 0.05
        cv2.putText(grid, label, (c * tw + 8, 20), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    for r, (s, tiles) in enumerate(rows):
        for c, t in enumerate(tiles):
            grid[head + r * th:head + (r + 1) * th, c * tw:(c + 1) * tw] = t
        tag = f"{s}  holes {info['target_hole_frac_band'].get(s, 0):.0%}"
        cv2.rectangle(grid, (0, head + r * th), (9 * len(tag) + 10, head + r * th + 24),
                      (0, 0, 0), -1)
        cv2.putText(grid, tag, (6, head + r * th + 17), font, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), grid[:, :, ::-1])
    res = {"samples": man["samples"], "columns": cols, "kept_psnr": kept,
           "mean_kept_psnr": {m: (float(np.mean([v for v in kept[m].values() if v is not None]))
                                  if any(v is not None for v in kept[m].values()) else None)
                              for m in names},
           "external_dir": external_dir, "image": info["image"], **_run_stamp()}
    Path(output).with_suffix(".json").write_text(json.dumps(res, indent=2))
    log.info("")
    log.info("REAL PHOTO: PSNR against each model's own coarse render on the pixels it had "
             "(how much of its input it kept; no target exists)")
    log.info(f"{'model':<40}" + "".join(f"{s:>14}" for s in man["samples"]) + f"{'mean':>10}")
    for m in names:
        log.info(f"{m:<40}" + "".join(f"{kept[m][s]:>14.2f}" if kept[m][s] is not None
                                      else f"{'-':>14}" for s in man["samples"])
                 + (f"{res['mean_kept_psnr'][m]:>10.2f}" if res['mean_kept_psnr'][m] is not None
                    else f"{'-':>10}"))
    log.info(f"Wrote {output} and {Path(output).with_suffix('.json')}")
    return res


def eval_all(checkpoint: str, data_dir: str, out_provenance: str,
             out_identity: str, n_samples: int = 500,
             min_identity_box: int = MIN_IDENTITY_BOX,
             num_inference_steps: int = 30, mixed_precision: str = "no",
             pretrained_model: Optional[str] = None,
             guidance_scale: Optional[float] = None,
             known_blend: Optional[float] = None,
             cfg: Optional[Config] = None, split: str = "val",
             max_step_deg: float = 0.0, max_step_m: float = 4.0,
             use_ema: bool = True,
             allow_ema_mismatch: bool = False,
             actor_guidance: Optional[float] = None,
             seed: int = 0, band_manifest: Optional[str] = None,
             external_dir: Optional[str] = None, external_name: str = "viewcrafter",
             geometry: str = "gt", geometry_cache: Optional[str] = None):
    """
    eval_provenance and eval_identity in a SINGLE pass.

    They were two commands doing the same expensive work twice. Both iterate
    the same validation split, parse the same scenes, render the same coarse
    views, and run the same 30-step CFG sampler with the same fixed seed -- so
    the generated images are identical between them -- and each loads the full
    Stable Diffusion stack separately to do it. Job 63636572 spent 115 minutes
    across two backends on what is really one pass of work.

    Fusing them roughly halves every evaluation from here on. Nothing about the
    metrics changes: the per-sample provenance row and the per-actor records
    are computed from exactly the same generated image as before, with the same
    helpers, and the two JSONs stay comparable with the split versions. This is
    a scheduling change, not a measurement change -- and the split commands
    remain available for spot checks.

    `seed` (2026-10-19): the sampler's noise seed, the same for every sample
    and both backends. 0 is what every earlier JSON used, so they stay
    comparable. A seed-AVERAGED evaluation -- declared before looking, to cut
    the sampling noise in a paired gap of ~0.1 dB -- runs this once per seed
    into its own results root (the sbatch's EVAL_SEED) and combines them with
    `merge_seeds`; the merged root is a drop-in for `compare`.

    `band_manifest` (2026-10-27): an export_band manifest. Only its samples
    are scored, and only its band of rows: every image and mask is cut to the
    band, and the per-actor table keeps the actors whose whole box is inside
    it. `external_dir`: score <external_dir>/<sample>.png (ViewCrafter's
    output, from viewcrafter_band.py) instead of sampling a checkpoint, with
    the manifest's front-end; recorded as backend `external_name`.

    `geometry` (2026-10-28): "gt" lifts the source photo from CARLA's ground
    truth, as every earlier result did; "estimated" lifts it from the
    estimators (scene_from_carla_batch_estimated; `geometry_cache` keeps their
    maps), so the coarse render, the conditioning and the actor tokens are
    what a real photo would give. The SCORED actors stay the ground truth's:
    their target boxes come from the GT scene, so the two modes pair actor for
    actor in compare, and an actor the estimators missed is scored as a miss
    rather than dropped. The header records the estimators (geometry_tag);
    Config.real_camera_height_m rescales their depth (None = their own scale).
    """
    cfg = cfg or Config()
    if geometry not in ("gt", "estimated"):
        raise SystemExit(f"geometry must be 'gt' or 'estimated', got {geometry!r}")
    estimated = geometry == "estimated"
    if estimated and external_dir:
        raise SystemExit("--geometry estimated samples a checkpoint; external images were "
                         "rendered from whatever front-end their band manifest records")
    if not estimated and (geometry_cache or cfg.real_camera_height_m
                          or getattr(cfg, "real_depth_ruler_m", None)
                          or getattr(cfg, "real_depth_global_scale", None)
                          or getattr(cfg, "real_depth_edge_tau", None)
                          or getattr(cfg, "depth_crossfit_dir", None)):
        raise SystemExit("--geometry_cache, --camera_height, --depth_ruler, "
                         "--depth_global_scale, --depth_edge_tau and --depth_crossfit apply "
                         "to --geometry estimated only (ground-truth depth is never "
                         "predicted, rescaled or filtered)")
    man = load_band_manifest(band_manifest) if band_manifest else None
    if external_dir and man is None:
        raise SystemExit("--external_dir needs --band_manifest: the subset, the band and "
                         "the front-end the external images were made from")
    band = tuple(man["band"]) if man else None
    samples = man["samples"] if man else None
    if man and list(man["frame_hw"]) != [cfg.image_h, cfg.image_w]:
        raise SystemExit(f"{band_manifest} was exported from {man['frame_hw']} frames; "
                         f"this Config renders {cfg.image_h}x{cfg.image_w}")
    if external_dir:
        apply_saved_frontend(cfg, {"amodal_completer": man.get("amodal_completer"),
                                   "amodal_completer_tag": man.get("amodal_completer_tag")},
                             source=f"external images {external_dir} (front-end from "
                                    f"{band_manifest})")
        missing = [s for s in samples if not (Path(external_dir) / f"{s}.png").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(samples)} external images are missing "
                             f"from {external_dir}, e.g. {missing[:3]} -- finish that run first")
        bundle = None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                             guidance_scale_override=guidance_scale,
                             known_blend_override=known_blend,
                             use_ema=use_ema,
                             allow_ema_mismatch=allow_ema_mismatch,
                             actor_guidance_override=actor_guidance)
        device = bundle.device
    percep = PerceptualScorer(device)
    embedder = ActorEmbedder(device)

    rows, records, skipped_small = [], [], 0
    failures = _FailureTracker("eval_all")

    for batch, i, parts in _split_iter(data_dir, cfg, n_samples, split, samples):
        try:
            move = _move_from_batch(batch, i, cfg)
            # assets_gt defines WHICH actors are scored and where; assets is the
            # scene the model is given. The same object unless --geometry estimated.
            assets_gt = scene_from_carla_batch(batch, i, cfg, parts)
            assets = (scene_from_carla_batch_estimated(batch, i, cfg, parts, geometry_cache)
                      if estimated else assets_gt)
            coarse, hole, inst, sky, seg_t, outside = render_provenance(
                assets, move, with_outside=True)
            # THE one generation. Everything below reads from it.
            if external_dir:
                gen, n_steps = _external_view(external_dir, batch["sample_name"][i],
                                              (band[1] - band[0], cfg.image_w)), 1
            else:
                gen, n_steps = _generate_for_eval(bundle, assets, coarse, hole, seg_t,
                                                  move, num_inference_steps,
                                                  max_step_deg, max_step_m, seed=seed)
            tgt = _to_uint8(batch["tgt_rgb"][i])
            inst_gt = render_provenance(assets_gt, move)[2] if estimated else inst
            recs = actor_records(assets_gt, inst_gt, move)
            if band:
                y0, y1 = band
                coarse, hole, inst, inst_gt, sky, outside, tgt = (
                    a[y0:y1] for a in (coarse, hole, inst, inst_gt, sky, outside, tgt))
                if gen.shape[0] != y1 - y0:
                    gen = gen[y0:y1]
                recs = _recs_in_band(recs, band)
            _require_same(gen, tgt, "generated view", "target frame")
            _require_same(coarse, tgt, "coarse render", "target frame")
            src_vis = _source_visibility(assets_gt, Path(data_dir) / batch["sample_name"][i])
        except Exception as e:
            failures.record(batch["sample_name"][i], e)
            continue
        failures.succeeded()

        hole_b = hole.astype(bool)
        known_b = ~hole_b
        sky_b = hole_b & sky.astype(bool)
        disocc_b = hole_b & ~sky_b
        outside_b = disocc_b & outside.astype(bool)
        inside_b = disocc_b & ~outside_b
        rows.append({
            "sample": batch["sample_name"][i],
            **_move_row(move),
            "hole_frac": round(float(hole_b.mean()), 4),
            "sky_frac": round(float(sky_b.mean()), 4),
            "disocc_frac": round(float(disocc_b.mean()), 4),
            "psnr_all": _psnr_uint8(gen, tgt),
            "ssim_all": _ssim_uint8(gen, tgt),
            "psnr_known": _masked_psnr_uint8(gen, tgt, known_b),
            "psnr_hole": _masked_psnr_uint8(gen, tgt, hole_b),
            "psnr_disocc": _masked_psnr_uint8(gen, tgt, disocc_b),
            "psnr_sky": _masked_psnr_uint8(gen, tgt, sky_b),
            "coarse_psnr_all": _psnr_uint8(coarse, tgt),
            "coarse_psnr_known": _masked_psnr_uint8(coarse, tgt, known_b),
            "coarse_psnr_hole": _masked_psnr_uint8(coarse, tgt, hole_b),
            "coarse_psnr_disocc": _masked_psnr_uint8(coarse, tgt, disocc_b),
            "lpips_all": percep.distance(gen, tgt),
            "lpips_disocc": percep.distance(gen, tgt, disocc_b),
            "lpips_known": percep.distance(gen, tgt, known_b),
            "coarse_lpips_all": percep.distance(coarse, tgt),
            "coarse_lpips_disocc": percep.distance(coarse, tgt, disocc_b),
            "coarse_lpips_known": percep.distance(coarse, tgt, known_b),
            "n_actors": int(np.count_nonzero(np.unique(inst_gt))),
            # Estimated geometry: how many actors the model's own render drew,
            # the depth rescale the calibration applied, and the share of the
            # photo left out of the lift as depth edges (--depth_edge_tau).
            **({"est_n_actors": int(np.count_nonzero(np.unique(inst))),
                "est_depth_scale": float(assets.parsed.get("depth_scale", 1.0)),
                **({"est_edge_frac": round(float(np.mean(assets.parsed["depth_edges"])), 4)}
                   if assets.parsed.get("depth_edges") is not None else {})}
               if estimated else {}),
            "outside_frac": round(float(outside_b.mean()), 4),
            "inside_frac": round(float(inside_b.mean()), 4),
            "lpips_outside": percep.distance(gen, tgt, outside_b),
            "coarse_lpips_outside": percep.distance(coarse, tgt, outside_b),
            "lpips_inside": percep.distance(gen, tgt, inside_b),
            "coarse_lpips_inside": percep.distance(coarse, tgt, inside_b),
            "gen_steps": n_steps,
            **({"lpcal_disocc": _lpcal(percep, gen, tgt, disocc_b),
                "coarse_lpcal_disocc": _lpcal(percep, coarse, tgt, disocc_b),
                "lpcal_known": _lpcal(percep, gen, tgt, known_b),
                "coarse_lpcal_known": _lpcal(percep, coarse, tgt, known_b)}
               if getattr(percep, "cal", None) is not None else {}),
        })

        src_emb = {}
        for r in recs:
            actor = assets_gt.actor_by_id(r["instance_id"])
            sbox = _bbox_from_mask(actor["mask"]) if actor.get("mask") is not None else None
            if sbox is not None:
                src_emb[r["instance_id"]] = embedder.embed(assets_gt.image, sbox)
        gen_emb = {r["instance_id"]: embedder.embed(gen, r["bbox_xywh"]) for r in recs}

        for r in recs:
            aid = r["instance_id"]
            bw, bh = r["bbox_xywh"][2], r["bbox_xywh"][3]
            if max(bw, bh) < min_identity_box or min(bw, bh) < MIN_IDENTITY_SHORT_SIDE:
                skipped_small += 1
                continue
            e_src = src_emb.get(aid)
            if e_src is None:
                continue
            other = next((o for o in recs if o["instance_id"] != aid), None)
            records.append({
                **actor_fidelity(gen, tgt, coarse, r["bbox_xywh"], percep),
                "sample": batch["sample_name"][i], "instance_id": aid,
                "category": r["category"], "delta_mag": round(move.angle_deg(), 2),
                "move_type": move.move_type,
                "tgt_visibility": r["visibility"],
                "source_area_px": r["source_area_px"],
                "src_visibility": src_vis.get(aid, (None, False))[0],
                "src_visibility_exact": src_vis.get(aid, (None, False))[1],
                "box_w": int(bw), "box_h": int(bh),
                "cos_model": _cos(e_src, gen_emb.get(aid)),
                "cos_target": _cos(e_src, embedder.embed(tgt, r["bbox_xywh"])),
                "cos_coarse": _cos(e_src, embedder.embed(coarse, r["bbox_xywh"])),
                "cos_other": _cos(e_src, gen_emb.get(other["instance_id"]) if other else None),
            })
        if len(rows) % 25 == 0:
            log.info(f"  {len(rows)} samples, {len(records)} actors ...")

    if not rows:
        failures.raise_summary()
    if man and len(rows) < len(samples):
        log.warning(f"{len(samples) - len(rows)} of the manifest's {len(samples)} samples "
                    f"failed and are not scored; compare pairs only what both runs scored")

    prov_summary = _summarise_provenance(rows)
    # seed and actor_guidance (2026-10-19) are recorded because neither is
    # reconstructible afterwards, and merge_seeds / compare read them. So is
    # the rest of what fixes the measurement (split, step caps, sampler steps,
    # precision): merge_seeds refuses to average passes that differ in any of
    # them, and before this header carried them that check could never fire.
    run_setup = {"split": split, "max_step_deg": max_step_deg, "max_step_m": max_step_m,
                 "num_inference_steps": num_inference_steps,
                 "mixed_precision": mixed_precision}
    if man:
        # merge_seeds refuses to average passes whose band or subset differ.
        run_setup.update(band=[int(band[0]), int(band[1])], subset=man["subset"])
    # Which coarse render every *_coarse / *-LIFT number here is measured
    # against: the amodal front-end's completer hash, "" without one. compare
    # warns when two runs differ in it (see _frontend_note).
    front = {"amodal_completer_tag": getattr(cfg, "amodal_completer_tag", "") or ""}
    if estimated:                    # absent = ground truth, as in every earlier JSON
        front["geometry"] = geometry_tag(cfg)
    if external_dir:
        model = {"checkpoint": str(external_dir), "epoch": None, "guidance_scale": None,
                 "known_blend": None, "actor_guidance": None,
                 "ema": "n/a (external images)", "backend": external_name,
                 "external": True}
    else:
        model = {"checkpoint": checkpoint, "epoch": bundle.epoch,
                 "guidance_scale": bundle.guidance_scale,
                 "known_blend": bundle.known_blend,
                 "actor_guidance": bundle.actor_guidance,
                 "ema": bundle.ema_status, "backend": bundle.backend}
    prov = {"checkpoint": model["checkpoint"], "epoch": model["epoch"], **front,
            "guidance_scale": model["guidance_scale"],
            "known_blend": model["known_blend"],
            "actor_guidance": model["actor_guidance"], "seed": seed, **run_setup,
            "ema": model["ema"], "backend": model["backend"],
            **({"external": True} if external_dir else {}),
            **_run_stamp(),
            "n_scored": len(rows), "summary": prov_summary, "rows": rows}
    Path(out_provenance).parent.mkdir(parents=True, exist_ok=True)
    with open(out_provenance, "w") as f:
        json.dump(prov, f, indent=2)
    _print_provenance_table(prov_summary, len(rows))
    log.info(f"Wrote {out_provenance}")

    if records:
        id_summary = _summarise_identity(records)
        if skipped_small:
            log.info(f"Skipped {skipped_small} actor(s): long side under "
                     f"{min_identity_box}px or short side under "
                     f"{MIN_IDENTITY_SHORT_SIDE}px")
        ident = {"checkpoint": model["checkpoint"], "epoch": model["epoch"], **front,
                 "ema": model["ema"], "backend": model["backend"],
                 "guidance_scale": model["guidance_scale"],
                 "known_blend": model["known_blend"],
                 "actor_guidance": model["actor_guidance"], "seed": seed, **run_setup,
                 **({"external": True} if external_dir else {}),
                 **_run_stamp(),
                 "n_actors": len(records), "min_identity_box": min_identity_box,
                 "skipped_small_boxes": skipped_small,
                 "summary": id_summary, "records": records}
        with open(out_identity, "w") as f:
            json.dump(ident, f, indent=2)
        _print_identity_table(id_summary, len(records))
        log.info(f"Wrote {out_identity}")
    else:
        log.warning("No actors scored -- identity/fidelity JSON not written.")
    return prov


# ─────────────────────────────────────────────────────────────────────────────
#  MERGE_SEEDS -- seed-averaged evaluation (2026-10-19)
# ─────────────────────────────────────────────────────────────────────────────
# The method leads ControlNet by +0.13 dB PSNR at d 0.12 (RECIPE=parity), and
# part of every per-sample difference is the sampler's noise draw. Scoring each
# sample under K seeds and averaging per sample BEFORE pairing shrinks that
# part ~1/K, for K eval passes and nothing else changed: same samples, same
# metrics, same summaries, same `compare`. K is declared before looking.
#
# Every row field eval_all writes is classified here, read off the dicts it
# builds (and checked against the JSONs its selftest writes):
#   KEY   -- pairs a row across seeds;
#   FIXED -- a function of the sample alone (camera, geometry, the coarse
#            render and everything scored from it, the actor boxes): must
#            agree across seeds, and is kept;
#   GEN   -- computed from the generated image: averaged (nanmean).
# A field in none of them STOPS the merge. A new metric has to be classified
# on purpose, not averaged or copied by default.
_PROV_KEY = ("sample",)
_PROV_FIXED = ("move_type", "delta_pitch", "delta_yaw", "delta_mag", "shift_m",
               "hole_frac", "sky_frac", "disocc_frac", "n_actors",
               "outside_frac", "inside_frac", "gen_steps",
               "coarse_psnr_all", "coarse_psnr_known", "coarse_psnr_hole",
               "coarse_psnr_disocc", "coarse_lpips_all", "coarse_lpips_disocc",
               "coarse_lpips_known", "coarse_lpips_outside", "coarse_lpips_inside",
               "coarse_lpcal_disocc", "coarse_lpcal_known",
               "est_n_actors", "est_depth_scale",           # --geometry estimated only
               "est_edge_frac")                             # ...with --depth_edge_tau
_PROV_GEN = ("psnr_all", "ssim_all", "psnr_known", "psnr_hole", "psnr_disocc",
             "psnr_sky", "lpips_all", "lpips_disocc", "lpips_known",
             "lpips_outside", "lpips_inside", "lpcal_disocc", "lpcal_known")
_IDENT_KEY = ("sample", "instance_id")
_IDENT_FIXED = ("category", "delta_mag", "move_type", "tgt_visibility",
                "source_area_px", "src_visibility", "src_visibility_exact",
                "box_w", "box_h", "actor_psnr_coarse", "actor_lpips_coarse",
                "actor_lpcal_coarse", "cos_target", "cos_coarse")
_IDENT_GEN = ("actor_psnr_model", "actor_lpips_model", "actor_lpcal_model",
              "cos_model", "cos_other")
# Header fields. MUST_MATCH: a difference means the roots measured different
# things -- refused. PER_RUN: differ per seed pass by design (recorded in
# merged_from). DERIVED: rebuilt from the merged rows. Anything else must
# simply agree across the roots, or the merge stops.
_MERGE_MUST_MATCH = ("epoch", "ema", "backend", "guidance_scale", "known_blend",
                     "actor_guidance", "split", "max_step_deg", "max_step_m",
                     "num_inference_steps", "mixed_precision",
                     "min_identity_box", "skipped_small_boxes")
_MERGE_PER_RUN = ("checkpoint", "slurm_job_id", "written_at", "seed")
_MERGE_DERIVED = ("n_scored", "summary", "rows", "n_actors", "records")


def _same_value(a, b) -> bool:
    """Equality for seed-independent values. Floats get a small tolerance:
    the coarse-render perceptual scores run through VGG on whichever GPU each
    pass got, and must not stop a merge over the last few bits."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
        return a == b
    if isinstance(a, int) and isinstance(b, int):        # counts, ids, epochs: exact
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)
    return a == b


def _merge_rows(per_root: List[List[dict]], roots: List[str], key: tuple,
                fixed: tuple, gen: tuple, what: str) -> List[dict]:
    """One merged row per KEY, in the first root's order (see _PROV_KEY)."""
    known = set(key) | set(fixed) | set(gen)
    index = []
    for rows, root in zip(per_root, roots):
        d = {}
        for r in rows:
            unknown = sorted(set(r) - known)
            if unknown:
                raise SystemExit(
                    f"merge_seeds: {what} in {root} has unclassified field(s) "
                    f"{unknown}. Add each to the FIXED or GEN list beside "
                    f"merge_seeds (seed-independent or generation-dependent) "
                    f"before merging -- refusing to guess.")
            k = tuple(r[f] for f in key)
            if k in d:
                raise SystemExit(f"merge_seeds: {what} {k} appears twice in {root}")
            d[k] = r
        index.append(d)
    ref = set(index[0])
    for d, root in zip(index[1:], roots[1:]):
        if set(d) != ref:
            a_only, b_only = sorted(ref - set(d)), sorted(set(d) - ref)
            raise SystemExit(
                f"merge_seeds: {what} sets differ -- {len(a_only)} only in "
                f"{roots[0]} (e.g. {a_only[:3]}), {len(b_only)} only in {root} "
                f"(e.g. {b_only[:3]}). A sample that failed in one pass cannot "
                f"be averaged over seeds it does not have; re-run that pass.")
    merged = []
    for r0 in per_root[0]:
        k = tuple(r0[f] for f in key)
        recs = [d[k] for d in index]
        for r, root in zip(recs[1:], roots[1:]):
            if set(r) != set(r0):
                raise SystemExit(
                    f"merge_seeds: {what} {k} has fields {sorted(set(r0) ^ set(r))} "
                    f"in only one of {roots[0]} / {root} -- the passes ran with "
                    f"different scorers (e.g. `lpips` installed for one only).")
        out = {}
        for f, v0 in r0.items():
            vals = [r[f] for r in recs]
            if f in key:
                out[f] = v0
            elif f in fixed:
                for v, root in zip(vals[1:], roots[1:]):
                    if not _same_value(v0, v):
                        raise SystemExit(
                            f"merge_seeds: {what} {k}: seed-independent field {f!r} "
                            f"is {v0!r} in {roots[0]} but {v!r} in {root} -- these "
                            f"passes did not score the same scenes with the same code.")
                out[f] = v0
            else:
                present = [v for v in vals if v is not None]
                if not present:
                    out[f] = None
                elif len(present) != len(vals):
                    # None = "stratum too small to score", a property of the
                    # mask, so it cannot differ between seeds of one sample.
                    raise SystemExit(f"merge_seeds: {what} {k}: {f!r} is None in some "
                                     f"seeds only ({vals}) -- refusing to average a subset.")
                else:
                    arr = np.asarray(present, dtype=np.float64)
                    out[f] = (float(np.nanmean(arr)) if not np.isnan(arr).all()
                              else float("nan"))
        merged.append(out)
    return merged


def _merge_headers(heads: List[dict], roots: List[str], what: str) -> dict:
    """The merged JSON's header: R0's keys and order, MUST_MATCH checked,
    per-pass fields replaced by `seeds` / `merged_from`."""
    for h, root in zip(heads, roots):
        if "seeds" in h or "merged_from" in h:
            raise SystemExit(f"merge_seeds: {root}'s {what} is already a merge -- "
                             f"merge the per-seed roots directly, so every seed "
                             f"carries equal weight.")
    seeds = [int(h.get("seed", 0) or 0) for h in heads]   # pre-2026-10-19 = seed 0
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"merge_seeds: duplicate seeds {seeds} across {roots} -- "
                         f"the same draw twice is not two samples of the noise.")
    keys = list(dict.fromkeys(k for h in heads for k in h))
    first = {}
    for k in keys:
        if k in _MERGE_PER_RUN or k in _MERGE_DERIVED:
            continue
        # Compared among the roots that RECORD the key: an identity JSON from
        # before 2026-10-19 has no guidance_scale (its provenance twin, checked
        # too, does). actor_guidance and geometry are the exceptions: absent
        # means off / ground-truth geometry, so a GT pass and an estimated
        # pass are refused here rather than averaged.
        have = [(r, h.get(k)) for r, h in zip(roots, heads)
                if k in h or k in ("actor_guidance", "geometry")]
        first[k] = have[0][1]
        bad = [(r, v) for r, v in have[1:] if not _same_value(have[0][1], v)]
        if bad:
            kind = "must match" if k in _MERGE_MUST_MATCH else "is not per-seed"
            raise SystemExit(
                f"merge_seeds: refusing to merge {what}: {k!r} {kind} but differs -- "
                f"{have[0][0]}={have[0][1]!r}, " + ", ".join(f"{r}={v!r}" for r, v in bad))
    import datetime
    out = {}
    for k in keys:
        if k == "seed":
            out["seeds"] = seeds
        elif k == "slurm_job_id":
            # Joined, so compare's same-job check still pairs two merges made
            # from the same set of passes and flags two that were not. None if
            # ANY pass is unstamped (2026-10-19): a joined '?+?' is truthy and
            # read as a job id, which silenced compare's "predates run
            # stamping" warning. Each pass's id stays in merged_from.
            ids = [h.get(k) for h in heads]
            out[k] = "+".join(str(i) for i in ids) if all(ids) else None
        elif k == "written_at":
            out[k] = datetime.datetime.now().isoformat(timespec="seconds")
        elif k in _MERGE_DERIVED:
            out[k] = None                         # filled by the caller
        elif k == "checkpoint":
            out[k] = heads[0].get(k)              # each pass's is in merged_from
        else:
            out[k] = first[k]
    out.setdefault("seeds", seeds)
    out["merged_from"] = [{"root": r, "seed": s, "slurm_job_id": h.get("slurm_job_id"),
                           "written_at": h.get("written_at"),
                           "checkpoint": h.get("checkpoint")}
                          for r, s, h in zip(roots, seeds, heads)]
    return out


def merge_seeds(roots: List[str], backends: List[str], out_root: str) -> dict:
    """
    Average eval_all results over sampler seeds, per sample (and per actor).

    Each root is one eval_all pass (pipeline2_provenance.sbatch EVAL_SEED=k
    writes <split>_seed<k>; seed 0 is the plain root). Per backend: the sample
    sets and (sample, instance_id) sets must be identical, seed-independent
    fields must agree, and epoch / ema / guidance_scale / actor_guidance /
    known_blend (and, where both record them, split / max_step_* /
    num_inference_steps / mixed_precision) must match -- otherwise it
    refuses. Generation-dependent fields are averaged; summaries are
    recomputed with the same _summarise_provenance / _summarise_identity
    eval_all uses, so
    <out_root>/<backend>/ is a drop-in for `compare`. run_info.json is copied
    from the first root. K=1 reproduces its input.
    """
    import shutil
    if not roots:
        raise SystemExit("merge_seeds: no --roots given")
    out_p = Path(out_root).resolve()
    if any(Path(r).resolve() == out_p for r in roots):
        raise SystemExit(f"merge_seeds: --out_root {out_root} is one of the inputs")
    report = {}
    for b in backends:
        provs, idents, ident_roots = [], [], []
        for r in roots:
            f = Path(r) / b / "provenance_eval.json"
            if not f.exists():
                raise SystemExit(f"merge_seeds: missing {f}")
            provs.append(json.loads(f.read_text()))
            fi = Path(r) / b / "identity_eval.json"
            if fi.exists():
                idents.append(json.loads(fi.read_text()))
                ident_roots.append(r)
        if idents and len(idents) != len(roots):
            missing = [r for r in roots if r not in ident_roots]
            raise SystemExit(f"merge_seeds: {b}: identity_eval.json missing under "
                             f"{missing} but present elsewhere")

        head = _merge_headers(provs, roots, f"{b}/provenance_eval.json")
        rows = _merge_rows([p.get("rows", []) for p in provs], roots,
                           _PROV_KEY, _PROV_FIXED, _PROV_GEN, f"{b} sample")
        head["n_scored"] = len(rows)
        head["summary"] = _summarise_provenance(rows)
        head["rows"] = rows
        # The seed noise floor itself: each pass's headline means. Their
        # spread is what one seed's table could not resolve.
        spec = dict(_LIFT_SPECS)
        per_seed = {}
        for name in ("psnr_all", "D-LIFT", "P-LIFT", "KEPT"):
            ms = []
            for p in provs:
                v = [spec[name](r) for r in p.get("rows", [])]
                v = [x for x in v if x is not None]
                ms.append(float(np.mean(v)) if v else None)
            per_seed[name] = ms
        head["per_seed_means"] = per_seed
        dst = Path(out_root) / b
        dst.mkdir(parents=True, exist_ok=True)
        with open(dst / "provenance_eval.json", "w") as f:
            json.dump(head, f, indent=2)

        n_act = 0
        if idents:
            ih = _merge_headers(idents, roots, f"{b}/identity_eval.json")
            recs = _merge_rows([d.get("records", []) for d in idents], roots,
                               _IDENT_KEY, _IDENT_FIXED, _IDENT_GEN, f"{b} actor")
            ih["n_actors"] = n_act = len(recs)
            ih["summary"] = _summarise_identity(recs) if recs else {}
            ih["records"] = recs
            with open(dst / "identity_eval.json", "w") as f:
                json.dump(ih, f, indent=2)

        infos = [Path(r) / b / "run_info.json" for r in roots]
        if infos[0].exists():
            shutil.copyfile(infos[0], dst / "run_info.json")
            srcs = set()
            for fi in infos:
                if fi.exists():
                    srcs.add(json.loads(fi.read_text()).get("source_checkpoint"))
            if len(srcs) > 1:
                log.warning(f"merge_seeds: {b}: the passes snapshotted different source "
                            f"checkpoints {sorted(map(str, srcs))} (same epoch, or the "
                            f"merge would have refused). run_info.json is {roots[0]}'s.")
        log.info(f"merge_seeds: {b}: {len(roots)} seed(s) {head['seeds']}, "
                 f"{len(rows)} samples, {n_act} actors -> {dst}")
        for name, ms in per_seed.items():
            v = [m for m in ms if m is not None]
            if len(v) > 1:
                log.info(f"    {name:<9} per-seed means "
                         + " ".join(f"{m:+.4f}" for m in v)
                         + f"   sd {float(np.std(v, ddof=1)):.4f}")
        report[b] = {"n_samples": len(rows), "n_actors": n_act, "seeds": head["seeds"]}
    return report


# ─────────────────────────────────────────────────────────────────────────────
#  SWEEP -- tune the inference-time knobs, no retraining
# ─────────────────────────────────────────────────────────────────────────────
def sweep(checkpoint: str, data_dir: str, output: str,
          guidance: Optional[List[float]] = None,
          known_blends: Optional[List[float]] = None,
          n_samples: int = 64, num_inference_steps: int = 30,
          mixed_precision: str = "no", pretrained_model: Optional[str] = None,
          cfg: Optional[Config] = None, use_ema: bool = True,
          allow_ema_mismatch: bool = False, split: str = "val",
          actor_guidances: Optional[List[Optional[float]]] = None):
    """
    Score a grid of INFERENCE-time settings on one fixed subset.

    Tune on `val` (the default), never on `test`: choosing settings on the
    held-out town and then reporting on it would make the test numbers
    optimistic by construction.

    These knobs cost nothing to change and have never been tuned on the
    compositional backend: SLConfig.sample_guidance has sat at 3.0 since the
    day it was written, described in its own comment as a first guess. The
    ControlNet backend has a cfg_sweep for exactly this reason and it was never
    run either. Every quality number in this project therefore comes from an
    arbitrary point in a two-dimensional space that can be searched in under an
    hour, while the alternative lever -- retraining -- costs days.

    THE LOOP ORDER IS THE POINT. Parsing the scene and rasterising the coarse
    render is ~1-2s per sample and depends on NOTHING in the grid, so it runs
    once per sample and every setting reuses it; only the sampler re-runs.
    Caching across samples instead would mean holding N SceneAssets in memory
    (meshes, masks, point clouds) which on a 48GB node is a real risk, whereas
    this holds exactly one.

    Reports P-LIFT (the metric that carries the claim), whole-image PSNR, and
    per-actor perceptual lift for each cell, sorted by P-LIFT.

    actor_guidances (2026-10-19) is a third axis: the actor-token CFG scale,
    None = off (the two-branch sampler). Default [None] = the old 2-D grid.
    Compositional only; on ControlNet, and on a no-actor-token ablation, it
    collapses to [None] with a warning rather than scoring identical cells
    under different labels. For the same reason a cell the sampler would run
    two-branch anyway (g_a == g, or whatever else pcomp.use_actor_guidance
    rules out: _actor_guidance_inert) is scored once, as actor guidance off.
    """
    cfg = cfg or Config()
    guidance = guidance or [1.0, 2.0, 3.0, 5.0, 7.0]
    bundle = load_bundle(checkpoint, pretrained_model, mixed_precision, cfg,
                         use_ema=use_ema, allow_ema_mismatch=allow_ema_mismatch)
    known_blends = known_blends or [0.0]
    actor_guidances = list(dict.fromkeys(actor_guidances or [None]))
    if bundle.backend != "compositional" and actor_guidances != [None]:
        log.warning(f"--actor_guidances {actor_guidances} ignored: the "
                    f"{bundle.backend} backend has no actor-token stream.")
        actor_guidances = [None]
    if getattr(bundle.slc, "abl_no_actor_tokens", False) and actor_guidances != [None]:
        log.warning(f"--actor_guidances {actor_guidances} ignored: this checkpoint is "
                    f"a no-actor-token ablation (abl_no_actor_tokens), so there is no "
                    f"actor stream to guide.")
        actor_guidances = [None]
    for ga in actor_guidances:          # validates, and warns once if OOD
        if ga is not None:
            _check_actor_guidance(ga, bundle.slc)
            break
    percep = PerceptualScorer(bundle.device)

    # A cell the sampler runs two-branch anyway (g_a == g, and whatever else
    # pcomp.use_actor_guidance rules out) is the same images as that g's off
    # cell: map it there and score it once (2026-10-19), so no row carries a
    # lever that did not run. Only the remap is de-duplicated; with nothing
    # inert the grid is the old one.
    grid, inert, via_inert = [], [], set()
    for g in guidance:
        for kb in known_blends:
            for ga in actor_guidances:
                cell = (g, kb, ga)
                if ga is not None and _actor_guidance_inert(bundle.slc, g, ga):
                    inert.append((g, ga))
                    cell = (g, kb, None)
                    if cell in grid:
                        continue
                    via_inert.add(cell)
                elif cell in via_inert:
                    continue
                grid.append(cell)
    if inert:
        log.warning(f"{len(set(inert))} (guidance, actor_guidance) pair(s) are inert -- "
                    f"pcomp.use_actor_guidance runs the two-branch sampler for them "
                    f"(e.g. g_a == g) -- and are scored once as actor guidance off: "
                    f"{sorted(set(inert))}")
    acc = {cell: {"plift": [], "psnr": [], "actor_plift": []} for cell in grid}
    failures = _FailureTracker("sweep")
    n_done = 0

    for batch, i, parts in _val_iter(data_dir, cfg, n_samples, split):
        try:
            move = _move_from_batch(batch, i, cfg)
            assets = scene_from_carla_batch(batch, i, cfg, parts)
            coarse, hole, inst, sky, seg_t = render_provenance(assets, move)
            tgt = _to_uint8(batch["tgt_rgb"][i])
            recs = actor_records(assets, inst, move, with_amodal=False)
        except Exception as e:
            failures.record(batch["sample_name"][i], e)
            continue
        failures.succeeded()

        hole_b = hole.astype(bool)
        disocc_b = hole_b & ~(hole_b & sky.astype(bool))
        # Baselines depend only on the sample, so compute them once per sample
        # rather than once per cell.
        c_lp = percep.distance(coarse, tgt, disocc_b)
        actor_boxes = [r["bbox_xywh"] for r in recs
                       if max(r["bbox_xywh"][2:]) >= MIN_IDENTITY_BOX]
        c_actor = [percep.distance(_crop(coarse, b), _crop(tgt, b))
                   for b in actor_boxes]

        for cell in grid:
            g, kb, ga = cell
            bundle.guidance_scale = g
            bundle.known_blend = kb
            bundle.actor_guidance = ga
            try:
                gen = generate_view(bundle, assets, coarse, hole, seg_t, move,
                                    num_inference_steps=num_inference_steps)
            except Exception as e:
                log.warning(f"cell g={g} kb={kb} ga={ga} failed on "
                            f"{batch['sample_name'][i]}: {e}")
                continue
            m_lp = percep.distance(gen, tgt, disocc_b)
            if m_lp is not None and c_lp is not None:
                acc[cell]["plift"].append(c_lp - m_lp)
            acc[cell]["psnr"].append(_psnr_uint8(gen, tgt))
            for b, cb in zip(actor_boxes, c_actor):
                mb = percep.distance(_crop(gen, b), _crop(tgt, b))
                if mb is not None and cb is not None:
                    acc[cell]["actor_plift"].append(cb - mb)
        n_done += 1
        if n_done % 10 == 0:
            log.info(f"  {n_done}/{n_samples} samples x {len(grid)} settings ...")

    if not n_done:
        failures.raise_summary()

    rows = []
    for (g, kb, ga), d in acc.items():
        if not d["plift"]:
            continue
        rows.append({
            "guidance_scale": g, "known_blend": kb, "actor_guidance": ga,
            "p_lift": float(np.mean(d["plift"])),
            "p_lift_sd": float(np.std(d["plift"], ddof=1)) if len(d["plift"]) > 1 else 0.0,
            "psnr_all": float(np.mean(d["psnr"])),
            "actor_p_lift": (float(np.mean(d["actor_plift"]))
                             if d["actor_plift"] else None),
            "n": len(d["plift"]), "n_actors": len(d["actor_plift"]),
        })
    rows.sort(key=lambda r: -r["p_lift"])

    log.info("")
    log.info("=" * 84)
    log.info(f"INFERENCE-KNOB SWEEP  ({bundle.backend}, epoch {bundle.epoch}, "
             f"n={n_done} samples, ema={bundle.ema_status})")
    log.info("=" * 84)
    # The actor-guidance column only when that axis is in the grid, so a
    # default sweep prints exactly the table it always did.
    ag_axis = actor_guidances != [None]
    log.info(f"{'guidance':>9}{'known_blend':>13}"
             + (f"{'actor_g':>9}" if ag_axis else "")
             + f"{'P-LIFT':>10}{'+/-':>9}"
             f"{'PSNR all':>10}{'actor P-LIFT':>14}{'':>4}")
    log.info("-" * 84)
    best = rows[0] if rows else None
    for r in rows:
        mark = "  <-- best" if r is best else ""
        ap = (f"{r['actor_p_lift']:>14.4f}" if r["actor_p_lift"] is not None
              else f"{'--':>14}")
        agc = ""
        if ag_axis:
            agc = (f"{r['actor_guidance']:>9.2f}" if r["actor_guidance"] is not None
                   else f"{'off':>9}")
        # Standard error of the mean, so a difference between cells can be
        # judged instead of just ranked.
        sem = r["p_lift_sd"] / max(math.sqrt(r["n"]), 1.0)
        log.info(f"{r['guidance_scale']:>9.1f}{r['known_blend']:>13.2f}" + agc
                 + f"{r['p_lift']:>10.4f}{sem:>9.4f}{r['psnr_all']:>10.2f}"
                 + ap + mark)
    log.info("-" * 84)
    if best:
        cur = rows[0]
        base = next((r for r in rows if abs(r["guidance_scale"] - 3.0) < 1e-6
                     and r["known_blend"] == 0.0
                     and r["actor_guidance"] is None), None)
        if base and base is not best:
            gain = best["p_lift"] - base["p_lift"]
            sem = math.sqrt(best["p_lift_sd"] ** 2 + base["p_lift_sd"] ** 2) / \
                max(math.sqrt(best["n"]), 1.0)
            log.info(f"Best cell beats the current default (guidance 3.0, "
                     f"known_blend 0"
                     + (", actor guidance off" if ag_axis else "")
                     + f") by {gain:+.4f} P-LIFT (~{gain/max(sem,1e-9):.1f} "
                     f"SEM). For scale, compare it with the paired P-LIFT gap "
                     f"in head_to_head.json.")
        elif base is best:
            log.info("The current default IS the best cell here -- worth knowing, "
                     "and worth saying in the paper that it was searched.")
    log.info("These are FREE. Anything found here costs one eval, not a retrain.")
    log.info("=" * 84)

    out = {"checkpoint": checkpoint, "backend": bundle.backend,
           "epoch": bundle.epoch, "ema": bundle.ema_status, "split": split,
           "n_samples": n_done, **_run_stamp(), "cells": rows}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    log.info(f"Wrote {output}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  EPS_BY_T -- teacher-forced noise-prediction error per timestep (2026-10-15)
# ─────────────────────────────────────────────────────────────────────────────
EPS_T_DEFAULT = (10, 25, 50, 100, 200, 300, 500, 700, 900)
EPS_REGIONS = ("all", "known", "hole", "actor")


def _eps_predictor(bundle: Bundle, scene: SceneAssets, coarse: np.ndarray,
                   hole: np.ndarray, seg: np.ndarray, move: CameraMove):
    """fn(noisy (N,4,h,w), t (N,), uncond) -> the model's noise prediction,
    float32, for ONE frame -- conditioned exactly as generate_view conditions
    the sampler (same image, same camera encoding, same assets, same null
    branch), so a timestep's error here is the error the sampler pays there."""
    cfg = bundle.cfg
    cond = build_conditioning_image(coarse, hole, seg).unsqueeze(0)
    if bundle.backend == "compositional":
        import pipeline2_compositional as pcomp
        cond, assets, delta_v = _compositional_inputs(bundle, scene, cond, move)
        return lambda x, t, uncond: pcomp.denoise_eps(bundle.comp_bundle, cond, delta_v,
                                                      assets, x, t, uncond=uncond)

    dev, wd = bundle.device, bundle.weight_dtype
    delta = encode_move(move, cfg).reshape(1, -1).to(dev, torch.float32)
    cond_d = cond.to(dev, wd)

    @torch.no_grad()
    def fn(x, t, uncond):
        n = x.shape[0]
        ctx = bundle.autocast_ctx() if bundle.autocast_ctx else contextlib.nullcontext()
        with ctx:
            ehs = bundle.delta_encoder(delta)
            if uncond:     # sample_novel_view's null branch: zero image + null_embed
                ehs = bundle.delta_encoder.null_embed.to(ehs.dtype).expand(1, -1, -1)
                c = torch.zeros_like(cond_d)
            else:
                c = cond_d
            ehs, c = ehs.expand(n, -1, -1), c.expand(n, -1, -1, -1)
            d, m = bundle.controlnet(x.to(dev, wd), t.to(dev), encoder_hidden_states=ehs,
                                     controlnet_cond=c, return_dict=False)
            out = bundle.unet(x.to(dev, wd), t.to(dev), encoder_hidden_states=ehs,
                              down_block_additional_residuals=[r.to(wd) for r in d],
                              mid_block_additional_residual=m.to(wd), return_dict=False)[0]
        return out.float()
    return fn


def _region_mse(err: torch.Tensor, weights: dict) -> dict:
    """err (N,1,h,w) squared error averaged over channels; weights: region ->
    (1,1,h,w) soft weight. -> region -> (N,) weighted means (NaN if empty)."""
    out = {}
    for k, w in weights.items():
        den = float(w.sum())
        out[k] = ((err * w).flatten(1).sum(1) / den) if den > 1e-6 \
            else torch.full((err.shape[0],), float("nan"))
    return out


@torch.no_grad()
def eps_by_t(checkpoints: List[str], data_dir: str, output: str,
             labels: Optional[List[str]] = None,
             timesteps: Optional[List[int]] = None, n_samples: int = 200,
             mixed_precision: str = "no", pretrained_model: Optional[str] = None,
             guidance_scale: Optional[float] = None, cfg: Optional[Config] = None,
             use_ema: bool = True, allow_ema_mismatch: bool = False,
             split: str = "val"):
    """
    Teacher-forced noise-prediction error of each checkpoint, PER TIMESTEP,
    on the same frames with the same noise.

    The question it answers (2026-10-15): the compositional backend trains its
    anchor with min-SNR-gamma 5, which on SD's schedule gives the last
    denoising steps a quarter of the weight (t=10: 1/20) -- ControlNet has no
    such weighting. If that is why the method is over-sharp (1.4-1.5 vs 1.1)
    and loses KEPT, its error at small t is HIGHER than ControlNet's while at
    large t it is not. Training losses cannot show this (each backend reports
    its own weighted mean); this measures the unweighted error directly.

    Per frame: the target's VAE latent (posterior mean), ONE noise draw seeded
    by the frame's name (identical for every checkpoint, so the comparison is
    paired), noised to each t; every checkpoint predicts the noise once with
    its conditioning and once on its null branch. Reported per t and region
    (all / known / hole / actor cells of the target view):
      cond    E|eps_c - eps|^2              the training objective, unweighted
      guided  E|eps_u + g(eps_c - eps_u) - eps|^2   what the sampler uses
    and, with two or more checkpoints, the paired difference of each against
    the FIRST (mean, standard error, share of frames where it is worse).
    Val split by default; never tune on test.
    """
    cfg = cfg or Config()
    ts = [int(t) for t in (timesteps or EPS_T_DEFAULT)]
    labels = list(labels or [])
    while len(labels) < len(checkpoints):
        c = Path(checkpoints[len(labels)])
        labels.append(f"{c.parent.name}/{c.stem}")
    bundles = []
    for c in checkpoints:
        b = load_bundle(c, pretrained_model, mixed_precision, cfg,
                        guidance_scale_override=guidance_scale,
                        use_ema=use_ema, allow_ema_mismatch=allow_ema_mismatch)
        bundles.append(b)
    sched = bundles[0].noise_scheduler
    pred_type = getattr(sched.config, "prediction_type", "epsilon")
    lat_hw = (cfg.image_h // 8, cfg.image_w // 8)

    # per label -> per kind -> per region -> per t -> list of per-frame values
    acc = {lb: {kind: {r: {t: [] for t in ts} for r in EPS_REGIONS}
                for kind in ("cond", "guided")} for lb in labels}
    names = []
    failures = _FailureTracker("eps_by_t")
    for batch, i, parts in _val_iter(data_dir, cfg, n_samples, split):
        name = batch["sample_name"][i]
        try:
            move = _move_from_batch(batch, i, cfg)
            scene = scene_from_carla_batch(batch, i, cfg, parts)
            coarse, hole, inst, _sky, seg_t = render_provenance(scene, move)
            preds = [_eps_predictor(b, scene, coarse, hole, seg_t, move) for b in bundles]
        except Exception as e:
            failures.record(name, e)
            continue
        failures.succeeded()
        b0 = bundles[0]
        tgt = batch["tgt_rgb"][i][None].to(b0.device, b0.weight_dtype)
        lat = (b0.vae.encode(tgt).latent_dist.mean * b0.vae.config.scaling_factor).float()
        g = torch.Generator(device="cpu").manual_seed(zlib.crc32(str(name).encode()) & 0x7FFFFFFF)
        noise = torch.randn(lat.shape, generator=g).to(lat.device)
        tt = torch.tensor(ts, device=lat.device, dtype=torch.long)
        N = len(ts)
        x = sched.add_noise(lat.expand(N, -1, -1, -1), noise.expand(N, -1, -1, -1), tt)
        target = (noise.expand(N, -1, -1, -1) if pred_type == "epsilon"
                  else sched.get_velocity(lat.expand(N, -1, -1, -1),
                                          noise.expand(N, -1, -1, -1), tt))
        cell = lambda m: F.interpolate(torch.as_tensor(np.asarray(m), dtype=torch.float32)
                                       [None, None], size=lat_hw, mode="area").to(lat.device)
        h = cell(hole > 0)
        weights = {"all": torch.ones_like(h), "known": 1.0 - h, "hole": h,
                   "actor": cell(np.asarray(inst) > 0) * (1.0 - h)}
        for lb, b, fn in zip(labels, bundles, preds):
            gs = float(b.guidance_scale)
            e_c = fn(x, tt, False)
            e_u = fn(x, tt, True) if gs != 1.0 else e_c
            for kind, e in (("cond", e_c), ("guided", e_u + gs * (e_c - e_u))):
                err = (e - target.float()).pow(2).mean(1, keepdim=True)
                for r, v in _region_mse(err, weights).items():
                    for k, t in enumerate(ts):
                        acc[lb][kind][r][t].append(float(v[k]))
        names.append(name)
        if len(names) % 25 == 0:
            log.info(f"  eps_by_t: {len(names)} frames ...")
    if not names:
        failures.raise_summary()

    def mean_(v):
        v = [x for x in v if x == x]
        return float(np.mean(v)) if v else float("nan")

    summary = {lb: {kind: {r: {str(t): mean_(acc[lb][kind][r][t]) for t in ts}
                           for r in EPS_REGIONS} for kind in acc[lb]} for lb in labels}
    paired = {}
    ref = labels[0]
    for lb in labels[1:]:
        paired[lb] = {}
        for kind in ("cond", "guided"):
            paired[lb][kind] = {}
            for r in EPS_REGIONS:
                row = {}
                for t in ts:
                    a = np.asarray(acc[ref][kind][r][t], np.float64)
                    b_ = np.asarray(acc[lb][kind][r][t], np.float64)
                    ok = np.isfinite(a) & np.isfinite(b_)
                    d = b_[ok] - a[ok]
                    row[str(t)] = {
                        "diff": float(d.mean()) if d.size else float("nan"),
                        "se": float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan"),
                        "worse_frac": float((d > 0).mean()) if d.size else float("nan"),
                        "rel": float(d.mean() / max(a[ok].mean(), 1e-12)) if d.size else float("nan"),
                        "n": int(d.size)}
                paired[lb][kind][r] = row

    log.info("")
    log.info("=" * 96)
    log.info(f"TEACHER-FORCED NOISE-PREDICTION ERROR BY TIMESTEP  (n={len(names)} {split} frames, "
             f"same noise for every checkpoint)")
    log.info("=" * 96)
    for kind in ("cond", "guided"):
        for r in ("all", "known", "actor"):
            log.info(f"[{kind} | {r} cells]  " + "".join(f"{'t=' + str(t):>10}" for t in ts))
            for lb in labels:
                log.info(f"  {lb[:34]:<34}" + "".join(f"{summary[lb][kind][r][str(t)]:>10.4f}"
                                                     for t in ts))
            for lb in labels[1:]:
                row = paired[lb][kind][r]
                log.info(f"  {('minus ' + ref)[:34]:<34}"
                         + "".join(f"{100 * row[str(t)]['rel']:>+9.1f}%" for t in ts)
                         + f"   ({lb})")
    log.info("-" * 96)
    log.info("Read: + = worse than the first checkpoint. min-SNR's signature is a "
             "method penalty concentrated at t <= 100 that shrinks to ~0 by t >= 300.")
    log.info("=" * 96)

    out = {"checkpoints": checkpoints, "labels": labels, "split": split,
           "timesteps": ts, "n_frames": len(names), "frames": names,
           "backends": [b.backend for b in bundles],
           "epochs": [b.epoch for b in bundles], "ema": [b.ema_status for b in bundles],
           "guidance": [float(b.guidance_scale) for b in bundles],
           **_run_stamp(), "summary": summary, "paired_vs_first": paired,
           "per_frame": acc}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(out, f)
    log.info(f"Wrote {output}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  COMPARE -- paired head-to-head between two backends
# ─────────────────────────────────────────────────────────────────────────────
# Both backends score the SAME validation samples, in the same order, with the
# same code. That makes every comparison PAIRED, which is a much sharper
# instrument than comparing two means and is free -- the data is already on
# disk. Job 63636572's summary reported compositional at P-LIFT 0.0880 vs
# ControlNet 0.0690 and left "is +28% real?" to the reader; with 500 matched
# pairs that question has an answer, and it costs seconds on a login node
# rather than another GPU allocation.
#
# Reported per metric: the paired mean difference, a bootstrap 95% CI, and the
# WIN RATE (what fraction of individual samples the first backend wins). The
# win rate matters independently: a mean shifted by a handful of outliers and a
# consistent per-sample advantage look identical in a summary table and are
# very different claims.
#
# Also fits each backend's lift against camera-delta magnitude. That trend is
# the most interesting thing in the run -- compositional's perceptual lift rose
# 0.082 -> 0.089 -> 0.092 across delta terciles while ControlNet's sat flat --
# and "our advantage grows with viewpoint change" is a far stronger statement
# than "our average is higher", so it deserves a slope with error bars rather
# than three tercile means eyeballed in a log.
_LIFT_SPECS = [
    # (name, how to compute it per row, higher-is-better already)
    ("psnr_all",      lambda r: r.get("psnr_all")),
    ("psnr_disocc",   lambda r: r.get("psnr_disocc")),
    ("D-LIFT",        lambda r: _sub(r.get("psnr_disocc"), r.get("coarse_psnr_disocc"))),
    ("P-LIFT",        lambda r: _sub(r.get("coarse_lpips_disocc"), r.get("lpips_disocc"))),
    ("KEPT",          lambda r: _sub(r.get("psnr_known"), r.get("coarse_psnr_known"))),
    # calibrated-LPIPS twins; skipped (no rows) unless both runs had `lpips`
    ("P-LIFT_cal",    lambda r: _sub(r.get("coarse_lpcal_disocc"), r.get("lpcal_disocc"))),
    ("KEPT_cal",      lambda r: _sub(r.get("coarse_lpcal_known"), r.get("lpcal_known"))),
    # 2026-10-19: P-LIFT split by WHY the pixel is a hole -- beyond the source
    # frame (extrapolation) vs hidden inside it (disocclusion proper), where
    # the actor tokens should matter most. Rows written before 2026-09-25 lack
    # the fields and these are skipped, like the _cal twins. Appended last so
    # every earlier metric keeps its place in the table and the JSON.
    ("P-LIFT_out",    lambda r: _sub(r.get("coarse_lpips_outside"), r.get("lpips_outside"))),
    ("P-LIFT_in",     lambda r: _sub(r.get("coarse_lpips_inside"), r.get("lpips_inside"))),
    # 2026-10-25: the disoccluded region's perceptual score on its own, not
    # against the coarse render -- the comparison that stays fair when the two
    # runs rendered different coarse views (the amodal front-end; see
    # _frontend_note). Negated so higher is better, like every row here.
    ("percep_disocc", lambda r: _neg(r.get("lpips_disocc"))),
]


def _sub(a, b):
    return (a - b) if (a is not None and b is not None) else None


def _neg(a):
    return -a if a is not None else None


def _frontend_note(da: dict, db: dict) -> Optional[str]:
    """When the two runs rendered DIFFERENT coarse views (one with the amodal
    front-end's completer, one without, or two completers), every *-LIFT /
    KEPT number and the per-actor *_lift ones measure each model against its
    OWN coarse render: a run whose render already draws a hidden person scores
    a smaller lift there even if its final image is better. Those differences
    are then 'who added more to their own input', not 'who is better'. The
    fair rows are the absolute ones: psnr_all, psnr_disocc, percep_disocc and
    the per-actor psnr_model / percep_model. None when the front-ends match
    (every result written before 2026-10-25 counts as no completer)."""
    ta, tb = da.get("amodal_completer_tag") or "", db.get("amodal_completer_tag") or ""
    ga, gb = _geometry_desc(da), _geometry_desc(db)
    if ta == tb and ga == gb:
        return None
    what = []
    if ta != tb:
        what.append(f"A renders with amodal completer {ta or 'none'}, B with {tb or 'none'}")
    if ga != gb:
        what.append(f"A lifts the photo from {ga}, B from {gb}")
    # Different geometry also gives different hole masks, so the *_disocc
    # rows cover different pixels on the two sides.
    fair = ("psnr_all and per-actor psnr_model / percep_model (psnr_disocc and "
            "percep_disocc cover different pixels on the two sides)" if ga != gb else
            "psnr_all, psnr_disocc, percep_disocc and per-actor psnr_model / percep_model")
    return (f"DIFFERENT FRONT-ENDS: {'; '.join(what)}. The *-LIFT, KEPT and per-actor "
            f"*_lift rows compare each model with its OWN coarse render, so their "
            f"differences are not 'A minus B'. Read {fair}.")


def _geometry_desc(d: dict) -> str:
    """How a result's source scene was lifted, from its header (eval_all)."""
    g = d.get("geometry")
    if not g:
        return "ground-truth geometry"
    h = g.get("camera_height_m")
    r, sc, e = g.get("depth_ruler_m"), g.get("depth_global_scale"), g.get("depth_edge_tau")
    xf = g.get("depth_crossfit")
    return (f"estimated geometry ({g.get('depth_model')}"
            + (f" fine-tuned, cross-fitted by town ({len(xf['folds'])} folds)" if xf else "")
            + f" + {g.get('seg_model')}"
            + (f", depth scaled to a {h} m camera" if h else "")
            + (f", people as {r} m rulers" if r else "")
            + (f", depth / {sc}" if sc else "")
            + (f", depth edges > {e} 1/m left out" if e else "") + ")")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _skew_flag(mean: float, median: float, d: float, win_rate: float) -> str:
    """
    Detects a mean that is not representative of the typical sample.

    For roughly symmetric paired differences the win rate should sit near
    Phi(d). When it does not, the mean is being carried by a minority with
    large gains while most samples go the other way -- and reporting only the
    mean then states something the data does not support.

    This is not hypothetical. Job 63636572's per-actor `heavily_occluded` row
    -- the row standing in for this project's crowded-scene claim -- came back
    with mean +0.0421 and d=+0.21 (which predicts a 58% win rate) but an
    OBSERVED win rate of 49%: compositional was worse on most occluded actors
    and much better on a few. Significant, positive, and not the claim anyone
    would have written from it.
    """
    notes = []
    if mean * median < 0:
        notes.append("MEDIAN FLIPS SIGN")
    if abs(win_rate - _norm_cdf(d)) > 0.05:
        notes.append("SKEWED")
    if mean > 0 and win_rate < 0.5:
        notes.append("wins<50% despite +mean")
    if mean < 0 and win_rate > 0.5:
        notes.append("wins>50% despite -mean")
    return ("  <-- " + ", ".join(notes)) if notes else ""


def _bootstrap_ci(diffs: List[float], n_boot: int = 5000, seed: int = 0):
    """Percentile bootstrap 95% CI on the paired mean difference."""
    if not diffs:
        return None, None, None
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _slope_ci(x: List[float], y: List[float], n_boot: int = 2000, seed: int = 0):
    """Bootstrap CI on the OLS slope of y on x."""
    if len(x) < 10:
        return None, None, None
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.RandomState(seed)
    sl = []
    for _ in range(n_boot):
        k = rng.randint(0, len(xa), len(xa))
        xb, yb = xa[k], ya[k]
        vx = xb.var()
        if vx > 1e-12:
            sl.append(float(((xb - xb.mean()) * (yb - yb.mean())).mean() / vx))
    if not sl:
        return None, None, None
    v = xa.var()
    base = float(((xa - xa.mean()) * (ya - ya.mean())).mean() / v) if v > 1e-12 else 0.0
    return base, float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))


# ── 2026-10-19: dependence- and multiplicity-aware versions ────────────────
# PER-ACTOR rows are not independent: the actors of one frame share its
# camera move, its coarse render and its noise draw, so an i.i.d. bootstrap
# over actors treats eight correlated actors as eight samples and its CI is
# too narrow. The cluster bootstrap resamples whole FRAMES (the unit that was
# actually sampled). And the paired strata table runs one test per stratum,
# so its verdicts are Holm-corrected within each metric.
# Fewest frames (clusters) a per-actor cluster CI is given a verdict on: the
# paired-strata n >= 30 rule. A percentile cluster bootstrap over a handful of
# frames is far too narrow -- null false-positive rate at nominal 5%: 1.00 at
# 1 frame, 0.50 at 2, 0.18 at 5, 0.09 at 10, 0.08 at 30 (review, 2026-10-19).
ACTOR_CLUSTER_MIN_FRAMES = 30


def _boot_mean_draws(diffs: List[float], groups: Optional[List] = None,
                     n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the mean difference. groups=None: i.i.d.
    over observations -- exactly the draws _bootstrap_ci makes for the same
    seed. Otherwise over clusters: unique groups resampled with replacement,
    statistic = sum of the drawn groups' diffs / their count."""
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.RandomState(seed)
    if groups is None:
        idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
        return arr[idx].mean(axis=1)
    codes: Dict = {}
    gi = np.asarray([codes.setdefault(g, len(codes)) for g in groups])  # first-seen order
    sums = np.bincount(gi, weights=arr, minlength=len(codes))
    cnts = np.bincount(gi, minlength=len(codes)).astype(np.float64)
    idx = rng.randint(0, len(codes), size=(n_boot, len(codes)))
    return sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)


def _cluster_bootstrap_ci(diffs: List[float], groups: List, n_boot: int = 5000,
                          seed: int = 0):
    """Percentile 95% CI on the mean difference, resampling whole clusters
    (here: frames). Same (mean, lo, hi) contract as _bootstrap_ci; with every
    group a singleton it IS _bootstrap_ci."""
    if not diffs:
        return None, None, None
    draws = _boot_mean_draws(diffs, groups, n_boot, seed)
    return (float(np.mean(diffs)), float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)))


def _boot_p(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'mean difference = 0':
    2 * min(P(mean* <= 0), P(mean* >= 0)), clipped to 1. With the same
    draws, p < 0.05 exactly when _boot_ci95's interval excludes zero (not
    always np.percentile's, which interpolates -- see there)."""
    d = np.asarray(draws)
    return float(min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))))


def _boot_ci95(draws: np.ndarray) -> Tuple[float, float]:
    """95% percentile interval at the OUTER order statistics, no
    interpolation: for n draws and k = floor((n-1)/40), the (k+1)-th smallest
    and (k+1)-th largest. lo > 0 iff #(draws <= 0) <= k iff that count is
    < n/40 iff _boot_p < 0.05 (and likewise for hi < 0), for every n. The
    paired-strata table prints this beside p (2026-10-19): np.percentile's
    linear interpolation could print a CI excluding 0 next to p = 0.050 and
    verdict 'tie' (1 dataset in ~2000 in review)."""
    srt = np.sort(np.asarray(draws, dtype=np.float64))
    k = ((len(srt) - 1) * 25) // 1000                  # floor((n-1)/40), exact
    return float(srt[k]), float(srt[len(srt) - 1 - k])


def _holm(pvals: List[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order. Controls the
    family-wise error rate with no independence assumption -- the strata
    overlap (a tercile and a turn bin share samples), so that matters."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * float(pvals[i])))
        adj[i] = run
    return adj


# ── 2026-10-27: seed-aware intervals for merged roots ─────────────────────
# Every image in one eval pass starts from the SAME noise latent:
# generate_view_full seeds a fresh generator with the pass's seed for each
# image. A seed is therefore one draw that shifts the whole table at once, and
# the image bootstrap -- which resamples images with that draw held fixed --
# cannot see it. On the Town05 test (seeds 0/1/2), psnr_all differences moved
# by up to 0.23 dB between seeds, against an image SE of 0.025. Per-actor rows
# moved by under 0.04. For a merged root (merge_seeds), compare re-reads each
# seed's own pass and widens the interval by the spread of the per-seed means.
def _seed_passes(results_root: Path, backend_a: str, backend_b: str,
                 da: dict, db: dict) -> Optional[dict]:
    """Each seed's own rows and actor records, for a compare on a merged root.
    None, with a warning saying why, when either side is a single seed, the two
    sides were merged from different seeds, or a pass is missing or is not the
    seed or epoch it should be. merge_seeds records each root as it was given,
    usually relative to the project directory. A root not found there is looked
    for beside the merged root (paper_results_v4/test_seeds3 ->
    paper_results_v4/test_seed1)."""
    ma = {int(m["seed"]): m["root"] for m in da.get("merged_from") or []}
    mb = {int(m["seed"]): m["root"] for m in db.get("merged_from") or []}
    if len(ma) < 2 and len(mb) < 2:
        log.warning("ONE SEED. Every image in a pass starts from the same noise latent, "
                    "so another seed shifts the whole table at once and no CI below "
                    "includes that. On the Town05 test, psnr_all differences moved by up "
                    "to 0.23 dB between seeds; per-actor rows by under 0.04. Merge >= 2 "
                    "seeds (merge_seeds) and compare the merged root for seed-aware "
                    "intervals.")
        return None
    if sorted(ma) != sorted(mb):
        log.warning(f"Seed-aware intervals skipped: A was merged from seeds {sorted(ma)}, "
                    f"B from {sorted(mb)}. Merge both over the same seeds.")
        return None

    def where(r, b):
        p = Path(r)
        for cand in (p, results_root.parent / p.name):
            if (cand / b / "provenance_eval.json").exists():
                return cand
        return None

    ctx = {"seeds": sorted(ma), "roots": {}, "rows_a": {}, "rows_b": {},
           "acts_a": {}, "acts_b": {}}
    for s in ctx["seeds"]:
        for lab, b, m, dm in (("a", backend_a, ma, da), ("b", backend_b, mb, db)):
            p = where(m[s], b)
            if p is None:
                log.warning(f"Seed-aware intervals skipped: seed {s}'s pass for {b} "
                            f"({m[s]}/{b}/provenance_eval.json) is not there or beside "
                            f"{results_root}.")
                return None
            d = json.loads((p / b / "provenance_eval.json").read_text())
            if int(d.get("seed", 0) or 0) != s or d.get("epoch") != dm.get("epoch"):
                log.warning(f"Seed-aware intervals skipped: {p}/{b} holds seed "
                            f"{d.get('seed', 0)} at epoch {d.get('epoch')}, but the merge "
                            f"used seed {s} at epoch {dm.get('epoch')} -- it was "
                            f"overwritten since.")
                return None
            ctx["roots"].setdefault(s, {})[lab] = str(p)
            ctx[f"rows_{lab}"][s] = {r["sample"]: r for r in d.get("rows", [])}
            fi = p / b / "identity_eval.json"
            if ctx[f"acts_{lab}"] is not None and fi.exists():
                di = json.loads(fi.read_text())
                ctx[f"acts_{lab}"][s] = {(r["sample"], r["instance_id"]): r
                                         for r in di.get("records", [])}
            else:
                ctx[f"acts_{lab}"] = None
    log.info(f"seed-aware intervals: re-read seeds {ctx['seeds']} from "
             + ", ".join(sorted({v for r in ctx["roots"].values() for v in r.values()})))
    return ctx


def _per_seed_means(fn, keys, rows_a: Dict[int, dict], rows_b: Dict[int, dict],
                    seeds: List[int]) -> List[Optional[float]]:
    """Each seed's own paired mean of fn(A) - fn(B) over `keys`."""
    out = []
    for s in seeds:
        ra_s, rb_s = rows_a[s], rows_b[s]
        d = []
        for k in keys:
            if k in ra_s and k in rb_s:
                va, vb = fn(ra_s[k]), fn(rb_s[k])
                if va is not None and vb is not None:
                    d.append(va - vb)
        out.append(float(np.mean(d)) if d else None)
    return out


def _seed_aware_ci(mean: float, image_draws: np.ndarray,
                   per_seed: List[Optional[float]]) -> Optional[dict]:
    """95% CI for a seed-averaged paired mean that counts the seed draw.
    var = var(image bootstrap draws) + SD(per-seed means)^2 / K, with a t
    quantile at the Welch-Satterthwaite df (the image part treated as known,
    the seed part on K-1 df). Slightly conservative: each image's own noise
    enters both terms. With K=3 the seed SD is itself rough, so a row whose
    seed share is large gets a wide interval -- that is the honest answer."""
    v = [float(x) for x in per_seed if x is not None]
    if len(v) < 2:
        return None
    k = len(v)
    a = float(np.var(image_draws))
    sd = float(np.std(v, ddof=1))
    b = sd * sd / k
    tot = a + b
    df = (tot * tot / (b * b / (k - 1))) if b > 0 else None
    if df is None:
        q = 1.959964
    else:
        from scipy import stats as _stats      # in the env: pipeline2_carla_v2 imports scipy
        q = float(_stats.t.ppf(0.975, df))
    lo, hi = mean - q * math.sqrt(tot), mean + q * math.sqrt(tot)
    sig = bool(lo > 0 or hi < 0)
    return {"per_seed": v, "seed_sd": sd, "image_se": math.sqrt(a),
            "seed_share": (b / tot) if tot > 0 else 0.0, "df": df, "ci95": [lo, hi],
            "significant": sig,
            "verdict": ("A wins" if mean > 0 else "B wins") if sig else "tie"}


def _seed_flag(sa: Optional[dict], verdict: str) -> str:
    """Table suffix where counting the seed draw changes a verdict."""
    return f"  <-- seed-aware: {sa['verdict']}" if sa and sa["verdict"] != verdict else ""


def _log_seed_aware(lines: List[Tuple[str, float, dict]], seeds: List[int]) -> None:
    W = 128
    ps_w = max(16, 9 * len(seeds))
    log.info("")
    log.info("=" * W)
    log.info(f"SEED-AWARE INTERVALS  (merged root: each of seeds {seeds} re-read from its own "
             f"pass; A minus B)")
    log.info("=" * W)
    log.info(f"{'row':<30}{'mean':>9}  {'per-seed means':<{ps_w}}{'seed SD':>8}{'image SE':>9}"
             f"{'seed share':>11}{'df':>7}{'seed-aware 95% CI':>23}{'verdict':>9}")
    log.info("-" * W)
    for label, m, sa in lines:
        ps = " ".join(f"{x:+.4f}" for x in sa["per_seed"])
        lo, hi = sa["ci95"]
        df = f"{sa['df']:.1f}" if sa["df"] is not None else "inf"
        log.info(f"{label:<30}{m:>+9.4f}  {ps:<{ps_w}}{sa['seed_sd']:>8.4f}"
                 f"{sa['image_se']:>9.4f}{100 * sa['seed_share']:>10.0f}%{df:>7}"
                 f"{f'[{lo:+.4f}, {hi:+.4f}]':>23}{sa['verdict']:>9}")
    log.info("-" * W)
    log.info("Every image in one pass starts from the SAME noise latent, so a seed moves the")
    log.info("  whole table at once and the image bootstrap in the tables above cannot see it.")
    log.info("  Here var(mean) = image SE^2 + seed SD^2 / K, with a t quantile at the")
    log.info("  Welch-Satterthwaite df. 'seed share' is the seed part of that variance. For a")
    log.info("  merged root, quote THESE intervals; a verdict they change is flagged")
    log.info("  '<-- seed-aware' above. The JSON holds every row under 'seed_aware'. The paired")
    log.info("  strata and the slope tests stay image-level only.")
    log.info("=" * W)


def actor_gallery(checkpoints: List[str], data_dir: str, identity_json: str,
                  output: str, labels: Optional[List[str]] = None, n: int = 30,
                  category: str = "person", which: str = "worst",
                  split: str = "val", num_inference_steps: int = 30,
                  mixed_precision: str = "no", pretrained_model: Optional[str] = None,
                  cfg: Optional[Config] = None, crop_px: int = 128,
                  use_ema: bool = True, allow_ema_mismatch: bool = False,
                  seed: int = 0,
                  actor_guidances: Optional[List[Optional[float]]] = None) -> dict:
    """
    LOOK AT THE ACTORS THE NUMBERS ARE ABOUT. Picks actors from an eval_all
    identity_eval.json -- by default the `n` people whose perceptual lift over
    the coarse render was WORST for that run -- re-renders their scenes with
    every checkpoint given (same split, same fixed seed and step count as
    eval_all, so these are the images that were scored), and writes a grid:
    one row per actor, columns real target | coarse render | one per checkpoint.

    Why it exists: provenance 64738175 put the compositional backend's people
    at P-LIFT -0.057 (heavily occluded -0.058) -- perceptually WORSE than the
    plain coarse render it was given -- while ControlNet was positive (+0.020).
    Over-sharpened texture is the guess; this is how to check it.
    `which`: worst | best | random (seeded). `category`: person | vehicle | all.
    `seed` / `actor_guidances` (2026-10-19): the eval_all seed the JSON was
    scored with, and one actor-guidance scale per checkpoint (None = off), so
    a column labelled <run>__ag5 shows what that run actually generated.
    """
    cfg = cfg or Config()
    recs = json.loads(Path(identity_json).read_text()).get("records", [])

    def lift(r):
        return _sub(r.get("actor_lpips_coarse"), r.get("actor_lpips_model"))
    pool = [r for r in recs if lift(r) is not None
            and (category == "all" or (r.get("category") == "person") == (category == "person"))]
    if which == "random":
        rng = np.random.default_rng(0)
        pool = [pool[i] for i in rng.permutation(len(pool))]
    else:
        pool.sort(key=lift, reverse=(which == "best"))
    picks = pool[:max(1, n)]
    if not picks:
        raise SystemExit(f"no {category} actors with a perceptual lift in {identity_json}")
    want = {}
    for r in picks:
        want.setdefault(r["sample"], []).append(r)

    ags = list(actor_guidances or [])
    if len(ags) > len(checkpoints):
        raise SystemExit(f"{len(ags)} --actor_guidances for {len(checkpoints)} checkpoints")
    ags += [None] * (len(checkpoints) - len(ags))
    bundles = [load_bundle(c, pretrained_model, mixed_precision, cfg, use_ema=use_ema,
                           allow_ema_mismatch=allow_ema_mismatch,
                           actor_guidance_override=ag)
               for c, ag in zip(checkpoints, ags)]
    labels = list(labels or []) + [Path(c).parent.name or Path(c).stem
                                   for c in checkpoints[len(labels or []):]]

    def tile(img, box):
        x, y, w, h = [int(v) for v in box]
        pad = int(0.25 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        c = img[y0:y1, x0:x1]
        k = crop_px / max(c.shape[0], c.shape[1], 1)
        c = cv2.resize(c, (max(1, int(c.shape[1] * k)), max(1, int(c.shape[0] * k))),
                       interpolation=cv2.INTER_NEAREST if k > 1 else cv2.INTER_AREA)
        out = np.full((crop_px, crop_px, 3), 24, np.uint8)
        oy, ox = (crop_px - c.shape[0]) // 2, (crop_px - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        return out

    def text(img, s_, y=12, scale=0.35):
        cv2.putText(img, s_, (3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, s_, (3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    rows, done = {}, set()
    for batch, i, parts in _val_iter(data_dir, cfg, 10 ** 9, split):
        name = batch["sample_name"][i]
        if name not in want:
            continue
        move = _move_from_batch(batch, i, cfg)
        assets = scene_from_carla_batch(batch, i, cfg, parts)
        coarse, hole, inst, _sky, seg_t = render_provenance(assets, move)
        tgt = _to_uint8(batch["tgt_rgb"][i])
        gens = [_generate_for_eval(b, assets, coarse, hole, seg_t, move,
                                   num_inference_steps, 0.0, 4.0, seed=seed)[0]
                for b in bundles]
        boxes = {r["instance_id"]: r["bbox_xywh"] for r in actor_records(assets, inst, move)}
        for r in want[name]:
            box = boxes.get(r["instance_id"])
            if box is None:
                continue
            tiles = [tile(tgt, box), tile(coarse, box)] + [tile(g, box) for g in gens]
            text(tiles[0], f"{name[-6:]}#{r['instance_id']}")
            text(tiles[0], f"lift {lift(r):+.3f}", y=crop_px - 5)
            vis = r.get("src_visibility")
            text(tiles[1], f"tgt vis {r.get('tgt_visibility', 0):.2f}", y=crop_px - 17)
            if vis is not None:
                text(tiles[1], f"src vis {vis:.2f}", y=crop_px - 5)
            rows[(name, r["instance_id"])] = np.concatenate(tiles, axis=1)
        done.add(name)
        if done >= set(want):
            break
    if not rows:
        raise SystemExit("none of the picked actors could be re-rendered "
                         "(different data_dir/split from the eval that wrote the JSON?)")
    missing = len(picks) - len(rows)
    if missing:
        log.warning(f"{missing} picked actor(s) not found when re-rendering -- skipped")
    head = np.full((18, crop_px * (2 + len(bundles)), 3), 255, np.uint8)
    for j, lab in enumerate(["real target", "coarse render"] + labels):
        cv2.putText(head, lab[:22], (j * crop_px + 3, 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 0, 0), 1, cv2.LINE_AA)
    ordered = [rows[(r["sample"], r["instance_id"])] for r in picks
               if (r["sample"], r["instance_id"]) in rows]
    grid = np.concatenate([head] + ordered, axis=0)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output, grid[:, :, ::-1])
    log.info(f"Wrote {output}: {len(ordered)} {category} actors ({which} by "
             f"{Path(identity_json).parent.name}'s perceptual lift), columns: "
             f"real | coarse | {' | '.join(labels)}")
    return {"output": output, "n": len(ordered),
            "picks": [{"sample": r["sample"], "instance_id": r["instance_id"],
                       "lift": lift(r)} for r in picks
                      if (r["sample"], r["instance_id"]) in rows]}


# ─────────────────────────────────────────────────────────────────────────────
#  BACKEND NAMES AND THE COMPARISON PLAN (pipeline2_provenance.sbatch)
# ─────────────────────────────────────────────────────────────────────────────
# A backend name is the checkpoint dir pipeline2_compositional.sbatch wrote,
# minus "checkpoints_comp_v4": compositional, compositional_<tag> (RUN_TAG),
# compositional_abl_<ablation> and compositional_abl_<ablation>_<tag> (an
# ablation on a recipe variant, e.g. no_actor_tokens on the cap backbone).
# The job script asks this code, so the names it accepts and the pairs it
# compares are the ones the selftest checks.
#
# ACTOR-GUIDANCE ALIASES (2026-10-19): <name>__ag<value> is compositional run
# <name> -- the same checkpoint dir -- sampled with --actor_guidance <value>,
# into its own results dir, so `compare` pairs the inference lever against the
# very run it is applied to. Names are [A-Za-z0-9_], so 'p' is the decimal
# point: __ag5, __ag4p5. Refused for controlnet (no actor stream) and for an
# alias of an alias. pipeline2_provenance.sbatch parses it with the same
# pattern, after plan_compares has validated every name. Refused too for a
# compositional_abl_no_actor_tokens* run (2026-10-19): it has no actor stream
# either, so the alias would be a full eval_all identical to its base, labelled
# with a lever that never ran (the loader would record it as None anyway).
KNOWN_ABLATIONS = ("no_actor_tokens", "no_layout", "no_depth_rank", "source_labels")
_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_AG_ALIAS = re.compile(r"^(.+)__ag([0-9]+(?:p[0-9]+)?)$")


def split_backend_alias(name: str) -> Tuple[str, Optional[float]]:
    """(base backend name, actor guidance or None). A name that is not a
    well-formed alias comes back unchanged with None."""
    m = _AG_ALIAS.match(name)
    if not m:
        return name, None
    return m.group(1), float(m.group(2).replace("p", "."))


def _actor_guidance_arg(s: str) -> Optional[float]:
    """argparse type for actor-guidance values: a number >= 0 ('4.5', or
    '4p5' as in a backend alias), or none/off for the two-branch sampler, so
    a sweep grid can keep the baseline beside the lever."""
    t = str(s).strip().lower()
    if t in ("none", "off", "null"):
        return None
    try:
        v = float(t.replace("p", "."))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an actor-guidance value: {s!r}")
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"actor guidance must be finite and >= 0: {s!r}")
    return v


def backend_name_ok(name: str) -> bool:
    if "__ag" in name:
        base, ag = split_backend_alias(name)
        # malformed (__ag4p, __agx), an alias of an alias, not compositional,
        # or the no-actor-token ablation (nothing for the lever to guide)
        if ag is None or "__ag" in base or not base.startswith("compositional") \
                or base.startswith("compositional_abl_no_actor_tokens"):
            return False
        return backend_name_ok(base)
    if name in ("compositional", "controlnet"):
        return True
    # controlnet_<run tag> -> checkpoints_cn_v4_<run tag>/ (2026-10-25: the
    # baseline trained on the amodal front-end, controlnet_alift).
    if name.startswith("controlnet_"):
        return set(name) <= _NAME_CHARS and len(name) > len("controlnet_")
    if not name.startswith("compositional_") or not set(name) <= _NAME_CHARS \
            or len(name) == len("compositional_"):
        return False
    if name.startswith("compositional_abl_"):
        rest = name[len("compositional_abl_"):]
        return any(rest == a or (rest.startswith(a + "_") and len(rest) > len(a) + 1)
                   for a in KNOWN_ABLATIONS)
    return True


def h2h_filename(a: str, b: str) -> str:
    """Output name of `compare a b` (a minus b). The plain-method names are the
    ones every earlier job wrote, so their archives stay comparable."""
    if a == "compositional":
        return "head_to_head.json" if b == "controlnet" else f"head_to_head_{b}.json"
    return f"head_to_head_{a}_vs_{b}.json"


def compare_plan(method: str, backends: List[str]) -> List[Tuple[str, str, str]]:
    """The paired comparisons a provenance job runs, as (a, b, filename), a
    minus b: the method against ControlNet, then every other compositional
    backend of the job against the method (what that run changes) and against
    ControlNet (what it still has to close). `method` is the reference run --
    plain `compositional` by default, `compositional_cap` once the larger
    backbone is the recipe, so a cap-recipe ablation is paired with the run it
    ablates rather than with the small model. A controlnet_<tag> backend gets
    the same two rows: the method minus it (with METHOD on the same front-end,
    the fair comparison) and it minus plain ControlNet (what the tag does to
    the baseline)."""
    bad = [b for b in [method] + list(backends) if not backend_name_ok(b)]
    if bad:
        raise SystemExit(f"bad backend name(s) {bad}: expected compositional, controlnet, "
                         f"controlnet_<run tag>, compositional_<run tag>, or "
                         f"compositional_abl_<ablation>[_<run tag>] "
                         f"with <ablation> in {list(KNOWN_ABLATIONS)}; any compositional "
                         f"name may carry an actor-guidance alias __ag<value> "
                         f"('p' = decimal point: __ag5, __ag4p5), controlnet* and "
                         f"compositional_abl_no_actor_tokens* may not (no actor stream)")
    if method == "controlnet" or method.startswith("controlnet_"):
        raise SystemExit(f"METHOD must be a compositional backend, not {method}")
    plan = [(method, "controlnet", h2h_filename(method, "controlnet"))]
    seen = {method}
    for b in backends:
        if b == "controlnet" or b in seen:
            continue
        seen.add(b)
        plan.append((method, b, h2h_filename(method, b)))
        plan.append((b, "controlnet", h2h_filename(b, "controlnet")))
    return plan


def compare(results_root: str, backend_a: str = "compositional",
            backend_b: str = "controlnet", output: Optional[str] = None,
            results_root_b: Optional[str] = None):
    """Paired head-to-head, `backend_a` minus `backend_b`. On a merged root
    (merge_seeds), the headline and per-actor rows also get a seed-aware
    interval from each seed's own pass (_seed_passes, _seed_aware_ci).
    results_root_b (2026-10-30): B's results come from this root instead --
    the SAME model under estimated vs ground-truth geometry, say, which the
    two roots keep apart."""
    root = Path(results_root)
    root_b = Path(results_root_b) if results_root_b else root

    def load(b, root=root):
        f = root / b / "provenance_eval.json"
        if not f.exists():
            raise SystemExit(f"Missing {f} -- run the eval for '{b}' first.")
        d = json.loads(f.read_text())
        return d, {r["sample"]: r for r in d.get("rows", [])}

    da, ra = load(backend_a)
    db, rb = load(backend_b, root_b)
    shared = sorted(set(ra) & set(rb))
    if not shared:
        raise SystemExit("No overlapping sample names -- the two runs did not "
                         "score the same split, so nothing here is paired.")
    log.info("")
    log.info("=" * 88)
    log.info(f"PAIRED HEAD-TO-HEAD: {backend_a} (ep {da.get('epoch')}) "
             f"MINUS {backend_b} (ep {db.get('epoch')})")
    if root_b != root:
        log.info(f"A from {root}, B from {root_b}")
    log.info(f"{len(shared)} matched samples "
             f"({len(ra)} / {len(rb)} scored; unmatched dropped)")
    ema_a, ema_b = da.get("ema", "unrecorded"), db.get("ema", "unrecorded")
    log.info(f"weights: A ema={ema_a} | B ema={ema_b}")
    job_a, job_b = da.get("slurm_job_id"), db.get("slurm_job_id")
    log.info(f"produced by: A job={job_a or '?'} ({da.get('written_at', '?')}) "
             f"| B job={job_b or '?'} ({db.get('written_at', '?')})")
    frontend_note = _frontend_note(da, db)
    if frontend_note:
        log.warning(frontend_note)
    if job_a and job_b and job_a != job_b:
        log.warning(
            f"THESE RESULTS COME FROM DIFFERENT JOBS (A={job_a}, B={job_b}). "
            f"That is fine if both were produced by the same code against the "
            f"same split -- and badly wrong otherwise. Job 63752033's ControlNet "
            f"eval failed, leaving the PREVIOUS job's JSONs in place, and this "
            f"table was built from them without a word. Check before quoting.")
    elif not (job_a and job_b):
        log.warning("At least one result file predates run stamping, so staleness "
                    "cannot be checked. Re-run both sides to get a clean pairing.")
    # An external model's images (eval_all --external_dir, 2026-10-27) have no
    # EMA status to match, and only pair with runs scored on the same band.
    ext = [lab for lab, d_ in (("A", da), ("B", db)) if d_.get("external")]
    if ext:
        log.info(f"external images on side {'/'.join(ext)}: "
                 + " | ".join(f"{lab}={d_.get('checkpoint')}" for lab, d_ in
                              (("A", da), ("B", db)) if d_.get("external")))
    if (da.get("band"), da.get("subset")) != (db.get("band"), db.get("subset")):
        log.warning(f"A and B were scored on DIFFERENT bands or subsets (A band "
                    f"{da.get('band')} subset {da.get('subset')}, B band {db.get('band')} "
                    f"subset {db.get('subset')}). The pairing below is not like for like.")
    # Comparing an EMA model against a raw one is not an ablation of the
    # method, it is an ablation of EMA -- and it would read as a method result.
    if not ext and ("applied" in str(ema_a)) != ("applied" in str(ema_b)):
        log.warning("THE TWO BACKENDS USED DIFFERENT WEIGHT SETS (one EMA, one "
                    "raw). Every difference below is confounded by that. Re-run "
                    "the odd one out before quoting any of this.")
    # HOW EACH SIDE WAS SAMPLED (2026-10-19). An actor-guidance alias differs
    # from its base run in exactly one setting, and a seed-averaged root
    # (merge_seeds) has less sampling noise than a single-seed one; both have
    # to be visible next to the numbers. Pre-2026-10-19 JSONs: seed 0, off.
    sampling = {}
    for lab, d_ in (("a", da), ("b", db)):
        sampling[lab] = {"guidance_scale": d_.get("guidance_scale"),
                         "actor_guidance": d_.get("actor_guidance"),
                         "known_blend": d_.get("known_blend"),
                         "seeds": d_.get("seeds") or [d_.get("seed", 0)]}
    log.info("sampling: " + " | ".join(
        f"{lab.upper()} guidance={sm['guidance_scale']} actor_guidance="
        f"{sm['actor_guidance']} seeds={sm['seeds']}" for lab, sm in sampling.items()))
    if sorted(sampling["a"]["seeds"]) != sorted(sampling["b"]["seeds"]):
        log.warning("A and B were sampled under DIFFERENT SEED SETS. The paired "
                    "difference is still unbiased, but its noise is not what either "
                    "side's own table suggests. Average both over the same seeds.")
    # An alias and its base run (or two aliases of one run) must be the SAME
    # checkpoint: the sbatch snapshots `latest` once per backend, and a
    # training job writing meanwhile could hand them different epochs.
    if split_backend_alias(backend_a)[0] == split_backend_alias(backend_b)[0] \
            and da.get("epoch") != db.get("epoch"):
        log.warning(f"{backend_a} and {backend_b} are the same run sampled two ways, "
                    f"but were evaluated at DIFFERENT EPOCHS ({da.get('epoch')} vs "
                    f"{db.get('epoch')}). The difference below is not the lever's alone.")
    seed_ctx = _seed_passes(root, backend_a, backend_b, da, db)
    seed_lines = []                       # (label, mean, seed-aware dict) for the log
    log.info("=" * 88)
    log.info(f"{'metric':<12}{'mean diff':>11}{'95% CI':>21}{'win rate':>9}"
             f"{'d':>8}{'median':>10}{'verdict':>10}")
    log.info("-" * 88)

    out = {"backend_a": backend_a, "backend_b": backend_b,
           "epoch_a": da.get("epoch"), "epoch_b": db.get("epoch"),
           "n_paired": len(shared), "metrics": {}, "delta_trend": {}}
    out["sampling"] = sampling
    out["frontends"] = {"a": da.get("amodal_completer_tag") or "",
                        "b": db.get("amodal_completer_tag") or ""}
    if da.get("geometry") or db.get("geometry"):
        out["geometry"] = {"a": da.get("geometry"), "b": db.get("geometry")}
    if frontend_note:
        out["frontend_note"] = frontend_note

    for name, fn in _LIFT_SPECS:
        diffs, wins, base_b = [], 0, []
        for k in shared:
            va, vb = fn(ra[k]), fn(rb[k])
            if va is None or vb is None:
                continue
            diffs.append(va - vb)
            base_b.append(abs(vb))
            wins += (va > vb)
        if not diffs:
            continue
        m, lo, hi = _bootstrap_ci(diffs)
        wr = wins / len(diffs)
        arr = np.asarray(diffs, float)
        sd = float(arr.std(ddof=1))
        # PAIRED COHEN'S d. At n=500 a 95% CI excludes zero for effects far too
        # small to matter, so "significant" alone is close to uninformative
        # here -- d is what says whether anyone should care. Rough reference:
        # 0.2 small, 0.5 medium, 0.8 large. Note d and the win rate are two
        # views of the same thing for roughly symmetric differences
        # (win rate ~ Phi(d)), so when they disagree the differences are skewed
        # and the MEDIAN below is the honest summary.
        d = (m / sd) if sd > 1e-12 else 0.0
        med = float(np.median(arr))
        # Relative to what B achieved, so a lift on an unfamiliar scale (this
        # project's VGG distance is not calibrated LPIPS) stays interpretable.
        rel = (m / (np.mean(base_b) + 1e-12)) if base_b else 0.0
        sig = (lo is not None and (lo > 0 or hi < 0))
        verdict = ("A wins" if m > 0 else "B wins") if sig else "tie"
        sa = None
        if seed_ctx:
            sa = _seed_aware_ci(m, _boot_mean_draws(diffs),
                                _per_seed_means(fn, shared, seed_ctx["rows_a"],
                                                seed_ctx["rows_b"], seed_ctx["seeds"]))
        log.info(f"{name:<12}{m:>+11.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>21}"
                 f"{100*wr:>8.1f}%{d:>+8.2f}{med:>+10.4f}{verdict:>10}"
                 + _skew_flag(m, med, d, wr) + _seed_flag(sa, verdict))
        out["metrics"][name] = {"mean_diff": m, "ci95": [lo, hi],
                                "win_rate": wr, "cohens_d": d,
                                "median_diff": med, "relative_to_b": rel,
                                "sd_of_diffs": sd, "n": len(diffs),
                                "significant": bool(sig)}
        if sa:
            out["metrics"][name]["seed_aware"] = sa
            seed_lines.append((name, m, sa))

    log.info("-" * 88)
    # MDE: the smallest paired difference this n could have resolved. Without
    # it, a "tie" is ambiguous between "no effect" and "not enough samples",
    # and n stays a habit rather than a decision. It also says how far n could
    # be CUT for iteration: the compositional-vs-ControlNet P-LIFT gap is
    # ~0.02, so a run only needs enough samples to resolve that.
    mde_lines = []
    out["mde"] = {}
    for name, spec in out["metrics"].items():
        sd, nn = spec.get("sd_of_diffs"), spec.get("n", 0)
        if sd and nn:
            mde = 1.96 * sd / math.sqrt(nn)
            # 80% power at alpha 0.05 (2.8 = 1.96 + 0.84, 2026-10-19): an
            # effect exactly at the MDE above is detected only HALF the time,
            # so n is planned against this one.
            mde80 = 2.8 * sd / math.sqrt(nn)
            n_for_half = int(math.ceil((1.96 * sd / (abs(spec["mean_diff"]) / 2)) ** 2)) \
                if spec["mean_diff"] else None
            mde_lines.append((name, mde, mde80, spec["mean_diff"], n_for_half))
            out["mde"][name] = {"mde95": mde, "mde80": mde80, "n": nn}
    if mde_lines:
        log.info("")
        log.info(f"{'metric':<12}{'MDE at this n':>15}{'MDE80':>9}{'observed':>11}"
                 f"{'n to halve the CI':>20}")
        for name, mde, mde80, obs, nh in mde_lines:
            log.info(f"{name:<12}{mde:>15.4f}{mde80:>9.4f}{obs:>+11.4f}"
                     + (f"{nh:>20}" if nh else f"{'--':>20}"))
        log.info("MDE = smallest paired difference resolvable at 95% with this n.")
        log.info("MDE80 = the difference this n detects with 80% power (2.8 SD/sqrt(n)).")
        log.info("  Plan n against MDE80: an effect AT the MDE is a coin flip.")
        log.info("  A 'tie' on a metric whose MDE exceeds any plausible effect is")
        log.info("  an underpowered test, not a null result. Conversely, where the")
        log.info("  observed effect is several times the MDE, n can be cut for")
        log.info("  iteration and spent on more settings instead.")
    log.info("")
    log.info("Paired: the same sample scored by both, so per-sample noise cancels.")
    log.info("")
    log.info("READ d BEFORE 'verdict'. With 500 matched pairs a 95% CI excludes zero at")
    log.info("  effect sizes far too small to matter, so 'A wins' means detectable, NOT")
    log.info("  important. d is the standardised effect (0.2 small / 0.5 medium / 0.8")
    log.info("  large). A significant metric with d ~ 0.15 and a win rate near 50% is a")
    log.info("  real but marginal difference carried by a minority of samples -- say so")
    log.info("  in the paper rather than quoting the mean alone.")
    log.info("WIN RATE and d should roughly agree (win rate ~ Phi(d)). Where they do not,")
    log.info("  the per-sample differences are skewed and MEDIAN is the honest summary.")
    log.info("=" * 88)

    # ── PAIRED STRATA (2026-10-19) ───────────────────────────────────────
    # The provenance table's own strata (delta terciles of the SHARED rows,
    # move types, fixed |turn| bins -- _provenance_strata), as paired tests.
    # Reading "A wins at large turns" off two tables' stratum means is how a
    # +0.13 dB overall lead gets over-read. Each stratum is tested, and the
    # verdicts are Holm-corrected within each metric: the strata are one
    # family of looks at the same samples. Below n=30 a stratum is printed but
    # not tested -- its bootstrap CI is unreliable and it would only dilute
    # the family.
    spec_fn = dict(_LIFT_SPECS)
    out["strata"] = {}
    try:
        strata_keys = {sname: [r["sample"] for r in sub] for sname, sub in
                       _provenance_strata([ra[k] for k in shared]).items()}
    except KeyError:                      # rows without delta_mag: very old JSONs
        strata_keys = {}
    if strata_keys:
        log.info("")
        log.info("=" * 88)
        log.info("PAIRED STRATA  (the provenance table's strata, A minus B; "
                 "verdicts Holm-corrected per metric)")
        log.info("=" * 88)
        log.info(f"{'metric':<12}{'stratum':<14}{'n':>5}{'mean diff':>11}{'95% CI':>21}"
                 f"{'d':>7}{'p':>7}{'p Holm':>8}{'verdict':>9}")
        log.info("-" * 88)
        for name in ("psnr_all", "D-LIFT", "P-LIFT", "P-LIFT_out", "KEPT"):
            fn = spec_fn[name]
            cells = {}
            for sname, ks in strata_keys.items():
                diffs = [fn(ra[k]) - fn(rb[k]) for k in ks
                         if fn(ra[k]) is not None and fn(rb[k]) is not None]
                if not diffs:
                    continue
                c = {"n": len(diffs), "mean_diff": float(np.mean(diffs)),
                     "interpretable": len(diffs) >= 30, "ci95": [None, None],
                     "cohens_d": None, "p_boot": None, "p_holm": None,
                     "significant": False, "verdict": "not interpretable"}
                if c["interpretable"]:
                    draws = _boot_mean_draws(diffs)
                    sd = float(np.std(diffs, ddof=1))
                    c.update(ci95=list(_boot_ci95(draws)),     # agrees with p_boot
                             cohens_d=(c["mean_diff"] / sd) if sd > 1e-12 else 0.0,
                             p_boot=_boot_p(draws))
                cells[sname] = c
            if not cells:
                continue
            family = [sn for sn, c in cells.items() if c["interpretable"]]
            for sn, ph in zip(family, _holm([cells[sn]["p_boot"] for sn in family])):
                c = cells[sn]
                c["p_holm"], c["significant"] = ph, bool(ph < 0.05)
                c["verdict"] = (("A wins" if c["mean_diff"] > 0 else "B wins")
                                if c["significant"] else "tie")
            for sn, c in cells.items():
                if c["interpretable"]:
                    lo, hi = c["ci95"]
                    log.info(f"{name:<12}{sn:<14}{c['n']:>5}{c['mean_diff']:>+11.4f}"
                             f"{f'[{lo:+.4f}, {hi:+.4f}]':>21}{c['cohens_d']:>+7.2f}"
                             f"{c['p_boot']:>7.3f}{c['p_holm']:>8.3f}{c['verdict']:>9}")
                else:
                    log.info(f"{name:<12}{sn:<14}{c['n']:>5}{c['mean_diff']:>+11.4f}"
                             f"{'--':>21}{'--':>7}{'--':>7}{'--':>8}{'--':>9}"
                             f"   <-- n<30, not interpretable")
            out["strata"][name] = cells
            log.info("-" * 88)
        log.info("Holm-adjusted within each metric; p is the two-sided bootstrap p from the")
        log.info("  same draws as the CI (outer order statistics, so CI excludes 0 iff")
        log.info("  p < 0.05). One stratum winning while the rest tie is a")
        log.info("  hypothesis for the next PRE-DECLARED run, not a finding of this one.")
        log.info("=" * 88)

    # ── does the advantage grow with camera delta? ───────────────────────
    log.info("")
    log.info("=" * 88)
    log.info("LIFT vs CAMERA DELTA  (OLS slope per 10 deg, bootstrap 95% CI)")
    log.info("=" * 88)
    log.info(f"{'metric':<14}{'backend':<16}{'slope/10deg':>14}{'95% CI':>24}")
    log.info("-" * 88)
    out["diff_slope"] = {}
    for name, fn in _LIFT_SPECS:
        for label, rows in ((backend_a, ra), (backend_b, rb)):
            xs, ys = [], []
            for k in shared:
                v = fn(rows[k])
                if v is not None:
                    xs.append(rows[k].get("delta_mag", 0.0))
                    ys.append(v)
            sl, lo, hi = _slope_ci(xs, ys)
            if sl is None:
                continue
            slope_sig = (10 * lo > 0) or (10 * hi < 0)
            log.info(f"{name:<14}{label:<16}{10*sl:>+14.4f}"
                     + f"{f'[{10*lo:+.4f}, {10*hi:+.4f}]':>24}"
                     + ("   SIGNIFICANT" if slope_sig else "   n.s."))
            out["delta_trend"].setdefault(name, {})[label] = {
                "slope_per_10deg": 10 * sl, "ci95": [10 * lo, 10 * hi],
                "significant": bool((10 * lo > 0) or (10 * hi < 0))}
        # THE DIFFERENCE'S OWN SLOPE (2026-10-19): the paired A - B per sample
        # regressed on delta. "A's slope is significant and B's is not" does
        # NOT show the advantage grows; only this row can. On a common sample
        # set its OLS slope is exactly slope_A - slope_B, with a CI that keeps
        # the pairing.
        xs, ys = [], []
        for k in shared:
            va, vb = fn(ra[k]), fn(rb[k])
            if va is not None and vb is not None:
                xs.append(ra[k].get("delta_mag", 0.0))
                ys.append(va - vb)
        sl, lo, hi = _slope_ci(xs, ys)
        if sl is not None:
            dsig = (10 * lo > 0) or (10 * hi < 0)
            log.info(f"{name:<14}{'difference':<16}{10*sl:>+14.4f}"
                     + f"{f'[{10*lo:+.4f}, {10*hi:+.4f}]':>24}"
                     + ("   SIGNIFICANT" if dsig else "   n.s."))
            out["diff_slope"][name] = {"slope_per_10deg": 10 * sl,
                                       "ci95": [10 * lo, 10 * hi],
                                       "significant": bool(dsig), "n": len(xs)}
        if name in out["delta_trend"] or name in out["diff_slope"]:
            log.info("-" * 88)                # not after metrics with no rows
    log.info("ONLY quote a slope marked SIGNIFICANT. Tercile means are not a trend:")
    log.info("  job 63636572's P-LIFT terciles read 0.082 / 0.089 / 0.092 and looked like")
    log.info("  a clean rise, but the fitted slope is +0.0072/10deg with a CI that")
    log.info("  includes zero. Three ordered numbers will look like a trend roughly one")
    log.info("  time in six by chance alone. This test exists to stop that.")
    log.info("A SIGNIFICANT positive slope means the advantage genuinely GROWS with")
    log.info("  camera delta -- the differentiation claim, since reconstruction methods")
    log.info("  degrade off-trajectory. Quote the slope and its CI, never the terciles.")
    log.info("The claim 'A's ADVANTAGE grows with delta' is the 'difference' row (A - B")
    log.info("  per sample, regressed on delta). One backend's slope significant and the")
    log.info("  other's not is NOT evidence for it; the difference row must be SIGNIFICANT.")
    log.info("=" * 88)

    # ── PER-ACTOR, PAIRED BY (sample, instance_id) ───────────────────────
    # This is where the crowded-scene claim lives and it had no test at all:
    # `compare` only read provenance_eval.json, while the biggest margins in
    # job 63636572 were per-ACTOR (+50% overall perceptual lift, +35% on people,
    # +49% on occluded actors) and were being eyeballed off a log. Actors are
    # matched across backends by (sample, instance_id), so the same pairing that
    # makes the whole-image test sharp applies here too.
    def load_actors(b, root=root):
        f = root / b / "identity_eval.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        return {(r["sample"], r["instance_id"]): r for r in d.get("records", [])}

    aa, ab = load_actors(backend_a), load_actors(backend_b, root_b)
    if aa and ab:
        keys = sorted(set(aa) & set(ab))
        if keys:
            vis = [aa[k].get("tgt_visibility", 0.0) for k in keys]
            med_vis = float(np.median(vis)) if vis else 0.5
            strata = {
                "all": keys,
                "person": [k for k in keys if aa[k].get("category") == "person"],
                "vehicle": [k for k in keys if aa[k].get("category") != "person"],
                "heavily_occluded": [k for k in keys
                                     if aa[k].get("tgt_visibility", 0) <= med_vis],
                "mostly_visible": [k for k in keys
                                   if aa[k].get("tgt_visibility", 0) > med_vis],
            }
            # How hidden each actor was in the SOURCE photo -- the strata the
            # object-token / crowded-scene claim is about (heavily_occluded
            # above is TARGET-view visibility). Provenance 64738175 had no such
            # split in this paired test (its records predate src_visibility),
            # so method vs its no-token ablation could only be read on target
            # visibility. Present only when both runs recorded it.
            sk = [k for k in keys if aa[k].get("src_visibility") is not None
                  and ab[k].get("src_visibility") is not None]
            if len(sk) >= 20:
                med_sv = float(np.median([aa[k]["src_visibility"] for k in sk]))
                strata["src_occluded"] = [k for k in sk if aa[k]["src_visibility"] <= med_sv]
                strata["src_visible"] = [k for k in sk if aa[k]["src_visibility"] > med_sv]
            # 2026-10-19: where the actor-token claim should show. By move
            # type (only orbit/lateral moves carry parallax), people on orbits
            # (the motion that hides and reveals them), and people the SOURCE
            # photo showed well (what the tokens are encoded from). "a&b" is
            # an intersection. Reported under actor_cluster only; per_actor
            # keeps exactly the strata (and i.i.d. numbers) it always had.
            legacy_strata = set(strata)
            for t in sorted({aa[k].get("move_type", "inplace") for k in keys}):
                strata[f"move_{t}"] = [k for k in keys
                                       if aa[k].get("move_type", "inplace") == t]
            strata["person&move_orbit"] = [k for k in strata["person"]
                                           if aa[k].get("move_type", "inplace") == "orbit"]
            if "src_visible" in strata:
                vis_keys = set(strata["src_visible"])
                strata["person&src_visible"] = [k for k in strata["person"] if k in vis_keys]
            # (label, per-record value, higher-is-better)
            actor_specs = [
                ("psnr_lift", lambda r: _sub(r.get("actor_psnr_model"),
                                             r.get("actor_psnr_coarse"))),
                ("percep_lift", lambda r: _sub(r.get("actor_lpips_coarse"),
                                               r.get("actor_lpips_model"))),
                ("percep_cal", lambda r: _sub(r.get("actor_lpcal_coarse"),
                                              r.get("actor_lpcal_model"))),
                # 2026-10-25: each actor's own scores, not against the coarse
                # render -- fair when the two runs' coarse views differ (the
                # amodal front-end; see _frontend_note).
                ("psnr_model", lambda r: r.get("actor_psnr_model")),
                ("percep_model", lambda r: _neg(r.get("actor_lpips_model"))),
            ]
            W = 128
            log.info("")
            log.info("=" * W)
            log.info(f"PER-ACTOR PAIRED HEAD-TO-HEAD  ({len(keys)} actors matched "
                     f"by (sample, instance_id); {len(aa)} / {len(ab)} available)")
            log.info("=" * W)
            log.info(f"{'metric':<12}{'stratum':<19}{'n':>5}{'frames':>7}{'mean diff':>10}"
                     f"{'cluster 95% CI':>20}{'iid 95% CI':>20}{'deff':>6}"
                     f"{'win':>6}{'d':>6}{'median':>9}{'verdict':>8}")
            log.info("-" * W)
            out["per_actor"] = {}
            out["actor_cluster"] = {}
            n_actor_tests = 0
            for mname, fn in actor_specs:
                for sname, ks in strata.items():
                    diffs, wins, frames = [], 0, []
                    for k in ks:
                        va, vb = fn(aa[k]), fn(ab[k])
                        if va is None or vb is None:
                            continue
                        diffs.append(va - vb)
                        wins += (va > vb)
                        frames.append(k[0])
                    if len(diffs) < 10:
                        continue
                    # i.i.d. over actors: exactly what _bootstrap_ci returned
                    # here before (same draws), kept for per_actor and as the
                    # reference the design effect is measured against.
                    iid = _boot_mean_draws(diffs)
                    arr = np.asarray(diffs, float)
                    m = float(arr.mean())
                    lo, hi = float(np.percentile(iid, 2.5)), float(np.percentile(iid, 97.5))
                    sd = float(arr.std(ddof=1))
                    d = (m / sd) if sd > 1e-12 else 0.0
                    med = float(np.median(arr))
                    wr = wins / len(diffs)
                    sig = (lo > 0 or hi < 0)
                    flag = _skew_flag(m, med, d, wr)
                    # FRAMES are the sampled unit, so the cluster CI sets the
                    # verdict. deff = var(cluster)/var(iid) of the two
                    # bootstrap means: how far the i.i.d. CI overstated the
                    # precision (deff 2 ~ half the effective sample size).
                    # Only from ACTOR_CLUSTER_MIN_FRAMES frames up (2026-10-19):
                    # with a handful of frames the percentile CI collapses
                    # (1 frame: zero width), so noise read as a win.
                    n_frames = len(set(frames))
                    clo = chi = deff = None
                    csig, verdict = False, "not interpretable"
                    if n_frames >= ACTOR_CLUSTER_MIN_FRAMES:
                        cl = _boot_mean_draws(diffs, frames)
                        clo, chi = float(np.percentile(cl, 2.5)), float(np.percentile(cl, 97.5))
                        v_iid = float(np.var(iid))
                        deff = float(np.var(cl)) / v_iid if v_iid > 0 else None
                        csig = (clo > 0 or chi < 0)
                        verdict = ("A wins" if m > 0 else "B wins") if csig else "tie"
                        n_actor_tests += 1
                    sa = None
                    if clo is not None and seed_ctx and seed_ctx["acts_a"] \
                            and seed_ctx["acts_b"]:
                        sa = _seed_aware_ci(m, cl, _per_seed_means(
                            fn, ks, seed_ctx["acts_a"], seed_ctx["acts_b"],
                            seed_ctx["seeds"]))
                    log.info(f"{mname:<12}{sname:<19}{len(diffs):>5}{n_frames:>7}{m:>+10.4f}"
                             + (f"{f'[{clo:+.4f}, {chi:+.4f}]':>20}" if clo is not None
                                else f"{'--':>20}")
                             + f"{f'[{lo:+.4f}, {hi:+.4f}]':>20}"
                             + (f"{deff:>6.2f}" if deff is not None else f"{'--':>6}")
                             + f"{100*wr:>5.0f}%{d:>+6.2f}{med:>+9.4f}"
                             + (f"{verdict:>8}" if clo is not None else f"{'--':>8}")
                             + (flag if clo is not None else
                                f"   <-- {n_frames} frame(s) < {ACTOR_CLUSTER_MIN_FRAMES}, "
                                f"not interpretable")
                             + _seed_flag(sa, verdict))
                    if sname in legacy_strata:
                        out["per_actor"].setdefault(mname, {})[sname] = {
                            "mean_diff": m, "ci95": [lo, hi], "win_rate": wr,
                            "cohens_d": d, "median_diff": med, "n": len(diffs),
                            "significant": bool(sig), "skew_note": flag.strip(" <-")}
                    out["actor_cluster"].setdefault(mname, {})[sname] = {
                        "mean_diff": m, "n": len(diffs), "n_frames": n_frames,
                        "interpretable": clo is not None,
                        "ci95_cluster": [clo, chi], "ci95_iid": [lo, hi],
                        "design_effect": deff, "win_rate": wr, "cohens_d": d,
                        "median_diff": med, "significant": bool(csig),
                        "significant_iid": bool(sig), "verdict": verdict,
                        "skew_note": flag.strip(" <-")}
                    if sa:
                        out["actor_cluster"][mname][sname]["seed_aware"] = sa
                        if mname in ("psnr_model", "percep_model") \
                                and sname in legacy_strata:
                            seed_lines.append((f"actor {mname} {sname}", m, sa))
                if mname in out["actor_cluster"]:
                    log.info("-" * W)
            log.info("Matched per ACTOR, not per image, so an image with eight actors")
            log.info("  contributes eight paired observations -- but not eight INDEPENDENT")
            log.info("  ones: they share the frame's camera move, coarse render and noise draw.")
            log.info("  So the VERDICT comes from the cluster CI, which resamples whole frames")
            log.info(f"  ('frames' = how many; under {ACTOR_CLUSTER_MIN_FRAMES} frames there is "
                     f"no cluster CI and no")
            log.info("  verdict). 'iid 95% CI' is the old per-actor CI, kept for")
            log.info("  comparison; deff = var(cluster)/var(iid) says how far it overstated the")
            log.info("  precision. per_actor in the JSON is unchanged (i.i.d.); actor_cluster")
            log.info("  holds the cluster numbers and verdicts.")
            log.info("")
            log.info("A SKEWED flag means the mean is not the typical actor: the win rate")
            log.info("  disagrees with what the effect size predicts, so a minority with")
            log.info("  large gains is carrying it. Quote the MEDIAN for those rows, or")
            log.info("  say plainly that the method helps some actors a lot and most a")
            log.info("  little less. 'heavily_occluded' is the row to check first --")
            log.info("  it is the crowded-scene claim and it is the one most likely to")
            log.info("  be skewed, because occlusion severity itself is long-tailed.")
            log.info("")
            n_strata_tests = sum(c.get("interpretable", False) for cells in
                                 out.get("strata", {}).values() for c in cells.values())
            log.info(f"MULTIPLE COMPARISONS: this command runs {len(out['metrics'])} headline, "
                     f"{n_strata_tests} strata (Holm-corrected) and {n_actor_tests} per-actor "
                     f"(cluster) tests.")
            log.info("  The per-actor strata overlap (all = person + vehicle = heavy + mostly)")
            log.info("  and are NOT multiplicity-corrected: at alpha=0.05 roughly one isolated")
            log.info("  'wins' is expected by chance. Trust a metric that is significant ACROSS")
            log.info("  strata, not a single cell.")
            log.info("=" * W)
        else:
            log.warning("No actors matched across backends -- the two runs saw "
                        "different scene graphs (see the seeding fix in "
                        "VehicleLibrary._make_vehicle_mesh; runs before it are "
                        "not actor-comparable).")

    if seed_ctx:
        out["seed_aware"] = {"seeds": seed_ctx["seeds"],
                             "roots": {str(s): r for s, r in seed_ctx["roots"].items()}}
        if seed_lines:
            _log_seed_aware(seed_lines, seed_ctx["seeds"])

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(out, f, indent=2)
        log.info(f"Wrote {output}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST -- the reason there should not be a fourth plumbing failure
# ─────────────────────────────────────────────────────────────────────────────
# Runs every command in this file end to end with the neural network replaced
# by stubs: no GPU, no Stable Diffusion download, no CARLA dataset, a few
# seconds on a login node. It cannot tell you whether the model is any good.
# It tells you whether the ARRAYS LINE UP, which is the only thing that has
# actually gone wrong so far.
#
# The stubs deliberately reproduce the real contracts rather than convenient
# ones -- above all, the sampler stub returns (B, H, W, 3), because
# sample_novel_view does, and a stub that returned (H, W, 3) would have let
# job 63427339's bug through untouched. A test that passes where production
# fails is worse than no test.
#
# Run it before every submit:
#     python pipeline2_provenance.py selftest
# The sbatch runs it too, before the checkpoint snapshot, so a shape bug costs
# seconds instead of a queue slot plus a GPU allocation.
import contextlib as _contextlib


@_contextlib.contextmanager
def _patched(**names):
    """Swap module globals for the duration of a block, then restore."""
    g = globals()
    saved = {k: g.get(k) for k in names}
    g.update(names)
    try:
        yield
    finally:
        g.update(saved)   # every patched name is a real module global


# Gentle on purpose (see _synthetic_batch), and a real orbit-style move with
# translation, so the selftest exercises the full CameraMove path.
SELFTEST_MOVE = CameraMove(pitch_down_deg=6.0, yaw_right_deg=12.0,
                           tx=-1.0, ty=-1.5, tz=0.5, move_type="orbit")
SELFTEST_MOVE_2 = CameraMove.from_pitch_yaw_height(4.0, 8.0, 1.0)


def _synthetic_batch(cfg: Config, name: str = "selftest0"):
    """
    One collated CARLADataset-shaped batch (B=1) with a person and a vehicle
    painted into it, built from scratch so the test needs no data on disk.
    Key names, dtypes and layouts match CARLADataset.__getitem__ exactly --
    that correspondence is part of what is being tested.
    """
    H, W = cfg.image_h, cfg.image_w
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[: H // 2] = 0.55                       # sky-ish upper half
    rgb[H // 2:] = 0.28                        # road
    seg = np.full((H, W), 3, np.int64)         # 3 = road
    seg[: H // 2] = 7                          # 7 = sky
    seg[: H // 4, : W // 3] = 5                # 5 = building
    inst = np.zeros((H, W), np.int64)
    depth = np.full((H, W), 25.0, np.float32)

    # A person: tall narrow box. A vehicle: wide box. Both far above
    # Config.instance_min_area so extraction cannot drop them.
    py0, py1, px0, px1 = int(H * 0.45), int(H * 0.75), int(W * 0.34), int(W * 0.46)
    seg[py0:py1, px0:px1] = 1
    inst[py0:py1, px0:px1] = 11
    depth[py0:py1, px0:px1] = 9.0
    rgb[py0:py1, px0:px1] = 0.8

    vy0, vy1, vx0, vx1 = int(H * 0.52), int(H * 0.72), int(W * 0.54), int(W * 0.78)
    seg[vy0:vy1, vx0:vx1] = 2
    inst[vy0:vy1, vx0:vx1] = 22
    depth[vy0:vy1, vx0:vx1] = 14.0
    rgb[vy0:vy1, vx0:vx1] = 0.45

    def t_img(a):                              # (1,3,H,W) in [-1,1]
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0

    return {
        "src_rgb":      t_img(rgb),
        "tgt_rgb":      t_img(np.clip(rgb + 0.05, 0, 1)),
        "src_depth":    torch.from_numpy(depth).unsqueeze(0).unsqueeze(0),
        "tgt_depth":    torch.from_numpy(depth).unsqueeze(0).unsqueeze(0),
        "src_seg":      torch.from_numpy(seg).unsqueeze(0).unsqueeze(0),
        "tgt_seg":      torch.from_numpy(seg).unsqueeze(0).unsqueeze(0),
        "src_instance": torch.from_numpy(inst).unsqueeze(0).unsqueeze(0),
        "tgt_instance": torch.from_numpy(inst).unsqueeze(0).unsqueeze(0),
        # Gentle on purpose: a large yaw at selftest resolution can carry the
        # synthetic actors out of frame, and then eval_identity would fail for
        # having nothing to compare rather than for anything being broken. The
        # shapes under test do not depend on the magnitude.
        "delta":        encode_move(SELFTEST_MOVE, cfg),
        "move_type":    [SELFTEST_MOVE.move_type],
        "town":         ["selftest"],
        "K":            torch.eye(3).unsqueeze(0),
        "sample_id":    torch.tensor([0]),
        "sample_name":  [name],
        "actors_meta_json": [json.dumps([])],
    }


class _StubScorer:
    """
    Validates the image contract, then returns a deterministic distance.

    Stubbed for the same reason ActorEmbedder is: the selftest promises no
    model download, and PerceptualScorer pulls VGG16 weights. What is under
    test here is that the masked-distance CALL SITES line up, not VGG.
    """

    def __init__(self, device):
        self.device = device

    def distance(self, a, b, mask=None):
        _require_hwc3(a, "PerceptualScorer input a")
        _require_hwc3(b, "PerceptualScorer input b")
        if mask is not None:
            if mask.shape != a.shape[:2]:
                raise ValueError(f"mask {mask.shape} does not match image {a.shape[:2]}")
            if int(mask.sum()) < 64:
                return None
        return 0.25


class _StubEmbedder:
    """Validates the crop contract, then returns a deterministic unit vector."""

    def __init__(self, device, crop: int = 96):
        self.device, self.crop = device, crop

    def embed(self, image_uint8, box):
        _require_hwc3(image_uint8, "ActorEmbedder input")
        x, y, w, h = box
        if w < 4 or h < 4:
            return None
        g = torch.Generator().manual_seed(abs(int(x * 7 + y * 13 + w * 17 + h)) % (2 ** 31))
        v = torch.randn(1, 64, generator=g)
        return torch.nn.functional.normalize(v, dim=1)


def selftest(output_dir: Optional[str] = None) -> int:
    import tempfile

    cfg = Config()
    # 256, not the production 512: a quarter of the rasterisation work, while
    # keeping the synthetic actors several thousand pixels each, comfortably
    # above MIN_ACTOR_PX even after a camera move. At 128 they get close enough
    # to the floor that a failure would be ambiguous between "broken" and "the
    # actor shrank below the threshold". Mesh alignment is cut hard because
    # iteration count cannot affect any shape.
    cfg.image_h = cfg.image_w = 256
    cfg.align_iterations = 20
    cfg.align_candidates = 2

    out_dir = Path(output_dir or tempfile.mkdtemp(prefix="provenance_selftest_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = cfg.image_h, cfg.image_w
    checks, failures = [], []

    def check(label, fn):
        try:
            fn()
            checks.append(label)
            log.info(f"  PASS  {label}")
        except Exception as e:
            failures.append((label, e))
            log.error(f"  FAIL  {label}: {type(e).__name__}: {e}")

    log.info(f"Selftest at {H}x{W}, stubbed sampler, output -> {out_dir}")

    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    batch = _synthetic_batch(cfg)

    # Built once and reused; also the fixture the stubs hand back.
    assets = scene_from_carla_batch(batch, 0, cfg, parts)
    log.info(f"  synthetic scene: {len(assets.persons)} people, "
             f"{len(assets.vehicles)} vehicles")

    def stub_sampler(*_a, **_k):
        # (B, H, W, 3) -- the REAL contract. Do not "simplify" this.
        return np.full((1, H, W, 3), 127, np.uint8)

    fake_bundle = Bundle(backend="controlnet", ema_status="applied (stub)",
                         vae=None, unet=None, controlnet=None, delta_encoder=None,
                         noise_scheduler=None, device=torch.device("cpu"),
                         weight_dtype=torch.float32, autocast_ctx=None, cfg=cfg,
                         guidance_scale=1.0, known_blend=0.0, epoch=-1)

    def stub_val_iter(_data_dir, _cfg, n, split="val"):
        for k in range(max(1, n)):
            yield _synthetic_batch(cfg, f"selftest{k}"), 0, parts

    patches = dict(sample_novel_view=stub_sampler,
                   load_bundle=lambda *a, **k: fake_bundle,
                   _val_iter=stub_val_iter,
                   ActorEmbedder=_StubEmbedder,
                   PerceptualScorer=_StubScorer,
                   scene_from_image=lambda *a, **k: assets)

    # 1. The three map contracts straight out of the renderer.
    def t_render():
        coarse, hole, inst, sky, seg = render_provenance(assets, SELFTEST_MOVE)
        assert coarse.shape == (H, W, 3) and coarse.dtype == np.uint8
        assert hole.shape == (H, W) and inst.shape == (H, W) and sky.shape == (H, W)
        assert seg.shape == (H, W) and set(np.unique(seg)) <= set(range(8))
        assert set(np.unique(inst)) <= {0} | {int(a["instance_id"]) for a in assets.actors}
        # The sky mask must be a SUBSET of the hole mask: it is the part of
        # the hole above the skyline, never a pixel real geometry reached. If
        # that containment ever broke, disocc = hole & ~sky would silently
        # drop real disoccluded pixels and flatter the headline metric.
        assert not (sky.astype(bool) & ~hole.astype(bool)).any(), \
            "sky mask escapes the hole mask"
    check("render_provenance returns 5 maps; sky is a subset of hole", t_render)

    def t_target_seg():
        # The conditioning's seg channels must follow the camera. A pure yaw
        # moves every label sideways, so a target seg that still equals the
        # SOURCE label map means the old source-view bug is back.
        mv = CameraMove(yaw_right_deg=15.0)
        _c, _h, _i, _s, seg = render_provenance(assets, mv)
        src = np.asarray(assets.parsed["label_map"])
        assert (seg != src).mean() > 0.02, "target seg equals the source label map"
        _c, h0, _i, _s, seg0 = render_provenance(assets, CameraMove())
        # Away from label boundaries a zero move must reproduce the labels
        # exactly; within splat_radius of one, the disc splat legitimately
        # lets the nearer surface spill over.
        k = 2 * cfg.splat_radius + 1
        kern = np.ones((k, k), np.uint8)
        src8 = src.astype(np.uint8)
        edge = cv2.dilate(src8, kern) != cv2.erode(src8, kern)
        ok = (h0 == 0) & ~edge
        agree = (seg0[ok] == src[ok]).mean()
        assert agree == 1.0, f"zero move changes labels away from edges ({agree:.4f})"
    check("target seg follows the camera (and is the source at a zero move)", t_target_seg)

    def t_strata():
        # sky + disocc must partition hole exactly -- the metric's arithmetic
        # depends on it and a gap would go unnoticed in the printed table.
        _c, hole, _i, sky, _g = render_provenance(assets, SELFTEST_MOVE)
        hb = hole.astype(bool)
        sb = hb & sky.astype(bool)
        db = hb & ~sb
        assert int(sb.sum()) + int(db.sum()) == int(hb.sum()), "strata do not partition hole"
        assert not (sb & db).any(), "sky and disocclusion strata overlap"
    check("provenance strata partition the hole mask exactly", t_strata)

    # 2. The bug that killed 63427339: a batched sampler result must not leak.
    def t_generate():
        coarse, hole, _i, _s, seg = render_provenance(assets, SELFTEST_MOVE_2)
        with _patched(**patches):
            g, u = generate_view_full(fake_bundle, assets, coarse, hole, seg,
                                      SELFTEST_MOVE_2, num_inference_steps=2)
        assert g.shape == (H, W, 3), f"batch axis leaked: {g.shape}"
        assert g.dtype == np.uint8
        assert u is None, "controlnet backend must report no uncertainty, not a zero map"
        _ssim_uint8(g, g)          # the call that actually raised in 63427339
        _masked_psnr_uint8(g, g, np.ones((H, W), bool))
    check("controlnet: generate_view unwraps (B,H,W,3); output feeds every metric",
          t_generate)

    # The compositional backend returns a (B,3,H,W) float tensor in [-1,1] and
    # a log-variance map -- a different contract in shape AND range from the
    # ControlNet path. That difference is exactly the kind that took down job
    # 63427339, so it gets its own check with a stub that reproduces it
    # faithfully rather than conveniently.
    def t_generate_comp():
        # Import the REAL compositional module and stub ONLY the network call.
        # extract_actor_assets and CameraMove.encode then run for real, which is
        # the point: the asset encoding (crop normalisation, POSE_DIM layout,
        # target-view projection, depth ranking, padding to max_actors) is
        # exactly what would silently diverge from what the composer's weights
        # expect, and a hand-written stub of it would test nothing.
        import pipeline2_compositional as pcomp

        def stub_run_sample(_b, cond, _d5, _assets, steps=24, generator=None,
                            guidance_scale=1.0, known_blend=0.0, actor_guidance=None):
            B = cond.shape[0]
            # The REAL contract: (B,3,H,W) float in [-1,1], plus a logvar map.
            # Different in both shape and range from sample_novel_view's
            # (B,H,W,3) uint8. Do not "simplify" this to match the other one.
            return torch.zeros(B, 3, H, W), torch.full((B, 1, H, W), -2.0)

        comp = Bundle(backend="compositional", ema_status="applied (stub)",
                      vae=None, unet=None, controlnet=None,
                      noise_scheduler=None, device=torch.device("cpu"),
                      weight_dtype=torch.float32, autocast_ctx=None, cfg=cfg,
                      guidance_scale=1.0, known_blend=0.0, epoch=-1,
                      composer=object(), unc_head=object(),
                      slc=pcomp.SLConfig(),
                      comp_bundle={"renderer": CoarseRenderer(cfg), "cfg": cfg})

        coarse, hole, _i, _s, seg = render_provenance(assets, SELFTEST_MOVE_2)
        real_rs = pcomp._run_sample
        pcomp._run_sample = stub_run_sample
        try:
            g, u = generate_view_full(comp, assets, coarse, hole, seg, SELFTEST_MOVE_2,
                                      num_inference_steps=2)
        finally:
            pcomp._run_sample = real_rs

        assert g.shape == (H, W, 3) and g.dtype == np.uint8, g.shape
        assert u is not None and u.shape == (H, W), "uncertainty map not normalised"
        assert 0.0 <= float(u.min()) and float(u.max()) <= 1.0
        _ssim_uint8(g, g)
        _masked_psnr_uint8(g, g, np.ones((H, W), bool))

    def t_comp_assets():
        # The asset tensors handed to SceneComposer must have the exact shapes
        # its forward() unpacks, or the failure surfaces as an opaque matmul
        # error deep inside the transformer.
        import pipeline2_compositional as pcomp
        slc = pcomp.SLConfig()
        a = pcomp.extract_actor_assets(
            assets.image, np.asarray(assets.parsed["label_map"]).astype(np.int32),
            np.asarray(assets.parsed["instance_map"]).astype(np.int32),
            np.asarray(assets.parsed["depth_map"]).astype(np.float32),
            SELFTEST_MOVE_2, cfg, CoarseRenderer(cfg), slc)
        A = slc.max_actors
        assert a["crops"].shape == (A, 3, pcomp.CROP_RES, pcomp.CROP_RES)
        assert a["class_id"].shape == (A,)
        assert a["pose"].shape == (A, pcomp.POSE_DIM)
        assert a["tgt_uv"].shape == (A, 2) and a["tgt_iz"].shape == (A, 1)
        assert a["rank"].shape == (A,)
        assert a["n_actors"] > 0, ("no actors extracted from the synthetic scene -- "
                                   "the object token stream would be empty")
    check("compositional: extract_actor_assets shapes match SceneComposer.forward",
          t_comp_assets)

    check("compositional: (B,3,H,W) float [-1,1] + logvar normalised to the "
          "same (H,W,3) uint8 contract", t_generate_comp)

    # Backend detection must be unambiguous, and must refuse rather than guess.
    def t_detect():
        assert detect_backend({"composer": 1, "unc_head": 1}) == "compositional"
        assert detect_backend({"delta_encoder": 1}) == "controlnet"
        try:
            detect_backend({"controlnet": 1})
        except ValueError:
            return
        raise AssertionError("detect_backend guessed instead of refusing")
    check("detect_backend distinguishes both backends and refuses ambiguity",
          t_detect)

    def t_delta_agree():
        # Every path must produce the SAME camera vector the dataset does,
        # because both models were trained on CARLADataset's encoding. If they
        # ever diverge, the symptom is not a crash -- it is a model that
        # appears to ignore the camera, the hardest failure to diagnose in
        # this project. All of them now go through CameraMove.encode; this
        # pins that, including the dataset's own camera.json path.
        import pipeline2_compositional as pcomp
        for pi, ya, he in ((0., 0., 0.), (12., -35., 2.5), (-7.5, 55., 4.)):
            a = encode_move(CameraMove.from_pitch_yaw_height(pi, ya, he), cfg)[0]
            b = pcomp.syn_move((pi, ya, he)).encode(cfg)
            c = CameraMove.from_camera_json(
                {"move": CameraMove.from_pitch_yaw_height(pi, ya, he).as_dict()}).encode(cfg)
            assert torch.allclose(a, b, atol=1e-6), f"encodings differ at {(pi, ya, he)}"
            assert torch.allclose(a, c, atol=1e-4), f"camera.json path differs at {(pi, ya, he)}"
    check("camera encodings agree across both backends and the dataset", t_delta_agree)

    # 3. Broadcasting must be refused, not silently tolerated.
    def t_letterbox():
        # A tall-narrow box must not be stretched: that distortion varies with
        # every box and becomes the dominant signal, which is the leading
        # suspect for job 63529983's NEGATIVE person ceiling.
        crop = 96                       # ActorEmbedder's default, no VGG needed
        w, h = 15, 60                   # a typical pedestrian box
        scale = crop / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        assert nh == crop, f"long side not scaled to crop: {nh}"
        assert nw < crop, "aspect ratio was not preserved"
        assert abs((nw / nh) - (w / h)) < 0.05, "aspect ratio drifted"
    check("identity crops letterbox instead of stretching", t_letterbox)

    def t_box_filter():
        # The long-side rule must KEEP a typical pedestrian box that the old
        # short-side rule deleted.
        person = (13, 40)     # w, h -- 160-of-170-were-vehicles case
        sliver = (4, 9)
        def keep(wh, thresh=MIN_IDENTITY_BOX):
            return max(wh) >= thresh and min(wh) >= MIN_IDENTITY_SHORT_SIDE
        assert keep(person), "long-side filter still deletes tall-narrow people"
        assert not keep(sliver), "filter accepts an unusable sliver"
        assert min(person) < MIN_IDENTITY_BOX, "test case no longer exercises the bug"
    check("identity size filter keeps tall-narrow pedestrians", t_box_filter)

    def t_contract():
        try:
            _require_same(np.zeros((1, H, W, 3), np.uint8), np.zeros((H, W, 3), np.uint8),
                          "batched", "single")
        except ValueError:
            return
        raise AssertionError("_require_same accepted a broadcastable mismatch")
    check("_require_same rejects a broadcastable shape mismatch", t_contract)

    # 4. Label payload.
    def t_records():
        _c, _h, inst, _s, _g = render_provenance(assets, SELFTEST_MOVE)
        recs = actor_records(assets, inst, SELFTEST_MOVE)
        for r in recs:
            assert 0.0 <= r["visibility"] <= 1.0
            assert len(r["bbox_xywh"]) == 4 and r["area_px"] >= MIN_ACTOR_PX
    check("actor_records: bounded visibility, well-formed boxes", t_records)

    # The REAL _val_iter (everything below stubs it). 64285497 capped val at
    # 500 of 792 and lost 222 of its 230 large turns.
    def t_val_iter_whole_split():
        with _patched(CARLADataset=lambda *a, **k: list(range(7)),
                      DataLoader=lambda ds, **k: iter(ds),
                      Pipeline2=lambda **k: None):
            assert len(list(_val_iter("d", cfg, 0))) == 7
            assert len(list(_val_iter("d", cfg, 3))) == 3
            assert len(list(_val_iter("d", cfg, 50))) == 7
    check("_val_iter: n_samples=0 is the whole split, n > 0 caps it",
          t_val_iter_whole_split)

    # 5-7. The three commands the sbatch runs, end to end.
    def t_prov():
        with _patched(**patches):
            r = eval_provenance("stub.pt", "stub_data", str(out_dir / "prov.json"),
                                n_samples=3, num_inference_steps=2, cfg=cfg)
        assert r["n_scored"] == 3, r["n_scored"]
        for k in ("psnr_all", "psnr_known", "psnr_hole", "psnr_disocc",
                  "psnr_sky", "generative_lift_hole", "generative_lift_disocc",
                  "sky_frac", "disocc_frac",
                  "lpips_disocc", "coarse_lpips_disocc",
                  "perceptual_lift_disocc", "perceptual_lift_known"):
            assert k in r["summary"]["all"], k
    check("eval_provenance end to end (JSON + stratified summary)", t_prov)

    def t_compare():
        # compare() is now the command that produces the paper's statistics, and
        # it runs on a login node where a crash is cheap but a silent wrong
        # answer is not. Build two backends' JSONs in the fused format and check
        # the paired machinery end to end, including the per-actor block.
        import random as _rnd
        _rnd.seed(0)
        root = out_dir / "cmp"
        for b, shift in (("a", 0.0), ("b", -0.02)):
            rows, recs = [], []
            for i in range(40):
                nm = f"s{i:03d}"
                rows.append({"sample": nm, "delta_mag": 5.0 + i * 0.5,
                             "psnr_all": 13 + _rnd.gauss(shift, .3),
                             "psnr_known": 13 + _rnd.gauss(shift, .3),
                             "psnr_disocc": 13 + _rnd.gauss(shift, .3),
                             "coarse_psnr_known": 12.0, "coarse_psnr_disocc": 13.4,
                             "lpips_disocc": 1.25 - _rnd.gauss(-shift, .02),
                             "coarse_lpips_disocc": 1.34})
                for j in range(3):
                    recs.append({"sample": nm, "instance_id": j,
                                 "category": "person" if j == 0 else "vehicle",
                                 "tgt_visibility": 0.3 + 0.2 * j,
                                 "src_visibility": 0.2 + 0.3 * j,
                                 "actor_psnr_model": 14 + _rnd.gauss(shift, .4),
                                 "actor_psnr_coarse": 12.8,
                                 "actor_lpips_model": 1.2 - _rnd.gauss(-shift, .03),
                                 "actor_lpips_coarse": 1.34})
            d = root / ("compositional" if b == "a" else "controlnet")
            d.mkdir(parents=True, exist_ok=True)
            (d / "provenance_eval.json").write_text(json.dumps(
                {"epoch": 1, "n_scored": len(rows), "summary": {}, "rows": rows}))
            (d / "identity_eval.json").write_text(json.dumps(
                {"epoch": 1, "n_actors": len(recs), "summary": {}, "records": recs}))
        r = compare(str(root), "compositional", "controlnet",
                    str(root / "h2h.json"))
        assert r["n_paired"] == 40, r["n_paired"]
        for k in ("P-LIFT", "KEPT", "D-LIFT"):
            assert k in r["metrics"], k
            assert "cohens_d" in r["metrics"][k], "effect size missing"
        assert "per_actor" in r and "percep_lift" in r["per_actor"], "per-actor block missing"
        assert r["per_actor"]["percep_lift"]["all"]["n"] == 120, "actors not paired 1:1"
        assert "person" in r["per_actor"]["percep_lift"], "person stratum missing"
        assert "median_diff" in r["per_actor"]["percep_lift"]["all"], "per-actor median missing"
        assert "skew_note" in r["per_actor"]["percep_lift"]["all"], "skew note missing"
        # Source-photo occlusion strata (added 2026-10-07): present when both
        # runs recorded src_visibility, and they partition the paired actors.
        pa = r["per_actor"]["percep_lift"]
        assert "src_occluded" in pa and "src_visible" in pa, sorted(pa)
        assert pa["src_occluded"]["n"] + pa["src_visible"]["n"] == 120,             (pa["src_occluded"]["n"], pa["src_visible"]["n"])
        # Calibrated-LPIPS metrics are skipped, not crashed on, when absent.
        assert "P-LIFT_cal" not in r["metrics"] and "percep_cal" not in r["per_actor"]

    def t_edit_readout():
        # The rewritten readout (2026-10-07): localisation + leakage on pixels
        # whose conditioning did not change, the reseed only as context. With
        # the stub sampler before == after, so nothing may count as changed.
        aid = int(next(a for a in assets.actors)["instance_id"])
        with _patched(**patches):
            r = edit_scene("stub.pt", "stub.jpg", f"remove:{aid}",
                           str(out_dir / "edit.png"), delta_yaw=0.0,
                           delta_height=0.0, num_inference_steps=2, cfg=cfg)
        for k in ("localisation_ratio", "changed_outside_seen", "changed_outside_hole",
                  "reseed_inside_actor", "reseed_outside_seen"):
            assert k in r, k
        assert r["changed_inside_actor"] == 0.0 and r["changed_fraction"] == 0.0, r
        assert r["changed_outside_seen"] in (0.0,) or np.isnan(r["changed_outside_seen"]), r
    check("edit_scene readout: localisation and leakage, reseed as context only",
          t_edit_readout)

    def t_plan():
        # Backend names the job script accepts, and the pairs it compares.
        for ok in ("compositional", "controlnet", "compositional_cap",
                   "compositional_abl_no_actor_tokens",
                   "compositional_abl_no_actor_tokens_cap",
                   "compositional_abl_source_labels_cap_nocons"):
            assert backend_name_ok(ok), ok
        for bad in ("compositional_", "compositional_abl_typo", "compositional_abl_",
                    "compositional_abl_no_layout_", "compositional_cap-2",
                    "controlnet_", "controlnet_alift-2", "comp"):
            assert not backend_name_ok(bad), bad
        # The baseline on another front-end (2026-10-25): controlnet_<tag>,
        # never with an actor-guidance alias, never as METHOD.
        assert backend_name_ok("controlnet_alift")
        assert not backend_name_ok("controlnet_alift__ag5")
        m = "compositional_parity_grounded_alift"
        assert compare_plan(m, ["controlnet_alift"]) == [
            (m, "controlnet", f"head_to_head_{m}_vs_controlnet.json"),
            (m, "controlnet_alift", f"head_to_head_{m}_vs_controlnet_alift.json"),
            ("controlnet_alift", "controlnet",
             "head_to_head_controlnet_alift_vs_controlnet.json")]
        # Actor-guidance aliases (2026-10-19): any compositional name with an
        # actor stream -- never controlnet or the no-actor-token ablation,
        # never malformed or nested; 'p' is the decimal point.
        for ok in ("compositional__ag5", "compositional_parity_adrop__ag4p5",
                   "compositional_abl_no_layout_cap__ag3"):
            assert backend_name_ok(ok), ok
        for bad in ("controlnet__ag5", "compositional__ag", "compositional__ag4p",
                    "compositional__agx", "compositional__ag5__ag3",
                    "compositional_abl_typo__ag5",
                    "compositional_abl_no_actor_tokens_cap__ag3",
                    "compositional_abl_no_actor_tokens__ag5"):
            assert not backend_name_ok(bad), bad
        assert split_backend_alias("compositional_parity_adrop__ag4p5") == \
            ("compositional_parity_adrop", 4.5)
        # Default METHOD: exactly the comparisons (and file names) every
        # earlier job wrote.
        assert compare_plan("compositional", ["compositional", "compositional_cap",
                                              "controlnet"]) == [
            ("compositional", "controlnet", "head_to_head.json"),
            ("compositional", "compositional_cap", "head_to_head_compositional_cap.json"),
            ("compositional_cap", "controlnet",
             "head_to_head_compositional_cap_vs_controlnet.json")]
        # METHOD=compositional_cap: the cap ablation is paired with cap, the
        # small model becomes one more backend, ControlNet stays the baseline.
        abl = "compositional_abl_no_actor_tokens_cap"
        p = compare_plan("compositional_cap", ["compositional_cap", abl,
                                               "compositional", "controlnet"])
        assert p[0] == ("compositional_cap", "controlnet",
                        "head_to_head_compositional_cap_vs_controlnet.json"), p[0]
        assert ("compositional_cap", abl, f"head_to_head_compositional_cap_vs_{abl}.json") in p
        assert (abl, "controlnet", f"head_to_head_{abl}_vs_controlnet.json") in p
        assert ("compositional", "controlnet", "head_to_head.json") in p
        assert ("compositional_cap", "compositional",
                "head_to_head_compositional_cap_vs_compositional.json") in p
        assert len(p) == 5 and len({f for _, _, f in p}) == 5, p
        # METHOD need not be evaluated in this job (its results can be on disk).
        assert compare_plan("compositional_cap", [abl])[0][:2] == ("compositional_cap", "controlnet")
        for args in (("compositional", ["compositional_abl_typo"]),
                     ("controlnet", ["compositional"]),
                     ("controlnet_alift", ["compositional"])):
            try:
                compare_plan(*args)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"compare_plan{args} was accepted")
    check("plan_compares: backend names, METHOD-relative pairs, legacy file names",
          t_plan)

    def t_sweep():
        # The sweep is now in the sbatch, so a break here breaks every run. It
        # must reuse one scene across settings (that reuse is the whole design)
        # and produce one row per cell, ranked.
        with _patched(**patches):
            r = sweep("stub.pt", "stub_data", str(out_dir / "sweep.json"),
                      guidance=[1.0, 3.0, 7.0], n_samples=3,
                      num_inference_steps=2, cfg=cfg)
        assert len(r["cells"]) == 3, f"expected one row per cell, got {len(r['cells'])}"
        assert r["n_samples"] == 3, r["n_samples"]
        pl = [c["p_lift"] for c in r["cells"]]
        assert pl == sorted(pl, reverse=True), "cells not ranked by P-LIFT"
        for c in r["cells"]:
            assert c["n"] > 0 and "actor_p_lift" in c
        assert "ema" in r and "slurm_job_id" in r, "sweep output not stamped"
    check("sweep: one ranked row per cell, scene reused across settings", t_sweep)

    def t_eps_by_t():
        # Two stub checkpoints on the same frames: "a" predicts zero noise,
        # "b" a constant 0.5. The noise is shared (seeded by frame name), so b
        # must come out worse than a on every frame by ~0.25 at every t, and
        # the paired block must say so; the JSON must hold every t x region.
        import types as _types

        class _VAE:
            config = _types.SimpleNamespace(scaling_factor=1.0)

            def encode(self, x):
                lat = torch.nn.functional.avg_pool2d(x.float(), 8)
                lat = torch.cat([lat, lat[:, :1]], 1)
                return _types.SimpleNamespace(latent_dist=_types.SimpleNamespace(mean=lat))

        class _Sched:
            config = _types.SimpleNamespace(prediction_type="epsilon")

            def add_noise(self, x0, n, t):
                ac = (1.0 - t.float() / 1000.0).clamp(0.01, 1.0).view(-1, 1, 1, 1)
                return ac.sqrt() * x0 + (1 - ac).sqrt() * n

        def mk(name, const):
            b = _dc_replace(fake_bundle, vae=_VAE(), noise_scheduler=_Sched(),
                            guidance_scale=3.0)
            b._stub_const = const
            return b
        stubs = {"a.pt": mk("a", 0.0), "b.pt": mk("b", 0.5)}

        def stub_pred(bundle, *_a, **_k):
            return lambda x, t, uncond: torch.full_like(x.float(), bundle._stub_const)

        with _patched(**{**patches, "load_bundle": lambda c, *a, **k: stubs[c],
                         "_eps_predictor": stub_pred}):
            r = eps_by_t(["a.pt", "b.pt"], "stub_data", str(out_dir / "eps.json"),
                         labels=["A", "B"], timesteps=[10, 500], n_samples=3, cfg=cfg)
        assert r["n_frames"] == 3, r["n_frames"]
        for kind in ("cond", "guided"):
            for reg in EPS_REGIONS:
                assert set(r["summary"]["A"][kind][reg]) == {"10", "500"}
        for t in ("10", "500"):
            row = r["paired_vs_first"]["B"]["cond"]["all"][t]
            assert abs(row["diff"] - 0.25) < 0.05 and row["worse_frac"] == 1.0, row
        a10 = r["summary"]["A"]["cond"]["all"]["10"]
        assert 0.8 < a10 < 1.2, f"zero prediction should score ~E[n^2]=1, got {a10}"
        json.load(open(out_dir / "eps.json"))
    check("eps_by_t: per-timestep error, paired on shared noise, every region", t_eps_by_t)

    def t_contracts():
        # The gate that replaced the hand-written assert list. It must PASS on
        # this machine (all four files edited together) and it must actually
        # inspect things -- a manifest that silently matched nothing would be
        # worse than no gate at all.
        assert len(CONTRACT_MANIFEST) >= 8, "manifest suspiciously small"
        assert check_contracts(verbose=False) == 0, \
            "cross-module contracts fail locally -- the files are out of step"
        kinds = {k for _m, _d, k, _r, _w in CONTRACT_MANIFEST}
        assert {"params", "returns", "exists"} <= kinds, "manifest lost a check kind"
        # and the 63752033 entry specifically
        assert any(m == "pipeline2_controlnet" and d == "_apply_ema_shadow"
                   and k == "returns"
                   for m, d, k, _r, _w in CONTRACT_MANIFEST), \
            "the contract that job 63752033 died on is not in the manifest"
    check("check_contracts passes locally and covers the 63752033 contract",
          t_contracts)

    def t_ema_guard():
        # Type safety first: job 63752033 crashed because status was None.
        _check_ema(None, allow_mismatch=False)          # must not raise
        _check_ema(123, allow_mismatch=False)           # must not raise
        # _check_ema is the only thing standing between a silently-misaligned
        # EMA shadow and a paper table. It must refuse by default and yield
        # only when told to.
        for bad in ("MISMATCH (raw weights used)", "NO-OP (0/812 keys matched)"):
            try:
                _check_ema(bad, allow_mismatch=False)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"_check_ema accepted {bad!r}")
            _check_ema(bad, allow_mismatch=True)      # explicit override: allowed
        for good in ("applied (812/812 keys)", "applied (500 tensors, decay=0.999)",
                     "absent", "skipped (--no_ema)"):
            _check_ema(good, allow_mismatch=False)
    check("_check_ema refuses an unapplied EMA shadow unless overridden",
          t_ema_guard)

    def t_ema_recorded():
        # Which weights produced a number is not reconstructible afterwards, so
        # it has to be in the JSON, not only the log.
        with _patched(**patches):
            r = eval_provenance("stub.pt", "stub_data", str(out_dir / "ema.json"),
                                n_samples=2, num_inference_steps=2, cfg=cfg)
        assert "ema" in r, "provenance JSON does not record which weights it used"
        assert "backend" in r, "provenance JSON does not record the backend"
    check("result JSONs record the weight set (ema) and backend", t_ema_recorded)

    def t_skew():
        # The detector must fire on the shape job 63636572 produced: a positive
        # mean with a sub-50% win rate. Silence there would have let "better on
        # occluded actors" into the paper.
        assert _skew_flag(+0.0421, +0.0, +0.21, 0.49), "missed a positive mean with wins<50%"
        assert _skew_flag(+0.05, -0.01, +0.2, 0.55), "missed a median that flips sign"
        assert not _skew_flag(+0.0607, +0.05, +0.23, 0.59), "false alarm on a consistent row"
        assert not _skew_flag(-0.05, -0.04, -0.2, 0.42), "false alarm on a consistent loss"
    check("skew detector fires on mean/win-rate disagreement, not on clean rows",
          t_skew)
    check("compare: paired stats, effect sizes, and the per-actor block", t_compare)

    def t_eval_all():
        # The sbatch now runs ONLY eval_all, so a break here breaks every run.
        # Checks that one pass produces both JSONs with the same keys the split
        # commands produced -- i.e. that fusing changed scheduling, not metrics.
        with _patched(**patches):
            r = eval_all("stub.pt", "stub_data",
                         str(out_dir / "fused_prov.json"),
                         str(out_dir / "fused_ident.json"),
                         n_samples=3, min_identity_box=8,
                         num_inference_steps=2, cfg=cfg)
        assert r["n_scored"] == 3, r["n_scored"]
        for k in ("psnr_disocc", "generative_lift_disocc",
                  "perceptual_lift_disocc", "sky_frac"):
            assert k in r["summary"]["all"], k
        assert (out_dir / "fused_prov.json").exists()
        assert (out_dir / "fused_ident.json").exists()
        ident = json.loads((out_dir / "fused_ident.json").read_text())
        for k in ("actor_psnr_lift", "actor_percep_lift", "ceiling"):
            assert k in ident["summary"]["all"], k
    check("eval_all: one pass yields both JSONs with the split commands' keys",
          t_eval_all)

    def t_merge_seeds():
        # 2026-10-19. merge_seeds refuses any row field it has not classified,
        # so running it on what eval_all just wrote is the guard that a new
        # metric gets classified (FIXED or GEN) in the same edit. K=1 must
        # reproduce its input exactly.
        import shutil
        src = out_dir / "seed_root" / "stub"
        src.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_dir / "fused_prov.json", src / "provenance_eval.json")
        shutil.copyfile(out_dir / "fused_ident.json", src / "identity_eval.json")
        merge_seeds([str(out_dir / "seed_root")], ["stub"], str(out_dir / "seed_merged"))
        a = json.loads((src / "provenance_eval.json").read_text())
        m = json.loads((out_dir / "seed_merged" / "stub" / "provenance_eval.json").read_text())
        mi = json.loads((out_dir / "seed_merged" / "stub" / "identity_eval.json").read_text())
        assert m["rows"] == a["rows"] and m["summary"] == a["summary"], "K=1 merge changed rows"
        assert m["seeds"] == [0] and mi["seeds"] == [0], (m["seeds"], mi["seeds"])
    check("merge_seeds: every eval_all field classified; K=1 reproduces the input",
          t_merge_seeds)

    def t_gallery():
        # Reads the JSON eval_all just wrote, re-renders those samples and
        # lays out real | coarse | one column per checkpoint.
        with _patched(**patches):
            g = actor_gallery(["stub_a.pt", "stub_b.pt"], "stub_data",
                              str(out_dir / "fused_ident.json"),
                              str(out_dir / "gallery.png"), labels=["A", "B"],
                              n=4, category="all", num_inference_steps=2, cfg=cfg,
                              crop_px=32)
        assert g["n"] >= 1, g
        img = cv2.imread(str(out_dir / "gallery.png"))
        assert img is not None and img.shape[1] == 32 * 4, None if img is None else img.shape
        assert img.shape[0] == 18 + 32 * g["n"], img.shape
        lifts = [p["lift"] for p in g["picks"]]
        assert lifts == sorted(lifts), lifts            # worst first
    check("actor_gallery: worst actors first, one column per checkpoint", t_gallery)

    def t_ident():
        with _patched(**patches):
            r = eval_identity("stub.pt", "stub_data", str(out_dir / "ident.json"),
                              n_samples=3, min_identity_box=8,
                              num_inference_steps=2, cfg=cfg)
        assert r["n_actors"] > 0, "no actors compared -- check the synthetic scene"
        for k in ("identity_margin", "ceiling", "ceiling_usable", "median_box_px",
                  "actor_psnr_model", "actor_psnr_coarse", "actor_psnr_lift",
                  "actor_lpips_model", "actor_percep_lift"):
            assert k in r["summary"]["all"], k
        # norm must be suppressed whenever the ceiling is not usable -- that
        # gate is the whole point of the change, and printing 1.20 from
        # 0.024/0.020 (job 63445461) is what it exists to prevent.
        a = r["summary"]["all"]
        if not a["ceiling_usable"]:
            assert a["identity_margin_norm"] is None, \
                "norm reported despite an unusable ceiling"
    check("eval_identity end to end (per-actor comparisons + controls)", t_ident)

    def t_export():
        with _patched(**patches):
            coco = export_views("stub.pt", "stub.jpg", str(out_dir / "views"),
                                [-12.0, 0.0, 12.0], num_inference_steps=2, cfg=cfg)
        assert len(coco["images"]) == 3
        for im in coco["images"]:
            assert (out_dir / "views" / im["file_name"]).exists()
        for ann in coco["annotations"]:
            assert ann["image_id"] < 3 and len(ann["bbox"]) == 4
    check("export_views end to end (images on disk + COCO annotations)", t_export)

    # 8. Counterfactual edit, including the seg-channel relabel.
    def t_edit():
        ids = [int(a["instance_id"]) for a in assets.actors]
        assert ids, "synthetic scene produced no actors"
        edited = apply_edit(assets, f"remove:{ids[0]}")
        assert len(edited.actors) == len(assets.actors) - 1
        assert not np.array_equal(edited.parsed["label_map"], assets.parsed["label_map"]),             "remove did not relabel the actor's footprint in the seg channel"
        bg_ids = assets.background.get("instance_ids")
        assert bg_ids is not None and (bg_ids == ids[0]).any(), \
            "the actor's own pixels were not lifted with its instance id"
        assert not (edited.background["instance_ids"] == ids[0]).any(), \
            "remove left the actor's observed points behind (a ghost)"
        _c, _h, inst_after, _s, _g = render_provenance(edited, CameraMove())
        assert not (inst_after == ids[0]).any(), "removed actor still owns pixels"
        moved = apply_edit(assets, f"move:{ids[0]}:1,0,2")
        assert len(moved.actors) == len(assets.actors)
        mine = assets.background["instance_ids"] == ids[0]
        shift = (moved.background["point_cloud"][mine]
                 - assets.background["point_cloud"][mine])
        assert np.allclose(shift, [1.0, 0.0, 2.0]), "move did not carry the actor's points"
        dup = apply_edit(assets, f"duplicate:{ids[0]}:2,0,0")
        assert len(dup.actors) == len(assets.actors) + 1
        assert (dup.background["instance_ids"] == ids[0] + 10000).sum() == mine.sum()
    check("apply_edit: remove/move/duplicate carry the actor's own points", t_edit)

    def t_orbit_pivot():
        # A true orbit keeps the actors in frame where an in-place turn loses them.
        px, pz = _orbit_pivot(assets)
        ids = {int(a["instance_id"]) for a in assets.actors}
        seen_orbit = seen_turn = 0
        for th in (-40.0, 40.0):
            _c, _h, i1, _s, _g = render_provenance(assets, CameraMove.orbit_about(th, px, pz))
            _c, _h, i2, _s, _g = render_provenance(assets, CameraMove(yaw_right_deg=th))
            seen_orbit += len(ids & set(np.unique(i1).tolist()))
            seen_turn += len(ids & set(np.unique(i2).tolist()))
        assert seen_orbit >= seen_turn and seen_orbit > 0, (seen_orbit, seen_turn)
    check("orbit about the actors keeps them in view", t_orbit_pivot)

    def t_render_outside():
        # outside must be a subset of hole, disjoint from sky, and empty at a
        # zero move (every ray is inside the frustum it came from).
        _c, hole, _i, sky, _g, outside = render_provenance(
            assets, CameraMove(yaw_right_deg=50.0), with_outside=True)
        hb, sb, ob = hole.astype(bool), sky.astype(bool), outside.astype(bool)
        assert not (ob & ~hb).any(), "outside escapes the hole mask"
        assert not (ob & sb).any(), "outside overlaps sky"
        assert ob.mean() > 0.2, f"a 50 deg turn left only {ob.mean():.3f} outside"
        *_r, o0 = render_provenance(assets, CameraMove(), with_outside=True)
        assert not o0.any(), "zero move has pixels outside its own frustum"
    check("outside stratum: subset of hole, disjoint from sky, grows with the turn",
          t_render_outside)

    def t_stepped():
        # One stepped 60-degree move: every step generated, the grown scene
        # really is fed forward (later steps see fewer holes than a one-shot
        # render of the same camera), and a small move stays one-shot.
        move = CameraMove.orbit_about(60.0, *_orbit_pivot(assets))
        path = move.path(20.0, 4.0)
        with _patched(**patches):
            frames, grown = generate_along_path(fake_bundle, assets, path, 2,
                                                lift_last=True)
        assert len(frames) == len(path) >= 3, (len(frames), len(path))
        for fr in frames:
            _require_hwc3(fr["image"], "stepped frame", cfg)
        _c, h_one, *_r = render_provenance(assets, move)
        _c, h_grown, *_r = render_provenance(grown, move)
        assert h_grown.mean() < h_one.mean() - 0.05, (h_one.mean(), h_grown.mean())
        assert len(assets.background["point_cloud"]) < len(grown.background["point_cloud"])
        with _patched(**patches):
            _img, _u, n_small = generate_view_progressive(
                fake_bundle, assets, SELFTEST_MOVE_2, 20.0, 4.0, 2)
            img, _u, n_big = generate_view_progressive(fake_bundle, assets, move,
                                                       20.0, 4.0, 2)
        assert n_small == 1 and n_big == len(path)
        _require_hwc3(img, "progressive output", cfg)
    check("stepped generation feeds each view forward; small moves stay one-shot",
          t_stepped)

    def t_eval_stepped():
        # eval_provenance end to end with --max_step_deg: new columns present,
        # turn bins in the summary, step counts recorded.
        with _patched(**patches):
            res = eval_provenance("fake.pt", "unused", str(out_dir / "prov_stepped.json"),
                                  n_samples=2, num_inference_steps=2, cfg=cfg,
                                  max_step_deg=5.0)
        r0 = res["rows"][0]
        for k in ("outside_frac", "inside_frac", "lpips_outside", "gen_steps"):
            assert k in r0, f"row lacks {k}"
        assert r0["gen_steps"] >= 2, r0["gen_steps"]
        assert any(k.startswith("turn_") for k in res["summary"]), "no turn bins"
        assert res["max_step_deg"] == 5.0
    check("eval_provenance --max_step_deg: stepped, split strata, turn bins",
          t_eval_stepped)

    def t_orbit_stepped():
        with _patched(**patches):
            orbit("fake.pt", "unused.png", str(out_dir / "orbit_stepped.png"),
                  max_yaw=60.0, steps=5, num_inference_steps=2, cfg=cfg,
                  max_step_deg=20.0)
        assert (out_dir / "orbit_stepped.png").is_file()
    check("orbit --max_step_deg writes the stepped strip", t_orbit_stepped)

    log.info("")
    if failures:
        log.error(f"SELFTEST FAILED: {len(failures)} of "
                  f"{len(checks) + len(failures)} checks")
        for label, e in failures:
            log.error(f"  - {label}: {type(e).__name__}: {e}")
        return 1
    log.info(f"SELFTEST PASSED: {len(checks)} checks, no GPU, no model download.")
    log.info("This covers array plumbing only -- it says nothing about quality.")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def _add_depth_calibration(p, lead: str):
    """--depth_ruler / --depth_global_scale: Config.real_depth_ruler_m and
    real_depth_global_scale (SceneParser.calibrate_depth)."""
    p.add_argument("--depth_ruler", type=float, default=None, metavar="M",
                   help=lead + "people as rulers -- scale predicted depth so the median "
                        "standing person is M metres tall (Config.real_depth_ruler_m)")
    p.add_argument("--depth_global_scale", type=float, default=None, metavar="S",
                   help=lead + "divide predicted depth by S, the depth model's median "
                        "scale on the training towns (Config.real_depth_global_scale)")


def _add_common(p, needs_data=False, needs_image=False, checkpoint_required=True):
    p.add_argument("--checkpoint", required=checkpoint_required, default=None)
    if needs_data:
        p.add_argument("--data_dir", required=True)
    if needs_image:
        # Optional now. Without it, the scene comes from a CARLA val sample --
        # see resolve_scene. That keeps the figure commands runnable on a
        # cluster with no photo staged (job 63445461 skipped all three), while
        # keeping the distinction between the two sources explicit in the logs
        # and in the exported metadata.
        p.add_argument("--image", default=None,
                       help="A real street photograph. Omit to use a CARLA val "
                            "sample via --data_dir/--sample_index instead")
        p.add_argument("--camera_height", type=float, default=None,
                       help="With --image: metres above the ground the photo was "
                            "taken from (hand-held: ~1.5). Rescales the predicted "
                            "depth to it (Config.real_camera_height_m); without it "
                            "the depth model's own scale is used")
        p.add_argument("--data_dir", default=None,
                       help="Used only when --image is omitted")
        p.add_argument("--sample_index", type=int, default=-1,
                       help="Which --split sample to use when --image is omitted. "
                            "Negative (the default) picks the CROWDIEST one, "
                            "preferring frames that contain people -- index 0 "
                            "happens to be an empty road")
    if needs_data or needs_image:
        p.add_argument("--split", default="val", choices=["val", "test"],
                       help="Held-out split: val = Config.val_towns, test = "
                            "Config.test_towns. Thesis numbers come from test")
    p.add_argument("--pretrained_model", default=None)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    p.add_argument("--guidance_scale", type=float, default=None,
                   help="Override the classifier-free-guidance scale. Measure it "
                        "with pipeline2_controlnet.py cfg_sweep before choosing")
    p.add_argument("--known_blend", type=float, default=None,
                   help="Override RePaint-style known-region compositing strength")
    # 2026-10-19. Off (None) by default: the two-branch sampler, as before.
    p.add_argument("--actor_guidance", type=_actor_guidance_arg, default=None,
                   help="Compositional only: a SEPARATE classifier-free guidance "
                        "scale for the actor-token stream (three-branch sampling "
                        "in _run_sample). In distribution only for checkpoints "
                        "trained with actor_dropout_p > 0. Default: off. Recorded "
                        "in the result JSONs; ignored, with a warning, on controlnet")
    p.add_argument("--no_ema", action="store_true",
                   help="Evaluate the RAW checkpoint weights instead of the EMA "
                        "shadow. Both trainers select best.pt under EMA, so this "
                        "is an ablation, not a neutral choice -- the status is "
                        "recorded in every result JSON either way")
    p.add_argument("--allow_ema_mismatch", action="store_true",
                   help="Continue even if the EMA shadow could not be applied. "
                        "Off by default: a mismatch means the numbers describe a "
                        "model the checkpoint never represented, and nothing in "
                        "the output would look wrong")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Provenance layer for the ControlNet backend: "
                    "disocclusion-stratified evaluation, cross-view actor identity, "
                    "annotation-free labelled novel views, and counterfactual edits."
    )
    sub = ap.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("eval_provenance",
                       help="Headline table: fidelity split by pixel provenance, "
                            "with the coarse render as a do-nothing control")
    _add_common(p, needs_data=True)
    p.add_argument("--n_samples", type=int, default=100)
    p.add_argument("--output", default="provenance_eval.json")
    p.add_argument("--max_step_deg", type=float, default=0.0,
                   help="Generate each view in steps of at most this many degrees, "
                        "feeding every step back into the scene (0 = one shot, the "
                        "behaviour of every earlier result). 20 is the suggested "
                        "value for 40-60 deg moves")
    p.add_argument("--max_step_m", type=float, default=4.0,
                   help="With --max_step_deg: also cap each step's camera travel")

    p = sub.add_parser("eval_amodal",
                       help="Per-actor quality split by what the SOURCE photo showed: "
                            "observed / occluded (behind something) / unseen. Needs a "
                            "dataset collected by amodal_capture.py")
    _add_common(p, needs_data=True)
    p.add_argument("--n_samples", type=int, default=0, help="0 = the whole split")
    p.add_argument("--output", default="amodal_eval.json")

    p = sub.add_parser("coarse_amodal",
                       help="eval_amodal on the COARSE RENDER alone -- no checkpoint, no "
                            "diffusion, minutes -- with or without an amodal person completer "
                            "(the amodal front-end's check; pair two runs with compare_amodal)")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--amodal_completer", default=None,
                   help="a completer from amodal_completer.py; omit for today's front-end")
    p.add_argument("--oracle", default=None, choices=AMODAL_ORACLES,
                   help="replace the completer's output with ground truth for every person "
                        "who has it: the true whole-body mask (mask), the true mask and "
                        "hidden colours (mask_rgb), or mask_rgb outside `allowed` too "
                        "(mask_rgb_free: what that rule costs; a zero move is no longer "
                        "unchanged). Needs --amodal_completer")
    p.add_argument("--n_samples", type=int, default=0, help="0 = the whole split")
    p.add_argument("--output", default="amodal_coarse.json")

    p = sub.add_parser("inspect_geometry",
                       help="where the ESTIMATED scene (Depth Anything + Mask2Former) goes "
                            "wrong against the same frames' ground truth: depth scale, label "
                            "IoU, people / vehicles found and misplaced, coarse renders. CPU "
                            "plus the estimators; minutes with a warm --geometry_cache")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--n_samples", type=int, default=200, help="0 = the whole split")
    p.add_argument("--n_figure", type=int, default=6, help="samples in the picture grid")
    p.add_argument("--geometry_cache", default=None,
                   help="the estimator cache eval_all --geometry estimated filled")
    p.add_argument("--camera_height", type=float, default=None,
                   help="the scale_height variant's fixed camera height, metres (default: "
                        "the --fit_split median; the est rows always keep the model's scale)")
    _add_depth_calibration(p, "The scale_ruler / scale_global variants' constant "
                              "(default: fitted on --fit_split): ")
    p.add_argument("--fit_split", default=None, choices=["train"],
                   help="fit the calibrations' constants on this split first (the training "
                        "towns; runs the estimators there)")
    p.add_argument("--fit_n", type=int, default=300,
                   help="samples for --fit_split, spread evenly over the split")
    p.add_argument("--no_variants", action="store_true",
                   help="skip the partial-oracle and calibration renders (as before 31 Oct)")
    p.add_argument("--edge_taus", type=_edge_taus_arg, default=GEO_EDGE_TAUS,
                   metavar="T1,T2,...",
                   help="the ruler_edge variants' --depth_edge_tau values, comma-separated "
                        f"(default {','.join(f'{t:g}' for t in GEO_EDGE_TAUS)}); 'none' = no edge "
                        "variants")
    p.add_argument("--edge_base", default="ruler", choices=GEO_EDGE_BASES,
                   help="the depth the edge variants filter: the ruler's (default: "
                        "ruler_edge<T>), the global factor's (global_edge<T>), the model's own "
                        "(est_edge<T>), or auto: whichever of the three leaves the least scale "
                        "error on the --fit_split frames")
    p.add_argument("--depth_model", default=None,
                   help="another metric depth model (HF id, a drop-in for Config.depth_model_id)")
    p.add_argument("--depth_crossfit", default=None, metavar="DIR",
                   help="depth from the fine-tuned models, cross-fitted by town "
                        "(finetune_depth.py's folder): the --fit_split frames from the folds "
                        "that never saw their towns, the inspected split from all/")
    p.add_argument("--seg_model", default=None,
                   help="another panoptic model (HF id, a drop-in for Config.seg_model_id)")
    p.add_argument("--output_dir", default="inspect_geometry")

    p = sub.add_parser("export_band",
                       help="ViewCrafter's inputs for a declared random subset: per sample "
                            "the photo and the coarse renders along the camera path, cut to "
                            "a 16:9 band of rows and resized to 576x1024, plus manifest.json")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n", type=int, default=100, help="samples drawn (0 = the whole split)")
    p.add_argument("--select_seed", type=int, default=2026,
                   help="seed of the subset draw; keep it to reuse the same subset")
    p.add_argument("--band", type=int, nargs=2, default=None, metavar=("Y0", "Y1"),
                   help="rows to keep (default: the centred 16:9 band)")
    p.add_argument("--amodal_completer", default=None,
                   help="render with this person completer (match the models compared)")
    p.add_argument("--frames", type=int, default=VC_FRAMES)

    p = sub.add_parser("diagnose_external",
                       help="Where an external model's images lose on the band's known "
                            "pixels: a spatial shift, a frame offset, a colour cast, or "
                            "redrawn texture -- plus an image grid. CPU, minutes")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--band_manifest", required=True)
    p.add_argument("--external_dir", required=True)
    p.add_argument("--output", required=True, help="JSON: per-sample rows + summary")
    p.add_argument("--grid", default=None, help="PNG grid of --n_grid samples")
    p.add_argument("--n_grid", type=int, default=6)
    p.add_argument("--max_shift", type=int, default=8, help="search radius, band pixels")

    p = sub.add_parser("real_photo",
                       help="One real photo, letterboxed, with estimated geometry: each "
                            "checkpoint's view for the declared moves, and ViewCrafter's "
                            "inputs for the same coarse renders (export_band's layout)")
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True,
                   help="all trained with the same person completer (the first one's)")
    p.add_argument("--names", nargs="+", default=None,
                   help="one per checkpoint, the output folders (default: their folders)")
    p.add_argument("--inputs_dir", required=True,
                   help="ViewCrafter's inputs; the sbatch's STAGE=generate reads them")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--camera_height", type=float, default=1.5,
                   help="metres above the ground the photo was taken from (hand-held "
                        "~1.5); 0 = the depth model's own scale")
    p.add_argument("--pivot_m", type=float, default=None,
                   help="orbit radius (default: the central person's distance)")
    p.add_argument("--frames", type=int, default=VC_FRAMES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--mixed_precision", default="no", choices=["no", "fp16", "bf16"])
    p.add_argument("--pretrained_model", default=None)

    p = sub.add_parser("real_photo_figure",
                       help="real_photo's views and an external model's in one grid, plus "
                            "how much of its own input each kept. CPU, seconds")
    p.add_argument("--inputs_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output", required=True, help="PNG; the numbers go beside it as .json")
    p.add_argument("--external_dir", default=None,
                   help="viewcrafter_band.py's outputs for --inputs_dir")
    p.add_argument("--external_name", default="viewcrafter")

    p = sub.add_parser("compare_amodal",
                       help="Paired differences (bootstrap 95%% CI) between eval_amodal "
                            "JSONs on the same split, against the first one")
    p.add_argument("results", nargs="+")
    p.add_argument("--output", default=None)

    p = sub.add_parser("eval_identity",
                       help="Does an actor stay the same actor across a large "
                            "viewpoint change? (with upper/lower/negative controls)")
    _add_common(p, needs_data=True)
    p.add_argument("--n_samples", type=int, default=100)
    p.add_argument("--min_identity_box", type=int, default=MIN_IDENTITY_BOX,
                   help=f"Skip actors whose target-view box is smaller than this on "
                        f"its LONG side (default {MIN_IDENTITY_BOX}); a short side under "
                        f"{MIN_IDENTITY_SHORT_SIDE}px is dropped regardless. Long-side "
                        f"gating keeps tall-narrow pedestrians, which short-side gating "
                        f"deleted wholesale. Raise it if CEILING stays below "
                        f"{MIN_IDENTITY_CEILING}")
    p.add_argument("--output", default="identity_eval.json")

    p = sub.add_parser("export_views",
                       help="One photo -> N novel views + geometry-derived COCO labels")
    _add_common(p, needs_image=True)
    p.add_argument("--output_dir", default="./exported_views")
    p.add_argument("--yaws", type=float, nargs="+",
                   default=[-60, -40, -20, 0, 20, 40, 60])
    p.add_argument("--pitches", type=float, nargs="+", default=None,
                   help="One value (applied to all) or one per --yaws entry")
    p.add_argument("--height", type=float, default=1.5)

    p = sub.add_parser("edit_scene",
                       help="Counterfactual: remove/move/duplicate an actor, "
                            "re-render the same novel view, diff the result")
    _add_common(p, needs_image=True)
    p.add_argument("--edit", required=True,
                   help="remove:<id> | move:<id>:dx,dy,dz | duplicate:<id>:dx,dy,dz")
    p.add_argument("--output", default="edit_scene.png")
    p.add_argument("--delta_pitch", type=float, default=0.0, help="degrees, + = tilt DOWN")
    p.add_argument("--delta_yaw", type=float, default=40.0, help="degrees, + = turn right")
    p.add_argument("--delta_height", type=float, default=1.5, help="metres, + = up")

    p = sub.add_parser(
        "selftest",
        help="Run every command end to end with the network stubbed out: no GPU, "
             "no model download, no dataset, seconds. Catches array/shape/device "
             "plumbing bugs before they cost a queue slot. Run before every submit")
    p.add_argument("--output_dir", default=None,
                   help="Where to write the throwaway artifacts (default: a temp dir)")

    p = sub.add_parser(
        "summarize",
        help="Print the cross-backend ablation table from the JSONs both "
             "backends' eval runs wrote. No GPU, no model, seconds")
    p.add_argument("--results_root", required=True,
                   help="Directory containing <backend>/provenance_eval.json")
    p.add_argument("--output", default=None, help="Optional combined JSON")

    p = sub.add_parser(
        "eval_all",
        help="eval_provenance + eval_identity in ONE sampling pass. Same metrics, "
             "same JSONs, roughly half the GPU time -- the two commands were "
             "generating identical images twice")
    _add_common(p, needs_data=True, checkpoint_required=False)
    p.add_argument("--band_manifest", default=None,
                   help="An export_band manifest.json: score only its samples, on its "
                        "band of rows (the ViewCrafter comparison)")
    p.add_argument("--external_dir", default=None,
                   help="Score <dir>/<sample>.png (an external model's output, e.g. "
                        "viewcrafter_band.py) instead of sampling --checkpoint. Needs "
                        "--band_manifest")
    p.add_argument("--external_name", default="viewcrafter",
                   help="Backend name recorded for --external_dir")
    p.add_argument("--geometry", default="gt", choices=["gt", "estimated"],
                   help="Lift the source photo from CARLA's ground truth (gt: every result "
                        "before 2026-10-28) or from the estimators a real photo gets "
                        "(estimated: Depth Anything + Mask2Former). The scored actors are "
                        "the ground truth's either way, so the two pair in compare")
    p.add_argument("--geometry_cache", default=None,
                   help="With --geometry estimated: keep the estimators' maps here, so "
                        "every backend and seed sees the same scene, estimated once")
    p.add_argument("--camera_height", type=float, default=None,
                   help="With --geometry estimated: rescale predicted depth so the fitted "
                        "ground lies this far below the camera, metres (default: the depth "
                        "model's own scale)")
    _add_depth_calibration(p, "With --geometry estimated: ")
    p.add_argument("--depth_edge_tau", type=float, default=None, metavar="TAU",
                   help="With --geometry estimated: leave the pixels on a depth edge -- inverse "
                        "depth spanning more than TAU 1/m within 5 x 5 px -- out of the lifted "
                        "scene, so they leave holes instead of smears (Config.real_depth_edge_tau; "
                        "inspect_geometry --edge_taus compares values)")
    p.add_argument("--depth_crossfit", default=None, metavar="DIR",
                   help="With --geometry estimated: depth from the model fine-tuned on the "
                        "training towns, cross-fitted by town (finetune_depth.py's folder; "
                        "Config.depth_crossfit_dir): each frame from the fold that never saw "
                        "its town, val / test frames from all/")
    p.add_argument("--n_samples", type=int, default=0,
                   help="0 = the whole split (default). A cap keeps the FIRST n "
                        "by name, which drops the latest-collected samples")
    p.add_argument("--min_identity_box", type=int, default=MIN_IDENTITY_BOX)
    p.add_argument("--seed", type=int, default=0,
                   help="Sampler noise seed, the same for every sample and both "
                        "backends (default 0 = every earlier result). Run once per "
                        "seed into separate roots, then merge_seeds")
    p.add_argument("--out_provenance", default="provenance_eval.json")
    p.add_argument("--out_identity", default="identity_eval.json")
    p.add_argument("--max_step_deg", type=float, default=0.0,
                   help="Generate each view in steps of at most this many degrees, "
                        "feeding every step back into the scene (0 = one shot, the "
                        "behaviour of every earlier result). 20 is the suggested "
                        "value for 40-60 deg moves")
    p.add_argument("--max_step_m", type=float, default=4.0,
                   help="With --max_step_deg: also cap each step's camera travel")

    p = sub.add_parser(
        "sweep",
        help="Score a grid of INFERENCE-time settings (guidance scale, "
             "known_blend) on one fixed subset. These are free -- anything it "
             "finds costs one eval, not a retrain. sample_guidance has never "
             "been tuned on the compositional backend")
    _add_common(p, needs_data=True)
    p.add_argument("--guidance", type=float, nargs="+",
                   default=[1.0, 2.0, 3.0, 5.0, 7.0])
    p.add_argument("--known_blends", type=float, nargs="+", default=None,
                   help="known-region compositing strengths (0 = off, 1 = the "
                        "coarse render's known cells pinned); both backends")
    p.add_argument("--actor_guidances", type=_actor_guidance_arg, nargs="+",
                   default=None,
                   help="Compositional only (2026-10-19): actor-token guidance "
                        "scales as a third grid axis; 'none' = off (the two-branch "
                        "sampler), so `none 3 5` keeps the baseline in the grid. "
                        "Default: off only. Ignored on controlnet")
    p.add_argument("--n_samples", type=int, default=64,
                   help="Per cell. 64 resolves a P-LIFT difference of ~0.012 "
                        "at 95%% -- see the MDE line compare prints")
    p.add_argument("--output", default="sweep.json")

    p = sub.add_parser(
        "eps_by_t",
        help="Teacher-forced noise-prediction error PER TIMESTEP for one or more "
             "checkpoints on the same frames and noise (paired against the first). "
             "Tests whether min-SNR weighting left the method's final denoising "
             "steps under-trained. GPU, ~10-20 min at 200 frames")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--labels", nargs="*", default=None,
                   help="names for --checkpoints (default: <dir>/<file stem>)")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--n_samples", type=int, default=200, help="frames (0 = whole split)")
    p.add_argument("--timesteps", type=int, nargs="+", default=list(EPS_T_DEFAULT))
    p.add_argument("--guidance_scale", type=float, default=None,
                   help="for the 'guided' rows (default: each checkpoint's own, 3.0)")
    p.add_argument("--output", default="eps_by_t.json")
    p.add_argument("--pretrained_model", default=None)
    p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--allow_ema_mismatch", action="store_true")

    sub.add_parser(
        "check_contracts",
        help="Verify every cross-module dependency this file declares "
             "(signatures + return annotations). No GPU, no model, ~2s. Run it "
             "before any job, and after any sync")

    p = sub.add_parser(
        "actor_gallery",
        help="Re-render the actors an eval scored worst/best and lay out real | "
             "coarse | each checkpoint, one row per actor. GPU, minutes")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--labels", nargs="*", default=None,
                   help="column names for --checkpoints (default: their dir names)")
    p.add_argument("--identity_json", required=True,
                   help="identity_eval.json from eval_all; picks come from it")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--category", default="person", choices=["person", "vehicle", "all"])
    p.add_argument("--which", default="worst", choices=["worst", "best", "random"])
    p.add_argument("--output", default="actor_gallery.png")
    p.add_argument("--pretrained_model", default=None)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    # 2026-10-19: re-render what the eval scored -- the same seed, and each
    # column's own actor guidance ('none' = off; one value per checkpoint).
    p.add_argument("--seed", type=int, default=0,
                   help="the eval_all --seed the identity JSON was scored with")
    p.add_argument("--actor_guidances", type=_actor_guidance_arg, nargs="*",
                   default=None,
                   help="one per --checkpoints ('none' = off); default all off")

    p = sub.add_parser(
        "merge_seeds",
        help="Average eval_all results over sampler seeds: one results root per "
             "seed in, one merged root out (per-sample means of the "
             "generation-dependent fields, summaries recomputed). The merged "
             "root is a drop-in for compare. No GPU, seconds")
    p.add_argument("--roots", nargs="+", required=True,
                   help="results roots, one per seed (each holds <backend>/*.json)")
    p.add_argument("--backends", nargs="+", required=True)
    p.add_argument("--out_root", required=True)

    p = sub.add_parser(
        "compare",
        help="Paired head-to-head between two backends on the samples they BOTH "
             "scored: mean difference, bootstrap CI, win rate, and whether the "
             "advantage grows with camera delta. No GPU, seconds")
    p.add_argument("--results_root", required=True)
    p.add_argument("--backend_a", default="compositional")
    p.add_argument("--backend_b", default="controlnet")
    p.add_argument("--results_root_b", default=None,
                   help="read backend_b from this root instead (the same model under "
                        "estimated vs ground-truth geometry)")
    p.add_argument("--output", default=None)

    p = sub.add_parser(
        "plan_compares",
        help="Validate backend names and print the paired comparisons a "
             "provenance job runs, one 'a b filename' line each (a minus b). "
             "Exits non-zero on a bad name. No GPU, seconds")
    p.add_argument("--method", default="compositional",
                   help="the reference compositional run (the job's METHOD)")
    p.add_argument("--backends", nargs="+", required=True)

    p = sub.add_parser("orbit", help="Sweep to +/- max_yaw and write the strip figure")
    _add_common(p, needs_image=True)
    p.add_argument("--output", default="orbit.png")
    p.add_argument("--max_yaw", type=float, default=60.0)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--pitch", type=float, default=0.0, help="degrees, + = tilt DOWN")
    p.add_argument("--height", type=float, default=1.5, help="metres, + = up")
    p.add_argument("--save_frames", action="store_true")
    p.add_argument("--in_place", action="store_true",
                   help="Turn on the spot instead of orbiting the actors (the "
                        "pre-2026-09-23 behaviour; loses the actors at large yaw)")
    p.add_argument("--max_step_deg", type=float, default=0.0,
                   help="Generate the sweep in steps of at most this many degrees "
                        "(0 = every frame one-shot from the source)")

    return ap.parse_args()


def main():
    a = parse_args()

    # Before anything that needs a checkpoint: selftest takes none.
    if a.mode == "sweep":
        # --actor_guidances is the grid axis; a lone --actor_guidance (the
        # flag every command shares) is a one-value axis.
        ags = a.actor_guidances or ([a.actor_guidance] if a.actor_guidance is not None
                                    else None)
        sweep(a.checkpoint, a.data_dir, a.output, guidance=a.guidance,
              known_blends=a.known_blends, n_samples=a.n_samples,
              num_inference_steps=a.num_inference_steps,
              mixed_precision=a.mixed_precision,
              pretrained_model=a.pretrained_model,
              use_ema=not a.no_ema, allow_ema_mismatch=a.allow_ema_mismatch,
              split=a.split, actor_guidances=ags)
        return
    if a.mode == "eps_by_t":
        eps_by_t(a.checkpoints, a.data_dir, a.output, labels=a.labels,
                 timesteps=a.timesteps, n_samples=a.n_samples,
                 mixed_precision=a.mixed_precision, pretrained_model=a.pretrained_model,
                 guidance_scale=a.guidance_scale, use_ema=not a.no_ema,
                 allow_ema_mismatch=a.allow_ema_mismatch, split=a.split)
        return
    if a.mode == "check_contracts":
        raise SystemExit(check_contracts())
    if a.mode == "selftest":
        raise SystemExit(selftest(a.output_dir))
    if a.mode == "summarize":
        summarize(a.results_root, a.output)
        return
    if a.mode == "compare":
        compare(a.results_root, a.backend_a, a.backend_b, a.output, a.results_root_b)
        return
    if a.mode == "plan_compares":
        for row in compare_plan(a.method, a.backends):
            print(" ".join(row))
        return
    if a.mode == "merge_seeds":
        merge_seeds(a.roots, a.backends, a.out_root)
        return
    if a.mode == "actor_gallery":
        actor_gallery(a.checkpoints, a.data_dir, a.identity_json, a.output,
                      labels=a.labels, n=a.n, category=a.category, which=a.which,
                      split=a.split, num_inference_steps=a.num_inference_steps,
                      mixed_precision=a.mixed_precision,
                      pretrained_model=a.pretrained_model,
                      seed=a.seed, actor_guidances=a.actor_guidances)
        return
    if a.mode == "compare_amodal":
        compare_amodal(a.results, a.output)
        return
    if a.mode == "coarse_amodal":
        eval_amodal(None, a.data_dir, a.output, n_samples=a.n_samples, split=a.split,
                    coarse_only=True, amodal_completer=a.amodal_completer, oracle=a.oracle)
        return
    if a.mode == "inspect_geometry":
        inspect_geometry(a.data_dir, a.output_dir, split=a.split, n_samples=a.n_samples,
                         n_figure=a.n_figure, geometry_cache=a.geometry_cache,
                         camera_height=a.camera_height, ruler_m=a.depth_ruler,
                         global_scale=a.depth_global_scale, fit_split=a.fit_split,
                         fit_n=a.fit_n, variants=not a.no_variants,
                         depth_model=a.depth_model, seg_model=a.seg_model,
                         edge_taus=a.edge_taus, edge_base=a.edge_base,
                         depth_crossfit=a.depth_crossfit)
        return
    if a.mode == "export_band":
        export_band(a.data_dir, a.output_dir, n=a.n, select_seed=a.select_seed,
                    split=a.split, band=a.band, amodal_completer=a.amodal_completer,
                    frames=a.frames)
        return
    if a.mode == "diagnose_external":
        diagnose_external(a.data_dir, a.band_manifest, a.external_dir, a.output,
                          grid=a.grid, n_grid=a.n_grid, max_shift=a.max_shift)
        return
    if a.mode == "real_photo":
        real_photo(a.image, a.checkpoints, a.inputs_dir, a.output_dir, names=a.names,
                   camera_height=a.camera_height, pivot_m=a.pivot_m, frames=a.frames,
                   seed=a.seed, num_inference_steps=a.num_inference_steps,
                   mixed_precision=a.mixed_precision, pretrained_model=a.pretrained_model)
        return
    if a.mode == "real_photo_figure":
        real_photo_figure(a.inputs_dir, a.output_dir, a.output, external_dir=a.external_dir,
                          external_name=a.external_name)
        return
    if a.mode == "eval_all" and not (a.checkpoint or a.external_dir):
        raise SystemExit("eval_all needs --checkpoint, or --external_dir with --band_manifest")
    if a.mode == "eval_all" and a.checkpoint and a.external_dir:
        raise SystemExit("eval_all takes --checkpoint OR --external_dir, not both")

    common = dict(mixed_precision=a.mixed_precision,
                  pretrained_model=a.pretrained_model,
                  num_inference_steps=a.num_inference_steps,
                  guidance_scale=a.guidance_scale,
                  known_blend=a.known_blend,
                  use_ema=not a.no_ema,
                  allow_ema_mismatch=a.allow_ema_mismatch,
                  actor_guidance=a.actor_guidance)

    common["split"] = a.split
    calib = {k: getattr(a, f, None) for k, f in (("real_camera_height_m", "camera_height"),
                                                 ("real_depth_ruler_m", "depth_ruler"),
                                                 ("real_depth_global_scale", "depth_global_scale"),
                                                 ("real_depth_edge_tau", "depth_edge_tau"),
                                                 ("depth_crossfit_dir", "depth_crossfit"))}
    if any(v is not None for v in calib.values()):         # --image commands, eval_all
        img_cfg = Config()
        for k, v in calib.items():
            setattr(img_cfg, k, v)
        common["cfg"] = img_cfg

    if a.mode == "eval_provenance":
        eval_provenance(a.checkpoint, a.data_dir, a.output,
                        n_samples=a.n_samples, max_step_deg=a.max_step_deg,
                        max_step_m=a.max_step_m, **common)
    elif a.mode == "eval_all":
        eval_all(a.checkpoint, a.data_dir, a.out_provenance, a.out_identity,
                 n_samples=a.n_samples, min_identity_box=a.min_identity_box,
                 max_step_deg=a.max_step_deg, max_step_m=a.max_step_m,
                 seed=a.seed, band_manifest=a.band_manifest,
                 external_dir=a.external_dir, external_name=a.external_name,
                 geometry=a.geometry, geometry_cache=a.geometry_cache, **common)
    elif a.mode == "eval_amodal":
        eval_amodal(a.checkpoint, a.data_dir, a.output, n_samples=a.n_samples, **common)
    elif a.mode == "eval_identity":
        eval_identity(a.checkpoint, a.data_dir, a.output,
                      n_samples=a.n_samples,
                      min_identity_box=a.min_identity_box, **common)
    elif a.mode == "export_views":
        export_views(a.checkpoint, a.image, a.output_dir, a.yaws,
                     data_dir=a.data_dir, sample_index=a.sample_index,
                     pitches=a.pitches, height=a.height, **common)
    elif a.mode == "edit_scene":
        edit_scene(a.checkpoint, a.image, a.edit, a.output,
                   data_dir=a.data_dir, sample_index=a.sample_index,
                   delta_pitch=a.delta_pitch, delta_yaw=a.delta_yaw,
                   delta_height=a.delta_height, **common)
    elif a.mode == "orbit":
        orbit(a.checkpoint, a.image, a.output,
              data_dir=a.data_dir, sample_index=a.sample_index,
              max_yaw=a.max_yaw, steps=a.steps,
              pitch=a.pitch, height=a.height, save_frames=a.save_frames,
              in_place=a.in_place, max_step_deg=a.max_step_deg, **common)


if __name__ == "__main__":
    main()
