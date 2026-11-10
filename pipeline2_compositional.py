"""
Pipeline 2, compositional / cycle-consistent backbone  ("SceneLift-C")
=====================================================================
A THIRD refinement backend, sibling to pipeline2_controlnet.py. Same
upstream as everything else in this project (CARLA collection,
CARLADataset, SceneParser / PersonModule / VehicleModule /
BackgroundModule / SceneGraph / CoarseRenderer via CoarseBatchBuilder,
the on-disk coarse-render cache, the frozen SD1.5 VAE+UNet, the UNet LoRA
adapter). Only what happens AFTER the coarse render is different -- again
a model swap, not a pipeline rewrite.

WHY A THIRD BACKEND
-------------------
pipeline2_controlnet.py plateaued the same way across ~290 epochs and 3
loss configurations: the same generic hallucinated "downtown" layout for
every validation input. The delta-sensitivity probe and the ControlNet
residual check BOTH came back positive -- neither conditioning path is
dead -- and even a rank-16 UNet LoRA (still climbing at epoch 200) hasn't
moved the sample grid. The remaining explanation is structural: a single
monolithic ControlNet on a flat coarse render, trained only to regress
one CARLA target view under an averaged noise-MSE, has no pressure to do
anything other than paint a plausible street.

This backend attacks that structurally, using the ONE asset this project
has that none of the reviewed NVS papers (SAMPLING / SplatDiff /
PointmapDiff / Multimodal-NVS / AnySplat / Wonder3D) have: an explicit,
per-instance scene graph of amodal 3D objects. Four deliberately
non-paper ideas, combined:

  (A) Amodal per-object appearance codes (AmodalAssetEncoder). Each actor
      (person / vehicle) in the source frame is encoded ONCE, from its
      source crop + coarse pose, into a small set of tokens meant to
      stand for that object's WHOLE appearance -- not just its visible
      pixels. The same code is used to render that actor into any target
      view, so cross-view identity is structural, not something a video
      prior is asked to preserve. (Contrast Wonder3D: isolated objects on
      a white background, never composited into a scene under occlusion.)

  (B) Scene-graph-conditioned composition (SceneComposer). Instead of one
      flat conditioning image, the diffusion UNet's cross-attention
      sequence is assembled compositionally: [background token, camera-
      delta tokens, then per-actor asset tokens each tagged with its
      projected target-view location and its depth-rank from
      SceneGraph.get_depth_order]. A small transformer lets the actors
      see each other before the frozen UNet does. (No reviewed paper
      conditions on a 3D scene graph; this is the layout-to-image idea
      fused with camera-consistent NVS.)

  (C) Compositional cycle + equivariance training (this file's Trainer).
      The paired-CARLA diffusion loss becomes an ANCHOR, not the whole
      diet. The main pressure is self-supervised and geometric:
        identity     G(A, delta=0)            approx  A
        inverse      G(G(A, +delta), -delta)  approx  A   (co-visible part)
        composition  G(G(A, d1), d2)          approx  G(A, d1 compose d2)
      These run with the ControlNet spatial residuals ZEROED, so viewpoint
      can only flow through the compositional token stream -- which is
      exactly the path at risk of being ignored. Because none of the
      three needs a ground-truth target view, they also train on UNPAIRED
      REAL street photos (RealStreetDataset), directly attacking this
      project's stated core limitation ("no real training data").

  (D) Calibrated uncertainty (UncertaintyHead). A per-pixel log-variance
      head, trained with a beta-NLL against the CARLA target where one
      exists, so the model reports what it KNOWS vs. what it INVENTED.
      eval_perception reports AUSE, a sparsification metric none of the
      six papers use.

Framing (for the write-up, not code): eval_perception runs a frozen
off-the-shelf detector on generated vs. real novel views and reports
detection consistency -- repositioning the contribution from "lower FID"
to "3D-consistent enough to be useful for downstream perception".

Install:
  pip install diffusers accelerate peft
  # eval_perception additionally wants torchvision detection weights
  # (downloaded on first use; pre-cache on a login node if compute nodes
  # are offline).

Usage:
  # Train (CARLA anchor only -- no real images needed to start)
  python pipeline2_compositional.py train --data_dir ./carla_data \\
      --output_dir ./checkpoints_comp

  # Train with the unpaired-real stream too
  python pipeline2_compositional.py train --data_dir ./carla_data \\
      --output_dir ./checkpoints_comp --real_dir ./real_street

  # Resume
  python pipeline2_compositional.py train --data_dir ./carla_data \\
      --output_dir ./checkpoints_comp --resume ./checkpoints_comp/checkpoint_epoch0010.pt

  # Falsifiable anti-plateau check: does the compositional conditioning
  # actually behave compositionally? (no retraining)
  python pipeline2_compositional.py probe_equivariance --checkpoint ./checkpoints_comp/best.pt \\
      --data_dir ./carla_data

  # Perception-consistency eval + uncertainty calibration (AUSE)
  python pipeline2_compositional.py eval_perception --checkpoint ./checkpoints_comp/best.pt \\
      --data_dir ./carla_data

  # Single-image inference (novel view + uncertainty map)
  python pipeline2_compositional.py infer --checkpoint ./checkpoints_comp/best.pt \\
      --image street.jpg --delta_pitch 10 --delta_yaw 30 --delta_height 1

NOTE on testing: like pipeline2_controlnet.py's first version, this file
was written WITHOUT a live diffusers/GPU environment to run it against.
The diffusers calls mirror pipeline2_controlnet.py's already-working
usage exactly (same controlnet(...)/unet(...) signatures, same
add_noise/alphas_cumprod/prediction_type handling, same
accelerator/autocast/checkpoint pattern). What is genuinely NEW and
unproven here is the compositional conditioning path, the cycle /
equivariance losses, and the real-image stream -- treat the first run as
a smoke test: --num_epochs 3, then read probe_equivariance and the sample
grid before committing to a long run. The decode-based loss terms
(cycle-pixel, NLL) are gated to run every --heavy_every steps so a first
run isn't dominated by VAE decodes.

Author: Vishnu
"""

import os
import json
import math
import time
import glob
import random
import hashlib
import argparse
import logging
import contextlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from diffusers import ControlNetModel, UniPCMultistepScheduler
from accelerate import Accelerator
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from pipeline2_carla_v2 import (
    Config,
    apply_saved_frontend,
    enable_amodal_completer,
    check_resume_frontend,
    CARLADataset,
    Pipeline2,
    CoarseBatchBuilder,
    CoarseRenderer,
    BackgroundModule,
    CameraMove,
    DELTA_DIM,
    check_delta_dim,
    unique_tmp_suffix,
    PerceptualLoss,       # VGG16 relu1_2/2_2/3_3 feature loss, [-1,1] inputs
)
# Reuse the frozen-SD loader, the LoRA helper, the VAE-latent cache and the
# conditioning-image builder from the ControlNet backend verbatim -- they
# are backend-agnostic and already proven on Sol.
from pipeline2_controlnet import (
    DEFAULT_PRETRAINED_MODEL,
    CONDITIONING_CHANNELS,
    load_frozen_sd,
    add_unet_lora,
    unfreeze_unet_up_blocks,
    VAELatentCache,
    build_conditioning_image,
    # One definition for both backends (2026-09-28): they share the latent
    # cache (so the flip key) and the ControlNet baseline is selected by this
    # backend's best.pt rule. The bodies moved unchanged.
    FLIP_KEY_SUFFIX,
    sharpness_ratio,
    selection_score,
    psnr,
    # The coarse render's latents + soft known mask, for blend_known: the same
    # anchor ControlNet's known_blend uses, so both backends blend alike.
    build_known_anchor,
)

# Amodal ground truth (paper-plan option 3) -- numpy + cv2 only. Collected by
# amodal_capture.py; read here only when a run is given --amodal_dir.
from amodal_data import (AMODAL_FILE, AmodalGate, load_amodal, encoder_target,
                         target_view_composite, target_view_target, hidden_fraction)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCENE_SCALE_M = 20.0                       # rough normaliser for 3D positions
CROP_RES = 64                             # actor crop side fed to the asset encoder
# FLIP_KEY_SUFFIX (imported above) is appended to a sample's name for rows
# that _flip_aug mirrored, so the VAE-latent cache stores and serves a
# SEPARATE latent for the mirrored target. See _flip_aug for job 63750583.


# ─────────────────────────────────────────────────────────────────────────────
#  LOCAL CONFIG  (keeps pipeline2_carla_v2.Config untouched -- no cross-file
#  drift, no sbatch config-sanity-check to update beyond adding this file)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SLConfig:
    # Token layout for SceneComposer
    max_actors:      int = 10
    n_tok_bg:        int = 1
    n_tok_delta:     int = 2
    n_tok_actor:     int = 3
    composer_depth:  int = 3
    composer_heads:  int = 8

    # Loss weights
    w_anchor:   float = 1.0      # paired CARLA diffusion loss (epsilon-MSE)
    w_identity: float = 0.5      # G(A, 0) ~= A
    w_inverse:  float = 0.5      # G(G(A,+d), -d) ~= A
    # w_compose 0.5 -> 0.05. Job 62970486 (100 epochs): train_equiv ROSE
    # 0.076 -> 0.283 (3.7x) over the run and then sat there, ending as
    # **58% of train_total** while the anchor -- the only term tied to
    # ground truth -- was 18%. Rising is arguably correct behaviour (as the
    # model stops being trivially delta-invariant, the sequential and
    # one-shot paths genuinely diverge), but it compares two MODEL outputs
    # with no ground-truth anchor, so its cheapest minimiser is to make G
    # delta-invariant again -- i.e. at this weight it is an active pull
    # BACK toward the mode collapse the run just escaped. This is the same
    # failure as the ControlNet backend's lambda_recon=0.5: an uncalibrated
    # auxiliary term dominating the real objective.
    w_compose:  float = 0.05
    w_adv:      float = 0.1      # generator-side realism (real stream only)
    w_nll:      float = 0.05     # uncertainty beta-NLL (CARLA only, gated)
    # Pixel-space anchor (NEW, job 62970486 follow-up). Until now EVERY term
    # was latent MSE -- the model had no pixel supervision at all, which is
    # exactly the recipe for the hazy/washed-out look of epoch-100 samples.
    # These two decode the low-t x0 estimate and score it against tgt_rgb.
    # Rescaled after job 63136347 logged the raw values: percep sits at
    # ~1.32 raw vs the anchor's ~0.030, so w_percep=0.5 made it ~5.5x the
    # anchor's duty-adjusted gradient share. Third time this project has
    # shipped an uncalibrated auxiliary term (lambda_recon=0.5, w_compose=0.5,
    # now this) -- which is why train_epoch now LOGS each term's weighted
    # share of the total instead of only its raw value.
    #
    # OFF BY DEFAULT since 2026-10-03: these two terms WERE the blur. The v4
    # run (64114659, 2.0 / 0.15, 54% of the gradient budget) sampled at
    # sharpness 0.21 / 0.24 / 0.25 at epochs 5 / 10 / 15 and never recovered
    # (0.24 at epoch 100; the ControlNet baseline sits at 1.0-1.2). The
    # diagnostic 64325460 changed only these two weights (to 0) and the LR
    # schedule (constant): 1.47 / 1.55 / 1.54 at the same epochs, and the
    # blur-penalised sampled VGG distance within 2% of ControlNet at the same
    # epoch (2.10 vs 2.06 at 15). Both terms score a ONE-STEP x0 estimate,
    # which is the conditional mean -- i.e. blurry by construction -- so
    # rewarding it pulls the sampler toward the mean. Kept as switches for the
    # record; 64114659's checkpoints carry the old values in ck["slc"].
    w_pixel:    float = 0.0      # L1 on the decoded low-t x0; was 2.0 (raw ~0.067)
    w_percep:   float = 0.0      # VGG16 perceptual on the same; was 0.15 (raw ~1.32)
    beta_nll:   float = 0.5      # beta-NLL exponent (0.5 avoids NLL under-fit)

    # UNet LoRA rank. OWNED HERE, not read from pipeline2_carla_v2.Config --
    # job 62954349 crashed loading a compositional checkpoint because the
    # ControlNet-backend workstream had bumped Config.unet_lora_rank 16->128
    # on Sol between training this backend's smoke test and probing it, and
    # this backend was reading that shared field. Decoupled now: the value
    # is saved into every checkpoint (via _ckpt's slc dict) and _load_bundle
    # reads the rank back FROM the checkpoint, so probe/infer/eval always
    # rebuild the exact adapter the weights expect regardless of what
    # Config says today.
    unet_lora_rank: int = 16
    # Unfreeze the UNet's up_blocks (decoder half) at their own low LR -- the
    # ControlNet baseline's other capacity lever (pipeline2_controlnet
    # unfreeze_unet_up_blocks, Config.unet_unfrozen_lr). OFF by default.
    # Provenance 64738175 (2026-10-07): the method AND its no-token ablation
    # trail ControlNet by the same margin (P-LIFT -0.068, d -1.0; KEPT
    # -0.52 dB), so the gap is the shared backbone, and this one trains 381M
    # weights (LoRA 16, up_blocks frozen) against ControlNet's 898M (LoRA 128
    # + up_blocks). Both compositional runs also went flat from ~epoch 60 and
    # stayed over-sharp (1.5 vs 1.1). --unet_lora_rank 128
    # --unfreeze_up_blocks matches the baseline's capacity. Saved in ck["slc"],
    # the weights in ck["unet_unfrozen"]; _load_bundle and resume restore both.
    unet_unfreeze_up_blocks: bool = False
    unet_unfrozen_lr: float = 1e-5        # = Config.unet_unfrozen_lr (the baseline's)

    # Schedule / gating
    heavy_every:    int = 4      # run decode-based terms (pixel, NLL) 1 step in N
    real_frac:      float = 0.5  # fraction of steps drawn from the real stream
    hole_pixel_weight: float = 0.3   # mirror Config's; anchor loss reuse
    consistency_t_max: int = 250  # cap on the sampled timestep for the
                                  # identity/equivariance/inverse terms -- see
                                  # _pred's t_max docstring (job 62917472: those
                                  # terms were flat, dominated by high-t sampling
                                  # noise, over the first 3-epoch run).
    # The three consistency terms cost ~4 of the ~6 UNet forwards per step,
    # which is why job 62970486 ran at ~20.4 min/epoch vs the ControlNet
    # backend's 5.6. Running them 1 step in N cuts the average to ~2.5
    # forwards/step for almost no signal loss (they are slow-moving
    # regularisers, not the primary objective).
    consistency_every: int = 4
    # ...and ramp their weight in over the first N epochs. Job 62970486's
    # equiv term exploded during epochs 1-6, exactly while the model was
    # still delta-invariant and the term was therefore trivially satisfiable
    # in the wrong direction. Let the anchor establish input-dependence
    # first, then start asking for consistency.
    consistency_warmup_epochs: int = 10

    # LEARNING-RATE SCHEDULE. The old code hard-wired
    # ExponentialLR(gamma=Config.lr_decay=0.95) stepped ONCE PER EPOCH, and
    # load_checkpoint restored its state across resumes. Over hundreds of
    # epochs that is catastrophic: lr = 1e-4 * 0.95^(N-1), so epoch 44 is
    # already 9x down, epoch 100 is 160x down, epoch 200 is 27,000x down
    # (3.7e-9). Job 62970486's "plateau" at ~20.9 dB from epoch 44, and job
    # 63136347's brand-new pixel/perceptual terms moving only 8%/3% over 100
    # epochs, are both explained by this and NOT by any model/loss property.
    # The sibling ControlNet backend independently hit the same bug (its LR
    # reached ~1e-25 by epoch 900). gamma=0.95/epoch is a schedule for
    # 20-50-epoch runs, not 200+.
    #   cosine      -- warmup, then cosine down to lr*lr_min_factor over
    #                  THIS RUN's epochs (never to zero). Default.
    #   constant    -- warmup then flat.
    #   exponential -- the old behaviour, kept only for reproducing old runs.
    # Stepped PER BATCH (smoother than per-epoch) and rebuilt fresh every run
    # -- see _build_lr_sched / load_checkpoint.
    # The pixel/perceptual term decodes a SINGLE-STEP x0 estimate. At
    # t=250 that estimate still carries a lot of error, so the perceptual
    # gradient is mostly measuring irreducible sampling noise -- which is
    # why job 63231002's raw_percep sat at ~1.42 for 200 epochs with a
    # healthy LR while eating ~40% of the gradient budget. Tighter than
    # consistency_t_max so decode(pred_x0) is actually close to tgt.
    pixel_t_max: int = 100

    # REAL sampled-quality eval. val_psnr_x0 was computed from _pred with NO
    # t_max, i.e. t ~ U(0,1000) -- at high t the x0 estimate is nearly pure
    # noise, so that number was an irreducible noise floor (~20.9 dB) and
    # could never move regardless of model quality. It drove four runs of
    # "plateau" conclusions. These metrics instead run the ACTUAL multi-step
    # sampler (with CFG) on a FIXED val subset and score it against tgt --
    # the same thing the sample grid shows and the only number worth
    # steering by. ~16 imgs x 20 steps is a few seconds on an A100.
    sampled_eval_every:   int = 5
    sampled_eval_images:  int = 16
    sampled_eval_steps:   int = 20
    # KNOWN-REGION BLEND AS A SECOND SCORE (2026-10-11). The sampler
    # regenerates EVERY pixel, including the ones the coarse render already
    # reprojected from the photo, so it gives back fidelity it was handed.
    # > 0 also scores the same fixed subset with blend_known (ControlNet's
    # known_blend: non-hole latent cells pinned to the coarse render's, re-noised
    # per step, clean at the end) and logs sampled_*_kb plus the coarse render's
    # own PSNR. The standard score -- and so best.pt -- is untouched, which is
    # what lets a run switch it on mid-way. Off by default: it doubles the eval.
    sampled_eval_known_blend: float = 0.0
    # ACTOR GUIDANCE AS A SECOND SCORE (2026-10-19), the same pattern: > 0 also
    # samples the fixed subset with three-branch guidance at this actor-stream
    # scale (see sample_actor_guidance), from the same seed, and logs
    # sampled_ag_*. The standard score -- and so best.pt -- is untouched, so a
    # run can switch it on mid-way. Off by default: it doubles the eval again.
    # Where the lever is inert (abl_no_actor_tokens, or a scale that reduces to
    # the standard sampler: use_actor_guidance) the pass is skipped with a
    # warning and no sampled_ag_* is logged -- it would only re-log the
    # standard score under another name (2026-10-19 review).
    sampled_eval_actor_guidance: float = 0.0

    # EMA of the trainable weights. Cheap, and the sibling ControlNet
    # backend lists CFG+EMA as its real win. Used for validation, the
    # sample grid, and best.pt.
    ema_decay: float = 0.999

    # Horizontal-flip augmentation. Job 63231002 with a live LR: raw_anchor
    # improved 22% (0.0326 -> 0.0254) while val_anchor went FLAT/slightly
    # worse -- a generalisation gap that grew from -0.001 to +0.010 over 200
    # epochs on only 4500 training scenes with 381M trainable params. A
    # mirror is geometrically EXACT for this task (negate yaw, mirror the
    # actor u coordinate and camera-space X) so it is free 2x data.
    flip_aug_p: float = 0.5

    # Runtime guard for the bug class that ruined job 63750583: an
    # augmentation changes the target IMAGE but the name-keyed VAE-latent
    # cache still serves the UNaugmented latent. On the first step of every
    # epoch the batch's targets are re-encoded fresh and correlated with what
    # the cache served; any row below this correlation stops training. A
    # consistent pair correlates at ~0.99+; an image and its mirror do not.
    latent_cache_min_corr: float = 0.9

    # best.pt selection. Job 63750583 showed sampled_vggp and sampled_psnr
    # both REWARD BLUR: the sharp epoch-400 model scored vggp 3.34 / 11.92 dB
    # while the visibly blurrier epoch-550 model scored 2.55 / 12.25 dB. A
    # regression-style distance prefers a soft average over sharp detail that
    # is slightly misplaced. So selection now multiplies vggp by
    # max(1, floor / sampled_sharp): no effect on a model at least `floor` as
    # sharp as the targets, a proportional penalty below it. sampled_sharp is
    # the generated/target ratio of Laplacian energy (1.0 = as sharp as GT).
    best_sharpness_floor: float = 0.8

    # Fraction of the fixed sampled-eval subset drawn from the LARGEST-|yaw|
    # validation samples (the rest is the first N, exactly as before). The
    # first N are all small moves, so without this nothing during training
    # shows whether 40-60 deg turns are improving and best.pt is chosen on
    # small moves alone. Reported separately as sampled_*_large / _std.
    sampled_eval_large_frac: float = 0.5

    # MATCHED ABLATIONS (proposal B2, 2026-10-01). Each switches off ONE piece
    # of the method and leaves data, recipe, epochs and selection identical,
    # so a change in the provenance numbers is attributable to that piece.
    # Saved in every checkpoint (ck["slc"]) and restored by _load_bundle, so
    # infer / probe / the provenance evaluation apply the same ablation the
    # weights were trained with; a resume refuses to switch it mid-run.
    # CLI: --ablation {none, no_actor_tokens, no_layout, no_depth_rank,
    # source_labels}. At most one may be on.
    abl_no_actor_tokens: bool = False   # composer sees [bg | camera move] only
    abl_no_layout: bool = False         # actor tokens without the target-view layout embedding
    abl_no_depth_rank: bool = False     # actor tokens without the depth-order embedding
    abl_source_labels: bool = False     # conditioning labels from the SOURCE view, not the rendered target view

    # AMODAL SUPERVISION (paper-plan option 3, 2026-10-05). Until now nothing
    # made AmodalAssetEncoder amodal: it sees only the visible crop, the pose's
    # is_occluded slot was a constant 0, and the cycle/inverse terms that were
    # supposed to force amodality denoise a lightly-noised copy of the SOURCE
    # (t <= consistency_t_max), which a camera-ignoring model passes. These
    # terms supervise it directly with simulator ground truth no real dataset
    # has: every actor re-rendered with everything in front of it removed
    # (amodal_capture.py / amodal_data.py).
    #
    # INERT unless the run is given --amodal_dir (sets amodal_on): a SEPARATE
    # dataset whose samples feed ONLY the two terms below. The anchor and every
    # other term still see exactly --data_dir, so a plain run and an amodal run
    # differ by the amodal supervision AND the extra pairs and steps it rides
    # on -- amodal_plain (below) holds those equal without the hidden parts.
    #   amod_enc  the asset CODE must reproduce the actor's whole appearance in
    #             the source view through a small training-only decoder
    #             (AmodalDecoder), hidden pixels up-weighted. Encoder-side: the
    #             information has to be IN the code.
    #   amod_tgt  the generator must USE it: the target view with one actor
    #             brought to the front (its amodal re-render pasted over the real
    #             target), that actor's region blanked to "hole" in the
    #             conditioning so its appearance can only come through its
    #             token, its depth rank set to 0. Epsilon-MSE over the FULL
    #             timestep range in latent space, masked to the actor --
    #             deliberately NOT the low-t one-step-x0 form of the cycle terms
    #             (at t <= 250 the answer is still in the noisy input, which is
    #             part of why those terms are inert) and NOT a decoded-pixel loss
    #             (job 64325460: pixel-space x0 losses were the blur).
    # amodal_cue fills pose[6] (is_occluded, constant 0 until now) with the
    # fraction of the actor's outline that touches something nearer or the
    # frame edge -- computable on real photos from estimated depth, so the
    # encoder can tell a whole actor from a cut-off one. It changes the
    # encoder input for EVERY term, so it is its own switch.
    amodal_on: bool = False
    amodal_cue: bool = False
    w_amodal_enc: float = 0.05     # first guess: check its share in the loss composition
    w_amodal_tgt: float = 0.5      # ditto
    amodal_every: int = 2          # run both terms 1 step in N
    amodal_hidden_weight: float = 3.0   # weight of hidden (never-observed) pixels vs visible
    amodal_controlnet_off: bool = False # amod_tgt without ControlNet (token-only routing)
    amodal_min_psnr: float = 24.0  # AmodalGate: re-render vs original on the visible part
    # OCCLUSION-AWARE ENCODER INPUT (2026-10-06). The plain crop is the RGB of
    # the actor's VISIBLE box: for a pedestrian whose legs are behind a car,
    # the box ends where the car begins, so the encoder never sees the car and
    # cannot tell "cut off" from "small". amodal_crop adds two channels -- the
    # actor's visible mask and "something nearer than the actor, or outside
    # the frame" -- over the visible box grown by amodal_context about its
    # centre (context_crop). Both are computable from a real photo's
    # estimated depth. Changes the encoder's first conv (3 -> 5 channels), so
    # it is its own switch, saved in the checkpoint and resume-guarded.
    amodal_crop: bool = False
    amodal_context: float = 1.4
    # VIEW-CONSISTENT CODE (2026-10-06). The pitch is "one code = the whole
    # actor, rendered into any view" (idea A). AmodalDecoder is conditioned on
    # (camera move, actor pose) and must ALSO rebuild the actor's whole
    # appearance in the TARGET view from the SOURCE code -- including parts no
    # pixel of the source photo showed. Weight of that part within amod_enc;
    # 0 = source view only.
    amodal_view_weight: float = 0.5
    # EXTRA-DATA CONTROL (2026-10-06). The amodal arm is not data-matched:
    # every amodal_every-th step it trains on one more batch, drawn from the
    # amodal pairs, so a win could be "more pictures, more steps" rather than
    # the hidden parts. amodal_plain keeps that stream, its sampler, the actor
    # amod_tgt picks, that term's pixels and weights, and the step count -- but
    # the target is the REAL target view with its own conditioning and depth
    # ranks (nothing composited, nothing blanked), and amod_enc is off. No
    # hidden-part ground truth reaches the model. Needs --amodal_dir; sbatch
    # AMODAL=data (which also turns on the occlusion-aware inputs, as AMODAL=1).
    amodal_plain: bool = False
    # How amod_tgt averages its masked error (2026-10-15). "mask" (default,
    # every run so far): over the actor's own dilated mask -- a few latent
    # cells for a typical person, so with a loss VALUE like the anchor's it
    # pushes each of those cells ~4096/mask times harder than the anchor
    # pushes a cell, and its gradient can dominate the step (and the shared
    # clip_grad_norm). Likely cause of the extra-data control's -2 dB
    # (64893406). "frame": summed over the mask, divided by ALL latent cells
    # -- the anchor's per-cell weight. The gradient table shows which is which.
    amodal_tgt_norm: str = "mask"

    # PARITY WITH THE CONTROLNET BASELINE (2026-10-15). A line-by-line read of
    # the two trainers found recipe differences the "what still differs" list
    # (consistency terms, batch, LR, tokens) never had. Each switch below
    # reproduces pipeline2_controlnet's behaviour; all OFF by default, so every
    # earlier run and checkpoint is unchanged. sbatch RECIPE=parity turns them
    # on together with the cap backbone, consistency off, batch 12 / lr 1.5e-4
    # and the baseline's LR schedule.
    #   cfg_null_image   what guidance switches off. Until now the dropout
    #                    swapped only the TOKEN sequence for null_token, once
    #                    per BATCH, and the sampler's unconditional pass kept
    #                    the ControlNet image -- so guidance amplified the
    #                    tokens alone (the method's guidance sweeps were flat).
    #                    ControlNet drops the image AND the camera, per SAMPLE,
    #                    and its unconditional pass is a zero image: guidance
    #                    then amplifies the whole conditioning, which is the
    #                    "CFG breakthrough" its run history records. On: the same
    #                    rule here (zero image + null sequence, per sample, hole
    #                    weighting uniform on dropped rows), in training and in
    #                    every sampler; validation then runs without dropout.
    #   w_recon          ControlNet's lambda_recon (0.03 there): the one-step x0
    #                    vs the coarse render's latent on KNOWN cells, weighted by
    #                    alpha_t, off for dropped rows. This backend had no term
    #                    tying seen pixels to the render (its KEPT gap).
    #   anchor_weight_norm  hole/known weights renormalised to mean 1 over the
    #                    batch (ControlNet), instead of summing to less than 1
    #                    on hole-heavy frames.
    # min-SNR (min_snr_gamma, 5 here, none in ControlNet) and the EMA decay
    # (0.999 vs 0.9995) already have their own switches; lr_schedule "cn" is
    # the baseline's base * max(cn_lr_decay**(epoch-1), cn_lr_min_frac).
    cfg_null_image: bool = False
    w_recon: float = 0.0
    anchor_weight_norm: bool = False

    # GRADIENT DIAGNOSTICS (2026-10-15). The "loss composition" table reports
    # weight x loss VALUE, which is not a gradient: a term averaged over a few
    # latent cells (amod_tgt) has a small value and a large gradient. Every
    # grad_probe_every-th step (0 = off) each term's own gradient norm is
    # measured (snapshot of the accumulated grads before its backward, norm of
    # the difference after), and the pre-clip total norm and how often
    # clip_grad_norm(1.0) engaged are logged every step. Keep it a multiple of
    # consistency_every / heavy_every / amodal_every so every term is probed.
    grad_probe_every: int = 20

    # TRAINING-PATH FIXES (2026-10-15, second review). mask_pad_tokens and
    # clip_heads_separately are OFF by default, so earlier runs and checkpoints
    # are unchanged; sbatch RECIPE=parity turns both on.
    #   mask_pad_tokens        padded actor slots are all-zero rows of the
    #                          cross-attention sequence. SD's to_k / to_v have no
    #                          bias, so each is a key 0 and a value 0: logit 0 for
    #                          every query, nothing returned -- an attention sink
    #                          that dilutes the real conditioning (a median frame:
    #                          15 real + 15 zero actor tokens; the no-token
    #                          ablation 30 zero of 33). ControlNet's 4 delta tokens
    #                          have no padding. On: those keys are masked in the
    #                          UNet AND the ControlNet (GroundedAttnProcessor with a
    #                          pad-only ActorRegion). grounded_tokens masks them too.
    #   clip_heads_separately  unc_head (and the amodal decoder) clipped on their
    #                          own instead of inside the generator's
    #                          clip_grad_norm(1.0). Their gradients never reach the
    #                          generator, but a large one shrank the generator's
    #                          whole update on every step it ran (NLL: 1 in 4).
    #   nll_reuse_anchor       the NLL term decodes the anchor's own one-step x0
    #                          (same t ~ U(0, 1000); only rows that saw their
    #                          conditioning) instead of a second no-grad UNet +
    #                          ControlNet forward. ON by default: only unc_head
    #                          trains on it.
    #   validate_every         validate() (val_anchor and val_psnr_x0_lowt -- logged,
    #                          never used for best.pt) every N epochs and on the
    #                          last, as the ControlNet baseline does
    #                          (--validate_every 5). It ran every epoch: two
    #                          forwards and a VAE decode per validation batch.
    mask_pad_tokens: bool = False
    clip_heads_separately: bool = False
    nll_reuse_anchor: bool = True
    validate_every: int = 5

    # GROUNDED ACTOR TOKENS (2026-10-15, prototype). The probe showed the
    # actor tokens barely used, their layout ignored and edits leaking: every
    # token reached every pixel through plain cross-attention, and the encoder
    # averaged each crop to one vector. On:
    #   * region-masked cross-attention in the UNet AND ControlNet: an actor's
    #     tokens are visible only to the latent cells of its TARGET-view box
    #     (extract_actor_assets' tgt_box: the actor's own pixels projected
    #     through the move), dilated by region_dilate of the box size; bg and
    #     camera tokens stay visible everywhere; padded slots nowhere;
    #   * in SceneComposer, actors no longer attend to each other (bg/camera
    #     attend only to bg/camera), so one actor's edit cannot reach another
    #     actor's tokens;
    #   * actor_tok_grid g > 0: a g x g grid of tokens per actor (the crop
    #     pooled to g x g instead of to one vector, plus a learned cell
    #     embedding), n_tok_actor = g*g; with region_subgrid each token is
    #     grounded on its own cell of the box (top-left token -> top-left of
    #     the box).
    # Needs the consistency terms OFF (their synthetic moves have no target
    # boxes) and no --real_dir; torch.compile is skipped (custom processor).
    grounded_tokens: bool = False
    actor_tok_grid: int = 0
    region_subgrid: bool = True
    region_dilate: float = 0.15

    lr_schedule:     str   = "cosine"
    lr_warmup_steps: int   = 300
    lr_min_factor:   float = 0.05
    # Classifier-free guidance used for the in-training sample grid. The
    # null embedding has been trained (cond_dropout_p=0.1) since job
    # 63136347, but sample() defaulted to 1.0 so NO grid has ever used it.
    # Free sharpness, no retraining required.
    sample_guidance: float = 3.0
    # THREE-BRANCH ACTOR GUIDANCE (2026-10-19, method only). None = the usual
    # two-branch CFG. A number g_a gives the actor tokens their own scale:
    #   eps = e_u + g (e_noactor - e_u) + g_a (e_c - e_noactor)
    # e_noactor = the model with the actor stream off (drop_actor_rows: actor
    # tokens zeroed and masked; bg, camera and ControlNet image kept), so g
    # scales the scene conditioning and g_a what the actor tokens add to it;
    # g_a == g is two-branch CFG exactly. CFG off (g <= 1) is the g = 1 limit,
    # as in the two-branch sampler: eps = e_noactor + g_a (e_c - e_noactor), two
    # passes (continuous at g = 1). This field drives the in-training
    # sample grid only (best.pt is untouched; sampled_eval_actor_guidance scores
    # it separately, the provenance evaluation takes its own). In-distribution
    # only after training with actor_dropout_p > 0; ignored under
    # abl_no_actor_tokens. One more UNet+ControlNet pass per step (3B rows).
    sample_actor_guidance: Optional[float] = None

    # min-SNR-gamma reweighting of the anchor epsilon-loss (Hang et al.).
    # Standard, cheap fix for exactly the symptom this run showed: val_psnr
    # climbing to ~20.9 dB by epoch 44 then oscillating flat for 56 more
    # epochs. 0 disables.
    min_snr_gamma: float = 5.0

    # Classifier-free guidance support: drop the whole composed conditioning
    # sequence to a learned null embedding this fraction of training steps,
    # so a guidance_scale > 1 is available at sampling time. Costs nothing
    # extra during training.
    cond_dropout_p: float = 0.1
    # ACTOR-STREAM DROPOUT (2026-10-19, method only). Per training sample, with
    # this probability the actor stream is switched off for that row
    # (drop_actor_rows: n_actors -> 0, so the composer zeroes its actor tokens
    # and the region masks their keys in UNet + ControlNet) while bg, camera and
    # the ControlNet image stay. It trains the no-actor branch that
    # sample_actor_guidance contrasts against; without it that branch is a
    # conditioning the model never saw. Needs cfg_null_image and attention
    # masking (mask_pad_tokens or grounded_tokens), else SystemExit: unmasked,
    # a dropped row would read zero "sink" keys. Inert under abl_no_actor_tokens
    # (no random draw), so the existing no-token run is the matched ablation of
    # a run with it on. Never applied in validate()/eval. Saved in ck["slc"]; a
    # resume may not change it. 0 = off.
    actor_dropout_p: float = 0.0
    # Cap the batch for the grad-enabled VAE decode in the pixel term (a
    # full batch-8 decode with gradients is what OOM'd job 62908990).
    pixel_subbatch: int = 4

    # Synthetic delta sampling (degrees / metres) for the cycle/equiv terms
    # and the real stream. Wider than Config's tightened CARLA collection
    # range on purpose: the whole point of the self-supervised terms is that
    # they don't need a matching ground-truth target, so they can push the
    # model toward the ~60 deg target regime the paired data doesn't cover.
    syn_pitch_max:  float = 35.0
    syn_yaw_max:    float = 55.0
    syn_height_max: float = 4.0


# ─────────────────────────────────────────────────────────────────────────────
#  GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def syn_move(d: Tuple[float, float, float]) -> CameraMove:
    """A synthetic (pitch_down_deg, yaw_right_deg, lift_m) rotate-and-lift
    triple -- what the sample_syn_* helpers below draw -- as a CameraMove.
    Encode with .encode(cfg); the renderer and extract_actor_assets take the
    CameraMove itself. (The old encode_/decode_delta_deg pair duplicated the
    5-value encoding, and decoded it with asin.)"""
    return CameraMove.from_pitch_yaw_height(d[0], d[1], d[2], move_type="synthetic")


def compose_delta_deg(d1: Tuple[float, float, float],
                      d2: Tuple[float, float, float],
                      slc: SLConfig) -> Tuple[float, float, float]:
    """
    Small-angle composition of two sequential camera moves. Exact
    composition is R2@R1 / t2 + R2@t1, but the token encoding only needs a
    CONSISTENT scalar composition for the equivariance regulariser, and
    SceneGraph.get_depth_order already small-angle-approximates rotation
    the same way -- so pitch/yaw/height simply add.

    NO CLAMPING. This used to clamp the sum back into the sampling range, and
    that quietly broke the term it exists to serve. _compose_loss pushes the
    SEQUENTIAL path G(G(A,d1),d2) toward the ONE-SHOT path G(A, d1 o d2); if
    the composition is clamped, the one-shot target is a DIFFERENT CAMERA than
    the sequential path actually reached, so the loss is training toward an
    inconsistency. Measured against the real sample_syn_delta distributions,
    that happened on 68% of samples -- height alone clamps 50% of the time,
    because two draws from U(0, 4) exceed 4 half the time.
    
    It also offers a simpler explanation for job 62970486's train_equiv RISING
    0.076 -> 0.283 and ending as 58% of total loss than the one in SLConfig's
    w_compose comment ("its cheapest minimiser is to make G delta-invariant").
    A target that is unreachable for two thirds of samples has an irreducible
    floor, and that floor GROWS as the model becomes genuinely delta-sensitive
    and the two paths start to differ. w_compose was cut 0.5 -> 0.05 on the
    strength of that reading; if the clamp was the real cause, the weight was
    the wrong knob and the method's most distinctive loss has been running at
    a tenth strength for the wrong reason. Worth re-testing w_compose after
    this.

    The composed move can exceed syn_*_max, which is correct: it is the
    camera the sequential path genuinely arrives at, and CameraMove.encode's
    sin/cos encoding handles any angle.

    Triples are (pitch_down_deg, yaw_right_deg, lift_m); see syn_move.
    """
    p = d1[0] + d2[0]
    y = d1[1] + d2[1]
    h = d1[2] + d2[2]
    return p, y, h


def sample_syn_delta_pair(slc: SLConfig
                          ) -> Tuple[Tuple[float, float, float],
                                     Tuple[float, float, float]]:
    """
    Two synthetic camera moves whose COMPOSITION is still inside the sampling
    range -- so compose_delta_deg can add them exactly, with no clamp, and the
    one-shot target G(A, d1 o d2) is both reachable by the sequential path AND
    a camera the model was trained on.

    This replaces "sample two independently, then clamp the sum". Clamping
    made the equivariance target a different camera than the sequential path
    reached on 68% of samples (height alone clamps half the time: two draws
    from U(0,4) exceed 4 with probability 1/2). Simply dropping the clamp
    instead would fix reachability but push the one-shot target out to yaw 110
    / pitch 70, well outside anything the model has seen -- trading a wrong
    target for an out-of-distribution one.

    Sampling the SECOND move conditioned on the first fixes both at once: d1 is
    drawn normally, then each component of d2 is drawn from exactly the
    interval that keeps the sum in range.
    """
    d1 = sample_syn_delta(slc)
    P, Y, H = slc.syn_pitch_max, slc.syn_yaw_max, slc.syn_height_max
    # |d1.p + d2.p| <= P, intersected with d2.p's own range [-P, P]
    p2 = random.uniform(max(-P, -P - d1[0]), min(P, P - d1[0]))
    y2 = random.uniform(max(-Y, -Y - d1[1]), min(Y, Y - d1[1]))
    # height is sampled non-negative (see sample_syn_delta), so d2.h in [0, H-d1.h]
    h2 = random.uniform(0.0, max(0.0, H - d1[2]))
    return d1, (p2, y2, h2)


def sample_syn_delta(slc: SLConfig) -> Tuple[float, float, float]:
    """A random synthetic (pitch_down_deg, yaw_right_deg, lift_m) for a
    self-supervised term. Pitch is biased POSITIVE, i.e. tilting DOWN like
    the collected data (these triples always went straight to the renderer,
    whose + is down; the old "bias tilt-up" comment had the sign backwards)."""
    return (random.uniform(-slc.syn_pitch_max, slc.syn_pitch_max) * 0.5
            + random.uniform(0, slc.syn_pitch_max) * 0.5,          # bias tilt-DOWN
            random.uniform(-slc.syn_yaw_max, slc.syn_yaw_max),
            random.uniform(0.0, slc.syn_height_max))


def fourier_encode(x: torch.Tensor, n_freq: int = 6) -> torch.Tensor:
    """(..., D) -> (..., D * 2 * n_freq) sin/cos positional features."""
    freqs = 2.0 ** torch.arange(n_freq, device=x.device, dtype=x.dtype)
    xb = x[..., None] * freqs * math.pi           # (..., D, n_freq)
    enc = torch.cat([xb.sin(), xb.cos()], dim=-1)  # (..., D, 2*n_freq)
    return enc.flatten(-2)


# ─────────────────────────────────────────────────────────────────────────────
#  ACTOR ASSET EXTRACTION  (from GT maps -- no mesh alignment, cheap)
# ─────────────────────────────────────────────────────────────────────────────
POSE_DIM = 8   # X/S, Y/S, Z/S, log Z, w_frac, h_frac, is_occluded, class01


def crop_channels(slc) -> int:
    """Actor-crop channels: 3 (RGB) or 5 (RGB + visible mask + nearer-occluder
    mask) under SLConfig.amodal_crop."""
    return 5 if getattr(slc, "amodal_crop", False) else 3


def context_crop(rgb: np.ndarray, mask: np.ndarray, depth_np: np.ndarray, zc: float,
                 box: Tuple[int, int, int, int], context: float,
                 res: int = CROP_RES) -> np.ndarray:
    """(5, res, res) float32 in [-1, 1]: RGB, the actor's VISIBLE mask, and
    an OCCLUDER mask -- pixels nearer than the actor by max(0.5 m, 5%) (the
    occlusion_cue threshold) or outside the frame -- over the visible box
    grown by `context` about its centre. Outside the frame RGB is 0 (mid
    grey) and the occluder channel is set: the frame edge cuts an actor off
    just as a car does."""
    H, W = mask.shape
    y0, y1, x0, x1 = box
    cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
    hh, hw = 0.5 * max(1.0, (y1 - y0) * context), 0.5 * max(1.0, (x1 - x0) * context)
    ya, yb = int(math.floor(cy - hh)), int(math.ceil(cy + hh))
    xa, xb = int(math.floor(cx - hw)), int(math.ceil(cx + hw))
    win = np.zeros((yb - ya, xb - xa, 5), np.float32)
    win[..., 4] = 1.0                                  # outside the frame = occluded
    cy0, cy1, cx0, cx1 = max(0, ya), min(H, yb), max(0, xa), min(W, xb)
    if cy1 > cy0 and cx1 > cx0:
        sl = (slice(cy0 - ya, cy1 - ya), slice(cx0 - xa, cx1 - xa))
        m = mask[cy0:cy1, cx0:cx1]
        win[sl + (slice(0, 3),)] = rgb[cy0:cy1, cx0:cx1].astype(np.float32) / 127.5 - 1.0
        win[sl + (3,)] = m
        near = (depth_np[cy0:cy1, cx0:cx1] < (zc - max(0.5, 0.05 * zc))) & ~m
        win[sl + (4,)] = near
    # cv2's area resize takes at most 4 channels: RGB and the two masks apart
    out = np.concatenate([cv2.resize(np.ascontiguousarray(win[..., :3]), (res, res),
                                     interpolation=cv2.INTER_AREA),
                          cv2.resize(np.ascontiguousarray(win[..., 3:]), (res, res),
                                     interpolation=cv2.INTER_AREA)], axis=2)
    out[..., 3:] = out[..., 3:] * 2.0 - 1.0            # masks to [-1, 1] like RGB
    return out.transpose(2, 0, 1).copy()


def occlusion_cue(mask: np.ndarray, depth_np: np.ndarray, zc: float,
                  box: Tuple[int, int, int, int], ring: int = 3) -> float:
    """Fraction of a `ring`-px band around an actor's VISIBLE mask that is
    outside the frame or belongs to something NEARER than the actor (depth
    below zc by max(0.5 m, 5%)). 0 = free-standing, 1 = cut off all round.
    Uses only the source depth, so it is just as computable from a real
    photo's estimated depth -- the point of SLConfig.amodal_cue."""
    H, W = mask.shape
    y0, y1, x0, x1 = box
    ya, yb, xa, xb = y0 - ring - 1, y1 + ring + 1, x0 - ring - 1, x1 + ring + 1
    win_m = np.zeros((yb - ya, xb - xa), bool)
    win_d = np.full((yb - ya, xb - xa), np.inf, np.float32)
    inside = np.zeros((yb - ya, xb - xa), bool)
    cy0, cy1, cx0, cx1 = max(0, ya), min(H, yb), max(0, xa), min(W, xb)
    win_m[cy0 - ya:cy1 - ya, cx0 - xa:cx1 - xa] = mask[cy0:cy1, cx0:cx1]
    win_d[cy0 - ya:cy1 - ya, cx0 - xa:cx1 - xa] = depth_np[cy0:cy1, cx0:cx1]
    inside[cy0 - ya:cy1 - ya, cx0 - xa:cx1 - xa] = True
    k = np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
    band = cv2.dilate(win_m.astype(np.uint8), k).astype(bool) & ~win_m
    n = int(band.sum())
    if n == 0:
        return 0.0
    near = win_d < (zc - max(0.5, 0.05 * zc))
    return float((band & (~inside | near)).sum() / n)


def extract_actor_assets(src_rgb_np: np.ndarray, seg_np: np.ndarray,
                          instance_np: np.ndarray, depth_np: np.ndarray,
                          move: CameraMove,
                          cfg: Config, renderer: CoarseRenderer,
                          slc: SLConfig) -> dict:
    """
    Build the per-actor asset inputs for ONE frame directly from its SOURCE
    view (simple 0-7) seg map + opaque instance-id map + depth map + RGB --
    never the rendered target-view seg -- with `move` placing each actor in
    the target view (tgt_uv / tgt_iz / rank). The inputs are the same GT
    signals CoarseBatchBuilder.render_raw consumes, but WITHOUT the mesh-retrieval / silhouette-alignment path, which the
    object token stream doesn't need. Person = seg 1, vehicle = seg 2.

    Returns a dict of stacked arrays (padded to slc.max_actors):
      crops    (A, c, CROP_RES, CROP_RES) float32 in [-1,1], c = crop_channels:
               RGB of the visible box, or context_crop() under amodal_crop
      class_id (A,) int64                 (0 person, 1 vehicle, 2 = pad)
      pose     (A, POSE_DIM) float32
      tgt_uv   (A, 2) float32             projected target-view pixel, /W,/H
      tgt_iz   (A, 1) float32             1 / target-view depth (0..~0.3)
      rank     (A,) int64                 depth-rank in target view (0 = nearest)
      inst_id  (A,) int64                 the actor's id in instance_np (-1 = pad);
                                          joins a slot to its amodal ground truth
      n_actors int

    pose[6] (is_occluded) is occlusion_cue() when slc.amodal_cue, else 0 --
    what every model before 2026-10-05 was trained on.
    """
    use_cue = bool(getattr(slc, "amodal_cue", False))
    use_ctx = bool(getattr(slc, "amodal_crop", False))
    n_ch = crop_channels(slc)
    H, W = cfg.image_h, cfg.image_w
    R, t = move.rotation(), move.translation()

    # The amodal front-end (Config.amodal_completer): a partly hidden person's
    # completed pixels, so tgt_box -- and with it a grounded token's region --
    # covers the whole body the coarse render now draws, not only the part the
    # photo showed. Same masks and depths as PersonModule, so the same
    # completion the renderer used.
    hidden_of = {}
    if getattr(cfg, "amodal_completer", None):
        from amodal_completer import get_completer
        pp = seg_np == 1
        people = [(int(i), (instance_np == i) & pp) for i in np.unique(instance_np[pp]) if i > 0]
        people = [(i, m) for i, m in people if int(m.sum()) >= 80]
        if people:
            comp = get_completer(cfg.amodal_completer,
                                 getattr(cfg, "amodal_completer_tag", "") or None)
            done = comp.complete(src_rgb_np, depth_np,
                                 [(m, float(np.median(depth_np[m]))) for _i, m in people],
                                 cfg.focal_length)
            for (i, _m), a in zip(people, done):
                if a is not None:
                    hy, hx = np.nonzero(a["hidden"])
                    hidden_of[i] = (hx + a["box"][0], hy + a["box"][1])

    cand = []
    for cls_id, seg_val in ((0, 1), (1, 2)):
        cls_pix = (seg_np == seg_val)
        if not cls_pix.any():
            continue
        for iid in np.unique(instance_np[cls_pix]):
            if iid <= 0:
                continue
            m = (instance_np == iid) & cls_pix
            area = int(m.sum())
            if area < 80:
                continue
            ys, xs = np.where(m)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            zc = float(np.median(depth_np[m]))
            uc, vc = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            X = (uc - cfg.cx) * zc / cfg.focal_length
            Y = (vc - cfg.cy) * zc / cfg.focal_length
            src_xyz = np.array([X, Y, zc], dtype=np.float32)
            # target-view projection of the centroid. CoarseRenderer.
            # _project_points returns (u_arr, v_arr, Z_arr).
            pu, pv, pz = renderer._project_points(src_xyz[None, :], R, t)
            tu, tv, tz = float(pu[0]), float(pv[0]), float(pz[0])
            box = target_box(xs, ys, depth_np, zc, cfg, renderer, R, t,
                             hidden_xy=hidden_of.get(int(iid)) if cls_id == 0 else None)
            crop = src_rgb_np[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            if use_ctx:
                crop = context_crop(src_rgb_np, m, depth_np, zc, (y0, y1, x0, x1),
                                    float(getattr(slc, "amodal_context", 1.4)))
            else:
                crop = cv2.resize(crop, (CROP_RES, CROP_RES)).astype(np.float32)
                crop = (crop / 127.5 - 1.0).transpose(2, 0, 1)      # [-1,1]
            cand.append(dict(
                area=area, zc=zc, cls=cls_id, crop=crop,
                pose_raw=(X, Y, zc, x1 - x0, y1 - y0),
                tgt=(tu, tv, tz), box=box, iid=int(iid),
                occ=(occlusion_cue(m, depth_np, zc, (y0, y1, x0, x1)) if use_cue else 0.0),
            ))

    # keep the nearest max_actors (crowd frames can have dozens)
    cand.sort(key=lambda c: c["zc"])
    cand = cand[:slc.max_actors]
    A = slc.max_actors
    crops = np.zeros((A, n_ch, CROP_RES, CROP_RES), np.float32)
    class_id = np.full((A,), 2, np.int64)
    pose = np.zeros((A, POSE_DIM), np.float32)
    tgt_uv = np.zeros((A, 2), np.float32)
    tgt_iz = np.zeros((A, 1), np.float32)
    tgt_box = np.zeros((A, 4), np.float32)
    inst_id = np.full((A,), -1, np.int64)

    tgt_z = [c["tgt"][2] for c in cand]
    order = np.argsort(tgt_z) if tgt_z else []
    rank_of = {i: r for r, i in enumerate(order)}
    rank = np.zeros((A,), np.int64)

    for i, c in enumerate(cand):
        crops[i] = c["crop"]
        class_id[i] = c["cls"]
        X, Y, Z, wpx, hpx = c["pose_raw"]
        pose[i] = [X / SCENE_SCALE_M, Y / SCENE_SCALE_M, Z / SCENE_SCALE_M,
                   math.log(max(Z, 0.5)), wpx / W, hpx / H, c["occ"], float(c["cls"])]
        inst_id[i] = c["iid"]
        tu, tv, tz = c["tgt"]
        tgt_uv[i] = [np.clip(tu / W, -0.5, 1.5), np.clip(tv / H, -0.5, 1.5)]
        tgt_iz[i] = 1.0 / max(tz, 1.0)
        tgt_box[i] = c["box"]
        rank[i] = rank_of.get(i, 0)

    return dict(crops=crops, class_id=class_id, pose=pose, tgt_uv=tgt_uv,
                tgt_iz=tgt_iz, rank=rank, inst_id=inst_id, n_actors=len(cand),
                tgt_box=tgt_box)


# Every per-actor field the conditioning needs, in one place: the call sites
# that pack extract_actor_assets' output into tensors (infer, the probe,
# eval_perception, provenance) use this, so a new field cannot be dropped by
# one of them. inst_id is training-only (amodal ground-truth lookup).
ASSET_KEYS = ("crops", "class_id", "pose", "tgt_uv", "tgt_iz", "rank", "n_actors",
              "tgt_box")


def pack_assets(a: dict) -> dict:
    """extract_actor_assets output (one frame) -> a batch-of-1 tensor dict."""
    return {k: (torch.as_tensor(a[k])[None] if k != "n_actors" else torch.tensor([a[k]]))
            for k in ASSET_KEYS if k in a}


def target_box(xs: np.ndarray, ys: np.ndarray, depth_np: np.ndarray, zc: float,
               cfg: Config, renderer: CoarseRenderer, R, t,
               max_pts: int = 400,
               hidden_xy: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """The actor's TARGET-view box [x0, y0, x1, y1] as fractions of the image:
    its own source pixels lifted at their depth (clamped to 0.8-1.25x the
    actor's median, so a boundary pixel that read the background cannot throw
    the box across the frame) and projected through the move. Occlusion in the
    target view is ignored -- the box is where the actor IS, which is what a
    token grounded on it should cover. All zeros (an empty region) when no
    point lands in front of the target camera.

    hidden_xy: the amodal front-end's completed pixels of this person (source
    image coordinates, possibly past the frame), lifted at zc -- the depth the
    renderer draws them at -- so the box covers the WHOLE body the coarse
    render now shows, not just the part the photo did."""
    H, W = cfg.image_h, cfg.image_w
    if len(xs) > max_pts:
        sel = np.linspace(0, len(xs) - 1, max_pts).astype(np.int64)
        xs, ys = xs[sel], ys[sel]
    z = np.clip(depth_np[ys, xs].astype(np.float32), 0.8 * zc, 1.25 * zc)
    if hidden_xy is not None and len(hidden_xy[0]):
        hx, hy = hidden_xy
        if len(hx) > max_pts:
            sel = np.linspace(0, len(hx) - 1, max_pts).astype(np.int64)
            hx, hy = hx[sel], hy[sel]
        xs = np.concatenate([xs, hx])
        ys = np.concatenate([ys, hy])
        z = np.concatenate([z, np.full(len(hx), zc, np.float32)])
    pts = np.stack([(xs + 0.5 - cfg.cx) * z / cfg.focal_length,
                    (ys + 0.5 - cfg.cy) * z / cfg.focal_length, z], 1).astype(np.float32)
    u, v, zz = renderer._project_points(pts, R, t)
    u, v, zz = np.asarray(u), np.asarray(v), np.asarray(zz)
    ok = zz > 0.1
    if not ok.any():
        return np.zeros(4, np.float32)
    u, v = u[ok], v[ok]
    # Pixel centres project to x + 0.5, so +-0.5 gives the pixel extent: at a
    # zero move this is exactly [x0, y0, x1 + 1, y1 + 1] / (W, H).
    box = np.array([(u.min() - 0.5) / W, (v.min() - 0.5) / H,
                    (u.max() + 0.5) / W, (v.max() + 0.5) / H], np.float32)
    return np.clip(box, -1.0, 2.0)


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL: AMODAL ASSET ENCODER  (idea A)
# ─────────────────────────────────────────────────────────────────────────────
class AmodalAssetEncoder(nn.Module):
    """
    One source crop + coarse pose  ->  n_tok_actor tokens in the SD
    cross-attention space, meant to stand for that object's WHOLE
    appearance (visible + amodal). The code is a function of the SOURCE
    view only; the SAME code is reused to render the actor into any target
    view, so identity across viewpoints is structural.

    Amodality: until 2026-10-05 it was left to the cycle / inverse losses,
    which cannot force it (SLConfig's AMODAL SUPERVISION note says why). With
    --amodal_dir it is supervised directly: AmodalDecoder must rebuild the
    actor's whole appearance from this code (amod_enc), and the generator must
    paint the actor's hidden part from it (amod_tgt).
    """

    def __init__(self, cross_attention_dim: int, n_tokens: int = 3, in_ch: int = 3,
                 grid: int = 0):
        super().__init__()
        self.n_tokens = n_tokens
        self.in_ch = in_ch
        self.grid = int(grid or 0)
        C = cross_attention_dim
        if self.grid and n_tokens != self.grid * self.grid:
            raise ValueError(f"actor_tok_grid {self.grid} needs n_tok_actor = "
                             f"{self.grid * self.grid}, got {n_tokens}")

        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o),
                                 nn.SiLU())
        # REGISTRATION ORDER IS A CONTRACT: the EMA shadow is a positional list
        # over composer.parameters() (see _apply_ema_shadow), so cnn, cls_embed,
        # pose_mlp, head must stay in this order for older checkpoints to load.
        # The grid mode's one new tensor (cell_embed) is registered LAST.
        convs = [blk(in_ch, 32, 2), blk(32, 64, 2), blk(64, 128, 2), blk(128, 256, 2)]
        if self.grid:
            # SLConfig.actor_tok_grid: keep a g x g map (one token per cell)
            # instead of averaging the crop to one vector. Same conv weights
            # and names; the head maps each cell to ONE token.
            self.cnn = nn.Sequential(*convs, nn.AdaptiveAvgPool2d(self.grid))   # (N,256,g,g)
        else:
            self.cnn = nn.Sequential(*convs, nn.AdaptiveAvgPool2d(1), nn.Flatten())  # (N,256)
        self.cls_embed = nn.Embedding(3, 256)          # person / vehicle / pad
        self.pose_mlp = nn.Sequential(
            nn.Linear(POSE_DIM * 12, 256), nn.SiLU(), nn.Linear(256, 256),
        )
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(256, C if self.grid else n_tokens * C),
        )
        if self.grid:
            self.cell_embed = nn.Parameter(torch.zeros(self.grid * self.grid, 256))
        self.C = C

    def forward(self, crops: torch.Tensor, class_id: torch.Tensor,
                pose: torch.Tensor) -> torch.Tensor:
        """crops (N,in_ch,h,w) [-1,1], class_id (N,), pose (N,POSE_DIM)
        -> (N, n_tokens, C). With a grid, token k is cell (k // g, k % g) of
        the crop (row-major), which is the order ActorRegion grounds them in."""
        g = self.cls_embed(class_id.clamp(0, 2)) + self.pose_mlp(fourier_encode(pose, 6))
        if self.grid:
            f = self.cnn(crops).flatten(2).transpose(1, 2)            # (N, g*g, 256)
            f = f + self.cell_embed[None] + g[:, None]
            return self.head(f)                                       # (N, g*g, C)
        f = self.cnn(crops) + g
        return self.head(f).view(-1, self.n_tokens, self.C)


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL: SCENE COMPOSER  (idea B)
# ─────────────────────────────────────────────────────────────────────────────
class SceneComposer(nn.Module):
    """
    Assembles the diffusion UNet's cross-attention conditioning sequence
    compositionally instead of from a flat feature map:

        [ bg token | delta tokens x n_tok_delta |
          actor_1 tokens x n_tok_actor | actor_2 ... ]

    Each actor's asset tokens get (added, not concatenated -- keeps the
    dim exactly cross_attention_dim so the sequence drops straight into
    cross-attention):
      * a target-view LAYOUT embedding (Fourier(u/W, v/H, 1/z) -> MLP):
        where this actor lands after the camera move -- the explicit
        "where things go" signal.
      * a DEPTH-RANK embedding from SceneGraph.get_depth_order: front-to-
        back order in the target view, so the transformer below can let a
        front actor dominate a back one.

    A small transformer encoder (norm_first) then lets the actors + bg +
    delta tokens attend to each other before the frozen UNet sees them.
    Padded actor slots are masked out of that attention and zeroed on the
    way out.
    """

    def __init__(self, cross_attention_dim: int, slc: SLConfig,
                 cond_channels: int = CONDITIONING_CHANNELS):
        super().__init__()
        C = cross_attention_dim
        self.slc = slc
        self.C = C

        # background token: tiny CNN over the 12-ch conditioning image
        self.bg_cnn = nn.Sequential(
            nn.Conv2d(cond_channels, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, C),
        )
        self.delta_mlp = nn.Sequential(
            nn.Linear(DELTA_DIM, 256), nn.SiLU(), nn.Linear(256, slc.n_tok_delta * C),
        )
        self.asset_encoder = AmodalAssetEncoder(C, slc.n_tok_actor, in_ch=crop_channels(slc),
                                                grid=int(getattr(slc, "actor_tok_grid", 0) or 0))
        self.layout_mlp = nn.Sequential(
            nn.Linear(3 * 12, 128), nn.SiLU(), nn.Linear(128, C),
        )
        self.rank_embed = nn.Embedding(slc.max_actors + 1, C)
        self.type_embed = nn.Embedding(3, C)        # bg=0, delta=1, actor=2 slot tag
        # Learned "no conditioning" sequence for classifier-free guidance.
        # Trained by randomly substituting it for the real sequence
        # (SLConfig.cond_dropout_p), which is what makes a guidance_scale > 1
        # meaningful at sampling time. Small init so it starts near-inert.
        self.null_token = nn.Parameter(torch.randn(1, 1, C) * 0.02)

        # dropout=0.0 on purpose: a 3-layer transformer over ~33 tokens
        # doesn't need it, and it makes train/eval identical so the
        # in-training sample grid (save_sample_images calls sample() while
        # modules are still in .train() mode) isn't stochastic.
        enc_layer = nn.TransformerEncoderLayer(
            d_model=C, nhead=slc.composer_heads, dim_feedforward=C * 2,
            dropout=0.0, batch_first=True, norm_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, slc.composer_depth)
        # SLConfig.grounded_tokens: actors do not attend to each other (and
        # bg/camera not to actors), so an actor's tokens depend on the camera,
        # the bg summary and that actor only. True = blocked (PyTorch's
        # convention). A buffer, not persistent: it is fixed by slc.
        self.grounded = bool(getattr(slc, "grounded_tokens", False))
        if self.grounded:
            n_pre, nt, A = slc.n_tok_bg + slc.n_tok_delta, slc.n_tok_actor, slc.max_actors
            grp = torch.cat([torch.full((n_pre,), -1, dtype=torch.long),
                             torch.arange(A).repeat_interleave(nt)])
            allowed = (grp[None, :] == -1) | (grp[:, None] == grp[None, :])
            allowed[:n_pre, n_pre:] = False
            self.register_buffer("block_mask", ~allowed, persistent=False)

    @property
    def seq_len(self) -> int:
        s = self.slc
        return s.n_tok_bg + s.n_tok_delta + s.n_tok_actor * s.max_actors

    def null_sequence(self, batch: int, device=None) -> torch.Tensor:
        """The learned unconditional sequence, for CFG (training-time
        conditioning dropout and the uncond branch at sampling time)."""
        t = self.null_token
        if device is not None:
            t = t.to(device)
        return t.expand(batch, self.seq_len, self.C)

    def forward(self, cond_image: torch.Tensor, delta_v: torch.Tensor,
                crops: torch.Tensor, class_id: torch.Tensor, pose: torch.Tensor,
                tgt_uv: torch.Tensor, tgt_iz: torch.Tensor, rank: torch.Tensor,
                n_actors: torch.Tensor) -> torch.Tensor:
        """
        cond_image (B, cond_ch, H, W) in [0,1]
        delta_v     (B, DELTA_DIM)  CameraMove.encode
        crops      (B, A, 3, CROP_RES, CROP_RES)
        class_id   (B, A)  pose (B, A, POSE_DIM)  tgt_uv (B, A, 2)
        tgt_iz     (B, A, 1)  rank (B, A)  n_actors (B,)
        -> encoder_hidden_states (B, seq_len, C)
        """
        B, A = crops.shape[:2]
        C = self.C
        s = self.slc
        dev = cond_image.device
        if s.abl_no_actor_tokens:          # ablation: no object stream at all
            n_actors = torch.zeros_like(n_actors)

        bg_tok = self.bg_cnn(cond_image).unsqueeze(1)                   # (B,1,C)
        bg_tok = bg_tok + self.type_embed(torch.zeros(1, dtype=torch.long, device=dev))

        d_tok = self.delta_mlp(delta_v.float()).view(B, s.n_tok_delta, C)
        d_tok = d_tok + self.type_embed(torch.ones(1, dtype=torch.long, device=dev))

        # actor tokens: one CNN pass over all B*A crops, then reshape
        a_tok = self.asset_encoder(
            crops.reshape(B * A, crops.shape[2], CROP_RES, CROP_RES),
            class_id.reshape(B * A), pose.reshape(B * A, POSE_DIM),
        ).view(B, A, s.n_tok_actor, C)

        layout_in = torch.cat([tgt_uv, tgt_iz], dim=-1)                # (B,A,3)
        layout = self.layout_mlp(fourier_encode(layout_in, 6))         # (B,A,C)
        rank_e = self.rank_embed(rank.clamp(0, s.max_actors))          # (B,A,C)
        if s.abl_no_layout:                # ablation: where each actor lands
            layout = torch.zeros_like(layout)
        if s.abl_no_depth_rank:            # ablation: front-to-back order
            rank_e = torch.zeros_like(rank_e)
        actor_slot = self.type_embed(torch.full((1,), 2, dtype=torch.long, device=dev))
        a_tok = a_tok + (layout + rank_e + actor_slot).unsqueeze(2)
        a_tok = a_tok.reshape(B, A * s.n_tok_actor, C)

        seq = torch.cat([bg_tok, d_tok, a_tok], dim=1)                 # (B, L, C)

        # padding mask: bg + delta always valid; actor slot i valid iff i < n_actors
        base_valid = torch.ones(B, s.n_tok_bg + s.n_tok_delta, dtype=torch.bool, device=dev)
        idx = torch.arange(A, device=dev)[None, :] < n_actors[:, None]  # (B,A)
        actor_valid = idx.repeat_interleave(s.n_tok_actor, dim=1)       # (B, A*n_tok)
        valid = torch.cat([base_valid, actor_valid], dim=1)            # (B, L)
        key_pad = ~valid

        if self.grounded:
            seq = self.transformer(seq, mask=self.block_mask, src_key_padding_mask=key_pad)
        else:
            seq = self.transformer(seq, src_key_padding_mask=key_pad)
        seq = seq * valid.unsqueeze(-1)                               # zero pad rows
        return seq


# ─────────────────────────────────────────────────────────────────────────────
#  GROUNDED ACTOR TOKENS: region-masked cross-attention (SLConfig.grounded_tokens)
# ─────────────────────────────────────────────────────────────────────────────
class ActorRegion:
    """Which cross-attention keys each latent cell may read, for one batch.

    Key order is the composer's: [bg | camera x n_tok_delta | actor 0 tokens |
    actor 1 tokens | ...]. bg and camera tokens are visible everywhere; actor
    a's tokens only at cells that intersect its dilated target-view box
    (tgt_box, fractions of the image), padded actors nowhere. With a token
    grid and `subgrid`, token k of an actor is grounded on cell (k // g, k % g)
    of its box. A cell "intersects" a box when their open rectangles overlap,
    so a box smaller than one cell still owns the cell it sits in.

    One object per UNet/ControlNet call, handed to every attention layer
    through cross_attention_kwargs={"region": ...}; masks are built once per
    resolution and cached here.

    pad_only (SLConfig.mask_pad_tokens): no boxes -- every VALID actor's tokens
    are visible everywhere, padded slots nowhere. That is the plain attention
    with the zero padding rows masked out."""

    def __init__(self, boxes: Optional[torch.Tensor], valid: torch.Tensor, n_pre: int,
                 n_tok: int, lat_hw: Tuple[int, int], dilate: float = 0.15, grid: int = 0,
                 subgrid: bool = True, pad_only: bool = False):
        self.pad_only = bool(pad_only)
        if boxes is None and not self.pad_only:
            raise ValueError("ActorRegion needs boxes unless pad_only")
        self.boxes = None if boxes is None else boxes.float()      # (B, A, 4)
        self.valid = valid.bool()                  # (B, A)
        self.n_pre, self.n_tok = int(n_pre), int(n_tok)
        self.lat_hw = (int(lat_hw[0]), int(lat_hw[1]))
        self.dilate, self.grid, self.subgrid = float(dilate), int(grid or 0), bool(subgrid)
        self._cache = {}

    @property
    def n_keys(self) -> int:
        return self.n_pre + self.valid.shape[1] * self.n_tok

    def _rebatch(self, rows) -> "ActorRegion":
        pick = lambda x: None if x is None else rows(x)
        return ActorRegion(pick(self.boxes), rows(self.valid), self.n_pre, self.n_tok,
                           self.lat_hw, self.dilate, self.grid, self.subgrid, self.pad_only)

    def expand(self, n: int) -> "ActorRegion":
        """The same region for a batch repeated to n rows (n a multiple of B),
        each row repeated in place (repeat_interleave: b0, b0, b1, b1, ...)."""
        B = self.valid.shape[0]
        if n == B:
            return self
        if n % B:
            raise ValueError(f"ActorRegion of batch {B} cannot cover a batch of {n}")
        r = n // B
        return self._rebatch(lambda x: x.repeat_interleave(r, 0))

    def tile(self, k: int) -> "ActorRegion":
        """The region for torch.cat([x] * k) -- the WHOLE batch repeated k times
        (b0, b1, ..., b0, b1, ...), which is how the samplers batch the
        conditional and unconditional guidance passes."""
        if k == 1:
            return self
        return self._rebatch(lambda x: x.repeat(k, *([1] * (x.dim() - 1))))

    def token_boxes(self) -> torch.Tensor:
        """(B, A, n_tok, 4) dilated box each actor token is grounded on."""
        b = self.boxes
        w, h = (b[..., 2] - b[..., 0]).clamp(min=0), (b[..., 3] - b[..., 1]).clamp(min=0)
        d = torch.stack([-w, -h, w, h], -1) * self.dilate
        b = b + d
        g = self.grid
        if g and self.subgrid and self.n_tok == g * g:
            k = torch.arange(g * g, device=b.device)
            i, j = (k // g).float(), (k % g).float()
            x0, y0, x1, y1 = (b[..., None, q] for q in range(4))      # (B, A, 1)
            cw, ch = (x1 - x0) / g, (y1 - y0) / g
            return torch.stack([x0 + j * cw, y0 + i * ch, x0 + (j + 1) * cw,
                                y0 + (i + 1) * ch], -1)               # (B, A, g*g, 4)
        return b[:, :, None, :].expand(-1, -1, self.n_tok, -1)

    def mask(self, q: int, device) -> torch.Tensor:
        """(B, 1, q, n_keys) bool, True = may attend, for a q-cell feature map."""
        key = (q, str(device))
        if key in self._cache:
            return self._cache[key]
        if self.pad_only:
            B, A = self.valid.shape
            actor = self.valid.to(device)[:, None, :, None].expand(B, q, A, self.n_tok)
            pre = torch.ones(B, q, self.n_pre, dtype=torch.bool, device=device)
            m = torch.cat([pre, actor.reshape(B, q, A * self.n_tok)], -1)[:, None]
            self._cache[key] = m
            return m
        H8, W8 = self.lat_hw
        f = math.sqrt(H8 * W8 / float(q))
        h, w = int(round(H8 / f)), int(round(W8 / f))
        if h * w != q:
            raise ValueError(f"cannot map {q} queries onto the {H8}x{W8} latent grid")
        tb = self.token_boxes().to(device)                            # (B, A, T, 4)
        B, A, T, _ = tb.shape
        xs = torch.arange(w, device=device, dtype=tb.dtype)
        ys = torch.arange(h, device=device, dtype=tb.dtype)
        in_x = (tb[..., 2:3] * w > xs) & (tb[..., 0:1] * w < xs + 1)  # (B, A, T, w)
        in_y = (tb[..., 3:4] * h > ys) & (tb[..., 1:2] * h < ys + 1)  # (B, A, T, h)
        cell = in_y[..., :, None] & in_x[..., None, :]                # (B, A, T, h, w)
        cell = cell & self.valid.to(device)[:, :, None, None, None]
        actor = cell.flatten(3).permute(0, 3, 1, 2).reshape(B, q, A * T)
        pre = torch.ones(B, q, self.n_pre, dtype=torch.bool, device=device)
        m = torch.cat([pre, actor], -1)[:, None]                      # (B, 1, q, L)
        self._cache[key] = m
        return m


def actor_region(slc, assets: dict, lat_hw: Tuple[int, int],
                 zero_actors: bool = False) -> Optional[ActorRegion]:
    """The ActorRegion for a batch under slc.grounded_tokens (boxes), or a
    pad-only one under slc.mask_pad_tokens (padded slots masked, nothing
    else), else None -- and then nothing about the attention changes."""
    grounded = getattr(slc, "grounded_tokens", False)
    if not (grounded or getattr(slc, "mask_pad_tokens", False)):
        return None
    n = assets["n_actors"]
    if zero_actors or getattr(slc, "abl_no_actor_tokens", False):
        n = torch.zeros_like(n)
    if not grounded:
        A = int(slc.max_actors)               # the composer's slot count (seq_len)
        valid = torch.arange(A)[None, :] < n.cpu()[:, None]
        return ActorRegion(None, valid, slc.n_tok_bg + slc.n_tok_delta, slc.n_tok_actor,
                           lat_hw, pad_only=True)
    if "tgt_box" not in assets:
        raise KeyError("grounded_tokens needs assets['tgt_box'] (extract_actor_assets "
                       "provides it; a caller packed the assets without it)")
    A = assets["tgt_box"].shape[1]
    valid = torch.arange(A)[None, :] < n.cpu()[:, None]
    return ActorRegion(assets["tgt_box"].cpu(), valid, slc.n_tok_bg + slc.n_tok_delta,
                       slc.n_tok_actor, lat_hw, float(getattr(slc, "region_dilate", 0.15)),
                       int(getattr(slc, "actor_tok_grid", 0) or 0),
                       bool(getattr(slc, "region_subgrid", True)))


def region_kwargs(region: Optional[ActorRegion], batch: int) -> dict:
    """UNet / ControlNet kwargs for a call on `batch` rows: nothing when the
    tokens are not grounded, so that path is exactly the old one."""
    if region is None:
        return {}
    return {"cross_attention_kwargs": {"region": region.expand(batch)}}


def tile_region_kwargs(rk: dict, k: int) -> dict:
    """region_kwargs for torch.cat([x] * k) of a batch (batched guidance)."""
    if not rk:
        return {}
    return {"cross_attention_kwargs": {"region": rk["cross_attention_kwargs"]["region"].tile(k)}}


def needs_attn_processor(slc) -> bool:
    """Grounded tokens and pad masking both run through GroundedAttnProcessor."""
    return bool(getattr(slc, "grounded_tokens", False) or getattr(slc, "mask_pad_tokens", False))


# ─────────────────────────────────────────────────────────────────────────────
#  ACTOR-STREAM DROPOUT + THREE-BRANCH ACTOR GUIDANCE (2026-10-19, method only)
#  SLConfig.actor_dropout_p trains a "no-actor" branch; the samplers'
#  actor_guidance contrasts against it. Everything that defines that branch is
#  here, shared by training, CompositionalTrainer.sample and _run_sample.
# ─────────────────────────────────────────────────────────────────────────────
def drop_actor_rows(assets: dict, rows: Optional[torch.Tensor] = None) -> dict:
    """The actor stream switched off: a shallow copy of a batch's assets with
    n_actors = 0 on `rows` (bool (B,); None = every row). Through the composer
    that zeroes those rows' actor tokens, through actor_region it masks their
    keys -- the no-actor conditioning. ONE definition for the training-time
    dropout and both samplers' no-actor branch, so they cannot drift."""
    n = assets["n_actors"]
    out = dict(assets)
    out["n_actors"] = (torch.zeros_like(n) if rows is None
                       else torch.where(rows.to(n.device), torch.zeros_like(n), n))
    return out


def use_actor_guidance(slc, guidance_scale: float, actor_guidance: Optional[float]) -> bool:
    """Whether a sampler takes the actor-guided path: an actor scale given that
    changes the result, and an actor stream to guide (not abl_no_actor_tokens).
    g_a == g is two-branch CFG exactly; with CFG off (g <= 1: the g = 1 limit,
    actor_guided_eps) g_a == 1 is plain e_c, the two-branch sampler too.
    Otherwise the two-branch sampler runs exactly as before. Callers that
    label output as actor-guided ask this first. (2026-10-19 review: g <= 1
    used to switch the lever off silently -- the output jumped at g = 1 and
    the g = 1 cells were labelled actor-guided while bit-identical to off.)"""
    if actor_guidance is None or getattr(slc, "abl_no_actor_tokens", False):
        return False
    g_a, g = float(actor_guidance), float(guidance_scale)
    return g_a != g and g_a != max(g, 1.0)


def three_branch_inputs(slc, assets: dict, lat_hw: Tuple[int, int], B: int,
                        with_uncond: bool = True):
    """For ONE batched guidance call on 3B rows ordered [cond, no-actor,
    uncond]: (a3, rk3) -- the asset fields the region reads (n_actors with the
    middle third zeroed, tgt_box repeated) and the region kwargs. The uncond
    rows keep the cond region, as tile(2) does for two-branch guidance (the
    null sequence is one token repeated, so which of its keys are masked does
    not change the attention output). with_uncond=False (CFG off): the 2B
    rows [cond, no-actor] of the g = 1 limit."""
    n = assets["n_actors"]
    k = 3 if with_uncond else 2
    a3 = {"n_actors": torch.cat([n, drop_actor_rows(assets)["n_actors"], n][:k])}
    if "tgt_box" in assets:
        a3["tgt_box"] = assets["tgt_box"].repeat(k, 1, 1)
    return a3, region_kwargs(actor_region(slc, a3, lat_hw), k * B)


def actor_guided_eps(e_c, e_a0, e_u, guidance_scale: float, actor_guidance: float):
    """e_u + g (e_a0 - e_u) + g_a (e_c - e_a0): g scales the scene conditioning
    (bg, camera, ControlNet image), g_a what the actor tokens add on top of it.
    g_a == g reduces to two-branch CFG, e_u + g (e_c - e_u). e_u None = CFG
    off (g <= 1): the g = 1 limit, e_a0 + g_a (e_c - e_a0), as the two-branch
    sampler's g <= 1 is plain e_c -- so the output is continuous at g = 1."""
    if e_u is None:
        return e_a0 + actor_guidance * (e_c - e_a0)
    return e_u + guidance_scale * (e_a0 - e_u) + actor_guidance * (e_c - e_a0)


def actor_guidance_branches(slc, compose, assets: dict, lat_hw: Tuple[int, int],
                            ehs, ehs_u, cond_d, cond_u, rk: dict, batched: bool) -> dict:
    """What a sampler's three-branch step needs, built once per sampling call.
    `compose(assets)` is that sampler's own composer call (trainer: _compose;
    bundle: _bundle_ehs); the no-actor sequence is compose(drop_actor_rows(
    assets)) with its own region (every actor key masked under pad_only /
    grounded). batched: one call on 3B rows (three_branch_inputs); else three
    calls -- the cfg_batch=False semantics, one branch at a time. ehs_u None
    (CFG off): no uncond branch, [cond, no-actor] only (2B rows / two calls)."""
    B = ehs.shape[0]
    a0 = drop_actor_rows(assets)
    ehs_a0 = compose(a0).to(ehs.dtype)
    br = dict(batched=batched, ehs=ehs, ehs_a0=ehs_a0, ehs_u=ehs_u, cond=cond_d,
              cond_u=cond_u, rk=rk, rk_a0=region_kwargs(actor_region(slc, a0, lat_hw), B))
    if batched:
        unc = ehs_u is not None
        br["ehs3"] = torch.cat([ehs, ehs_a0] + ([ehs_u] if unc else []))
        br["cond3"] = torch.cat([cond_d, cond_d] + ([cond_u] if unc else []))
        br["rk3"] = three_branch_inputs(slc, assets, lat_hw, B, with_uncond=unc)[1]
    return br


def actor_guided_step(eps_fn, li, t, br: dict, guidance_scale: float, actor_guidance: float):
    """One three-branch noise prediction from actor_guidance_branches' dict.
    eps_fn(latents, t, ehs, cond_img, region_kwargs) is the sampler's own
    ControlNet + UNet call."""
    k = 2 if br["ehs_u"] is None else 3          # 2 = CFG off, no uncond branch
    if br["batched"]:
        e = eps_fn(torch.cat([li] * k), t, br["ehs3"], br["cond3"], br["rk3"]).chunk(k)
        e_c, e_a0, e_u = e[0], e[1], (e[2] if k == 3 else None)
    else:
        e_c = eps_fn(li, t, br["ehs"], br["cond"], br["rk"])
        e_a0 = eps_fn(li, t, br["ehs_a0"], br["cond"], br["rk_a0"])
        e_u = eps_fn(li, t, br["ehs_u"], br["cond_u"], br["rk"]) if k == 3 else None
    return actor_guided_eps(e_c, e_a0, e_u, guidance_scale, actor_guidance)


def check_actor_dropout(slc) -> None:
    """Refuse (SystemExit) an SLConfig.actor_dropout_p whose dropped rows would
    not be the samplers' no-actor branch. 0 always passes. > 0 needs
    cfg_null_image (per-sample dropout, a zero-image null branch: the rule the
    three branches are defined on) and attention masking -- mask_pad_tokens or
    grounded_tokens -- since without it a dropped row's zeroed actor tokens are
    still attended to as zero keys (an attention sink)."""
    p_a = float(getattr(slc, "actor_dropout_p", 0.0) or 0.0)
    if p_a == 0.0:
        return
    if not 0.0 < p_a <= 1.0:
        raise SystemExit(f"--actor_dropout_p must be in [0, 1], got {p_a:g}")
    missing = [what for what, ok in (
        ("--cfg_null_image", bool(getattr(slc, "cfg_null_image", False))),
        ("--mask_pad_tokens or --grounded_tokens", needs_attn_processor(slc))) if not ok]
    if missing:
        raise SystemExit(f"--actor_dropout_p {p_a:g} needs {' and '.join(missing)} "
                         f"(sbatch RECIPE=parity sets both): a dropped row must be the "
                         f"samplers' no-actor branch -- per-sample dropout with a zero-image "
                         f"null branch, and the zeroed actor tokens masked out of attention.")


class GroundedAttnProcessor:
    """diffusers attention processor: AttnProcessor2_0, except that a
    CROSS-attention call given `region` applies ActorRegion's mask. Self-
    attention, and any call without a region, is delegated unchanged -- it is
    installed on every attention module so diffusers never warns about the
    `region` kwarg reaching a processor that does not take it."""

    def __init__(self):
        from diffusers.models.attention_processor import AttnProcessor2_0
        self.base = AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, region: Optional[ActorRegion] = None,
                 **kwargs):
        if region is None or encoder_hidden_states is None:
            return self.base(attn, hidden_states, encoder_hidden_states, attention_mask, temb)
        if attention_mask is not None:
            raise ValueError("GroundedAttnProcessor: a region and an attention_mask together "
                             "are not supported")
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        batch_size, q_len, _ = hidden_states.shape
        if encoder_hidden_states.shape[1] != region.n_keys:
            raise ValueError(f"region expects {region.n_keys} keys, the sequence has "
                             f"{encoder_hidden_states.shape[1]}")
        mask = region.expand(batch_size).mask(q_len, hidden_states.device)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        if attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if getattr(attn, "norm_q", None) is not None:
            query = attn.norm_q(query)
        if getattr(attn, "norm_k", None) is not None:
            key = attn.norm_k(key)
        hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                                       dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def install_grounded_attention(*modules) -> int:
    """Put GroundedAttnProcessor on every attention layer of each module (UNet,
    ControlNet). Returns the number of layers. AFTER add_unet_lora is fine:
    PEFT wraps the projection Linears, which the processor calls as usual."""
    n = 0
    for m in modules:
        procs = m.attn_processors
        m.set_attn_processor({k: GroundedAttnProcessor() for k in procs})
        n += len(procs)
    return n


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL: UNCERTAINTY HEAD  (idea D)
# ─────────────────────────────────────────────────────────────────────────────
class UncertaintyHead(nn.Module):
    """
    Per-pixel aleatoric log-variance over the generated RGB. Inputs are
    cheap post-hoc signals (the decoded image, the hole mask, the camera
    delta broadcast) rather than internal UNet features, so it can be
    trained/queried without threading activations out of a compiled,
    frozen backbone. Trained with beta-NLL against the CARLA target where
    one exists (anchor batches only).
    """

    def __init__(self):
        super().__init__()
        cin = 3 + 1 + DELTA_DIM
        self.net = nn.Sequential(
            nn.Conv2d(cin, 64, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(64, 32, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, rgb: torch.Tensor, hole: torch.Tensor,
                delta_v: torch.Tensor) -> torch.Tensor:
        B, _, H, W = rgb.shape
        d = delta_v.float().view(B, DELTA_DIM, 1, 1).expand(B, DELTA_DIM, H, W)
        logvar = self.net(torch.cat([rgb, hole, d], dim=1))
        return logvar.clamp(-8.0, 8.0)


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL: AMODAL DECODER  (training-only head for SLConfig's amod_enc term)
# ─────────────────────────────────────────────────────────────────────────────
class AmodalDecoder(nn.Module):
    """
    An actor's asset code (AmodalAssetEncoder's n_tok tokens, BEFORE layout /
    depth-rank / the composer transformer -- the per-actor code itself) ->
    its WHOLE appearance in the source view: RGB + amodal mask on a
    CROP_RES x CROP_RES grid over the actor's amodal box.

    `geom` (5) is where the visible part sits inside that box plus the box's
    log aspect (amodal_data.encoder_target / target_view_target). `view`
    (DELTA_DIM + POSE_DIM) is the camera move and the actor's source pose:
    the identity move asks for the source view, the sample's move for the
    TARGET view (SLConfig.amodal_view_weight). The decoder gets geometry the
    encoder does not, so the code only has to carry APPEARANCE. Training-only
    (and the probe's readout): not in the EMA, not in _load_bundle, not used
    at inference -- its job is to make "the code holds the whole actor" a
    supervised fact instead of a hope.
    """

    VIEW_DIM = DELTA_DIM + POSE_DIM

    def __init__(self, cross_attention_dim: int, n_tokens: int, res: int = CROP_RES):
        super().__init__()
        C = cross_attention_dim
        self.res = res
        self.code = nn.Sequential(nn.LayerNorm(n_tokens * C),
                                  nn.Linear(n_tokens * C, 512), nn.SiLU())
        self.geom = nn.Sequential(nn.Linear(5 * 12, 128), nn.SiLU(), nn.Linear(128, 512))
        self.view = nn.Sequential(nn.Linear(self.VIEW_DIM, 256), nn.SiLU(),
                                  nn.Linear(256, 512))
        self.fc = nn.Linear(512, 256 * 4 * 4)

        def up(i, o):
            return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                 nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.net = nn.Sequential(up(256, 128), up(128, 64), up(64, 32), up(32, 32))  # 4 -> 64
        self.out = nn.Conv2d(32, 4, 3, 1, 1)

    def forward(self, tokens: torch.Tensor, geom: torch.Tensor, view: torch.Tensor):
        """tokens (N, n_tok, C), geom (N, 5), view (N, VIEW_DIM)
        -> rgb (N,3,R,R) in [-1,1], mask logits (N,1,R,R)."""
        h = (self.code(tokens.flatten(1)) + self.geom(fourier_encode(geom.float(), 6))
             + self.view(view.float()))
        x = self.fc(F.silu(h)).view(-1, 256, 4, 4)
        x = self.out(self.net(x))
        if x.shape[-1] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear",
                              align_corners=False)
        return torch.tanh(x[:, :3]), x[:, 3:4]


def amodal_decoder_loss(rgb_p, mlogit, rgb, mask, hidden, hidden_weight: float):
    """L1 on the amodal pixels (hidden ones x hidden_weight) + 0.5 x BCE on the
    mask. All (N, c, R, R); rgb in [-1,1], mask/hidden in {0,1}."""
    w = mask * (1.0 + (hidden_weight - 1.0) * hidden)
    l_rgb = (w * (rgb_p - rgb).abs()).sum() / (3.0 * w.sum()).clamp(min=1.0)
    l_mask = F.binary_cross_entropy_with_logits(mlogit, mask)
    return l_rgb + 0.5 * l_mask


def rank_to_front(rank: np.ndarray, n_actors: int, k: int) -> np.ndarray:
    """Depth ranks with slot k moved to the front (0) and every actor that was
    in front of it pushed back by one -- the scene-graph edit "nothing stands
    in front of actor k". Pad slots (>= n_actors) are untouched."""
    out = np.array(rank, dtype=np.int64, copy=True)
    rk = int(rank[k])
    for j in range(int(n_actors)):
        if j != k and int(rank[j]) < rk:
            out[j] = int(rank[j]) + 1
    out[k] = 0
    return out


def blank_actor_in_cond(cond: np.ndarray, region: np.ndarray, simple_cls: int) -> np.ndarray:
    """(12, H, W) conditioning with `region` turned into a hole carrying only
    the actor's class: coarse RGB 0, hole 1, one-hot = simple_cls. What is
    left there for the generator to paint from is the actor's token."""
    out = np.array(cond, copy=True)
    out[0:3, region] = 0.0
    out[3, region] = 1.0
    out[4:, region] = 0.0
    out[4 + int(simple_cls), region] = 1.0
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  LOSS / METRIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def beta_nll_loss(pred: torch.Tensor, target: torch.Tensor,
                  logvar: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Gaussian negative log-likelihood with the beta-NLL correction
    (Seitzer et al. 2022) -- beta in (0,1] trades calibration for the
    fit quality plain NLL sacrifices. pred/target in [-1,1]."""
    var = logvar.exp()
    se = (pred - target).pow(2).mean(dim=1, keepdim=True)   # avg over RGB
    nll = 0.5 * (se / var + logvar)
    if beta > 0:
        nll = nll * var.detach().pow(beta)
    return nll.mean()


@torch.no_grad()
def compute_ause(err: torch.Tensor, unc: torch.Tensor, n_pts: int = 20) -> float:
    """
    Area Under the Sparsification Error. err, unc: 1-D per-pixel abs error
    and predicted uncertainty. Progressively drop the most-uncertain
    pixels (pred curve) vs. the highest-error pixels (oracle curve); AUSE
    is the mean gap between them, normalised. Lower is better; 0 = perfect
    ranking. Reported by eval_perception -- none of the six reviewed
    papers use it.
    """
    err = err.flatten().float()
    unc = unc.flatten().float()
    N = err.numel()
    if N < n_pts:
        return float("nan")
    order_u = torch.argsort(unc, descending=True)
    order_e = torch.argsort(err, descending=True)
    e2 = err.pow(2)
    fr = torch.linspace(0.0, 0.95, n_pts)
    pred, oracle = [], []
    for f in fr:
        k = max(int(N * (1.0 - f)), 1)
        pred.append(e2[order_u[N - k:]].mean().sqrt())
        oracle.append(e2[order_e[N - k:]].mean().sqrt())
    pred = torch.stack(pred); oracle = torch.stack(oracle)
    denom = oracle[0].clamp(min=1e-6)
    return float(((pred - oracle).clamp(min=0).mean() / denom))


ABLATIONS = ("no_actor_tokens", "no_layout", "no_depth_rank", "source_labels")


def ablation_of(slc) -> str:
    """'none', or the one matched ablation slc switches on."""
    on = [a for a in ABLATIONS if getattr(slc, f"abl_{a}", False)]
    if len(on) > 1:
        raise ValueError(f"a matched ablation switches off ONE piece; got {on}")
    return on[0] if on else "none"


def conditioning_image(slc, coarse, hole, seg_tgt, seg_src) -> torch.Tensor:
    """build_conditioning_image with the label channels this model is
    trained on: the rendered TARGET-view labels, or -- under the source_labels
    ablation -- the SOURCE view's own labels, which is what every model before
    2026-09-23 was conditioned on."""
    seg = seg_src if slc.abl_source_labels else seg_tgt
    return build_conditioning_image(coarse, hole, np.asarray(seg))


def with_source_labels(cond: torch.Tensor, seg_src) -> torch.Tensor:
    """(B, 12, H, W) conditioning with its label channels (4..11) replaced by
    the one-hot of seg_src, for a caller that was handed the target-label
    version (pipeline2_provenance builds it before dispatching). Matches
    build_conditioning_image's one-hot exactly."""
    out = cond.clone()
    seg = torch.as_tensor(np.asarray(seg_src), device=cond.device)
    n = cond.shape[1] - 4
    out[:, 4:] = torch.stack([(seg == c) for c in range(n)]).to(cond.dtype)
    return out


# sharpness_ratio, selection_score and psnr: imported
# from pipeline2_controlnet (shared with the ControlNet baseline).


# ─────────────────────────────────────────────────────────────────────────────
#  REAL (UNPAIRED) STREET-IMAGE DATASET  (idea C)
# ─────────────────────────────────────────────────────────────────────────────
class RealStreetDataset(Dataset):
    """
    A folder of ordinary street photos, NO target views. Each item is
    parsed with the same estimator path infer_single_image uses
    (SceneParser -> Depth Anything / Mask2Former, then Person/Vehicle/
    Background modules) to get a coarse render + hole mask + seg + the
    per-actor asset inputs, plus a randomly sampled synthetic camera
    delta. The parse is expensive, so its output is cached to disk keyed
    by a content hash (same atomic-write pattern as CoarseBatchBuilder).

    Only the self-supervised terms (identity / inverse / compose) and the
    realism loss use these items -- there is no anchor / NLL term without
    a ground-truth target.
    """

    def __init__(self, real_dir: str, cfg: Config, slc: SLConfig,
                 cache_dir: Optional[str] = None):
        self.cfg, self.slc = cfg, slc
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        self.paths = sorted(p for e in exts
                            for p in glob.glob(os.path.join(real_dir, "**", e),
                                               recursive=True))
        if not self.paths:
            raise FileNotFoundError(f"No images found under {real_dir}")
        self.cache_dir = Path(cache_dir or (Path(real_dir) / "_parse_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._parts = None   # lazily built per worker (models are not fork-safe)
        self._renderer = CoarseRenderer(cfg)
        self._bg = BackgroundModule(cfg)
        log.info(f"RealStreetDataset: {len(self.paths)} images, cache {self.cache_dir}")

    def __len__(self):
        return len(self.paths)

    def _parts_pipeline(self):
        if self._parts is None:
            self._parts = Pipeline2(refinement_model=None, cfg=self.cfg, device="cpu")
        return self._parts

    def _cache_path(self, path: str) -> Path:
        # The parse models and label tables are part of the key: caches
        # written before the 2026-09-23 real-photo fixes hold relative
        # (inverted) depth and mis-mapped labels, and must not be reused.
        # So is the camera-height depth rescale (2026-09-27).
        key = (f"{path}:{os.path.getsize(path)}:{self.cfg.depth_model_id}:"
               f"{self.cfg.seg_model_id}:v2")
        if self.cfg.real_camera_height_m:
            key += f":h{self.cfg.real_camera_height_m}"
        # ...and the calibrations without a known height (2026-10-31)
        if getattr(self.cfg, "real_depth_ruler_m", None):
            key += f":r{self.cfg.real_depth_ruler_m}"
        if getattr(self.cfg, "real_depth_global_scale", None):
            key += f":s{self.cfg.real_depth_global_scale}"
        h = hashlib.md5(key.encode()).hexdigest()[:16]
        return self.cache_dir / f"{h}.npz"

    def _parse_uncached(self, image_np: np.ndarray) -> dict:
        parsed = self._parts_pipeline().parser.parse(image_np)
        seg = parsed["label_map"].astype(np.int32)       # simple 0-7 already
        inst = parsed.get("instance_map")
        if inst is None:
            inst = np.zeros_like(seg)
        return dict(seg=seg, inst=inst.astype(np.int32),
                    depth=parsed["depth_map"].astype(np.float32))

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]
        H, W = self.cfg.image_h, self.cfg.image_w
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (W, H))

        cpath = self._cache_path(path)
        if cpath.exists():
            try:
                with np.load(cpath) as z:
                    seg, inst, depth = z["seg"], z["inst"], z["depth"]
            except Exception:
                seg = inst = depth = None
        else:
            seg = inst = depth = None

        if seg is None:
            pr = self._parse_uncached(img)
            seg, inst, depth = pr["seg"], pr["inst"], pr["depth"]
            tmp = cpath.with_suffix(unique_tmp_suffix(".npz"))
            try:
                np.savez_compressed(tmp, seg=seg, inst=inst, depth=depth)
                os.replace(tmp, cpath)
            except Exception:
                Path(tmp).unlink(missing_ok=True)

        move = syn_move(sample_syn_delta(self.slc))
        # For the real stream the coarse render is only needed as a bg
        # token summary + hole mask + target labels, so no actor proxies.
        coarse, hole, seg_tgt = self._cheap_coarse(img, seg, inst, depth, move)
        assets = extract_actor_assets(img, seg, inst, depth, move,
                                      self.cfg, self._renderer, self.slc)

        cond = conditioning_image(self.slc, coarse, hole, seg_tgt, seg)   # (12,H,W) [0,1]
        return dict(
            src_rgb=torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1),
            cond=cond,
            delta=move.encode(self.cfg),
            crops=torch.from_numpy(assets["crops"]),
            class_id=torch.from_numpy(assets["class_id"]),
            pose=torch.from_numpy(assets["pose"]),
            tgt_uv=torch.from_numpy(assets["tgt_uv"]),
            tgt_iz=torch.from_numpy(assets["tgt_iz"]),
            tgt_box=torch.from_numpy(assets["tgt_box"]),
            rank=torch.from_numpy(assets["rank"]),
            n_actors=torch.tensor(assets["n_actors"], dtype=torch.long),
            is_real=torch.tensor(1, dtype=torch.long),
            sample_name=self._cache_path(path).stem,
        )

    def _cheap_coarse(self, img, seg, inst, depth, move: CameraMove):
        """The lifted point cloud alone, rendered for `move`: coarse RGB,
        hole mask and TARGET-view labels, without the actor proxies (the real
        stream's supervision is the token stream, not coarse fidelity). Until
        2026-09-23 this was a hand-rolled warp of labels 3-6 only, with the
        SOURCE labels in the conditioning."""
        bg = self._bg.build({"depth_map": depth, "label_map": seg,
                             "instance_map": inst}, img)
        return self._renderer.render([], [], bg, None, move=move, return_seg=True)


# ─────────────────────────────────────────────────────────────────────────────
#  DISCRIMINATOR  (real-image realism; only used when --real_dir is given)
# ─────────────────────────────────────────────────────────────────────────────
class RGBPatchDiscriminator(nn.Module):
    """PatchGAN over a plain RGB image (no coarse concat -- the real
    stream has no aligned coarse target to pair). Structure mirrors
    pipeline2_carla_v2.PatchDiscriminator so the same d_lr_multiplier /
    d_label_smoothing / d_update_every stabilisation carries over."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.GroupNorm(8, 256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 1, 1), nn.GroupNorm(8, 512), nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.model(x)


class EMA:
    """Exponential moving average of the trainable weights.

    Held in fp32 regardless of the wrapped params' dtype. `apply()` is a
    context manager that swaps the EMA weights in for evaluation/sampling
    and restores the live ones afterwards, so training is unaffected.
    """

    def __init__(self, params, decay: float = 0.999):
        self.decay = decay
        self.params = [p for p in params if p.requires_grad]
        self.shadow = [p.detach().clone().float() for p in self.params]
        self._backup = None

    @torch.no_grad()
    def update(self):
        # One fused multi-tensor op per call instead of two kernel launches per
        # tensor (~1,000 tensors on the cap backbone). Same arithmetic:
        # shadow = d * shadow + (1 - d) * p. .float() of an fp32 param is the
        # param itself (no copy).
        d = self.decay
        torch._foreach_mul_(self.shadow, d)
        torch._foreach_add_(self.shadow, [p.detach().float() for p in self.params],
                            alpha=1.0 - d)

    @contextlib.contextmanager
    def apply(self):
        self._backup = [p.detach().clone() for p in self.params]
        try:
            with torch.no_grad():
                for sh, p in zip(self.shadow, self.params):
                    p.data.copy_(sh.to(p.dtype))
            yield
        finally:
            with torch.no_grad():
                for b, p in zip(self._backup, self.params):
                    p.data.copy_(b)
            self._backup = None

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd):
        shadow = sd.get("shadow")
        if not shadow or len(shadow) != len(self.shadow):
            log.warning(f"EMA state has {0 if not shadow else len(shadow)} tensors but "
                        f"the model has {len(self.shadow)} trainable params -- "
                        f"reinitialising EMA from the current weights.")
            return
        for sh, src in zip(self.shadow, shadow):
            if sh.shape != src.shape:
                log.warning("EMA shape mismatch -- reinitialising EMA.")
                return
        self.shadow = [t.detach().clone().float() for t in shadow]
        self.decay = sd.get("decay", self.decay)


def _prefetched(loader, build, pool=None):
    """Yield (built, raw_batch, seconds_blocked, error) for every batch of
    `loader`, running `build(raw_batch)` ONE BATCH AHEAD on `pool` (a
    one-worker ThreadPoolExecutor) so it overlaps the caller's GPU step --
    pipeline2_controlnet.ControlNetTrainer._built_batches, for this trainer.
    `error` is the exception build raised (built is None then): the caller
    logs and skips that batch, as it did before. pool None = build inline,
    the old serial behaviour. numpy, cv2 and file reads release the GIL, so
    one thread is real overlap. Only that one thread ever calls build, so the
    coarse cache sees no new concurrency; a batch the caller abandons
    (break) is waited for, so nothing is left running into validation."""
    def safe(raw):
        try:
            return build(raw), None
        except Exception as e:                      # noqa: BLE001 -- reported to the caller
            return None, e

    if pool is None:
        for raw in loader:
            t0 = time.perf_counter()
            out, err = safe(raw)
            yield out, raw, time.perf_counter() - t0, err
        return
    fut = prev = None
    try:
        for raw in loader:
            if fut is None:                         # prime the pipeline
                fut, prev = pool.submit(safe, raw), raw
                continue
            t0 = time.perf_counter()
            out, err = fut.result()
            waited = time.perf_counter() - t0
            fut, done = pool.submit(safe, raw), prev   # next build starts BEFORE the yield
            prev = raw
            yield out, done, waited, err
        if fut is not None:                         # drain the last one
            t0 = time.perf_counter()
            out, err = fut.result()
            fut = None
            yield out, prev, time.perf_counter() - t0, err
    finally:
        if fut is not None:
            fut.result()


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class CompositionalTrainer:

    def __init__(self, cfg: Config, slc: SLConfig, data_dir: str, output_dir: str,
                 pretrained_model: str = DEFAULT_PRETRAINED_MODEL,
                 real_dir: Optional[str] = None,
                 coarse_cache_dir: Optional[str] = None,
                 use_coarse_cache: bool = True,
                 mixed_precision: str = "no", compile_model: bool = True,
                 grad_checkpoint: bool = True, smoke_steps: int = 0,
                 amodal_dir: Optional[str] = None,
                 amodal_cache_dir: Optional[str] = None,
                 prefetch: bool = True):
        self.cfg, self.slc = cfg, slc
        # Build the NEXT batch's conditioning (coarse-cache read, 12-channel
        # one-hot, actor assets: ~20 ms a sample, measured) on a worker thread
        # while the GPU runs this step -- the ControlNet baseline's
        # _built_batches. It used to run serially on the main thread with the
        # GPU idle (~4 min an epoch at batch 8). --no_prefetch restores that.
        self._prefetch_pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
        if bool(amodal_dir) != bool(slc.amodal_on):
            raise ValueError("amodal_dir and slc.amodal_on must be set together")
        if slc.amodal_plain and not slc.amodal_on:
            raise ValueError("amodal_plain is a control ON the amodal stream: it needs amodal_dir")
        # SLConfig.actor_dropout_p (2026-10-19): refused before SD is loaded when
        # a dropped row would not be the samplers' no-actor branch.
        check_actor_dropout(slc)
        # >0 = pre-flight mode: run this many train/val batches of ONE epoch,
        # render a sample grid, then exit without checkpointing. Exists
        # because jobs 62908089 / 62908990 / 63098303 each burned ~1h of
        # data staging before dying on their first training step. Running
        # this against the PERSISTENT /scratch data before the rsync catches
        # that whole class of bug (loss-graph, dtype, shape) in ~2 min.
        self.smoke_steps = smoke_steps
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pretrained_model = pretrained_model

        self.accelerator = Accelerator(mixed_precision=mixed_precision)
        self.device = self.accelerator.device
        self.weight_dtype = {"no": torch.float32, "fp16": torch.float16,
                             "bf16": torch.bfloat16}[self.accelerator.mixed_precision]

        log.info(f"Loading frozen SD from '{pretrained_model}' ...")
        self.vae, self.unet, self.noise_scheduler = load_frozen_sd(
            pretrained_model, self.device, self.weight_dtype)

        # ControlNet: built from the pristine UNet BEFORE LoRA injection
        # (same key-name-copy hazard as in pipeline2_controlnet.py).
        self.controlnet = ControlNetModel.from_unet(
            self.unet, conditioning_channels=CONDITIONING_CHANNELS).to(self.device)
        add_unet_lora(self.unet, slc.unet_lora_rank)   # SLConfig's, not Config's -- see SLConfig
        # AFTER add_unet_lora (unfreeze_unet_up_blocks also unfreezes the
        # PEFT base_layer weights) and after ControlNetModel.from_unet above.
        self.unet_unfrozen_names = (unfreeze_unet_up_blocks(self.unet)
                                    if slc.unet_unfreeze_up_blocks else [])
        unfrozen_set = set(self.unet_unfrozen_names)
        self.unet_lora_params = [p for n, p in self.unet.named_parameters()
                                 if p.requires_grad and n not in unfrozen_set]
        self.unet_unfrozen_params = [p for n, p in self.unet.named_parameters()
                                     if n in unfrozen_set]
        if getattr(slc, "grounded_tokens", False):
            # SLConfig.grounded_tokens. The consistency terms re-pose the scene
            # under SYNTHETIC moves for which no target box exists, and the
            # real stream has no target view at all: refuse rather than ground
            # tokens on the wrong boxes.
            if slc.w_identity > 0 or slc.w_inverse > 0 or slc.w_compose > 0:
                raise ValueError("grounded_tokens needs the consistency terms off "
                                 "(--w_identity 0 --w_inverse 0 --w_compose 0)")
            if real_dir:
                raise ValueError("grounded_tokens does not support --real_dir")
            n_l = install_grounded_attention(self.unet, self.controlnet)
            log.info(f"Grounded actor tokens: region-masked cross-attention on {n_l} "
                     f"attention layers | token grid {slc.actor_tok_grid or 'off'} "
                     f"(subgrid {slc.region_subgrid}) | dilate {slc.region_dilate} "
                     f"| max_actors {slc.max_actors}")
        elif getattr(slc, "mask_pad_tokens", False):
            n_l = install_grounded_attention(self.unet, self.controlnet)
            log.info(f"Padded actor slots masked out of cross-attention on {n_l} attention "
                     f"layers (UNet + ControlNet; SLConfig.mask_pad_tokens)")
        if getattr(slc, "clip_heads_separately", False):
            log.info("Gradient clipping: generator and auxiliary heads (uncertainty, amodal "
                     "decoder) clipped separately (SLConfig.clip_heads_separately)")
        if getattr(slc, "cfg_null_image", False) or getattr(slc, "w_recon", 0) \
                or getattr(slc, "anchor_weight_norm", False):
            log.info(f"ControlNet-parity switches: cfg_null_image={slc.cfg_null_image} "
                     f"w_recon={slc.w_recon} anchor_weight_norm={slc.anchor_weight_norm} "
                     f"| min_snr_gamma={slc.min_snr_gamma} ema_decay={slc.ema_decay} "
                     f"lr_schedule={slc.lr_schedule}")
        if float(getattr(slc, "actor_dropout_p", 0.0) or 0.0) > 0:
            log.info(f"Actor-stream dropout: p={slc.actor_dropout_p:g} per sample (n_actors -> 0, "
                     f"bg / camera / image kept; SLConfig.actor_dropout_p)"
                     + (" -- INERT under abl_no_actor_tokens: no actor stream to drop"
                        if slc.abl_no_actor_tokens else ""))

        # Gradient checkpointing on the two modules whose activations
        # dominate a training step. Essential here, not optional: unlike the
        # ControlNet backend (one UNet+ControlNet forward per step), this
        # trainer runs the UNet ~4-6x per step (anchor + identity +
        # equivariance x2/x3 + optionally NLL). Diffusers gates checkpointing
        # on module.training, so train_epoch's .train() calls actually
        # arm it. Skipped automatically under torch.no_grad() (validate,
        # the no-grad NLL forward) -- nothing to checkpoint there.
        if grad_checkpoint:
            for m in (self.unet, self.controlnet):
                if hasattr(m, "enable_gradient_checkpointing"):
                    m.enable_gradient_checkpointing()

        cad = self.unet.config.cross_attention_dim
        self.composer = SceneComposer(cad, slc).to(self.device)
        self.unc_head = UncertaintyHead().to(self.device)
        # Frozen VGG16 features for the pixel-space perceptual anchor
        # (_pixel_loss). Its own params are requires_grad=False, so it never
        # enters the optimizer -- it is a loss, not a trainable module.
        self.percep = PerceptualLoss(device=str(self.device))

        self.use_real = real_dir is not None
        self.disc = RGBPatchDiscriminator().to(self.device) if self.use_real else None

        # Training-only amodal head (SLConfig.amodal_*). In the optimizer, NOT
        # in the EMA list below: _apply_ema_shadow's ordering contract with
        # _load_bundle covers exactly controlnet + composer + unc_head + LoRA.
        # Not built for the extra-data control: amod_enc does not run there.
        self.amodal_head = (AmodalDecoder(cad, slc.n_tok_actor).to(self.device)
                            if slc.amodal_on and not slc.amodal_plain else None)

        trainable = (list(self.controlnet.parameters())
                     + list(self.composer.parameters())
                     + list(self.unc_head.parameters())
                     + self.unet_lora_params)
        if self.amodal_head is not None:
            trainable = trainable + list(self.amodal_head.parameters())
        groups = [{"params": trainable, "lr": cfg.lr}]
        if self.unet_unfrozen_params:
            # Own group, as in the ControlNet baseline: low LR, and no weight
            # decay on pretrained weights (decay pulls them toward zero, away
            # from the SD prior they are being adapted from).
            groups.append({"params": self.unet_unfrozen_params,
                           "lr": slc.unet_unfrozen_lr, "weight_decay": 0.0})
        self.opt = torch.optim.AdamW(groups, lr=cfg.lr)
        trainable = trainable + self.unet_unfrozen_params
        # Real schedule is built in train(), where this run's epoch span is
        # known (see _build_lr_sched). Placeholder keeps _ckpt/save paths
        # valid if anything touches it earlier.
        self.lr_sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda _s: 1.0)
        if self.use_real:
            self.opt_d = torch.optim.AdamW(self.disc.parameters(),
                                           lr=cfg.lr * cfg.d_lr_multiplier)

        # ── upstream data plumbing (identical to the ControlNet backend) ──
        parts_pipeline = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
        self.coarse_builder = CoarseBatchBuilder(
            cfg, parts_pipeline, data_dir,
            cache_dir=coarse_cache_dir, use_cache=use_coarse_cache)
        self.renderer = CoarseRenderer(cfg)
        self.vae_latent_cache = VAELatentCache(
            base_dir=self.coarse_builder.cache_dir,
            coarse_cache_version=cfg.coarse_cache_key(),
            pretrained_model=pretrained_model, use_cache=use_coarse_cache)

        train_ds = CARLADataset(data_dir, cfg, split="train", val_split=cfg.val_split)
        val_ds = CARLADataset(data_dir, cfg, split="val", val_split=cfg.val_split)
        self.train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                       num_workers=4, pin_memory=True, drop_last=True)
        self.val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                                     num_workers=2, pin_memory=True)
        self.real_loader = None
        if self.use_real:
            real_ds = RealStreetDataset(real_dir, cfg, slc)
            self.real_loader = DataLoader(real_ds, batch_size=cfg.batch_size, shuffle=True,
                                          num_workers=4, pin_memory=True, drop_last=True)
            self._real_iter = iter(self.real_loader)

        # AMODAL STREAM: its own dataset, its own coarse cache (sample names
        # restart at 0 there and would collide with --data_dir's in a shared
        # cache), only samples that carry amodal.npz.
        self.amodal_dir = Path(amodal_dir) if amodal_dir else None
        self.amodal_loader = None
        if slc.amodal_on:
            self.amodal_gate = AmodalGate(min_agree_psnr=slc.amodal_min_psnr)
            self.amodal_builder = CoarseBatchBuilder(
                cfg, parts_pipeline, amodal_dir, cache_dir=amodal_cache_dir,
                use_cache=use_coarse_cache)
            amodal_ds = CARLADataset(amodal_dir, cfg, split="train", val_split=cfg.val_split)
            n_all = len(amodal_ds.samples)
            amodal_ds.samples = [d for d in amodal_ds.samples if (d / AMODAL_FILE).is_file()]
            if not amodal_ds.samples:
                raise SystemExit(f"--amodal_dir {amodal_dir}: no TRAIN-town samples with "
                                 f"{AMODAL_FILE} (collect with amodal_capture.py)")
            # Weighted toward occluded content. The collection keeps v4's
            # camera distribution, so most actors are barely hidden: on the
            # first 415 Town01 pairs only ~0.5 usable actors per pair were
            # >= 10% hidden in the source view (~4 usable in all). A sample's
            # weight is 0.25 + its count of usable actors >= 10% hidden in
            # either view, so the amodal terms see mostly the cases they
            # exist for without throwing the rest away.
            weights, n_occ = [], 0
            for d in amodal_ds.samples:
                k = 0
                try:
                    rec = load_amodal(d)
                    k = sum(1 for j in range(rec.n) for v in ("src", "tgt")
                            if self.amodal_gate.usable(rec, j, v)
                            and hidden_fraction(rec, j, v) >= 0.1)
                except Exception as e:
                    log.debug(f"amodal weight: {d.name}: {e}")
                weights.append(0.25 + k)
                n_occ += int(k > 0)
            sampler = torch.utils.data.WeightedRandomSampler(
                weights, num_samples=len(weights), replacement=True)
            self.amodal_loader = DataLoader(amodal_ds, batch_size=cfg.batch_size,
                                            sampler=sampler, num_workers=2, pin_memory=True,
                                            drop_last=True)
            log.info(f"AMODAL sampler: {n_occ}/{len(weights)} samples hold an actor >= 10% "
                     f"hidden; they get {100 * sum(w for w in weights if w > 0.25) / sum(weights):.0f}% "
                     f"of the draws")
            self._amodal_iter = iter(self.amodal_loader)
            log.info(f"AMODAL stream: {len(amodal_ds.samples)}/{n_all} train samples with "
                     f"{AMODAL_FILE} in {amodal_dir} | coarse cache "
                     f"{self.amodal_builder.cache_status()} | every {slc.amodal_every} steps, "
                     f"w_enc={slc.w_amodal_enc} w_tgt={slc.w_amodal_tgt} "
                     f"cue={'on' if slc.amodal_cue else 'off'}"
                     + (" | PLAIN: extra-data control, real target views, no amod_enc"
                        if slc.amodal_plain else ""))
        elif slc.amodal_cue:
            log.info("amodal_cue ON without the amodal stream (encoder input only)")

        prepared = self.accelerator.prepare(
            self.controlnet, self.composer, self.unc_head, self.opt)
        self.controlnet, self.composer, self.unc_head, self.opt = prepared
        if self.amodal_head is not None:
            self.amodal_head = self.accelerator.prepare(self.amodal_head)
        if self.use_real:
            self.disc, self.opt_d = self.accelerator.prepare(self.disc, self.opt_d)

        if compile_model and needs_attn_processor(slc):
            log.warning("torch.compile skipped: grounded tokens / pad masking use a custom "
                        "attention processor that reads a per-call region object "
                        "(graph breaks)")
            compile_model = False
        if compile_model:
            self.controlnet = torch.compile(self.controlnet, mode="default")
            self.unet = torch.compile(self.unet, mode="default")

        # The UNet's trainable tensors in NATURAL parameter order (LoRA and,
        # if unfrozen, up_blocks interleaved): _apply_ema_shadow rebuilds the
        # list that way, and with up_blocks frozen it is exactly the old
        # unet_lora_params list, so older checkpoints still line up.
        self.ema = EMA(list(self.controlnet.parameters())
                       + list(self.composer.parameters())
                       + list(self.unc_head.parameters())
                       + [p for p in self.unet.parameters() if p.requires_grad],
                       decay=slc.ema_decay)
        log.info(f"EMA enabled (decay={slc.ema_decay}) over "
                 f"{len(self.ema.params)} trainable tensors")
        self._sampled_eval_batch = None      # fixed subset, built on first use
        self.history, self._best_val = [], float("inf")
        n_tr = sum(p.numel() for p in trainable)
        log.info(f"CompositionalTrainer | device={self.device} "
                 f"| mp={self.accelerator.mixed_precision} "
                 f"| train={len(train_ds)} val={len(val_ds)} "
                 f"| real={'on' if self.use_real else 'off'}")
        log.info(f"Trainable: {n_tr/1e6:.1f}M (ControlNet + composer + unc head "
                 f"+ {sum(p.numel() for p in self.unet_lora_params)/1e6:.1f}M UNet LoRA"
                 + (f" + {sum(p.numel() for p in self.unet_unfrozen_params)/1e6:.1f}M "
                    f"unfrozen UNet up_blocks @ lr={slc.unet_unfrozen_lr:g}"
                    if self.unet_unfrozen_params else "") + ")")
        log.info(f"Coarse cache: {self.coarse_builder.cache_status()}")

    # ── conditioning assembly ───────────────────────────────────────────
    def _carla_assets(self, batch: dict, i: int, move: CameraMove) -> dict:
        src = ((batch["src_rgb"][i].permute(1, 2, 0).numpy() + 1.0) * 127.5).astype(np.uint8)
        seg = batch["src_seg"][i, 0].numpy().astype(np.int32)
        inst = batch["src_instance"][i, 0].numpy().astype(np.int32)
        depth = batch["src_depth"][i, 0].numpy()
        return extract_actor_assets(src, seg, inst, depth, move,
                                    self.cfg, self.renderer, self.slc)

    def _build_carla_batch(self, batch: dict, builder=None):
        """-> cond(B,12,H,W)[0,1], tgt(B,3,H,W)[-1,1], delta_v(B,DELTA_DIM),
        asset-dict of stacked tensors, sample_names. `builder` defaults to
        the --data_dir coarse builder (the amodal stream passes its own)."""
        builder = builder or self.coarse_builder
        B = batch["src_rgb"].shape[0]
        conds, assets = [], []
        for i in range(B):
            coarse, hole, seg_tgt = builder.render_raw(batch, i)
            conds.append(conditioning_image(self.slc, coarse, hole, seg_tgt,
                                            batch["src_seg"][i, 0].numpy()))
            move = CameraMove.decode(batch["delta"][i], self.cfg)
            assets.append(self._carla_assets(batch, i, move))
        cond = torch.stack(conds)
        A = self.slc.max_actors
        pack = lambda k, dt: torch.stack([torch.as_tensor(a[k], dtype=dt) for a in assets])
        asset_t = dict(
            crops=pack("crops", torch.float32),
            class_id=pack("class_id", torch.long),
            pose=pack("pose", torch.float32),
            tgt_uv=pack("tgt_uv", torch.float32),
            tgt_iz=pack("tgt_iz", torch.float32),
            tgt_box=pack("tgt_box", torch.float32),
            rank=pack("rank", torch.long),
            inst_id=pack("inst_id", torch.long),
            n_actors=torch.tensor([a["n_actors"] for a in assets], dtype=torch.long),
        )
        return cond, batch["tgt_rgb"], batch["delta"], asset_t, batch["sample_name"]

    def _compose(self, cond, delta_v, assets, zero_actors: bool = False,
                 override_delta: Optional[torch.Tensor] = None,
                 override_layout: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                 cond_dropout: bool = False):
        """Run SceneComposer -> encoder_hidden_states (B, L, C).
        override_delta / override_layout re-pose the same actors for a
        different camera move or layout. Every call runs the WHOLE composer
        again (bg CNN and asset encoder included), so the four calls a
        consistency step makes encode the same crops four times: sharing them
        would join the graphs that train_epoch backwards separately (see
        _compose_loss). zero_actors drops the object stream (identity check).
        cond_dropout: with prob slc.cond_dropout_p, return the learned null
        sequence instead (for the WHOLE batch -- the legacy rule; parity's
        per-sample rule lives in _anchor_loss) -- trains the unconditional
        branch that makes classifier-free guidance possible at sampling time.
        self._last_compose_null records whether this call returned it."""
        self._last_compose_null = False
        if cond_dropout and self.slc.cond_dropout_p > 0 \
                and random.random() < self.slc.cond_dropout_p:
            composer = self.accelerator.unwrap_model(self.composer)
            self._last_compose_null = True
            return composer.null_sequence(cond.shape[0], self.device)
        d = override_delta if override_delta is not None else delta_v
        tgt_uv = assets["tgt_uv"]; tgt_iz = assets["tgt_iz"]
        if override_layout is not None:
            tgt_uv, tgt_iz = override_layout
        n_act = torch.zeros_like(assets["n_actors"]) if zero_actors else assets["n_actors"]
        dev = self.device
        # Composer weights stay fp32 (accelerate doesn't cast module params
        # under bf16 -- autocast handles compute), so feed it fp32 tensors
        # and let autocast do the downcasting internally. The returned
        # sequence then enters _pred's own autocast region for ControlNet/
        # UNet. Passing bf16 tensors into the fp32 composer OUTSIDE an
        # autocast context (which is where _compose is called from) would
        # be a hard dtype-mismatch error under --mixed_precision bf16.
        with self.accelerator.autocast():
            return self.composer(
                cond.to(dev).float(), d.to(dev).float(),
                assets["crops"].to(dev).float(), assets["class_id"].to(dev),
                assets["pose"].to(dev).float(), tgt_uv.to(dev).float(),
                tgt_iz.to(dev).float(), assets["rank"].to(dev), n_act.to(dev),
            )

    # ── diffusion core ─────────────────────────────────────────────────
    def _region(self, assets, zero_actors: bool = False) -> Optional[ActorRegion]:
        """ActorRegion for this batch under SLConfig.grounded_tokens, else None."""
        return actor_region(self.slc, assets, (self.cfg.image_h // 8, self.cfg.image_w // 8),
                            zero_actors=zero_actors)

    def _pred(self, latents, ehs, cond_img=None, t=None, noise=None, t_max=None,
              region: Optional[ActorRegion] = None):
        """One UNet(+ControlNet if cond_img) forward. Returns
        (model_pred, pred_x0, eps_target, t, alphas_cumprod_t). cond_img
        None -> ControlNet residuals omitted (self-supervised terms, so
        viewpoint must flow through `ehs`). `region` (grounded tokens) masks
        the cross-attention of both networks; None = the old attention.

        t_max caps the sampled timestep. The anchor term leaves it None
        (full 0..1000 epsilon training). The consistency terms
        (identity/equivariance/inverse) pass a LOW t_max (~250): they
        compare single-step x0 ESTIMATES, and a single-step x0 estimate is
        only accurate at low noise -- job 62917472's first 3-epoch run had
        train_inv dead flat at ~0.34 and train_ident at ~0.23 across all 3
        epochs precisely because, sampled over the full range, most of
        those MSEs was irreducible sampling noise, not learnable model
        error. Same lesson as the ControlNet backend's lambda_recon
        needing an alpha_t weight."""
        bsz = latents.shape[0]
        if t is None:
            hi = t_max or self.noise_scheduler.config.num_train_timesteps
            t = torch.randint(0, int(hi), (bsz,), device=latents.device).long()
        if noise is None:
            noise = torch.randn_like(latents)
        noisy = self.noise_scheduler.add_noise(latents, noise, t)
        rk = region_kwargs(region, bsz)
        with self.accelerator.autocast():
            down, mid = (None, None)
            if cond_img is not None:
                down, mid = self.controlnet(
                    noisy, t, encoder_hidden_states=ehs,
                    controlnet_cond=cond_img.to(self.device, self.weight_dtype),
                    return_dict=False, **rk)
                down = [r.to(self.weight_dtype) for r in down]
                mid = mid.to(self.weight_dtype)
            model_pred = self.unet(
                noisy, t, encoder_hidden_states=ehs,
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid, return_dict=False, **rk)[0]
        ac = self.noise_scheduler.alphas_cumprod.to(latents.device)[t].float().view(-1, 1, 1, 1)
        sa, soma = ac.clamp(1e-4).sqrt(), (1 - ac).clamp(1e-4).sqrt()
        if self.noise_scheduler.config.prediction_type == "epsilon":
            pred_x0 = (noisy.float() - soma * model_pred.float()) / sa
            eps_target = noise
        else:
            pred_x0 = sa * noisy.float() - soma * model_pred.float()
            eps_target = self.noise_scheduler.get_velocity(latents, noise, t)
        return model_pred, pred_x0, eps_target, t, ac

    def _decode(self, latents):
        img = self.vae.decode(latents.to(self.weight_dtype) / self.vae.config.scaling_factor,
                              return_dict=False)[0]
        return img.float().clamp(-1, 1)

    @torch.no_grad()
    def _encode_src(self, src_rgb: torch.Tensor) -> torch.Tensor:
        """VAE-encode a source image to a scaled latent. Not routed through
        VAELatentCache: that cache's namespaces ('tgt'/'coarse') are keyed
        by sample_name and would collide with the tgt latent for the same
        name -- and the real stream has no stable name at all. One extra
        frozen-VAE encode per step is the price; the heavy VAE DECODES are
        what --heavy_every actually gates."""
        src = src_rgb.to(self.device, self.weight_dtype)
        return self.vae.encode(src).latent_dist.sample() * self.vae.config.scaling_factor

    # ── the loss streams ───────────────────────────────────────────────
    def _anchor_loss(self, cond, tgt, delta_v, assets, names, train: bool = True):
        """Paired CARLA epsilon-MSE, hole-down-weighted, min-SNR-gamma
        reweighted. ControlNet ON. Conditioning dropout active here (this
        is the term the CFG uncond branch has to be able to stand in for).

        Returns the epsilon loss, or (epsilon loss, recon loss) when
        slc.w_recon > 0 -- the two share one graph, so train_epoch backwards
        them together. The SLConfig parity switches (cfg_null_image,
        anchor_weight_norm, w_recon) reproduce pipeline2_controlnet's
        _diffusion_loss; with all of them off this is the old term exactly.
        train=False (validate) applies no dropout under cfg_null_image, as
        ControlNet's validate() does; the legacy path keeps its old (per-batch,
        dropout-in-validation) behaviour so val_anchor stays comparable with
        every earlier run."""
        slc = self.slc
        null_img = bool(getattr(slc, "cfg_null_image", False))
        w_recon = float(getattr(slc, "w_recon", 0.0) or 0.0)
        tgt = tgt.to(self.device, self.weight_dtype)
        with torch.no_grad():
            latents = self.vae_latent_cache.encode(self.vae, tgt, list(names), "tgt")
        # SLConfig.actor_dropout_p (2026-10-19): per-sample actor-stream dropout,
        # the training half of three-branch guidance. Dropped rows go through
        # drop_actor_rows (n_actors -> 0), so the region and the sequence composed
        # below are the samplers' no-actor branch: actor tokens zeroed and masked,
        # bg / camera / ControlNet image kept. Drawn before the CFG drop, which is
        # unchanged (a row both take just gets the null branch). Training only,
        # and NO random draw when off or under abl_no_actor_tokens.
        p_a = float(getattr(slc, "actor_dropout_p", 0.0) or 0.0)
        adrop = None
        self._last_actor_drop_frac = None
        if train and p_a > 0 and not getattr(slc, "abl_no_actor_tokens", False):
            adrop = torch.rand(cond.shape[0]) < p_a
            self._last_actor_drop_frac = float(adrop.float().mean())
            if bool(adrop.any()):
                assets = drop_actor_rows(assets, adrop)
            else:
                adrop = None
        region = self._region(assets)
        cond_in, drop = cond, None
        if null_img:
            ehs = self._compose(cond, delta_v, assets)
            B = cond.shape[0]
            if train and slc.cond_dropout_p > 0:
                drop = torch.rand(B) < slc.cond_dropout_p
                if bool(drop.any()):
                    null = self.accelerator.unwrap_model(self.composer).null_sequence(
                        B, self.device).to(ehs.dtype)
                    ehs = torch.where(drop.to(self.device).view(-1, 1, 1), null, ehs)
                    # cond may already be on the GPU (train_epoch moves it once)
                    cond_in = torch.where(drop.to(cond.device).view(-1, 1, 1, 1),
                                          torch.zeros_like(cond), cond)
                else:
                    drop = None
        else:
            ehs = self._compose(cond, delta_v, assets, cond_dropout=True)
        model_pred, pred_x0, eps_target, t, ac = self._pred(latents, ehs, cond_img=cond_in,
                                                            region=region)
        if train:
            # For _nll_loss under slc.nll_reuse_anchor: this step's one-step x0 and
            # which rows saw their conditioning (the legacy dropout swaps the
            # whole batch's tokens; parity drops rows).
            B_ = model_pred.shape[0]
            if null_img:
                keep = torch.ones(B_, dtype=torch.bool) if drop is None else ~drop.cpu()
            else:
                keep = torch.full((B_,), not getattr(self, "_last_compose_null", False))
            if adrop is not None:
                keep = keep & ~adrop.cpu()     # an actor-dropped row did not see its actors
            self._anchor_aux = {"x0": pred_x0.detach(), "keep": keep}
        hole = cond[:, 3:4].to(self.device)
        hlat = F.interpolate(hole.float(), size=model_pred.shape[-2:], mode="area")
        w = (1 - hlat) + slc.hole_pixel_weight * hlat
        if getattr(slc, "anchor_weight_norm", False):
            w = w / w.mean().clamp(min=1e-6)
        if drop is not None:
            # A dropped row saw no conditioning anywhere: hole weighting from
            # its (hidden) geometry would be inconsistent -- uniform, as in
            # ControlNet's _diffusion_loss.
            w = torch.where(drop.to(self.device).view(-1, 1, 1, 1), torch.ones_like(w), w)
        if slc.min_snr_gamma > 0:
            # min-SNR-gamma (Hang et al. 2023): down-weight the low-noise
            # timesteps that otherwise dominate an epsilon objective and
            # stall it. ac = alphas_cumprod[t], already (B,1,1,1). NOTE
            # (2026-10-15): on SD's schedule that is weight 0.05 at t=10, 0.25
            # at t=50, 0.59 at t=100 -- the final denoising steps -- and the
            # ControlNet baseline has no such term (parity runs set it to 0).
            snr = ac / (1.0 - ac).clamp(min=1e-8)
            w = w * (snr.clamp(max=slc.min_snr_gamma) / snr.clamp(min=1e-8))
        eps_loss = (w * (model_pred.float() - eps_target.float()).pow(2)).mean()
        if w_recon <= 0:
            return eps_loss
        # ControlNet's lambda_recon term: the one-step x0 against the coarse
        # render's own latent on KNOWN cells, alpha_t-weighted so it speaks
        # where a one-step x0 is trustworthy; dropped rows excluded.
        with torch.no_grad():
            coarse = cond[:, 0:3].to(self.device, self.weight_dtype) * 2.0 - 1.0
            coarse_lat = self.vae_latent_cache.encode(self.vae, coarse, list(names), "coarse")
        rw = (1 - hlat) * ac
        if drop is not None:
            rw = rw * (~drop).to(self.device).float().view(-1, 1, 1, 1)
        recon = (((pred_x0 - coarse_lat.float()) ** 2) * rw).sum() \
            / (rw.sum() * pred_x0.shape[1] + 1e-8)
        return eps_loss, recon

    def _pixel_loss(self, cond, tgt, delta_v, assets, names):
        """Pixel-space anchor: decode the LOW-t x0 estimate and score it
        against tgt_rgb with L1 + VGG perceptual.

        Why this exists: through job 62970486 every single loss term in
        this trainer was a latent MSE. The model had no pixel supervision
        at all and no high-frequency term anywhere -- which is exactly the
        recipe for the hazy, washed-out epoch-100 samples. This is the one
        term that directly optimises what the sample grid is judged on.
        Low t (consistency_t_max) so the single-step x0 estimate is
        trustworthy enough to decode; sub-batched and gated by heavy_every
        because it is the only grad-enabled VAE decode in the trainer."""
        n = min(self.slc.pixel_subbatch, cond.shape[0])
        cond_s, delta_s = cond[:n], delta_v[:n]
        assets_s = {k: v[:n] for k, v in assets.items()}
        tgt_s = tgt[:n].to(self.device, self.weight_dtype)
        with torch.no_grad():
            latents = self.vae_latent_cache.encode(
                self.vae, tgt_s, list(names)[:n], "tgt")
        ehs = self._compose(cond_s, delta_s, assets_s)
        _, pred_x0, _, _, _ = self._pred(latents, ehs, cond_img=cond_s,
                                          t_max=self.slc.pixel_t_max,
                                          region=self._region(assets_s))
        pred_img = self._decode(pred_x0)
        tgt_f = tgt_s.float()
        l1 = F.l1_loss(pred_img, tgt_f)
        lp = self.percep(pred_img, tgt_f)
        # NOTE: these two SHARE one graph (both descend from pred_img). They
        # must be backward'd together -- see train_epoch's bw_joint. Calling
        # bw() on each separately is what killed job 63098303.
        return l1, lp

    def _identity_loss(self, latents_src, cond, assets):
        """G(A, delta=0) ~= A. Object stream OFF, ControlNet OFF -- the
        delta tokens alone must produce a near-copy at zero move."""
        zero_d = CameraMove().encode(self.cfg).to(self.device).expand(
            latents_src.shape[0], DELTA_DIM)
        ehs = self._compose(cond, zero_d, assets, zero_actors=True, override_delta=zero_d)
        # mask_pad_tokens: every actor slot is padding here (zero_actors).
        # grounded_tokens refuses this term, so a region is only ever pad-only.
        _, pred_x0, _, _, _ = self._pred(latents_src, ehs, cond_img=None,
                                         t_max=self.slc.consistency_t_max,
                                         region=self._region(assets, zero_actors=True))
        return F.mse_loss(pred_x0, latents_src.float())

    def _compose_loss(self, latents_A, cond, assets, heavy: bool = False):
        """
        Equivariance: G(G(A, d1), d2) ~= G(A, d1 o d2)   [latent]
        Inverse:      G(G(A, +d), -d) ~= A               [latent]
        Both run ControlNet-OFF so viewpoint rides only the token stream,
        compare LATENTS (no VAE decode -- that decode was the first run's
        OOM), and sample only low timesteps (slc.consistency_t_max) so the
        single-step x0 estimates being compared are actually accurate.
        `heavy` is reserved for a future --cycle_pixel. latents_A is the
        already-encoded source latent (see _encode_src).
        """
        B = latents_A.shape[0]
        tm = self.slc.consistency_t_max

        # Drawn as a PAIR so d1 + d2 stays in range and compose_delta_deg can
        # add them exactly -- see sample_syn_delta_pair for why independent
        # sampling plus a clamp was training toward an unreachable target.
        _pairs = [sample_syn_delta_pair(self.slc) for _ in range(B)]
        enc = lambda trip: syn_move(trip).encode(self.cfg)
        d1 = torch.stack([enc(a) for a, _b in _pairs]).to(self.device)
        d2 = torch.stack([enc(_b) for _a, _b in _pairs]).to(self.device)
        d12 = torch.stack([enc(compose_delta_deg(a, _b, self.slc))
                           for a, _b in _pairs]).to(self.device)

        # mask_pad_tokens: the same padded slots in all four forwards (pad-only;
        # grounded_tokens refuses these terms).
        rg = self._region(assets)
        ehs_1 = self._compose(cond, d1, assets, override_delta=d1)
        _, x0_1, _, _, _ = self._pred(latents_A, ehs_1, cond_img=None, t_max=tm, region=rg)

        # EQUIVARIANCE: sequential G(G(A,d1),d2) with grad through BOTH d1
        # and d2 (x0_1 kept attached), pushed toward the detached one-shot
        # target G(A, d1 o d2).
        ehs_2 = self._compose(cond, d2, assets, override_delta=d2)
        _, x0_seq, _, _, _ = self._pred(x0_1.to(self.weight_dtype), ehs_2, cond_img=None,
                                        t_max=tm, region=rg)
        with torch.no_grad():
            ehs_12 = self._compose(cond, d12, assets, override_delta=d12)
            _, x0_one, _, _, _ = self._pred(latents_A, ehs_12, cond_img=None, t_max=tm,
                                            region=rg)
        L_equiv = F.mse_loss(x0_seq, x0_one)

        # INVERSE: forward +d1 (x0_1 DETACHED here so this term's graph is
        # disjoint from L_equiv's -- lets train_epoch backward the two
        # separately without retain_graph), then -d1, must return to A.
        # Latent space, no VAE decode (that decode was the first run's OOM;
        # a pixel version can come back behind --cycle_pixel later).
        neg_d1 = torch.stack([enc((-a[0], -a[1], -a[2]))
                              for a, _b in _pairs]).to(self.device)
        ehs_back = self._compose(cond, neg_d1, assets, override_delta=neg_d1)
        _, x0_back, _, _, _ = self._pred(x0_1.detach().to(self.weight_dtype),
                                         ehs_back, cond_img=None, t_max=tm, region=rg)
        L_inv = F.mse_loss(x0_back, latents_A.float())
        return L_equiv, L_inv

    def _adv_gen_loss(self, latents_src, cond, delta_v, assets):
        """Generator-side realism on a generated novel view from a real
        source (real stream only). latents_src from _encode_src. The VAE
        decode here IS grad-enabled (the realism signal has to reach the
        generator) -- affordable with gradient checkpointing on, and this
        path only runs with --real_dir."""
        ehs = self._compose(cond, delta_v, assets)
        _, x0, _, _, _ = self._pred(latents_src, ehs, cond_img=cond, region=self._region(assets))
        fake = self._decode(x0)
        logits = self.disc(fake.to(self.weight_dtype))
        return F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits)), fake.detach()

    def _disc_step(self, real_imgs, fake_imgs):
        real_imgs = real_imgs.to(self.device, self.weight_dtype)
        lr = self.disc(real_imgs)
        lf = self.disc(fake_imgs.to(self.weight_dtype))
        loss = (F.binary_cross_entropy_with_logits(
                    lr, torch.full_like(lr, self.cfg.d_label_smoothing))
                + F.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf))) * 0.5
        self.opt_d.zero_grad(); self.accelerator.backward(loss); self.opt_d.step()
        return float(loss.detach())

    # ── amodal stream (SLConfig.amodal_*) ──────────────────────────────
    def _next_amodal(self):
        try:
            return next(self._amodal_iter)
        except StopIteration:
            self._amodal_iter = iter(self.amodal_loader)
            return next(self._amodal_iter)

    def _amodal_targets(self, batch, cond, assets):
        """Numpy-side targets for one amodal batch.

        enc: per (sample, slot) with a usable SOURCE-view amodal record --
             amodal_data.encoder_target, for amod_enc; enc["tv"] the same
             slots' TARGET-view records (target_view_target) where usable,
             for the view-consistent part of amod_enc.
        tgt: per sample, ONE actor with a usable TARGET-view record and a
             token, chosen with probability ~ (0.2 + its hidden fraction) so
             the term concentrates on actors whose occluded part is in view:
             the counterfactual composite, its masks, the blanked conditioning
             and the depth ranks with that actor moved to the front.
             Under slc.amodal_plain (the extra-data control) the same actor and
             the same masks, but the REAL target view, its own conditioning and
             its own ranks -- and enc stays empty, so amod_enc does not run.
        Slots whose id appears twice (a rider and its bicycle share one id
        and become two slots) are skipped: the record covers both."""
        slc, gate = self.slc, self.amodal_gate
        plain = bool(getattr(slc, "amodal_plain", False))
        B, A = assets["crops"].shape[:2]
        H, W = cond.shape[-2:]
        enc = {k: [] for k in ("b", "a", "rgb", "mask", "hidden", "geom")}
        enc["tv"] = {k: [] for k in ("b", "a", "rgb", "mask", "hidden", "geom")}
        tg = {k: [] for k in ("b", "img", "amodal", "hidden", "cond", "rank")}
        n_rec = 0
        for i in range(B):
            sd = self.amodal_dir / batch["sample_name"][i]
            try:
                rec = load_amodal(sd)
            except Exception as e:
                log.debug(f"amodal: {sd.name}: {e}")
                continue
            n_rec += 1
            inst = batch["src_instance"][i, 0].numpy()
            seg = batch["src_seg"][i, 0].numpy()
            ids = assets["inst_id"][i].numpy()
            n_act = int(assets["n_actors"][i])
            dup = {int(v) for v in ids[:n_act] if (ids[:n_act] == v).sum() > 1}
            choices = []
            for k in range(n_act):
                iid = int(ids[k])
                if iid < 0 or iid in dup:
                    continue
                r = rec.index_of(iid)
                if r is None:
                    continue
                if not plain and gate.usable(rec, r, "src"):
                    cls_simple = int(assets["class_id"][i, k]) + 1
                    vis = (inst == iid) & (seg == cls_simple)
                    et = encoder_target(rec, r, vis, CROP_RES)
                    if et is not None:
                        enc["b"].append(i); enc["a"].append(k)
                        for key in ("rgb", "mask", "hidden", "geom"):
                            enc[key].append(et[key])
                if not plain and slc.amodal_view_weight > 0 and gate.usable(rec, r, "tgt"):
                    tv = target_view_target(rec, r, batch["tgt_instance"][i, 0].numpy() == iid,
                                            CROP_RES)
                    if tv is not None:
                        enc["tv"]["b"].append(i); enc["tv"]["a"].append(k)
                        for key in ("rgb", "mask", "hidden", "geom"):
                            enc["tv"][key].append(tv[key])
                if gate.usable(rec, r, "tgt"):
                    amo = float(rec["tgt_amodal_px"][r])
                    vis_t = float(rec["tgt_visible_px"][r])
                    choices.append((k, r, 0.2 + max(0.0, 1.0 - vis_t / max(amo, 1.0))))
            if not choices:
                continue
            pw = np.array([c[2] for c in choices]); pw = pw / pw.sum()
            k, r, _ = choices[int(np.random.choice(len(choices), p=pw))]
            tgt_u8 = ((batch["tgt_rgb"][i].permute(1, 2, 0).numpy() + 1.0) * 127.5
                      ).clip(0, 255).astype(np.uint8)
            comp = target_view_composite(rec, r, tgt_u8, batch["tgt_instance"][i, 0].numpy())
            if comp is None or comp["amodal"].shape != (H, W):
                continue
            tg["b"].append(i)
            tg["amodal"].append(comp["amodal"])
            tg["hidden"].append(comp["hidden"])
            if plain:     # same pixels and weights, nothing the photo pair lacks
                tg["img"].append(tgt_u8)
                tg["cond"].append(cond[i].numpy().copy())
                tg["rank"].append(assets["rank"][i].numpy().copy())
            else:
                tg["img"].append(comp["image"])
                tg["cond"].append(blank_actor_in_cond(cond[i].numpy(), comp["amodal"],
                                                      int(assets["class_id"][i, k]) + 1))
                tg["rank"].append(rank_to_front(assets["rank"][i].numpy(), n_act, k))
        return enc, tg, n_rec

    def _amodal_enc_loss(self, assets, enc, delta_v=None):
        """amod_enc: asset code -> the whole actor, in the source view (hidden
        pixels x amodal_hidden_weight) and -- view-consistent part, weight
        amodal_view_weight -- in the target view, decoded from the SAME source
        code under that sample's camera move."""
        dev, slc = self.device, self.slc
        composer = self._unwrap(self.composer)   # single-GPU: the encoder submodule directly
        ident = CameraMove().encode(self.cfg).to(dev).float()[None]

        def part(d, deltas, hidden_weight):
            b = torch.as_tensor(d["b"]); a = torch.as_tensor(d["a"])
            pose = assets["pose"][b, a].to(dev).float()
            with self.accelerator.autocast():
                tok = composer.asset_encoder(assets["crops"][b, a].to(dev).float(),
                                             assets["class_id"][b, a].to(dev), pose)
                rgb_p, mlogit = self.amodal_head(
                    tok, torch.as_tensor(np.stack(d["geom"])).to(dev),
                    torch.cat([deltas, pose], 1))
            st = lambda key: torch.as_tensor(np.stack(d[key])).to(dev).float()
            return amodal_decoder_loss(rgb_p.float(), mlogit.float(), st("rgb"), st("mask"),
                                       st("hidden"), hidden_weight)

        loss = None
        if enc["b"]:
            loss = part(enc, ident.expand(len(enc["b"]), -1), slc.amodal_hidden_weight)
        tv = enc.get("tv") or {}
        if slc.amodal_view_weight > 0 and tv.get("b") and delta_v is not None:
            dv = delta_v[torch.as_tensor(tv["b"])].to(dev).float()
            lt = slc.amodal_view_weight * part(tv, dv, 1.0)
            loss = lt if loss is None else loss + lt
        return loss

    def _amodal_tgt_loss(self, delta_v, assets, tg):
        """amod_tgt: generate the bring-to-front composite; see SLConfig."""
        if not tg["b"]:
            return None
        dev, slc = self.device, self.slc
        b = torch.as_tensor(tg["b"])
        cond = torch.as_tensor(np.stack(tg["cond"])).float()
        sub = {k: v[b] for k, v in assets.items()}
        sub["rank"] = torch.as_tensor(np.stack(tg["rank"])).long()
        img = torch.as_tensor(np.stack(tg["img"])).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        with torch.no_grad():
            lat = (self.vae.encode(img.to(dev, self.weight_dtype)).latent_dist.sample()
                   * self.vae.config.scaling_factor)
        ehs = self._compose(cond, delta_v[b], sub)
        region = actor_region(slc, sub, tuple(lat.shape[-2:]))   # None unless grounded / pad mask
        model_pred, _, eps_target, t, ac = self._pred(
            lat, ehs, cond_img=None if slc.amodal_controlnet_off else cond, region=region)
        hw = model_pred.shape[-2:]
        to_lat = lambda m: F.max_pool2d(
            F.interpolate(torch.as_tensor(np.stack(m))[:, None].float().to(dev),
                          size=hw, mode="area"), 3, 1, 1)
        amo, hid = to_lat(tg["amodal"]), to_lat(tg["hidden"]).clamp(max=1.0)
        w = (amo > 0.05).float() * (1.0 + (slc.amodal_hidden_weight - 1.0) * hid)
        err = (model_pred.float() - eps_target.float()).pow(2).mean(1, keepdim=True)
        if getattr(slc, "amodal_tgt_norm", "mask") == "frame":   # see SLConfig
            per = (w * err).flatten(1).sum(1) / float(hw[0] * hw[1])
        else:
            per = (w * err).flatten(1).sum(1) / w.flatten(1).sum(1).clamp(min=1.0)
        if slc.min_snr_gamma > 0:
            snr = ac.flatten() / (1.0 - ac.flatten()).clamp(min=1e-8)
            per = per * (snr.clamp(max=slc.min_snr_gamma) / snr.clamp(min=1e-8))
        return per.mean()

    def _nll_loss(self, cond, tgt, delta_v, assets, names):
        """beta-NLL for the uncertainty head ONLY. The generation
        (compose + UNet + VAE decode) is done under no_grad -- the head
        learns to predict the error of a GIVEN sample, it must not
        back-prop into the generator (that would reward making errors
        predictable rather than small), and that grad-enabled VAE decode
        was the first run's OOM. Only self.unc_head builds a graph here.

        slc.nll_reuse_anchor (default): the generation is THIS step's anchor
        forward (self._anchor_aux -- its one-step x0, and the rows that saw
        their conditioning), which draws t ~ U(0, 1000) exactly as the old
        separate forward did: one UNet + ControlNet forward fewer every heavy
        step. Returns None when no row qualifies (the legacy dropout swapped the
        whole batch's tokens for the null sequence)."""
        tgt = tgt.to(self.device, self.weight_dtype)
        aux = (getattr(self, "_anchor_aux", None)
               if getattr(self.slc, "nll_reuse_anchor", False) else None)
        if aux is not None and aux["x0"].shape[0] == tgt.shape[0]:
            keep = aux["keep"]
            if not bool(keep.any()):
                return None
            idx = keep.nonzero(as_tuple=True)[0]
            with torch.no_grad():
                pred_img = self._decode(aux["x0"][idx.to(aux["x0"].device)])
            tgt, cond, delta_v = tgt[idx.to(tgt.device)], cond[idx.to(cond.device)], delta_v[idx]
        else:
            with torch.no_grad():
                latents = self.vae_latent_cache.encode(self.vae, tgt, list(names), "tgt")
                ehs = self._compose(cond, delta_v, assets)
                _, pred_x0, _, _, _ = self._pred(latents, ehs, cond_img=cond,
                                                 region=self._region(assets))
                pred_img = self._decode(pred_x0)
        hole = F.interpolate(cond[:, 3:4].float().to(self.device),
                             size=pred_img.shape[-2:], mode="area")
        logvar = self.unc_head(pred_img, hole, delta_v.to(self.device))
        return beta_nll_loss(pred_img, tgt.float(), logvar, self.slc.beta_nll)

    # ── epoch loop ─────────────────────────────────────────────────────
    def _next_real(self):
        try:
            return next(self._real_iter)
        except StopIteration:
            self._real_iter = iter(self.real_loader)
            return next(self._real_iter)

    def _build_lr_sched(self, start_epoch: int, total_epochs: int,
                        origin: Optional[int] = None):
        """Build a PER-BATCH LR schedule spanning only THIS run's epochs.

        Deliberately rebuilt fresh every run rather than restored from the
        checkpoint: restoring it is what let ExponentialLR(0.95) compound
        across resumes down to 3.7e-9 by epoch 200 (see SLConfig.lr_schedule).
        A cosine that spans this run's remaining epochs and floors at
        lr*lr_min_factor can't die that way.

        `origin` (--lr_origin_epoch, 2026-10-07): span origin..total_epochs
        instead and start at start_epoch's place in it, so a run resumed after
        a timeout continues the SAME cosine an uninterrupted run would have
        followed. Without it a resume restarts the cosine at full LR -- fine
        for a long exploratory run, wrong for a run that is supposed to be
        matched epoch-for-epoch against others (the capacity run is the one
        likely to need a resume inside the 3-day walltime)."""
        origin = start_epoch if origin is None else int(origin)
        if not 1 <= origin <= start_epoch:
            raise SystemExit(f"--lr_origin_epoch {origin} must be between 1 and the "
                             f"start epoch {start_epoch}")
        spe = max(1, len(self.train_loader))
        total = max(1, (total_epochs - origin + 1) * spe)
        offset = (start_epoch - origin) * spe
        warm = min(self.slc.lr_warmup_steps, max(0, total // 20))
        kind, mn = self.slc.lr_schedule, self.slc.lr_min_factor
        gamma = self.cfg.lr_decay
        # "cn": the ControlNet baseline's schedule (pipeline2_controlnet
        # _lr_scale): base * max(cn_lr_decay ** (epoch - origin), cn_lr_min_frac),
        # stepwise per epoch -- 0.995 / 0.1 from the shared Config, so both
        # backends read the same two numbers.
        cn_decay = float(getattr(self.cfg, "cn_lr_decay", 0.995))
        cn_floor = float(getattr(self.cfg, "cn_lr_min_frac", 0.1))
        if kind == "cn":
            mn = cn_floor

        def fn(step):
            step = step + offset
            if warm > 0 and step < warm:
                return float(step + 1) / float(warm)
            if kind == "constant":
                return 1.0
            if kind == "exponential":
                return gamma ** (step / float(spe))
            if kind == "cn":
                return max(cn_decay ** (step // spe), cn_floor)
            prog = (step - warm) / float(max(1, total - warm))
            return mn + (1.0 - mn) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        self.lr_sched = torch.optim.lr_scheduler.LambdaLR(self.opt, fn)
        log.info(f"LR schedule: {kind} | base_lr={self.cfg.lr:.2e} "
                 f"| warmup={warm} steps | {total} steps over epochs "
                 f"{origin}-{total_epochs}"
                 + (f" (resumed at {start_epoch}, step {offset})" if offset else "")
                 + f" | floor={self.cfg.lr * mn:.2e}"
                 + ("  (per-batch)" if kind != "exponential" else ""))

    def _consistency_scale(self, epoch: int) -> float:
        """Linear 0->1 ramp of the identity/equivariance/inverse weights over
        the first slc.consistency_warmup_epochs. Job 62970486's equiv term
        blew up 0.076->0.24 during epochs 1-6, exactly while the model was
        still delta-invariant and the term was therefore satisfiable in the
        wrong direction (by staying invariant). Let the anchor establish
        input-dependence first, then start asking for consistency."""
        w = self.slc.consistency_warmup_epochs
        return 1.0 if w <= 0 else min(1.0, epoch / float(w))

    def _flip_aug(self, cond, tgt, delta_v, assets, src_rgb, names):
        """Horizontal-flip augmentation, TRAIN ONLY, decided per sample.

        JOB 63750583 (epochs 401-550) WAS RUINED BY THIS METHOD'S FIRST
        VERSION, and the geometry below was not the problem -- it was correct
        and fully tested. The problem was one step downstream. _anchor_loss,
        _pixel_loss and _nll_loss all fetch the TARGET LATENT from
        VAELatentCache, which is keyed by sample NAME and only encodes the
        image it is handed on a cache MISS. The cache was warm, so every
        mirrored row got the latent of its UNmirrored target. Half of every
        batch therefore said "here is the mirrored scene, produce the
        original". The evidence, all at the 400 -> 401 boundary:
          * raw_pix jumped 3.5x (0.058 -> 0.200) the moment flip was switched
            on, although pixel_t_max dropped 250 -> 100 in the same run,
            which on its own should have made that error SMALLER;
          * raw_anchor, falling for 200 epochs (0.0326 -> 0.0254), reversed
            and climbed to 0.037;
          * the samples went soft and mirror-smeared: the least-squares
            answer to "is it this image or its mirror?" is their average.
        The fix is the `names` argument: mirrored rows get FLIP_KEY_SUFFIX, so
        the cache misses once, encodes the mirrored image it was actually
        given, and serves that from then on. It is exact, not the "flip the
        latent tensor" approximation, which would lean on the VAE being
        mirror-equivariant. _check_latent_cache now guards the whole bug class
        at runtime, including augmentations nobody has written yet.

        JOB 63539936 DIED HERE -- with an AttributeError, because this method
        was CALLED by train_epoch but never defined. The call site shipped and
        the body did not. See train() for the separate bug that let the
        pre-flight miss it.

        Mirroring the scene about the image's vertical centreline is an EXACT
        symmetry of this problem, not an approximation -- but only if every
        view-dependent quantity is mirrored with it. Getting one wrong hands
        the model a target that contradicts its own conditioning, which is
        strictly worse than no augmentation, so each field is accounted for:

          cond (B,12,H,W)   flip(-1). Channels are coarse RGB + hole + seg
                            one-hot: all spatially aligned, and none is a
                            SIGNED horizontal quantity (there is no flow or
                            surface-normal x-component in the stack), so a
                            plain mirror is correct for all twelve.
          tgt / src_rgb     flip(-1).
          delta_v            CameraMove.encode: [sin p, cos p, sin y, cos y,
                            tx/S, ty/S, tz/S]. A mirror negates yaw and the
                            sideways translation and leaves pitch, height and
                            forward motion alone, so ONLY index 2 (sin yaw)
                            and index 4 (tx) change sign. cos yaw is even in
                            yaw and must NOT be touched -- negating it would
                            encode a yaw of 180-y instead of -y.
          assets["crops"]   flip(-1). The actor's own appearance mirrors too.
                            This is the easy one to forget: without it the
                            layout token says "this actor moved left" while
                            the crop it is attached to still faces right.
          assets["pose"]    index 0 is X/SCENE_SCALE_M, a signed camera-space
                            horizontal -> negate. Y, Z, log Z, w_frac, h_frac,
                            is_occluded and class are all mirror-invariant.
          assets["tgt_uv"]  u -> 1 - u; v unchanged.
          assets["tgt_box"] [x0, y0, x1, y1] -> [1 - x1, y0, 1 - x0, y1].
          tgt_iz, rank,     depth, and therefore depth ORDER, is unchanged by
          class_id,         a mirror. Leave them alone.
          n_actors

        Involutive by construction: every operation above is its own inverse,
        so applying this twice with the same mask is the identity.
        """
        p = self.slc.flip_aug_p
        names = list(names)
        if not p or p <= 0:
            return cond, tgt, delta_v, assets, src_rgb, names
        m = torch.rand(cond.shape[0]) < p
        if not bool(m.any()):
            return cond, tgt, delta_v, assets, src_rgb, names
        idx = m.nonzero(as_tuple=True)[0]
        for i in idx.tolist():
            names[i] = names[i] + FLIP_KEY_SUFFIX

        # Clone rather than mutate: `cond`/`assets` come straight out of
        # _build_carla_batch, but `tgt`/`delta_v`/`src_rgb` are the DataLoader's
        # own tensors, and with pin_memory + workers those buffers are reused.
        # Flipping them in place would corrupt a batch that is already queued.
        cond, tgt = cond.clone(), tgt.clone()
        src_rgb, delta_v = src_rgb.clone(), delta_v.clone()
        assets = {k: v.clone() for k, v in assets.items()}

        cond[idx] = cond[idx].flip(-1)
        tgt[idx] = tgt[idx].flip(-1)
        src_rgb[idx] = src_rgb[idx].flip(-1)
        delta_v[idx, 2] = -delta_v[idx, 2]        # sin(yaw)
        delta_v[idx, 4] = -delta_v[idx, 4]        # tx (sideways)
        assets["crops"][idx] = assets["crops"][idx].flip(-1)
        assets["pose"][idx, :, 0] = -assets["pose"][idx, :, 0]
        # u -> 1-u for REAL actors only. A padded slot carries tgt_uv = 0, and
        # 1-0 = 1.0 would plant a plausible-looking layout in a slot that is
        # supposed to be empty. SceneComposer masks padding out of attention
        # and zeroes it on the way out, so today this is belt-and-braces --
        # but it stops being harmless the moment that masking changes.
        A = assets["tgt_uv"].shape[1]
        dev = assets["tgt_uv"].device
        valid = torch.arange(A, device=dev)[None, :] < assets["n_actors"][idx][:, None]
        u = assets["tgt_uv"][idx, :, 0]
        assets["tgt_uv"][idx, :, 0] = torch.where(valid, 1.0 - u, u)
        if "tgt_box" in assets:
            # target-view box [x0, y0, x1, y1]: x0' = 1 - x1, x1' = 1 - x0
            # (real actors only, as above; a padded box stays all-zero).
            bx = assets["tgt_box"][idx]
            mir = torch.stack([1.0 - bx[..., 2], bx[..., 1], 1.0 - bx[..., 0], bx[..., 3]], -1)
            assets["tgt_box"][idx] = torch.where(valid[..., None], mir, bx)
        return cond, tgt, delta_v, assets, src_rgb, names

    @torch.no_grad()
    def _check_latent_cache(self, tgt, names, cond=None):
        """Re-encode this batch's targets fresh and correlate them with what
        VAELatentCache serves for the same names. Raises on any mismatch.
        With `cond` (SLConfig.w_recon > 0 reads the "coarse" namespace too) the
        coarse renders are checked the same way; the worst of both is returned.

        This is the guard that would have stopped job 63750583 at its
        pre-flight instead of after 36 hours: a mirrored target served its
        unmirrored latent correlates far below a consistent pair (~0.99+). It
        checks the RESULT rather than any particular augmentation, so it also
        covers a crop, a colour jitter or a resize that someone adds later
        without re-keying the cache. Cost: one VAE encode of one batch per
        epoch.
        """
        def corr_of(imgs, space):
            fresh = (self.vae.encode(imgs).latent_dist.mean
                     * self.vae.config.scaling_factor).float()
            served = self.vae_latent_cache.encode(self.vae, imgs, list(names),
                                                  space).float()
            a = fresh.flatten(1) - fresh.flatten(1).mean(1, keepdim=True)
            b = served.flatten(1) - served.flatten(1).mean(1, keepdim=True)
            return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-8)

        corr = corr_of(tgt.to(self.device, self.weight_dtype), "tgt")
        if cond is not None:
            coarse = cond[:, 0:3].to(self.device, self.weight_dtype) * 2.0 - 1.0
            corr = torch.minimum(corr, corr_of(coarse, "coarse"))
        worst = float(corr.min())
        if worst < self.slc.latent_cache_min_corr:
            bad = [(names[i], round(float(corr[i]), 3))
                   for i in range(len(names))
                   if float(corr[i]) < self.slc.latent_cache_min_corr]
            raise RuntimeError(
                f"VAE-latent cache is serving latents that do not match the "
                f"target images they are paired with: {bad}. Some "
                f"augmentation changed `tgt` without changing its cache key "
                f"-- the exact bug that blurred job 63750583. Re-key the cache "
                f"(see _flip_aug / FLIP_KEY_SUFFIX) before training.")
        return worst

    def train_epoch(self, epoch: int) -> dict:
        self.controlnet.train(); self.composer.train()
        self.unc_head.train(); self.unet.train()
        agg = dict(total=0.0, anchor=0.0, ident=0.0, equiv=0.0, inv=0.0,
                   pix=0.0, percep=0.0, adv=0.0, nll=0.0, amod_enc=0.0,
                   amod_tgt=0.0, recon=0.0, d=0.0, n=0)
        # Terms run on different duty cycles (heavy_every, consistency_every),
        # so a plain sum/n under-reports them by that factor -- which made job
        # 63136347's epoch means incomparable to 62970486's. Count the steps
        # each term actually ran on and report BOTH its true raw mean and its
        # duty-adjusted weighted share of the total.
        cnt = dict(anchor=0, ident=0, equiv=0, inv=0, pix=0, percep=0,
                   adv=0, nll=0, amod_enc=0, amod_tgt=0, recon=0)
        # GRADIENT DIAGNOSTICS (SLConfig.grad_probe_every). gsum/gcnt: each
        # term's own gradient norm on probe steps; pre-clip total every step.
        # The generator and the auxiliary heads (uncertainty, amodal decoder:
        # neither feeds the generator) are listed apart so that
        # SLConfig.clip_heads_separately can clip them apart.
        gen_params = (list(self.controlnet.parameters()) + list(self.composer.parameters())
                      + self.unet_lora_params + self.unet_unfrozen_params)
        head_groups = [list(self.unc_head.parameters())]
        if self.amodal_head is not None:
            head_groups.append(list(self.amodal_head.parameters()))
        clip = gen_params + [q for g_ in head_groups for q in g_]
        sep_clip = bool(getattr(self.slc, "clip_heads_separately", False))
        gp_every = int(getattr(self.slc, "grad_probe_every", 0) or 0)
        seen = set()
        probe_params = [q for q in clip if not (id(q) in seen or seen.add(id(q)))]
        gsum, gcnt = {}, {}
        pre_norms = []
        probe = False
        cs = self._consistency_scale(epoch)
        cons_on = (self.slc.w_identity > 0 or self.slc.w_compose > 0
                   or self.slc.w_inverse > 0)
        log.info(f"  consistency weight scale this epoch: {cs:.2f} "
                 f"(warmup {self.slc.consistency_warmup_epochs} epochs), "
                 f"consistency_every={self.slc.consistency_every}, "
                 f"heavy_every={self.slc.heavy_every}")

        # TIMING, as the ControlNet baseline logs it: time the main loop spent
        # BLOCKED on batch building (prefetch working -> ~0) vs the GPU step.
        t_epoch0, t_wait, t_step = time.perf_counter(), 0.0, 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pool = getattr(self, "_prefetch_pool", None)
        dev = getattr(self, "device", None)
        adrop_fr = []                       # SLConfig.actor_dropout_p: rows dropped per step

        def build(raw):
            out = self._build_carla_batch(raw)
            if pool is not None and torch.cuda.is_available() and torch.is_tensor(out[0]):
                # pinned on the worker thread, so the main thread's copy below is async
                out = (out[0].pin_memory(),) + tuple(out[1:])
            return out

        for bidx, (built, batch, waited, err) in enumerate(
                _prefetched(self.train_loader, build, pool)):
            if self.smoke_steps and bidx >= self.smoke_steps:
                log.info(f"  [smoke] stopping train_epoch after {bidx} batches")
                break
            t_wait += waited
            heavy = (bidx % self.slc.heavy_every == 0)
            # The three consistency terms are ~4 of the ~6 UNet forwards per
            # step -- the reason job 62970486 ran at ~20.4 min/epoch. Running
            # them 1-in-N is the single biggest iteration-speed lever here.
            # With all three weights at 0 (--w_identity 0 --w_inverse 0
            # --w_compose 0) they are skipped outright, not computed and
            # multiplied by zero.
            do_cons = (bidx % self.slc.consistency_every == 0) and cons_on
            do_id = do_cons and self.slc.w_identity > 0
            do_comp = do_cons and (self.slc.w_compose > 0 or self.slc.w_inverse > 0)
            use_real = self.use_real and (random.random() < self.slc.real_frac)

            if err is not None:
                log.warning(f"batch {bidx}: carla build failed: {err}")
                continue
            cond, tgt, delta_v, assets, names = built
            if dev is not None and torch.is_tensor(cond):
                # ONCE per step (151 MB at batch 12): every term reads it on the GPU
                # instead of copying it host->device again (_compose, _pred, the hole
                # weights and the recon term each did).
                cond = cond.to(dev, non_blocking=True)
                tgt = tgt.to(dev, non_blocking=True)
            t0 = time.perf_counter()
            self._anchor_aux = None        # set by this step's _anchor_loss (NLL reuse)

            # TERM-BY-TERM backward. Every loss term gets its own
            # accelerator.backward() so its activation graph is freed
            # BEFORE the next term's forward -- peak memory becomes
            # (largest single term), not (sum of all terms). Summing all
            # terms into one loss + one backward is what OOM'd job
            # 62908990 (fp32, ~6 UNet forwards + a grad VAE decode alive
            # at once). zero_grad once at the top, step once at the bottom;
            # the repeated backward()s just accumulate grads (standard).
            self.opt.zero_grad()
            probe = gp_every > 0 and bidx % gp_every == 0

            def measured(name, run):
                """Run one backward; on probe steps also record the norm of
                the gradient it ADDED (accumulated grads before vs after)."""
                if not (probe and name):
                    return run()
                snap = [None if p.grad is None else p.grad.detach().clone()
                        for p in probe_params]
                out = run()
                sq = []
                for p, s in zip(probe_params, snap):
                    if p.grad is None:
                        continue
                    d = p.grad.detach().float() if s is None else (p.grad.detach().float()
                                                                     - s.float())
                    sq.append(d.pow(2).sum())
                del snap
                tot = float(torch.stack(sq).sum()) if sq else 0.0      # one sync
                gsum[name] = gsum.get(name, 0.0) + math.sqrt(tot)
                gcnt[name] = gcnt.get(name, 0) + 1
                return out

            def bw(w, term, name=None):
                if not (torch.is_tensor(term) and term.requires_grad):
                    return float(term.detach()) if torch.is_tensor(term) else float(term)
                measured(name, lambda: self.accelerator.backward(w * term))
                return float(term.detach())

            def bw_joint(*pairs, name=None):
                """Backward a weighted SUM of terms that SHARE one graph, in a
                single backward() call, returning their individual detached
                values for logging. Calling bw() twice on graph-sharing terms
                is what killed job 63098303 ("backward through the graph a
                second time"): the first backward frees the shared graph. Use
                this whenever two losses descend from the same forward pass;
                use bw() separately only when the graphs are genuinely
                disjoint (as _compose_loss deliberately makes equiv/inverse
                by detaching x0_1)."""
                live = [(w, t) for w, t in pairs
                        if torch.is_tensor(t) and t.requires_grad]
                if live:
                    total = live[0][0] * live[0][1]
                    for w, t in live[1:]:
                        total = total + w * t
                    measured(name, lambda: self.accelerator.backward(total))
                return [float(t.detach()) if torch.is_tensor(t) else float(t)
                        for _, t in pairs]

            # TRAIN-ONLY augmentation -- validate()/_sampled_eval() never see it.
            # `names` MUST come back out of it: mirrored rows are re-keyed so
            # the latent cache serves the mirrored target (job 63750583).
            cond, tgt, delta_v, assets, src_rgb, names = self._flip_aug(
                cond, tgt, delta_v, assets, batch["src_rgb"], names)
            if bidx == 0:
                corr = (self._check_latent_cache(tgt, names, cond=cond)
                        if getattr(self.slc, "w_recon", 0) > 0
                        else self._check_latent_cache(tgt, names))
                log.info(f"  latent-cache consistency: min corr {corr:.4f} "
                         f"(floor {self.slc.latent_cache_min_corr})")
            l_anchor = self._anchor_loss(cond, tgt, delta_v, assets, names)
            if getattr(self, "_last_actor_drop_frac", None) is not None:
                adrop_fr.append(self._last_actor_drop_frac)
            a_rec = 0.0
            if isinstance(l_anchor, tuple):
                # (eps, recon) share one forward -> ONE backward (bw_joint).
                a_anchor, a_rec = bw_joint((self.slc.w_anchor, l_anchor[0]),
                                           (self.slc.w_recon, l_anchor[1]), name="anchor")
                agg["recon"] += a_rec; cnt["recon"] += 1
            else:
                a_anchor = bw(self.slc.w_anchor, l_anchor, "anchor")

            # Pixel-space anchor (L1 + perceptual on the decoded low-t x0).
            # The only term with pixel supervision; gated by heavy_every
            # because it holds the one grad-enabled VAE decode.
            a_pix = a_per = 0.0
            if heavy and (self.slc.w_pixel > 0 or self.slc.w_percep > 0):
                l_pix, l_per = self._pixel_loss(cond, tgt, delta_v, assets, names)
                # ONE backward: l_pix and l_per share the same graph (both
                # descend from the same decoded pred_img).
                a_pix, a_per = bw_joint((self.slc.w_pixel, l_pix),
                                        (self.slc.w_percep, l_per), name="pix")

            a_id = a_eq = a_inv = 0.0
            if do_cons:
                src_lat = self._encode_src(src_rgb)
                if do_id:
                    a_id = bw(cs * self.slc.w_identity,
                              self._identity_loss(src_lat, cond, assets), "ident")
                if do_comp:
                    l_eq, l_inv = self._compose_loss(src_lat, cond, assets, heavy)
                    a_eq = bw(cs * self.slc.w_compose, l_eq, "equiv")
                    a_inv = bw(cs * self.slc.w_inverse, l_inv, "inv")

            a_nll = 0.0
            ran_nll = False
            if heavy and self.slc.w_nll > 0:
                l_nll = self._nll_loss(cond, tgt, delta_v, assets, names)
                if l_nll is not None:      # None: no row saw its conditioning this step
                    a_nll = bw(self.slc.w_nll, l_nll, "nll")
                    ran_nll = True

            a_adv = 0.0
            fake_for_d = None
            if use_real:
                rb = self._next_real()
                r_assets = dict(crops=rb["crops"], class_id=rb["class_id"], pose=rb["pose"],
                                tgt_uv=rb["tgt_uv"], tgt_iz=rb["tgt_iz"],
                                tgt_box=rb["tgt_box"], rank=rb["rank"],
                                n_actors=rb["n_actors"])
                r_src_lat = self._encode_src(rb["src_rgb"])
                if do_id:
                    bw(cs * self.slc.w_identity,
                       self._identity_loss(r_src_lat, rb["cond"], r_assets))
                if do_comp:
                    l_eq_r, l_inv_r = self._compose_loss(r_src_lat, rb["cond"], r_assets, heavy)
                    bw(cs * self.slc.w_compose, l_eq_r)
                    bw(cs * self.slc.w_inverse, l_inv_r)
                l_adv, fake_for_d = self._adv_gen_loss(r_src_lat, rb["cond"],
                                                       rb["delta"], r_assets)
                a_adv = bw(self.slc.w_adv, l_adv, "adv")

            # AMODAL terms on their own batch from --amodal_dir (SLConfig).
            a_aenc = a_atgt = 0.0
            ran_aenc = ran_atgt = False
            if self.slc.amodal_on and bidx % max(1, self.slc.amodal_every) == 0:
                try:
                    ab = self._next_amodal()
                    a_cond, _a_tgt, a_delta, a_assets, _a_names = self._build_carla_batch(
                        ab, builder=self.amodal_builder)
                    enc_t, tgt_t, _n = self._amodal_targets(ab, a_cond, a_assets)
                except Exception as e:
                    log.warning(f"batch {bidx}: amodal build failed: {e}")
                    enc_t = tgt_t = None
                if enc_t is not None:
                    l_ae = self._amodal_enc_loss(a_assets, enc_t, a_delta)
                    if l_ae is not None:
                        a_aenc = bw(self.slc.w_amodal_enc, l_ae, "amod_enc"); ran_aenc = True
                    l_at = self._amodal_tgt_loss(a_delta, a_assets, tgt_t)
                    if l_at is not None:
                        a_atgt = bw(self.slc.w_amodal_tgt, l_at, "amod_tgt"); ran_atgt = True

            if sep_clip:
                # The generator alone sets (and is scaled by) the logged pre-clip
                # norm; each head is held to the same 1.0 on its own.
                gn = self.accelerator.clip_grad_norm_(gen_params, 1.0)
                for g_ in head_groups:
                    if g_:
                        self.accelerator.clip_grad_norm_(g_, 1.0)
            else:
                gn = self.accelerator.clip_grad_norm_(clip, 1.0)
            if gn is not None:
                try:
                    pre_norms.append(float(gn))
                except (TypeError, ValueError):
                    pass
            self.opt.step()
            self.lr_sched.step()          # PER BATCH now, not per epoch
            self.ema.update()
            if torch.cuda.is_available():
                torch.cuda.synchronize()   # so t_step holds the GPU work, not just launches
            t_step += time.perf_counter() - t0

            if use_real and fake_for_d is not None and (bidx % self.cfg.d_update_every == 0):
                agg["d"] += self._disc_step(rb["src_rgb"], fake_for_d)

            step_total = (self.slc.w_anchor * a_anchor
                          + self.slc.w_pixel * a_pix + self.slc.w_percep * a_per
                          + cs * (self.slc.w_identity * a_id
                                  + self.slc.w_compose * a_eq
                                  + self.slc.w_inverse * a_inv)
                          + self.slc.w_nll * a_nll + self.slc.w_adv * a_adv
                          + self.slc.w_amodal_enc * a_aenc + self.slc.w_amodal_tgt * a_atgt
                          + float(getattr(self.slc, "w_recon", 0.0) or 0.0) * a_rec)
            agg["amod_enc"] += a_aenc; agg["amod_tgt"] += a_atgt
            cnt["amod_enc"] += int(ran_aenc); cnt["amod_tgt"] += int(ran_atgt)
            agg["total"] += step_total; agg["anchor"] += a_anchor
            agg["ident"] += a_id; agg["equiv"] += a_eq
            agg["inv"] += a_inv; agg["pix"] += a_pix; agg["percep"] += a_per
            agg["adv"] += a_adv; agg["nll"] += a_nll
            agg["n"] += 1
            cnt["anchor"] += 1
            if heavy:
                cnt["pix"] += 1; cnt["percep"] += 1
            if ran_nll:
                cnt["nll"] += 1
            if do_id:
                cnt["ident"] += 1
            if do_comp:
                cnt["equiv"] += 1; cnt["inv"] += 1
            if use_real:
                cnt["adv"] += 1
            if bidx % 20 == 0:
                log.info(f"  E{epoch} [{bidx}/{len(self.train_loader)}] "
                         f"total={step_total:.4f} anch={a_anchor:.4f} "
                         f"pix={a_pix:.4f} per={a_per:.4f} id={a_id:.4f} "
                         f"eq={a_eq:.4f} inv={a_inv:.4f} adv={a_adv:.4f} nll={a_nll:.4f}"
                         + (f" amod_enc={a_aenc:.4f} amod_tgt={a_atgt:.4f}"
                            if self.slc.amodal_on else ""))
        n = max(agg["n"], 1)
        out = {f"train_{k}": v / n for k, v in agg.items() if k != "n"}
        # Surfaced so train() can assert a pre-flight actually executed
        # something. An epoch that ran zero batches used to be silent.
        out["steps"] = agg["n"]
        if adrop_fr:                        # only with actor_dropout_p > 0: old JSON unchanged
            out["train_actor_drop_frac"] = float(np.mean(adrop_fr))
            log.info(f"  actor-stream dropout: {100 * out['train_actor_drop_frac']:.1f}% of rows "
                     f"(p={self.slc.actor_dropout_p:g})")
        mins = (time.perf_counter() - t_epoch0) / 60.0
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        out.update(epoch_minutes=round(mins, 3), gpu_step_minutes=round(t_step / 60.0, 3),
                   build_wait_minutes=round(t_wait / 60.0, 3), peak_gpu_gb=round(peak_gb, 2))
        log.info(f"  Timing: {mins:.2f} min/epoch | {t_step / 60:.2f} min training steps "
                 f"| {t_wait / 60:.2f} min blocked on batch building "
                 f"(prefetch {'on' if pool is not None else 'off'}) "
                 f"| peak GPU mem {peak_gb:.1f} GB")

        # TRUE raw means (over the steps each term ran) + each term's
        # duty-adjusted weighted share of the gradient budget. This is the
        # number that would have caught lambda_recon=0.5, w_compose=0.5 and
        # w_percep=0.5 immediately instead of a run later each time.
        cs = self._consistency_scale(epoch)
        W = {"anchor": self.slc.w_anchor, "pix": self.slc.w_pixel,
             "percep": self.slc.w_percep, "ident": cs * self.slc.w_identity,
             "equiv": cs * self.slc.w_compose, "inv": cs * self.slc.w_inverse,
             "nll": self.slc.w_nll, "adv": self.slc.w_adv}
        if self.slc.amodal_on:
            W["amod_enc"] = self.slc.w_amodal_enc
            W["amod_tgt"] = self.slc.w_amodal_tgt
        if float(getattr(self.slc, "w_recon", 0.0) or 0.0) > 0:
            W["recon"] = self.slc.w_recon
        shares = {}
        for k, w in W.items():
            raw = agg[k] / max(cnt[k], 1)
            out[f"raw_{k}"] = raw
            shares[k] = abs(w * raw * (cnt[k] / float(n)))
        tot = sum(shares.values()) or 1.0
        log.info("  loss composition (raw mean over steps it ran | weighted "
                 "share of the LOSS VALUE -- see the gradient table below):")
        for k in sorted(shares, key=lambda z: -shares[z]):
            out[f"share_{k}"] = shares[k] / tot
            log.info(f"    {k:<7} raw={agg[k]/max(cnt[k],1):>9.4f} "
                     f"w={W[k]:<6.3f} duty={cnt[k]}/{n:<5} "
                     f"share={100*shares[k]/tot:>5.1f}%")
        out.update(CompositionalTrainer._grad_report(gsum, gcnt, cnt, n, pre_norms))
        return out

    @staticmethod
    def _grad_report(gsum: dict, gcnt: dict, cnt: dict, n: int, pre_norms: list) -> dict:
        """Gradient table for one epoch (SLConfig.grad_probe_every): each term's
        mean gradient norm on the probe steps it ran (weighted, as it entered
        the update), its DUTY-ADJUSTED share of the summed norms (a 1-in-4 term
        pushes on a quarter of the steps), the mean pre-clip total norm and the
        fraction of steps clip_grad_norm(1.0) shrank. "anchor" includes the
        recon term under w_recon (one joint backward); "pix" the perceptual."""
        out = {}
        if pre_norms:
            pn = np.asarray(pre_norms, np.float64)
            out["grad_norm_preclip"] = float(pn.mean())
            out["grad_clip_frac"] = float((pn > 1.0).mean())
        if not gsum:
            if pre_norms:
                log.info(f"  gradient: pre-clip norm mean {out['grad_norm_preclip']:.3f}, "
                         f"clipped on {100 * out['grad_clip_frac']:.0f}% of steps")
            return out
        duty = {k: (cnt.get(k, 0) / float(max(n, 1))) for k in gsum}
        mean = {k: gsum[k] / max(gcnt[k], 1) for k in gsum}
        weighted = {k: mean[k] * duty[k] for k in gsum}
        tot = sum(weighted.values()) or 1.0
        log.info("  gradient (norm of each term's own gradient on probe steps | "
                 "duty-adjusted share of the summed norms):")
        for k in sorted(weighted, key=lambda z: -weighted[z]):
            out[f"gnorm_{k}"] = mean[k]
            out[f"gshare_{k}"] = weighted[k] / tot
            log.info(f"    {k:<8} |g|={mean[k]:>9.4f}  probes={gcnt[k]:<4} "
                     f"share={100 * weighted[k] / tot:>5.1f}%")
        if pre_norms:
            log.info(f"    pre-clip total norm mean {out['grad_norm_preclip']:.3f} | "
                     f"clip_grad_norm(1.0) shrank {100 * out['grad_clip_frac']:.0f}% of steps")
        return out

    @torch.no_grad()
    def validate(self) -> dict:
        self.controlnet.eval(); self.composer.eval(); self.unc_head.eval(); self.unet.eval()
        tot, tps, n = 0.0, 0.0, 0
        for vidx, batch in enumerate(self.val_loader):
            if self.smoke_steps and vidx >= self.smoke_steps:
                break
            try:
                cond, tgt, delta_v, assets, names = self._build_carla_batch(batch)
            except Exception:
                continue
            l = self._anchor_loss(cond, tgt, delta_v, assets, names, train=False)
            if isinstance(l, tuple):          # (eps, recon) under w_recon: report eps
                l = l[0]
            with torch.no_grad():
                latents = self.vae_latent_cache.encode(self.vae, tgt.to(self.device, self.weight_dtype),
                                                       list(names), "tgt")
                ehs = self._compose(cond, delta_v, assets)
                # t_max here is NOT optional. Without it t ~ U(0,1000) and a
                # single-step x0 estimate at high t is nearly pure noise, so
                # this number was an irreducible ~20.9 dB floor that could
                # not move regardless of model quality -- and it drove four
                # runs' worth of "plateau" conclusions (62970486, 63136347,
                # 63231002). Capped, it at least measures something learnable.
                # The number that actually matters is _sampled_eval below.
                _, x0, _, _, _ = self._pred(latents, ehs, cond_img=cond,
                                            t_max=self.slc.pixel_t_max,
                                            region=self._region(assets))
                tps += psnr(self._decode(x0), tgt.to(self.device).float())
            tot += float(l); n += 1
        n = max(n, 1)
        return {"val_anchor": tot / n, "val_psnr_x0_lowt": tps / n}

    @torch.no_grad()
    def _sampled_eval(self) -> dict:
        """THE quality metric: run the real multi-step sampler (with CFG, the
        same path the sample grid and inference use) on a FIXED val subset
        and score it against tgt_rgb.

        Everything before this was either an epsilon-MSE or a single-step x0
        estimate -- neither of which is what the model is judged on. The
        subset is fixed and the noise seed is fixed, so epoch-to-epoch
        differences come only from the weights."""
        if self._sampled_eval_batch is None:
            self._sampled_eval_batch = self._build_sampled_eval_set()
            if not self._sampled_eval_batch:
                return {}
        self.controlnet.eval(); self.composer.eval()
        self.unc_head.eval(); self.unet.eval()

        tot_psnr = tot_lpips = tot_sharp = 0.0
        nimg = 0
        part = {"std": [0.0, 0.0, 0.0, 0], "large": [0.0, 0.0, 0.0, 0]}
        # SLConfig.sampled_eval_known_blend: a SECOND, separately logged score
        # with known-region blending. The standard pass above it is unchanged
        # (same call, same seed), so best.pt keeps following the same number.
        kb = float(getattr(self.slc, "sampled_eval_known_blend", 0.0) or 0.0)
        kb_tot = [0.0, 0.0, 0.0, 0.0]               # psnr, vggp, sharp, coarse psnr
        kb_part = {"std": [0.0, 0], "large": [0.0, 0]}
        # SLConfig.sampled_eval_actor_guidance (2026-10-19), the same pattern: a
        # SECOND pass, same call and seed plus three-branch actor guidance, logged
        # as sampled_ag_*. The standard pass (and so best.pt) is unchanged.
        ag = float(getattr(self.slc, "sampled_eval_actor_guidance", 0.0) or 0.0)
        if ag > 0 and not use_actor_guidance(self.slc, self.slc.sample_guidance, ag):
            # 2026-10-19 review: inert here, so the pass would re-log the standard
            # score as sampled_ag_* (and pay for it). Skipped, said once per run.
            if not getattr(self, "_ag_eval_warned", False):
                why = ("abl_no_actor_tokens: no actor stream to guide"
                       if getattr(self.slc, "abl_no_actor_tokens", False) else
                       f"it reduces to the standard sampler at cfg {self.slc.sample_guidance:g}")
                log.warning(f"sampled_eval_actor_guidance={ag:g} skipped ({why}); "
                            f"no sampled_ag_* is logged.")
                self._ag_eval_warned = True
            ag = 0.0
        ag_tot = [0.0, 0.0, 0.0]                    # psnr, vggp, sharp
        ag_part = {"std": [0.0, 0.0, 0.0, 0], "large": [0.0, 0.0, 0.0, 0]}
        for (cond, tgt, delta_v, assets, group) in self._sampled_eval_batch:
            g = torch.Generator(device=self.device).manual_seed(1234)
            img, _ = self.sample(cond, delta_v, assets,
                                 steps=self.slc.sampled_eval_steps,
                                 generator=g,
                                 guidance_scale=self.slc.sample_guidance)
            t = tgt.to(self.device).float()
            b = img.shape[0]
            for i in range(b):
                tot_psnr += psnr(img[i:i + 1], t[i:i + 1])
            vg = float(self.percep(img, t)) * b
            ps = sum(psnr(img[i:i + 1], t[i:i + 1]) for i in range(b))
            sh = float(sharpness_ratio(img, t).sum())
            tot_lpips += vg
            tot_sharp += sh
            nimg += b
            acc = part[group]
            acc[0] += ps; acc[1] += vg; acc[2] += sh; acc[3] += b
            if kb > 0:
                g = torch.Generator(device=self.device).manual_seed(1234)
                img_k, _ = self.sample(cond, delta_v, assets,
                                       steps=self.slc.sampled_eval_steps, generator=g,
                                       guidance_scale=self.slc.sample_guidance,
                                       known_blend=kb)
                coarse = cond[:, :3].to(self.device).float() * 2.0 - 1.0
                pk = sum(psnr(img_k[i:i + 1], t[i:i + 1]) for i in range(b))
                kb_tot[0] += pk
                kb_tot[1] += float(self.percep(img_k, t)) * b
                kb_tot[2] += float(sharpness_ratio(img_k, t).sum())
                kb_tot[3] += sum(psnr(coarse[i:i + 1], t[i:i + 1]) for i in range(b))
                kb_part[group][0] += pk; kb_part[group][1] += b
            if ag > 0:
                g = torch.Generator(device=self.device).manual_seed(1234)
                img_a, _ = self.sample(cond, delta_v, assets,
                                       steps=self.slc.sampled_eval_steps, generator=g,
                                       guidance_scale=self.slc.sample_guidance,
                                       actor_guidance=ag)
                pa = sum(psnr(img_a[i:i + 1], t[i:i + 1]) for i in range(b))
                va = float(self.percep(img_a, t)) * b
                sa = float(sharpness_ratio(img_a, t).sum())
                ag_tot[0] += pa; ag_tot[1] += va; ag_tot[2] += sa
                acc_a = ag_part[group]
                acc_a[0] += pa; acc_a[1] += va; acc_a[2] += sa; acc_a[3] += b
        nimg = max(nimg, 1)
        kb_metrics = {}
        if kb > 0:
            kb_metrics = {"sampled_psnr_kb": kb_tot[0] / nimg,
                          "sampled_vggp_kb": kb_tot[1] / nimg,
                          "sampled_sharp_kb": kb_tot[2] / nimg,
                          "sampled_psnr_coarse": kb_tot[3] / nimg}
            for g_, (ps_, n_) in kb_part.items():
                if n_:
                    kb_metrics[f"sampled_psnr_kb_{g_}"] = ps_ / n_
        ag_metrics = {}
        if ag > 0:
            ag_metrics = {"sampled_ag_psnr": ag_tot[0] / nimg,
                          "sampled_ag_vggp": ag_tot[1] / nimg,
                          "sampled_ag_sharp": ag_tot[2] / nimg}
            for g_, (ps_, vg_, sh_, n_) in ag_part.items():
                if n_:                      # the same batches as the standard splits
                    ag_metrics.update({f"sampled_ag_psnr_{g_}": ps_ / n_,
                                       f"sampled_ag_vggp_{g_}": vg_ / n_,
                                       f"sampled_ag_sharp_{g_}": sh_ / n_})
        split_metrics = {}
        for g, (ps, vg, sh, n) in part.items():
            if n:
                split_metrics.update({f"sampled_psnr_{g}": ps / n,
                                      f"sampled_vggp_{g}": vg / n,
                                      f"sampled_sharp_{g}": sh / n})
        # NAMED sampled_vggp, NOT sampled_lpips. This is PerceptualLoss:
        # raw VGG16 relu1_2/2_2/3_3 feature distance with no learned
        # per-channel calibration, so it is not LPIPS and a table that calls
        # it LPIPS is wrong. pipeline2_provenance.PerceptualScorer already
        # makes exactly this point in its docstring ("it is NOT calibrated
        # LPIPS; label it that way in the paper"); this backend was the one
        # place in the project still using the wrong word, which is a bad
        # thing to leave lying around in a codebase headed for submission.
        # It is a perfectly good training-time monitor -- the PAPER number
        # comes from pipeline2_provenance.eval_provenance either way.
        return {"sampled_psnr": tot_psnr / nimg,
                "sampled_vggp": tot_lpips / nimg,
                "sampled_sharp": tot_sharp / nimg,
                **split_metrics, **kb_metrics, **ag_metrics}

    def _build_sampled_eval_set(self) -> list:
        """The FIXED sampled-eval subset: the first N validation samples (the
        historical subset, so numbers stay comparable) plus the
        largest-|yaw| ones. Read from camera.json only -- no images are loaded
        to choose them. Returns [(cond, tgt, delta, assets, group)] batches."""
        from torch.utils.data import default_collate
        ds = self.val_loader.dataset
        want = min(self.slc.sampled_eval_images, len(ds))
        n_large = int(round(want * self.slc.sampled_eval_large_frac))
        std_idx = list(range(want - n_large))
        large_idx = []
        if n_large > 0:
            yaws = []
            for k, d in enumerate(getattr(ds, "samples", [])):
                if k in std_idx:
                    continue
                try:
                    with open(Path(d) / "camera.json") as f:
                        mv = CameraMove.from_camera_json(json.load(f))
                    yaws.append((abs(mv.yaw_right_deg), k))
                except Exception:
                    continue
            yaws.sort(reverse=True)
            large_idx = [k for _y, k in yaws[:n_large]]
            if yaws:
                sel = [y for y, _k in yaws[:n_large]]
                log.info(f"  sampled eval: {len(std_idx)} fixed + {len(large_idx)} "
                         f"largest-turn val samples (|yaw| {min(sel):.1f}-"
                         f"{max(sel):.1f} deg)")
        out = []
        bs = max(1, self.cfg.batch_size)
        for group, idx in (("std", std_idx), ("large", large_idx)):
            for j in range(0, len(idx), bs):
                try:
                    batch = default_collate([ds[k] for k in idx[j:j + bs]])
                    cond, tgt, delta_v, assets, _names = self._build_carla_batch(batch)
                except Exception as e:
                    log.warning(f"  sampled eval: skipped a {group} batch ({e})")
                    continue
                out.append((cond, tgt, delta_v, assets, group))
        return out

    # ── sampling ───────────────────────────────────────────────────────
    @torch.no_grad()
    def sample(self, cond, delta_v, assets, steps: int = 24,
               generator: Optional[torch.Generator] = None,
               guidance_scale: float = 1.0, known_blend: float = 0.0,
               cfg_batch: bool = True, actor_guidance: Optional[float] = None):
        """guidance_scale > 1 enables classifier-free guidance against the
        learned null sequence (trained via SLConfig.cond_dropout_p). Costs a
        second UNet+ControlNet pass per step, so it's off (1.0) by default for
        the in-training sample grid. cfg_batch (default): the conditional and
        unconditional passes run as ONE call on a doubled batch, as
        pipeline2_controlnet.sample_novel_view does; False = two calls (the old
        path, same result up to float rounding). known_blend > 0 pins the
        coarse render's known cells (blend_known); 0 samples exactly as
        before. actor_guidance (2026-10-19): the actor tokens' own guidance
        scale -- a third, no-actor branch (SLConfig.sample_actor_guidance);
        None, == guidance_scale or abl_no_actor_tokens = the two-branch sampler
        exactly (use_actor_guidance). With CFG off (g <= 1) it is the g = 1
        limit, [cond, no-actor] only (actor_guided_eps)."""
        sch = UniPCMultistepScheduler.from_config(self.noise_scheduler.config)
        sch.set_timesteps(steps, device=self.device)
        cn = self.accelerator.unwrap_model(self.controlnet).eval()
        ehs = self._compose(cond, delta_v, assets)
        B = cond.shape[0]
        use_cfg = guidance_scale > 1.0
        ehs_u = (self.accelerator.unwrap_model(self.composer)
                 .null_sequence(B, self.device).to(ehs.dtype)) if use_cfg else None
        cond_d = cond.to(self.device, self.weight_dtype)
        # SLConfig.cfg_null_image: the unconditional pass sees a ZERO image
        # (ControlNet's rule); otherwise it keeps the coarse render (legacy).
        cond_u = (torch.zeros_like(cond_d) if getattr(self.slc, "cfg_null_image", False)
                  else cond_d)
        rk = region_kwargs(self._region(assets), B)
        lat_hw = (self.cfg.image_h // 8, self.cfg.image_w // 8)
        lat = torch.randn((B, 4) + lat_hw,
                          generator=generator, device=self.device,
                          dtype=self.weight_dtype) * sch.init_noise_sigma
        known_lat = known_mask = None
        if known_blend > 0:
            known_lat, known_mask = build_known_anchor(self.vae, cond, self.device,
                                                       self.weight_dtype, lat_hw)

        def eps(li_, t_, e_, c_, rk_):
            d, m = cn(li_, t_, encoder_hidden_states=e_,
                      controlnet_cond=c_, return_dict=False, **rk_)
            return self.unet(li_, t_, encoder_hidden_states=e_,
                             down_block_additional_residuals=[r.to(self.weight_dtype) for r in d],
                             mid_block_additional_residual=m.to(self.weight_dtype),
                             return_dict=False, **rk_)[0]

        batched = use_cfg and cfg_batch
        # Three-branch actor guidance: the no-actor branch and its region come
        # from the helpers _run_sample uses too (actor_guidance_branches).
        # cfg_batch, not `batched`: with CFG off (ehs_u None) the [cond,
        # no-actor] pair is still one call (equal whenever CFG is on).
        three = use_actor_guidance(self.slc, guidance_scale, actor_guidance)
        if three:
            br = actor_guidance_branches(self.slc, lambda a_: self._compose(cond, delta_v, a_),
                                         assets, lat_hw, ehs, ehs_u, cond_d, cond_u, rk,
                                         cfg_batch)
        elif batched:
            ehs2, cond2 = torch.cat([ehs, ehs_u]), torch.cat([cond_d, cond_u])
            rk2 = tile_region_kwargs(rk, 2)
        ts = sch.timesteps
        for i, t in enumerate(ts):
            li = sch.scale_model_input(lat, t)
            with self.accelerator.autocast():
                if three:
                    np_ = actor_guided_step(eps, li, t, br, guidance_scale, float(actor_guidance))
                elif batched:
                    np_c, np_u = eps(torch.cat([li, li]), t, ehs2, cond2, rk2).chunk(2)
                    np_ = np_u + guidance_scale * (np_c - np_u)
                else:
                    np_ = eps(li, t, ehs, cond_d, rk)
                    if use_cfg:
                        np_u = eps(li, t, ehs_u, cond_u, rk)
                        np_ = np_u + guidance_scale * (np_ - np_u)
            lat = sch.step(np_, t, lat, return_dict=False)[0]
            lat = blend_known(lat, known_lat, known_mask, known_blend, self.noise_scheduler,
                              ts[i + 1] if i + 1 < len(ts) else None, generator)
        img = self._decode(lat)
        hole = F.interpolate(cond[:, 3:4].float().to(self.device), size=img.shape[-2:], mode="area")
        logvar = self.unc_head(img, hole, delta_v.to(self.device))
        return img, logvar

    @torch.no_grad()
    def save_sample_images(self, epoch: int, n: int = 4):
        out = self.output_dir / "samples"; out.mkdir(exist_ok=True)
        batch = next(iter(self.val_loader))
        try:
            cond, tgt, delta_v, assets, _ = self._build_carla_batch(batch)
        except Exception as e:
            log.warning(f"sample: {e}"); return
        n = min(n, cond.shape[0])
        g = torch.Generator(device=self.device).manual_seed(0)
        gs = self.slc.sample_guidance
        # SLConfig.sample_actor_guidance (2026-10-19); None = the old call exactly.
        ag = getattr(self.slc, "sample_actor_guidance", None)
        img, logvar = self.sample(cond[:n], delta_v[:n],
                                  {k: v[:n] for k, v in assets.items()},
                                  generator=g, guidance_scale=gs,
                                  **({} if ag is None else {"actor_guidance": ag}))
        lbl = ""                            # 2026-10-19 review: label only what ran
        if ag is not None:
            lbl = (f", actor guidance {ag:g}" if use_actor_guidance(self.slc, gs, ag)
                   else f"; sample_actor_guidance {ag:g} inert here, not applied")
        log.info(f"  (sample grid rendered with classifier-free guidance scale={gs}{lbl})")
        u8 = lambda t: ((t.cpu().permute(1, 2, 0).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        unc = logvar.exp().sqrt()
        unc = (unc / unc.amax().clamp(min=1e-6)).cpu().numpy()
        rows = []
        for i in range(n):
            um = (unc[i, 0] * 255).astype(np.uint8)
            um = cv2.applyColorMap(um, cv2.COLORMAP_INFERNO)[:, :, ::-1]
            rows.append(np.concatenate([
                u8(batch["src_rgb"][i]),
                (cond[i, :3].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                u8(img[i]), u8(tgt[i]), um], axis=1))
        cv2.imwrite(str(out / f"epoch_{epoch:04d}.png"),
                    np.concatenate(rows, 0)[:, :, ::-1])
        log.info(f"  sample grid: {out / f'epoch_{epoch:04d}.png'} "
                 f"(src | coarse | gen | tgt | uncertainty)")

    # ── checkpoint (mirrors pipeline2_controlnet.py's hardened pattern) ─
    def _unwrap(self, m):
        m = self.accelerator.unwrap_model(m)
        return getattr(m, "_orig_mod", m)

    def _ckpt(self, epoch, metrics, optimizer: bool = True):
        """The checkpoint dict. optimizer=False (best.pt) leaves out the AdamW
        and LR-schedule state -- about half of a cap-backbone checkpoint
        (~14 GB) that evaluation never reads -- and marks it weights_only;
        resuming from it starts a fresh optimizer state (load_checkpoint says
        so). The numbered checkpoints keep everything."""
        d = dict(epoch=epoch, metrics=metrics, history=self.history,
                 best_val=self._best_val, pretrained_model=self.pretrained_model,
                 cfg=self.cfg.__dict__, slc=self.slc.__dict__,
                 controlnet=self._unwrap(self.controlnet).state_dict(),
                 composer=self._unwrap(self.composer).state_dict(),
                 unc_head=self._unwrap(self.unc_head).state_dict(),
                 unet_lora=get_peft_model_state_dict(self._unwrap(self.unet)),
                 ema=self.ema.state_dict(),
                 best_sampled=getattr(self, "_best_sampled", float("inf")))
        if optimizer:
            d["opt"] = self.opt.state_dict()
            d["lr_sched"] = self.lr_sched.state_dict()
        else:
            d["weights_only"] = True
        if self.use_real:
            d["disc"] = self._unwrap(self.disc).state_dict()
            if optimizer:
                d["opt_d"] = self.opt_d.state_dict()
        if self.amodal_head is not None:
            d["amodal_head"] = self._unwrap(self.amodal_head).state_dict()
        if self.unet_unfrozen_names:
            # Just the unfrozen subset (the ControlNet baseline's format).
            usd = self._unwrap(self.unet).state_dict()
            d["unet_unfrozen"] = {n: usd[n] for n in self.unet_unfrozen_names}
        return d

    def _atomic_save(self, obj, path: Path):
        tmp = path.with_suffix(f".tmp{os.getpid()}.pt")
        try:
            torch.save(obj, tmp); os.replace(tmp, path)
        except Exception:
            Path(tmp).unlink(missing_ok=True); raise

    def _prune(self, keep=3):
        ck = sorted(self.output_dir.glob("checkpoint_epoch*.pt"))
        for old in ck[:-keep]:
            try:
                old.unlink()
            except OSError:
                pass

    def save_checkpoint(self, epoch, metrics):
        p = self.output_dir / f"checkpoint_epoch{epoch:04d}.pt"
        self._atomic_save(self._ckpt(epoch, metrics), p)
        log.info(f"  checkpoint: {p}")
        self._prune()

    def maybe_save_best(self, epoch, metrics):
        """best.pt is written ONLY on epochs with a sampled eval, by the
        blur-penalised sampled-VGG rule -- the one rule both backends share.

        Until 2026-10-01 epochs WITHOUT a sampled eval fell back to val_anchor
        and wrote the SAME best.pt. In job 64114659 that let epoch 34 (by
        val_anchor) overwrite epoch 25 (by the shared rule), whose weights the
        prune had already deleted -- so the method's best.pt was not chosen
        the way the ControlNet baseline's was. val_anchor is still tracked and
        logged, never saved."""
        if "sampled_vggp" not in metrics:
            key = metrics.get("val_anchor", float("inf"))
            if key < self._best_val:
                self._best_val = key
                log.info(f"  (lowest val_anchor so far: {key:.4f}, epoch {epoch} -- "
                         f"logged only; best.pt follows the sampled rule)")
            return
        key = selection_score(metrics["sampled_vggp"], metrics.get("sampled_sharp"),
                              self.slc.best_sharpness_floor)
        if key >= getattr(self, "_best_sampled", float("inf")):
            return
        self._best_sampled = key
        # Weights only: best.pt is read by evaluation (_load_bundle), never by
        # a resume -- the optimizer state would double its size for nothing.
        self._atomic_save(self._ckpt(epoch, metrics, optimizer=False),
                          self.output_dir / "best.pt")
        log.info(f"  -> new best by blur-penalised sampled_vggp={key:.4f} "
                 f"(epoch={epoch}, EMA weights)")

    def load_checkpoint(self, path: str) -> int:
        ck = torch.load(path, map_location=self.device)
        was = ablation_of(SLConfig(**{k: v for k, v in ck.get("slc", {}).items()
                                      if k in SLConfig.__dataclass_fields__}))
        if was != ablation_of(self.slc):
            raise SystemExit(f"{path} was trained with ablation '{was}', this run is "
                             f"'{ablation_of(self.slc)}'. Resume with --ablation {was}, "
                             f"or start a fresh run in its own output dir.")
        ck_slc = ck.get("slc", {})
        for flag, how in (("amodal_on", "--amodal_dir"), ("amodal_cue", "--amodal_cue"),
                          ("amodal_crop", "--amodal_crop"), ("amodal_plain", "--amodal_plain"),
                          ("unet_unfreeze_up_blocks", "--unfreeze_up_blocks")):
            if bool(ck_slc.get(flag, False)) != bool(getattr(self.slc, flag)):
                raise SystemExit(f"{path} was trained with {flag}={bool(ck_slc.get(flag, False))}, "
                                 f"this run has {getattr(self.slc, flag)}: resume with the "
                                 f"same {how} setting, or start a fresh run.")
        # 2026-10-15 switches that change the architecture or what guidance
        # means: a resume may not change them (defaults = the old behaviour,
        # so every earlier checkpoint passes). actor_dropout_p (2026-10-19)
        # changes the training distribution: same rule.
        for flag, dflt in (("grounded_tokens", False), ("actor_tok_grid", 0),
                           ("region_subgrid", True), ("cfg_null_image", False),
                           ("mask_pad_tokens", False), ("actor_dropout_p", 0.0),
                           ("max_actors", None), ("n_tok_actor", None)):
            if dflt is None and flag not in ck_slc:
                continue          # a fake/partial checkpoint: nothing to compare
            was_v, now_v = ck_slc.get(flag, dflt), getattr(self.slc, flag, dflt)
            if was_v != now_v:
                raise SystemExit(f"{path} was trained with {flag}={was_v}, this run has "
                                 f"{now_v}: resume with the same --{flag} setting, or "
                                 f"start a fresh run.")
        # The amodal front-end (2026-10-21) changes every coarse render: a
        # resume may not add, drop or swap the completer.
        check_resume_frontend(self.cfg, ck.get("cfg"), path)
        self._unwrap(self.controlnet).load_state_dict(ck["controlnet"])
        # strict=False: the composer gained `null_token` (classifier-free
        # guidance) after job 62970486's checkpoints were written, so a
        # resume from those would otherwise die on a missing key. A missing
        # null_token just starts from its small random init, which is the
        # same "safe to add, learns from nothing" property ControlNet's zero
        # convs and PEFT's LoRA-B have. Anything UNEXPECTED is logged loudly
        # -- that would mean a real architecture drift, not an additive one.
        check_delta_dim(ck["composer"], path, "delta_mlp.0.weight")
        miss = self._unwrap(self.composer).load_state_dict(ck["composer"], strict=False)
        if miss.missing_keys:
            log.info(f"composer: {len(miss.missing_keys)} new key(s) starting from init "
                     f"(e.g. {miss.missing_keys[:3]})")
        if miss.unexpected_keys:
            log.warning(f"composer: UNEXPECTED keys in checkpoint {miss.unexpected_keys[:5]} "
                        f"-- architecture drift, check this")
        self._unwrap(self.unc_head).load_state_dict(ck["unc_head"])
        if "unet_lora" in ck:
            set_peft_model_state_dict(self._unwrap(self.unet), ck["unet_lora"])
        if self.unet_unfrozen_names:
            _load_unfrozen(self._unwrap(self.unet), ck, path)
        if self.amodal_head is not None and "amodal_head" in ck:
            self._unwrap(self.amodal_head).load_state_dict(ck["amodal_head"])
        if self.use_real and "disc" in ck:
            self._unwrap(self.disc).load_state_dict(ck["disc"])
            try:
                self.opt_d.load_state_dict(ck["opt_d"])
            except (ValueError, KeyError):
                pass
        if "opt" not in ck:
            log.warning(f"{path} holds no optimizer state (weights_only -- a best.pt): "
                        f"resuming with a FRESH AdamW state. Resume from a "
                        f"checkpoint_epochNNNN.pt to continue the run exactly.")
        else:
            try:
                self.opt.load_state_dict(ck["opt"])
            except ValueError as e:
                log.warning(f"opt state mismatch ({e}) -- fresh optimizer state.")
        if "lr_sched" in ck:
            log.info("NOT restoring the checkpoint's lr_sched state -- a fresh "
                     "schedule is built per run (see _build_lr_sched). Restoring "
                     "it is what compounded ExponentialLR(0.95) to 3.7e-9 by "
                     "epoch 200 across jobs 62970486/63136347.")
        if "ema" in ck:
            self.ema.load_state_dict(ck["ema"])
            log.info("EMA state restored from checkpoint.")
        else:
            log.info("No EMA in checkpoint (pre-EMA run) -- EMA seeded from the "
                     "loaded weights, which is the correct cold start.")
        self._best_sampled = ck.get("best_sampled", float("inf"))
        self.history = ck.get("history", [])
        self._best_val = ck.get("best_val", float("inf"))
        se = ck.get("epoch", 0) + 1
        log.info(f"Resumed from {path} (epoch {ck.get('epoch', '?')} -> {se})")
        return se

    def train(self, start_epoch: int = 1):
        # THE EPOCH RANGE. Job 63539936's pre-flight was invoked as
        # `--num_epochs 1 --resume checkpoint_epoch0400.pt`, so start_epoch was
        # 401 and `range(401, 2)` was EMPTY. It logged "Training complete.",
        # returned 0, and the sbatch's `set -e` read that as a pass -- so the
        # pre-flight block that exists precisely to catch a first-step crash
        # BEFORE the ~1h rsync ran zero steps, and the missing-_flip_aug
        # AttributeError landed an hour later in the real run instead. EVERY
        # --smoke_steps invocation carrying a --resume had been a no-op the
        # same way. Two independent guards, because this failed silently:
        last_epoch = self.cfg.num_epochs
        if self.smoke_steps:
            # A pre-flight runs ONE epoch from wherever the resume landed.
            # --num_epochs is irrelevant to it and must not be able to skip it.
            last_epoch = start_epoch
        elif start_epoch > last_epoch:
            raise SystemExit(
                f"Nothing to do: resuming at epoch {start_epoch} but "
                f"--num_epochs is {last_epoch}. Exiting NON-ZERO on purpose -- "
                f"the old behaviour printed 'Training complete.' and returned "
                f"0, which no calling script can tell apart from a real run.")
        log.info(f"Training to {last_epoch} epochs"
                 + (f" (resume from {start_epoch})" if start_epoch > 1 else "")
                 + (f" [SMOKE: {self.smoke_steps} steps, 1 epoch, no checkpoint]"
                    if self.smoke_steps else ""))
        origin = getattr(self, "lr_origin_epoch", None)
        if origin is None:      # the 2-argument call test_compositional's fake expects
            self._build_lr_sched(start_epoch, last_epoch)
        else:
            self._build_lr_sched(start_epoch, last_epoch, origin=origin)
        for epoch in range(start_epoch, last_epoch + 1):
            log.info(f"\n{'='*60}\nEpoch {epoch}/{last_epoch}")
            tm = self.train_epoch(epoch)
            if self.smoke_steps and tm.get("steps", 0) == 0:
                raise SystemExit(
                    "[smoke] pre-flight ran ZERO training batches -- either "
                    "every batch raised inside _build_carla_batch or the "
                    "loader is empty. Failing rather than reporting a pass.")
            # Evaluate the EMA weights, not the live ones -- EMA is what
            # best.pt stores and what inference should use. validate() is
            # logging only (best.pt follows the sampled rule), so it runs every
            # slc.validate_every epochs and on the last, like the ControlNet
            # baseline's --validate_every 5; a pre-flight always runs it.
            ve = max(1, int(getattr(self.slc, "validate_every", 1) or 1))
            do_val = bool(self.smoke_steps) or epoch % ve == 0 or epoch == last_epoch
            do_sampled = epoch % self.slc.sampled_eval_every == 0 or epoch == last_epoch
            vm = {}
            if do_val or do_sampled:
                with self.ema.apply():
                    if do_val:
                        vm = self.validate()
                    if do_sampled:
                        vm.update(self._sampled_eval())
            allm = {**tm, **vm, "epoch": epoch}
            self.history.append(allm)
            log.info(f"  train loss={tm['train_total']:.4f} "
                     f"(anchor={tm['train_anchor']:.4f} pix={tm['train_pix']:.4f} "
                     f"percep={tm['train_percep']:.4f} id={tm['train_ident']:.4f} "
                     f"eq={tm['train_equiv']:.4f} inv={tm['train_inv']:.4f} "
                     f"adv={tm['train_adv']:.4f} nll={tm['train_nll']:.4f}"
                     + (f" amod_enc={tm.get('raw_amod_enc', 0.0):.4f} "
                        f"amod_tgt={tm.get('raw_amod_tgt', 0.0):.4f}" if self.slc.amodal_on else "")
                     + ")")
            # LOG THE LR. Not logging it is why ExponentialLR(0.95) silently
            # decayed two runs into uselessness before anyone noticed.
            cur_lr = self.opt.param_groups[0]["lr"]
            allm["lr"] = cur_lr
            msg = ((f"  val anchor={vm['val_anchor']:.4f} "
                    f"psnr_x0_lowt={vm['val_psnr_x0_lowt']:.2f} | lr={cur_lr:.3e}")
                   if "val_anchor" in vm else
                   f"  (validation every {ve} epochs) | lr={cur_lr:.3e}")
            if "sampled_psnr" in vm:
                msg += (f"\n  *** SAMPLED (the metric that matters): "
                        f"psnr={vm['sampled_psnr']:.2f} dB  "
                        f"vgg_percep={vm['sampled_vggp']:.4f}  "
                        f"sharp={vm.get('sampled_sharp', float('nan')):.3f}  "
                        f"(cfg={self.slc.sample_guidance}, "
                        f"{self.slc.sampled_eval_steps} steps, EMA weights)")
            if "sampled_vggp_large" in vm:
                msg += (f"\n      by turn size: std vggp={vm.get('sampled_vggp_std', float('nan')):.4f} "
                        f"sharp={vm.get('sampled_sharp_std', float('nan')):.3f} | "
                        f"LARGE vggp={vm['sampled_vggp_large']:.4f} "
                        f"sharp={vm.get('sampled_sharp_large', float('nan')):.3f} "
                        f"psnr={vm.get('sampled_psnr_large', float('nan')):.2f}")
            if "sampled_psnr_kb" in vm:
                msg += (f"\n      with known-region blend {self.slc.sampled_eval_known_blend:g}: "
                        f"psnr={vm['sampled_psnr_kb']:.2f} dB "
                        f"(std {vm.get('sampled_psnr_kb_std', float('nan')):.2f} | "
                        f"LARGE {vm.get('sampled_psnr_kb_large', float('nan')):.2f})  "
                        f"vgg_percep={vm['sampled_vggp_kb']:.4f}  "
                        f"sharp={vm['sampled_sharp_kb']:.3f} | coarse render alone "
                        f"psnr={vm['sampled_psnr_coarse']:.2f}  [not used for best.pt]")
            if "sampled_ag_psnr" in vm:
                msg += (f"\n      with actor guidance {self.slc.sampled_eval_actor_guidance:g} "
                        f"(cfg {self.slc.sample_guidance}): psnr={vm['sampled_ag_psnr']:.2f} dB "
                        f"(std {vm.get('sampled_ag_psnr_std', float('nan')):.2f} | "
                        f"LARGE {vm.get('sampled_ag_psnr_large', float('nan')):.2f})  "
                        f"vgg_percep={vm['sampled_ag_vggp']:.4f}  "
                        f"sharp={vm['sampled_ag_sharp']:.3f}  [not used for best.pt]")
            log.info(msg)
            if self.smoke_steps:
                # Exercise the sampling path too (it has its own crash
                # surface: CFG null sequence, uncertainty head, the grid
                # writer) but do NOT checkpoint -- a smoke run's weights are
                # meaningless and must never overwrite best.pt.
                self.save_sample_images(epoch)
                # PREFLIGHT_OK is a sentinel the sbatch greps for. A zero
                # exit status is NOT sufficient evidence that a pre-flight ran
                # -- that is exactly how 63539936 got through.
                log.info(f"[smoke] PREFLIGHT_OK steps={tm.get('steps', 0)} "
                         f"epoch={epoch}: train + val batches + a sample grid "
                         f"ran clean. NOT checkpointed. Exiting.")
                return
            self.maybe_save_best(epoch, allm)
            if epoch % self.cfg.save_every == 0 or epoch == last_epoch:
                self.save_checkpoint(epoch, allm)
                with self.ema.apply():
                    self.save_sample_images(epoch)
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)
        log.info("Training complete.")


# ─────────────────────────────────────────────────────────────────────────────
#  STANDALONE: build a trainer-less inference bundle
# ─────────────────────────────────────────────────────────────────────────────
def _load_unfrozen(unet, ck: dict, path) -> int:
    """Load a checkpoint's unfrozen UNet up_blocks into `unet` (already passed
    through unfreeze_unet_up_blocks). Refuses a checkpoint that should have
    them and does not: the up_blocks would silently stay at the SD weights,
    i.e. a different model from the one that was trained and scored."""
    sd = ck.get("unet_unfrozen") or {}
    if not sd:
        raise SystemExit(f"{path} was trained with unfrozen UNet up_blocks but holds "
                         f"no 'unet_unfrozen' weights")
    res = unet.load_state_dict(sd, strict=False)
    bad = [k for k in res.unexpected_keys]
    if bad:
        raise SystemExit(f"{path}: unexpected unet_unfrozen keys {bad[:3]} -- "
                         f"architecture drift")
    log.info(f"UNet up_blocks: {len(sd)} unfrozen tensors restored")
    return len(sd)


def _apply_ema_shadow(ema_state: dict, controlnet, composer, unc_head, unet) -> str:
    """Swap a checkpoint's EMA weights into freshly-built modules, in place.

    WHY THIS HAS TO EXIST. CompositionalTrainer evaluates, samples and selects
    best.pt under `with self.ema.apply()` -- i.e. every quality number this
    project reports was measured on the EMA weights. But _load_bundle used to
    load only the RAW state_dicts and ignore ck["ema"] entirely, so `infer`,
    `probe_equivariance`, `eval_perception` and all of pipeline2_provenance
    were scoring a set of weights that was never the set best.pt was chosen
    for. With decay 0.999 those are meaningfully different models, and the
    gap is largest exactly where it matters: the paper's evaluation runs
    through pipeline2_provenance, which loads through here.

    THE ORDERING CONTRACT. EMA.shadow is a positional LIST, not a name-keyed
    dict -- it is zipped against
        controlnet.parameters() + composer.parameters()
        + unc_head.parameters() + [unet params with requires_grad]
    in that exact order, which is how CompositionalTrainer.__init__ builds it.
    _load_bundle constructs the same four modules in the same order with the
    same freezing (load_frozen_sd freezes the UNet, add_unet_lora then marks
    only the LoRA matrices trainable), so the lists line up. That is a real
    coupling and it is not enforced by anything but this comment, so the
    count and every shape are verified before a single tensor is copied --
    a silent misalignment here would produce a plausible-looking model made
    of the wrong weights, which is the worst possible failure for an
    evaluation harness.

    Returns a short status string for the caller to log.
    """
    shadow = (ema_state or {}).get("shadow")
    if not shadow:
        return "absent"
    params = ([p for p in controlnet.parameters() if p.requires_grad]
              + [p for p in composer.parameters() if p.requires_grad]
              + [p for p in unc_head.parameters() if p.requires_grad]
              + [p for p in unet.parameters() if p.requires_grad])
    if len(shadow) != len(params):
        log.warning(
            f"EMA state has {len(shadow)} tensors but the rebuilt model exposes "
            f"{len(params)} trainable ones -- REFUSING to apply it and falling "
            f"back to the raw weights. These numbers will NOT match the "
            f"training-time ones. Architecture drift between the trainer and "
            f"_load_bundle is the thing to look for.")
        return "MISMATCH (raw weights used)"
    for i, (sh, p) in enumerate(zip(shadow, params)):
        if tuple(sh.shape) != tuple(p.shape):
            log.warning(
                f"EMA tensor {i} is {tuple(sh.shape)} but the model wants "
                f"{tuple(p.shape)} -- REFUSING to apply, raw weights used.")
            return "MISMATCH (raw weights used)"
    with torch.no_grad():
        for sh, p in zip(shadow, params):
            p.data.copy_(sh.to(p.device, p.dtype))
    return f"applied ({len(params)} tensors, decay={ema_state.get('decay', '?')})"


def _load_bundle(checkpoint_path: str, mixed_precision: str = "no",
                 cfg: Config = None, slc: SLConfig = None,
                 use_ema: bool = True):
    cfg = cfg or Config()
    ck = torch.load(checkpoint_path, map_location="cpu")
    # Render the way this checkpoint was trained: with the person completer it
    # names, or none (every checkpoint before 2026-10-21).
    apply_saved_frontend(cfg, ck.get("cfg"), source=checkpoint_path)
    slc = slc or SLConfig(**{k: v for k, v in ck.get("slc", {}).items()
                             if k in SLConfig().__dict__})
    # LoRA rank MUST come from the checkpoint, never a live Config() -- job
    # 62954349 crashed here because Config.unet_lora_rank had been changed
    # (16->128) by the other backend's workstream after this checkpoint was
    # trained. New checkpoints record it in ck["slc"]; ones saved before
    # SLConfig owned the field carry it in ck["cfg"] (it was on the shared
    # Config then). Fall back to SLConfig's default only if neither has it.
    if "unet_lora_rank" not in ck.get("slc", {}) and "unet_lora_rank" in ck.get("cfg", {}):
        slc.unet_lora_rank = int(ck["cfg"]["unet_lora_rank"])
    model_id = ck.get("pretrained_model", DEFAULT_PRETRAINED_MODEL)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wd = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[mixed_precision]

    vae, unet, sched = load_frozen_sd(model_id, device, wd)
    controlnet = ControlNetModel.from_unet(unet, conditioning_channels=CONDITIONING_CHANNELS).to(device)
    log.info(f"Rebuilding UNet LoRA at rank {slc.unet_lora_rank} (from checkpoint)"
             + (f" | parity switches: cfg_null_image={slc.cfg_null_image}"
                if getattr(slc, "cfg_null_image", False) else ""))
    add_unet_lora(unet, slc.unet_lora_rank)
    composer = SceneComposer(unet.config.cross_attention_dim, slc).to(device)
    unc_head = UncertaintyHead().to(device)
    controlnet.load_state_dict(ck["controlnet"])
    # strict=False -- see CompositionalTrainer.load_checkpoint (composer
    # gained null_token for CFG after the 62970486 checkpoints were saved).
    check_delta_dim(ck["composer"], checkpoint_path, "delta_mlp.0.weight")
    composer.load_state_dict(ck["composer"], strict=False)
    unc_head.load_state_dict(ck["unc_head"])
    if "unet_lora" in ck:
        set_peft_model_state_dict(unet, ck["unet_lora"])
    if slc.unet_unfreeze_up_blocks:
        # Same freezing as the trainer, so the EMA list (natural parameter
        # order, LoRA and up_blocks interleaved) lines up in _apply_ema_shadow.
        unfreeze_unet_up_blocks(unet)
        _load_unfrozen(unet, ck, checkpoint_path)
    if needs_attn_processor(slc):
        n_l = install_grounded_attention(unet, controlnet)
        log.info((f"Grounded actor tokens: region-masked cross-attention on {n_l} layers "
                  f"(token grid {slc.actor_tok_grid}, dilate {slc.region_dilate})")
                 if getattr(slc, "grounded_tokens", False) else
                 f"Padded actor slots masked out of cross-attention on {n_l} layers "
                 f"(mask_pad_tokens)")
    # AFTER every raw state_dict is in place: overwrite the trainable weights
    # with the EMA shadow, which is what the checkpoint was actually scored
    # and selected on. See _apply_ema_shadow.
    ema_status = _apply_ema_shadow(ck.get("ema"), controlnet, composer,
                                   unc_head, unet) if use_ema else "skipped"
    log.info(f"EMA weights: {ema_status}"
             + ("  <-- this checkpoint predates EMA; raw weights are the "
                "ones it was scored on, so this is correct"
                if ema_status == "absent" else ""))
    for m in (controlnet, composer, unc_head, unet, vae):
        m.eval()
    return dict(cfg=cfg, slc=slc, device=device, wd=wd, vae=vae, unet=unet,
                sched=sched, controlnet=controlnet, composer=composer,
                unc_head=unc_head, renderer=CoarseRenderer(cfg),
                epoch=ck.get("epoch", "?"), ema=ema_status)


@torch.no_grad()
def blend_known(lat, known_lat, known_mask, known_blend: float, noise_scheduler,
                t_next=None, generator=None):
    """One known-region paste after a sampler step -- the rule ControlNet's
    sample_novel_view applies (RePaint / blended latent diffusion), shared so
    both backends blend identically. The cells the coarse render KNOWS
    (known_mask = 1 - hole, soft at latent resolution) are pulled to the coarse
    render's own latents, re-noised to the level `lat` is now at (t_next), or
    clean after the last step (t_next None), with weight known_mask *
    known_blend. Hole cells are left to the sampler.

    known_blend <= 0 returns `lat` itself and draws no random numbers, so a
    caller that passes 0 samples exactly as before (same RNG stream)."""
    if known_blend <= 0 or known_lat is None or known_mask is None:
        return lat
    if t_next is not None:
        noise = torch.randn(known_lat.shape, generator=generator,
                            device=known_lat.device, dtype=known_lat.dtype)
        anchor = noise_scheduler.add_noise(known_lat, noise, t_next)
    else:
        anchor = known_lat
    w = (known_mask * known_blend).to(lat.dtype)
    return lat * (1.0 - w) + anchor.to(lat.dtype) * w


def _bundle_ehs(b, cond, delta_v, assets):
    """The composed sequence for a _load_bundle dict -- _bundle_conditioning's
    and the three-branch sampler's no-actor branch's (2026-10-19), one call."""
    dev, wd = b["device"], b["wd"]
    # composer weights are fp32 (see _load_bundle); feed it fp32, then cast
    # the resulting sequence to the frozen backbone's dtype.
    return b["composer"](
        cond.to(dev).float(), delta_v.to(dev).float(),
        assets["crops"].to(dev).float(), assets["class_id"].to(dev),
        assets["pose"].to(dev).float(), assets["tgt_uv"].to(dev).float(),
        assets["tgt_iz"].to(dev).float(), assets["rank"].to(dev),
        assets["n_actors"].to(dev)).to(wd)


def _bundle_conditioning(b, cond, delta_v, assets):
    """For a _load_bundle dict: (ehs, ehs_uncond, cond image, uncond image,
    region kwargs), shared by _run_sample and denoise_eps so the sampler and
    the per-timestep diagnostic condition the networks identically. The
    unconditional pass is the learned null sequence with a ZERO image under
    slc.cfg_null_image (ControlNet's rule), or with the coarse render
    (legacy)."""
    dev, wd, slc = b["device"], b["wd"], b["slc"]
    ehs = _bundle_ehs(b, cond, delta_v, assets)
    ehs_u = b["composer"].null_sequence(cond.shape[0], dev).to(wd)
    cond_d = cond.to(dev, wd)
    cond_u = torch.zeros_like(cond_d) if getattr(slc, "cfg_null_image", False) else cond_d
    region = actor_region(slc, assets, (b["cfg"].image_h // 8, b["cfg"].image_w // 8))
    return ehs, ehs_u, cond_d, cond_u, region_kwargs(region, cond.shape[0])


def _bundle_eps(b, lat, t, ehs, cond_img, rk: dict):
    """One ControlNet + UNet noise prediction for a _load_bundle dict."""
    wd = b["wd"]
    d, m = b["controlnet"](lat, t, encoder_hidden_states=ehs,
                           controlnet_cond=cond_img, return_dict=False, **rk)
    return b["unet"](lat, t, encoder_hidden_states=ehs,
                     down_block_additional_residuals=[r.to(wd) for r in d],
                     mid_block_additional_residual=m.to(wd), return_dict=False, **rk)[0]


@torch.no_grad()
def denoise_eps(b, cond, delta_v, assets, lat, t, uncond: bool = False) -> torch.Tensor:
    """The model's noise prediction for noisy latents `lat` (N,4,h,w) at
    timesteps `t` (N,), conditioned on ONE frame (cond / delta_v / assets of
    batch 1, repeated to N) -- the single-step view of exactly what _run_sample
    computes, for pipeline2_provenance's eps_by_t diagnostic. uncond=True
    gives the classifier-free-guidance null branch. Float32 output."""
    n = lat.shape[0]
    if cond.shape[0] != n:
        r = n // cond.shape[0]               # fixed BEFORE cond is replaced below
        rep = lambda x: x.repeat_interleave(r, 0)
        cond, delta_v = rep(cond), rep(delta_v)
        assets = {k: rep(v) for k, v in assets.items()}
    ehs, ehs_u, cond_d, cond_u, rk = _bundle_conditioning(b, cond, delta_v, assets)
    dev, wd = b["device"], b["wd"]
    ctx = (torch.autocast(device_type=dev.type, dtype=wd) if wd != torch.float32
           else contextlib.nullcontext())
    with ctx:
        out = _bundle_eps(b, lat.to(dev, wd), t.to(dev), ehs_u if uncond else ehs,
                          cond_u if uncond else cond_d, rk)
    return out.float()


def _run_sample(b, cond, delta_v, assets, steps=24, generator=None,
                guidance_scale: float = 1.0, known_blend: float = 0.0,
                cfg_batch: bool = True, actor_guidance: Optional[float] = None):
    """Shared reverse-diffusion loop for infer / eval, given a _load_bundle.

    actor_guidance (2026-10-19): three-branch guidance with the actor tokens'
    own scale (see SLConfig.sample_actor_guidance), through the same helpers as
    CompositionalTrainer.sample. None, == guidance_scale, or a checkpoint
    trained with abl_no_actor_tokens = the two-branch loop exactly; with CFG
    off (g <= 1) it is the g = 1 limit, [cond, no-actor] only.

    ControlNet's real weights are (by design) always fp32 -- it's a
    trainable module, and accelerate/AMP keeps trainable master weights in
    fp32 during training, autocast handling the reduced-precision compute
    around it. UNet has a bf16 base + a deliberately fp32 LoRA adapter
    (add_unet_lora, for optimizer precision). Both are exactly what the
    trainer's own _pred() feeds through accelerator.autocast() every step;
    this bundle path has no accelerator, so it needs the plain
    torch.autocast equivalent -- job 62960395 crashed here (mat1/mat2
    dtype mismatch in controlnet's time_embedding) because this loop
    called the raw modules directly under --mixed_precision bf16 with no
    autocast at all. Mirrors pipeline2_controlnet.py's sample_novel_view.
    """
    dev, wd = b["device"], b["wd"]
    autocast_ctx = ((lambda: torch.autocast(device_type=dev.type, dtype=wd))
                    if wd != torch.float32 else contextlib.nullcontext)
    sch = UniPCMultistepScheduler.from_config(b["sched"].config)
    sch.set_timesteps(steps, device=dev)
    ehs, ehs_u, cond_d, cond_u, rk = _bundle_conditioning(b, cond, delta_v, assets)
    use_cfg = guidance_scale > 1.0
    lat_hw = (b["cfg"].image_h // 8, b["cfg"].image_w // 8)
    lat = torch.randn((cond.shape[0], 4) + lat_hw,
                      generator=generator, device=dev, dtype=wd) * sch.init_noise_sigma
    known_lat = known_mask = None
    if known_blend > 0:
        known_lat, known_mask = build_known_anchor(b["vae"], cond, dev, wd, lat_hw)

    # cfg_batch (default): conditional + unconditional passes as ONE call on a
    # doubled batch (pipeline2_controlnet.sample_novel_view's layout); False =
    # two calls, the old path (same result up to float rounding).
    batched = use_cfg and cfg_batch
    three = use_actor_guidance(b["slc"], guidance_scale, actor_guidance)
    if three:                       # ehs_u None / cfg_batch: as in trainer.sample
        br = actor_guidance_branches(b["slc"], lambda a_: _bundle_ehs(b, cond, delta_v, a_),
                                     assets, lat_hw, ehs, ehs_u if use_cfg else None,
                                     cond_d, cond_u, rk, cfg_batch)
    elif batched:
        ehs2, cond2 = torch.cat([ehs, ehs_u]), torch.cat([cond_d, cond_u])
        rk2 = tile_region_kwargs(rk, 2)
    ts = sch.timesteps
    for i, t in enumerate(ts):
        li = sch.scale_model_input(lat, t)
        with autocast_ctx():
            if three:
                npd = actor_guided_step(lambda l_, t_, e_, c_, r_: _bundle_eps(b, l_, t_, e_, c_, r_),
                                        li, t, br, guidance_scale, float(actor_guidance))
            elif batched:
                npd_c, npd_u = _bundle_eps(b, torch.cat([li, li]), t, ehs2, cond2, rk2).chunk(2)
                npd = npd_u + guidance_scale * (npd_c - npd_u)
            else:
                npd = _bundle_eps(b, li, t, ehs, cond_d, rk)
                if use_cfg:
                    npd_u = _bundle_eps(b, li, t, ehs_u, cond_u, rk)
                    npd = npd_u + guidance_scale * (npd - npd_u)
        lat = sch.step(npd, t, lat, return_dict=False)[0]
        lat = blend_known(lat, known_lat, known_mask, known_blend, b["sched"],
                          ts[i + 1] if i + 1 < len(ts) else None, generator)
    img = b["vae"].decode(lat.to(wd) / b["vae"].config.scaling_factor,
                          return_dict=False)[0].float().clamp(-1, 1)
    hole = F.interpolate(cond[:, 3:4].float().to(dev), size=img.shape[-2:], mode="area")
    logvar = b["unc_head"](img, hole, delta_v.to(dev))
    return img, logvar


def infer_single_image(checkpoint_path, image_path, output_path,
                       delta_pitch=0.0, delta_yaw=0.0, delta_height=0.0,
                       num_inference_steps=24, mixed_precision="no",
                       guidance_scale=1.0, move: Optional[CameraMove] = None,
                       camera_height: Optional[float] = None):
    """One real photo -> novel view for `move` (or the pitch/yaw/height
    shorthand: + pitch = tilt down, + height = up). camera_height (metres)
    rescales the predicted depth to it (Config.real_camera_height_m)."""
    b = _load_bundle(checkpoint_path, mixed_precision)
    cfg, slc = b["cfg"], b["slc"]
    cfg.real_camera_height_m = camera_height
    H, W = cfg.image_h, cfg.image_w
    img = cv2.resize(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB), (W, H))
    if move is None:
        move = CameraMove.from_pitch_yaw_height(delta_pitch, delta_yaw,
                                                delta_height, move_type="user")

    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    parsed = parts.parser.parse(img)
    scene = parts.build_scene(parsed, img)
    coarse, hole, seg_tgt = parts.render_scene(scene, move, return_seg=True)
    seg = parsed["label_map"].astype(np.int32)                   # SOURCE view
    inst = parsed.get("instance_map")
    inst = np.zeros_like(seg) if inst is None else inst.astype(np.int32)
    a = extract_actor_assets(img, seg, inst, parsed["depth_map"].astype(np.float32),
                             move, cfg, b["renderer"], slc)
    assets = pack_assets(a)
    cond = conditioning_image(slc, coarse, hole, seg_tgt, seg)[None]
    delta_v = move.encode(cfg)[None]

    out, logvar = _run_sample(b, cond, delta_v, assets, num_inference_steps,
                              guidance_scale=guidance_scale)
    gen = ((out[0].cpu().permute(1, 2, 0).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    cv2.imwrite(output_path, gen[:, :, ::-1])
    unc = logvar[0, 0].exp().sqrt().cpu().numpy()
    unc = (unc / max(unc.max(), 1e-6) * 255).astype(np.uint8)
    stem = Path(output_path).stem
    od = Path(output_path).parent
    cv2.imwrite(str(od / f"{stem}_uncertainty.png"),
                cv2.applyColorMap(unc, cv2.COLORMAP_INFERNO))
    cv2.imwrite(str(od / f"{stem}_coarse.png"), coarse[:, :, ::-1])
    log.info(f"novel view -> {output_path}  (+ _uncertainty, _coarse)  "
             f"[checkpoint epoch {b['epoch']}]")


# ─────────────────────────────────────────────────────────────────────────────
#  DIAGNOSTIC: does the compositional conditioning behave compositionally?
#  (the falsifiable anti-plateau check -- see module docstring idea C)
# ─────────────────────────────────────────────────────────────────────────────
PROBE_ACTOR_LABELS = (1, 2)      # simple labels: 1 person, 2 vehicle


def _probe_regions(seg_tgt: np.ndarray, hole: np.ndarray) -> dict:
    """Target-view regions for the localised probe: actor pixels the geometry
    rendered (person/vehicle labels on seen pixels), invented pixels (the hole),
    and every other seen pixel."""
    holeb = np.asarray(hole) > 0
    actor = np.isin(np.asarray(seg_tgt), PROBE_ACTOR_LABELS) & ~holeb
    return {"actor": actor, "hole": holeb, "seen_other": ~holeb & ~actor}


def _region_means(diff: np.ndarray, regions: dict) -> dict:
    """Mean |difference| (in /255) over the whole image and each region; NaN
    for an empty region."""
    out = {"all": float(diff.mean() * 255)}
    for k, m in regions.items():
        out[k] = float(diff[m].mean() * 255) if m.any() else float("nan")
    return out


@torch.no_grad()
def probe_equivariance(checkpoint_path, data_dir, output_path,
                       n_samples=6, coarse_cache_dir=None, use_coarse_cache=True,
                       num_inference_steps=20, mixed_precision="no"):
    """
    The falsifiable anti-plateau check. For a few validation samples,
    holds the source fixed and measures (mean |.|, in /255):

      identity_err  || G(A0, 0) - VAE(A) ||                       want LOW
                    A0 = the ZERO-move coarse render and actor layout
      move_sens     || G(A, +d) - G(A, -d) ||                     want HIGH
                    the coarse render stays the +d one, so this is the
                    response to the camera TOKENS alone
      layout_resp   || G(A, d) - G(A, d; actors shifted +0.15uv) ||
      actor_resp    || G(A, d) - G(A, d; object stream OFF) ||
      reseed        || G(A, d) - G(A, d; another seed) ||       the chance
                    reference: how much the sampler alone moves things

    actor_resp and reseed are also split by target-view REGION: actor pixels
    the geometry rendered, invented (hole) pixels, other seen pixels. If the
    tokens carry actor information, actor_resp is concentrated on the actor
    region and clearly above the reseed there; if it sits in the holes at
    about a reseed's size, removing the tokens just re-rolls invented content.

    FIXED 2026-10-07. identity_err used to condition on the +d render (the
    conditioning image was built once, for the sample's real move) while
    asking for delta 0, i.e. it scored a TARGET-view generation against the
    source photo -- 85.6/255 on the fixed-recipe method (64477615), and the
    2026-09-10 reading of 101.9 as a training bug was wrong for the same
    reason. It now renders the zero move (through an uncached builder, so
    the shared cache never sees a zero-move entry under a sample's name).
    The run on 64477615 also showed layout_resp 1.0 vs actor_resp 9.9 with
    actor_resp tracking move_sens (r 0.61) more than the actor count (0.29),
    which is what the region split and the reseed reference now test.

    Writes the strip PNG and <output>.json (per sample + means).
    """
    b = _load_bundle(checkpoint_path, mixed_precision)
    cfg, slc = b["cfg"], b["slc"]
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    cb = CoarseBatchBuilder(cfg, parts, data_dir, cache_dir=coarse_cache_dir,
                            use_cache=use_coarse_cache)
    cb0 = CoarseBatchBuilder(cfg, parts, data_dir, cache_dir=coarse_cache_dir,
                             use_cache=False)          # zero-move renders: never cached
    val = CARLADataset(data_dir, cfg, split="val", val_split=cfg.val_split)

    def gen(cond, dv, assets, seed=0):
        g = torch.Generator(device=b["device"]).manual_seed(seed)
        img, _ = _run_sample(b, cond, dv, assets, num_inference_steps, generator=g)
        return img.float()

    def assets_for(s, batch, move):
        a = extract_actor_assets(
            ((s["src_rgb"].permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8),
            batch["src_seg"][0, 0].numpy().astype(np.int32),
            batch["src_instance"][0, 0].numpy().astype(np.int32),
            batch["src_depth"][0, 0].numpy(), move, cfg, b["renderer"], slc)
        return a, pack_assets(a)

    def absdiff(x, y):
        return (x - y).abs().mean(1)[0].cpu().numpy()          # (H,W) in [0,2]/2 -> /255 below

    u8 = lambda t: ((t[0].cpu().permute(1, 2, 0).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    rows, recs = [], []
    for si in range(min(n_samples, len(val))):
        s = val[si]
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in s.items()}
        src_seg = batch["src_seg"][0, 0].numpy()
        move = CameraMove.decode(s["delta"], cfg, s["move_type"])
        coarse, hole, seg_tgt = cb.render_raw(batch, 0)
        cond = conditioning_image(slc, coarse, hole, seg_tgt, src_seg)[None]
        a, assets = assets_for(s, batch, move)
        n_act = int(a["n_actors"])

        batch0 = dict(batch)
        batch0["delta"] = CameraMove().encode(cfg)[None]
        coarse0, hole0, seg0 = cb0.render_raw(batch0, 0)
        cond0 = conditioning_image(slc, coarse0, hole0, seg0, src_seg)[None]
        _a0, assets0 = assets_for(s, batch, CameraMove())

        src_in = s["src_rgb"][None].to(b["device"], b["wd"])
        src_rec = b["vae"].decode(
            b["vae"].encode(src_in).latent_dist.mean, return_dict=False
        )[0].float().clamp(-1, 1)

        d_pos = move.encode(cfg)[None]
        d_neg = move.scaled(-1.0).encode(cfg)[None]
        d_zero = CameraMove().encode(cfg)[None]
        assets_shift = dict(assets)
        assets_shift["tgt_uv"] = assets["tgt_uv"] + 0.15
        if "tgt_box" in assets:            # grounded tokens: the region moves too
            assets_shift["tgt_box"] = assets["tgt_box"] + 0.15
        assets_noact = dict(assets)
        assets_noact["n_actors"] = torch.zeros_like(assets["n_actors"])

        g0 = gen(cond0, d_zero, assets0)
        g_pos = gen(cond, d_pos, assets)
        g_neg = gen(cond, d_neg, assets)
        g_shift = gen(cond, d_pos, assets_shift)
        g_noact = gen(cond, d_pos, assets_noact)
        g_seed = gen(cond, d_pos, assets, seed=1)

        regions = _probe_regions(seg_tgt, hole)
        d_act, d_seed = absdiff(g_pos, g_noact), absdiff(g_pos, g_seed)
        rec = {"sample": s.get("sample_name", str(si)), "n_actors": n_act,
               "hole_frac": round(float(regions["hole"].mean()), 4),
               "actor_frac": round(float(regions["actor"].mean()), 4),
               "identity_err": float((g0 - src_rec).abs().mean() * 255),
               "move_sens": float((g_pos - g_neg).abs().mean() * 255),
               "layout_resp": float((g_pos - g_shift).abs().mean() * 255) if n_act else float("nan"),
               "actor_resp": _region_means(d_act, regions) if n_act else None,
               "reseed": _region_means(d_seed, regions)}
        recs.append(rec)
        ar = rec["actor_resp"] or {}
        log.info(f"  sample {si} (n_actors={n_act}, hole {100*rec['hole_frac']:.0f}%, "
                 f"actor px {100*rec['actor_frac']:.1f}%): identity_err={rec['identity_err']:.1f} "
                 f"move_sens={rec['move_sens']:.1f} layout_resp={rec['layout_resp']:.1f} | "
                 f"actor_resp actor/hole/seen {ar.get('actor', float('nan')):.1f}/"
                 f"{ar.get('hole', float('nan')):.1f}/{ar.get('seen_other', float('nan')):.1f} "
                 f"vs reseed {rec['reseed']['actor']:.1f}/{rec['reseed']['hole']:.1f}/"
                 f"{rec['reseed']['seen_other']:.1f}")
        heat = np.repeat((np.clip(d_act * 4, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
        rows.append(np.concatenate([u8(src_rec), u8(g0), u8(g_pos), u8(g_noact),
                                    u8(g_seed), heat], axis=1))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, np.concatenate(rows, 0)[:, :, ::-1])

    def m(key, sub=None):
        v = [(r[key] or {}).get(sub, float("nan")) if sub else r[key] for r in recs]
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    means = {"identity_err": m("identity_err"), "move_sens": m("move_sens"),
             "layout_resp": m("layout_resp")}
    for reg in ("all", "actor", "hole", "seen_other"):
        means[f"actor_resp_{reg}"] = m("actor_resp", reg)
        means[f"reseed_{reg}"] = m("reseed", reg)
    Path(output_path).with_suffix(".json").write_text(json.dumps(
        {"checkpoint": str(checkpoint_path), "epoch": b.get("epoch"),
         "ablation": ablation_of(slc), "n_samples": len(recs), "means": means,
         "samples": recs}, indent=2))
    log.info(f"probe_equivariance -> {output_path} (+ .json)  cols: VAE(A) | G(A0,0) | "
             f"G(A,+d) | G(A,+d; tokens OFF) | G(A,+d; seed 1) | |tokens on - off| x4")
    log.info(f"  MEAN identity_err={means['identity_err']:.1f}  move_sens={means['move_sens']:.1f}  "
             f"layout_resp={means['layout_resp']:.1f}  (/255)")
    log.info(f"  {'region':<12}{'actor_resp':>11}{'reseed':>9}{'ratio':>8}")
    for reg in ("all", "actor", "hole", "seen_other"):
        ar, rs = means[f"actor_resp_{reg}"], means[f"reseed_{reg}"]
        log.info(f"  {reg:<12}{ar:>11.1f}{rs:>9.1f}{ar / rs if rs and np.isfinite(rs) else float('nan'):>8.2f}")
    log.info("  READ: tokens carry actor information if actor_resp is highest on the ACTOR "
             "region and clearly above the reseed there. actor_resp sitting in the holes "
             "at about a reseed's size = removing the tokens just re-rolls invented content.")
    return means


# ─────────────────────────────────────────────────────────────────────────────
#  EVAL: perception consistency + uncertainty calibration  (idea D + framing 7)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def eval_perception(checkpoint_path, data_dir, n_samples=200,
                    coarse_cache_dir=None, use_coarse_cache=True,
                    num_inference_steps=24, mixed_precision="no"):
    """
    Two numbers the six reviewed papers do not report:

      (1) Perception consistency. Run a frozen COCO Faster R-CNN on the
          GENERATED novel view and on the real CARLA target. Report
          person/car detection-count agreement and mean IoU of greedily
          matched boxes. Reframes "is it pretty" as "is it 3D-consistent
          enough for a downstream detector to agree with reality".

      (2) AUSE of the uncertainty head -- how well predicted per-pixel
          uncertainty ranks true error (0 = perfect, lower is better).
    """
    try:
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
        det = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    except Exception as e:
        log.error(f"Could not load torchvision detector ({e}). "
                  f"Pre-download its weights on a login node, then rerun.")
        return
    b = _load_bundle(checkpoint_path, mixed_precision)
    cfg, slc = b["cfg"], b["slc"]
    det.eval().to(b["device"])
    COCO_PERSON, COCO_CAR = 1, 3

    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    cb = CoarseBatchBuilder(cfg, parts, data_dir, cache_dir=coarse_cache_dir,
                            use_cache=use_coarse_cache)
    val = CARLADataset(data_dir, cfg, split="val", val_split=cfg.val_split)

    def boxes(img_m11):
        x = (img_m11.to(b["device"]).float() + 1) / 2
        out = det([x[0]])[0]
        keep = out["scores"] > 0.5
        return out["boxes"][keep], out["labels"][keep]

    def iou_match(ba, bb):
        if len(ba) == 0 or len(bb) == 0:
            return 0.0
        ious = []
        used = set()
        for i in range(len(ba)):
            best, bj = 0.0, -1
            for j in range(len(bb)):
                if j in used:
                    continue
                xa = max(ba[i, 0], bb[j, 0]); ya = max(ba[i, 1], bb[j, 1])
                xb = min(ba[i, 2], bb[j, 2]); yb = min(ba[i, 3], bb[j, 3])
                inter = max(0.0, float(xb - xa)) * max(0.0, float(yb - ya))
                ua = float((ba[i, 2] - ba[i, 0]) * (ba[i, 3] - ba[i, 1]))
                ub = float((bb[j, 2] - bb[j, 0]) * (bb[j, 3] - bb[j, 1]))
                v = inter / (ua + ub - inter + 1e-6)
                if v > best:
                    best, bj = v, j
            if bj >= 0:
                used.add(bj); ious.append(best)
        return float(np.mean(ious)) if ious else 0.0

    cnt_err, iou_acc, ause_acc, n = [], [], [], 0
    for si in range(min(n_samples, len(val))):
        s = val[si]
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in s.items()}
        try:
            coarse, hole, seg_tgt = cb.render_raw(batch, 0)
        except Exception:
            continue
        cond = conditioning_image(slc, coarse, hole, seg_tgt,
                                  batch["src_seg"][0, 0].numpy())[None]
        move = CameraMove.decode(s["delta"], cfg, s["move_type"])
        a = extract_actor_assets(
            ((s["src_rgb"].permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8),
            batch["src_seg"][0, 0].numpy().astype(np.int32),
            batch["src_instance"][0, 0].numpy().astype(np.int32),
            batch["src_depth"][0, 0].numpy(), move, cfg, b["renderer"], slc)
        assets = pack_assets(a)
        dv = s["delta"][None]
        g = torch.Generator(device=b["device"]).manual_seed(0)
        gen_img, logvar = _run_sample(b, cond, dv, assets, num_inference_steps, generator=g)
        tgt = s["tgt_rgb"][None]

        gb, gl = boxes(gen_img)
        tb, tl = boxes(tgt)
        for cls in (COCO_PERSON, COCO_CAR):
            cnt_err.append(abs(int((gl == cls).sum()) - int((tl == cls).sum())))
        iou_acc.append(iou_match(gb.cpu().numpy(), tb.cpu().numpy()))

        err = (gen_img.cpu() - tgt).abs().mean(1, keepdim=True)
        unc = logvar.cpu().exp().sqrt()
        ause_acc.append(compute_ause(err[0, 0], F.interpolate(unc, size=err.shape[-2:])[0, 0]))
        n += 1

    log.info(f"eval_perception over {n} val samples (checkpoint epoch {b['epoch']}):")
    log.info(f"  detection-count |gen - tgt|  (person & car): {np.mean(cnt_err):.3f}")
    log.info(f"  matched-box mean IoU (gen vs tgt):           {np.mean(iou_acc):.3f}")
    log.info(f"  uncertainty AUSE (lower=better, 0=perfect):  {np.nanmean(ause_acc):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
#  AMODAL PROBE: does a checkpoint's actor code CONTAIN the hidden appearance?
# ─────────────────────────────────────────────────────────────────────────────
def _ema_into_composer(ck: dict, composer: nn.Module) -> str:
    """Copy a checkpoint's EMA weights into `composer` alone. EMA.shadow is a
    positional list over controlnet + composer + unc_head + LoRA parameters
    (_apply_ema_shadow); the composer's block is found by its parameter
    shapes followed immediately by the uncertainty head's, so neither
    ControlNet nor the UNet has to be built. Refuses -- raw weights stay --
    unless exactly one position matches."""
    shadow = (ck.get("ema") or {}).get("shadow")
    if not shadow:
        return "absent (raw weights)"
    cp = [q for q in composer.parameters() if q.requires_grad]
    want = [tuple(q.shape) for q in cp] + [tuple(q.shape) for q in UncertaintyHead().parameters()]
    shapes = [tuple(t.shape) for t in shadow]
    hits = [k for k in range(len(shapes) - len(want) + 1) if shapes[k:k + len(want)] == want]
    if len(hits) != 1:
        return f"not located ({len(hits)} shape matches) -- raw weights used"
    with torch.no_grad():
        for sh, q in zip(shadow[hits[0]:hits[0] + len(cp)], cp):
            q.data.copy_(sh.to(q.dtype))
    return f"applied (composer block at shadow[{hits[0]}])"


def _probe_items(amodal_dir: str, cfg: Config, slc: SLConfig, split: str, max_items: int,
                 encoders: dict, device, num_workers: int, seed: int) -> dict:
    """Per actor with a usable source-view amodal record: the codes every
    encoder in `encoders` gives it (computed once; the encoders are frozen),
    its pose and camera move, and its source- and target-view targets
    (uint8 RGB + masks, to keep thousands of actors in memory)."""
    ds = CARLADataset(amodal_dir, cfg, split=split, val_split=cfg.val_split)
    ds.samples = [d for d in ds.samples if (d / AMODAL_FILE).is_file()]
    if not ds.samples:
        raise SystemExit(f"probe_amodal: no {split} samples with {AMODAL_FILE} in {amodal_dir}")
    random.Random(seed).shuffle(ds.samples)          # a capped probe samples the whole split
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers)
    renderer = CoarseRenderer(cfg)
    gate = AmodalGate(min_agree_psnr=slc.amodal_min_psnr)
    to_u8 = lambda x: np.clip((x + 1.0) * 127.5, 0, 255).astype(np.uint8)
    keys = ("cls", "pose", "delta", "s_rgb", "s_mask", "s_hid", "s_geom",
            "t_ok", "t_rgb", "t_mask", "t_geom")
    out = {k: [] for k in keys}
    out["tok"] = {name: [] for name in encoders}
    pend = []                                        # (crop, cls, pose) awaiting encoding

    def flush():
        if not pend:
            return
        crops = torch.as_tensor(np.stack([c for c, _k, _p in pend])).to(device)
        cls = torch.as_tensor([k for _c, k, _p in pend]).to(device)
        pose = torch.as_tensor(np.stack([q for _c, _k, q in pend])).to(device)
        with torch.no_grad():
            for name, enc in encoders.items():
                t = (torch.zeros(len(pend), slc.n_tok_actor, enc.C, device=device)
                     if name == "zero_code" else enc(crops, cls, pose))
                out["tok"][name].append(t.half().cpu())
        pend.clear()

    n_samples = 0
    for batch in loader:
        name = batch["sample_name"][0]
        try:
            rec = load_amodal(Path(amodal_dir) / name)
        except Exception as e:
            log.debug(f"probe: {name}: {e}")
            continue
        n_samples += 1
        move = CameraMove.decode(batch["delta"][0], cfg)
        src = ((batch["src_rgb"][0].permute(1, 2, 0).numpy() + 1.0) * 127.5).astype(np.uint8)
        seg = batch["src_seg"][0, 0].numpy().astype(np.int32)
        inst = batch["src_instance"][0, 0].numpy().astype(np.int32)
        a = extract_actor_assets(src, seg, inst, batch["src_depth"][0, 0].numpy(),
                                 move, cfg, renderer, slc)
        tinst = batch["tgt_instance"][0, 0].numpy()
        ids = a["inst_id"][:a["n_actors"]]
        for k, iid in enumerate(ids):
            iid = int(iid)
            r = rec.index_of(iid)
            if iid < 0 or (ids == iid).sum() > 1 or r is None or not gate.usable(rec, r, "src"):
                continue
            et = encoder_target(rec, r, (inst == iid) & (seg == int(a["class_id"][k]) + 1), CROP_RES)
            if et is None:
                continue
            tv = (target_view_target(rec, r, tinst == iid, CROP_RES)
                  if gate.usable(rec, r, "tgt") else None)
            pend.append((a["crops"][k], int(a["class_id"][k]), a["pose"][k]))
            out["cls"].append(int(a["class_id"][k])); out["pose"].append(a["pose"][k])
            out["delta"].append(batch["delta"][0].numpy())
            out["s_rgb"].append(to_u8(et["rgb"])); out["s_mask"].append(et["mask"][0] > 0.5)
            out["s_hid"].append(et["hidden"][0] > 0.5); out["s_geom"].append(et["geom"])
            out["t_ok"].append(tv is not None)
            out["t_rgb"].append(to_u8(tv["rgb"]) if tv else np.zeros((3, CROP_RES, CROP_RES), np.uint8))
            out["t_mask"].append(tv["mask"][0] > 0.5 if tv else np.zeros((CROP_RES, CROP_RES), bool))
            out["t_geom"].append(tv["geom"] if tv else np.zeros(5, np.float32))
            if len(pend) >= 256:
                flush()
        if len(out["cls"]) >= max_items:
            break
    flush()
    res = {k: np.stack(v) if k != "t_ok" else np.array(v, bool) for k, v in out.items() if k != "tok"}
    res["tok"] = {name: torch.cat(v) for name, v in out["tok"].items()}
    res["n_samples"] = n_samples
    return res


def _probe_batch(d: dict, idx, tok: torch.Tensor, ident: torch.Tensor, device):
    f = lambda a: torch.as_tensor(a[idx])
    rgb = lambda a: f(a).float().to(device) / 127.5 - 1.0
    pose = f(d["pose"]).float().to(device)
    return dict(tok=tok[idx].float().to(device),
                s_view=torch.cat([ident.expand(len(idx), -1), pose], 1),
                t_view=torch.cat([f(d["delta"]).float().to(device), pose], 1),
                s_geom=f(d["s_geom"]).to(device), t_geom=f(d["t_geom"]).to(device),
                s_rgb=rgb(d["s_rgb"]), t_rgb=rgb(d["t_rgb"]),
                s_mask=f(d["s_mask"]).float()[:, None].to(device),
                s_hid=f(d["s_hid"]).float()[:, None].to(device),
                t_mask=f(d["t_mask"]).float()[:, None].to(device),
                t_ok=f(d["t_ok"]).to(device))


def _fit_probe(tr: dict, tok: torch.Tensor, C: int, n_tok: int, slc: SLConfig, ident,
               steps: int, batch_size: int, lr: float, device, seed: int) -> "AmodalDecoder":
    """A FRESH AmodalDecoder on frozen codes, with the training loss of
    amod_enc (source + view-consistent target part)."""
    torch.manual_seed(seed)
    dec = AmodalDecoder(C, n_tok).to(device)
    opt = torch.optim.Adam(dec.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps))
    g = np.random.default_rng(seed)
    N = tok.shape[0]
    for _step in range(steps):
        idx = g.integers(0, N, size=min(batch_size, N))
        b = _probe_batch(tr, idx, tok, ident, device)
        rgb_p, ml = dec(b["tok"], b["s_geom"], b["s_view"])
        loss = amodal_decoder_loss(rgb_p, ml, b["s_rgb"], b["s_mask"], b["s_hid"],
                                   slc.amodal_hidden_weight)
        if slc.amodal_view_weight > 0 and bool(b["t_ok"].any()):
            k = b["t_ok"]
            rgb_t, ml_t = dec(b["tok"][k], b["t_geom"][k], b["t_view"][k])
            loss = loss + slc.amodal_view_weight * amodal_decoder_loss(
                rgb_t, ml_t, b["t_rgb"][k], b["t_mask"][k], torch.zeros_like(b["t_mask"][k]), 1.0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return dec.eval()


@torch.no_grad()
def _score_probe(dec, va: dict, tok: torch.Tensor, ident, device, batch_size: int = 256) -> dict:
    """Pixel-pooled mean absolute error in grey levels (0-255) on the HIDDEN
    part of the source view (the number this probe exists for), the visible
    part, and the whole actor in the target view; plus amodal-mask IoU."""
    acc = dict(hid=[0.0, 0], vis=[0.0, 0], tv=[0.0, 0], iou_i=0.0, iou_u=0.0)
    N = tok.shape[0]
    for s0 in range(0, N, batch_size):
        idx = np.arange(s0, min(N, s0 + batch_size))
        b = _probe_batch(va, idx, tok, ident, device)
        rgb_p, ml = dec(b["tok"], b["s_geom"], b["s_view"])
        err = (rgb_p - b["s_rgb"]).abs().mean(1, keepdim=True) * 127.5
        hid, vis = b["s_hid"] > 0.5, (b["s_mask"] > 0.5) & (b["s_hid"] < 0.5)
        acc["hid"][0] += float(err[hid].sum()); acc["hid"][1] += int(hid.sum())
        acc["vis"][0] += float(err[vis].sum()); acc["vis"][1] += int(vis.sum())
        pm, gm = ml > 0, b["s_mask"] > 0.5
        acc["iou_i"] += float((pm & gm).sum()); acc["iou_u"] += float((pm | gm).sum())
        k = b["t_ok"]
        if bool(k.any()):
            rgb_t, _ = dec(b["tok"][k], b["t_geom"][k], b["t_view"][k])
            e = (rgb_t - b["t_rgb"][k]).abs().mean(1, keepdim=True) * 127.5
            tm = b["t_mask"][k] > 0.5
            acc["tv"][0] += float(e[tm].sum()); acc["tv"][1] += int(tm.sum())
    mean = lambda a: round(a[0] / a[1], 3) if a[1] else None
    return {"hidden_l1": mean(acc["hid"]), "hidden_px": acc["hid"][1],
            "visible_l1": mean(acc["vis"]), "target_view_l1": mean(acc["tv"]),
            "target_view_px": acc["tv"][1],
            "mask_iou": round(acc["iou_i"] / max(acc["iou_u"], 1.0), 4)}


def composer_width(state: dict, slc: SLConfig) -> int:
    """A saved composer's token width C (the cross-attention dim). With
    actor_tok_grid (grounded tokens) the asset head emits ONE token per grid
    cell -- C rows, not n_tok_actor * C -- so probe_amodal's old head-based
    rule divided 768 by 4 and rebuilt a 192-wide composer (job 66418747).
    type_embed is (3, C) whatever the token layout."""
    if "type_embed.weight" in state:
        return int(state["type_embed.weight"].shape[1])
    grid = int(getattr(slc, "actor_tok_grid", 0) or 0)
    return int(state["asset_encoder.head.1.weight"].shape[0]) // (1 if grid else slc.n_tok_actor)


def probe_amodal(checkpoint: str, amodal_dir: str, output: str, steps: int = 3000,
                 batch_size: int = 128, lr: float = 1e-3, max_train_items: int = 8000,
                 max_val_items: int = 3000, train_split: str = "train", val_split: str = "val",
                 num_workers: int = 2, use_ema: bool = True, seed: int = 0,
                 cfg: Optional[Config] = None) -> dict:
    """
    THE MECHANISM TEST: does an actor's code CONTAIN the appearance its
    source photo did not show? Freeze the checkpoint's AmodalAssetEncoder,
    train a FRESH AmodalDecoder on top of it (same objective as amod_enc) on
    the amodal train towns, and score how well the HIDDEN part of each actor
    can be read back out on the held-out town. Two controls get the same
    decoder, data and budget:
      random_encoder  the same architecture, never trained (seeded)
      zero_code       no code at all: the decoder sees only geometry, pose and
                      the camera move -- what class/shape priors alone recover
    "hidden_gain" = control L1 minus model L1 on hidden pixels: what the code
    adds. Run it on the plain method, the amodal arm, the inputs-only arm and
    the extra-data control (amodal_plain) with the same data: the claim is that
    amodal supervision -- not the architecture, not the inputs, not the extra
    pairs -- puts the hidden appearance into the code.
    A probe that retrains its own readout is fair to a checkpoint whose
    training never had a decoder (the plain method).

    Needs only the checkpoint file and an amodal_capture.py dataset: no SD
    weights, no ControlNet, no UNet. GPU if available, CPU otherwise.
    """
    cfg = cfg or Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location="cpu")
    slc = SLConfig(**{k: v for k, v in ck.get("slc", {}).items() if k in SLConfig().__dict__})
    grid = int(getattr(slc, "actor_tok_grid", 0) or 0)
    C = composer_width(ck["composer"], slc)
    composer = SceneComposer(C, slc)
    miss = composer.load_state_dict(ck["composer"], strict=False)
    if miss.unexpected_keys:
        log.warning(f"probe: unexpected composer keys {miss.unexpected_keys[:4]}")
    ema = _ema_into_composer(ck, composer) if use_ema else "skipped (--no_ema)"
    log.info(f"probe_amodal: {checkpoint} | epoch {ck.get('epoch', '?')} | ablation "
             f"{ablation_of(slc)} | amodal_on={slc.amodal_on} cue={slc.amodal_cue} "
             f"crop={slc.amodal_crop} | C={C} | EMA {ema} | {device}")
    torch.manual_seed(seed)
    rand = AmodalAssetEncoder(C, slc.n_tok_actor, in_ch=crop_channels(slc), grid=grid)
    encoders = {"model": composer.asset_encoder.to(device).eval(),
                "random_encoder": rand.to(device).eval(),
                "zero_code": composer.asset_encoder}       # placeholder: zeros are made in flush
    tr = _probe_items(amodal_dir, cfg, slc, train_split, max_train_items, encoders,
                      device, num_workers, seed)
    va = _probe_items(amodal_dir, cfg, slc, val_split, max_val_items, encoders,
                      device, num_workers, seed + 1)
    log.info(f"probe_amodal: {len(tr['cls'])} train actors ({tr['n_samples']} samples, "
             f"{int(tr['t_ok'].sum())} with a target view) | {len(va['cls'])} val actors "
             f"({va['n_samples']} samples) | {int(va['s_hid'].sum())} hidden val pixels")
    ident = CameraMove().encode(cfg).float()[None].to(device)
    results = {}
    for name in encoders:
        dec = _fit_probe(tr, tr["tok"][name], C, slc.n_tok_actor, slc, ident, steps,
                         batch_size, lr, device, seed)
        results[name] = _score_probe(dec, va, va["tok"][name], ident, device)
        log.info(f"  {name:<15} {results[name]}")
    for ctrl in ("random_encoder", "zero_code"):
        m, c = results["model"]["hidden_l1"], results[ctrl]["hidden_l1"]
        results[f"hidden_gain_vs_{ctrl}"] = round(c - m, 3) if m is not None and c is not None else None
    out = {"checkpoint": checkpoint, "epoch": ck.get("epoch"), "ema": ema,
           "slc": {k: getattr(slc, k) for k in ("amodal_on", "amodal_cue", "amodal_crop",
                                                "amodal_plain", "amodal_view_weight",
                                                "abl_no_actor_tokens")},
           "amodal_dir": amodal_dir, "train_split": train_split, "val_split": val_split,
           "n_train_actors": int(len(tr["cls"])), "n_val_actors": int(len(va["cls"])),
           "steps": steps, "seed": seed, "results": results}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    log.info(f"probe_amodal: hidden-pixel L1 (grey levels, lower = the code holds more of "
             f"the hidden actor): model {results['model']['hidden_l1']} | random encoder "
             f"{results['random_encoder']['hidden_l1']} | no code "
             f"{results['zero_code']['hidden_l1']} -> wrote {output}")
    return out


def parse_args():
    p = argparse.ArgumentParser(
        description="Pipeline 2, compositional / cycle-consistent backbone (SceneLift-C): "
                    "amodal per-object asset codes + scene-graph composition + "
                    "cycle/equivariance training on unpaired real images + calibrated uncertainty.")
    sub = p.add_subparsers(dest="mode", required=True)

    t = sub.add_parser("train", help="Train the compositional / cycle-consistent backend")
    t.add_argument("--data_dir", required=True)
    t.add_argument("--output_dir", default="./checkpoints_comp")
    t.add_argument("--real_dir", default=None,
                   help="folder of unpaired real street photos (enables the "
                        "cycle/equivariance-on-real stream + realism discriminator)")
    t.add_argument("--pretrained_model", default=DEFAULT_PRETRAINED_MODEL)
    t.add_argument("--batch_size", type=int, default=None)
    t.add_argument("--num_epochs", type=int, default=None)
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--save_every", type=int, default=None)
    t.add_argument("--resume", default=None,
                   help="a checkpoint_epochNNNN.pt, or the run's checkpoint DIRECTORY "
                        "to resume from its newest checkpoint")
    t.add_argument("--lr_origin_epoch", type=int, default=None,
                   help="with --resume: continue the LR schedule of a run that started "
                        "at this epoch (usually 1) instead of restarting the cosine -- "
                        "keeps a timed-out run matched to uninterrupted ones")
    t.add_argument("--coarse_cache_dir", default=None)
    t.add_argument("--no_coarse_cache", action="store_true")
    t.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    t.add_argument("--no_compile", action="store_true")
    t.add_argument("--real_frac", type=float, default=None,
                   help="fraction of steps that also draw a real batch (default SLConfig 0.5)")
    t.add_argument("--heavy_every", type=int, default=None,
                   help="run decode-based loss terms (inverse-pixel, NLL) 1 step in N")
    t.add_argument("--unet_lora_rank", type=int, default=None,
                   help="UNet LoRA rank (default SLConfig 16). Owned by this backend, "
                        "NOT pipeline2_carla_v2.Config -- a --resume auto-overrides this "
                        "from the checkpoint's own recorded rank.")
    t.add_argument("--unfreeze_up_blocks", action="store_true",
                   help="also train the UNet's up_blocks at --unet_unfrozen_lr (the "
                        "ControlNet baseline's capacity; with --unet_lora_rank 128 the "
                        "trainable size matches it). See SLConfig.unet_unfreeze_up_blocks")
    t.add_argument("--unet_unfrozen_lr", type=float, default=None,
                   help="LR of the unfrozen up_blocks (default 1e-5, the baseline's)")
    t.add_argument("--w_identity", type=float, default=None,
                   help="identity consistency weight G(A,0)~A (default 0.5; 0 = off)")
    t.add_argument("--w_inverse", type=float, default=None,
                   help="inverse consistency weight G(G(A,+d),-d)~A (default 0.5; 0 = off). "
                        "With --w_identity 0 --w_inverse 0 --w_compose 0 the consistency "
                        "terms are skipped entirely")
    t.add_argument("--consistency_every", type=int, default=None,
                   help="run identity/equivariance/inverse 1 step in N (default 4). "
                        "These are ~4 of the ~6 UNet forwards per step -- the main "
                        "iteration-speed lever.")
    t.add_argument("--consistency_warmup_epochs", type=int, default=None,
                   help="ramp the consistency weights 0->1 over the first N epochs "
                        "(default 10)")
    t.add_argument("--w_compose", type=float, default=None,
                   help="equivariance weight (default 0.05, was 0.5 through job 62970486 "
                        "where it grew to 58%% of total loss)")
    t.add_argument("--ablation", default="none", choices=("none",) + ABLATIONS,
                   help="matched ablation: switch off ONE piece of the method "
                        "(object tokens, layout embedding, depth order, or target-view "
                        "labels -> source-view labels); everything else unchanged")
    t.add_argument("--w_pixel", type=float, default=None,
                   help="L1 weight on the decoded low-t x0 vs tgt_rgb (default 0: "
                        "it blurred the samples, see SLConfig.w_pixel)")
    t.add_argument("--w_percep", type=float, default=None,
                   help="VGG perceptual weight on the same (default 0, ditto)")
    t.add_argument("--min_snr_gamma", type=float, default=None,
                   help="min-SNR-gamma reweighting of the anchor loss (default 5.0, 0=off)")
    t.add_argument("--cond_dropout_p", type=float, default=None,
                   help="conditioning-dropout probability for classifier-free guidance "
                        "(default 0.1, 0=off)")
    t.add_argument("--actor_dropout_p", type=float, default=None,
                   help="METHOD: per-sample actor-stream dropout (the row's actor tokens off, "
                        "bg / camera / ControlNet image kept) so three-branch actor guidance is "
                        "in-distribution. Needs --cfg_null_image and --mask_pad_tokens or "
                        "--grounded_tokens (RECIPE=parity); inert under --ablation "
                        "no_actor_tokens. Default 0 = off. See SLConfig.actor_dropout_p")
    t.add_argument("--lr_schedule", choices=["cosine", "constant", "exponential", "cn"],
                   default=None,
                   help="default cosine. 'cn' = the ControlNet baseline's schedule "
                        "(base x max(0.995^(epoch-1), 0.1), per epoch). 'exponential' "
                        "reproduces the OLD ExponentialLR(0.95)/epoch behaviour that "
                        "decayed the LR to 3.7e-9 by epoch 200 and invalidated two runs' "
                        "plateau conclusions -- only use it to reproduce those.")
    t.add_argument("--cfg_null_image", action="store_true",
                   help="PARITY: guidance drops the ControlNet image AND the tokens, per "
                        "sample (unconditional pass = zero image + null sequence), as the "
                        "ControlNet baseline does. See SLConfig.cfg_null_image")
    t.add_argument("--w_recon", type=float, default=None,
                   help="PARITY: the baseline's known-region x0-vs-coarse-latent term "
                        "(lambda_recon, 0.03 there). Default 0 = off")
    t.add_argument("--anchor_weight_norm", action="store_true",
                   help="PARITY: renormalise the hole/known loss weights to mean 1")
    t.add_argument("--grad_probe_every", type=int, default=None,
                   help="measure each loss term's own gradient norm every N steps "
                        "(default 20, 0 = off); the pre-clip total is logged every step")
    t.add_argument("--mask_pad_tokens", action="store_true",
                   help="mask the padded (all-zero) actor slots out of the UNet and "
                        "ControlNet cross-attention, where they act as attention sinks. "
                        "See SLConfig.mask_pad_tokens")
    t.add_argument("--clip_heads_separately", action="store_true",
                   help="clip the uncertainty head (and amodal decoder) on their own, not "
                        "inside the generator's clip_grad_norm(1.0)")
    t.add_argument("--no_nll_reuse_anchor", action="store_true",
                   help="run the NLL term's own no-grad forward again (old behaviour) "
                        "instead of decoding the anchor forward's x0")
    t.add_argument("--validate_every", type=int, default=None,
                   help="run validate() (val_anchor, val_psnr_x0_lowt; logged only) every N "
                        "epochs and on the last (default 5; 1 = every epoch, the old rule)")
    t.add_argument("--no_prefetch", action="store_true",
                   help="build each batch's conditioning on the main thread (old, serial) "
                        "instead of one batch ahead on a worker thread")
    t.add_argument("--grounded_tokens", action="store_true",
                   help="GROUNDED ACTOR TOKENS: each actor's tokens are visible only to "
                        "the latent cells of its target-view box (UNet + ControlNet), "
                        "actors do not attend to each other in the composer. Needs the "
                        "consistency terms off. See SLConfig.grounded_tokens")
    t.add_argument("--actor_tok_grid", type=int, default=None,
                   help="g > 0: a g x g grid of tokens per actor (sets n_tok_actor = g*g); "
                        "with --grounded_tokens each is grounded on its cell of the box")
    t.add_argument("--no_region_subgrid", action="store_true",
                   help="ground every token of an actor on its whole box, not its cell")
    t.add_argument("--region_dilate", type=float, default=None,
                   help="grow each target-view box by this fraction of its size per side "
                        "(default 0.15)")
    t.add_argument("--max_actors", type=int, default=None,
                   help="actor slots per frame, nearest first (default 10)")
    t.add_argument("--lr_warmup_steps", type=int, default=None,
                   help="linear LR warmup steps (default 300)")
    t.add_argument("--lr_min_factor", type=float, default=None,
                   help="cosine floor as a fraction of base lr (default 0.05)")
    t.add_argument("--pixel_t_max", type=int, default=None,
                   help="timestep cap for the pixel/perceptual term (default 100). "
                        "Tighter than consistency_t_max so the decoded single-step x0 "
                        "is close enough to tgt for the perceptual gradient to mean "
                        "something.")
    t.add_argument("--sampled_eval_every", type=int, default=None,
                   help="run the REAL multi-step sampled eval every N epochs (default 5)")
    t.add_argument("--sampled_eval_images", type=int, default=None,
                   help="images in the fixed sampled-eval subset (default 16)")
    t.add_argument("--sampled_eval_steps", type=int, default=None,
                   help="sampler steps for the sampled eval (default 20)")
    t.add_argument("--sampled_eval_known_blend", type=float, default=None,
                   help="> 0: ALSO score the sampled-eval subset with known-region "
                        "blending at this strength (logged as sampled_*_kb, with the "
                        "coarse render's own PSNR). best.pt still follows the standard "
                        "score. Default 0 = off")
    t.add_argument("--sampled_eval_actor_guidance", type=float, default=None,
                   help="> 0: ALSO score the sampled-eval subset with three-branch guidance at "
                        "this actor-stream scale (same seed; logged as sampled_ag_*). best.pt "
                        "still follows the standard score; skipped with a warning where it "
                        "would be inert (no-token ablation, == --sample_guidance). Default 0 = off")
    t.add_argument("--ema_decay", type=float, default=None,
                   help="EMA decay for the trainable weights (default 0.999). "
                        "EMA weights are what validate/sample/best.pt use.")
    t.add_argument("--flip_aug_p", type=float, default=None,
                   help="horizontal-flip augmentation probability (default 0.5, 0=off). "
                        "Geometrically exact: negates yaw, mirrors actor u and "
                        "camera-space X.")
    t.add_argument("--sample_guidance", type=float, default=None,
                   help="classifier-free guidance scale for the in-training sample "
                        "grid (default 3.0)")
    t.add_argument("--sample_actor_guidance", type=float, default=None,
                   help="the actor tokens' own guidance scale for the in-training sample grid "
                        "(three-branch guidance; default None = two-branch). See "
                        "SLConfig.sample_actor_guidance")
    t.add_argument("--smoke_steps", type=int, default=0,
                   help="PRE-FLIGHT: run this many train+val batches of one epoch, "
                        "render a sample grid, then exit WITHOUT checkpointing. Use it "
                        "against the persistent data dir before paying for staging -- "
                        "jobs 62908089/62908990/63098303 each lost ~1h of rsync before "
                        "crashing on their first step.")
    t.add_argument("--amodal_dir", default=None,
                   help="AMODAL SUPERVISION (paper-plan option 3): a dataset collected "
                        "by amodal_capture.py. Its samples feed ONLY the two amodal "
                        "terms (see SLConfig); --data_dir is unchanged. Off when absent.")
    t.add_argument("--amodal_cache_dir", default=None,
                   help="coarse cache for --amodal_dir (default <amodal_dir>/_coarse_cache; "
                        "never share --data_dir's: the sample names collide)")
    t.add_argument("--amodal_cue", action="store_true",
                   help="fill pose[6] (is_occluded) with the occlusion cue for EVERY "
                        "term (default off = the 0 every earlier model saw)")
    t.add_argument("--w_amodal_enc", type=float, default=None)
    t.add_argument("--w_amodal_tgt", type=float, default=None)
    t.add_argument("--amodal_every", type=int, default=None)
    t.add_argument("--amodal_hidden_weight", type=float, default=None)
    t.add_argument("--amodal_min_psnr", type=float, default=None)
    t.add_argument("--amodal_controlnet_off", action="store_true",
                   help="run amod_tgt with ControlNet OFF (token-only routing)")
    t.add_argument("--amodal_crop", action="store_true",
                   help="occlusion-aware actor crops for EVERY term: RGB + visible mask + "
                        "nearer-occluder mask over a context window (encoder 3 -> 5 channels)")
    t.add_argument("--amodal_context", type=float, default=None,
                   help="context window = visible box x this (default 1.4)")
    t.add_argument("--amodal_view_weight", type=float, default=None,
                   help="weight of the target-view decoding inside amod_enc (default 0.5, "
                        "0 = source view only)")
    t.add_argument("--amodal_plain", action="store_true",
                   help="EXTRA-DATA CONTROL: the --amodal_dir stream with the same pairs, "
                        "steps and masked loss but ORDINARY targets (real target view, its "
                        "own conditioning and ranks) and no amod_enc -- no hidden parts")
    t.add_argument("--amodal_completer", default=None,
                   help="AMODAL FRONT-END (2026-10-21): a person completer trained by "
                        "amodal_completer.py. Each person is lifted over their WHOLE body, "
                        "the part the photo hid included (Config.amodal_completer); the "
                        "coarse cache is keyed by its hash and the checkpoint records it, "
                        "so evaluation renders the same way. Off when absent.")
    t.add_argument("--amodal_tgt_norm", choices=["mask", "frame"], default=None,
                   help="amod_tgt: average the masked error over the actor's mask "
                        "(default, every run so far) or over the whole frame (the "
                        "anchor's per-cell weight). See SLConfig.amodal_tgt_norm")
    t.add_argument("--no_grad_checkpoint", action="store_true",
                   help="disable gradient checkpointing on UNet/ControlNet. Faster "
                        "(~30%%) but more memory -- worth trying now that the "
                        "consistency terms only run 1 step in N.")

    i = sub.add_parser("infer", help="single image -> novel view + uncertainty map")
    i.add_argument("--checkpoint", required=True)
    i.add_argument("--image", required=True)
    i.add_argument("--output", default="novel_view_comp.png")
    i.add_argument("--delta_pitch", type=float, default=10.0, help="degrees, + = tilt DOWN")
    i.add_argument("--delta_yaw", type=float, default=30.0, help="degrees, + = turn right")
    i.add_argument("--delta_height", type=float, default=1.0, help="metres, + = up")
    i.add_argument("--tx", type=float, default=0.0,
                   help="metres, + = move right (source camera frame)")
    i.add_argument("--tz", type=float, default=0.0,
                   help="metres, + = move forward (source camera frame)")
    i.add_argument("--camera_height", type=float, default=None,
                   help="metres above the ground the photo was taken from (hand-held: "
                        "~1.5); rescales the predicted depth (Config.real_camera_height_m)")
    i.add_argument("--num_inference_steps", type=int, default=24)
    i.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    i.add_argument("--guidance_scale", type=float, default=1.0,
                   help="classifier-free guidance (1.0=off). Needs a checkpoint trained "
                        "with cond_dropout_p>0. Try 2-5 to sharpen conditioning adherence; "
                        "costs a 2nd forward per step. NOTE: probe_equivariance "
                        "deliberately has no such flag -- its protocol is held fixed so "
                        "its numbers stay comparable across runs.")

    pe = sub.add_parser("probe_equivariance",
                        help="falsifiable check: is the compositional conditioning compositional?")
    pe.add_argument("--checkpoint", required=True)
    pe.add_argument("--data_dir", required=True)
    pe.add_argument("--output", default="equivariance_probe.png")
    pe.add_argument("--n_samples", type=int, default=6)
    pe.add_argument("--coarse_cache_dir", default=None)
    pe.add_argument("--no_coarse_cache", action="store_true")
    pe.add_argument("--num_inference_steps", type=int, default=20)
    pe.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")

    pa = sub.add_parser("probe_amodal",
                        help="mechanism test: does the frozen actor code hold the HIDDEN "
                             "appearance? (fresh decoder vs random-encoder / no-code controls)")
    pa.add_argument("--checkpoint", required=True)
    pa.add_argument("--amodal_dir", required=True)
    pa.add_argument("--output", default="amodal_probe.json")
    pa.add_argument("--steps", type=int, default=3000)
    pa.add_argument("--batch_size", type=int, default=128)
    pa.add_argument("--lr", type=float, default=1e-3)
    pa.add_argument("--max_train_items", type=int, default=8000)
    pa.add_argument("--max_val_items", type=int, default=3000)
    pa.add_argument("--train_split", default="train", choices=["train", "val", "test"])
    pa.add_argument("--val_split", default="val", choices=["train", "val", "test"])
    pa.add_argument("--num_workers", type=int, default=2)
    pa.add_argument("--no_ema", action="store_true")
    pa.add_argument("--seed", type=int, default=0)

    ep = sub.add_parser("eval_perception",
                        help="detector-consistency (gen vs tgt) + uncertainty AUSE")
    ep.add_argument("--checkpoint", required=True)
    ep.add_argument("--data_dir", required=True)
    ep.add_argument("--n_samples", type=int, default=200)
    ep.add_argument("--coarse_cache_dir", default=None)
    ep.add_argument("--no_coarse_cache", action="store_true")
    ep.add_argument("--num_inference_steps", type=int, default=24)
    ep.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    return p.parse_args()


def stale_run_files(output_dir) -> List[str]:
    """Checkpoints of an EARLIER run in output_dir, which a fresh run must not
    share: _prune() keeps the 3 highest-numbered checkpoint_epoch*.pt in the
    directory, so a cold start beside an older 100-epoch run would delete each
    checkpoint it writes, and best.pt is overwritten by name."""
    d = Path(output_dir)
    if not d.is_dir():
        return []
    return sorted(p.name for p in [*d.glob("checkpoint_epoch*.pt"), d / "best.pt"]
                  if p.exists())


def resolve_resume(path) -> str:
    """--resume takes a checkpoint file, or a run DIRECTORY: then its newest
    checkpoint_epochNNNN.pt (never best.pt, which holds no optimizer state).
    Job 66194390 died on the literal placeholder 'checkpoint_epochNNNN.pt'
    copied from the sbatch notes, so a path that does not exist now stops
    with the checkpoints that do."""
    p = Path(path)
    if p.is_dir():
        ck = sorted(p.glob("checkpoint_epoch*.pt"))
        if not ck:
            raise SystemExit(f"--resume {path}: no checkpoint_epoch*.pt in that directory")
        log.info(f"--resume {path}: resuming from its newest checkpoint, {ck[-1].name}")
        return str(ck[-1])
    if p.is_file():
        return str(p)
    have = sorted(p.parent.glob("checkpoint_epoch*.pt")) if p.parent.is_dir() else []
    raise SystemExit(f"--resume {path}: no such file. "
                     + (f"{p.parent} holds {', '.join(c.name for c in have)} -- pass one "
                        f"of them, or the directory itself to resume from the newest."
                        if have else f"{p.parent} holds no checkpoint_epoch*.pt."))


def main():
    args = parse_args()
    cfg, slc = Config(), SLConfig()

    if args.mode == "train":
        for k in ("batch_size", "num_epochs", "lr", "save_every"):
            v = getattr(args, k)
            if v is not None:
                setattr(cfg, k, v)
        for k in ("real_frac", "heavy_every", "unet_lora_rank", "consistency_every",
                  "consistency_warmup_epochs", "w_compose", "w_pixel", "w_percep",
                  "w_identity", "w_inverse", "unet_unfrozen_lr",
                  "min_snr_gamma", "cond_dropout_p", "lr_schedule",
                  "lr_warmup_steps", "lr_min_factor", "sample_guidance",
                  "pixel_t_max", "sampled_eval_every", "sampled_eval_images",
                  "sampled_eval_steps", "sampled_eval_known_blend", "ema_decay",
                  "flip_aug_p", "w_recon", "grad_probe_every", "region_dilate",
                  "max_actors", "validate_every", "actor_dropout_p",
                  "sample_actor_guidance", "sampled_eval_actor_guidance"):
            v = getattr(args, k)
            if v is not None:
                setattr(slc, k, v)
        if args.unfreeze_up_blocks:
            slc.unet_unfreeze_up_blocks = True
        slc.cfg_null_image = bool(args.cfg_null_image)
        slc.anchor_weight_norm = bool(args.anchor_weight_norm)
        slc.mask_pad_tokens = bool(args.mask_pad_tokens)
        slc.clip_heads_separately = bool(args.clip_heads_separately)
        slc.nll_reuse_anchor = not args.no_nll_reuse_anchor
        slc.grounded_tokens = bool(args.grounded_tokens)
        slc.region_subgrid = not args.no_region_subgrid
        if args.actor_tok_grid:
            slc.actor_tok_grid = int(args.actor_tok_grid)
            slc.n_tok_actor = slc.actor_tok_grid ** 2
        if slc.grounded_tokens or slc.actor_tok_grid:
            log.info(f"Grounded tokens: {'ON' if slc.grounded_tokens else 'off'} | token grid "
                     f"{slc.actor_tok_grid or 'off'} (n_tok_actor {slc.n_tok_actor}) | "
                     f"max_actors {slc.max_actors}")
        if args.ablation != "none":
            setattr(slc, f"abl_{args.ablation}", True)
        log.info(f"Matched ablation: {ablation_of(slc)}")
        for k in ("w_amodal_enc", "w_amodal_tgt", "amodal_every",
                  "amodal_hidden_weight", "amodal_min_psnr", "amodal_context",
                  "amodal_view_weight", "amodal_tgt_norm"):
            v = getattr(args, k)
            if v is not None:
                setattr(slc, k, v)
        slc.amodal_on = bool(args.amodal_dir)
        slc.amodal_cue = bool(args.amodal_cue)
        slc.amodal_controlnet_off = bool(args.amodal_controlnet_off)
        slc.amodal_crop = bool(args.amodal_crop)
        slc.amodal_plain = bool(args.amodal_plain)
        if slc.amodal_plain and not slc.amodal_on:
            raise SystemExit("--amodal_plain is a control on the amodal stream: give --amodal_dir too")
        log.info(f"Amodal supervision: {'ON from ' + args.amodal_dir if slc.amodal_on else 'off'}"
                 f"{' (PLAIN: extra-data control, no hidden parts)' if slc.amodal_plain else ''}"
                 f" | amodal_cue: {'on' if slc.amodal_cue else 'off'}"
                 f" | amodal_crop: {'on (x%.2f context)' % slc.amodal_context if slc.amodal_crop else 'off'}"
                 f" | view weight {slc.amodal_view_weight}")
        enable_amodal_completer(cfg, args.amodal_completer)
        if not args.resume and not args.smoke_steps:
            stale = stale_run_files(args.output_dir)
            if stale:
                raise SystemExit(
                    f"REFUSING a fresh run in {args.output_dir}: it already holds "
                    f"{', '.join(stale)} from an earlier run. _prune keeps the 3 "
                    f"highest-numbered checkpoints in the directory, so the old "
                    f"run's would survive and every checkpoint this run writes "
                    f"would be deleted (and best.pt overwritten by name). Move the "
                    f"old run aside, use a new --output_dir (sbatch: RUN_TAG), or "
                    f"pass --resume to continue it.")
        if args.resume:
            args.resume = resolve_resume(args.resume)   # a run dir -> its newest checkpoint
            # Rebuild the trainer's LoRA at the RESUMED checkpoint's rank,
            # not SLConfig's default -- otherwise load_checkpoint's
            # set_peft_model_state_dict hits the exact shape-mismatch crash
            # job 62954349 saw. Peek only (no model built yet).
            _rck = torch.load(args.resume, map_location="cpu")
            _r = (_rck.get("slc", {}).get("unet_lora_rank")
                  or _rck.get("cfg", {}).get("unet_lora_rank"))
            if _r is not None and int(_r) != slc.unet_lora_rank:
                log.info(f"Resume: overriding unet_lora_rank "
                         f"{slc.unet_lora_rank} -> {int(_r)} (from {args.resume})")
                slc.unet_lora_rank = int(_r)
            del _rck
        tr = CompositionalTrainer(
            cfg, slc, args.data_dir, args.output_dir,
            pretrained_model=args.pretrained_model, real_dir=args.real_dir,
            coarse_cache_dir=args.coarse_cache_dir,
            use_coarse_cache=not args.no_coarse_cache,
            mixed_precision=args.mixed_precision, compile_model=not args.no_compile,
            grad_checkpoint=not args.no_grad_checkpoint,
            smoke_steps=args.smoke_steps,
            amodal_dir=args.amodal_dir, amodal_cache_dir=args.amodal_cache_dir,
            prefetch=not args.no_prefetch)
        se = tr.load_checkpoint(args.resume) if args.resume else 1
        tr.lr_origin_epoch = args.lr_origin_epoch
        tr.train(start_epoch=se)

    elif args.mode == "infer":
        infer_single_image(args.checkpoint, args.image, args.output,
                           num_inference_steps=args.num_inference_steps,
                           mixed_precision=args.mixed_precision,
                           guidance_scale=args.guidance_scale,
                           move=CameraMove(pitch_down_deg=args.delta_pitch,
                                           yaw_right_deg=args.delta_yaw,
                                           tx=args.tx, ty=-args.delta_height,
                                           tz=args.tz, move_type="user"),
                           camera_height=args.camera_height)

    elif args.mode == "probe_equivariance":
        probe_equivariance(args.checkpoint, args.data_dir, args.output,
                           args.n_samples, args.coarse_cache_dir,
                           not args.no_coarse_cache, args.num_inference_steps,
                           args.mixed_precision)

    elif args.mode == "probe_amodal":
        probe_amodal(args.checkpoint, args.amodal_dir, args.output, steps=args.steps,
                     batch_size=args.batch_size, lr=args.lr,
                     max_train_items=args.max_train_items, max_val_items=args.max_val_items,
                     train_split=args.train_split, val_split=args.val_split,
                     num_workers=args.num_workers, use_ema=not args.no_ema, seed=args.seed)

    elif args.mode == "eval_perception":
        eval_perception(args.checkpoint, args.data_dir, args.n_samples,
                        args.coarse_cache_dir, not args.no_coarse_cache,
                        args.num_inference_steps, args.mixed_precision)


if __name__ == "__main__":
    main()
