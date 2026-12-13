"""
Pipeline 2, compositional backend ("SceneLift-C")
=================================================
A refiner on frozen Stable Diffusion 1.5, sibling to pipeline2_controlnet.py.
Same upstream (CARLADataset, the scene lift and CoarseRenderer through
CoarseBatchBuilder, the on-disk coarse-render and VAE-latent caches, the UNet
LoRA / up-block adapter) and the same ControlNet branch on the coarse render.
What it adds is an OBJECT stream:

  * AmodalAssetEncoder: each person / vehicle of the source photo is encoded
    once, from its own crop and pose, into a small grid of tokens.
  * SceneComposer: the cross-attention sequence is [background | camera move |
    actor tokens], each actor tagged with where the move puts it in the target
    view and with its depth order there.
  * Grounded tokens (SLConfig.grounded_tokens): an actor's tokens are visible
    only to the latent cells of its target-view box, in the UNet and the
    ControlNet (ActorRegion / GroundedAttnProcessor).
  * UncertaintyHead: a per-pixel log-variance, trained by a beta-NLL.

Training is the paired epsilon loss plus ControlNet's known-region term
(SLConfig.w_recon). RECIPE=parity in pipeline2_compositional.sbatch is the
recipe every reported number uses.

Removed 2026-11-14, none of it part of that recipe (the code as it was is in
_archive/2026-11-14/code_before_cleanup): the identity / inverse / composition
consistency terms, the unpaired real-photo stream and its discriminator, the
pixel and perceptual terms, the token-route amodal supervision (AmodalDecoder,
--amodal_dir, probe_amodal: job 66229640, about -1.5 dB), probe_equivariance
and eval_perception.

Usage:
  python pipeline2_compositional.py train --data_dir ./carla_data --output_dir ./checkpoints_comp
  python pipeline2_compositional.py train ... --resume ./checkpoints_comp    # its newest checkpoint
  python pipeline2_compositional.py infer --checkpoint ./checkpoints_comp/best.pt --image street.jpg
Evaluation lives in pipeline2_provenance.py.

Author: Vishnu
"""

import os
import json
import math
import time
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
from torch.utils.data import DataLoader

from diffusers import ControlNetModel, UniPCMultistepScheduler
from accelerate import Accelerator
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from pipeline2_carla_v2 import (
    Config,
    apply_saved_frontend,
    enable_amodal_completer,
    check_resume_frontend,
    # 2026-11-11: --geometry estimated, the retrain on the estimators' maps.
    add_geometry_args,
    enable_estimated_geometry,
    add_renderer_args,
    enable_proxy_carve,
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

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCENE_SCALE_M = 20.0                       # rough normaliser for 3D positions
CROP_RES = 64                             # actor crop side fed to the asset encoder
VAL_X0_T_MAX = 100                        # validate(): a one-step x0 means something only at low noise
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
    # 0 (2026-11-16) = no transformer: each token is passed through as its
    # encoder made it. With no grounding and no depth rank, that is Neural
    # Assets' token design (appearance + target pose per object, no ordering,
    # no interaction): the SPRINT 4 baseline. CLI: --composer_depth.
    composer_depth:  int = 3
    composer_heads:  int = 8

    # Loss weights
    w_anchor:   float = 1.0      # paired CARLA diffusion loss (epsilon-MSE)
    w_nll:      float = 0.05     # uncertainty beta-NLL (CARLA only, gated)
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
    heavy_every:    int = 4      # run the uncertainty NLL term 1 step in N
    hole_pixel_weight: float = 0.3   # mirror Config's; anchor loss reuse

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
    # heavy_every so every term is probed.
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
    # torch.compile is skipped (custom processor).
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

    # WHOLE-ACTOR CROPS (2026-11-14): what the asset encoder is shown.
    #   "box"    every run before: the RGB of the actor's VISIBLE box, stretched
    #            to CROP_RES. For a person whose legs a car hides, that crop
    #            holds the car where the legs should be, and its cells no longer
    #            line up with the cells of the WHOLE-body box the tokens are
    #            grounded on (target_box's hidden_xy).
    #   "whole"  the actor alone over its whole box: the photo where it is
    #            visible, the completer's texture where it is hidden (people,
    #            Config.amodal_completer), nothing else -- plus its mask as a
    #            4th channel, and pose[6] = the share of it that was completed.
    #            With a token grid, each token then describes the part of the
    #            body that its cell of the target box covers, seen or hidden:
    #            the hidden appearance reaches the image through the grounded
    #            tokens, also where the coarse render's depth test lost it (on
    #            val only 29% of the hidden pixels a move uncovers show the
    #            completion; README 7.2).
    # Changes the encoder's first conv (3 -> 4 channels): saved in ck["slc"],
    # a resume may not change it.
    actor_crop: str = "box"

    # ACTOR-FOCUSED TRAINING (2026-11-14, method only: both use the actors'
    # target-view boxes, which a model without actors does not have).
    #   actor_loss_weight  w > 0: the epsilon loss on the latent cells an actor's
    #       target box touches is weighted (1 + w) times a background cell's,
    #       before the weights are renormalised to mean 1. People and vehicles
    #       are a few percent of a street frame, so an unweighted mean barely
    #       sees them; the per-actor rows are what the method is judged on.
    #   actor_blank_p  with this probability per training row, ONE of its actors
    #       has its target box turned into a hole in the ControlNet image
    #       (coarse RGB 0, hole 1, labels = the actor's class). The coarse render
    #       already shows every visible actor, so the model had no reason to
    #       read the tokens (the 2026-10-15 probe: "barely used"); here the
    #       actor can ONLY come from its tokens, as a hidden part does that the
    #       render's depth test lost. The loss keeps the ORIGINAL hole map, so
    #       the blanked cells count as known ones. Never at validation or
    #       inference. Inert under abl_no_actor_tokens.
    # Both change the training distribution: saved in ck["slc"], a resume may
    # not change them. 0 = off, every run before.
    actor_loss_weight: float = 0.0
    actor_blank_p: float = 0.0
    # 29 Nov 2026 (warpback.py, plan PUSH h): REAL photos' warp-back rows.
    #   warpback_dir  warpback.py prepare's folder: each sample is a real photo's
    #       own render with the pixels a drawn camera cannot see blanked as holes,
    #       the photo itself as the target.
    #   warpback_frac  the share of training steps that take a warp-back batch
    #       instead of a CARLA one (the epoch length stays the CARLA loader's).
    #       Their loss counts every valid cell once, holes included (CARLA's
    #       hole_pixel_weight is not applied), with no recon term, no flip and no
    #       NLL step. A resume may not change warpback_frac. "" / 0 = CARLA only.
    warpback_dir: str = ""
    warpback_frac: float = 0.0
    # OBJECT ADAPTER (9 Dec 2026, plan PUSH l). adapter_base = a trained ControlNet
    # BASELINE checkpoint (pipeline2_controlnet.py's; a file -- the sbatch turns a
    # folder into its latest epoch). Set, the model is that baseline, FROZEN
    # (ControlNet, UNet LoRA + up_blocks, its camera tokens, all with their EMA
    # weights), plus the object stream through a second, box-grounded
    # cross-attention in every cross-attention layer whose output is added through
    # a per-channel gate that starts at zero (GatedActorAttnProcessor). At step 0
    # the model IS the baseline; its unconditional branch stays the baseline's;
    # outside the actor boxes the cross-attention stays the baseline's. Trains the
    # composer, the adapter's maps and gates (at adapter_gate_lr_mult x the lr).
    # Needs grounded_tokens. A resume may not change it. "" = off, every run before.
    adapter_base: str = ""
    adapter_gate_lr_mult: float = 10.0
    # The person layers (amodal_layers) and the who-hides-whom head
    # (w_visibility) were here from 14 to 16 Nov 2026. They lost their
    # declared readings (SPRINT 3's R1: +0.01 dB on people, and the head's
    # masks were half as good as the render's own instance map) and were
    # deleted. Commit ab579f5 has them; a checkpoint trained with either
    # is refused by refuse_pruned (below).


# ─────────────────────────────────────────────────────────────────────────────
#  GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def syn_move(d: Tuple[float, float, float]) -> CameraMove:
    """A synthetic (pitch_down_deg, yaw_right_deg, lift_m) rotate-and-lift
    triple as a CameraMove.
    Encode with .encode(cfg); the renderer and extract_actor_assets take the
    CameraMove itself. (The old encode_/decode_delta_deg pair duplicated the
    5-value encoding, and decoded it with asin.)"""
    return CameraMove.from_pitch_yaw_height(d[0], d[1], d[2], move_type="synthetic")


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


ACTOR_CROPS = ("box", "whole")


def crop_channels(slc) -> int:
    """Actor-crop channels: 3 (RGB of the visible box) or 4 (the actor alone
    and its mask) under SLConfig.actor_crop = "whole"."""
    return 4 if getattr(slc, "actor_crop", "box") == "whole" else 3


def whole_crop(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """(4, CROP_RES, CROP_RES) float32 for SLConfig.actor_crop = "whole": the
    patch `rgb` ((h, w, 3) uint8) in [-1, 1] with everything outside `alpha`
    ((h, w), the actor's mask) at 0, and the mask itself as the 4th channel."""
    a = cv2.resize(np.asarray(alpha, np.float32), (CROP_RES, CROP_RES),
                   interpolation=cv2.INTER_LINEAR)
    c = cv2.resize(rgb, (CROP_RES, CROP_RES),
                   interpolation=cv2.INTER_LINEAR).astype(np.float32) / 127.5 - 1.0
    return np.concatenate([(c * a[..., None]).transpose(2, 0, 1), a[None]], 0).astype(np.float32)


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
               RGB of the visible box, or whole_crop() under actor_crop "whole"
      class_id (A,) int64                 (0 person, 1 vehicle, 2 = pad)
      pose     (A, POSE_DIM) float32
      tgt_uv   (A, 2) float32             projected target-view pixel, /W,/H
      tgt_iz   (A, 1) float32             1 / target-view depth (0..~0.3)
      rank     (A,) int64                 depth-rank in target view (0 = nearest)
      inst_id  (A,) int64                 the actor's id in instance_np (-1 = pad):
                                          joins a slot to its instance; not a model input
      n_actors int

    pose[6] (is_occluded) is 0, or under actor_crop "whole" the share of the
    actor's whole mask that the completer drew.
    """
    whole = getattr(slc, "actor_crop", "box") == "whole"
    n_ch = crop_channels(slc)
    H, W = cfg.image_h, cfg.image_w
    R, t = move.rotation(), move.translation()

    # The amodal front-end (Config.amodal_completer): a partly hidden person's
    # completed pixels, so tgt_box -- and with it a grounded token's region --
    # covers the whole body the coarse render now draws, not only the part the
    # photo showed. Same masks and depths as PersonModule, so the same
    # completion the renderer used.
    hidden_of, whole_of = {}, {}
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
                    whole_of[i] = a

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
            occ = 0.0
            if whole:
                # The actor alone, over the box its tokens are grounded on: a
                # completed person's whole body (the completer's texture and
                # mask span exactly the pixels target_box projects), else the
                # visible box with everything that is not the actor masked out.
                a = whole_of.get(int(iid)) if cls_id == 0 else None
                if a is not None:
                    crop = whole_crop(a["texture"], a["alpha"])
                    occ = float(a["hidden"].sum()) / max(int(np.asarray(a["alpha"]).sum()), 1)
                else:
                    crop = whole_crop(crop, m[y0:y1, x0:x1])
            else:
                crop = cv2.resize(crop, (CROP_RES, CROP_RES)).astype(np.float32)
                crop = (crop / 127.5 - 1.0).transpose(2, 0, 1)      # [-1,1]
            cand.append(dict(
                area=area, zc=zc, cls=cls_id, crop=crop,
                pose_raw=(X, Y, zc, x1 - x0, y1 - y0),
                tgt=(tu, tv, tz), box=box, iid=int(iid), occ=occ,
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
# one of them. inst_id is not a model input.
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

    Amodality comes from its INPUT: under SLConfig.actor_crop = "whole" the
    crop is the whole actor, the completer's texture where the photo hid it.
    (Forcing it by a loss on a code that only saw the visible box failed: job
    66229640.)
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
# The ControlNet baseline's camera tokens (pipeline2_controlnet.DeltaEncoder's
# default n_tokens): under SLConfig.adapter_base they lead the UNet's sequence.
ADAPTER_N_PRE = 4


def adapter_on(slc) -> bool:
    """SLConfig.adapter_base set: the object adapter on a frozen baseline."""
    return bool(getattr(slc, "adapter_base", "") or "")


def n_prefix(slc) -> int:
    """Keys before the first actor token in the UNet's cross-attention sequence:
    the composer's bg + camera tokens, or the baseline's camera tokens under
    adapter_base (the composer's own bg / camera tokens then stay inside it)."""
    return ADAPTER_N_PRE if adapter_on(slc) else slc.n_tok_bg + slc.n_tok_delta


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

    def __init__(self, cross_attention_dim: int, slc: SLConfig):
        super().__init__()
        C = cross_attention_dim
        self.slc = slc
        self.C = C

        # background token: tiny CNN over the 12-ch conditioning image
        self.bg_cnn = nn.Sequential(
            nn.Conv2d(CONDITIONING_CHANNELS, 64, 4, 2, 1), nn.SiLU(),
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
        # composer_depth 0: no transformer at all (nn.TransformerEncoder cannot
        # be built empty: its forward reads layers[0]).
        self.transformer = (nn.TransformerEncoder(enc_layer, slc.composer_depth)
                            if slc.composer_depth > 0 else None)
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
        # SLConfig.adapter_base: the baseline's camera-token encoder, FROZEN (its
        # weights come from the baseline checkpoint). Registered last, so every
        # earlier parameter keeps its place in the EMA / init_from order.
        self.base_delta = None
        if adapter_on(slc):
            from pipeline2_controlnet import DeltaEncoder
            self.base_delta = DeltaEncoder(C, n_tokens=ADAPTER_N_PRE)
            self.base_delta.requires_grad_(False)

    @property
    def seq_len(self) -> int:
        s = self.slc
        return n_prefix(s) + s.n_tok_actor * s.max_actors

    def null_sequence(self, batch: int, device=None) -> torch.Tensor:
        """The learned unconditional sequence, for CFG (training-time
        conditioning dropout and the uncond branch at sampling time).
        Under adapter_base: the baseline's own null camera tokens, then zero
        actor tokens (the adapter adds exactly nothing for those), so the
        unconditional branch is the baseline's."""
        if self.base_delta is not None:
            ne = self.base_delta.null_embed
            if device is not None:
                ne = ne.to(device)
            a = ne.new_zeros(batch, self.seq_len - ADAPTER_N_PRE, self.C)
            return torch.cat([ne.expand(batch, -1, -1), a], 1)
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

        if self.transformer is None:
            pass                                    # composer_depth 0: tokens as encoded
        elif self.grounded:
            seq = self.transformer(seq, mask=self.block_mask, src_key_padding_mask=key_pad)
        else:
            seq = self.transformer(seq, src_key_padding_mask=key_pad)
        seq = seq * valid.unsqueeze(-1)                               # zero pad rows
        if self.base_delta is not None:
            # adapter_base: the UNet sees [baseline camera tokens | actor tokens];
            # the composer's own bg / camera tokens only informed the actors.
            n_pre = s.n_tok_bg + s.n_tok_delta
            cam = self.base_delta(delta_v.float())
            seq = torch.cat([cam.to(seq.dtype), seq[:, n_pre:]], 1)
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


def actor_cell_map(assets: dict, lat_hw: Tuple[int, int]) -> torch.Tensor:
    """(B, 1, h, w) float on the CPU: 1 on the latent cells that a valid actor's
    target-view box touches (ActorRegion's rule: open rectangles overlap, so a
    box smaller than a cell still owns the cell it sits in), 0 elsewhere."""
    box = assets["tgt_box"].detach().float().cpu()                     # (B, A, 4)
    B, A = box.shape[:2]
    h, w = int(lat_hw[0]), int(lat_hw[1])
    valid = torch.arange(A)[None, :] < assets["n_actors"].detach().cpu()[:, None]
    xs, ys = torch.arange(w, dtype=box.dtype), torch.arange(h, dtype=box.dtype)
    in_x = (box[..., 2:3] * w > xs) & (box[..., 0:1] * w < xs + 1)     # (B, A, w)
    in_y = (box[..., 3:4] * h > ys) & (box[..., 1:2] * h < ys + 1)     # (B, A, h)
    cell = in_y[..., :, None] & in_x[..., None, :] & valid[:, :, None, None]
    return cell.any(1, keepdim=True).float()


def blank_actor_regions(cond: torch.Tensor, assets: dict, p: float,
                        rng: Optional[random.Random] = None) -> Tuple[torch.Tensor, int]:
    """SLConfig.actor_blank_p. With probability p per row, ONE of the row's
    actors (uniform over those whose target box holds a pixel of the frame) has
    that box turned into a hole in the conditioning image `cond` ((B, 12, H,
    W): coarse RGB, hole, 8 one-hot labels): RGB 0, hole 1, labels = the
    actor's class. Returns (a new tensor -- `cond` itself when nothing was
    blanked -- and how many rows were)."""
    rng = rng or random
    if p <= 0:
        return cond, 0
    B, _c, H, W = cond.shape
    box = assets["tgt_box"].detach().float().cpu()
    n = assets["n_actors"].detach().cpu()
    cls = assets["class_id"].detach().cpu()
    out, done = cond, 0
    for b in range(B):
        if rng.random() >= p:
            continue
        cand = []
        for a in range(int(n[b])):
            x0, y0, x1, y1 = (float(v) for v in box[b, a])
            px0, py0 = max(0, int(math.floor(x0 * W))), max(0, int(math.floor(y0 * H)))
            px1, py1 = min(W, int(math.ceil(x1 * W))), min(H, int(math.ceil(y1 * H)))
            if px1 > px0 and py1 > py0 and int(cls[b, a]) in (0, 1):
                cand.append((px0, py0, px1, py1, int(cls[b, a])))
        if not cand:
            continue
        px0, py0, px1, py1, c = cand[rng.randrange(len(cand))]
        if out is cond:
            out = cond.clone()
        out[b, 0:3, py0:py1, px0:px1] = 0.0
        out[b, 3, py0:py1, px0:px1] = 1.0
        out[b, 4:, py0:py1, px0:px1] = 0.0               # the labels
        out[b, 4 + c + 1, py0:py1, px0:px1] = 1.0      # class_id 0 / 1 -> simple label 1 / 2
        done += 1
    return out, done


# ─────────────────────────────────────────────────────────────────────────────
#  CHECKPOINTS FROM DELETED SWITCHES, AND INIT_FROM
# ─────────────────────────────────────────────────────────────────────────────
PRUNED_SLC = {   # SLConfig field -> what it was and where the code still is
    "amodal_layers": "the person layers (deleted 16 Nov 2026; commit ab579f5)",
    "w_visibility": "the who-hides-whom head (deleted 16 Nov 2026; commit ab579f5)",
}


def refuse_pruned(ck_slc: dict, source: str = "checkpoint") -> None:
    """A checkpoint trained with a switch that has since been deleted cannot
    be rebuilt by this code (its ControlNet image or its heads differ), so it
    is refused with the commit that still has the switch, before any weights
    are touched."""
    used = [f"{k} ({why})" for k, why in PRUNED_SLC.items() if (ck_slc or {}).get(k)]
    if used:
        raise SystemExit(f"{source} was trained with {'; '.join(used)}. This code no longer "
                         f"builds that model: check out the named commit to use it.")


def adapt_tensor(name: str, src: torch.Tensor, dst_shape) -> Optional[torch.Tensor]:
    """A checkpoint tensor fitted to a model whose shape grew (init_from): the
    same shape as is; a conv/linear with MORE input channels gets the old ones
    and zeros for the new (actor_crop "whole"'s mask channel): the model starts
    out computing exactly what the checkpoint did; an actor token grid's
    cell_embed is resampled (2 x 2 -> 4 x 4). None = no rule."""
    dst_shape = tuple(dst_shape)
    if tuple(src.shape) == dst_shape:
        return src
    if src.dim() == len(dst_shape) and src.dim() >= 2 and src.shape[0] == dst_shape[0] \
            and tuple(src.shape[2:]) == dst_shape[2:] and src.shape[1] < dst_shape[1]:
        out = torch.zeros(dst_shape, dtype=src.dtype)
        out[:, :src.shape[1]] = src
        return out
    if name.endswith("cell_embed") and src.dim() == 2 and src.shape[1] == dst_shape[1]:
        g0, g1 = int(round(math.sqrt(src.shape[0]))), int(round(math.sqrt(dst_shape[0])))
        if g0 * g0 == src.shape[0] and g1 * g1 == dst_shape[0]:
            x = src.float().t().reshape(1, -1, g0, g0)
            x = F.interpolate(x, size=(g1, g1), mode="bilinear", align_corners=False)
            return x.reshape(-1, g1 * g1).t().to(src.dtype)
    return None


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
        return ActorRegion(None, valid, n_prefix(slc), slc.n_tok_actor,
                           lat_hw, pad_only=True)
    if "tgt_box" not in assets:
        raise KeyError("grounded_tokens needs assets['tgt_box'] (extract_actor_assets "
                       "provides it; a caller packed the assets without it)")
    A = assets["tgt_box"].shape[1]
    valid = torch.arange(A)[None, :] < n.cpu()[:, None]
    return ActorRegion(assets["tgt_box"].cpu(), valid, n_prefix(slc),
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
#  OBJECT ADAPTER ON A FROZEN BASELINE (SLConfig.adapter_base, 9 Dec 2026)
# ─────────────────────────────────────────────────────────────────────────────
def effective_linear_weight(lin) -> torch.Tensor:
    """The (out, in) fp32 weight a bias-free Linear applies, its LoRA delta
    included when PEFT wraps it (lora.Linear: base_layer + B @ A * scaling)."""
    base = getattr(lin, "base_layer", lin)
    if getattr(base, "bias", None) is not None:
        raise ValueError("effective_linear_weight: the projection has a bias")
    w = base.weight.detach().float().clone()
    if hasattr(lin, "get_delta_weight") and not getattr(lin, "merged", False):
        for name in (getattr(lin, "active_adapters", None) or []):
            if name in getattr(lin, "lora_A", {}):
                w += lin.get_delta_weight(name).detach().float().to(w.device)
    return w


class GatedActorAttnProcessor(nn.Module):
    """Cross-attention of a FROZEN layer plus a gated, box-grounded actor term:

        out = Attn(q, K(c), V(c)) + g * Attn_box(q, [0 | K_a(a)], [0 | V_a(a)])

    c = the first n_pre keys of the sequence (the baseline's camera tokens),
    a = the actor tokens after them. The actor term is a second softmax over the
    actor keys a latent cell may see (ActorRegion's mask) plus one zero key every
    cell sees, whose value is zero: a cell outside every box -- or one that
    prefers nothing -- gets exactly 0, never a NaN. K_a / V_a start as copies of
    the layer's own (LoRA included) projections; the gate g, one number per
    channel, starts at ZERO, so the layer starts out as the baseline's exactly
    (the base term is AttnProcessor2_0's arithmetic, step for step).

    Zero actor tokens (the unconditional branch, padded slots) give V_a = 0, so
    the actor term is 0 whatever the gate: that branch is the baseline's for
    good. Self-attention, and a call without a region or without actor keys, go
    to AttnProcessor2_0 on the camera keys alone."""

    def __init__(self, attn, n_pre: int):
        super().__init__()
        from diffusers.models.attention_processor import AttnProcessor2_0
        wk, wv = effective_linear_weight(attn.to_k), effective_linear_weight(attn.to_v)
        inner, cross = wk.shape
        self.n_pre = int(n_pre)
        self.to_k_a = nn.Linear(cross, inner, bias=False, device=wk.device)
        self.to_v_a = nn.Linear(cross, inner, bias=False, device=wk.device)
        with torch.no_grad():
            self.to_k_a.weight.copy_(wk)
            self.to_v_a.weight.copy_(wv)
        self.gate = nn.Parameter(torch.zeros(inner, device=wk.device))
        self._base = AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, region: Optional[ActorRegion] = None,
                 **kwargs):
        if encoder_hidden_states is None:                 # self-attention
            return self._base(attn, hidden_states, None, attention_mask, temb)
        ctx = encoder_hidden_states[:, :self.n_pre]
        act = encoder_hidden_states[:, self.n_pre:]
        if region is None or act.shape[1] == 0:
            return self._base(attn, hidden_states, ctx, attention_mask, temb)
        if attention_mask is not None:
            raise ValueError("GatedActorAttnProcessor: a region and an attention_mask "
                             "together are not supported")
        if encoder_hidden_states.shape[1] != region.n_keys or region.n_pre != self.n_pre:
            raise ValueError(f"region expects {region.n_keys} keys after {region.n_pre}, the "
                             f"sequence has {encoder_hidden_states.shape[1]} after {self.n_pre}")
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        batch_size, q_len, _ = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        if attn.norm_cross:
            ctx = attn.norm_encoder_hidden_states(ctx)
            act = attn.norm_encoder_hidden_states(act)
        key = attn.to_k(ctx)
        value = attn.to_v(ctx)
        head_dim = key.shape[-1] // attn.heads

        def heads(x):
            return x.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        query, key, value = heads(query), heads(key), heads(value)
        if getattr(attn, "norm_q", None) is not None:
            query = attn.norm_q(query)
        if getattr(attn, "norm_k", None) is not None:
            key = attn.norm_k(key)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=None,
                                             dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        out = out.to(query.dtype)
        # the actor term: one zero key/value first (always visible), then the actors
        ka = heads(self.to_k_a(act)).to(query.dtype)
        va = heads(self.to_v_a(act)).to(query.dtype)
        if getattr(attn, "norm_k", None) is not None:
            ka = attn.norm_k(ka)
        zero = ka.new_zeros(batch_size, attn.heads, 1, head_dim)
        ka, va = torch.cat([zero, ka], 2), torch.cat([zero, va], 2)
        m = region.expand(batch_size).mask(q_len, hidden_states.device)[..., region.n_pre:]
        m = torch.cat([m.new_ones(m.shape[:-1] + (1,)), m], -1)
        out_a = F.scaled_dot_product_attention(query, ka, va, attn_mask=m,
                                               dropout_p=0.0, is_causal=False)
        out_a = out_a.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        out = out + self.gate.to(out.dtype) * out_a.to(out.dtype)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def install_actor_adapter(*modules, n_pre: int = ADAPTER_N_PRE) -> int:
    """GatedActorAttnProcessor on every CROSS-attention layer of each module
    (UNet, ControlNet), GroundedAttnProcessor (which hands self-attention to
    AttnProcessor2_0 unchanged) on the rest, so the `region` kwarg is accepted
    everywhere. Install AFTER the baseline's weights are in: K_a / V_a copy the
    layer's projections as they are then. Returns the cross-attention count."""
    from diffusers.models.attention_processor import Attention
    n = 0
    for m in modules:
        atts = [mod for _n, mod in m.named_modules() if isinstance(mod, Attention)]
        for mod in atts:
            if getattr(mod, "is_cross_attention", False):
                mod.set_processor(GatedActorAttnProcessor(mod, n_pre))
                n += 1
            else:
                mod.set_processor(GroundedAttnProcessor())
    return n


def freeze_for_adapter(*modules) -> int:
    """Only the adapter's own parameters (".processor." in the name) train;
    everything else in these modules is frozen. Returns the trainable count."""
    n = 0
    for m in modules:
        for name, p in m.named_parameters():
            keep = ".processor." in name
            p.requires_grad_(keep)
            n += p.numel() if keep else 0
    return n


def adapter_state(module) -> dict:
    """The adapter's tensors in a module (UNet: PEFT's state dict leaves them out)."""
    return {k: v for k, v in module.state_dict().items() if ".processor." in k}


def load_adapter_base(path: str, controlnet, unet, slc, cfg=None) -> dict:
    """Load a ControlNet BASELINE checkpoint (pipeline2_controlnet.py's format)
    into `controlnet` and `unet` (LoRA + unfrozen up_blocks), with its EMA
    shadow over the raw weights, as the baseline is scored. Call BEFORE
    install_actor_adapter, with the UNet's LoRA / up_blocks still trainable (the
    shadow is keyed by the baseline trainer's trainable names). Refuses a
    checkpoint of another front-end, LoRA rank or up_blocks setting, or one
    whose shadow does not cover every trainable weight. Returns the camera-token
    encoder's state dict (EMA applied) and what was loaded."""
    from pipeline2_controlnet import DeltaEncoder
    ck = torch.load(path, map_location="cpu", mmap=True)
    if not all(k in ck for k in ("controlnet", "delta_encoder", "unet_lora")):
        raise SystemExit(f"--adapter_base {path}: not a ControlNet-baseline checkpoint "
                         f"(needs controlnet, delta_encoder and unet_lora)")
    saved_cfg = ck.get("config") or ck.get("cfg")
    if cfg is not None:
        check_resume_frontend(cfg, saved_cfg, path)
    was = (saved_cfg or {}).get("unet_lora_rank")
    if was is not None and int(was) != int(slc.unet_lora_rank):
        raise SystemExit(f"--adapter_base {path}: LoRA rank {was}, this run {slc.unet_lora_rank}")
    has_up = bool(ck.get("unet_unfrozen"))
    if has_up != bool(slc.unet_unfreeze_up_blocks):
        raise SystemExit(f"--adapter_base {path}: unfrozen up_blocks {has_up}, this run "
                         f"{bool(slc.unet_unfreeze_up_blocks)}")
    cad = unet.config.cross_attention_dim
    de = DeltaEncoder(cad, n_tokens=ADAPTER_N_PRE)
    check_delta_dim(ck["delta_encoder"], path, "net.0.weight")
    if tuple(ck["delta_encoder"].get("null_embed", torch.zeros(0)).shape) != (1, ADAPTER_N_PRE, cad):
        raise SystemExit(f"--adapter_base {path}: needs {ADAPTER_N_PRE} camera tokens and a "
                         f"trained null_embed (classifier-free guidance)")
    de.load_state_dict(ck["delta_encoder"])
    controlnet.load_state_dict(ck["controlnet"])
    set_peft_model_state_dict(unet, ck["unet_lora"])
    if has_up:
        res = unet.load_state_dict(ck["unet_unfrozen"], strict=False)
        if res.unexpected_keys:
            raise SystemExit(f"--adapter_base {path}: unexpected unet_unfrozen keys "
                             f"{res.unexpected_keys[:3]}")
    shadow = ck.get("ema") or {}
    named = ([("controlnet." + n, p) for n, p in controlnet.named_parameters()]
             + [("delta_encoder." + n, p) for n, p in de.named_parameters()]
             + [("unet." + n, p) for n, p in unet.named_parameters() if p.requires_grad])
    if shadow:
        miss = [n for n, _ in named if n not in shadow]
        bad = [n for n, p in named if n in shadow and tuple(shadow[n].shape) != tuple(p.shape)]
        if miss or bad or len(shadow) != len(named):
            raise SystemExit(f"--adapter_base {path}: its EMA shadow ({len(shadow)}) does not "
                             f"match the baseline's {len(named)} trainable weights "
                             f"(missing {miss[:3]}, shape {bad[:3]})")
        with torch.no_grad():
            for n, p in named:
                p.data.copy_(shadow[n].to(p.device, p.dtype))
    info = {"path": str(path), "epoch": ck.get("epoch"),
            "weights": f"EMA shadow ({len(named)} tensors)" if shadow else "raw (no EMA)"}
    log.info(f"Object adapter: baseline {path} (epoch {info['epoch']}), {info['weights']}")
    return {"delta_encoder": de.state_dict(), "info": info}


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

    @torch.no_grad()
    def reset(self):
        """Shadow := the current weights (after init_from loaded them)."""
        self.shadow = [p.detach().clone().float() for p in self.params]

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
                 coarse_cache_dir: Optional[str] = None,
                 use_coarse_cache: bool = True,
                 mixed_precision: str = "no", compile_model: bool = True,
                 grad_checkpoint: bool = True, smoke_steps: int = 0,
                 prefetch: bool = True):
        self.cfg, self.slc = cfg, slc
        # Build the NEXT batch's conditioning (coarse-cache read, 12-channel
        # one-hot, actor assets: ~20 ms a sample, measured) on a worker thread
        # while the GPU runs this step -- the ControlNet baseline's
        # _built_batches. It used to run serially on the main thread with the
        # GPU idle (~4 min an epoch at batch 8). --no_prefetch restores that.
        self._prefetch_pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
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
        # SLConfig.adapter_base: the baseline's weights in (EMA), then the
        # adapter on top (it copies those projections), then all else frozen.
        self.adapter = adapter_on(slc)
        self._adapter_base = None
        if self.adapter:
            if not getattr(slc, "grounded_tokens", False):
                raise SystemExit("--adapter_base needs --grounded_tokens (the adapter's "
                                 "actor keys are seen only inside their boxes)")
            self._adapter_base = load_adapter_base(slc.adapter_base, self.controlnet,
                                                   self.unet, slc, cfg)
            n_x = install_actor_adapter(self.unet, self.controlnet, n_pre=ADAPTER_N_PRE)
            n_tr_a = freeze_for_adapter(self.unet, self.controlnet)
            log.info(f"Object adapter: gated box-grounded actor attention on {n_x} "
                     f"cross-attention layers ({n_tr_a / 1e6:.1f}M weights, gates at "
                     f"{slc.adapter_gate_lr_mult:g}x the lr); the baseline is frozen")
        unfrozen_set = set(self.unet_unfrozen_names)
        self.unet_lora_params = [p for n, p in self.unet.named_parameters()
                                 if p.requires_grad and n not in unfrozen_set]
        self.unet_unfrozen_params = [p for n, p in self.unet.named_parameters()
                                     if n in unfrozen_set and p.requires_grad]
        if self.adapter:
            pass                    # install_actor_adapter put the processors in
        elif getattr(slc, "grounded_tokens", False):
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
            log.info("Gradient clipping: the generator and the uncertainty head clipped "
                     "separately (SLConfig.clip_heads_separately)")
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

        # Gradient checkpointing on the two modules whose activations dominate a
        # training step (slower, less memory). Diffusers gates it on
        # module.training, so train_epoch's .train() calls arm it.
        if grad_checkpoint:
            for m in (self.unet, self.controlnet):
                if hasattr(m, "enable_gradient_checkpointing"):
                    m.enable_gradient_checkpointing()

        cad = self.unet.config.cross_attention_dim
        self.composer = SceneComposer(cad, slc).to(self.device)
        if self.adapter:
            self.composer.base_delta.load_state_dict(self._adapter_base["delta_encoder"])
        self.unc_head = UncertaintyHead().to(self.device)
        # Frozen VGG16 features: the sampled evaluation's perceptual distance.
        self.percep = PerceptualLoss(device=str(self.device))

        # requires_grad filters: every parameter trains on the joint model, as
        # before; under adapter_base the frozen baseline drops out here.
        trainable = ([p for p in self.controlnet.parameters() if p.requires_grad]
                     + [p for p in self.composer.parameters() if p.requires_grad]
                     + list(self.unc_head.parameters())
                     + self.unet_lora_params)
        gates = []
        if self.adapter:
            gates = [p for m in (self.unet, self.controlnet) for n, p in m.named_parameters()
                     if n.endswith(".processor.gate")]
            gid = {id(p) for p in gates}
            trainable = [p for p in trainable if id(p) not in gid]
        groups = [{"params": trainable, "lr": cfg.lr}]
        if gates:
            # Zero-init gates move one Adam step (~lr) at a time: their own,
            # faster rate, and no weight decay pulling them back to zero.
            groups.append({"params": gates, "lr": cfg.lr * float(slc.adapter_gate_lr_mult),
                           "weight_decay": 0.0})
            trainable = trainable + gates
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
        # 29 Nov (SLConfig.warpback_dir): real photos' warp-back rows.
        self.real_loader, self._real_iter = None, None
        if getattr(slc, "warpback_dir", ""):
            from warpback import RealNPZSet
            real_ds = RealNPZSet(slc.warpback_dir, slc)
            self.real_loader = DataLoader(real_ds, batch_size=cfg.batch_size, shuffle=True,
                                          num_workers=2, pin_memory=True, drop_last=True)
            self._real_rng = random.Random(20261129)
            log.info(f"Warp-back rows: {len(real_ds)} real samples, {100 * slc.warpback_frac:.0f}% "
                     f"of the training steps")

        prepared = self.accelerator.prepare(
            self.controlnet, self.composer, self.unc_head, self.opt)
        self.controlnet, self.composer, self.unc_head, self.opt = prepared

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
                 f"| train={len(train_ds)} val={len(val_ds)}")
        if self.adapter:
            log.info(f"Trainable: {n_tr/1e6:.1f}M (composer + unc head + the adapter in the "
                     f"ControlNet and the UNet; the baseline frozen)")
        else:
            log.info(f"Trainable: {n_tr/1e6:.1f}M (ControlNet + composer + unc head "
                     f"+ {sum(p.numel() for p in self.unet_lora_params)/1e6:.1f}M UNet LoRA"
                     + (f" + {sum(p.numel() for p in self.unet_unfrozen_params)/1e6:.1f}M "
                        f"unfrozen UNet up_blocks @ lr={slc.unet_unfrozen_lr:g}"
                        if self.unet_unfrozen_params else "") + ")")
        log.info(f"Coarse cache: {self.coarse_builder.cache_status()}")

    # ── conditioning assembly ───────────────────────────────────────────
    def _next_real(self):
        """The next warp-back batch; the loader starts over when it runs out."""
        for _ in range(2):
            try:
                return next(self._real_iter)
            except (StopIteration, TypeError):           # TypeError: not started yet
                self._real_iter = iter(self.real_loader)
        raise RuntimeError("the warp-back loader gave no batch")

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


    # ── the loss streams ───────────────────────────────────────────────
    def _anchor_loss(self, cond, tgt, delta_v, assets, names, train: bool = True,
                     latents=None, wmap=None):
        """Paired CARLA epsilon-MSE, hole-down-weighted, min-SNR-gamma
        reweighted. ControlNet ON. Conditioning dropout active here (this
        is the term the CFG uncond branch has to be able to stand in for).

        Warp-back rows (29 Nov, SLConfig.warpback_frac) pass their own target
        latents and wmap (B, 1, H, W), the cells a loss may use: every valid
        cell then counts once, holes included, instead of the hole weighting,
        and there is no recon term (a zero is returned in its place).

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
            latents = (latents.to(self.device, tgt.dtype) if latents is not None
                       else self.vae_latent_cache.encode(self.vae, tgt, list(names), "tgt"))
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
        # SLConfig.actor_blank_p: one actor's box of the ControlNet image becomes
        # a hole, so that actor can only come from its tokens. `cond` itself is
        # kept for the loss weights and the recon term below: the blanked cells
        # are scored as the known cells they are.
        p_b = float(getattr(slc, "actor_blank_p", 0.0) or 0.0)
        cond_seen = cond
        if train and p_b > 0 and not getattr(slc, "abl_no_actor_tokens", False) \
                and "tgt_box" in assets:
            cond_seen, _n_blank = blank_actor_regions(cond, assets, p_b)
        cond_in, drop = cond_seen, None
        if null_img:
            ehs = self._compose(cond_seen, delta_v, assets)
            B = cond.shape[0]
            if train and slc.cond_dropout_p > 0:
                drop = torch.rand(B) < slc.cond_dropout_p
                if bool(drop.any()):
                    null = self.accelerator.unwrap_model(self.composer).null_sequence(
                        B, self.device).to(ehs.dtype)
                    ehs = torch.where(drop.to(self.device).view(-1, 1, 1), null, ehs)
                    # cond may already be on the GPU (train_epoch moves it once)
                    cond_in = torch.where(drop.to(cond.device).view(-1, 1, 1, 1),
                                          torch.zeros_like(cond_seen), cond_seen)
                else:
                    drop = None
        else:
            ehs = self._compose(cond_seen, delta_v, assets, cond_dropout=True)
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
        if wmap is not None:               # warp-back rows: the holes are what they teach
            w = F.interpolate(wmap.to(self.device).float(), size=model_pred.shape[-2:], mode="area")
        else:
            w = (1 - hlat) + slc.hole_pixel_weight * hlat
        w_act = float(getattr(slc, "actor_loss_weight", 0.0) or 0.0)
        if w_act > 0 and "tgt_box" in assets and not getattr(slc, "abl_no_actor_tokens", False):
            # SLConfig.actor_loss_weight: the cells an actor's target box touches
            # count (1 + w) times; before the renormalisation, so the batch's
            # total weight is unchanged and the background gives up the difference.
            w = w * (1.0 + w_act * actor_cell_map(assets, model_pred.shape[-2:]).to(w.device))
        if getattr(slc, "anchor_weight_norm", False):
            w = w / w.mean().clamp(min=1e-6)
        if drop is not None and wmap is None:
            # A dropped row saw no conditioning anywhere: hole weighting from
            # its (hidden) geometry would be inconsistent -- uniform, as in
            # ControlNet's _diffusion_loss. (A warp-back row keeps its mask:
            # outside the photo there is nothing to learn.)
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
        if wmap is not None:
            return eps_loss, eps_loss.new_zeros(())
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
        agg = dict(total=0.0, anchor=0.0, nll=0.0, recon=0.0, n=0)
        # The NLL term runs 1 step in heavy_every: count the steps each term
        # actually ran on, and report its true raw mean and its duty-adjusted
        # share of the total.
        cnt = dict(anchor=0, nll=0, recon=0)
        # GRADIENT DIAGNOSTICS (SLConfig.grad_probe_every). gsum/gcnt: each
        # term's own gradient norm on probe steps; pre-clip total every step.
        # The generator and the uncertainty head (which does not feed the
        # generator) are listed apart so that
        # SLConfig.clip_heads_separately can clip them apart.
        gen_params = (list(self.controlnet.parameters()) + list(self.composer.parameters())
                      + self.unet_lora_params + self.unet_unfrozen_params)
        head_groups = [list(self.unc_head.parameters())]
        clip = gen_params + [q for g_ in head_groups for q in g_]
        sep_clip = bool(getattr(self.slc, "clip_heads_separately", False))
        gp_every = int(getattr(self.slc, "grad_probe_every", 0) or 0)
        seen = set()
        probe_params = [q for q in clip if not (id(q) in seen or seen.add(id(q)))]
        gsum, gcnt = {}, {}
        pre_norms = []
        probe = False
        # TIMING, as the ControlNet baseline logs it: time the main loop spent
        # BLOCKED on batch building (prefetch working -> ~0) vs the GPU step.
        t_epoch0, t_wait, t_step = time.perf_counter(), 0.0, 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pool = getattr(self, "_prefetch_pool", None)
        dev = getattr(self, "device", None)
        adrop_fr = []                       # SLConfig.actor_dropout_p: rows dropped per step
        real_steps, cache_checked = 0, False    # SLConfig.warpback_frac's steps; the cache check
        real_anchor = 0.0                       # their summed anchor loss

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

            if err is not None:
                log.warning(f"batch {bidx}: carla build failed: {err}")
                continue
            # SLConfig.warpback_frac (29 Nov): this step takes a warp-back batch
            # instead (the CARLA one built for it is dropped).
            real = (getattr(self, "real_loader", None) is not None
                    and self._real_rng.random() < float(self.slc.warpback_frac))
            r_lat = r_valid = None
            if real:
                cond, tgt, delta_v, assets, names, r_lat, r_valid = self._next_real()
                names = list(names)
                real_steps += 1
            else:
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
                use bw() separately only when the graphs are disjoint."""
                live = [(w, t) for w, t in pairs
                        if torch.is_tensor(t) and t.requires_grad]
                if live:
                    total = live[0][0] * live[0][1]
                    for w, t in live[1:]:
                        total = total + w * t
                    measured(name, lambda: self.accelerator.backward(total))
                return [float(t.detach()) if torch.is_tensor(t) else float(t)
                        for _, t in pairs]

            if real:
                # Warp-back rows: their own latents and loss mask; no flip (the
                # stored latent is the unflipped photo's) and no cache check.
                l_anchor = self._anchor_loss(cond, tgt, delta_v, assets, names,
                                             latents=r_lat, wmap=r_valid)
            else:
                # TRAIN-ONLY augmentation -- validate()/_sampled_eval() never see it.
                # `names` MUST come back out of it: mirrored rows are re-keyed so
                # the latent cache serves the mirrored target (job 63750583).
                cond, tgt, delta_v, assets, src_rgb, names = self._flip_aug(
                    cond, tgt, delta_v, assets, batch["src_rgb"], names)
                if not cache_checked:
                    corr = (self._check_latent_cache(tgt, names, cond=cond)
                            if getattr(self.slc, "w_recon", 0) > 0
                            else self._check_latent_cache(tgt, names))
                    log.info(f"  latent-cache consistency: min corr {corr:.4f} "
                             f"(floor {self.slc.latent_cache_min_corr})")
                    cache_checked = True
                l_anchor = self._anchor_loss(cond, tgt, delta_v, assets, names)
            if getattr(self, "_last_actor_drop_frac", None) is not None:
                adrop_fr.append(self._last_actor_drop_frac)
            a_rec = 0.0
            if isinstance(l_anchor, tuple):
                # Terms of one forward (eps, recon) -> ONE backward.
                vals = bw_joint((self.slc.w_anchor, l_anchor[0]),
                                (self.slc.w_recon, l_anchor[1]), name="anchor")
                a_anchor, a_rec = vals[0], vals[1]
                if not real:                        # warp-back rows have no recon term
                    agg["recon"] += a_rec; cnt["recon"] += 1
            else:
                a_anchor = bw(self.slc.w_anchor, l_anchor, "anchor")
            if real:
                real_anchor += a_anchor

            a_nll = 0.0
            ran_nll = False
            if heavy and self.slc.w_nll > 0 and not real:
                l_nll = self._nll_loss(cond, tgt, delta_v, assets, names)
                if l_nll is not None:      # None: no row saw its conditioning this step
                    a_nll = bw(self.slc.w_nll, l_nll, "nll")
                    ran_nll = True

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

            step_total = (self.slc.w_anchor * a_anchor + self.slc.w_nll * a_nll
                          + float(getattr(self.slc, "w_recon", 0.0) or 0.0) * a_rec)
            agg["total"] += step_total; agg["anchor"] += a_anchor; agg["nll"] += a_nll
            agg["n"] += 1
            cnt["anchor"] += 1
            if ran_nll:
                cnt["nll"] += 1
            if bidx % 20 == 0:
                log.info(f"  E{epoch} [{bidx}/{len(self.train_loader)}] "
                         f"total={step_total:.4f} anch={a_anchor:.4f} "
                         f"recon={a_rec:.4f} nll={a_nll:.4f}")
        n = max(agg["n"], 1)
        out = {f"train_{k}": v / n for k, v in agg.items() if k != "n"}
        # Surfaced so train() can assert a pre-flight actually executed
        # something. An epoch that ran zero batches used to be silent.
        out["steps"] = agg["n"]
        if getattr(self, "real_loader", None) is not None:   # warpback_frac > 0 only
            out["train_real_steps"] = real_steps
            n_c = agg["n"] - real_steps
            out["train_real_anchor"] = real_anchor / max(real_steps, 1)
            log.info(f"  warp-back steps: {real_steps} of {agg['n']} | anchor loss: warp-back "
                     f"{out['train_real_anchor']:.4f}, CARLA "
                     f"{(agg['anchor'] - real_anchor) / max(n_c, 1):.4f}")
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

        # TRUE raw means (over the steps each term ran) and each term's
        # duty-adjusted weighted share of the loss value.
        W = {"anchor": self.slc.w_anchor, "nll": self.slc.w_nll}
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
                                            t_max=VAL_X0_T_MAX,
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
        if getattr(self, "init_from", None):
            d["init_from"] = self.init_from
        if getattr(self, "adapter", False):
            # The UNet's adapter tensors (PEFT's state dict leaves them out; the
            # ControlNet's are in its state dict, the camera tokens in the
            # composer's). The frozen baseline itself is saved as above.
            d["unet_adapter"] = adapter_state(self._unwrap(self.unet))
            d["adapter_base_info"] = self._adapter_base["info"]
        if optimizer:
            d["opt"] = self.opt.state_dict()
            d["lr_sched"] = self.lr_sched.state_dict()
        else:
            d["weights_only"] = True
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
        # The token-route amodal arm (removed 2026-11-14) changed the encoder's
        # input: a checkpoint trained with it cannot continue in this code.
        gone = [f for f in ("amodal_on", "amodal_cue", "amodal_crop", "amodal_plain")
                if ck_slc.get(f)]
        if gone:
            raise SystemExit(f"{path} was trained with {', '.join(gone)}: the token-route "
                             f"amodal arm was removed on 2026-11-14 "
                             f"(_archive/2026-11-14/code_before_cleanup has that code).")
        refuse_pruned(ck_slc, path)
        for flag, how in (("unet_unfreeze_up_blocks", "--unfreeze_up_blocks"),):
            if bool(ck_slc.get(flag, False)) != bool(getattr(self.slc, flag)):
                raise SystemExit(f"{path} was trained with {flag}={bool(ck_slc.get(flag, False))}, "
                                 f"this run has {getattr(self.slc, flag)}: resume with the "
                                 f"same {how} setting, or start a fresh run.")
        # 2026-10-15 switches that change the architecture or what guidance
        # means: a resume may not change them (defaults = the old behaviour,
        # so every earlier checkpoint passes). actor_dropout_p (2026-10-19)
        # changes the training distribution: same rule.
        for flag, dflt in (("grounded_tokens", False), ("actor_tok_grid", 0),
                           ("actor_crop", "box"), ("actor_loss_weight", 0.0),
                           ("actor_blank_p", 0.0),
                           ("region_subgrid", True), ("cfg_null_image", False),
                           ("mask_pad_tokens", False), ("actor_dropout_p", 0.0),
                           ("max_actors", None), ("n_tok_actor", None),
                           ("composer_depth", None), ("warpback_frac", 0.0),
                           ("adapter_base", "")):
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
        if getattr(self, "adapter", False):
            _load_unet_adapter(self._unwrap(self.unet), ck, path)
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

    def init_from_checkpoint(self, path: str) -> dict:
        """--init_from (2026-11-14): a NEW run that starts from a trained
        checkpoint's weights -- its EMA shadow, the weights it was selected and
        scored on -- with a fresh optimizer, LR schedule, history and best.pt.

        The architecture may have GROWN since (adapt_tensor): actor_crop
        "whole" adds a mask channel, a 4 x 4 token grid resamples cell_embed.
        New input channels start at zero, so the run starts out computing what
        the checkpoint did. Refused: a different front-end (completer, geometry,
        proxy cut), LoRA rank or up_blocks setting -- those are a different
        model, not a grown one -- and a checkpoint of a deleted switch
        (refuse_pruned). Returns what was loaded, for the log."""
        ck = torch.load(path, map_location="cpu")
        ck_slc = ck.get("slc", {}) or {}
        refuse_pruned(ck_slc, f"--init_from {path}")
        check_resume_frontend(self.cfg, ck.get("cfg"), path)
        if getattr(self, "adapter", False):
            return self._init_object_stream(ck, path)
        for flag, now in (("unet_unfreeze_up_blocks", bool(self.slc.unet_unfreeze_up_blocks)),
                          ("unet_lora_rank", int(self.slc.unet_lora_rank))):
            was = ck_slc.get(flag, ck.get("cfg", {}).get(flag))
            if was is not None and type(now)(was) != now:
                raise SystemExit(f"--init_from {path}: trained with {flag}={was}, this run has "
                                 f"{now}. Start from a checkpoint of the same backbone.")
        mods = (("controlnet", self._unwrap(self.controlnet)),
                ("composer", self._unwrap(self.composer)),
                ("unc_head", self._unwrap(self.unc_head)))
        unet = self._unwrap(self.unet)
        grown, kept = [], 0

        def put(name, p, src):
            nonlocal kept
            t = adapt_tensor(name, src, p.shape)
            if t is None:
                raise SystemExit(f"--init_from {path}: {name} is {tuple(src.shape)} there and "
                                 f"{tuple(p.shape)} here, and no rule maps one onto the other")
            if tuple(src.shape) != tuple(p.shape):
                grown.append(f"{name} {tuple(src.shape)}->{tuple(p.shape)}")
            p.data.copy_(t.to(p.device, p.dtype))
            kept += 1

        # 1. The raw weights, by name (shape-adapted), and the UNet's adapter.
        with torch.no_grad():
            for tag, m in mods:
                own = dict(m.named_parameters())
                sd = ck.get(tag) or {}
                for n, v in sd.items():
                    if n in own:
                        put(f"{tag}.{n}", own[n], v)
            if "unet_lora" in ck:
                set_peft_model_state_dict(unet, ck["unet_lora"])
            if self.unet_unfrozen_names:
                _load_unfrozen(unet, ck, path)
        # 2. Overwrite every trainable weight with the EMA shadow: a positional
        #    list over the checkpoint's controlnet + composer + unc_head + UNet
        #    trainables, which a grown model lists in the same order.
        shadow = (ck.get("ema") or {}).get("shadow")
        named = ([(f"{tag}.{n}", p) for tag, m in mods for n, p in m.named_parameters()
                  if p.requires_grad]
                 + [(f"unet.{n}", p) for n, p in unet.named_parameters() if p.requires_grad])
        used = "raw weights (no EMA in the checkpoint)"
        if shadow and len(shadow) == len(named):
            grown.clear()
            with torch.no_grad():
                for (n, p), s in zip(named, shadow):
                    put(n, p, s)
            used = f"EMA shadow ({len(shadow)} tensors)"
        elif shadow:
            log.warning(f"--init_from: the EMA shadow has {len(shadow)} tensors, this model "
                        f"{len(named)} -- starting from the RAW weights instead")
        self.ema.reset()
        self.init_from = str(path)
        info = {"path": str(path), "weights": used, "epoch": ck.get("epoch"), "grown": grown}
        log.info(f"--init_from {path} (epoch {ck.get('epoch', '?')}): {used}; "
                 f"{len(grown)} grown tensor(s){': ' + ', '.join(grown) if grown else ''}")
        return info

    def _init_object_stream(self, ck: dict, path) -> dict:
        """--init_from under adapter_base: only the OBJECT STREAM -- the composer
        (its own bg / camera tokens included) and the uncertainty head -- of a
        JOINT model's checkpoint, with its EMA shadow over the raw weights; the
        frozen baseline and the zero gates stay as they are. The joint model's
        EMA list is controlnet + composer + unc_head + UNet trainables, so the
        composer's slice starts after the ControlNet's tensors."""
        if (ck.get("slc") or {}).get("adapter_base"):
            raise SystemExit(f"--init_from {path}: an adapter checkpoint -- resume it "
                             f"(--resume) instead")
        composer, unc = self._unwrap(self.composer), self._unwrap(self.unc_head)
        comp_named = [(n, p) for n, p in composer.named_parameters()
                      if not n.startswith("base_delta.")]
        unc_named = list(unc.named_parameters())
        grown = []

        def put(name, p, src):
            t = adapt_tensor(name, src, p.shape)
            if t is None:
                raise SystemExit(f"--init_from {path}: {name} is {tuple(src.shape)} there and "
                                 f"{tuple(p.shape)} here, and no rule maps one onto the other")
            if tuple(src.shape) != tuple(p.shape):
                grown.append(f"{name} {tuple(src.shape)}->{tuple(p.shape)}")
            p.data.copy_(t.to(p.device, p.dtype))

        with torch.no_grad():
            for tag, named in (("composer", comp_named), ("unc_head", unc_named)):
                sd = ck.get(tag) or {}
                for n, p in named:
                    if n in sd:
                        put(f"{tag}.{n}", p, sd[n])
        shadow = (ck.get("ema") or {}).get("shadow")
        used = "raw weights (no EMA in the checkpoint)"
        if shadow:
            n_cn = len([n for n, _ in self._unwrap(self.controlnet).named_parameters()
                        if ".processor." not in n])
            n_u = len(ck.get("unet_lora") or {}) + len(ck.get("unet_unfrozen") or {})
            want = n_cn + len(comp_named) + len(unc_named) + n_u
            if len(shadow) == want:
                grown.clear()
                o = n_cn
                with torch.no_grad():
                    for tag, named in (("composer", comp_named), ("unc_head", unc_named)):
                        for (n, p), s in zip(named, shadow[o:o + len(named)]):
                            put(f"{tag}.{n}", p, s)
                        o += len(named)
                used = f"EMA shadow (composer + unc head: {len(comp_named) + len(unc_named)} tensors)"
            else:
                log.warning(f"--init_from: the EMA shadow has {len(shadow)} tensors, a joint "
                            f"model like this one {want} -- starting from the RAW weights")
        self.ema.reset()
        self.init_from = str(path)
        info = {"path": str(path), "weights": used, "epoch": ck.get("epoch"), "grown": grown,
                "part": "object stream only (adapter_base)"}
        log.info(f"--init_from {path} (epoch {ck.get('epoch', '?')}): object stream only, "
                 f"{used}; {len(grown)} grown tensor(s)")
        return info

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
            if getattr(self, "adapter", False):
                # The object adapter's gates start at 0 (= the frozen baseline
                # exactly): their size says how far the run has moved from it.
                gs = [p.detach().float().abs().flatten()
                      for m in (self.unet, self.controlnet)
                      for n, p in self._unwrap(m).named_parameters()
                      if n.endswith(".processor.gate")]
                if gs:
                    ga = torch.cat(gs)
                    tm["adapter_gate_mean"] = float(ga.mean())
                    tm["adapter_gate_max"] = float(ga.max())
                    log.info(f"  object adapter gates (live weights): mean |g| "
                             f"{tm['adapter_gate_mean']:.4f}, max {tm['adapter_gate_max']:.4f} "
                             f"over {len(gs)} layers")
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
                     f"(anchor={tm['train_anchor']:.4f} recon={tm['train_recon']:.4f} "
                     f"nll={tm['train_nll']:.4f})")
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


def _load_unet_adapter(unet, ck: dict, path) -> int:
    """Load an adapter checkpoint's UNet adapter tensors into `unet` (already
    through install_actor_adapter). Refuses a checkpoint without every one of
    them: the gates would silently stay at zero, i.e. the plain baseline."""
    sd = ck.get("unet_adapter") or {}
    want = adapter_state(unet)
    miss = [k for k in want if k not in sd]
    extra = [k for k in sd if k not in want]
    if miss or extra:
        raise SystemExit(f"{path}: the UNet adapter does not match this model (missing "
                         f"{miss[:3]}, unexpected {extra[:3]})")
    unet.load_state_dict(sd, strict=False)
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
    refuse_pruned(ck.get("slc", {}), checkpoint_path)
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
    controlnet = ControlNetModel.from_unet(unet, conditioning_channels=CONDITIONING_CHANNELS
                                           ).to(device)
    log.info(f"Rebuilding UNet LoRA at rank {slc.unet_lora_rank} (from checkpoint)"
             + (f" | parity switches: cfg_null_image={slc.cfg_null_image}"
                if getattr(slc, "cfg_null_image", False) else ""))
    add_unet_lora(unet, slc.unet_lora_rank)
    if adapter_on(slc):
        # The processors first: the checkpoint's ControlNet state holds the
        # ControlNet's adapter tensors (the UNet's are loaded below).
        install_actor_adapter(unet, controlnet, n_pre=ADAPTER_N_PRE)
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
    if adapter_on(slc):
        # The trainer's freezing, so the EMA list (adapter + composer + unc head)
        # lines up in _apply_ema_shadow.
        n_a = _load_unet_adapter(unet, ck, checkpoint_path)
        freeze_for_adapter(unet, controlnet)
        log.info(f"Object adapter on the frozen baseline "
                 f"{(ck.get('adapter_base_info') or {}).get('path', slc.adapter_base)} "
                 f"({n_a} UNet adapter tensors)")
    elif needs_attn_processor(slc):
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
    # the resulting sequence to the frozen backbone's dtype. Under adapter_base
    # it runs under autocast, as in training and as the baseline's sampler makes
    # its camera tokens (sample_novel_view), so those tokens are the baseline's
    # to the bit.
    ctx = (torch.autocast(device_type=dev.type, dtype=wd)
           if adapter_on(b["slc"]) and wd != torch.float32 else contextlib.nullcontext())
    with ctx:
        out = b["composer"](
            cond.to(dev).float(), delta_v.to(dev).float(),
            assets["crops"].to(dev).float(), assets["class_id"].to(dev),
            assets["pose"].to(dev).float(), assets["tgt_uv"].to(dev).float(),
            assets["tgt_iz"].to(dev).float(), assets["rank"].to(dev),
            assets["n_actors"].to(dev))
    return out.to(wd)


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
    if getattr(b["vae"], "prov_decoder", None) is not None:
        # 23 Nov: the provenance decoder (prov_decoder.attach); without one this
        # is SD's decoder exactly as before.
        from prov_decoder import decode_latents
        img = decode_latents(b["vae"], lat.to(wd), cond).float().clamp(-1, 1)
    else:
        img = b["vae"].decode(lat.to(wd) / b["vae"].config.scaling_factor,
                              return_dict=False)[0].float().clamp(-1, 1)
    hole = F.interpolate(cond[:, 3:4].float().to(dev), size=img.shape[-2:], mode="area")
    logvar = b["unc_head"](img, hole, delta_v.to(dev))
    return img, logvar


# ─────────────────────────────────────────────────────────────────────────────
#  REGION-FUSED SAMPLING (10 Dec 2026, inference only)
#  One reverse-diffusion trajectory, two noise models: this file's model (the
#  OBJECT expert) on the latent cells of the actors' target boxes, a SCENE
#  expert everywhere else (a ControlNet checkpoint, or another compositional
#  one; the caller binds its conditioning into a function of (latents, t)).
#  At every step eps = m * eps_object + (1 - m) * eps_scene, m soft at the box
#  edges (MultiDiffusion / Mixture-of-Diffusers style region composition).
#  Why (val, 10 Dec): the object model leads ControlNet on every per-actor row
#  but trails it in the holes beyond the source frame, which hold no actor.
# ─────────────────────────────────────────────────────────────────────────────
FUSE_DILATE_CELLS = 2      # latent cells (8 px each) every actor box is grown by
FUSE_FEATHER_CELLS = 2     # half-width of the soft edge (a box filter), in cells


def fusion_mask(assets: dict, lat_hw: Tuple[int, int],
                dilate: int = FUSE_DILATE_CELLS,
                feather: int = FUSE_FEATHER_CELLS) -> torch.Tensor:
    """(B, 1, h, w) float32 on the CPU in [0, 1]: the object expert's weight in
    region-fused sampling. The cells a valid actor's target box touches
    (actor_cell_map), grown by `dilate` cells, then averaged over a
    (2 * feather + 1)^2 window (cells past the frame left out). With feather <=
    dilate every cell of the boxes themselves is exactly 1. No actor = all 0:
    the scene expert alone."""
    if not 0 <= feather <= dilate:
        raise ValueError(f"fusion_mask needs 0 <= feather <= dilate (got {feather}, {dilate})")
    m = actor_cell_map(assets, lat_hw)
    if dilate > 0:
        m = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)
    if feather > 0:
        m = F.avg_pool2d(m, 2 * feather + 1, stride=1, padding=feather,
                         count_include_pad=False)
    return m.clamp_(0.0, 1.0)


def guided_eps_fn(b, cond, delta_v, assets, guidance_scale: float = 1.0,
                  cfg_batch: bool = True):
    """A _load_bundle dict's guided noise prediction as a function of
    (scaled latents, t): _run_sample's two-branch step exactly (the same calls,
    batch layout, autocast and arithmetic), so a fused sample whose mask is all
    1 is _run_sample's sample to the bit."""
    dev, wd = b["device"], b["wd"]
    autocast_ctx = ((lambda: torch.autocast(device_type=dev.type, dtype=wd))
                    if wd != torch.float32 else contextlib.nullcontext)
    ehs, ehs_u, cond_d, cond_u, rk = _bundle_conditioning(b, cond, delta_v, assets)
    use_cfg = guidance_scale > 1.0
    batched = use_cfg and cfg_batch
    if batched:
        ehs2, cond2 = torch.cat([ehs, ehs_u]), torch.cat([cond_d, cond_u])
        rk2 = tile_region_kwargs(rk, 2)

    def eps(li, t):
        with autocast_ctx():
            if batched:
                npd_c, npd_u = _bundle_eps(b, torch.cat([li, li]), t, ehs2, cond2, rk2).chunk(2)
                return npd_u + guidance_scale * (npd_c - npd_u)
            npd = _bundle_eps(b, li, t, ehs, cond_d, rk)
            if use_cfg:
                npd_u = _bundle_eps(b, li, t, ehs_u, cond_u, rk)
                npd = npd_u + guidance_scale * (npd - npd_u)
            return npd
    return eps


def run_sample_fused(b, scene_eps, cond, delta_v, assets, steps=24, generator=None,
                     guidance_scale: float = 1.0, known_blend: float = 0.0,
                     cfg_batch: bool = True, mask: Optional[torch.Tensor] = None):
    """_run_sample with a second noise model (region-fused sampling). b = the
    OBJECT expert's _load_bundle dict: it draws the initial noise as
    _run_sample does, decodes, and gives the uncertainty map. scene_eps(li, t)
    = the scene expert's guided noise prediction for the scaled latents li,
    its conditioning bound in, its own guidance applied. At every step
        eps = m * eps_object + (1 - m) * eps_scene,
    m = fusion_mask(assets) unless `mask` ((B or 1, 1, h, w)) is given; the
    blend runs in the object expert's output dtype, so m all 1 is _run_sample's
    sample to the bit and m all 0 the scene expert's own sampler (same initial
    noise, same scheduler). Actor guidance is not supported here."""
    dev, wd = b["device"], b["wd"]
    sch = UniPCMultistepScheduler.from_config(b["sched"].config)
    sch.set_timesteps(steps, device=dev)
    obj_eps = guided_eps_fn(b, cond, delta_v, assets, guidance_scale, cfg_batch)
    lat_hw = (b["cfg"].image_h // 8, b["cfg"].image_w // 8)
    lat = torch.randn((cond.shape[0], 4) + lat_hw,
                      generator=generator, device=dev, dtype=wd) * sch.init_noise_sigma
    known_lat = known_mask = None
    if known_blend > 0:
        known_lat, known_mask = build_known_anchor(b["vae"], cond, dev, wd, lat_hw)
    m = (fusion_mask(assets, lat_hw) if mask is None else mask).to(dev)
    if m.dim() != 4 or m.shape[1] != 1 or tuple(m.shape[-2:]) != lat_hw:
        raise ValueError(f"fusion mask must be (B, 1, {lat_hw[0]}, {lat_hw[1]}), got {tuple(m.shape)}")
    # A mask all 1 or all 0 needs only one model (run_sample_paste's scene
    # sample, a frame without actors): that model's own step, the other not run.
    only = "obj" if bool((m == 1).all()) else ("scene" if not bool(m.any()) else None)
    ts = sch.timesteps
    for i, t in enumerate(ts):
        li = sch.scale_model_input(lat, t)
        if only == "obj":
            npd = obj_eps(li, t)
        elif only == "scene":
            npd = scene_eps(li, t)
        else:
            e_o = obj_eps(li, t)
            e_s = scene_eps(li, t).to(e_o.dtype)
            mm = m.to(e_o.dtype)
            npd = mm * e_o + (1.0 - mm) * e_s
        lat = sch.step(npd, t, lat, return_dict=False)[0]
        lat = blend_known(lat, known_lat, known_mask, known_blend, b["sched"],
                          ts[i + 1] if i + 1 < len(ts) else None, generator)
    if getattr(b["vae"], "prov_decoder", None) is not None:
        from prov_decoder import decode_latents
        img = decode_latents(b["vae"], lat.to(wd), cond).float().clamp(-1, 1)
    else:
        img = b["vae"].decode(lat.to(wd) / b["vae"].config.scaling_factor,
                              return_dict=False)[0].float().clamp(-1, 1)
    hole = F.interpolate(cond[:, 3:4].float().to(dev), size=img.shape[-2:], mode="area")
    logvar = b["unc_head"](img, hole, delta_v.to(dev))
    return img, logvar


# ─────────────────────────────────────────────────────────────────────────────
#  PASTED SAMPLING (2026-12-10, plan "NEXT LEVER, 10 Dec", variant F3)
#  Two independent samples from the view's noise, each model's own sampler:
#  the object expert's image on the actors' boxes, the scene expert's image
#  elsewhere, blended in PIXELS by the same mask (bilinear to the image).
#  Why: in one trajectory (run_sample_fused) the object expert's boxes also
#  move the scene expert's own pixels away from the boxes (40 local val views:
#  -0.026 dB outside the mask); pasted, every pixel the matte gives the scene
#  is the scene model's own pixel, exactly.
# ─────────────────────────────────────────────────────────────────────────────
def paste_alpha(assets: dict, lat_hw: Tuple[int, int], out_hw: Tuple[int, int],
                dilate: int = FUSE_DILATE_CELLS,
                feather: int = FUSE_FEATHER_CELLS) -> torch.Tensor:
    """(B, 1, H, W) float32 on the CPU in [0, 1]: the object expert's pixel
    weight in pasted sampling, fusion_mask upsampled bilinearly. Values within
    1e-6 of 1 or 0 are set to exactly 1 or 0, so a pixel the matte gives one
    model is that model's pixel to the bit."""
    m = fusion_mask(assets, lat_hw, dilate=dilate, feather=feather)
    a = F.interpolate(m, size=tuple(out_hw), mode="bilinear", align_corners=False)
    a = torch.where(a >= 1.0 - 1e-6, torch.ones_like(a), a)
    a = torch.where(a <= 1e-6, torch.zeros_like(a), a)
    return a.clamp_(0.0, 1.0)


def clone_generator(generator: Optional[torch.Generator]) -> Optional[torch.Generator]:
    """A new generator in the same state (same device): both samples of a
    pasted view start from the view's own noise."""
    if generator is None:
        return None
    g = torch.Generator(device=generator.device)
    g.set_state(generator.get_state())
    return g


def run_sample_paste(b, scene_eps, cond, delta_v, assets, steps=24, generator=None,
                     guidance_scale: float = 1.0, known_blend: float = 0.0,
                     cfg_batch: bool = True, obj_ctx=None):
    """Pasted sampling: the scene expert's own sample (run_sample_fused with a
    mask of 0 = its own sampler, decoded by b's decoder) and the object
    expert's own sample (_run_sample), both from `generator`'s current state,
    blended in pixels by paste_alpha: img = a * object + (1 - a) * scene.
    obj_ctx: a context manager the object sample runs in (the eval's object
    references for the provenance decoder); the scene sample runs outside it,
    decoded as its own run decodes. Returns (img, logvar), the uncertainty
    head on the pasted image. Twice the sampling of one model."""
    dev = b["device"]
    lat_hw = (b["cfg"].image_h // 8, b["cfg"].image_w // 8)
    g_scene = clone_generator(generator)
    zeros = torch.zeros((cond.shape[0], 1) + lat_hw)
    img_s, _ = run_sample_fused(b, scene_eps, cond, delta_v, assets, steps=steps,
                                generator=g_scene, guidance_scale=guidance_scale,
                                known_blend=known_blend, cfg_batch=cfg_batch, mask=zeros)
    with (obj_ctx if obj_ctx is not None else contextlib.nullcontext()):
        img_o, _ = _run_sample(b, cond, delta_v, assets, steps=steps, generator=generator,
                               guidance_scale=guidance_scale, known_blend=known_blend,
                               cfg_batch=cfg_batch)
    a = paste_alpha(assets, lat_hw, tuple(img_o.shape[-2:])).to(img_o.device, img_o.dtype)
    img = a * img_o + (1.0 - a) * img_s.to(img_o.dtype)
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


def parse_args():
    p = argparse.ArgumentParser(
        description="Pipeline 2, compositional backend (SceneLift-C): per-actor tokens "
                    "grounded on their target-view boxes, on frozen SD 1.5 + ControlNet.")
    sub = p.add_subparsers(dest="mode", required=True)

    t = sub.add_parser("train", help="Train the compositional backend")
    t.add_argument("--data_dir", required=True)
    t.add_argument("--output_dir", default="./checkpoints_comp")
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
    t.add_argument("--heavy_every", type=int, default=None,
                   help="run the uncertainty NLL term 1 step in N (default 4)")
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
    t.add_argument("--composer_depth", type=int, default=None,
                   help="the composer's transformer layers (default 3). 0 = none: with no "
                        "--grounded_tokens and --ablation no_depth_rank, Neural Assets' token "
                        "design. See SLConfig.composer_depth")
    t.add_argument("--ablation", default="none", choices=("none",) + ABLATIONS,
                   help="matched ablation: switch off ONE piece of the method "
                        "(object tokens, layout embedding, depth order, or target-view "
                        "labels -> source-view labels); everything else unchanged")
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
                        "actors do not attend to each other in the composer. See "
                        "SLConfig.grounded_tokens")
    t.add_argument("--actor_tok_grid", type=int, default=None,
                   help="g > 0: a g x g grid of tokens per actor (sets n_tok_actor = g*g); "
                        "with --grounded_tokens each is grounded on its cell of the box")
    t.add_argument("--no_region_subgrid", action="store_true",
                   help="ground every token of an actor on its whole box, not its cell")
    t.add_argument("--region_dilate", type=float, default=None,
                   help="grow each target-view box by this fraction of its size per side "
                        "(default 0.15)")
    t.add_argument("--actor_crop", choices=list(ACTOR_CROPS), default=None,
                   help="what the asset encoder sees of an actor: 'box' (default) = the RGB "
                        "of its visible box; 'whole' = the actor alone over its whole box, "
                        "the completer's texture where it is hidden, plus its mask. See "
                        "SLConfig.actor_crop")
    t.add_argument("--actor_loss_weight", type=float, default=None,
                   help="METHOD: weight the epsilon loss (1 + this) times on the latent cells "
                        "an actor's target box touches (default 0 = off). See "
                        "SLConfig.actor_loss_weight")
    t.add_argument("--actor_blank_p", type=float, default=None,
                   help="METHOD: per training row, with this probability one actor's target "
                        "box is blanked to a hole in the ControlNet image, so the actor must "
                        "be drawn from its tokens (default 0 = off). See SLConfig.actor_blank_p")
    t.add_argument("--warpback_dir", default=None,
                   help="29 Nov: warpback.py prepare's folder of real photos' warp-back samples "
                        "(with --warpback_frac). See SLConfig.warpback_dir")
    t.add_argument("--warpback_frac", type=float, default=None,
                   help="29 Nov: the share of steps that train on a warp-back batch instead of "
                        "a CARLA one (0-1, with --warpback_dir)")
    t.add_argument("--init_from", default=None,
                   help="start a NEW run from this checkpoint's (EMA) weights: fresh optimizer, "
                        "schedule and best.pt; inputs that grew (whole-actor crops, a larger "
                        "token grid) start at zero. Not with --resume. With --adapter_base: "
                        "only the object stream (composer, unc head) of a joint model")
    t.add_argument("--adapter_base", default=None,
                   help="9 Dec: OBJECT ADAPTER. A ControlNet-baseline checkpoint (.pt) whose "
                        "backbone is loaded (EMA) and frozen; the object stream enters through "
                        "a gated, box-grounded second cross-attention that starts at zero. "
                        "Needs --grounded_tokens. See SLConfig.adapter_base")
    t.add_argument("--adapter_gate_lr_mult", type=float, default=None,
                   help="the adapter gates' lr as a multiple of --lr (default 10)")
    t.add_argument("--max_actors", type=int, default=None,
                   help="actor slots per frame, nearest first (default 10)")
    t.add_argument("--lr_warmup_steps", type=int, default=None,
                   help="linear LR warmup steps (default 300)")
    t.add_argument("--lr_min_factor", type=float, default=None,
                   help="cosine floor as a fraction of base lr (default 0.05)")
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
    t.add_argument("--amodal_completer", default=None,
                   help="AMODAL FRONT-END (2026-10-21): a person completer trained by "
                        "amodal_completer.py. Each person is lifted over their WHOLE body, "
                        "the part the photo hid included (Config.amodal_completer); the "
                        "coarse cache is keyed by its hash and the checkpoint records it, "
                        "so evaluation renders the same way. Off when absent.")
    # ESTIMATED GEOMETRY (2026-11-11, plan Week 3 C): the coarse render AND the
    # actor tokens of a training batch from the estimators' maps -- the scene
    # eval_all --geometry estimated builds. Same flags as eval_all's.
    add_geometry_args(t)
    add_renderer_args(t)
    t.add_argument("--no_grad_checkpoint", action="store_true",
                   help="disable gradient checkpointing on UNet/ControlNet. Faster "
                        "(~30%%) but more memory.")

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
        for k in ("heavy_every", "unet_lora_rank", "unet_unfrozen_lr",
                  "min_snr_gamma", "cond_dropout_p", "lr_schedule",
                  "lr_warmup_steps", "lr_min_factor", "sample_guidance",
                  "sampled_eval_every", "sampled_eval_images",
                  "sampled_eval_steps", "sampled_eval_known_blend", "ema_decay",
                  "flip_aug_p", "w_recon", "grad_probe_every", "region_dilate",
                  "max_actors", "validate_every", "actor_dropout_p",
                  "actor_loss_weight", "actor_blank_p", "composer_depth",
                  "sample_actor_guidance", "sampled_eval_actor_guidance",
                  "warpback_dir", "warpback_frac", "adapter_base", "adapter_gate_lr_mult"):
            v = getattr(args, k)
            if v is not None:
                setattr(slc, k, v)
        if slc.adapter_base:
            # 9 Dec (SLConfig.adapter_base): checked before SD is loaded.
            if not os.path.isfile(slc.adapter_base):
                raise SystemExit(f"--adapter_base: no checkpoint file {slc.adapter_base}")
            if not args.grounded_tokens:
                raise SystemExit("--adapter_base needs --grounded_tokens")
            if slc.warpback_dir:
                raise SystemExit("--adapter_base with --warpback_dir is not a declared run")
            if not slc.adapter_gate_lr_mult > 0:
                raise SystemExit("--adapter_gate_lr_mult must be > 0")
            log.info(f"Object adapter on the frozen baseline {slc.adapter_base} "
                     f"(gates at {slc.adapter_gate_lr_mult:g}x the lr)")
        # (29 Nov: not "real_frac" -- that was the unpaired real-photo stream
        # deleted 14 Nov, and test_backends_smoke keeps the name gone)
        if (bool(slc.warpback_dir) != (slc.warpback_frac > 0)
                or not 0.0 <= slc.warpback_frac <= 1.0):
            raise SystemExit("--warpback_dir and --warpback_frac (0 < f <= 1) go together")
        if slc.warpback_dir:
            log.info(f"Real warp-back rows: {100 * slc.warpback_frac:.0f}% of steps from "
                     f"{slc.warpback_dir}")
        if args.unfreeze_up_blocks:
            slc.unet_unfreeze_up_blocks = True
        slc.cfg_null_image = bool(args.cfg_null_image)
        slc.anchor_weight_norm = bool(args.anchor_weight_norm)
        slc.mask_pad_tokens = bool(args.mask_pad_tokens)
        slc.clip_heads_separately = bool(args.clip_heads_separately)
        slc.nll_reuse_anchor = not args.no_nll_reuse_anchor
        slc.grounded_tokens = bool(args.grounded_tokens)
        slc.region_subgrid = not args.no_region_subgrid
        if args.init_from and args.resume:
            raise SystemExit("--init_from starts a NEW run from a checkpoint's weights; "
                             "--resume continues one. Pass one of them.")
        if args.actor_tok_grid:
            slc.actor_tok_grid = int(args.actor_tok_grid)
            slc.n_tok_actor = slc.actor_tok_grid ** 2
        if args.actor_crop:
            slc.actor_crop = args.actor_crop
        if slc.actor_crop == "whole":
            log.info("Actor crops: WHOLE (the actor alone over its whole box, completed where "
                     "hidden; 4 channels)"
                     + ("" if args.amodal_completer else
                        " -- without --amodal_completer nothing is completed: masked crops only"))
        if slc.actor_loss_weight or slc.actor_blank_p:
            if not 0.0 <= slc.actor_blank_p <= 1.0 or slc.actor_loss_weight < 0:
                raise SystemExit("--actor_blank_p is a probability and --actor_loss_weight >= 0")
            log.info(f"Actor-focused training: loss weight x{1 + slc.actor_loss_weight:g} on "
                     f"actor cells | one actor's box blanked in the ControlNet image on "
                     f"{100 * slc.actor_blank_p:.0f}% of rows")
        if slc.grounded_tokens or slc.actor_tok_grid:
            log.info(f"Grounded tokens: {'ON' if slc.grounded_tokens else 'off'} | token grid "
                     f"{slc.actor_tok_grid or 'off'} (n_tok_actor {slc.n_tok_actor}) | "
                     f"max_actors {slc.max_actors}")
        if args.ablation != "none":
            setattr(slc, f"abl_{args.ablation}", True)
        log.info(f"Matched ablation: {ablation_of(slc)}")
        # before the completer and the geometry: their log lines print the cache key
        enable_proxy_carve(cfg, args.proxy_carve)
        enable_amodal_completer(cfg, args.amodal_completer)
        # The source geometry, after the completer: both key the coarse cache.
        enable_estimated_geometry(
            cfg, args.geometry, args.geometry_cache, depth_crossfit=args.depth_crossfit,
            depth_global_scale=args.depth_global_scale, depth_ruler=args.depth_ruler,
            depth_edge_tau=args.depth_edge_tau, camera_height=args.camera_height,
            seg_crossfit=args.seg_crossfit)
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
            pretrained_model=args.pretrained_model,
            coarse_cache_dir=args.coarse_cache_dir,
            use_coarse_cache=not args.no_coarse_cache,
            mixed_precision=args.mixed_precision, compile_model=not args.no_compile,
            grad_checkpoint=not args.no_grad_checkpoint,
            smoke_steps=args.smoke_steps,
            prefetch=not args.no_prefetch)
        se = tr.load_checkpoint(args.resume) if args.resume else 1
        if args.init_from:
            tr.init_from_checkpoint(args.init_from)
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



if __name__ == "__main__":
    main()
