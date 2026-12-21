"""
Pipeline 2, ControlNet backbone
================================
Replaces RefinementUNet (pipeline2_carla_v2.py's small, randomly-
initialized U-Net + PatchGAN, trained from scratch) with a real
pretrained Stable Diffusion UNet conditioned via a trained ControlNet
branch.

Why: a from-scratch GAN has to learn "what a photorealistic street looks
like" from ~4,500 training samples, which isn't enough data for that --
a real training run showed exactly this: the generator's best pixel
accuracy came at epoch 2 of 50, after which the discriminator collapsed
(D_loss -> 0.0000) and the generator started hallucinating plausible-
looking texture patches instead of reconstructing the target. A
pretrained diffusion model already has a strong photorealistic prior
from its own (enormous) training set; ControlNet only has to learn
*where* things go, using our existing coarse render + hole mask +
segmentation map as the structural conditioning signal.

Everything upstream is unchanged and reused as-is: CARLA collection,
CARLADataset, the scene-composition pipeline (SceneParser / PersonModule
/ VehicleModule / BackgroundModule / SceneGraph / CoarseRenderer) via
CoarseBatchBuilder, and its on-disk render cache. This file only swaps
what happens AFTER the coarse render -- it's a model swap, not a
pipeline rewrite. A coarse-render cache already populated by
pipeline2_carla_v2.py's GAN trainer is directly reusable here (same
cache dir, same Config.coarse_cache_version), since the expensive part
(scene parse -> mesh alignment -> render) doesn't depend on which
refinement model consumes its output.

Camera delta conditioning: SD's UNet takes `encoder_hidden_states`,
normally the CLIP text encoder's output for a prompt. There is no text
prompt here, so a small learned MLP (DeltaEncoder) maps the 5-dim
camera delta (sin/cos pitch, sin/cos yaw, normalised height -- the same
encoding CARLADataset already produces) directly into that same
cross-attention space, replacing the text branch entirely.

UNet LoRA: ControlNet's spatial conditioning and DeltaEncoder's camera
conditioning were both confirmed working (see add_unet_lora's Config
comment for the actual evidence) -- but neither one can move the frozen
UNet's own texture/style prior, and after ~193k cumulative training
steps across 3 loss configurations, samples still default to a generic
photographic "downtown" look unrelated to CARLA's game-rendered
architecture. A LoRA adapter (peft.LoraConfig, via
UNet2DConditionModel.add_adapter) on the UNet's attention projections
gives that prior a small amount of room to actually shift toward
CARLA's style, trained jointly with ControlNet + DeltaEncoder, without
the cost/risk of unfreezing and fully fine-tuning an ~860M-parameter
UNet on a ~4,500-image dataset. Checkpoints from before this change
don't have LoRA weights saved; loading one just starts LoRA from its
zero-effect initialization (same safe-add pattern as ControlNet's own
zero convs), not an error.

Install:
  pip install diffusers accelerate peft

Usage:
  # Train (freezes the SD VAE + UNet; trains only the ControlNet branch
  # + the camera-delta encoder)
  python pipeline2_controlnet.py train --data_dir ./carla_data --output_dir ./checkpoints_cn

  # Resume
  python pipeline2_controlnet.py train --data_dir ./carla_data --output_dir ./checkpoints_cn \\
      --resume ./checkpoints_cn/checkpoint_epoch0010

  # Inference on a single image
  python pipeline2_controlnet.py infer --checkpoint ./checkpoints_cn/best \\
      --image input.jpg --delta_pitch 10 --delta_yaw 20 --delta_height 1

NOTE on the base model: the default is
stable-diffusion-v1-5/stable-diffusion-v1-5. runwayml/stable-diffusion-v1-5
(the historically common default in most ControlNet tutorials/scripts)
was taken down from Hugging Face after August 2024; this is the current
canonical re-upload. Override with --pretrained_model if you have a
different mirror, a gated/authenticated one (run `huggingface-cli login`
first), or a newer base model you'd rather condition. 512x512 matches
SD1.5's native training resolution, which happens to be exactly
Config.image_w/image_h already -- no resizing concerns there.

NOTE on testing: the core loop + bf16 + torch.compile + VAE-latent cache +
rank-16 UNet LoRA are all proven -- run cleanly through a 350-epoch job.
That 350-epoch run also settled the question rank-16 LoRA was added to
answer: it does NOT work. 200 epochs of it, val loss dead flat, samples
visually unchanged, while the adapter weights themselves kept growing
(lora_stats) -- a capacity ceiling, not a duration problem. rank-128 LoRA
+ unfrozen up_blocks (Config.unet_unfrozen_lr, its own optimizer param
group -- see unfreeze_unet_up_blocks) is now ALSO proven, through 100
epochs of job 62954391: ran clean (no NaN/inf/OOM), train_noise_mse fell
~20% and was still trending down, and the sample grid finally tracked the
actual target architecture on small-camera-delta samples -- real
progress, unlike rank-16. But val_noise_mse stayed flat and one
large-delta sample produced a corrupted/glitchy output, not just the
usual generic one.

Classifier-free guidance (Config.cond_dropout_prob / cfg_guidance_scale,
DeltaEncoder.null_embed, sample_novel_view's guidance_scale/do_cfg path)
and EMA of the trainable weights (Config.ema_decay, EMATracker) were added
next, and job 63033664 (epochs 451-640+) PROVED BOTH: clean run, no
measurable per-epoch cost, and the clearest qualitative jump in this
project's history -- the generated column now tracks the target's actual
architecture on large-delta samples too, not just the easy small-delta
ones, and 62954391's corrupted/glitchy sample is gone. The reasoning held
up: both conditioning paths were always reaching unet(), the frozen SD1.5
prior was simply out-shouting them, and CFG is the mechanism for turning
that volume up.

That run also exposed a real bug, now fixed: cond-dropout was being
applied during VALIDATION too (_diffusion_loss had no train/eval gate), so
val_total_loss landed on a scale incomparable with the pre-CFG best_val it
had resumed -- maybe_save_best fired ZERO times in 190 epochs and best.pt
silently stayed a pre-CFG model while the run improved underneath it.

NEWEST changes (2026-09-12), untested against a live GPU:
  - Decoded-sample scoring (save_sample_images now returns PSNR/SSIM vs the
    real target on a fixed val subset, split by camera-delta magnitude, and
    it lands in training_history.json). Every decision in this project so
    far has required a human to look at the sample grid, because
    val_noise_mse doesn't track quality -- that round-trip, not compute, is
    what actually limits iteration speed. maybe_save_best now selects on
    this instead of on val_total_loss.
  - Runtime, no quality cost: Config.validate_every (skip the 500-sample
    val pass most epochs), a one-batch-ahead prefetch thread for
    _build_batch's CPU work (--no_prefetch to disable), best.pt saved
    without optimizer state (~9GB -> ~2GB), and a per-epoch timing +
    peak-GPU-memory line so the next round of optimization (starting with
    whether --batch_size can go back to 8) is measured rather than guessed.
  - cfg_sweep: picks cfg_guidance_scale by measuring it on an existing
    checkpoint, since it's inference-only and currently an untuned guess.

STATUS (2026-09-22): THIS BACKEND IS FROZEN AS A METHOD, LIVE AS A LIBRARY.
The compositional backend (pipeline2_compositional.py) carries the method
contribution; this one is the paper's ABLATION -- the thing the scene-graph
conditioning is measured against. Its training recipe should stay put, because
changing it invalidates the comparison.

That does NOT make this file inert, and deleting or "tidying" it would break
two other modules. It is the shared library for the whole project:

  pipeline2_compositional.py imports  load_frozen_sd, add_unet_lora,
    VAELatentCache, build_conditioning_image, DEFAULT_PRETRAINED_MODEL,
    CONDITIONING_CHANNELS
  pipeline2_provenance.py     imports  all of the above plus sample_novel_view,
    build_known_anchor, _apply_ema_shadow, and the metric helpers
    (_psnr_uint8 / _ssim_uint8 / _masked_psnr_uint8) that define EVERY number
    in the paper for BOTH backends

So a change here moves the compositional backend's numbers too. The metric
helpers in particular are the single definition of PSNR/SSIM across the
ablation -- that shared definition is exactly what makes the comparison
meaningful, and it is why they live in one place rather than being
reimplemented per backend.

Before editing, run `python pipeline2_provenance.py check_contracts`: it
declares which functions and signatures the other modules depend on, and it
prints source fingerprints so a half-finished sync is visible in seconds
rather than after a multi-hour job (job 63752033 died on exactly that, when
this file's _apply_ema_shadow gained a return value that Sol's copy lacked).

Author: Vishnu
"""

import os
import sys
import json
import math
import time
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    ControlNetModel,
    DDPMScheduler,
    UniPCMultistepScheduler,
)
from accelerate import Accelerator
from peft import LoraConfig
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
    CoarseRenderer,   # the actor boxes' projection (actor_boxes_for_batch)
    CameraMove,
    DELTA_DIM,
    check_delta_dim,
    unique_tmp_suffix,
    PerceptualLoss,   # VGG16 relu1_2/2_2/3_3 distance, [-1,1] inputs (vggp_sharp rule)
    RefinementUNet,   # only for its N_CATEGORIES constant (8 seg classes)
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DEFAULT_PRETRAINED_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# coarse RGB (3) + hole mask (1) + one-hot seg (N_CATEGORIES=8) = 12
CONDITIONING_CHANNELS = 3 + 1 + RefinementUNet.N_CATEGORIES


def load_frozen_sd(pretrained_model: str, device, weight_dtype
                    ) -> Tuple[AutoencoderKL, UNet2DConditionModel, DDPMScheduler]:
    """
    Load and freeze the VAE + UNet + noise scheduler shared by both
    ControlNetTrainer and standalone inference — one place to get this
    right rather than duplicating it.
    """
    vae  = AutoencoderKL.from_pretrained(pretrained_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained_model, subfolder="scheduler")
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    # diffusers logs a "There are modules ... that should be kept in
    # float32" warning here under fp16/bf16 -- it's about specific VAE/UNet
    # submodules diffusers itself sometimes upcasts for stability with
    # fp16's narrow dynamic range. bf16 shares fp32's exponent range (just
    # less mantissa precision), so it doesn't have the overflow/underflow
    # failure mode that warning is really about -- harmless to run
    # uniformly here for a first bf16 attempt, unlike it would be for fp16.
    vae.to(device, dtype=weight_dtype).eval()
    unet.to(device, dtype=weight_dtype).eval()
    return vae, unet, noise_scheduler


def build_controlnet_and_delta_encoder(unet: UNet2DConditionModel, device
                                        ) -> Tuple[ControlNetModel, "DeltaEncoder"]:
    """
    ControlNetModel.from_unet initialises the new ControlNet branch FROM
    the frozen UNet's own encoder weights (the actual ControlNet
    technique — not a random init), so this needs the loaded unet, not
    just its config. Shared by ControlNetTrainer.__init__ and standalone
    inference so both build the identical architecture a saved
    checkpoint's state_dict expects.
    """
    controlnet = ControlNetModel.from_unet(
        unet, conditioning_channels=CONDITIONING_CHANNELS
    ).to(device)
    delta_encoder = DeltaEncoder(unet.config.cross_attention_dim).to(device)
    return controlnet, delta_encoder


def add_unet_lora(unet: UNet2DConditionModel, rank: int) -> None:
    """
    Attaches a LoRA adapter to the frozen UNet's attention projections
    (to_q/to_k/to_v/to_out.0 -- both self- and cross-attention blocks
    throughout the UNet, the standard target set for SD LoRA fine-tunes),
    in place. Call AFTER load_frozen_sd's unet.requires_grad_(False): PEFT's
    add_adapter marks only the new LoRA matrices trainable and leaves
    everything else's existing requires_grad=False alone, so ordering
    doesn't corrupt anything either way, but freeze-then-adapt is the
    convention diffusers' own LoRA training examples use.

    init_lora_weights="gaussian" is PEFT's standard LoRA init (A ~ small
    Gaussian, B = zero) -- the adapter contributes EXACTLY ZERO delta to
    the frozen weights until trained, the same "safe to add, learns its
    influence from nothing" property ControlNet's own zero convs have.
    That's what makes it safe to call this unconditionally on a checkpoint
    saved before LoRA existed too: with no saved LoRA weights to load, it
    just runs as a no-op adapter, identical to the pre-LoRA architecture.

    Shared by ControlNetTrainer.__init__, infer_single_image, and
    probe_delta_sensitivity so all three build the identical architecture
    a saved checkpoint's (possible) "unet_lora" state dict expects.

    Forces the new LoRA A/B matrices to fp32 regardless of the frozen
    UNet's own weight_dtype: PEFT constructs new adapter layers matching
    the dtype of the layer they wrap, so under --mixed_precision bf16 the
    LoRA params would otherwise get bf16 "master weights" for the
    optimizer/AdamW moment estimates -- inconsistent with how ControlNet
    and DeltaEncoder are already trained (fp32 master weights, with
    accelerator.autocast() handling the reduced-precision compute during
    the forward pass) and a real, if bf16-vs-fp16-forgiving, source of
    degraded optimizer precision if left as-is. autocast mixes dtypes
    within one forward pass by design, so fp32 LoRA weights sitting next
    to bf16 frozen UNet weights under the same autocast context is exactly
    the intended, supported combination -- not a mismatch to work around.
    """
    lora_config = LoraConfig(
        r=rank, lora_alpha=rank, init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.float()


def unfreeze_unet_up_blocks(unet: UNet2DConditionModel) -> List[str]:
    """
    Unfreezes every parameter under unet.up_blocks (the decoder / synthesis
    half) in place -- requires_grad=True and forced to fp32 for the same
    optimizer-precision reason as the LoRA matrices (see add_unet_lora).
    down_blocks and mid_block stay frozen: ControlNet is already a
    trainable parallel encoder initialised from those same weights, so
    the frozen half's job (feature extraction) is covered, while the
    up_blocks are where output texture/style is actually synthesised --
    the part a domain shift toward CARLA's rendered look has to move, and
    the part attention-only LoRA can't reach (ResNet convs, group norms).

    Call AFTER add_unet_lora: the up_blocks attention modules by then have
    PEFT's `.base_layer.` wrapper inserted, and this unfreezes those base
    weights too (harmless redundancy with the LoRA on the same layers --
    an over-parameterised update to one matrix, not an instability). Also
    after build_controlnet_and_delta_encoder's from_unet copy, which only
    reads down_blocks/mid_block and is untouched by any of this.

    Returns the full parameter names (unet.state_dict() keys) it unfroze,
    for the checkpoint to save/restore exactly that subset -- see
    ControlNetTrainer._checkpoint_dict / load_checkpoint.
    """
    names = []
    for name, param in unet.named_parameters():
        if name.startswith("up_blocks.") and "lora_" not in name:
            param.requires_grad_(True)
            param.data = param.data.float()
            names.append(name)
    return names


def sample_novel_view(vae: AutoencoderKL, unet: UNet2DConditionModel,
                       controlnet: ControlNetModel, delta_encoder: "DeltaEncoder",
                       noise_scheduler: DDPMScheduler, device, weight_dtype,
                       image_h: int, image_w: int,
                       cond_image: torch.Tensor, delta: torch.Tensor,
                       num_inference_steps: int = 30,
                       generator: Optional[torch.Generator] = None,
                       autocast_ctx=None,
                       guidance_scale: float = 1.0,
                       known_latents: Optional[torch.Tensor] = None,
                       known_mask: Optional[torch.Tensor] = None,
                       known_blend: float = 0.0) -> np.ndarray:
    """
    Full reverse-diffusion sampling loop, given already-loaded/frozen SD
    components and a trained controlnet + delta_encoder. Shared by
    ControlNetTrainer.generate (periodic sample images during training,
    wrapped in accelerator.autocast), infer_single_image (standalone
    inference on a real photo, no Accelerator needed at all), and
    probe_delta_sensitivity.

    Uses a fast inference scheduler (UniPCMultistepScheduler, swapped in
    from the training DDPMScheduler's config — the same substitution
    diffusers' own examples use between training and sampling).

    Classifier-free guidance (guidance_scale != 1.0): batches an
    unconditional pass (zeroed cond_image + delta_encoder.null_embed)
    together with the conditional one into a single controlnet/unet call
    per step (torch.cat on the batch dim, chunk the prediction back apart
    after), rather than two separate calls -- half the fixed per-step
    Python/dispatch overhead for the same total FLOPs. guidance_scale=1.0
    (the default, and what every pre-CFG caller still gets) skips all of
    this and runs exactly the old single-pass path -- only meaningful once
    the loaded controlnet/delta_encoder were actually trained with
    Config.cond_dropout_prob > 0 (see that field's comment); guiding
    against an untrained null branch produces garbage, not better
    tracking, so callers are expected to gate this on the checkpoint's own
    trained config, not just pass a number because it's available (see
    ControlNetTrainer.generate / infer_single_image / probe_delta_sensitivity).

    Known-region compositing (known_blend > 0, requires known_latents +
    known_mask): at every denoising step the NON-hole regions are replaced
    with the coarse render's own latents re-noised to that step, so only
    the holes are actually sampled freely -- the RePaint / blended-latent-
    diffusion trick, applied here because this task has something those
    methods have to guess at: an explicit, geometrically-derived mask of
    exactly which pixels are already known (CoarseRenderer's hole mask).

    The motivating measurement: across epochs 688-900 of job 63033664 the
    decoded samples scored 13.75 dB PSNR and, more tellingly, individual
    samples moved less than 0.1 dB over 213 epochs -- the model's output is
    converged and is NOT pixel-aligned with the target, even in regions
    where the conditioning already contains the correct reprojected pixels.
    Regenerating those regions through a diffusion prior can only lose
    fidelity that was already in hand. This pastes it back. It is
    inference-only -- no retraining, and it can be A/B'd against
    known_blend=0 in minutes via the cfg_sweep diagnostic, which also
    reports the coarse render's own PSNR as the do-nothing baseline.

    Returns (B, H, W, 3) uint8 RGB.
    """
    import contextlib
    if autocast_ctx is None:
        autocast_ctx = contextlib.nullcontext

    scheduler = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    scheduler.set_timesteps(num_inference_steps, device=device)

    if cond_image.dim() == 3:
        cond_image = cond_image.unsqueeze(0)
    if delta.dim() == 1:
        delta = delta.unsqueeze(0)
    cond_image = cond_image.to(device, dtype=weight_dtype)
    delta      = delta.to(device, dtype=torch.float32)
    B = cond_image.shape[0]

    with autocast_ctx():
        encoder_hidden_states = delta_encoder(delta)

    do_cfg = guidance_scale != 1.0
    if do_cfg:
        null_cond_image = torch.zeros_like(cond_image)
        null_embed = delta_encoder.null_embed.to(encoder_hidden_states.dtype).expand(B, -1, -1)
        cond_image_in = torch.cat([null_cond_image, cond_image], dim=0)
        encoder_hidden_states_in = torch.cat([null_embed, encoder_hidden_states], dim=0)
    else:
        cond_image_in = cond_image
        encoder_hidden_states_in = encoder_hidden_states

    latents = torch.randn(
        (B, unet.config.in_channels, image_h // 8, image_w // 8),
        generator=generator, device=device, dtype=weight_dtype,
    ) * scheduler.init_noise_sigma

    do_blend = known_blend > 0.0 and known_latents is not None and known_mask is not None
    if do_blend:
        known_latents = known_latents.to(device, dtype=latents.dtype)
        known_mask = known_mask.to(device, dtype=latents.dtype)

    for step_i, t in enumerate(scheduler.timesteps):
        latent_model_input = scheduler.scale_model_input(latents, t)
        model_input = (torch.cat([latent_model_input, latent_model_input], dim=0)
                       if do_cfg else latent_model_input)
        with autocast_ctx():
            down_res, mid_res = controlnet(
                model_input, t,
                encoder_hidden_states=encoder_hidden_states_in,
                controlnet_cond=cond_image_in,
                return_dict=False,
            )
            noise_pred = unet(
                model_input, t,
                encoder_hidden_states=encoder_hidden_states_in,
                down_block_additional_residuals=[
                    r.to(dtype=weight_dtype) for r in down_res
                ],
                mid_block_additional_residual=mid_res.to(dtype=weight_dtype),
                return_dict=False,
            )[0]
        if do_cfg:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        if do_blend:
            # Re-noise the known latents to the timestep `latents` is now at
            # (the NEXT one in the schedule, since step() already advanced),
            # so both sides of the paste live at the same noise level. On the
            # final step there is no next timestep and the clean coarse
            # latents go in directly, which is what makes the known regions
            # end up pixel-faithful rather than merely similar.
            if step_i + 1 < len(scheduler.timesteps):
                t_next = scheduler.timesteps[step_i + 1]
                anchor = noise_scheduler.add_noise(
                    known_latents,
                    torch.randn(known_latents.shape, generator=generator,
                                device=device, dtype=known_latents.dtype),
                    t_next,
                )
            else:
                anchor = known_latents
            # known_mask is soft (area-downsampled from the pixel-space hole
            # mask), so partially-known latent cells blend proportionally
            # instead of hard-edging along the mask boundary.
            w = known_mask * known_blend
            latents = latents * (1.0 - w) + anchor * w

    if getattr(vae, "prov_decoder", None) is not None:
        # 23 Nov: a provenance decoder hung on the autoencoder (prov_decoder.attach)
        # decodes with the conditioning image at full resolution. Without one,
        # this is SD's decoder exactly as before.
        from prov_decoder import decode_latents
        images = decode_latents(vae, latents, cond_image).float()
    else:
        images = vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]
    images = (images / 2 + 0.5).clamp(0, 1)
    images = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8)
    return images


# ─────────────────────────────────────────────────────────────────────────────
#  DECODED-SAMPLE SCORING
# ─────────────────────────────────────────────────────────────────────────────
# Why these exist: every judgment call in this project so far has come from a
# human looking at the sample grid, because val_noise_mse has repeatedly failed
# to track actual output quality (it missed job 62608581's regression entirely,
# and stayed flat across both the rank-16 plateau AND the rank-128 run that
# visibly improved the samples). A loss on noise in latent space is simply not
# the quantity being judged. These score the DECODED image against the real
# target -- the same thing the eye is comparing in the grid -- so that "did
# this run get better" becomes a number in training_history.json instead of a
# side-by-side squint. That is the actual bottleneck on iteration speed: a
# metric you can plot removes a human round-trip from every decision.


def _psnr_uint8(a: np.ndarray, b: np.ndarray) -> float:
    """Standard PSNR in dB between two HxWx3 uint8 images."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def _ssim_uint8(a: np.ndarray, b: np.ndarray) -> float:
    """
    Wang et al. SSIM (11x11 Gaussian window, sigma 1.5) on grayscale.
    Implemented on cv2, which is already a hard dependency of this project,
    rather than pulling in scikit-image -- the Sol conda env isn't known to
    have it, and a training run failing at the eval step because of a missing
    metrics package would be a particularly silly way to lose a day.
    """
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    ssim_map = (((2 * mu_xy + C1) * (2 * sig_xy + C2))
                / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2)))
    return float(ssim_map.mean())


def _masked_psnr_uint8(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """
    PSNR over only the pixels where `mask` (HxW bool) is True; None if the
    region is too small to mean anything.

    Why the split matters: the coarse render supplies real reprojected
    content OUTSIDE holes and a flat placeholder INSIDE them, so those two
    regions are asking completely different questions. Outside holes,
    pixel alignment with the target is genuinely expected and PSNR is a
    fair score -- it measures whether the model PRESERVED what it was
    handed (exactly what Config.lambda_recon's term is supposed to
    enforce, and which has never been checked in pixel space). Inside
    holes the model is inventing content that was never observed, where
    any pixel-wise metric is close to meaningless. A single whole-image
    PSNR averages those two together and tells you neither.
    """
    if int(mask.sum()) < 64:
        return None
    d = a.astype(np.float64)[mask] - b.astype(np.float64)[mask]
    mse = float(np.mean(d ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def _delta_degrees(delta_row) -> Tuple[float, float, float]:
    """
    (pitch_deg, yaw_deg, magnitude_deg) from one CameraMove.encode row
    [sin p, cos p, sin y, cos y, tx/S, ty/S, tz/S]. atan2, not asin, so it
    stays correct past +/-90 degrees instead of folding back on itself.
    Magnitude is the hypotenuse of the two angles -- one interpretable "how
    big is this camera move" number, which is the axis the current open
    question is about (quality holds on small deltas, degrades on large ones).
    """
    pitch = math.degrees(math.atan2(float(delta_row[0]), float(delta_row[1])))
    yaw = math.degrees(math.atan2(float(delta_row[2]), float(delta_row[3])))
    return pitch, yaw, math.hypot(pitch, yaw)


# ─────────────────────────────────────────────────────────────────────────────
#  CAMERA-DELTA ENCODER
# ─────────────────────────────────────────────────────────────────────────────
class DeltaEncoder(nn.Module):
    """
    Encodes the DELTA_DIM camera move (CameraMove.encode: pitch/yaw as
    sin/cos plus the translation) into a short sequence of tokens in
    the SD UNet's cross-attention space, replacing text-prompt
    conditioning entirely -- there's no prompt in this task, just a
    requested viewpoint change. n_tokens > 1 gives cross-attention a
    slightly richer signal than a single token; not a sensitive choice.
    """

    def __init__(self, cross_attention_dim: int, n_tokens: int = 4):
        super().__init__()
        self.n_tokens = n_tokens
        self.cross_attention_dim = cross_attention_dim
        self.net = nn.Sequential(
            nn.Linear(DELTA_DIM, 256),
            nn.SiLU(),
            nn.Linear(256, n_tokens * cross_attention_dim),
        )
        # Dedicated learned "no camera info" embedding for classifier-free-
        # guidance training/sampling (Config.cond_dropout_prob /
        # cfg_guidance_scale) -- deliberately NOT self.net's output for an
        # all-zero delta, which is itself a real, meaningful input ("hold
        # the camera still", already used elsewhere e.g. probe's "zero"
        # variant). Reusing it as the unconditional signal would teach the
        # model to confuse "don't move the camera" with "I have no idea,
        # just hallucinate freely" -- two very different things to condition
        # on. Zero-init: starts as a no-op, the same safe-add convention as
        # LoRA's B=0 and ControlNet's zero convs, and every place that loads
        # a "delta_encoder" state dict now uses strict=False so this new
        # param defaults in cleanly on a checkpoint saved before it existed.
        self.null_embed = nn.Parameter(torch.zeros(1, n_tokens, cross_attention_dim))

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        """delta: (B, DELTA_DIM) -> (B, n_tokens, cross_attention_dim)"""
        B = delta.shape[0]
        return self.net(delta).view(B, self.n_tokens, self.cross_attention_dim)


# ─────────────────────────────────────────────────────────────────────────────
#  CONDITIONING IMAGE
# ─────────────────────────────────────────────────────────────────────────────
def build_conditioning_image(coarse_uint8: np.ndarray, hole_uint8: np.ndarray,
                              seg_np: np.ndarray,
                              n_seg_classes: int = RefinementUNet.N_CATEGORIES
                              ) -> torch.Tensor:
    """
    Stack coarse RGB + hole mask + one-hot segmentation into the
    CONDITIONING_CHANNELS-channel image ControlNet is conditioned on.

    Kept in [0,1] throughout, NOT the [-1,1] range used for VAE-encoded
    images -- ControlNetModel's own small conditioning-image encoder
    (controlnet_cond_embedding) is the same one used for canny/pose/etc.
    conditioning images elsewhere in the ecosystem, which are [0,1] by
    convention (see diffusers' VaeImageProcessor(do_normalize=False) for
    control images).

    Returns (CONDITIONING_CHANNELS, H, W) float32.
    """
    coarse = torch.from_numpy(coarse_uint8.astype(np.float32) / 255.0).permute(2, 0, 1)
    hole   = torch.from_numpy(hole_uint8.astype(np.float32)).unsqueeze(0)
    onehot = np.zeros((n_seg_classes,) + seg_np.shape, dtype=np.float32)
    for c in range(n_seg_classes):
        onehot[c] = (seg_np == c).astype(np.float32)
    seg = torch.from_numpy(onehot)
    return torch.cat([coarse, hole, seg], dim=0)


@torch.no_grad()
def build_known_anchor(vae: AutoencoderKL, cond_image: torch.Tensor,
                        device, weight_dtype, latent_hw: Tuple[int, int]
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    (known_latents, known_mask) for sample_novel_view's known-region
    compositing, from the conditioning stack alone.

    known_latents is the coarse render encoded into SD's latent space using
    the distribution MEAN, not a sample: this is an anchor the denoiser is
    being pinned to, so the stochastic part of VAE encoding would only add
    noise to a quantity whose entire job is to be stable.

    known_mask is (1 - hole) area-downsampled to latent resolution, left
    SOFT on purpose -- a latent cell covering an 8x8 pixel block that is
    half hole and half known gets a proportional weight, which feathers the
    seam instead of stamping a hard 8-pixel-blocky boundary into the output.
    """
    coarse_rgb = (cond_image[:, 0:3] * 2.0 - 1.0).to(device, dtype=weight_dtype)
    latents = vae.encode(coarse_rgb).latent_dist.mean * vae.config.scaling_factor
    hole = cond_image[:, 3:4].to(device, dtype=torch.float32)
    known = 1.0 - F.interpolate(hole, size=latent_hw, mode="area")
    return latents, known


class VAELatentCache:
    """
    Caches the (mean, std) of the frozen VAE's encoded latent distribution
    for tgt_rgb and the coarse render, keyed by sample_name. A fresh
    sampled latent is re-derived from the cached (mean, std) on every call
    (mean + std * randn_like(mean) -- the exact formula
    DiagonalGaussianDistribution.sample() itself uses), which is cheap and
    preserves VAE encoding's normal stochastic-sampling regularization,
    while skipping the actual convolutional encoder forward pass that
    produced them. That forward pass was otherwise being repeated
    identically for the WHOLE dataset every single epoch despite the VAE
    being fully frozen and tgt_rgb/the coarse render never changing
    between epochs -- pure waste that scales with epoch count. Mirrors
    CoarseBatchBuilder's on-disk cache (same atomic-write pattern),
    kept separate because it's specific to a diffusion trainer with a
    VAE -- the GAN trainer has neither.

    "tgt" and "coarse" get separate cache directories, versioned
    differently on purpose: tgt_rgb never depends on CoarseRenderer, only
    on the VAE, so it's invalidated only by pretrained_model changing.
    coarse DOES depend on CoarseRenderer's output, so it's also
    invalidated by Config.coarse_cache_key() changing (the renderer version,
    plus the amodal completer's hash when there is one) -- otherwise a
    renderer change would silently serve stale coarse latents, and tying
    tgt's cache to the same version would needlessly throw away still-
    correct entries on every renderer change instead of only on a VAE
    change.
    """

    def __init__(self, base_dir, coarse_cache_version,
                 pretrained_model: str, use_cache: bool = True):
        self.use_cache = use_cache
        model_tag = pretrained_model.replace("/", "_")
        self.dirs = {
            "tgt":    Path(base_dir) / f"vae_latents_tgt_{model_tag}",
            "coarse": Path(base_dir) / f"vae_latents_coarse_v{coarse_cache_version}_{model_tag}",
        }
        if self.use_cache:
            for d in self.dirs.values():
                d.mkdir(parents=True, exist_ok=True)

    def cache_status(self) -> str:
        if not self.use_cache:
            return "DISABLED -- re-encoding tgt/coarse through the VAE every step"
        counts = {k: len(list(d.glob("*.npz"))) for k, d in self.dirs.items()}
        return (f"ENABLED at {self.dirs['tgt'].parent} "
                f"(tgt: {counts['tgt']} already cached, coarse: {counts['coarse']} already cached)")

    def _path(self, kind: str, sample_name: str) -> Path:
        return self.dirs[kind] / f"{sample_name}.npz"

    def _load(self, kind: str, sample_name: str):
        if not self.use_cache:
            return None
        path = self._path(kind, sample_name)
        if not path.exists():
            return None
        try:
            with np.load(path) as npz:
                return npz["mean"], npz["std"]
        except Exception as e:
            log.warning(f"VAE-latent cache read failed for {kind}/{sample_name}, "
                        f"recomputing: {e}")
            return None

    def _save(self, kind: str, sample_name: str, mean: np.ndarray, std: np.ndarray):
        if not self.use_cache:
            return
        path = self._path(kind, sample_name)
        tmp_path = path.with_suffix(unique_tmp_suffix(".npz"))
        try:
            np.savez_compressed(tmp_path, mean=mean, std=std)
            os.replace(tmp_path, path)
        except Exception as e:
            log.warning(f"VAE-latent cache write failed for {kind}/{sample_name}: {e}")
            tmp_path.unlink(missing_ok=True)

    def encode(self, vae: AutoencoderKL, images: torch.Tensor,
               sample_names: List[str], kind: str) -> torch.Tensor:
        """
        images: (B, 3, H, W) in [-1,1], already on the target device/dtype.
        Returns a freshly-sampled, scaled latent (B, 4, h, w) -- equivalent
        to vae.encode(images).latent_dist.sample() * vae.config.scaling_factor,
        just served from cache where possible instead of always recomputed.
        """
        B = images.shape[0]
        means, stds, miss_idx = [None] * B, [None] * B, []
        for i, name in enumerate(sample_names):
            cached = self._load(kind, name)
            if cached is None:
                miss_idx.append(i)
            else:
                means[i], stds[i] = cached

        if miss_idx:
            with torch.no_grad():
                dist = vae.encode(images[miss_idx]).latent_dist
                mean_batch = dist.mean.float().cpu().numpy()
                std_batch  = dist.std.float().cpu().numpy()
            for j, i in enumerate(miss_idx):
                means[i], stds[i] = mean_batch[j], std_batch[j]
                self._save(kind, sample_names[i], means[i], stds[i])

        mean_t = torch.from_numpy(np.stack(means)).to(images.device, dtype=torch.float32)
        std_t  = torch.from_numpy(np.stack(stds)).to(images.device, dtype=torch.float32)
        latents = mean_t + std_t * torch.randn_like(mean_t)
        return (latents * vae.config.scaling_factor).to(images.dtype)


# ─────────────────────────────────────────────────────────────────────────────
#  EMA (exponential moving average of the trainable weights)
# ─────────────────────────────────────────────────────────────────────────────
class EMATracker:
    """
    Exponential moving average over a fixed set of NAMED trainable
    parameters (ControlNet + DeltaEncoder + UNet LoRA + unfrozen
    up_blocks -- see ControlNetTrainer._ema_named_params), used only for
    generation/sampling (Config.ema_decay). Plain shadow tensors keyed by
    name, not a second copy of each nn.Module: the actual trainable set
    here spans three separate modules (controlnet, delta_encoder, and two
    disjoint slices of unet.named_parameters()), so a name->tensor dict is
    simpler to get right than keeping three diffusers.EMAModel instances
    in sync, and it survives a mid-run architecture change (e.g. a LoRA
    rank change on resume) without needing its own re-wiring -- update()
    just seeds any name it hasn't seen yet from that parameter's current
    value instead of erroring.

    update() must be called AFTER opt.step() every training step -- EMA
    tracks post-step weights, not pre-step ones. decay=0.9995 (the
    Config default) averages over roughly 1/(1-0.9995)=2000 steps.

    store_and_copy_to/restore swap the EMA shadow into the LIVE parameter
    tensors in place (p.data.copy_(...), never p.data = ...) specifically
    so this is safe to use on a torch.compile'd module: an in-place copy
    into the same Parameter/storage doesn't change the tensor identity or
    shape/dtype that compile's guards are keyed on, so it can't trigger an
    unwanted recompilation the way reassigning .data would risk.
    """

    def __init__(self, named_params: List[Tuple[str, torch.nn.Parameter]], decay: float):
        self.decay = decay
        self.shadow = {name: p.detach().clone().float() for name, p in named_params}
        self._backup: Optional[dict] = None

    @torch.no_grad()
    def update(self, named_params: List[Tuple[str, torch.nn.Parameter]]):
        d = self.decay
        for name, p in named_params:
            if name not in self.shadow:
                # A fresh param this shadow never tracked (e.g. a LoRA
                # rank change re-initialised the adapter on resume) --
                # seed from its current value rather than crash or
                # silently skip it forever.
                self.shadow[name] = p.detach().clone().float()
                continue
            self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def store_and_copy_to(self, named_params: List[Tuple[str, torch.nn.Parameter]]):
        """Swap EMA weights IN, remembering the live ones so restore() can undo it."""
        self._backup = {name: p.detach().clone() for name, p in named_params}
        for name, p in named_params:
            if name in self.shadow:
                p.data.copy_(self.shadow[name].to(p.dtype))

    @torch.no_grad()
    def restore(self, named_params: List[Tuple[str, torch.nn.Parameter]]):
        """Undo store_and_copy_to -- must be called before the next optimizer step."""
        if self._backup is None:
            return
        for name, p in named_params:
            if name in self._backup:
                p.data.copy_(self._backup[name])
        self._backup = None

    def state_dict(self) -> dict:
        return self.shadow

    def load_state_dict(self, sd: dict):
        self.shadow = {k: v.clone() for k, v in sd.items()}


def _apply_ema_shadow(shadow: dict, controlnet: ControlNetModel,
                       delta_encoder: "DeltaEncoder", unet: UNet2DConditionModel) -> str:
    """
    Copies a saved EMA shadow dict (see EMATracker / _ema_named_params's
    naming convention: "controlnet."/"delta_encoder."/"unet." prefixes)
    onto live modules' parameters in place, once, no restore needed --
    for standalone inference (infer_single_image / probe_delta_sensitivity),
    which build a fresh model per call rather than needing to swap back for
    a later training step. EMA weights are the whole point of tracking
    them (Config.ema_decay): a saved checkpoint's raw weights are a single,
    possibly mid-dropout-step snapshot (a plausible explanation for job
    62954391's one glitchy sample-grid output), while the EMA shadow
    averages that noise out -- strictly the better set of weights to
    sample from when both are available. Missing keys (e.g. a LoRA rank
    the shadow never tracked) are left at whatever was just loaded from
    the checkpoint's raw state dicts instead of erroring.
    """
    named = ([("controlnet." + n, p) for n, p in controlnet.named_parameters()]
             + [("delta_encoder." + n, p) for n, p in delta_encoder.named_parameters()]
             + [("unet." + n, p) for n, p in unet.named_parameters() if p.requires_grad])
    matched = 0
    with torch.no_grad():
        for name, p in named:
            if name in shadow:
                p.data.copy_(shadow[name].to(dtype=p.dtype, device=p.device))
                matched += 1
    # Report coverage rather than just returning. Skipping a missing key is the
    # right behaviour for a rank change, but it makes TOTAL naming drift look
    # exactly like success -- every key misses, nothing is copied, and the
    # caller cheerfully logs "applied EMA". An evaluation harness reporting
    # paper numbers cannot tell those apart without a count, and the
    # compositional backend's own _apply_ema_shadow verifies its shapes for
    # precisely this reason.
    total = len(named)
    if matched == 0:
        log.warning(
            f"EMA shadow matched NONE of the model's {total} trainable "
            f"parameters -- nothing was copied and the raw weights are in use. "
            f"This is naming drift between EMATracker._ema_named_params and "
            f"the rebuilt model, not a benign skip.")
        return f"NO-OP (0/{total} keys matched)"
    if matched < 0.5 * total:
        log.warning(f"EMA shadow matched only {matched}/{total} parameters -- "
                    f"most weights are raw. Check for naming drift.")
    return f"applied ({matched}/{total} keys)"


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINER
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
#  SHARED BY BOTH BACKENDS: flip-augmentation cache key, and what best.pt is
#  chosen by. pipeline2_compositional imports these, so the ControlNet
#  baseline and the compositional method are selected by the SAME code.
# ─────────────────────────────────────────────────────────────────────────────
# Appended to a sample's name for rows that flip augmentation mirrored, so
# VAELatentCache stores and serves a SEPARATE latent for the mirrored image
# instead of the unmirrored one -- the bug that blurred compositional job
# 63750583. One constant for both backends: they share the cache directory.
FLIP_KEY_SUFFIX = "__hflip"
# A cached latent and a fresh encode of the same image correlate at ~0.99+;
# an image and its mirror do not. Below this, training stops.
LATENT_CACHE_MIN_CORR = 0.9

# The matched best.pt rule (--best_metric vggp_sharp), identical to the
# compositional backend's SLConfig defaults (test_backends_smoke checks it).
SAMPLED_EVAL_IMAGES = 16          # fixed val subset ...
SAMPLED_EVAL_LARGE_FRAC = 0.5     # ... half of it the largest-|yaw| samples
SAMPLED_EVAL_STEPS = 20
BEST_SHARPNESS_FLOOR = 0.8

_LAPLACE = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


def laplacian_energy(img: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) in [-1,1] -> (B,) mean squared Laplacian of the luma.

    The standard focus measure: it is dominated by edges and fine texture,
    so blur drives it toward zero while leaving colour and layout alone --
    which is exactly the axis that PSNR and VGG distance get wrong."""
    y = (0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]).float()
    k = _LAPLACE.to(y.device, y.dtype).view(1, 1, 3, 3)
    return F.conv2d(y, k).pow(2).mean(dim=(1, 2, 3))


def sharpness_ratio(gen: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """(B,) Laplacian-energy ratio generated/target, clipped to [0, 2].

    1.0 = as sharp as the ground truth; a blurred output falls well below
    it. Clipped at 2 so a noisy output cannot buy its way out of a bad
    perceptual distance -- the gate below only ever penalises blur."""
    r = laplacian_energy(gen) / laplacian_energy(tgt).clamp(min=1e-8)
    return r.clamp(0.0, 2.0)


def selection_score(vggp: float, sharp: Optional[float], floor: float) -> float:
    """What best.pt is chosen by: vggp * max(1, floor / sharp).

    Neutral for a model at least `floor` as sharp as its targets; a
    proportional penalty below it. Needed because vggp on its own rated the
    visibly blurrier epoch-550 model of job 63750583 better than the sharp
    epoch-400 one. None/0 sharpness (older histories) falls back to vggp."""
    if not sharp or floor <= 0:
        return float(vggp)
    return float(vggp) * max(1.0, floor / max(float(sharp), 1e-6))


@torch.no_grad()
def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """a, b in [-1,1]."""
    mse = (a - b).pow(2).mean().clamp(min=1e-10)
    return float(10.0 * torch.log10(4.0 / mse))


def hflip_conditioning_rows(cond: torch.Tensor, target: torch.Tensor,
                            delta: torch.Tensor, names: List[str],
                            idx: torch.Tensor):
    """Mirror rows `idx` of a ControlNet batch about the image's vertical
    centreline. Returns NEW tensors (the DataLoader's buffers are reused with
    pin_memory + workers, so flipping in place could corrupt a queued batch).

      cond (B,12,H,W)  coarse RGB + hole + seg one-hot: all spatially
                       aligned, none a SIGNED horizontal quantity -> flip(-1)
      target           flip(-1)
      delta (B,7)      CameraMove.encode [sin p, cos p, sin y, cos y, tx/S,
                       ty/S, tz/S]: a mirror negates yaw and the sideways
                       translation only -> negate index 2 and index 4. cos y
                       is even in yaw and must NOT change.
      names            + FLIP_KEY_SUFFIX, so both cached latents of the row
                       ("tgt" and "coarse") are the mirrored images'.

    The same symmetry as the compositional backend's _flip_aug, which also
    mirrors its actor tokens. Involutive: applied twice it is the identity
    (apart from the name suffix)."""
    cond, target, delta = cond.clone(), target.clone(), delta.clone()
    names = list(names)
    cond[idx] = cond[idx].flip(-1)
    target[idx] = target[idx].flip(-1)
    delta[idx, 2] = -delta[idx, 2]
    delta[idx, 4] = -delta[idx, 4]
    for i in idx.tolist():
        names[i] = names[i] + FLIP_KEY_SUFFIX
    return cond, target, delta, names


# ─────────────────────────────────────────────────────────────────────────────
#  ACTOR-FOCUSED TRAINING, THE METHOD'S (2026-12-20, plan "C1 ATTRIBUTION")
# ─────────────────────────────────────────────────────────────────────────────
# The method trains with SLConfig.actor_loss_weight / actor_blank_p (its run
# names' _aw2_ab30); this baseline had neither, so the declared SceneLift -
# ControlNet lead could be the loss, not the conditioning. --actor_loss_weight /
# --actor_blank_p give ControlNet the SAME two terms: the same functions
# (pipeline2_compositional.actor_cell_map / blank_actor_regions) on the same
# boxes (extract_actor_assets with the method's recipe: the 24 nearest actors,
# people's boxes grown by the completer), at the same point of the step (after
# the flip, before the CFG drop; the loss and the recon term keep the original
# hole map). The boxes are training-only: no actor reaches the model, and
# validation, sampling and evaluation are unchanged.
ACTOR_FOCUS_MAX_ACTORS = 24      # pipeline2_compositional.sbatch GROUNDED=1: --max_actors 24
ACTOR_FOCUS_CROP = "whole"       # ACTOR_CROP=whole (the crops are not used; the boxes do not
                                 # depend on it, it keeps extract_actor_assets on A1's path)


class ActorFocusError(RuntimeError):
    """The actor boxes could not be built. Not swallowed by _built_batches:
    skipping such batches would quietly train without the actor terms."""


def actor_focus_slc():
    """The SLConfig whose box settings extract_actor_assets reads (the method's
    R1 recipe). Imported lazily: pipeline2_compositional imports this file."""
    import pipeline2_compositional as pcomp
    slc = pcomp.SLConfig()
    slc.max_actors = ACTOR_FOCUS_MAX_ACTORS
    slc.actor_crop = ACTOR_FOCUS_CROP
    return slc


def actor_boxes_for_batch(batch: dict, cfg: Config, renderer, slc,
                          cache: Optional[dict] = None) -> dict:
    """{tgt_box (B, A, 4) float32, class_id (B, A) int64, n_actors (B,) int64}
    for a collated CARLADataset batch, from each sample's SOURCE maps exactly
    as CompositionalTrainer._carla_assets builds them (the estimators' maps
    under --geometry estimated). `cache` (sample name -> one row) skips the
    completer for a sample seen before: the boxes are a pure function of the
    sample, so every epoch after the first reads them back."""
    import pipeline2_compositional as pcomp
    B = int(batch["src_rgb"].shape[0])
    A = int(slc.max_actors)
    box = np.zeros((B, A, 4), np.float32)
    cls = np.full((B, A), 2, np.int64)
    n = np.zeros((B,), np.int64)
    loaded = batch.get("src_maps_loaded")
    for i in range(B):
        name = batch["sample_name"][i]
        row = cache.get(name) if cache is not None else None
        if row is None:
            if loaded is not None and not bool(loaded[i]):
                raise ActorFocusError(
                    f"{name}: the source maps were not loaded (lean='cache'), so its actor "
                    f"boxes cannot be built. The actor terms need lean=True or full loading.")
            src = ((batch["src_rgb"][i].permute(1, 2, 0).numpy() + 1.0) * 127.5).astype(np.uint8)
            seg = batch["src_seg"][i, 0].numpy().astype(np.int32)
            inst = batch["src_instance"][i, 0].numpy().astype(np.int32)
            depth = batch["src_depth"][i, 0].numpy()
            move = CameraMove.decode(batch["delta"][i], cfg)
            a = pcomp.extract_actor_assets(src, seg, inst, depth, move, cfg, renderer, slc)
            row = (np.asarray(a["tgt_box"], np.float32), np.asarray(a["class_id"], np.int64),
                   int(a["n_actors"]))
            if cache is not None:
                cache[name] = row
        box[i], cls[i], n[i] = row
    return {"tgt_box": torch.from_numpy(box), "class_id": torch.from_numpy(cls),
            "n_actors": torch.from_numpy(n)}


def mirror_actor_boxes(actors: Optional[dict], idx: torch.Tensor) -> Optional[dict]:
    """The boxes of rows `idx` mirrored with their images (hflip_conditioning_rows):
    [x0, y0, x1, y1] -> [1 - x1, y0, 1 - x0, y1] for real actors only, as
    CompositionalTrainer._flip_aug does (a padded box stays all-zero). A new
    dict; None stays None."""
    if actors is None:
        return None
    out = {k: v.clone() for k, v in actors.items()}
    bx = out["tgt_box"][idx]
    A = bx.shape[1]
    valid = torch.arange(A)[None, :] < out["n_actors"][idx][:, None]
    mir = torch.stack([1.0 - bx[..., 2], bx[..., 1], 1.0 - bx[..., 0], bx[..., 3]], -1)
    out["tgt_box"][idx] = torch.where(valid[..., None], mir, bx)
    return out


class ControlNetTrainer:
    """
    Trains a ControlNet branch (+ DeltaEncoder) on top of a frozen,
    pretrained Stable Diffusion VAE + UNet. Standard DDPM noise-
    prediction objective (MSE between predicted and actual noise),
    NOT the pixel/perceptual/adversarial loss the old GAN trainer used
    -- diffusion models are trained differently, this isn't an
    oversight relative to that file.
    """

    def __init__(self, cfg: Config, data_dir: str, output_dir: str,
                 pretrained_model: str = DEFAULT_PRETRAINED_MODEL,
                 coarse_cache_dir: Optional[str] = None,
                 use_coarse_cache: bool = True,
                 mixed_precision: str = "no",
                 compile_model: bool = True,
                 unfreeze_up_blocks: bool = True,
                 use_ema: bool = True,
                 use_prefetch: bool = True,
                 lean_data: bool = False,
                 smoke_steps: Optional[int] = None,
                 psnr_patience: int = 0,
                 hole_weight_final: Optional[float] = None,
                 hole_weight_ramp_epochs: int = 100,
                 best_metric: str = "psnr",
                 hole_score_weight: float = 0.5,
                 flip_aug_p: float = 0.0,
                 sharpness_floor: float = BEST_SHARPNESS_FLOOR,
                 actor_loss_weight: float = 0.0,
                 actor_blank_p: float = 0.0):
        self.cfg = cfg
        # Horizontal-flip augmentation (hflip_conditioning_rows). 0 = off, the
        # previous behaviour. The v4 baseline runs 0.5, as the compositional
        # method does, so augmentation is not a difference between the two.
        self.flip_aug_p = float(flip_aug_p)
        # The method's actor-focused training (ACTOR_FOCUS_MAX_ACTORS above;
        # SLConfig.actor_loss_weight / actor_blank_p): 0 / 0 = off, every run
        # before 2026-12-20. Saved in the checkpoint; a resume may not change it.
        self.actor_loss_weight = float(actor_loss_weight or 0.0)
        self.actor_blank_p = float(actor_blank_p or 0.0)
        if self.actor_loss_weight < 0 or not 0.0 <= self.actor_blank_p <= 1.0:
            raise SystemExit("--actor_loss_weight must be >= 0 and --actor_blank_p a "
                             "probability (0-1)")
        self.actor_focus = self.actor_loss_weight > 0 or self.actor_blank_p > 0
        self._actor_boxes: dict = {}          # sample name -> its boxes (one row)
        self._actor_rows = [0, 0]             # this epoch: rows seen, rows blanked
        # See CARLADataset(lean="cache") -- skips the per-sample source maps
        # that only a coarse-cache MISS would need. Requires a warm cache.
        self.lean_data = lean_data
        # Pre-flight mode: run this many train/val batches, score one sample
        # grid, write nothing, return. See train().
        self.smoke_steps = smoke_steps
        # Scored epochs without a sample_psnr improvement before train() stops
        # on its own. 0 disables.
        self.psnr_patience = psnr_patience
        self._scored_since_gain = 0

        # ── DISOCCLUSION CURRICULUM ──────────────────────────────────────
        # Config.hole_pixel_weight (0.3) DOWN-weights the diffusion loss
        # inside holes, i.e. it explicitly instructs the model to care ~3x
        # LESS about disoccluded pixels. That was a defensible call for
        # reconstruction fidelity (the conditioning genuinely says less
        # there, so concentrating gradient on recoverable regions converges
        # faster) and it is documented as such in _diffusion_loss.
        #
        # But disoccluded pixels are precisely the regime that separates this
        # system from reconstruction methods: a multi-view 3DGS pipeline
        # observes those surfaces directly and never has to invent them,
        # whereas a single source photo at a 60-degree delta must. Training
        # that down-weights them is training the model to be worst at the one
        # thing the work claims. So: ramp the weight from `start` (the old
        # value, still correct early, while the easy co-visible structure is
        # being learned) to `final` (>1, actively prioritising the invented
        # regions once the easy part is in hand) over `ramp_epochs`.
        #
        # None keeps the old constant behaviour exactly.
        self.hole_weight_start = cfg.hole_pixel_weight
        self.hole_weight_final = hole_weight_final
        self.hole_weight_ramp_epochs = max(1, hole_weight_ramp_epochs)
        self._cur_hole_w = cfg.hole_pixel_weight
        self._ramp_epoch0: Optional[int] = None   # set on the first train() epoch

        # "best" selection axis. "psnr" = whole-image decoded PSNR (previous
        # behaviour). "provenance" = a blend of the co-visible and the
        # disoccluded scores, so a checkpoint cannot win by being good at the
        # easy majority of pixels alone -- which whole-image PSNR, dominated
        # by co-visible area, otherwise rewards. "vggp_sharp" = the
        # compositional backend's rule, on the same fixed 16-image val subset
        # (_sampled_eval): the one rule both sides of the baseline comparison
        # are selected by (2026-09-28).
        if best_metric not in ("psnr", "provenance", "vggp_sharp"):
            raise ValueError(f"best_metric must be 'psnr', 'provenance' or 'vggp_sharp', "
                             f"got {best_metric!r}")
        self.best_metric = best_metric
        self.hole_score_weight = hole_score_weight
        self.sharpness_floor = sharpness_floor
        self._sampled_eval_batches = None     # built on first use
        self.percep = None                    # VGG16 distance, loaded on first use
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pretrained_model = pretrained_model

        # mixed_precision defaults to "no" (plain fp32) here in code -- it
        # was the first-ever run of this file when this default was
        # chosen, and fp32 removes a whole class of reduced-precision
        # numerical-instability bugs while that was being confirmed. ~193k
        # steps in at fp32 with no instability, that's now done; pass
        # --mixed_precision bf16 (not fp16 -- bf16 shares fp32's exponent
        # range, so it doesn't have fp16's narrow-dynamic-range overflow/
        # underflow failure modes) for the memory/speed win. add_unet_lora
        # forces LoRA's own params to fp32 regardless of this setting, so
        # switching it doesn't quietly give LoRA specifically degraded
        # optimizer precision.
        self.accelerator = Accelerator(mixed_precision=mixed_precision)
        self.device = self.accelerator.device
        self.weight_dtype = {
            "no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
        }[self.accelerator.mixed_precision]

        log.info(f"Loading pretrained Stable Diffusion components from "
                 f"'{pretrained_model}' ...")
        self.vae, self.unet, self.noise_scheduler = load_frozen_sd(
            pretrained_model, self.device, self.weight_dtype
        )

        # Trainable: initialised FROM the frozen UNet's weights (the
        # actual ControlNet technique -- the conditioning encoder starts
        # as a copy of the UNet's own encoder, not random init), stays
        # fp32; accelerator.autocast() handles the mixed-precision
        # forward pass around it when mixed_precision != "no". MUST run
        # before add_unet_lora below: ControlNetModel.from_unet copies the
        # encoder's weights by matching state_dict key names, and PEFT's
        # LoRA injection renames exactly those keys (to_q.weight becomes
        # to_q.base_layer.weight, plus new lora_A/lora_B keys) -- doing
        # this after LoRA injection would silently break that copy (or
        # crash on a state_dict key mismatch), undermining the entire
        # point of ControlNet starting from real pretrained weights rather
        # than a random init.
        self.controlnet, self.delta_encoder = build_controlnet_and_delta_encoder(
            self.unet, self.device
        )

        # Trainable capacity INSIDE the otherwise-frozen UNet, on top of
        # ControlNet/DeltaEncoder above. Two levers, both post-from_unet:
        #  - LoRA on all attention projections (rank now 128, see
        #    Config.unet_lora_rank -- rank 16 plateaued over a 350-epoch run)
        #  - the whole up_blocks decoder unfrozen at a low LR (see
        #    unfreeze_unet_up_blocks / Config.unet_unfrozen_lr) -- attention
        #    LoRA alone can't reach the ResNet convs where texture/style is.
        add_unet_lora(self.unet, cfg.unet_lora_rank)
        if unfreeze_up_blocks:
            self.unet_unfrozen_names = unfreeze_unet_up_blocks(self.unet)
        else:
            self.unet_unfrozen_names = []
        # up_blocks base weights now also have requires_grad -- split the
        # two sets by name so each lands in its own optimizer param group.
        self.unet_lora_params = [p for n, p in self.unet.named_parameters()
                                 if p.requires_grad and "lora_" in n]
        unfrozen_set = set(self.unet_unfrozen_names)
        self.unet_unfrozen_params = [p for n, p in self.unet.named_parameters()
                                     if n in unfrozen_set]

        param_groups = [{
            "params": list(self.controlnet.parameters())
                      + list(self.delta_encoder.parameters())
                      + self.unet_lora_params,
            "lr": cfg.lr,
        }]
        if self.unet_unfrozen_params:
            param_groups.append({
                "params": self.unet_unfrozen_params,
                "lr": cfg.unet_unfrozen_lr,
                # weight_decay 0 on the pretrained up_blocks specifically:
                # AdamW's default 0.01 pulls weights toward zero, i.e. away
                # from the SD prior we're trying to adapt FROM, not toward.
                # The main group keeps the default (its params are trained
                # from scratch or near it, decay is fine there).
                "weight_decay": 0.0,
            })
        self.opt = torch.optim.AdamW(param_groups)
        # Closed-form (base_lr * f(epoch)) with a floor, NOT
        # ExponentialLR(gamma=cfg.lr_decay) -- see Config.cn_lr_decay /
        # cn_lr_min_frac for the full account, but in short: the old schedule
        # drove the LR to 1e-15 by epoch 450 and 1e-25 by epoch 900, so every
        # long run in this project's history spent most of its epochs not
        # actually training. LambdaLR is used rather than ExponentialLR
        # because its value depends only on the epoch index, so it survives a
        # resume identically whether or not opt.load_state_dict succeeded.
        # OWNED OUTRIGHT -- no torch.optim.lr_scheduler object at all, see
        # _lr_scale / _set_lr_for_epoch. This was a LambdaLR (itself a fix for
        # an ExponentialLR), and job 63230997 died on resume with
        # `KeyError: 'lr_lambdas'`: every checkpoint written before that fix
        # carries an ExponentialLR state dict, and LambdaLR.load_state_dict
        # pops a key those don't have. Both of this project's LR bugs are the
        # same bug underneath -- the live learning rate was a function of
        # accumulated scheduler OBJECT state rather than of the epoch index --
        # so the fix is to stop keeping LR state anywhere. lr = base *
        # max(decay**e, floor) is a pure function of one integer. Nothing to
        # serialise, nothing to restore, nothing to drift, and no third
        # scheduler-type migration to crash the next resume.
        self._base_lrs = [g["lr"] for g in self.opt.param_groups]
        self._lr_epoch_offset = 0     # set by load_checkpoint; see _lr_scale

        # Reuses the EXACT SAME scene-composition pipeline (and on-disk
        # coarse-render cache) as pipeline2_carla_v2.py's GAN Trainer --
        # a cache already populated by that trainer is directly reusable
        # here, since this stage doesn't depend on which refinement
        # model consumes its output. refinement_model=None: this is a
        # parts-only Pipeline2 (see its docstring), we don't want/need
        # RefinementUNet here at all.
        parts_pipeline = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
        self.coarse_builder = CoarseBatchBuilder(
            cfg, parts_pipeline, data_dir,
            cache_dir=coarse_cache_dir, use_cache=use_coarse_cache
        )
        # Reuses coarse_builder's already-resolved cache_dir as the parent
        # (same default-to-data_dir/_coarse_cache logic, no need to repeat
        # it) -- see VAELatentCache's docstring for why tgt/coarse are
        # versioned separately.
        self.vae_latent_cache = VAELatentCache(
            base_dir=self.coarse_builder.cache_dir,
            coarse_cache_version=cfg.coarse_cache_key(),
            pretrained_model=pretrained_model,
            use_cache=use_coarse_cache,
        )

        # lean=True is safe here specifically because this trainer reads the
        # skipped fields through exactly one call path (render_raw), which
        # raises a clear error rather than misbehaving if the cache ever misses.
        _lean = "cache" if lean_data else False
        # The actor terms build their boxes from the SOURCE maps, which
        # lean="cache" replaces with zeros: their train set loads them (lean=True
        # skips only the target-view maps). Validation never uses the boxes.
        _train_lean = (True if lean_data else False) if self.actor_focus else _lean
        train_ds = CARLADataset(data_dir, cfg, split="train", val_split=cfg.val_split,
                                lean=_train_lean)
        val_ds   = CARLADataset(data_dir, cfg, split="val",   val_split=cfg.val_split,
                                lean=_lean)
        self._actor_slc = actor_focus_slc() if self.actor_focus else None
        self._actor_renderer = CoarseRenderer(cfg) if self.actor_focus else None
        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=2, pin_memory=True
        )

        # Deliberately NOT passing train_loader/val_loader through
        # prepare(): its default device_placement=True would move every
        # tensor in each batch to GPU automatically, but CoarseBatchBuilder
        # needs plain CPU numpy arrays (.numpy() on a CUDA tensor raises)
        # for the scene-composition pipeline, and batches also carry
        # non-tensor fields (sample_name, actors_meta_json as lists of
        # strings) alongside the tensors. Device placement for the
        # tensors that actually need the GPU (cond_batch/target/delta) is
        # already explicit in _diffusion_loss, matching how the old GAN
        # Trainer in pipeline2_carla_v2.py handles the same batch shape.
        self.controlnet, self.delta_encoder, self.opt = self.accelerator.prepare(
            self.controlnet, self.delta_encoder, self.opt
        )

        # torch.compile both modules that run a forward pass every step:
        # ControlNet (fully trainable) and UNet (now partly trainable too --
        # LoRA + unfrozen up_blocks -- and its forward runs every step
        # regardless for gradients to reach ControlNet's injected
        # residuals). Must happen after add_unet_lora AND
        # unfreeze_unet_up_blocks (compiling, then structurally modifying or
        # flipping requires_grad afterward, would invalidate the traced
        # graph) and after accelerator.prepare(). mode="default", not
        # "reduce-overhead"/"max-autotune". Checkpoint save/load goes
        # through _unwrap_for_checkpoint (NOT bare accelerator.unwrap_model,
        # which does not strip torch.compile's _orig_mod prefix in this
        # torch/accelerate combo -- see that helper), so state dicts stay
        # portable across --no_compile either way.
        if compile_model:
            self.controlnet = torch.compile(self.controlnet, mode="default")
            self.unet       = torch.compile(self.unet, mode="default")

        self.history    = []
        self._best_val  = float("inf")
        self._best_psnr = float("-inf")

        # One worker: _build_batch is only ever called from this pool (see
        # _built_batches), so CoarseBatchBuilder's cache keeps seeing exactly
        # one caller at a time.
        self._prefetch_pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None

        # self.unet.parameters() now includes both the LoRA params and the
        # unfrozen up_blocks -- split all three out so this log doesn't
        # double-count them as both trainable and frozen.
        n_unet_lora     = sum(p.numel() for p in self.unet_lora_params)
        n_unet_unfrozen = sum(p.numel() for p in self.unet_unfrozen_params)
        n_trainable = (sum(p.numel() for p in self.controlnet.parameters())
                       + sum(p.numel() for p in self.delta_encoder.parameters())
                       + n_unet_lora + n_unet_unfrozen)
        n_frozen = (sum(p.numel() for p in self.vae.parameters())
                    + sum(p.numel() for p in self.unet.parameters())
                    - n_unet_lora - n_unet_unfrozen)
        log.info(f"ControlNetTrainer initialised | device={self.device} "
                 f"| mixed_precision={self.accelerator.mixed_precision} "
                 f"| train={len(train_ds)} | val={len(val_ds)}")
        log.info(f"Trainable: {n_trainable/1e6:.1f}M params (ControlNet + delta encoder "
                 f"+ {n_unet_lora/1e6:.1f}M UNet LoRA rank={self.cfg.unet_lora_rank} "
                 f"+ {n_unet_unfrozen/1e6:.1f}M unfrozen UNet up_blocks @ lr={self.cfg.unet_unfrozen_lr:g}) "
                 f"| Frozen: {n_frozen/1e6:.1f}M params (VAE + UNet down/mid base weights)")
        log.info(f"Coarse-render cache: {self.coarse_builder.cache_status()}")
        log.info(f"VAE-latent cache: {self.vae_latent_cache.cache_status()}")

        # EMA is built LAST, from whatever weights are currently live
        # (freshly-copied ControlNet, freshly-initialised LoRA, etc.) --
        # load_checkpoint re-seeds it from the just-loaded weights instead
        # if this run is resuming, so a stale pre-resume shadow is never
        # actually used. See EMATracker's docstring for why this is a
        # name->tensor dict rather than a second copy of each module.
        self.use_ema = use_ema
        self.ema = EMATracker(self._ema_named_params(), cfg.ema_decay) if use_ema else None
        log.info(f"EMA: {'enabled (decay=' + str(cfg.ema_decay) + ')' if use_ema else 'disabled (--no_ema)'}")
        log.info(f"Batch prefetch: {'enabled' if use_prefetch else 'disabled (--no_prefetch)'} "
                 f"| validate every {cfg.validate_every} epoch(s) "
                 f"| sample+score {cfg.eval_n_samples} val images every {cfg.save_every} epoch(s)")
        log.info(
            "Disocclusion curriculum: "
            + (f"hole weight {self.hole_weight_start:.2f} -> {hole_weight_final:.2f} "
               f"over {self.hole_weight_ramp_epochs} epochs"
               if hole_weight_final is not None else
               f"off (constant {self.hole_weight_start:.2f} -- DOWN-weights the "
               f"disoccluded regions this project's claim rests on)")
            + f" | best.pt selected on: {best_metric}"
            + (f" (hole weight {hole_score_weight})" if best_metric == "provenance" else "")
            + (f" (sampled VGG distance x max(1, {sharpness_floor} / sharpness) on "
               f"{SAMPLED_EVAL_IMAGES} fixed val images, {SAMPLED_EVAL_STEPS} steps -- the "
               f"compositional backend's rule)" if best_metric == "vggp_sharp" else "")
        )
        log.info(f"Flip augmentation: {'p=' + str(self.flip_aug_p) if self.flip_aug_p > 0 else 'off'} "
                 f"| latent-cache check: first batch of every epoch")
        log.info(f"Lean data loading: {'ENABLED' if lean_data else 'off'} "
                 f"| plateau abort: {str(psnr_patience) + ' scored epochs' if psnr_patience else 'off'}"
                 + (f" | SMOKE TEST: {smoke_steps} step(s), no checkpoints" if smoke_steps else ""))
        if self.actor_focus:
            log.info(f"Actor-focused training (the method's): loss weight "
                     f"x{1 + self.actor_loss_weight:g} on actor cells | one actor's box blanked "
                     f"in the conditioning image on {100 * self.actor_blank_p:.0f}% of rows | "
                     f"boxes of the {ACTOR_FOCUS_MAX_ACTORS} nearest actors "
                     f"(train set loads its source maps: lean={_train_lean!r})")

    def _lr_scale(self, epoch: int) -> float:
        """
        Multiplier on each param group's base LR for `epoch` (1-indexed).

        `_lr_epoch_offset` sets the schedule's ORIGIN, and it is the whole
        reason this is not just `decay ** epoch`. A resume at epoch 901 with
        the schedule tied to the absolute epoch index lands on
        0.995**900 = 0.011, i.e. below cn_lr_min_frac, so the run is pinned at
        the 10% floor (1.5e-5) from its first step to its last and never sees
        the high-LR phase the schedule exists to provide. But epochs 1-900 of
        this project were trained under the BROKEN ExponentialLR, at learning
        rates that reached 1e-25 -- the weights did not move, so those epochs
        did not happen in any sense the schedule should respect. Counting them
        would be inheriting a decay earned by training that never occurred.
        See load_checkpoint's `lr_schedule_origin`.
        """
        e = max(0, epoch - 1 + self._lr_epoch_offset)
        return max(self.cfg.cn_lr_decay ** e, self.cfg.cn_lr_min_frac)

    def _set_lr_for_epoch(self, epoch: int) -> List[float]:
        """Apply the schedule for `epoch` and return the resulting LRs."""
        scale = self._lr_scale(epoch)
        lrs = []
        for group, base in zip(self.opt.param_groups, self._base_lrs):
            group["lr"] = base * scale
            lrs.append(group["lr"])
        return lrs

    def _hole_weight_for_epoch(self, epoch: int) -> float:
        """
        Linear ramp from hole_weight_start to hole_weight_final over
        hole_weight_ramp_epochs, counted from this run's FIRST epoch (same
        reasoning as _lr_scale's schedule origin: the absolute epoch index is
        inflated by epochs trained at a dead LR, so it cannot anchor a
        curriculum either). Returns the constant start value when no final
        weight was requested.
        """
        if self.hole_weight_final is None:
            return self.hole_weight_start
        if self._ramp_epoch0 is None:
            self._ramp_epoch0 = epoch
        prog = min(1.0, max(0.0, (epoch - self._ramp_epoch0) / self.hole_weight_ramp_epochs))
        return self.hole_weight_start + prog * (self.hole_weight_final - self.hole_weight_start)

    def _ema_named_params(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """
        The exact trainable set EMA tracks, freshly re-derived from the
        live modules each call (cheap: just iterating named_parameters()
        and filtering, negligible next to a forward/backward pass) rather
        than cached once -- so it stays correct across a resume that
        changes shapes (e.g. a LoRA rank change re-initialises those
        params under the same names). Uses _unwrap_for_checkpoint so this
        reaches the real underlying parameters regardless of torch.compile
        wrapping, same as checkpoint save/load does.
        """
        named = ([("controlnet." + n, p)
                  for n, p in self._unwrap_for_checkpoint(self.controlnet).named_parameters()]
                 + [("delta_encoder." + n, p)
                    for n, p in self._unwrap_for_checkpoint(self.delta_encoder).named_parameters()])
        unfrozen_set = set(self.unet_unfrozen_names)
        for n, p in self._unwrap_for_checkpoint(self.unet).named_parameters():
            if p.requires_grad and ("lora_" in n or n in unfrozen_set):
                named.append(("unet." + n, p))
        return named

    # ── batch building ──────────────────────────────────────────────────
    def _build_batch(self, batch: dict
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        """
        Returns (cond_batch (B, CONDITIONING_CHANNELS, H, W) in [0,1],
        target (B, 3, H, W) in [-1,1] ready for VAE encoding,
        delta (B, 5), sample_names (len B) -- the last is the VAE-latent
        cache key, see VAELatentCache).
        """
        B = batch["src_rgb"].shape[0]
        cond_list = []
        for i in range(B):
            coarse, hole, seg_np = self.coarse_builder.render_raw(batch, i)
            cond_list.append(build_conditioning_image(coarse, hole, seg_np))
        cond_batch = torch.stack(cond_list, dim=0)
        target = batch["tgt_rgb"]        # already (B,3,H,W) in [-1,1]
        delta  = batch["delta"]          # (B,5)
        return cond_batch, target, delta, batch["sample_name"]

    def _build_train_batch(self, batch: dict):
        """_build_batch plus the actor boxes (None unless the actor terms are
        on): the TRAINING batch, the one _built_batches prefetches."""
        actors = None
        if self.actor_focus:
            try:
                actors = actor_boxes_for_batch(batch, self.cfg, self._actor_renderer,
                                               self._actor_slc, cache=self._actor_boxes)
            except ActorFocusError:
                raise
            except Exception as e:
                raise ActorFocusError(f"actor boxes failed: {type(e).__name__}: {e}") from e
        return self._build_batch(batch) + (actors,)

    def _diffusion_loss(self, cond_batch: torch.Tensor, target: torch.Tensor,
                         delta: torch.Tensor, sample_names: List[str],
                         apply_cond_dropout: bool = True,
                         actors: Optional[dict] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        apply_cond_dropout=False is what validate() passes, and it matters:
        with it left on (as it was for job 63033664's first 190 epochs),
        validation randomly hid the conditioning from 10% of val samples too,
        which (a) inflated val_total_loss by ~0.01 and added variance to a
        metric that was already noisy, and (b) made it incomparable to every
        pre-CFG run. The concrete damage: `_best_val` resumed from the
        pre-CFG epoch-450 checkpoint was on the OLD (uncontaminated) scale,
        so the inflated new numbers could never beat it and maybe_save_best
        fired ZERO times in 190 epochs -- best.pt silently stayed a pre-CFG
        model. Dropout is a training-time regularizer for learning the null
        branch; validation should measure the conditional model, which is
        the thing actually being deployed.
        """
        target     = target.to(self.device, dtype=self.weight_dtype)
        cond_batch = cond_batch.to(self.device, dtype=self.weight_dtype)
        delta      = delta.to(self.device, dtype=torch.float32)

        with torch.no_grad():
            # Both encodes go through vae_latent_cache instead of a raw
            # vae.encode(...).sample() call -- tgt_rgb and the coarse render
            # are IDENTICAL every time this sample_name is seen again (the
            # VAE is frozen, CoarseRenderer's output is cached and
            # deterministic-per-sample already), so re-running the actual
            # convolutional encoder for both, every batch, every epoch, was
            # pure waste. See VAELatentCache's docstring.
            latents = self.vae_latent_cache.encode(self.vae, target, sample_names, "tgt")

            # Coarse conditioning encoded into the SAME latent space, so the
            # reconstruction term below can compare like-for-like instead of
            # needing a second VAE decode (expensive, and unreliable this far
            # into a noisy single-step x0 estimate anyway -- see below).
            coarse_rgb = cond_batch[:, 0:3] * 2.0 - 1.0   # [0,1] -> [-1,1] for the VAE
            coarse_latents = self.vae_latent_cache.encode(self.vae, coarse_rgb, sample_names, "coarse")

        # --actor_blank_p (the method's SLConfig.actor_blank_p, its own
        # function): one actor's box of the MODEL'S conditioning image becomes a
        # hole labelled with its class. cond_batch itself stays for the hole
        # weights, the recon term and the latent cache, as in the method's
        # _anchor_loss. Training only.
        cond_seen = cond_batch
        if apply_cond_dropout and actors is not None and self.actor_blank_p > 0:
            from pipeline2_compositional import blank_actor_regions
            cond_seen, n_blank = blank_actor_regions(cond_batch, actors, self.actor_blank_p)
            self._actor_rows[1] += n_blank
        if actors is not None:
            self._actor_rows[0] += int(cond_batch.shape[0])

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (bsz,), device=latents.device
        ).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        with self.accelerator.autocast():
            encoder_hidden_states = self.delta_encoder(delta)

            # Classifier-free-guidance training (Config.cond_dropout_prob):
            # per-sample, with this probability, replace BOTH conditioning
            # inputs with a fixed "no information" signal -- cond_batch's
            # null is plain zero (idiomatic for ControlNet: its zero-conv
            # design already makes a zero input residual close to its own
            # "no guidance" concept), delta's null is the DEDICATED learned
            # delta_encoder.null_embed, not delta_encoder(zero) (an all-zero
            # delta is a real, already-meaningful input -- see null_embed's
            # comment). Only the model's INPUT changes here; the loss
            # TARGET (the real added noise) is unaffected -- that's how CFG
            # training works, the unconditional branch is trained on the
            # same denoising objective, just without being shown the
            # conditioning. See the `weight`/`recon_weight` overrides below
            # for the two places dropped-out rows DO need special handling.
            drop = None
            if apply_cond_dropout and self.cfg.cond_dropout_prob > 0:
                drop = torch.rand(bsz, device=self.device) < self.cfg.cond_dropout_prob
                if drop.any():
                    cond_for_model = torch.where(
                        drop.view(-1, 1, 1, 1), torch.zeros_like(cond_seen), cond_seen
                    )
                    null = self._unwrap_for_checkpoint(self.delta_encoder).null_embed.to(
                        encoder_hidden_states.dtype
                    ).expand(bsz, -1, -1)
                    encoder_hidden_states = torch.where(
                        drop.view(-1, 1, 1), null, encoder_hidden_states
                    )
                else:
                    cond_for_model = cond_seen
            else:
                cond_for_model = cond_seen

            down_res, mid_res = self.controlnet(
                noisy_latents, timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=cond_for_model,
                return_dict=False,
            )
            model_pred = self.unet(
                noisy_latents, timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=[
                    r.to(dtype=self.weight_dtype) for r in down_res
                ],
                mid_block_additional_residual=mid_res.to(dtype=self.weight_dtype),
                return_dict=False,
            )[0]

            # Match whatever objective this scheduler/base model was
            # actually trained with -- most SD1.x checkpoints predict
            # noise directly ("epsilon"), but some derivatives use
            # v-prediction, so this is checked rather than assumed.
            pred_type = self.noise_scheduler.config.prediction_type
            if pred_type == "epsilon":
                target_pred = noise
            elif pred_type == "v_prediction":
                target_pred = self.noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unsupported noise_scheduler.prediction_type: {pred_type}")

            # Hole-region down-weighting, mirroring the GAN's pixel loss
            # (Config.hole_pixel_weight -- same reasoning applies here: it's
            # not that the target is unknown in a hole (the target latent is
            # always a real, fully-rendered CARLA frame), it's that cond_batch
            # gives the network far less to go on there than in geometry-
            # backed regions (see CoarseRenderer.render: holes get a flat
            # placeholder, not real projected content). A plain uniform MSE
            # spends equal gradient hallucinating that unconstrained majority
            # of the frame as it does on the foreground/partial-background
            # pixels the conditioning can actually pin down. Down-weighting
            # holes lets training pressure concentrate on what's recoverable
            # instead of splitting it evenly with what mostly isn't -- job
            # 62512716's 130-epoch run plateaued at epoch 90 with samples
            # still dominated by generic hallucinated background rather than
            # scene-specific reconstruction, which is what this targets.
            hole = cond_batch[:, 3:4]  # (B,1,H,W), already binary 0/1 -- from the REAL
                                       # cond_batch regardless of dropout above: hole
                                       # down-weighting encodes how much the (real)
                                       # conditioning tells the network per-region, which
                                       # is a property of the true geometry, not of
                                       # whether this particular step happened to hide it.
            hole_lat = F.interpolate(hole.float(), size=noise.shape[-2:], mode="area")
            known_lat = 1.0 - hole_lat
            # Scheduled, not fixed -- see _hole_weight_for_epoch and the
            # DISOCCLUSION CURRICULUM note in __init__. self._cur_hole_w is
            # set once per epoch by train().
            weight = known_lat + self._cur_hole_w * hole_lat
            if actors is not None and self.actor_loss_weight > 0:
                # --actor_loss_weight (the method's SLConfig.actor_loss_weight,
                # its own cell map): cells an actor's target box touches count
                # (1 + w) times, BEFORE the renormalisation below, as in the
                # method's _anchor_loss: the background gives up the difference.
                from pipeline2_compositional import actor_cell_map
                weight = weight * (1.0 + self.actor_loss_weight * actor_cell_map(
                    actors, noise.shape[-2:]).to(weight.device))
            # Renormalise to mean 1. Without this, ramping the hole weight
            # from 0.3 to >1 silently scales the whole noise loss up, which
            # (a) changes the effective learning rate mid-run and (b) makes
            # train_noise_mse incomparable across the curriculum -- and those
            # curves are read directly to judge every run here. Normalising
            # keeps the ramp a pure REDISTRIBUTION of gradient between
            # co-visible and disoccluded regions, which is what it is meant
            # to be, rather than a disguised LR change.
            weight = weight / weight.mean().clamp(min=1e-6)
            if drop is not None and drop.any():
                # A dropped-out row was shown NO conditioning anywhere, not
                # just in its holes -- hole-downweighting that row from the
                # (hidden) real geometry would be internally inconsistent.
                # Fall back to uniform weighting for those rows only; other
                # rows are untouched.
                weight = torch.where(drop.view(-1, 1, 1, 1), torch.ones_like(weight), weight)

            noise_loss = (weight * (model_pred.float() - target_pred.float()) ** 2).mean()

            # Direct conditioning-reconstruction loss, on top of noise_loss.
            # Rationale: job 62557453 (the hole-reweighted run) cut
            # noise_mse a lot, but epoch140's samples are still near-
            # identical to epoch30's and epoch130's for the same validation
            # inputs -- the same building silhouettes and palm-tree
            # placement recur across 110 epochs and now a changed loss too.
            # That's the signature of a shortcut: the network can lower an
            # averaged-over-everything noise loss by matching broad
            # statistics without the ControlNet branch actually being forced
            # to reproduce the specific non-hole pixels it was given. This
            # term forces that directly instead of hoping the noise loss
            # implies it: decode the model's implied x0 estimate at this
            # timestep (closed form from model_pred; both epsilon and
            # v-prediction handled) and penalize it against the coarse
            # conditioning's own latent, restricted to non-hole locations --
            # the only place the coarse image is claiming to be correct.
            alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(latents.device)
            alpha_t = alphas_cumprod[timesteps].float().view(-1, 1, 1, 1)
            sqrt_alpha_t           = alpha_t.clamp(min=1e-4).sqrt()
            sqrt_one_minus_alpha_t = (1.0 - alpha_t).clamp(min=1e-4).sqrt()

            if pred_type == "epsilon":
                pred_x0 = (noisy_latents.float() - sqrt_one_minus_alpha_t * model_pred.float()) / sqrt_alpha_t
            else:
                pred_x0 = sqrt_alpha_t * noisy_latents.float() - sqrt_one_minus_alpha_t * model_pred.float()

            # A single-step x0 estimate is only meaningful at low noise
            # (sqrt_alpha_t near 1); near t=T it's dominated by whatever
            # model_pred's own error is, divided by a near-zero number.
            # Weight by alpha_t so this term mostly speaks at timesteps
            # where its "ground truth" (the coarse latent) is a fair
            # comparison, instead of injecting large noisy gradients exactly
            # where the estimate is least trustworthy.
            recon_weight = known_lat * alpha_t
            if drop is not None and drop.any():
                # A dropped-out row was given no coarse content to work
                # from, so forcing its x0 estimate to match the (hidden)
                # coarse latent would push the "unconditional" branch to
                # secretly memorize specific content it was never shown --
                # directly undermining the point of training it. Zero this
                # term out for those rows entirely; noise_loss above still
                # trains them (that's the actual unconditional objective).
                recon_weight = recon_weight * (~drop).float().view(-1, 1, 1, 1)
            recon_loss = ((pred_x0 - coarse_latents.float()) ** 2 * recon_weight).sum() \
                         / (recon_weight.sum() * pred_x0.shape[1] + 1e-8)

            # lambda_recon is a first guess, not a tuned value -- there's no
            # precedent for this term's natural scale like hole_pixel_weight
            # had. train_epoch/validate log noise_mse and recon_mse
            # separately (not just their sum) specifically so this can be
            # recalibrated from real numbers next round, rather than
            # repeating the unlogged-loss-term mistake from the earlier GAN
            # discriminator-collapse debugging.
            loss = noise_loss + self.cfg.lambda_recon * recon_loss

        return loss, noise_loss.detach(), recon_loss.detach()

    # ── train / validate ────────────────────────────────────────────────
    def _built_batches(self):
        """
        Yields (built_batch_or_None, seconds_the_main_loop_blocked) for every
        batch in train_loader, running _build_batch ONE BATCH AHEAD on a
        worker thread so its work overlaps the current batch's GPU step
        instead of serializing in front of it.

        _build_batch is entirely CPU/disk work -- a coarse-render cache read
        per sample plus building the 12-channel conditioning stack, whose
        one-hot segmentation expansion alone allocates 8 x H x W floats per
        sample -- and it runs in the MAIN process (not the DataLoader's
        workers, which can't do it: CoarseBatchBuilder needs the collated
        CPU batch). So every step the GPU sat idle through it. numpy, cv2
        and file I/O all release the GIL, so a single worker thread is real
        overlap here, not just interleaving.

        Exactly one thread ever calls _build_batch (the pool has one worker
        and the main loop only waits on futures), so CoarseBatchBuilder's
        on-disk cache sees no new concurrency.

        The yielded wait time is the diagnostic that matters: once prefetch
        is winning it goes to ~0, and if it DOESN'T, that says CPU-side batch
        building is a genuine bottleneck worth attacking further (more
        workers, or caching the one-hot stack itself) rather than guessing.
        """
        loader_iter = iter(self.train_loader)

        def _safe_build(raw):
            try:
                return self._build_train_batch(raw)
            except ActorFocusError:
                raise                  # never train on without the declared actor terms
            except Exception as e:
                log.warning(f"coarse render failed: {e}")
                return None

        if self._prefetch_pool is None:
            for raw in loader_iter:
                t0 = time.perf_counter()
                built = _safe_build(raw)
                yield built, time.perf_counter() - t0
            return

        future = None
        for raw in loader_iter:
            if future is None:                       # prime the pipeline
                future = self._prefetch_pool.submit(_safe_build, raw)
                continue
            t0 = time.perf_counter()
            built = future.result()
            waited = time.perf_counter() - t0
            future = self._prefetch_pool.submit(_safe_build, raw)
            yield built, waited
        if future is not None:                       # drain the last one
            t0 = time.perf_counter()
            built = future.result()
            yield built, time.perf_counter() - t0

    def train_epoch(self, epoch: int) -> dict:
        self.controlnet.train()
        self.delta_encoder.train()
        self.unet.train()   # base weights stay frozen; only affects the LoRA adapter
        total_loss, total_noise, total_recon, n_batches = 0.0, 0.0, 0.0, 0
        t_epoch0, t_wait, t_step = time.perf_counter(), 0.0, 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for batch_idx, (built, waited) in enumerate(self._built_batches()):
            t_wait += waited
            if built is None:
                continue
            cond_batch, target, delta, sample_names, actors = built
            if self.flip_aug_p > 0:
                m = torch.rand(cond_batch.shape[0]) < self.flip_aug_p
                if bool(m.any()):
                    cond_batch, target, delta, sample_names = hflip_conditioning_rows(
                        cond_batch, target, delta, sample_names,
                        m.nonzero(as_tuple=True)[0])
                    # the actor boxes mirror with their rows (the method's _flip_aug)
                    actors = mirror_actor_boxes(actors, m.nonzero(as_tuple=True)[0])
            if n_batches == 0:
                # Once per epoch, before the step: every cached latent this
                # batch is served must be the latent of the image it is paired
                # with. Catches a flip (or any later augmentation) that forgot
                # to re-key the cache -- compositional job 63750583's bug.
                worst = self._check_latent_cache(cond_batch, target, sample_names)
                log.info(f"  latent-cache check: consistent (min corr {worst:.3f})")

            t0 = time.perf_counter()
            loss, noise_mse, recon_mse = self._diffusion_loss(cond_batch, target, delta, sample_names,
                                                              actors=actors)

            self.opt.zero_grad()
            self.accelerator.backward(loss)
            self.accelerator.clip_grad_norm_(
                list(self.controlnet.parameters()) + list(self.delta_encoder.parameters())
                + self.unet_lora_params + self.unet_unfrozen_params,
                1.0
            )
            self.opt.step()
            if self.use_ema:
                self.ema.update(self._ema_named_params())

            # .item() forces the CUDA sync, so it has to be INSIDE the timed
            # window or t_step would just measure kernel-launch time and the
            # GPU work would land in the next iteration's wait instead.
            loss_v, noise_v, recon_v = loss.item(), noise_mse.item(), recon_mse.item()
            t_step += time.perf_counter() - t0

            total_loss  += loss_v
            total_noise += noise_v
            total_recon += recon_v
            n_batches   += 1

            if self.smoke_steps and n_batches >= self.smoke_steps:
                log.info(f"  [smoke] stopping train epoch after {n_batches} step(s)")
                break

            if batch_idx % 20 == 0:
                log.info(f"  Epoch {epoch} [{batch_idx}/{len(self.train_loader)}] "
                         f"loss={loss_v:.4f} noise_mse={noise_v:.4f} "
                         f"recon_mse={recon_v:.4f}")

        n = max(n_batches, 1)
        mins = (time.perf_counter() - t_epoch0) / 60.0
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        # The live LR is logged every epoch because its absence is exactly how
        # this project spent hundreds of epochs training at ~1e-20 without
        # noticing -- see Config.cn_lr_decay. A flat loss curve and a dead
        # optimizer look identical from the outside unless you print this.
        lrs = [g["lr"] for g in self.opt.param_groups]
        log.info(f"  Timing: {mins:.2f} min/epoch | {t_step/60:.2f} min GPU step "
                 f"| {t_wait/60:.2f} min blocked on batch building "
                 f"(prefetch {'on' if self._prefetch_pool else 'off'}) "
                 f"| peak GPU mem {peak_gb:.1f} GB of 80 "
                 f"| lr {' / '.join(f'{v:.2e}' for v in lrs)}"
                 f"| hole_w {self._cur_hole_w:.2f}")
        actor_stats = {}
        if self.actor_focus:
            seen, blanked = self._actor_rows
            actor_stats = {"actor_rows_blanked": round(blanked / max(seen, 1), 4),
                           "actor_boxes_cached": len(self._actor_boxes)}
            log.info(f"  Actor terms: {blanked}/{seen} rows had an actor blanked "
                     f"({100 * actor_stats['actor_rows_blanked']:.1f}%; the declared p "
                     f"{self.actor_blank_p:g}, less the rows with no person or vehicle) | "
                     f"boxes cached for {len(self._actor_boxes)} samples")
            self._actor_rows = [0, 0]
        return {"train_total_loss": total_loss / n,
                "lr": lrs[0],
                # Logged so the disocclusion curriculum's position is visible
                # in training_history.json alongside sample_psnr_hole, which
                # is the metric it is supposed to move.
                "hole_weight": round(float(self._cur_hole_w), 4),
                "train_noise_mse":  total_noise / n,
                "train_recon_mse":  total_recon / n,
                # Logged into training_history.json on purpose: "how long does
                # an epoch take and where does it go" has been guessed at from
                # SLURM wall-clock deltas up to now, which can't separate
                # staging from training or CPU stalls from GPU work. peak_gpu_gb
                # is what decides whether --batch_size can go back to 8.
                "epoch_minutes":    round(mins, 3),
                "gpu_step_minutes": round(t_step / 60.0, 3),
                "build_wait_minutes": round(t_wait / 60.0, 3),
                "peak_gpu_gb":      round(peak_gb, 2),
                **actor_stats}

    @torch.no_grad()
    def validate(self) -> dict:
        self.controlnet.eval()
        self.delta_encoder.eval()
        self.unet.eval()
        total_loss, total_noise, total_recon, n_batches = 0.0, 0.0, 0.0, 0

        for batch in self.val_loader:
            try:
                cond_batch, target, delta, sample_names = self._build_batch(batch)
            except Exception:
                continue
            loss, noise_mse, recon_mse = self._diffusion_loss(
                cond_batch, target, delta, sample_names, apply_cond_dropout=False
            )
            total_loss  += loss.item()
            total_noise += noise_mse.item()
            total_recon += recon_mse.item()
            n_batches   += 1

            if self.smoke_steps and n_batches >= self.smoke_steps:
                break

        n = max(n_batches, 1)
        return {"val_total_loss": total_loss / n,
                "val_noise_mse":  total_noise / n,
                "val_recon_mse":  total_recon / n}

    # ── sampling (used for both periodic sample images and `infer`) ────
    @torch.no_grad()
    def generate(self, cond_image: torch.Tensor, delta: torch.Tensor,
                 num_inference_steps: int = 30,
                 generator: Optional[torch.Generator] = None) -> np.ndarray:
        """Thin wrapper around the shared sample_novel_view — see its
        docstring for the actual sampling-loop details. Samples from the
        EMA shadow weights when available (swapped in for the duration of
        this call, then restored -- see EMATracker), not the raw
        currently-optimized ones train_epoch/validate use, and only
        applies classifier-free guidance if this run is actually training
        under Config.cond_dropout_prob > 0 (guiding against an untrained
        null branch produces garbage, not better tracking). Returns
        (B, H, W, 3) uint8 RGB."""
        controlnet    = self.accelerator.unwrap_model(self.controlnet).eval()
        delta_encoder = self.accelerator.unwrap_model(self.delta_encoder).eval()
        guidance_scale = self.cfg.cfg_guidance_scale if self.cfg.cond_dropout_prob > 0 else 1.0

        known_latents = known_mask = None
        if self.cfg.known_blend > 0:
            known_latents, known_mask = build_known_anchor(
                self.vae, cond_image, self.device, self.weight_dtype,
                (self.cfg.image_h // 8, self.cfg.image_w // 8),
            )

        ema_params = self._ema_named_params() if self.use_ema else None
        if ema_params:
            self.ema.store_and_copy_to(ema_params)
        try:
            return sample_novel_view(
                self.vae, self.unet, controlnet, delta_encoder, self.noise_scheduler,
                self.device, self.weight_dtype, self.cfg.image_h, self.cfg.image_w,
                cond_image, delta, num_inference_steps, generator,
                autocast_ctx=self.accelerator.autocast,
                guidance_scale=guidance_scale,
                known_latents=known_latents, known_mask=known_mask,
                known_blend=self.cfg.known_blend,
            )
        finally:
            if ema_params:
                self.ema.restore(ema_params)

    @torch.no_grad()
    def _check_latent_cache(self, cond_batch: torch.Tensor, target: torch.Tensor,
                            names: List[str]) -> float:
        """Re-encode this batch's targets AND coarse renders fresh and
        correlate them with what VAELatentCache serves for the same names.
        Raises on any mismatch; returns the worst correlation.

        The compositional backend's guard, extended to the "coarse" latents
        this backend also caches. It checks the RESULT, not any particular
        augmentation, so it also covers one added later without re-keying
        the cache. Cost: two VAE encodes of one batch per epoch."""
        worst, bad = 1.0, []
        for kind, imgs in (("tgt", target), ("coarse", cond_batch[:, 0:3] * 2.0 - 1.0)):
            imgs = imgs.to(self.device, self.weight_dtype)
            fresh = (self.vae.encode(imgs).latent_dist.mean
                     * self.vae.config.scaling_factor).float()
            served = self.vae_latent_cache.encode(self.vae, imgs, list(names), kind).float()
            a = fresh.flatten(1) - fresh.flatten(1).mean(1, keepdim=True)
            b = served.flatten(1) - served.flatten(1).mean(1, keepdim=True)
            corr = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-8)
            worst = min(worst, float(corr.min()))
            bad += [(kind, names[i], round(float(corr[i]), 3)) for i in range(len(names))
                    if float(corr[i]) < LATENT_CACHE_MIN_CORR]
        if bad:
            raise RuntimeError(
                f"VAE-latent cache is serving latents that do not match the images "
                f"they are paired with: {bad}. Some augmentation changed the target "
                f"or the conditioning without changing its cache key -- the bug that "
                f"blurred compositional job 63750583. Re-key the cache (see "
                f"hflip_conditioning_rows / FLIP_KEY_SUFFIX) before training.")
        return worst

    def _build_sampled_eval_set(self, want: int) -> list:
        """The FIXED subset the vggp_sharp rule scores: the first N validation
        samples plus the largest-|yaw| ones -- chosen exactly as the
        compositional backend's _build_sampled_eval_set chooses them (same
        dataset order, same tie-break), so both backends are selected on the
        SAME images. Returns [(cond, tgt, delta, group)] batches."""
        from torch.utils.data import default_collate
        ds = self.val_loader.dataset
        want = min(want, len(ds))
        n_large = int(round(want * SAMPLED_EVAL_LARGE_FRAC))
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
                         f"{max(sel):.1f} deg): "
                         f"{[Path(ds.samples[k]).name for k in std_idx + large_idx]}")
        out = []
        bs = max(1, self.cfg.batch_size)
        for group, idx in (("std", std_idx), ("large", large_idx)):
            for j in range(0, len(idx), bs):
                try:
                    batch = default_collate([ds[k] for k in idx[j:j + bs]])
                    cond, tgt, delta, _names = self._build_batch(batch)
                except Exception as e:
                    log.warning(f"  sampled eval: skipped a {group} batch ({e})")
                    continue
                out.append((cond, tgt, delta, group))
        return out

    @torch.no_grad()
    def _sampled_eval(self, n_images: int = SAMPLED_EVAL_IMAGES) -> dict:
        """What --best_metric vggp_sharp selects on, computed as the
        compositional backend computes it: this model's own sampler (EMA,
        its CFG, SAMPLED_EVAL_STEPS steps, seed 1234) on the fixed subset,
        scored with the VGG16 feature distance (sampled_vggp -- NOT LPIPS),
        the Laplacian sharpness ratio and PSNR, overall and split into the
        std / large-turn halves. Same key names as the compositional
        history, so the two runs can be read side by side."""
        if self._sampled_eval_batches is None:
            self._sampled_eval_batches = self._build_sampled_eval_set(n_images)
        if not self._sampled_eval_batches:
            return {}
        if self.percep is None:
            self.percep = PerceptualLoss(device=str(self.device))
        tot = [0.0, 0.0, 0.0, 0]
        part = {"std": [0.0, 0.0, 0.0, 0], "large": [0.0, 0.0, 0.0, 0]}
        for cond, tgt, delta, group in self._sampled_eval_batches:
            g = torch.Generator(device=self.device).manual_seed(1234)
            gen = np.asarray(self.generate(cond, delta, num_inference_steps=SAMPLED_EVAL_STEPS,
                                           generator=g))          # (n,H,W,3) uint8
            img = (torch.from_numpy(gen).permute(0, 3, 1, 2).float()
                   .div(127.5).sub(1.0).to(self.device))
            t = tgt.to(self.device).float()
            b = img.shape[0]
            ps = sum(psnr(img[i:i + 1], t[i:i + 1]) for i in range(b))
            vg = float(self.percep(img, t)) * b
            sh = float(sharpness_ratio(img, t).sum())
            for acc in (tot, part[group]):
                acc[0] += ps
                acc[1] += vg
                acc[2] += sh
                acc[3] += b
        n = max(tot[3], 1)
        out = {"sampled_psnr": tot[0] / n, "sampled_vggp": tot[1] / n,
               "sampled_sharp": tot[2] / n}
        for g, (ps, vg, sh, k) in part.items():
            if k:
                out.update({f"sampled_psnr_{g}": ps / k, f"sampled_vggp_{g}": vg / k,
                            f"sampled_sharp_{g}": sh / k})
        out["sampled_selection"] = selection_score(out["sampled_vggp"], out["sampled_sharp"],
                                                   self.sharpness_floor)
        log.info(f"  Sampled eval (best.pt rule vggp_sharp, n={tot[3]}): "
                 f"vggp {out['sampled_vggp']:.4f} | sharp {out['sampled_sharp']:.3f} "
                 f"| psnr {out['sampled_psnr']:.2f} dB | selection "
                 f"{out['sampled_selection']:.4f} (lower is better)"
                 + "".join(f" | {g}: vggp {out[f'sampled_vggp_{g}']:.4f} "
                           f"sharp {out[f'sampled_sharp_{g}']:.3f}"
                           for g in ("std", "large") if f"sampled_vggp_{g}" in out))
        return out

    def save_sample_images(self, epoch: int, n_samples: Optional[int] = None,
                            num_inference_steps: int = 30) -> dict:
        """
        Save the visual comparison grid (source | coarse | generated | target)
        AND score the generated images against the real target.

        The scoring is the point of the return value. Every judgment call in
        this project has so far come from a human comparing columns 3 and 4 of
        this grid by eye, because val_noise_mse doesn't track output quality
        (see the module docstring). PSNR/SSIM on the DECODED image vs the
        target measures the same thing the eye is comparing, on a FIXED,
        deterministic set of validation samples (val_loader is shuffle=False,
        sampling seed pinned to 0), so it's paired across epochs and across
        runs. Per-sample values are kept next to the means, each with its
        camera-delta magnitude in degrees, because the open question is
        specifically whether quality survives a LARGER camera move -- a mean
        alone would average away exactly the split being investigated, which
        is why the small/large-delta medians are broken out too.
        """
        n_samples = n_samples or self.cfg.eval_n_samples
        out_dir = self.output_dir / "samples"
        out_dir.mkdir(exist_ok=True)

        # val_loader's batch is only cfg.batch_size wide, so pull as many
        # batches as it takes to reach n_samples -- always the same leading
        # samples of the val split, since it never shuffles.
        srcs, conds, targets, deltas, got = [], [], [], [], 0
        for batch in self.val_loader:
            try:
                cond_batch, target, delta, _names = self._build_batch(batch)
            except Exception as e:
                log.warning(f"save_sample_images: coarse render failed: {e}")
                break
            take = min(n_samples - got, cond_batch.shape[0])
            srcs.append(batch["src_rgb"][:take])
            conds.append(cond_batch[:take])
            targets.append(target[:take])
            deltas.append(delta[:take])
            got += take
            if got >= n_samples:
                break
        if got == 0:
            return {}

        src = torch.cat(srcs, dim=0)
        cond_batch = torch.cat(conds, dim=0)
        target = torch.cat(targets, dim=0)
        delta = torch.cat(deltas, dim=0)

        gen = torch.Generator(device=self.device).manual_seed(0)
        generated = self.generate(cond_batch, delta,
                                   num_inference_steps=num_inference_steps,
                                   generator=gen)   # (n, H, W, 3) uint8

        def to_uint8(t):
            return ((t.cpu().permute(1, 2, 0).numpy() + 1.0)
                     / 2.0 * 255).clip(0, 255).astype(np.uint8)

        coarse_rgb = cond_batch[:, :3]   # first 3 conditioning channels, [0,1]
        rows, psnrs, ssims, mags = [], [], [], []
        coarse_psnrs, known_psnrs, hole_psnrs = [], [], []
        for i in range(got):
            tgt_img = to_uint8(target[i])
            psnrs.append(_psnr_uint8(generated[i], tgt_img))
            ssims.append(_ssim_uint8(generated[i], tgt_img))
            mags.append(_delta_degrees(delta[i])[2])
            coarse_img = (coarse_rgb[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

            # The do-nothing baseline: how well does the COARSE RENDER
            # alone already match the target? Never measured before, and it
            # is the number that says whether the diffusion stage is adding
            # fidelity or destroying fidelity it was handed. Split the
            # model's own score the same way -- hole vs known -- because
            # those regions are answering different questions (see
            # _masked_psnr_uint8).
            hole_np = cond_batch[i, 3].numpy() > 0.5
            known_np = ~hole_np
            coarse_psnrs.append(_masked_psnr_uint8(coarse_img, tgt_img, known_np))
            known_psnrs.append(_masked_psnr_uint8(generated[i], tgt_img, known_np))
            hole_psnrs.append(_masked_psnr_uint8(generated[i], tgt_img, hole_np))

            rows.append(np.concatenate([to_uint8(src[i]), coarse_img,
                                        generated[i], tgt_img], axis=1))

        grid = np.concatenate(rows, axis=0)
        save_path = out_dir / f"epoch_{epoch:04d}.png"
        cv2.imwrite(str(save_path), grid[:, :, ::-1])

        # Median split on the delta magnitudes of these fixed samples -- the
        # same split every epoch, so "small" and "large" mean the same
        # samples every time and the two series are directly comparable
        # over training even though each side only has ~n/2 samples.
        med = float(np.median(mags))
        small = [p for p, m in zip(psnrs, mags) if m <= med]
        large = [p for p, m in zip(psnrs, mags) if m > med]
        def _mean(vals):
            vals = [v for v in vals if v is not None]
            return round(float(np.mean(vals)), 3) if vals else None

        metrics = {
            "sample_psnr": round(float(np.mean(psnrs)), 3),
            "sample_ssim": round(float(np.mean(ssims)), 4),
            "sample_psnr_small_delta": round(float(np.mean(small)), 3) if small else None,
            "sample_psnr_large_delta": round(float(np.mean(large)), 3) if large else None,
            # The three numbers that say WHERE the fidelity is won or lost.
            "sample_psnr_known":  _mean(known_psnrs),   # model, non-hole regions
            "sample_psnr_hole":   _mean(hole_psnrs),    # model, hallucinated regions
            "coarse_psnr_known":  _mean(coarse_psnrs),  # do-nothing baseline, non-hole
            "sample_psnr_each": [round(v, 2) for v in psnrs],
            "sample_ssim_each": [round(v, 4) for v in ssims],
            "sample_delta_deg": [round(v, 1) for v in mags],
        }
        log.info(f"  Sample images saved: {save_path}")
        log.info(f"  Sample quality (decoded vs target, n={got}): "
                 f"PSNR={metrics['sample_psnr']:.2f} dB "
                 f"| SSIM={metrics['sample_ssim']:.4f} "
                 f"| delta magnitudes {metrics['sample_delta_deg']}")
        log.info(f"  Fidelity split: model-in-known={metrics['sample_psnr_known']} dB "
                 f"vs COARSE-in-known={metrics['coarse_psnr_known']} dB "
                 f"(model below coarse here = the diffusion stage is destroying "
                 f"fidelity it was handed -> try Config.known_blend) "
                 f"| model-in-holes={metrics['sample_psnr_hole']} dB")
        return metrics

    # ── checkpointing ───────────────────────────────────────────────────
    def _unwrap_for_checkpoint(self, model):
        """
        accelerator.unwrap_model() alone does NOT strip torch.compile's
        OptimizedModule wrapper in this accelerate/torch combination -- job
        62665574 crashed exactly on this, in load_checkpoint: state_dict
        keys saved without a prefix don't match a still-wrapped
        OptimizedModule, which requires "_orig_mod." prepended to every
        key. Checkpoints need to stay in the unprefixed, uncompiled key
        format regardless of whether torch.compile happens to be on for a
        given run -- one saved with compile on has to resume correctly
        under --no_compile and vice versa -- so this strips _orig_mod
        explicitly rather than assuming unwrap_model already did.
        """
        model = self.accelerator.unwrap_model(model)
        return getattr(model, "_orig_mod", model)

    def _checkpoint_dict(self, epoch: int, metrics: dict,
                          include_optimizer: bool = True) -> dict:
        """
        include_optimizer=False is what best.pt uses. AdamW keeps two moment
        tensors per trainable param, so for this run's 898M trainable params
        the optimizer state alone is ~7GB of the ~9GB checkpoint -- and
        best.pt exists to be LOADED for inference/probe/lora_stats, none of
        which touch it. Dropping it takes best.pt from ~9GB to ~2GB, which
        is both a faster write and a lot less traffic to a /scratch that has
        already corrupted checkpoints once during an outage. Resuming from a
        best.pt still works: load_checkpoint treats a missing "opt" the same
        way it already treats a mismatched one -- fresh optimizer state,
        logged, self-corrects within a few steps.
        """
        unet_sd = self._unwrap_for_checkpoint(self.unet).state_dict()
        return {
            "epoch":            epoch,
            "controlnet":       self._unwrap_for_checkpoint(self.controlnet).state_dict(),
            "delta_encoder":    self._unwrap_for_checkpoint(self.delta_encoder).state_dict(),
            # Only the LoRA matrices, not the whole (mostly frozen) UNet --
            # get_peft_model_state_dict filters to just the adapter, same
            # size-saving spirit as ControlNet-only checkpoints vs a full
            # SD .pth.
            "unet_lora":        get_peft_model_state_dict(self._unwrap_for_checkpoint(self.unet)),
            # The unfrozen up_blocks base weights, if any -- just that
            # subset of the UNet state dict, keyed exactly as
            # unfreeze_unet_up_blocks returned. Empty dict when
            # --no_unfreeze_up_blocks. This is the big one size-wise
            # (~hundreds of MB); _prune_old_checkpoints keeping only the
            # last 3 is what keeps that bounded.
            "unet_unfrozen":    {n: unet_sd[n] for n in self.unet_unfrozen_names},
            # EMA shadow (see EMATracker), None when --no_ema. Its keys
            # ("controlnet."/"delta_encoder."/"unet." prefixes) are a
            # separate namespace from the dicts above, not a duplicate of
            # them -- see _apply_ema_shadow for how standalone inference
            # consumes this.
            "ema":              self.ema.state_dict() if self.use_ema else None,
            "opt":              self.opt.state_dict() if include_optimizer else None,
            # The LR schedule is a closed form over the epoch index (see
            # _lr_scale), so there is no scheduler state to save -- only which
            # epoch the schedule was counting from, recorded for forensics.
            "lr_epoch_offset":  self._lr_epoch_offset,
            "history":          self.history,
            "best_val":         self._best_val,
            "best_psnr":        self._best_psnr,
            # WHICH axis best_psnr is on. Without this, switching
            # --best_metric between runs silently compares numbers from two
            # different scales -- the identical failure as job 63033664's
            # contaminated val_total_loss, where maybe_save_best fired zero
            # times in 190 epochs because the resumed bar was on another
            # scale. load_checkpoint resets the bar when this disagrees.
            "best_metric":      self.best_metric,
            "metrics":          metrics,
            "pretrained_model": self.pretrained_model,
            "config":           self.cfg.__dict__,
            # 2026-12-20: the method's actor terms (0 / 0 = off, as every
            # checkpoint without this key). load_checkpoint refuses a change.
            "actor_focus":      self._actor_focus_record(),
        }

    def _actor_focus_record(self) -> dict:
        return {"actor_loss_weight": self.actor_loss_weight,
                "actor_blank_p": self.actor_blank_p,
                "max_actors": ACTOR_FOCUS_MAX_ACTORS if self.actor_focus else 0}

    def _atomic_torch_save(self, obj, path: Path):
        """
        torch.save() writes directly to `path` with no temp-file/rename
        step, so a failure mid-write can leave a truncated, unreadable
        file sitting at the real checkpoint path -- exactly what job
        62707108 hit: a disk write failure on /scratch ("basic_ios::clear:
        iostream error", then a corrupted zip-position mismatch while
        torch tried to clean up) during a routine checkpoint save. Same
        temp-file + os.replace pattern CoarseBatchBuilder/VAELatentCache's
        caches already use elsewhere in this project: write to a sibling
        temp path, atomically rename into place only on success. Re-raises
        on failure rather than swallowing it -- a checkpoint that failed
        to save is something the run needs to stop and surface, not paper
        over.
        """
        tmp_path = path.with_suffix(f".tmp{os.getpid()}.pt")
        try:
            torch.save(obj, tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    def _prune_old_checkpoints(self, keep_last: int = 3):
        """
        Deletes periodic checkpoint_epochNNNN.pt files beyond the most
        recent `keep_last`, never touching best.pt. Added for the same
        job as _atomic_torch_save above: save_every=2 across 300+ epochs
        and several training phases, LoRA checkpoints now also carrying
        the adapter weights, and this whole project's earlier GAN-era and
        ControlNet-era checkpoints never being cleaned up, is the likely
        reason /scratch ran out of room in the first place. Only called
        AFTER a successful save (from save_checkpoint below), so a failed
        save never triggers deleting otherwise-good history.
        """
        ckpts = sorted(self.output_dir.glob("checkpoint_epoch*.pt"))
        for old in (ckpts[:-keep_last] if keep_last > 0 else ckpts):
            try:
                old.unlink()
            except OSError as e:
                log.warning(f"Could not prune old checkpoint {old}: {e}")

    def save_checkpoint(self, epoch: int, metrics: dict):
        """Routine checkpoint for resuming later. Does NOT track "best" --
        see maybe_save_best, called every epoch regardless of --save_every
        (see pipeline2_carla_v2.py's Trainer for why: a genuinely-best
        epoch landing between save_every intervals was silently lost
        there until that was fixed -- this trainer starts with the fix
        already in place instead of needing to relearn it)."""
        path = self.output_dir / f"checkpoint_epoch{epoch:04d}.pt"
        self._atomic_torch_save(self._checkpoint_dict(epoch, metrics), path)
        log.info(f"  Checkpoint saved: {path}")
        self._prune_old_checkpoints()

    def maybe_save_best(self, epoch: int, metrics: dict) -> bool:
        """
        "Best" is now decided by decoded-sample PSNR against the real target
        (save_sample_images), NOT val_total_loss.

        Why the change: this project's entire history is loss and output
        quality diverging. val_total_loss missed job 62608581's visible
        regression, stayed flat through 200 epochs of rank-16 LoRA that
        produced nothing, and stayed flat again through the rank-128 run
        whose samples visibly improved. A best.pt selected on it is
        selecting on a number nobody trusts enough to act on -- and in job
        63033664 it was worse than useless: contaminated val numbers meant
        it fired ZERO times in 190 epochs, so best.pt silently stayed a
        pre-CFG model while the run got better. PSNR on the decoded sample
        is the same comparison the sample grid is judged by, so best.pt now
        means "the checkpoint whose output actually looked closest to the
        target", which is what anyone loading it for infer/probe wants.

        Consequence: only epochs that ran sampling can claim best (the
        criterion has to be comparable between candidates, so val-only
        epochs are skipped rather than judged on a different axis).
        val_total_loss is still recorded in every checkpoint for reference.
        """
        psnr = self._selection_score(metrics)
        if psnr is None or psnr <= self._best_psnr:
            return False
        self._best_psnr = psnr
        best_path = self.output_dir / "best.pt"
        self._atomic_torch_save(
            self._checkpoint_dict(epoch, metrics, include_optimizer=False), best_path
        )
        shown = (f"selection={-psnr:.4f}, lower is better" if self.best_metric == "vggp_sharp"
                 else f"score={psnr:.2f} dB")
        log.info(f"  -> New best checkpoint saved ({self.best_metric} {shown}"
                 + (f", known={metrics.get('sample_psnr_known')} "
                    f"hole={metrics.get('sample_psnr_hole')}"
                    if self.best_metric == "provenance" else "")
                 + f", ssim={metrics.get('sample_ssim', float('nan'))}, epoch={epoch})")
        return True

    def _selection_score(self, metrics: dict) -> Optional[float]:
        """
        The scalar `best.pt` is chosen by.

        "psnr" is whole-image decoded PSNR -- previous behaviour, and fine as
        long as the claim is whole-image fidelity. It is NOT fine for a claim
        about disocclusion: co-visible pixels are the large majority of every
        frame at these camera deltas, so whole-image PSNR is essentially a
        co-visible score, and a checkpoint that got materially better at
        inventing occluded content while giving up a little sharpness on
        reprojected content would be rejected by it.

        "provenance" blends the two provenance strata explicitly, so the
        selector values the invented regions at `hole_score_weight` regardless
        of how small a fraction of the frame they occupy. Falls back to
        whole-image PSNR when a sample has no hole pixels at all (small
        deltas can produce none), so the criterion never silently becomes
        undefined mid-run.
        """
        if self.best_metric == "vggp_sharp":
            # Lower is better for this rule; negated so "higher wins" holds
            # for every axis this class compares.
            vggp = metrics.get("sampled_vggp")
            if vggp is None:
                return None
            return -selection_score(vggp, metrics.get("sampled_sharp"), self.sharpness_floor)
        if self.best_metric == "psnr":
            return metrics.get("sample_psnr")
        known = metrics.get("sample_psnr_known")
        hole  = metrics.get("sample_psnr_hole")
        if known is None or hole is None:
            return metrics.get("sample_psnr")
        w = self.hole_score_weight
        return (1.0 - w) * float(known) + w * float(hole)

    def load_checkpoint(self, path: str, lr_schedule_origin: str = "run") -> int:
        """Loads controlnet/delta_encoder/optimizer/history state.
        Returns the epoch to resume FROM (i.e. next epoch to run).

        lr_schedule_origin:
          "run"    -- (default) the LR schedule restarts from full base LR at
                      this run's first epoch. Correct here because the epoch
                      counter being resumed is inflated by hundreds of epochs
                      trained at a dead LR (see _lr_scale / Config.cn_lr_decay).
          "global" -- the schedule follows the absolute epoch index, i.e. a
                      resume at epoch 901 starts already decayed (and, at
                      0.995**900, already clamped to the cn_lr_min_frac floor).
                      The literal behaviour the old scheduler state-dict
                      restore was reaching for. Kept as an escape hatch.

        NOTHING in here may raise on a checkpoint that is merely OLD. Three
        separate resume crashes in this project (mismatched optimizer param
        groups, a corrupted /scratch write, and job 63230997's
        `KeyError: 'lr_lambdas'` from a scheduler type change) were all the
        same shape: a run that had already paid ~55 min of data staging died
        restoring state that was reconstructible from scratch in seconds. Only
        the ControlNet weights are load-bearing enough to be fatal; everything
        else warns and rebuilds.
        """
        ckpt = torch.load(path, map_location=self.device)
        # Not a merely-OLD checkpoint (those have no completer and resume
        # fine without one): a different front-end changes every coarse
        # render, so the run would continue on other inputs than it began.
        check_resume_frontend(self.cfg, ckpt.get("config"), path)
        # Nor the actor terms (2026-12-20): they change the training loss. A
        # checkpoint without the key trained with both off; read with getattr,
        # so a trainer object without them (test_amodal_completer's stand-in)
        # counts as both off too.
        saved = ckpt.get("actor_focus") or {}
        mine = {k: float(getattr(self, k, 0.0) or 0.0)
                for k in ("actor_loss_weight", "actor_blank_p")}
        if any(abs(float(saved.get(k, 0.0) or 0.0) - mine[k]) > 1e-9
               for k in ("actor_loss_weight", "actor_blank_p")):
            raise SystemExit(
                f"{path} was trained with actor_loss_weight "
                f"{saved.get('actor_loss_weight', 0.0)} / actor_blank_p "
                f"{saved.get('actor_blank_p', 0.0)}; this run asks for "
                f"{mine['actor_loss_weight']} / {mine['actor_blank_p']}. A resume may not "
                f"change the actor terms: start a new run in its own folder.")
        self._unwrap_for_checkpoint(self.controlnet).load_state_dict(ckpt["controlnet"])
        # strict=False: a checkpoint saved before DeltaEncoder.null_embed
        # existed is missing that one key -- same safe-add convention as
        # unet_lora/unet_unfrozen below, not an error.
        check_delta_dim(ckpt["delta_encoder"], path, "net.0.weight")
        self._unwrap_for_checkpoint(self.delta_encoder).load_state_dict(
            ckpt["delta_encoder"], strict=False
        )
        # Checkpoints saved before UNet LoRA existed won't have this key --
        # that's fine, the adapter just stays at its zero-effect init
        # (see add_unet_lora), not an error. And a checkpoint from a
        # DIFFERENT rank (e.g. the rank-16 runs, now that the default is
        # 128) will raise a size-mismatch here -- caught and skipped, so
        # ControlNet/DeltaEncoder still resume while LoRA restarts fresh.
        if "unet_lora" in ckpt:
            try:
                set_peft_model_state_dict(self._unwrap_for_checkpoint(self.unet), ckpt["unet_lora"])
            except (RuntimeError, ValueError) as e:
                log.warning(f"Could not load saved UNet LoRA ({e}) -- likely a "
                            f"different rank. Continuing with a fresh (zero-effect) "
                            f"LoRA adapter at rank {self.cfg.unet_lora_rank}.")
        # Unfrozen up_blocks weights, if the checkpoint has them AND this
        # run unfroze up_blocks. strict=False because this is a subset of
        # the UNet state dict (up_blocks only). Missing key => this is a
        # pre-unfreeze checkpoint; the up_blocks just stay at the
        # pretrained SD weights, which is exactly the intended starting
        # point for adapting FROM the SD prior.
        if "unet_unfrozen" in ckpt and ckpt["unet_unfrozen"] and self.unet_unfrozen_names:
            self._unwrap_for_checkpoint(self.unet).load_state_dict(
                ckpt["unet_unfrozen"], strict=False
            )
        try:
            if ckpt.get("opt") is None:
                # best.pt is now saved without optimizer state (see
                # _checkpoint_dict) -- resuming from one is supported, it
                # just starts Adam's moments fresh.
                raise ValueError("checkpoint has no optimizer state (best.pt)")
            self.opt.load_state_dict(ckpt["opt"])
        except Exception as e:
            # Optimizer state_dict is shape-strict about param-group
            # membership. It won't match whenever the trainable param set
            # changed since the checkpoint (pre-LoRA -> LoRA, a LoRA rank
            # change, adding the unfrozen up_blocks group). Fall back to
            # fresh optimizer state -- loses Adam's momentum/variance
            # history for this one resume, self-corrects within a few
            # steps, far cheaper than crashing or training a mismatched
            # optimizer. Catches Exception, not ValueError: a param-group
            # mismatch surfaces as KeyError/RuntimeError depending on torch
            # version, and none of them are worth losing a staged run over.
            log.warning(f"Optimizer state didn't match the current param set "
                        f"({e}) -- trainable params changed since this checkpoint. "
                        f"Continuing with freshly-initialised optimizer state.")
        if self.use_ema:
            if ckpt.get("ema"):
                try:
                    self.ema.load_state_dict(ckpt["ema"])
                except Exception as e:
                    log.warning(f"EMA shadow in this checkpoint didn't load ({e}) "
                                f"-- re-seeding it from the just-loaded weights.")
                    self.ema = EMATracker(self._ema_named_params(), self.cfg.ema_decay)
            else:
                # Pre-EMA checkpoint (or one saved with --no_ema): the
                # EMATracker built in __init__ was seeded from PRE-resume
                # (freshly-initialised) weights, now stale. Reseed the
                # shadow from what this call just loaded instead of
                # averaging real trained weights with that garbage.
                self.ema = EMATracker(self._ema_named_params(), self.cfg.ema_decay)
                log.info("No EMA weights in this checkpoint -- shadow re-seeded "
                         "from the just-loaded weights instead.")
        self.history   = ckpt.get("history", [])
        self._best_val = ckpt.get("best_val", float("inf"))
        # -inf default is deliberate for a checkpoint saved before "best" was
        # decided on PSNR: the old best.pt was selected on a completely
        # different axis, so its sample PSNR is simply unknown and there's no
        # honest bar to inherit. The first scored epoch of this run sets it.
        self._best_psnr = ckpt.get("best_psnr", float("-inf"))
        # A bar is only meaningful against the axis it was measured on.
        prev_metric = ckpt.get("best_metric", "psnr")
        if prev_metric != self.best_metric:
            log.warning(
                f"best.pt selection axis changed ('{prev_metric}' -> "
                f"'{self.best_metric}'). The inherited bar "
                f"({self._best_psnr}) was measured on the old axis and is not "
                f"comparable, so it is being RESET -- the first scored epoch of "
                f"this run sets the new one. (Not resetting is how job 63033664 "
                f"went 190 epochs without ever updating best.pt.)"
            )
            self._best_psnr = float("-inf")
        start_epoch = ckpt.get("epoch", 0) + 1

        if lr_schedule_origin == "run":
            self._lr_epoch_offset = -(start_epoch - 1)
        elif lr_schedule_origin == "global":
            self._lr_epoch_offset = 0
        else:
            raise ValueError(f"lr_schedule_origin must be 'run' or 'global', "
                             f"got {lr_schedule_origin!r}")

        log.info(f"Resumed from {path} (epoch {ckpt.get('epoch', '?')}, "
                 f"continuing at epoch {start_epoch})")
        first_lrs = [b * self._lr_scale(start_epoch) for b in self._base_lrs]
        log.info(f"LR schedule origin='{lr_schedule_origin}' "
                 f"(offset {self._lr_epoch_offset:+d}): epoch {start_epoch} will "
                 f"train at {' / '.join(f'{v:.2e}' for v in first_lrs)} "
                 f"(base {' / '.join(f'{v:.2e}' for v in self._base_lrs)}, "
                 f"decay {self.cfg.cn_lr_decay} per epoch, floor "
                 f"{self.cfg.cn_lr_min_frac:g} of base)")
        return start_epoch

    # A run whose main-group LR is below this is not training, it is burning
    # walltime -- this project spent an estimated 700 epochs in exactly that
    # state (Config.cn_lr_decay). There is no legitimate reason for this
    # trainer to start below it, so refuse rather than discover it a day later.
    MIN_SANE_LR = 1e-7

    def train(self, start_epoch: int = 1):
        # THE EPOCH RANGE. The sbatch pre-flight ran `--num_epochs 1
        # --smoke_steps 3 --resume <epoch-900 checkpoint>`, so the loop below
        # was range(901, 2) -- EMPTY. It trained nothing, wrote a history file
        # and exited 0, and the sbatch printed "pre-flight passed" on every
        # resume. The compositional backend had the identical bug and job
        # 63539936 paid for it (an hour of staging, then a crash on the first
        # real step the pre-flight existed to exercise). Two guards:
        last_epoch = self.cfg.num_epochs
        if self.smoke_steps:
            last_epoch = start_epoch          # a pre-flight runs ONE epoch, always
        elif start_epoch > last_epoch:
            raise SystemExit(
                f"Nothing to do: resuming at epoch {start_epoch} but "
                f"--num_epochs is {last_epoch}. Exiting NON-ZERO on purpose -- "
                f"returning 0 here is indistinguishable from a finished run.")
        log.info(f"Starting training for {last_epoch} epochs"
                 + (f" (resuming from epoch {start_epoch})" if start_epoch > 1 else "")
                 + (f" [SMOKE: {self.smoke_steps} steps, 1 epoch, no checkpoint]"
                    if self.smoke_steps else ""))
        log.info(f"Output: {self.output_dir}")

        start_lrs = self._set_lr_for_epoch(start_epoch)
        if start_lrs and start_lrs[0] < self.MIN_SANE_LR:
            raise RuntimeError(
                f"Refusing to start: the LR schedule puts epoch {start_epoch} at "
                f"{start_lrs[0]:.2e}, below MIN_SANE_LR={self.MIN_SANE_LR:.0e}. "
                f"That is the dead-optimizer failure this project already lost "
                f"~700 epochs to. Check cn_lr_decay/cn_lr_min_frac, or resume "
                f"with --lr_schedule_origin run."
            )

        for epoch in range(start_epoch, last_epoch + 1):
            log.info(f"\n{'='*60}")
            log.info(f"Epoch {epoch}/{last_epoch}")

            # Set BEFORE the epoch, from the epoch index alone -- so the LR a
            # given epoch trains at is identical whether it was reached by
            # running straight through or by resuming into it.
            self._set_lr_for_epoch(epoch)
            self._cur_hole_w = self._hole_weight_for_epoch(epoch)

            is_last = epoch == last_epoch
            do_validate = (epoch % self.cfg.validate_every == 0) or is_last
            do_sample   = (epoch % self.cfg.save_every == 0) or is_last
            if self.smoke_steps:
                # Pre-flight: exercise train + validate + sample-and-score in
                # one short pass, so the whole "dies on the first real step"
                # class of bug surfaces in ~2 min instead of after staging.
                do_validate = do_sample = True

            train_metrics = self.train_epoch(epoch)
            val_metrics   = self.validate() if do_validate else {}

            # Sampling+scoring runs BEFORE the metrics dict is assembled so
            # the decoded-quality numbers land in history AND in the
            # checkpoint, rather than being logged into the void.
            sample_metrics = self.save_sample_images(
                epoch, n_samples=2 if self.smoke_steps else None
            ) if do_sample else {}
            if do_sample and self.best_metric == "vggp_sharp":
                sample_metrics.update(self._sampled_eval(
                    2 if self.smoke_steps else SAMPLED_EVAL_IMAGES))

            all_metrics = {**train_metrics, **val_metrics, **sample_metrics, "epoch": epoch}
            self.history.append(all_metrics)

            log.info(f"  Train: loss={train_metrics['train_total_loss']:.4f} "
                     f"(noise={train_metrics['train_noise_mse']:.4f} "
                     f"recon={train_metrics['train_recon_mse']:.4f})")
            if val_metrics:
                log.info(f"  Val:   loss={val_metrics['val_total_loss']:.4f} "
                         f"(noise={val_metrics['val_noise_mse']:.4f} "
                         f"recon={val_metrics['val_recon_mse']:.4f})")

            # Returns BEFORE maybe_save_best: a pre-flight must not be able to
            # promote a 2-sample score over the real best.pt, and must not spend
            # time writing a checkpoint nobody will read.
            if self.smoke_steps:
                _psnr = all_metrics.get("sample_psnr")
                # PREFLIGHT_OK is the sentinel the sbatch greps for: exit 0 on
                # its own proved nothing (see the epoch-range note above).
                log.info("[smoke] PREFLIGHT_OK")
                log.info(f"\nSmoke test passed: {self.smoke_steps} train step(s), "
                         f"{self.smoke_steps} val step(s), one scored sample grid "
                         f"(sample_psnr="
                         + (f"{_psnr:.2f} dB" if isinstance(_psnr, (int, float)) else "n/a")
                         + "). No checkpoint written.")
                return

            # A no-op on epochs that didn't run sampling: "best" is defined on
            # decoded sample_psnr (see maybe_save_best), so an epoch that never
            # measured it can't claim the title.
            improved = self.maybe_save_best(epoch, all_metrics)

            if do_sample:
                self.save_checkpoint(epoch, all_metrics)

            # Plateau abort. sample_psnr is the only metric in this project
            # that has ever justified a decision (see maybe_save_best), so it
            # is also the only honest basis for stopping. Counted in SCORED
            # epochs, not raw epochs -- scoring runs on the save_every cadence.
            # Counted on whatever best.pt is selected by (--best_metric).
            if do_sample and self._selection_score(all_metrics) is not None:
                self._scored_since_gain = 0 if improved else self._scored_since_gain + 1
                if self.psnr_patience and self._scored_since_gain >= self.psnr_patience:
                    log.warning(
                        f"\nSTOPPING EARLY at epoch {epoch}: the best.pt score "
                        f"({self.best_metric}) has not beaten its best "
                        f"({abs(self._best_psnr):.4g}) in "
                        f"{self._scored_since_gain} scored epochs "
                        f"(~{self._scored_since_gain * self.cfg.save_every} epochs). "
                        f"Every long run in this project so far discovered its own "
                        f"plateau a day late; this hands the GPU back instead. "
                        f"Pass --psnr_patience 0 to disable."
                    )
                    break

        history_path = self.output_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        log.info(f"\nTraining complete. History saved to {history_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  STANDALONE INFERENCE (single image, no CARLA data needed)
# ─────────────────────────────────────────────────────────────────────────────
def infer_single_image(checkpoint_path: str, image_path: str, output_path: str,
                        delta_pitch: float = 0.0, delta_yaw: float = 0.0,
                        delta_height: float = 0.0,
                        pretrained_model: Optional[str] = None,
                        num_inference_steps: int = 30,
                        mixed_precision: str = "no",
                        cfg: Config = None,
                        guidance_scale_override: Optional[float] = None,
                        move: Optional[CameraMove] = None):
    """
    Run the trained ControlNet on a single real (non-CARLA) image: parses
    it with SceneParser's estimators (metric depth + panoptic seg -- no
    ground truth for a real photo), builds the scene with
    Pipeline2.build_scene, renders the coarse view + TARGET-view labels
    for `move` (or the pitch/yaw/height shorthand, + pitch = tilt down),
    and samples a refined novel view.

    guidance_scale_override lets --guidance_scale on the CLI force a
    value; left None, the guidance scale is decided from the CHECKPOINT's
    own saved config (ckpt["config"]["cond_dropout_prob"]), not the
    current process's `cfg` -- guiding against a checkpoint that was never
    trained with any conditioning dropout would guide against an
    untrained null branch and produce garbage, not better tracking.
    """
    cfg = cfg or Config()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    apply_saved_frontend(cfg, ckpt.get("config"), source=checkpoint_path)
    model_id = pretrained_model or ckpt.get("pretrained_model", DEFAULT_PRETRAINED_MODEL)
    trained_cond_dropout = ckpt.get("config", {}).get("cond_dropout_prob", 0.0)
    guidance_scale = (guidance_scale_override if guidance_scale_override is not None
                      else (cfg.cfg_guidance_scale if trained_cond_dropout > 0 else 1.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = {
        "no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
    }[mixed_precision]
    autocast_ctx = (
        (lambda: torch.autocast(device_type=device.type, dtype=weight_dtype))
        if mixed_precision != "no" else None   # sample_novel_view defaults to a no-op
    )

    log.info(f"Loading pretrained Stable Diffusion components from '{model_id}' ...")
    vae, unet, noise_scheduler = load_frozen_sd(model_id, device, weight_dtype)
    # build_controlnet_and_delta_encoder's from_unet call MUST see a
    # pristine (non-LoRA-injected) unet -- see the ordering comment in
    # ControlNetTrainer.__init__ for why.
    controlnet, delta_encoder = build_controlnet_and_delta_encoder(unet, device)
    add_unet_lora(unet, cfg.unet_lora_rank)
    unfreeze_unet_up_blocks(unet)  # sets requires_grad (harmless at inference);
                                   # needed so a checkpoint's "unet_unfrozen" keys line up
    controlnet.load_state_dict(ckpt["controlnet"])
    # strict=False: a checkpoint saved before DeltaEncoder.null_embed
    # existed is missing that one key -- safe-add, not an error.
    check_delta_dim(ckpt["delta_encoder"], checkpoint_path, "net.0.weight")
    delta_encoder.load_state_dict(ckpt["delta_encoder"], strict=False)
    # Checkpoints saved before UNet LoRA existed won't have this key -- the
    # adapter just stays at its zero-effect init (see add_unet_lora). A
    # rank mismatch (old rank-16 checkpoint, new default 128) is skipped
    # the same way rather than crashing inference.
    if "unet_lora" in ckpt:
        try:
            set_peft_model_state_dict(unet, ckpt["unet_lora"])
        except (RuntimeError, ValueError) as e:
            log.warning(f"Skipping saved UNet LoRA ({e}) -- rank mismatch, "
                        f"running with a fresh adapter.")
    if ckpt.get("unet_unfrozen"):
        unet.load_state_dict(ckpt["unet_unfrozen"], strict=False)
    if ckpt.get("ema"):
        _apply_ema_shadow(ckpt["ema"], controlnet, delta_encoder, unet)
        log.info("Applied EMA shadow weights from checkpoint (better sample "
                 "quality than the raw, possibly mid-training-step weights).")
    controlnet.eval()
    delta_encoder.eval()
    unet.eval()
    log.info(f"Loaded ControlNet + delta encoder from {checkpoint_path} "
             f"(epoch {ckpt.get('epoch', '?')})")

    # ── Scene parse on the real image (estimator fallback path: no GT
    # depth/seg/instance for a real photo) ──────────────────────────────
    image_np = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    H, W = cfg.image_h, cfg.image_w
    image_np = cv2.resize(image_np, (W, H))

    if move is None:
        move = CameraMove.from_pitch_yaw_height(delta_pitch, delta_yaw,
                                                delta_height, move_type="user")
    parts = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    parsed = parts.parser.parse(image_np)   # no gt_* args -> estimator models
    scene = parts.build_scene(parsed, image_np)
    coarse, hole, seg_tgt = parts.render_scene(scene, move, return_seg=True)

    cond_image = build_conditioning_image(coarse, hole, seg_tgt).unsqueeze(0)
    delta_tensor = move.encode(cfg).unsqueeze(0)

    generated = sample_novel_view(
        vae, unet, controlnet, delta_encoder, noise_scheduler,
        device, weight_dtype, cfg.image_h, cfg.image_w,
        cond_image, delta_tensor, num_inference_steps=num_inference_steps,
        autocast_ctx=autocast_ctx, guidance_scale=guidance_scale,
    )
    cv2.imwrite(output_path, generated[0][:, :, ::-1])
    log.info(f"Novel view saved to {output_path}")

    stem = Path(output_path).stem
    out_dir = Path(output_path).parent
    cv2.imwrite(str(out_dir / f"{stem}_coarse.png"), coarse[:, :, ::-1])
    cv2.imwrite(str(out_dir / f"{stem}_hole_mask.png"), hole * 255)
    log.info("Coarse render and hole mask also saved.")


def verify_checkpoints(output_dir: str, only: Optional[str] = None,
                        print_newest_only: bool = False) -> bool:
    """
    Diagnostic, not part of normal training/inference. CPU-only, no GPU
    needed -- tries torch.load(map_location="cpu") on checkpoint(s) in
    output_dir and reports which ones actually read back successfully.

    Why this exists: job 62906707 hit "PytorchStreamReader failed reading
    zip archive: failed finding central directory" trying to --resume from
    checkpoint_epoch0294.pt -- a file job 62707108's OWN log had reported
    as "Checkpoint saved" successfully, no exception raised at the time.
    The user traced the real cause to an ASU Sol /scratch filesystem
    outage that was already underway when 62707108 ran. That's a more
    insidious failure mode than a clean write error: on a network
    filesystem, a write can appear to succeed client-side (no exception,
    a normal-looking size in a later `ls`/`du`) while the data never
    correctly lands on persistent storage, silently corrupting a file
    that looked completely fine at save time. A "Checkpoint saved" log
    line, or a file size that matches its neighbors, is NOT proof a
    checkpoint is loadable after an outage (suspected or confirmed) --
    the only real proof is trying to load it, which is all this does.

    `only`: check just this one filename (relative to output_dir, or an
    absolute path) instead of scanning the whole directory -- used as a
    fast pre-flight gate on the specific --resume path before staging
    (see pipeline2_controlnet.sbatch), not just full post-outage triage.

    `print_newest_only`: instead of a human-readable report, print ONLY
    the newest confirmed-good periodic checkpoint's path to stdout (all
    other output goes to stderr, so it still shows up in the slurm .err
    log) -- nothing to stdout, exit False, if none are good. Meant for
    `RESUME_CKPT=$(... --print_newest_only)` in a shell script: after
    guessing wrong twice in a row about which epoch survived the same
    outage (294 corrupted, then 292 turned out to be gone entirely --
    the damage reached further back than a one-epoch-at-a-time guess
    accounted for), the resume target should be discovered from what
    actually verifies as loadable, not hand-picked.

    Returns True iff every checked file loaded successfully (or, in
    print_newest_only mode, iff at least one good periodic checkpoint was
    found) -- main() exits non-zero on False so this can gate a shell
    script, not just print a report for a human to read.
    """
    out = sys.stderr if print_newest_only else sys.stdout

    out_dir = Path(output_dir)
    if only:
        only_path = Path(only)
        paths = [only_path if only_path.is_absolute() else out_dir / only_path]
    else:
        paths = sorted(out_dir.glob("checkpoint_epoch*.pt"))
        best = out_dir / "best.pt"
        if best.exists():
            paths.append(best)

    if not paths:
        print(f"No checkpoints found in {out_dir}" + (f" matching {only!r}" if only else ""), file=out)
        return False

    print(f"Checking {len(paths)} checkpoint(s) ...\n", file=out)
    all_good = True
    good_periodic = []
    good_best = None
    for p in paths:
        if not p.exists():
            print(f"  MISSING {p}", file=out)
            all_good = False
            continue
        try:
            ckpt = torch.load(p, map_location="cpu")
            print(f"  OK      {p.name:40s} (epoch {ckpt.get('epoch', '?')})", file=out)
            if p.name == "best.pt":
                good_best = p
            else:
                good_periodic.append(p)
        except Exception as e:
            print(f"  CORRUPT {p.name:40s} {type(e).__name__}: {e}", file=out)
            all_good = False

    def _epoch_num(p: Path) -> int:
        try:
            return int(p.stem.replace("checkpoint_epoch", ""))
        except ValueError:
            return -1

    newest = max(good_periodic, key=_epoch_num) if good_periodic else None

    if print_newest_only:
        # Prefer the newest periodic checkpoint, but fall back to best.pt
        # if NO periodic one survived -- worth having explicitly rather
        # than just failing, since best.pt is a fully equivalent
        # checkpoint (same _checkpoint_dict contents, loads the same way)
        # and an outage severe enough to wipe every recent periodic save
        # is exactly the scenario where best.pt being the only survivor
        # is plausible, not a corner case to shrug off.
        fallback = newest or good_best
        if fallback is None:
            print("No confirmed-good checkpoint (periodic or best.pt) found.", file=out)
            return False
        if newest is None:
            print(f"No periodic checkpoint survived -- falling back to best.pt.", file=out)
        print(fallback)  # the ONLY thing on stdout -- safe for $(...) capture
        return True

    if newest is not None and only is None:
        print(f"\nNewest confirmed-good periodic checkpoint: {newest}", file=out)

    print(f"\n{'All checkpoints loaded successfully.' if all_good else 'At least one checkpoint is corrupt or missing -- see above.'}")
    return all_good


def lora_stats(checkpoint_path: str):
    """
    Diagnostic, not part of normal training/inference. CPU-only, no model
    reconstruction and no GPU needed -- loads just the checkpoint's
    "unet_lora" state dict (PEFT already filters it to the adapter only,
    so this is a few MB, not the full UNet) and reports, per targeted
    layer, how far its A/B matrices have actually moved from their
    zero-effect init.

    Why this exists: job 62689420 ran UNet LoRA for 51 epochs (~29k steps)
    and neither the loss curve nor the sample grid showed any clear change
    from the pre-LoRA state. Before spending another long run guessing
    whether that means "needs more time", "needs a higher LR", or "needs
    more rank", this answers a cheaper, more basic question in seconds:
    has LoRA moved AT ALL yet? PEFT's init sets B (and therefore B@A, the
    actual weight delta this adapter adds) to EXACTLY zero at epoch 0 --
    that's the one universal, known baseline, so there's nothing else to
    load or compare against. Small-but-nonzero numbers mean it's learning,
    just slowly or too weakly to show up yet (points at more epochs or a
    higher LR). Numbers still near the epoch-0 zero baseline after 29k
    steps mean something is actually preventing it from learning at all
    (points at checking the optimizer/LR path, not just waiting longer).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    lora_sd = ckpt.get("unet_lora")
    if not lora_sd:
        print(f"No unet_lora weights in {checkpoint_path} "
              f"(pre-LoRA checkpoint, or LoRA was never trained).")
        return

    # PEFT names each adapted layer's params "<layer>.lora_A.default.weight"
    # / "<layer>.lora_B.default.weight" -- group by the "<layer>" prefix.
    layers = {}
    for key, tensor in lora_sd.items():
        if ".lora_A." in key:
            layers.setdefault(key.split(".lora_A.")[0], {})["A"] = tensor
        elif ".lora_B." in key:
            layers.setdefault(key.split(".lora_B.")[0], {})["B"] = tensor

    rows = []
    for name, ab in layers.items():
        if "A" not in ab or "B" not in ab:
            continue
        A, B = ab["A"].float(), ab["B"].float()
        rows.append((name, (B @ A).norm().item(), A.norm().item(), B.norm().item()))
    rows.sort(key=lambda r: -r[1])

    print(f"{len(rows)} LoRA-adapted layers in {checkpoint_path} "
          f"(epoch {ckpt.get('epoch', '?')})\n")
    print(f"{'layer':70s} {'|B@A|_F (delta)':>16s} {'|A|_F':>10s} {'|B|_F':>10s}")
    for name, delta_norm, a_norm, b_norm in rows:
        print(f"{name:70s} {delta_norm:16.6f} {a_norm:10.6f} {b_norm:10.6f}")
    deltas = [r[1] for r in rows]
    print(f"\n|B@A|_F across layers: min={min(deltas):.6f} "
          f"median={sorted(deltas)[len(deltas)//2]:.6f} max={max(deltas):.6f} "
          f"(all exactly 0.0 at epoch 0, by PEFT's init -- see this "
          f"function's docstring for how to read these numbers)")


def probe_delta_sensitivity(checkpoint_path: str, data_dir: str, output_path: str,
                             coarse_cache_dir: Optional[str] = None,
                             use_coarse_cache: bool = True,
                             sample_index: int = 0,
                             num_inference_steps: int = 30,
                             mixed_precision: str = "no",
                             cfg: Config = None):
    """
    Diagnostic, not part of normal training/inference. Holds ONE
    validation sample's conditioning image AND the sampling noise seed
    fixed, and generates from it under several different camera deltas --
    isolating whether delta actually influences the output at all.

    Why this exists: across five training configurations spanning ~193k
    cumulative steps (uniform loss, hole-reweighted loss, hole+strong-recon
    lambda=0.5, hole+weak-recon lambda=0.03), the same validation samples
    kept producing near-identical generic hallucinated buildings regardless
    of how the loss was reshaped. Every loss-side lever has now been tried
    without moving that symptom, which points away from "needs a different
    loss" and toward "the network isn't actually using one of its two
    conditioning inputs". ControlNet's spatial map is already confirmed
    wired correctly (down/mid residuals do reach unet()). DeltaEncoder's
    camera-delta tokens never have been tested in isolation -- they reach
    the frozen UNet only through cross-attention, a long indirect gradient
    path shared with everything else, vs ControlNet's short direct one, so
    it's the more plausible place for a starved/dead signal. This test
    can't fix that by itself, but it tells us in one cheap inference pass
    (no retraining) whether that's really what's happening: if `zero`,
    `reversed`, and `exaggerated` deltas produce visibly and numerically
    different output than the sample's `original` delta, DeltaEncoder is
    contributing something and this hypothesis is wrong. If they all look
    the same, it's dead weight and the fix belongs there, not in the loss.
    """
    cfg = cfg or Config()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    apply_saved_frontend(cfg, ckpt.get("config"), source=checkpoint_path)
    model_id = ckpt.get("pretrained_model", DEFAULT_PRETRAINED_MODEL)
    # Auto only here (no CLI override -- this diagnostic is about delta,
    # not guidance): decided from the CHECKPOINT's own trained config, not
    # the current process's `cfg`, same reasoning as infer_single_image.
    trained_cond_dropout = ckpt.get("config", {}).get("cond_dropout_prob", 0.0)
    guidance_scale = cfg.cfg_guidance_scale if trained_cond_dropout > 0 else 1.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = {
        "no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
    }[mixed_precision]
    autocast_ctx = (
        (lambda: torch.autocast(device_type=device.type, dtype=weight_dtype))
        if mixed_precision != "no" else None
    )

    log.info(f"Loading pretrained Stable Diffusion components from '{model_id}' ...")
    vae, unet, noise_scheduler = load_frozen_sd(model_id, device, weight_dtype)
    # build_controlnet_and_delta_encoder's from_unet call MUST see a
    # pristine (non-LoRA-injected) unet -- see the ordering comment in
    # ControlNetTrainer.__init__ for why.
    controlnet, delta_encoder = build_controlnet_and_delta_encoder(unet, device)
    add_unet_lora(unet, cfg.unet_lora_rank)
    unfreeze_unet_up_blocks(unet)  # sets requires_grad (harmless at inference);
                                   # needed so a checkpoint's "unet_unfrozen" keys line up
    controlnet.load_state_dict(ckpt["controlnet"])
    # strict=False: a checkpoint saved before DeltaEncoder.null_embed
    # existed is missing that one key -- safe-add, not an error.
    check_delta_dim(ckpt["delta_encoder"], checkpoint_path, "net.0.weight")
    delta_encoder.load_state_dict(ckpt["delta_encoder"], strict=False)
    # Checkpoints saved before UNet LoRA existed won't have this key -- the
    # adapter just stays at its zero-effect init (see add_unet_lora). A
    # rank mismatch (old rank-16 checkpoint, new default 128) is skipped
    # the same way rather than crashing inference.
    if "unet_lora" in ckpt:
        try:
            set_peft_model_state_dict(unet, ckpt["unet_lora"])
        except (RuntimeError, ValueError) as e:
            log.warning(f"Skipping saved UNet LoRA ({e}) -- rank mismatch, "
                        f"running with a fresh adapter.")
    if ckpt.get("unet_unfrozen"):
        unet.load_state_dict(ckpt["unet_unfrozen"], strict=False)
    if ckpt.get("ema"):
        _apply_ema_shadow(ckpt["ema"], controlnet, delta_encoder, unet)
        log.info("Applied EMA shadow weights from checkpoint (better sample "
                 "quality than the raw, possibly mid-training-step weights).")
    controlnet.eval()
    delta_encoder.eval()
    unet.eval()
    log.info(f"Loaded ControlNet + delta encoder from {checkpoint_path} "
             f"(epoch {ckpt.get('epoch', '?')})")

    # One real CARLA validation sample, batched to size 1 by hand (no
    # DataLoader needed for a single fixed sample) -- render_raw expects
    # the same collated shapes CARLADataset's default collate_fn would
    # produce (leading batch dim on every tensor, plain lists for the two
    # string fields), which is exactly what wrapping each field like this
    # gives.
    parts_pipeline = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    coarse_builder = CoarseBatchBuilder(
        cfg, parts_pipeline, data_dir,
        cache_dir=coarse_cache_dir, use_cache=use_coarse_cache
    )
    val_ds = CARLADataset(data_dir, cfg, split="val", val_split=cfg.val_split)
    sample_index = max(0, min(sample_index, len(val_ds) - 1))
    sample = val_ds[sample_index]
    batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v])
             for k, v in sample.items()}
    coarse, hole, seg_np = coarse_builder.render_raw(batch, 0)
    cond_image = build_conditioning_image(coarse, hole, seg_np).unsqueeze(0)
    orig = CameraMove.decode(sample["delta"], cfg, sample.get("move_type", "inplace"))
    variants = {
        "original":    orig.encode(cfg).unsqueeze(0),
        "zero":        CameraMove().encode(cfg).unsqueeze(0),
        "reversed":    orig.scaled(-1.0).encode(cfg).unsqueeze(0),
        "exaggerated": orig.scaled(2.0).encode(cfg).unsqueeze(0),
    }
    log.info(f"Sample {sample_index} original move ({orig.move_type}): "
             f"pitch_down={orig.pitch_down_deg:.1f} yaw_right={orig.yaw_right_deg:.1f} "
             f"t=({orig.tx:.2f}, {orig.ty:.2f}, {orig.tz:.2f}) m")

    outputs = {}
    for name, delta_t in variants.items():
        # SAME seed for every variant -- any pixel difference between
        # variants can then only come from delta_t, not from different
        # sampled noise.
        gen = torch.Generator(device=device).manual_seed(0)
        img = sample_novel_view(
            vae, unet, controlnet, delta_encoder, noise_scheduler,
            device, weight_dtype, cfg.image_h, cfg.image_w,
            cond_image, delta_t, num_inference_steps=num_inference_steps,
            generator=gen, autocast_ctx=autocast_ctx, guidance_scale=guidance_scale,
        )
        outputs[name] = img[0]

    row = np.concatenate([coarse] + [outputs[k] for k in variants], axis=1)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, row[:, :, ::-1])
    log.info(f"Delta-sensitivity probe saved: {output_path} "
             f"(columns: coarse | {' | '.join(variants.keys())})")

    # Numeric confirmation on top of the visual one -- a subtle-but-real
    # change is easy to miss by eye, and "looks about the same" isn't a
    # falsifiable answer to "does delta do anything".
    base = outputs["zero"].astype(np.float32)
    for name, img in outputs.items():
        if name == "zero":
            continue
        diff = np.abs(img.astype(np.float32) - base).mean()
        log.info(f"  mean |{name} - zero| pixel difference: {diff:.2f} / 255")


def cfg_guidance_sweep(checkpoint_path: str, data_dir: str, output_path: str,
                        scales: List[float], n_samples: int = 4,
                        known_blends: Optional[List[float]] = None,
                        coarse_cache_dir: Optional[str] = None,
                        use_coarse_cache: bool = True,
                        num_inference_steps: int = 30,
                        mixed_precision: str = "no",
                        cfg: Config = None):
    """
    Diagnostic, not part of normal training/inference. Regenerates the SAME
    fixed validation samples over a (guidance_scale x known_blend) grid and
    reports PSNR/SSIM against the real target for each -- so both knobs get
    measured rather than guessed. Also prints the COARSE RENDER's own score
    as the do-nothing baseline, which is the reference this project has
    never had: if no model variant beats it, the diffusion stage is
    destroying fidelity rather than adding it.

    Both knobs are inference-only, so this whole grid costs minutes on an
    existing checkpoint and needs no retraining -- which is the point.
    Job 63033664 showed the trained model is converged (individual samples
    moved <0.1 dB of PSNR across 213 epochs), so more epochs of the same
    configuration are provably worthless; the remaining free wins are at
    sampling time, and this is how to find them.

    Why this exists: Config.cfg_guidance_scale was set to 3.0 as a first
    guess with no evidence, and it is a pure INFERENCE-time knob -- changing
    it costs nothing, requires no retraining, and can be re-picked for any
    checkpoint at any time. That makes it the cheapest quality lever in the
    whole project, and leaving it untuned while spending day-long training
    runs on much more speculative changes would be backwards. A few minutes
    of sampling answers it. Too low and the frozen SD prior keeps winning
    (the original symptom); too high and CFG over-saturates and warps
    geometry, which is a known failure mode at large scales -- so the
    expected answer is an interior optimum worth actually locating.

    Only meaningful for a checkpoint trained with Config.cond_dropout_prob > 0
    (checked, and refused otherwise): without a trained null branch there is
    nothing coherent to guide against.
    """
    cfg = cfg or Config()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    apply_saved_frontend(cfg, ckpt.get("config"), source=checkpoint_path)
    model_id = ckpt.get("pretrained_model", DEFAULT_PRETRAINED_MODEL)
    trained_cond_dropout = ckpt.get("config", {}).get("cond_dropout_prob", 0.0)
    if trained_cond_dropout <= 0:
        print(f"{checkpoint_path} was trained with cond_dropout_prob="
              f"{trained_cond_dropout} -- it has no trained unconditional "
              f"branch, so guidance has nothing meaningful to guide against. "
              f"Sweeping it would only measure noise.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = {
        "no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
    }[mixed_precision]
    autocast_ctx = (
        (lambda: torch.autocast(device_type=device.type, dtype=weight_dtype))
        if mixed_precision != "no" else None
    )

    log.info(f"Loading pretrained Stable Diffusion components from '{model_id}' ...")
    vae, unet, noise_scheduler = load_frozen_sd(model_id, device, weight_dtype)
    controlnet, delta_encoder = build_controlnet_and_delta_encoder(unet, device)
    add_unet_lora(unet, cfg.unet_lora_rank)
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
    if ckpt.get("ema"):
        _apply_ema_shadow(ckpt["ema"], controlnet, delta_encoder, unet)
        log.info("Applied EMA shadow weights from checkpoint.")
    controlnet.eval(); delta_encoder.eval(); unet.eval()

    parts_pipeline = Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
    coarse_builder = CoarseBatchBuilder(
        cfg, parts_pipeline, data_dir,
        cache_dir=coarse_cache_dir, use_cache=use_coarse_cache
    )
    val_ds = CARLADataset(data_dir, cfg, split="val", val_split=cfg.val_split)

    # The same leading val samples save_sample_images scores during training,
    # so a sweep result is directly comparable to the training-time numbers
    # in training_history.json rather than living on its own scale.
    known_blends = known_blends if known_blends is not None else [0.0]
    latent_hw = (cfg.image_h // 8, cfg.image_w // 8)

    samples = []
    for idx in range(min(n_samples, len(val_ds))):
        sample = val_ds[idx]
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v])
                 for k, v in sample.items()}
        coarse, hole, seg_np = coarse_builder.render_raw(batch, 0)
        cond = build_conditioning_image(coarse, hole, seg_np).unsqueeze(0)
        known_latents, known_mask = build_known_anchor(
            vae, cond, device, weight_dtype, latent_hw)
        samples.append({
            "cond": cond,
            "delta": sample["delta"].unsqueeze(0),
            "target": ((sample["tgt_rgb"].permute(1, 2, 0).numpy() + 1.0)
                       / 2.0 * 255).clip(0, 255).astype(np.uint8),
            "coarse": coarse,
            "known_np": ~(hole > 0.5),
            "known_latents": known_latents,
            "known_mask": known_mask,
            "mag": _delta_degrees(sample["delta"])[2],
        })

    # The reference nobody has measured: what does the coarse render ALONE
    # score, in the regions where it actually claims to have real content?
    coarse_known = [_masked_psnr_uint8(s["coarse"], s["target"], s["known_np"])
                    for s in samples]
    coarse_known = [c for c in coarse_known if c is not None]
    coarse_baseline = float(np.mean(coarse_known)) if coarse_known else float("nan")

    print(f"\nSweep on {len(samples)} fixed val samples "
          f"(checkpoint epoch {ckpt.get('epoch', '?')}, "
          f"trained with cond_dropout_prob={trained_cond_dropout})")
    print(f"Do-nothing baseline: coarse render scores {coarse_baseline:.3f} dB "
          f"in its own non-hole regions. Any model variant BELOW that is "
          f"destroying fidelity it was handed.\n")
    print(f"{'scale':>7s} {'blend':>7s} {'PSNR':>8s} {'SSIM':>8s} {'known':>8s} "
          f"{'hole':>8s}   per-sample PSNR")

    strips, results, row_labels = [], [], []
    for blend in known_blends:
        for scale in scales:
            psnrs, ssims, knowns, holes, imgs = [], [], [], [], []
            for s in samples:
                # Fixed seed per sample across every cell of the grid -- any
                # difference between cells is then attributable to the knobs
                # alone, not to different sampled noise (same discipline as
                # probe_delta_sensitivity).
                gen = torch.Generator(device=device).manual_seed(0)
                img = sample_novel_view(
                    vae, unet, controlnet, delta_encoder, noise_scheduler,
                    device, weight_dtype, cfg.image_h, cfg.image_w,
                    s["cond"], s["delta"], num_inference_steps=num_inference_steps,
                    generator=gen, autocast_ctx=autocast_ctx, guidance_scale=scale,
                    known_latents=s["known_latents"], known_mask=s["known_mask"],
                    known_blend=blend,
                )[0]
                imgs.append(img)
                psnrs.append(_psnr_uint8(img, s["target"]))
                ssims.append(_ssim_uint8(img, s["target"]))
                k = _masked_psnr_uint8(img, s["target"], s["known_np"])
                h = _masked_psnr_uint8(img, s["target"], ~s["known_np"])
                if k is not None:
                    knowns.append(k)
                if h is not None:
                    holes.append(h)
            mp, ms = float(np.mean(psnrs)), float(np.mean(ssims))
            mk = float(np.mean(knowns)) if knowns else float("nan")
            mh = float(np.mean(holes)) if holes else float("nan")
            results.append((scale, blend, mp, ms, mk))
            print(f"{scale:7.2f} {blend:7.2f} {mp:8.3f} {ms:8.4f} {mk:8.3f} {mh:8.3f}   "
                  + " ".join(f"{p:.1f}" for p in psnrs))
            strips.append(np.concatenate(imgs, axis=1))
            row_labels.append(f"g{scale}/b{blend}")

    best = max(results, key=lambda r: r[2])
    print(f"\nBest by PSNR: guidance_scale={best[0]} known_blend={best[1]} "
          f"({best[2]:.3f} dB, SSIM {best[3]:.4f}, known-region {best[4]:.3f} dB). "
          f"Config currently has cfg_guidance_scale={cfg.cfg_guidance_scale}, "
          f"known_blend={cfg.known_blend}.")
    print("Caveats before committing: PSNR rewards conservative/blurry output, "
          "and known_blend will ALWAYS raise known-region PSNR (it pastes the "
          "answer in) -- so the real questions the strip has to answer by eye "
          "are whether the holes still look coherent next to the pasted "
          "regions, and whether the seams are visible. If two cells are within "
          "~0.2 dB, prefer the one that looks sharper and better-joined.")

    header = np.concatenate([s["coarse"] for s in samples], axis=1)
    footer = np.concatenate([s["target"] for s in samples], axis=1)
    grid = np.concatenate([header] + strips + [footer], axis=0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, grid[:, :, ::-1])
    log.info(f"Sweep strip saved: {output_path} "
             f"(rows: coarse | {' | '.join(row_labels)} | target)")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline 2, ControlNet backbone: real Stable Diffusion + "
                    "ControlNet replacing the from-scratch RefinementUNet/GAN."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_p = subparsers.add_parser("train", help="Train the ControlNet branch")
    train_p.add_argument("--data_dir",    required=True)
    train_p.add_argument("--output_dir",  default="./checkpoints_cn")
    train_p.add_argument("--pretrained_model", default=DEFAULT_PRETRAINED_MODEL,
                          help="Base Stable Diffusion model id/path (frozen VAE+UNet)")
    train_p.add_argument("--batch_size",  type=int, default=None,
                          help="default: Config.batch_size (4)")
    train_p.add_argument("--num_epochs",  type=int, default=None,
                          help="default: Config.num_epochs (50)")
    train_p.add_argument("--lr",          type=float, default=None,
                          help="default: Config.lr (1e-4) -- applies to ControlNet "
                               "+ delta encoder only, VAE/UNet are frozen")
    train_p.add_argument("--save_every",  type=int, default=None,
                          help="Checkpoint every N epochs (default: Config.save_every=5)")
    train_p.add_argument("--resume", default=None,
                          help="Path to a checkpoint file to resume from, e.g. "
                               "<output_dir>/checkpoint_epoch0010.pt or <output_dir>/best.pt")
    train_p.add_argument("--coarse_cache_dir", default=None,
                          help="Where to cache coarse renders (default: <data_dir>/_coarse_cache "
                               "-- reused automatically if pipeline2_carla_v2.py already "
                               "populated it for the same dataset)")
    train_p.add_argument("--no_coarse_cache", action="store_true",
                          help="Disable the coarse-render cache entirely")
    train_p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no",
                          help="default 'no' (fp32) for the first run -- see module docstring")
    train_p.add_argument("--no_compile", action="store_true",
                          help="Disable torch.compile on ControlNet/UNet -- use this as the "
                               "first thing to try if a run fails with a torch._dynamo/"
                               "inductor error, since compilation is new and unproven here")
    train_p.add_argument("--no_unfreeze_up_blocks", action="store_true",
                          help="Keep the SD UNet up_blocks frozen (LoRA-only, as before the "
                               "350-epoch plateau). Default is to unfreeze them at "
                               "Config.unet_unfrozen_lr -- pass this to bisect if a run "
                               "OOMs or destabilises after that change")
    train_p.add_argument("--cond_dropout_prob", type=float, default=None,
                          help="default: Config.cond_dropout_prob (0.1) -- probability of "
                               "training a given sample with BOTH conditioning inputs "
                               "replaced by a null signal, for classifier-free guidance at "
                               "sampling time. Pass 0 to disable (old behavior exactly)")
    train_p.add_argument("--cfg_guidance_scale", type=float, default=None,
                          help="default: Config.cfg_guidance_scale (3.0) -- only takes "
                               "effect at sampling time, and only if cond_dropout_prob > 0")
    train_p.add_argument("--no_ema", action="store_true",
                          help="Disable the EMA shadow used for periodic sample-image "
                               "generation (see Config.ema_decay) -- train/validate loss is "
                               "never affected by EMA either way")
    train_p.add_argument("--validate_every", type=int, default=None,
                          help="Run the full validation pass every N epochs (default: "
                               "Config.validate_every). Sampling+PSNR scoring still runs on "
                               "the --save_every cadence and is the metric to judge by")
    train_p.add_argument("--eval_n_samples", type=int, default=None,
                          help="How many fixed val images to decode and score each time "
                               "samples are generated (default: Config.eval_n_samples)")
    train_p.add_argument("--known_blend", type=float, default=None,
                          help="default: Config.known_blend (0 = off). Strength of "
                               "RePaint-style known-region compositing during sampling. "
                               "Measure it with cfg_sweep --known_blends before enabling")
    train_p.add_argument("--lean_data", action="store_true",
                          help="Load only src_rgb + tgt_rgb + camera.json per sample, "
                               "skipping the source depth/seg/instance maps, actor metadata "
                               "and target maps, which are read ONLY when the coarse-render "
                               "cache misses (the conditioning's labels come from the "
                               "cache's target-view seg since 2026-09-23). Requires a fully "
                               "warm cache: render_raw raises a clear error on a miss "
                               "instead of guessing. Makes staging the data tree "
                               "unnecessary. Do NOT use while the cache is cold (a fresh "
                               "coarse-cache version, e.g. the first run on new data)")
    train_p.add_argument("--smoke_steps", type=int, default=None,
                          help="PRE-FLIGHT: run this many train batches and val batches, "
                               "score a 2-image sample grid, write no checkpoint, exit. "
                               "Run it against persistent storage BEFORE staging so that "
                               "resume/OOM/graph bugs cost ~2 min instead of ~55")
    train_p.add_argument("--psnr_patience", type=int, default=0,
                          help="Stop training after this many consecutively SCORED epochs "
                               "(the --save_every cadence) without a new best sample_psnr. "
                               "0 (default) disables. 20 at --save_every 4 is ~80 epochs")
    train_p.add_argument("--lr_schedule_origin", choices=["run", "global"], default="run",
                          help="Where the LR decay schedule counts from when resuming. "
                               "'run' (default) restarts it at full base LR for this run -- "
                               "correct because the resumed epoch counter is inflated by "
                               "hundreds of epochs trained at a dead LR. 'global' ties it to "
                               "the absolute epoch index, which at epoch 900+ means starting "
                               "pinned to the cn_lr_min_frac floor")
    train_p.add_argument("--hole_weight_final", type=float, default=None,
                          help="DISOCCLUSION CURRICULUM: ramp the diffusion loss's "
                               "in-hole weight from Config.hole_pixel_weight (0.3, which "
                               "DOWN-weights disoccluded pixels) to this value over "
                               "--hole_weight_ramp_epochs. Values >1 prioritise the "
                               "invented regions -- the regime that distinguishes this "
                               "from multi-view reconstruction. Omit to keep the old "
                               "constant weight. Watch sample_psnr_hole")
    train_p.add_argument("--hole_weight_ramp_epochs", type=int, default=100,
                          help="Epochs (from this run's first) over which "
                               "--hole_weight_final is reached. Default 100")
    train_p.add_argument("--best_metric", choices=["psnr", "provenance", "vggp_sharp"],
                          default="psnr",
                          help="What best.pt is selected on. 'psnr' = whole-image decoded "
                               "PSNR (previous behaviour, dominated by co-visible pixels). "
                               "'provenance' = a blend of co-visible and disoccluded PSNR, "
                               "so the hard regions count regardless of their area share. "
                               "'vggp_sharp' = the compositional backend's rule (sampled "
                               "VGG distance x blur penalty on the same 16 fixed val "
                               "images): use it for the matched baseline")
    train_p.add_argument("--sharpness_floor", type=float, default=BEST_SHARPNESS_FLOOR,
                          help="With --best_metric vggp_sharp: sharpness ratio below which "
                               "the selection score is penalised (default 0.8, as the "
                               "compositional backend)")
    train_p.add_argument("--flip_aug_p", type=float, default=0.0,
                          help="Horizontal-flip augmentation probability (exact mirror: "
                               "conditioning, target, yaw and sideways translation; the "
                               "latent cache is re-keyed). 0 (default) = off. The v4 "
                               "baseline uses 0.5, as the compositional method does")
    train_p.add_argument("--actor_loss_weight", type=float, default=0.0,
                          help="THE METHOD'S ACTOR TERMS (2026-12-20, the C1 attribution "
                               "control): w > 0 weights the noise loss on the latent cells an "
                               "actor's target box touches (1 + w) times, before the "
                               "renormalisation -- pipeline2_compositional's "
                               "--actor_loss_weight, same boxes (its 24 nearest actors). "
                               "0 (default) = off, every earlier run")
    train_p.add_argument("--actor_blank_p", type=float, default=0.0,
                          help="With this probability per training row, one actor's target "
                               "box becomes a hole labelled with its class in the "
                               "conditioning image (the loss keeps the original hole map) -- "
                               "pipeline2_compositional's --actor_blank_p. 0 (default) = off")
    train_p.add_argument("--hole_score_weight", type=float, default=0.5,
                          help="With --best_metric provenance: weight on the disoccluded-"
                               "region score (default 0.5, i.e. equal billing with the "
                               "co-visible score despite the much smaller pixel count)")
    train_p.add_argument("--no_prefetch", action="store_true",
                          help="Disable overlapping coarse-render/conditioning construction "
                               "with GPU compute on a worker thread -- pass this to measure "
                               "how much the prefetch is actually buying (the per-epoch "
                               "timing log reports time blocked on batch building either way)")
    train_p.add_argument("--amodal_completer", default=None,
                          help="AMODAL FRONT-END (2026-10-25): the person completer the "
                               "compositional alift run used (amodal_completer.py), so the "
                               "baseline is refined from the SAME completed coarse render. "
                               "Keys the coarse cache by its hash and is saved in the "
                               "checkpoint, so evaluation renders the same way. Off when absent.")
    # ESTIMATED GEOMETRY (2026-11-11, plan Week 3 C): train on coarse renders
    # lifted from the estimators' maps, as the compositional run is, so the
    # baseline meets the same geometry errors. Same flags as eval_all's.
    add_geometry_args(train_p)
    add_renderer_args(train_p)

    infer_p = subparsers.add_parser("infer", help="Run inference on a single image")
    infer_p.add_argument("--checkpoint", required=True,
                          help="Path to a checkpoint file, e.g. <output_dir>/best.pt")
    infer_p.add_argument("--image", required=True)
    infer_p.add_argument("--output", default="novel_view_controlnet.png")
    infer_p.add_argument("--delta_pitch",  type=float, default=10.0,
                          help="degrees, + = tilt DOWN")
    infer_p.add_argument("--delta_yaw",    type=float, default=20.0,
                          help="degrees, + = turn right")
    infer_p.add_argument("--delta_height", type=float, default=1.0,
                          help="metres, + = up")
    infer_p.add_argument("--tx", type=float, default=0.0,
                          help="metres, + = move right (source camera frame)")
    infer_p.add_argument("--tz", type=float, default=0.0,
                          help="metres, + = move forward (source camera frame)")
    infer_p.add_argument("--camera_height", type=float, default=None,
                          help="metres above the ground the photo was taken from "
                               "(hand-held: ~1.5); rescales the predicted depth "
                               "(Config.real_camera_height_m). Default: the depth "
                               "model's own scale")
    infer_p.add_argument("--pretrained_model", default=None,
                          help="default: whatever the checkpoint was trained with")
    infer_p.add_argument("--num_inference_steps", type=int, default=30)
    infer_p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    infer_p.add_argument("--guidance_scale", type=float, default=None,
                          help="Override classifier-free-guidance scale (default: auto -- "
                               "Config.cfg_guidance_scale if the CHECKPOINT was trained "
                               "with cond_dropout_prob > 0, else 1.0/off)")

    probe_p = subparsers.add_parser(
        "probe", help="Diagnostic: does the trained delta encoder do anything? "
                      "(no retraining, one cheap inference pass)"
    )
    probe_p.add_argument("--checkpoint", required=True,
                          help="Path to a checkpoint file, e.g. <output_dir>/best.pt")
    probe_p.add_argument("--data_dir", required=True)
    probe_p.add_argument("--output", default="delta_probe.png")
    probe_p.add_argument("--sample_index", type=int, default=0,
                          help="Which validation-split sample to hold fixed")
    probe_p.add_argument("--coarse_cache_dir", default=None)
    probe_p.add_argument("--no_coarse_cache", action="store_true")
    probe_p.add_argument("--num_inference_steps", type=int, default=30)
    probe_p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")

    sweep_p = subparsers.add_parser(
        "cfg_sweep", help="Diagnostic: which classifier-free-guidance scale is actually "
                          "best? (scores fixed val samples at several scales, no retraining)"
    )
    sweep_p.add_argument("--checkpoint", required=True)
    sweep_p.add_argument("--data_dir", required=True)
    sweep_p.add_argument("--output", default="cfg_sweep.png")
    sweep_p.add_argument("--scales", type=float, nargs="+",
                          default=[1.0, 1.5, 2.0, 3.0, 5.0, 7.0],
                          help="Guidance scales to try (default: 1 1.5 2 3 5 7)")
    sweep_p.add_argument("--n_samples", type=int, default=4,
                          help="How many fixed val samples to score per grid cell")
    sweep_p.add_argument("--known_blends", type=float, nargs="+", default=[0.0],
                          help="Known-region compositing strengths to try alongside the "
                               "guidance scales, forming a grid (default: 0 = off only). "
                               "Try '0 0.6 1.0' to measure whether pasting the coarse "
                               "render's known pixels back in beats regenerating them")
    sweep_p.add_argument("--coarse_cache_dir", default=None)
    sweep_p.add_argument("--no_coarse_cache", action="store_true")
    sweep_p.add_argument("--num_inference_steps", type=int, default=30)
    sweep_p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")

    lora_p = subparsers.add_parser(
        "lora_stats", help="Diagnostic: has UNet LoRA learned anything yet? "
                          "(CPU-only, no GPU/model needed, seconds not minutes)"
    )
    lora_p.add_argument("--checkpoint", required=True,
                         help="Path to a checkpoint file, e.g. <output_dir>/best.pt")

    verify_p = subparsers.add_parser(
        "verify_checkpoints",
        help="Diagnostic: which checkpoints in output_dir actually load? "
             "(CPU-only; also gates a --resume path before staging, see sbatch)"
    )
    verify_p.add_argument("--output_dir", required=True)
    verify_p.add_argument("--only", default=None,
                           help="Check just this one filename instead of scanning "
                                "the whole directory (for a fast pre-flight gate)")
    verify_p.add_argument("--print_newest_only", action="store_true",
                           help="Print ONLY the newest confirmed-good periodic "
                                "checkpoint's path to stdout (report goes to "
                                "stderr instead) -- for RESUME_CKPT=$(...) capture "
                                "in a shell script")

    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config()

    if args.mode == "train":
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        if args.num_epochs is not None:
            cfg.num_epochs = args.num_epochs
        if args.lr is not None:
            cfg.lr = args.lr
        if args.save_every is not None:
            cfg.save_every = args.save_every
        if args.cond_dropout_prob is not None:
            cfg.cond_dropout_prob = args.cond_dropout_prob
        if args.cfg_guidance_scale is not None:
            cfg.cfg_guidance_scale = args.cfg_guidance_scale
        if args.validate_every is not None:
            cfg.validate_every = args.validate_every
        if args.eval_n_samples is not None:
            cfg.eval_n_samples = args.eval_n_samples
        if args.known_blend is not None:
            cfg.known_blend = args.known_blend
        # Before the trainer: its coarse and latent caches are keyed by it.
        # before the completer and the geometry: their log lines print the cache key
        enable_proxy_carve(cfg, args.proxy_carve)
        enable_amodal_completer(cfg, args.amodal_completer)
        # ...and by the source geometry. After the completer, so the key it
        # logs is the one the caches use.
        enable_estimated_geometry(
            cfg, args.geometry, args.geometry_cache, depth_crossfit=args.depth_crossfit,
            depth_global_scale=args.depth_global_scale, depth_ruler=args.depth_ruler,
            depth_edge_tau=args.depth_edge_tau, camera_height=args.camera_height,
            seg_crossfit=args.seg_crossfit)

        trainer = ControlNetTrainer(
            cfg, args.data_dir, args.output_dir,
            pretrained_model=args.pretrained_model,
            coarse_cache_dir=args.coarse_cache_dir,
            use_coarse_cache=not args.no_coarse_cache,
            mixed_precision=args.mixed_precision,
            compile_model=not args.no_compile,
            unfreeze_up_blocks=not args.no_unfreeze_up_blocks,
            use_ema=not args.no_ema,
            use_prefetch=not args.no_prefetch,
            lean_data=args.lean_data,
            smoke_steps=args.smoke_steps,
            psnr_patience=args.psnr_patience,
            hole_weight_final=args.hole_weight_final,
            hole_weight_ramp_epochs=args.hole_weight_ramp_epochs,
            best_metric=args.best_metric,
            hole_score_weight=args.hole_score_weight,
            flip_aug_p=args.flip_aug_p,
            sharpness_floor=args.sharpness_floor,
            actor_loss_weight=args.actor_loss_weight,
            actor_blank_p=args.actor_blank_p,
        )

        start_epoch = 1
        if args.resume is not None:
            start_epoch = trainer.load_checkpoint(
                args.resume, lr_schedule_origin=args.lr_schedule_origin
            )

        trainer.train(start_epoch=start_epoch)

    elif args.mode == "infer":
        cfg.real_camera_height_m = args.camera_height
        infer_single_image(
            checkpoint_path=args.checkpoint,
            image_path=args.image,
            output_path=args.output,
            move=CameraMove(pitch_down_deg=args.delta_pitch,
                            yaw_right_deg=args.delta_yaw,
                            tx=args.tx, ty=-args.delta_height, tz=args.tz,
                            move_type="user"),
            pretrained_model=args.pretrained_model,
            num_inference_steps=args.num_inference_steps,
            mixed_precision=args.mixed_precision,
            cfg=cfg,
            guidance_scale_override=args.guidance_scale,
        )

    elif args.mode == "probe":
        probe_delta_sensitivity(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            output_path=args.output,
            coarse_cache_dir=args.coarse_cache_dir,
            use_coarse_cache=not args.no_coarse_cache,
            sample_index=args.sample_index,
            num_inference_steps=args.num_inference_steps,
            mixed_precision=args.mixed_precision,
            cfg=cfg,
        )

    elif args.mode == "cfg_sweep":
        cfg_guidance_sweep(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            output_path=args.output,
            scales=args.scales,
            n_samples=args.n_samples,
            known_blends=args.known_blends,
            coarse_cache_dir=args.coarse_cache_dir,
            use_coarse_cache=not args.no_coarse_cache,
            num_inference_steps=args.num_inference_steps,
            mixed_precision=args.mixed_precision,
            cfg=cfg,
        )

    elif args.mode == "lora_stats":
        lora_stats(checkpoint_path=args.checkpoint)

    elif args.mode == "verify_checkpoints":
        ok = verify_checkpoints(output_dir=args.output_dir, only=args.only,
                                 print_newest_only=args.print_newest_only)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
