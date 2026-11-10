#!/bin/bash

#SBATCH -N 1                     # 1 node
#SBATCH -c 12                    # cores (train num_workers=4 + val 2 + real-stream 4 + main + headroom)
#SBATCH --mem=80G                # system memory -- higher than the ControlNet job's 64G:
                                  # RealStreetDataset workers each hold their own
                                  # Depth-Anything + Mask2Former copy for the estimator
                                  # parse. If --real_dir is NOT used this can go back to 64G.
#SBATCH -G a100:1                # 1x A100
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 3-00:00:00            # walltime -- a FRESH run on carla_data_v4.
                                  # 10,000 train pairs (13,200 with the large-move
                                  # supplement) vs 4,500 before, so ~28-37 min/epoch
                                  # at 63231002's ~1.33 s/step, plus ~2 h in epoch 1
                                  # building the new v6 coarse cache (~0.7 s/sample,
                                  # measured) and ~1.5 h staging. 100 epochs fits;
                                  # it checkpoints every 5, so a timeout resumes.
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE

# --- environment setup (identical to pipeline2_controlnet.sbatch) ---------
set -euo pipefail
export PYTHONUNBUFFERED=1
# job 62908990 OOM'd on an 80GB A100: fragmentation was part of it (the
# torch error itself recommended this). Harmless if not needed.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load mamba/latest
source activate deepcamera

# GLIBCXX_3.4.29 vs Sol's system libstdc++ -- see pipeline2_controlnet.sbatch
# (job 62500936) for the full story. Same fix.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# --- dependency gate: CHECK the env, never modify it -----------------------
# Until 2026-10-19 every job ran `mamba install -c conda-forge libstdcxx-ng`
# and an unpinned `pip install diffusers accelerate peft` against the SHARED
# deepcamera env. Jobs 66072260 / 66072291 / 66072292 / 66072323, submitted
# within two minutes of each other, all died on their first project import
# with "No module named 'cv2'": OpenCV was gone from the env. Several jobs
# re-solving one env at the same moment is a known way to break it, and an
# unpinned upgrade can also move diffusers -- whose attention internals
# GroundedAttnProcessor depends on -- between the method's run and the
# baseline's. So jobs no longer install anything. Install a missing package
# ONCE, from a login node, with none of your jobs running, then resubmit:
#   module load mamba/latest && source activate deepcamera
#   pip install opencv-python-headless        # or whatever the gate names
# libstdcxx-ng (job 62500936: Pillow's libLerc needs GLIBCXX_3.4.29, newer
# than Sol's system libstdc++) is already in the env; the gate checks it.
echo "== environment check =="
python - <<'PY'
import importlib, os, sys
required = ("torch", "torchvision", "numpy", "cv2", "scipy", "sklearn", "trimesh",
            "diffusers", "accelerate", "peft")
optional = ("lpips",)          # calibrated LPIPS columns in pipeline2_provenance
missing, found = [], {}
for name in required + optional:
    try:
        found[name] = getattr(importlib.import_module(name), "__version__", "?")
    except Exception as e:     # ImportError, or a broken binary (OSError)
        if name in required:
            missing.append(f"{name}: {type(e).__name__}: {e}")
lib = os.path.join(os.environ.get("CONDA_PREFIX", ""), "lib", "libstdc++.so.6")
try:
    with open(lib, "rb") as f:
        glibcxx_ok = b"GLIBCXX_3.4.29" in f.read()
except OSError:
    glibcxx_ok = False
if not glibcxx_ok:
    missing.append(f"{lib} lacks GLIBCXX_3.4.29 -- mamba install -c conda-forge libstdcxx-ng")
print(" | ".join(f"{k} {v}" for k, v in found.items()))
if missing:
    sys.exit("MISSING from the deepcamera env (see the dependency-gate note at the "
             "top of this script):\n  - " + "\n  - ".join(missing))
import torch
print("cuda:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY
nvidia-smi
echo "========================"

# job 62908089 failed here -- well, NOT here: it failed 54 min later, after
# a full data-stage, with "can't open file
# '/scratch/vshonnav/deepcamera/pipeline2_compositional.py'". The new .py
# had been synced to the SUBMIT dir but not to $PROJECT_DIR, and the
# import sanity check below didn't catch it because Python auto-adds the
# submit dir (cwd at that point) to sys.path, so `import
# pipeline2_compositional` resolved against the wrong copy. The run step
# `cd $PROJECT_DIR` first, so it needs the file THERE. This explicit
# path check runs from a clean cwd and can't be fooled that way -- and it
# runs before the ~1h stage, not after.
echo "== required source files present in \$PROJECT_DIR =="
PROJECT_DIR=/scratch/vshonnav/deepcamera
for f in pipeline2_carla_v2.py pipeline2_controlnet.py pipeline2_compositional.py \
         selfcall_check.py test_compositional.py test_geometry.py test_backends_smoke.py \
         check_geometry.py carla_data_v4_quarantine.tsv \
         amodal_data.py amodal_capture.py test_amodal.py test_parity_grounding.py \
         test_actor_guidance.py test_training_fixes.py \
         amodal_completer.py test_amodal_completer.py; do
    if [ ! -f "$PROJECT_DIR/$f" ]; then
        echo "MISSING: $PROJECT_DIR/$f -- rsync it to Sol before resubmitting" >&2
        exit 1
    fi
done
echo "all present."

# MATCHED ABLATION (week 4). --export=NONE wipes the submitting shell, so pass
# it through sbatch's own export:
#   sbatch --export=ALL,ABLATION=no_actor_tokens pipeline2_compositional.sbatch
# none | no_actor_tokens | no_layout | no_depth_rank | source_labels. Everything
# else -- data, recipe, epochs, selection -- stays identical to the method's
# run, and each ablation trains into its OWN checkpoint dir so it can never
# prune or overwrite the method's checkpoints.
ABLATION="${ABLATION:-none}"
case "$ABLATION" in
    none|no_actor_tokens|no_layout|no_depth_rank|source_labels) ;;
    *) echo "ABLATION must be none|no_actor_tokens|no_layout|no_depth_rank|source_labels, got '$ABLATION'" >&2
       exit 1 ;;
esac
echo "Matched ablation: $ABLATION"

# RECIPE / DIAGNOSTIC RUNS (week 4). RUN_TAG gives the run its own checkpoint
# dir (checkpoints_comp_v4[_abl_X]_<tag>), NUM_EPOCHS overrides the 100-epoch
# budget, EXTRA_ARGS is appended to BOTH the pre-flight and the training
# command. Example -- does the blur come from the pixel-space x0 losses?
#   sbatch --export=ALL,RUN_TAG=nopix,NUM_EPOCHS=15,EXTRA_ARGS="--w_pixel 0 --w_percep 0 --lr_schedule constant" pipeline2_compositional.sbatch
# Leave all three unset for the method's own run.
#
# BACKBONE RUNS (2026-10-07). Provenance 64738175: the method TIES its
# no-token ablation and both trail ControlNet by the same margin, so the gap
# is the shared backbone. Two suspects, one run each, 100 epochs:
#   capacity matched to ControlNet (LoRA 128 + unfrozen UNet up_blocks):
#   sbatch --export=ALL,RUN_TAG=cap,EXTRA_ARGS="--unet_lora_rank 128 --unfreeze_up_blocks" pipeline2_compositional.sbatch
#   consistency terms off (31% of the gradient budget, a camera-ignoring
#   model already satisfies them):
#   sbatch --export=ALL,RUN_TAG=nocons,EXTRA_ARGS="--w_identity 0 --w_inverse 0 --w_compose 0" pipeline2_compositional.sbatch
# Evaluate with provenance BACKENDS="compositional compositional_cap
# compositional_nocons controlnet". The cap run is slower and may hit the
# 3-day walltime: resubmit with the SAME RUN_TAG and EXTRA_ARGS plus
#   --resume /scratch/vshonnav/deepcamera/checkpoints_comp_v4_cap --lr_origin_epoch 1
# so it continues the same cosine instead of restarting it (a plain resume
# restarts the schedule -- fine for exploration, wrong for a matched run).
# --resume takes the run's checkpoint DIRECTORY (its newest checkpoint_epoch*.pt)
# or one checkpoint file. Job 66194390 died passing the literal placeholder
# .../checkpoint_epochNNNN.pt that this note used to show.
#
# CAP RECIPE (2026-10-10). The cap run 64893407 TIED ControlNet on the sampled
# check (1.955 vs 1.954, epochs 60-100) in 58.6 h, inside one 3-day job, so
# the gap was capacity. Matched ablations now go on that backbone (RUN_TAG=cap
# + the same EXTRA_ARGS -> checkpoints_comp_v4_abl_<ablation>_cap):
#   sbatch --export=ALL,ABLATION=no_actor_tokens,RUN_TAG=cap,EXTRA_ARGS="--unet_lora_rank 128 --unfreeze_up_blocks" pipeline2_compositional.sbatch
#   consistency terms off on the same backbone (only if the small-backbone
#   nocons run is not already answering it):
#   sbatch --export=ALL,RUN_TAG=cap_nocons,EXTRA_ARGS="--unet_lora_rank 128 --unfreeze_up_blocks --w_identity 0 --w_inverse 0 --w_compose 0" pipeline2_compositional.sbatch
# Evaluate against cap, not the small model:
#   sbatch --export=ALL,SPLIT=val,METHOD=compositional_cap,BACKENDS="compositional_cap compositional_abl_no_actor_tokens_cap controlnet" pipeline2_provenance.sbatch
#
# PARITY RECIPE (2026-10-15). A line-by-line read of the two trainers found
# differences the list above never had: guidance meant something different
# (the method's unconditional pass kept the coarse render, so CFG amplified
# only the tokens), min-SNR-gamma 5 gave the last denoising steps ~1/4 of the
# weight (ControlNet: none), ControlNet has a known-region x0 term (0.03) the
# method lacked, and hole weights / EMA decay / batch / LR schedule differed.
# RECIPE=parity switches ALL of them to the baseline's, on the cap backbone
# with the consistency terms off and no gradient checkpointing (faster; ~45 GB
# at batch 12). Default RUN_TAG "parity"; GROUNDED=1 adds the grounded-token
# prototype (region-masked cross-attention, 2x2 tokens per actor, 24 actors)
# and "_grounded" to the tag. COMPILE=1 drops --no_compile (untested here);
# GRAD_CKPT=1 keeps gradient checkpointing if batch 12 does not fit without it.
#   sbatch --export=ALL,RECIPE=parity pipeline2_compositional.sbatch
#   sbatch --export=ALL,RECIPE=parity,ABLATION=no_actor_tokens pipeline2_compositional.sbatch
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1 pipeline2_compositional.sbatch
# Evaluate the method against ITS OWN no-token ablation and the baseline
# (corrected 2026-10-19: this read METHOD=compositional_cap, which never paired
# parity with its own no-token ablation):
#   sbatch --export=ALL,SPLIT=val,METHOD=compositional_parity,BACKENDS="compositional_parity compositional_abl_no_actor_tokens_parity controlnet" pipeline2_provenance.sbatch
#
# ACTOR-STREAM DROPOUT + ACTOR GUIDANCE (2026-10-19, method only). Parity put
# the method marginally ahead of ControlNet (PSNR +0.13 dB, d 0.12) and the
# actor tokens +0.15 dB over their matched ablation. A method-only inference
# lever on top: the actor tokens get their own guidance scale g_a (three-branch
# CFG, eps = e_u + g (e_noactor - e_u) + g_a (e_c - e_noactor)), made
# in-distribution by --actor_dropout_p (each training row loses its actor
# stream with that probability; bg, camera and ControlNet image are kept).
# --sampled_eval_actor_guidance logs a second sampled score (sampled_ag_*)
# beside the standard one; best.pt still follows the standard score. With CFG
# off (g <= 1) g_a is the g = 1 limit, e_noactor + g_a (e_c - e_noactor); where
# it is inert (the no-token ablation, g_a == g) that score is skipped, warned.
#   sbatch --export=ALL,RECIPE=parity,RUN_TAG=parity_adrop,EXTRA_ARGS="--actor_dropout_p 0.1 --sampled_eval_actor_guidance 5" pipeline2_compositional.sbatch
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1,RUN_TAG=parity_adrop,EXTRA_ARGS="--actor_dropout_p 0.1 --sampled_eval_actor_guidance 5" pipeline2_compositional.sbatch
# The dropout is INERT under --ablation no_actor_tokens (no actor stream, no
# random draw: that run trains exactly as before), so the existing
# checkpoints_comp_v4_abl_no_actor_tokens_parity is the exact matched ablation
# for parity_adrop -- no new ablation run. The grounded variant
# (-> checkpoints_comp_v4_parity_adrop_grounded) is matched the same way by the
# grounded parity ablation (-> checkpoints_comp_v4_abl_no_actor_tokens_parity_grounded)
# and compared with the plain grounded run; both come from:
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1 pipeline2_compositional.sbatch
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1,ABLATION=no_actor_tokens pipeline2_compositional.sbatch
# --actor_dropout_p needs --cfg_null_image and pad masking / grounded tokens
# (RECIPE=parity has both; the trainer refuses otherwise), and a resume must
# repeat the same EXTRA_ARGS (it refuses a different --actor_dropout_p). The
# evaluation applies g_a only when asked (pipeline2_provenance.py
# --actor_guidance), never from the checkpoint.
#
# FULL-VAL RESULT (66304876, 792 pairs, 2,962 actors, cluster bootstrap):
#   vs ControlNet        whole PSNR   D-LIFT   per-actor   people   occluded actors
#   parity               +0.13 *      +0.15 *  +0.05 *     tie      tie
#   parity_adrop         +0.16 *      +0.17 *  +0.05 *     tie      +0.05 *
#   parity_grounded      +0.10 *      tie      +0.23 *     +0.20 *  +0.21 *
#   adrop_grounded       tie          tie      +0.20 *     +0.20 *  +0.21 *
#   no-token ablation    tie          tie      tie         -0.05 *  tie
# Grounded tokens are the first variant to win on PEOPLE, and win per actor
# by +0.18 over plain parity with no significant whole-image loss -- the
# object-centric claim's strongest evidence, so RECIPE=parity,GROUNDED=1 is the
# recipe. (The 16-image in-training check ranked these the other way: it is
# too small for 0.1-0.2 dB effects; decide on this evaluation, not on it.)
# Actor dropout adds nothing on either base; actor tokens beat their no-token
# ablation by +0.14 whole / +0.08 per actor.
RECIPE="${RECIPE:-}"
GROUNDED="${GROUNDED:-0}"
COMPILE="${COMPILE:-0}"
RECIPE_ARGS=()
case "$RECIPE" in
    "") ;;
    parity)
        # --mask_pad_tokens / --clip_heads_separately (2026-10-15, second
        # review): the padded actor slots no longer sink cross-attention
        # (ControlNet has no padding), and the uncertainty head's gradient no
        # longer shrinks the generator's update inside one shared clip.
        RECIPE_ARGS=(--unet_lora_rank 128 --unfreeze_up_blocks
                     --w_identity 0 --w_inverse 0 --w_compose 0
                     --min_snr_gamma 0 --cfg_null_image --w_recon 0.03
                     --anchor_weight_norm --ema_decay 0.9995
                     --lr_schedule cn --lr_warmup_steps 0
                     --batch_size 12 --lr 1.5e-4
                     --mask_pad_tokens --clip_heads_separately)
        # GRAD_CKPT=1 keeps gradient checkpointing (slower, less memory) if the
        # pre-flight at batch 12 runs out of memory without it.
        [ "${GRAD_CKPT:-0}" = "1" ] || RECIPE_ARGS+=(--no_grad_checkpoint)
        RUN_TAG="${RUN_TAG:-parity}" ;;
    *) echo "RECIPE must be empty or parity, got '$RECIPE'" >&2; exit 1 ;;
esac
case "$GROUNDED" in
    0) ;;
    1) RECIPE_ARGS+=(--grounded_tokens --actor_tok_grid 2 --max_actors 24
                     --w_identity 0 --w_inverse 0 --w_compose 0)
       RUN_TAG="${RUN_TAG:+${RUN_TAG}_}grounded" ;;
    *) echo "GROUNDED must be 0 or 1, got '$GROUNDED'" >&2; exit 1 ;;
esac
# AMODAL FRONT-END (2026-10-21; amodal_completer.py's header says why). Each
# person is completed before being lifted, so the part another object hid in
# the photo is drawn -- and labelled "person" -- when the move uncovers it.
# Nothing else changes: same data, recipe and steps, no extra stream, so the
# ONE comparison is against the same recipe without it -- no control runs. On
# the grounded recipe (the FULL-VAL RESULT above), a completed person's grounded
# region (tgt_box) covers the completed body too (extract_actor_assets), so the
# legs the render now draws are inside that person's own tokens' region.
# Build and check the completer first with pipeline2_amodal_lift.sbatch.
# CHECK RESULT (66418717, completer f452519c34, val hidden IoU 0.69): coarse
# render on person / occluded 12.67 -> 15.19 dB pooled, +1.15 dB per person
# [0.89, 1.43] (100 better, 14 worse of 256); "person" label there 47% -> 67%;
# observed parts and every vehicle row unchanged (the zero-move invariant on
# real data). Where it paints, +1.1 to +4.7 dB; the 142 people it leaves alone
# are 1% hidden in the photo (median) -- boundary slivers, correctly untouched.
# REFINER BASELINES on person / occluded (66430716, eval_amodal, pooled):
# parity_grounded 13.98 dB, ControlNet 13.18 -- the completed coarse render
# alone (15.19) already beats both. Per actor, grounded beats ControlNet on
# every part, people and vehicles (person / occluded +0.36 [0.11, 0.61]).
# THE RUN (66434703, parity_grounded_alift): 100 epochs clean, 27.7 h (epoch 1
# 148 min building the v7 cache, then 15.3 min/epoch). 16-image check, epochs
# 60-100: 18.47 dB / VGG 1.944 vs parity_grounded 18.23 / 1.958 (ahead at 9 of
# 9 checks; large turns +0.35) -- a screen only (it misranked grounded before):
# decide on eval_amodal (absolute, GT-defined parts) and the provenance
# compare's absolute rows. Its LIFT rows measure each run against its OWN
# coarse render, which the completer changed (compare warns).
# RESULT (eval_amodal 66548940 + provenance 66548933, val, frame-cluster CIs):
# person / occluded 13.98 -> 15.74 dB pooled; per person +0.79 [0.48, 1.12]
# over parity_grounded, +1.15 [0.82, 1.50] over ControlNet, VGG better too.
# Where the completer painted (114 people) +1.93 [1.39, 2.46], win 80%; where
# it did not (142) -0.12, tie -- the gain is where the completer acts. The
# model keeps the completed coarse render (15.74 vs 15.19, tie) rather than
# adding to it. Elsewhere: vehicle rows tie; whole image grounded - alift
# +0.06 tie, per-actor PSNR tie, per-actor VGG grounded +0.003 (d 0.06). The
# whole-image win over ControlNet does not repeat (+0.04 tie vs +0.10*); the
# per-actor one does (+0.24* vs +0.23*). ControlNet has no completer, so the
# +1.15 vs ControlNet is the front-end plus the method, not the method alone:
# pipeline2_controlnet.sbatch AMODAL_LIFT=1 trains the baseline on it too.
# Epoch 1 renders a new coarse cache (keyed by the completer's hash), ~2 h.
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1,AMODAL_LIFT=1 pipeline2_compositional.sbatch
#     -> checkpoints_comp_v4_parity_grounded_alift  (vs checkpoints_comp_v4_parity_grounded)
AMODAL_LIFT="${AMODAL_LIFT:-0}"
AMODAL_COMPLETER="${AMODAL_COMPLETER:-/scratch/vshonnav/deepcamera/amodal_completer/completer.pt}"
case "$AMODAL_LIFT" in
    0) ;;
    1) [ -f "$AMODAL_COMPLETER" ] || {
           echo "MISSING: $AMODAL_COMPLETER -- run pipeline2_amodal_lift.sbatch first" >&2; exit 1; }
       RECIPE_ARGS+=(--amodal_completer "$AMODAL_COMPLETER")
       RUN_TAG="${RUN_TAG:+${RUN_TAG}_}alift" ;;
    *) echo "AMODAL_LIFT must be 0 or 1, got '$AMODAL_LIFT'" >&2; exit 1 ;;
esac
COMPILE_ARGS=(--no_compile)
[ "$COMPILE" = "1" ] && COMPILE_ARGS=()
echo "Recipe: ${RECIPE:-<method default>} | grounded: $GROUNDED | amodal lift: $AMODAL_LIFT | args: ${RECIPE_ARGS[*]:-<none>}"
RUN_TAG="${RUN_TAG:-}"
NUM_EPOCHS="${NUM_EPOCHS:-100}"

# AMODAL SUPERVISION (paper-plan option 3, 2026-10-05/06). --data_dir, recipe,
# epochs and selection stay the method's in every mode; each mode trains into
# its own checkpoint dir. Combine with ABLATION / RUN_TAG as usual.
#   AMODAL=1       THE AMODAL ARM: the two amodal terms fed by the separate
#                  carla_data_amodal collection (amodal_capture.py; own coarse
#                  cache -- its sample names restart at 0), the view-consistent
#                  decoding inside amod_enc, and the occlusion-aware encoder
#                  input (--amodal_cue --amodal_crop).       -> ..._amodal
#   AMODAL=losses  the supervision WITHOUT the input changes. -> ..._amodal_losses
#   AMODAL=inputs  the input changes WITHOUT the supervision (no amodal data):
#                  the control that says whether the supervision or the richer
#                  crop does the work.                       -> ..._amodal_inputs
#   AMODAL=data    THE EXTRA-DATA CONTROL (2026-10-06): AMODAL=1's stream,
#                  pairs, steps and inputs, but ordinary targets (the real
#                  target view, its own conditioning) and no amod_enc
#                  (--amodal_plain). AMODAL=1 vs this = the hidden parts alone;
#                  without it a win could be "more pictures, more steps".
#                                                            -> ..._amodal_data
#   AMODAL=stream  DIAGNOSTIC (2026-10-12): AMODAL=data WITHOUT the new
#                  inputs -- the plain extra stream alone. With AMODAL=inputs it
#                  splits the control's ~2 dB sampled deficit (64893406: 15.78
#                  vs the method's 17.83 on the 16-image check, below the coarse
#                  render's own 16.47) into stream vs inputs.  -> ..._amodal_stream
#   sbatch --export=ALL,AMODAL=1 pipeline2_compositional.sbatch
# RESULT (66229640, AMODAL=1 on the cap backbone, epoch 100): the 16-image
# sampled check fell to 16.41 dB / VGG 2.161 (epochs 60-100; cap 1.955,
# ControlNet 1.954), level with the unrefined coarse render, with amod_tgt
# taking ~72% of the gradient against the anchor's ~18%. The token stream is
# too weak a channel for hidden appearance (actor guidance x5/3 moved the
# parity runs by < 0.01 VGG). The amodal eval (66304865, val, 3,781 actors)
# against cap: observed -1.67 dB, occluded -1.27, unseen -1.28 -- worse on the
# very row it targets. Its probe DID find the hidden part in the actor code
# (hidden L1 22.8 vs 26.0 for a random encoder; cap's own code: 26.1, no
# better than random), so the information reached the tokens and the image
# model did not render it. SUPERSEDED by the amodal FRONT-END (AMODAL_LIFT,
# below the RECIPE block): the same ground truth, used to complete people
# before they are lifted.
# Afterwards, the mechanism test on each checkpoint (no SD weights needed):
#   python pipeline2_compositional.py probe_amodal --checkpoint <ckpt> \
#       --amodal_dir /scratch/vshonnav/deepcamera/carla_data_amodal
AMODAL="${AMODAL:-0}"
AMODAL_SRC=/scratch/vshonnav/deepcamera/carla_data_amodal
AMODAL_INPUT_ARGS=(--amodal_cue --amodal_crop)
AMODAL_ARGS=()
case "$AMODAL" in
    0)      ;;
    1)      AMODAL_SUFFIX=_amodal ;;
    losses) AMODAL_SUFFIX=_amodal_losses ;;
    inputs) AMODAL_SUFFIX=_amodal_inputs ;;
    data)   AMODAL_SUFFIX=_amodal_data ;;
    stream) AMODAL_SUFFIX=_amodal_stream ;;
    *) echo "AMODAL must be 0|1|losses|inputs|data|stream, got '$AMODAL'" >&2; exit 1 ;;
esac
amodal_args() {   # amodal_args DATA_DIR CACHE_DIR -> AMODAL_ARGS for this mode
    AMODAL_ARGS=()
    case "$AMODAL" in
        1)      AMODAL_ARGS=(--amodal_dir "$1" --amodal_cache_dir "$2" "${AMODAL_INPUT_ARGS[@]}") ;;
        losses) AMODAL_ARGS=(--amodal_dir "$1" --amodal_cache_dir "$2") ;;
        inputs) AMODAL_ARGS=("${AMODAL_INPUT_ARGS[@]}") ;;
        data)   AMODAL_ARGS=(--amodal_dir "$1" --amodal_cache_dir "$2" --amodal_plain
                             "${AMODAL_INPUT_ARGS[@]}") ;;
        stream) AMODAL_ARGS=(--amodal_dir "$1" --amodal_cache_dir "$2" --amodal_plain) ;;
    esac
}
AMODAL_NEEDS_DATA=0
if [ "$AMODAL" = "1" ] || [ "$AMODAL" = "losses" ] || [ "$AMODAL" = "data" ] \
   || [ "$AMODAL" = "stream" ]; then
    AMODAL_NEEDS_DATA=1
    [ -d "$AMODAL_SRC" ] || { echo "MISSING: $AMODAL_SRC -- copy carla_data_amodal to Sol first" >&2; exit 1; }
    mkdir -p /scratch/vshonnav/deepcamera/coarse_cache_amodal
fi
amodal_args "$AMODAL_SRC" /scratch/vshonnav/deepcamera/coarse_cache_amodal
echo "Amodal mode: $AMODAL | args: ${AMODAL_ARGS[*]:-<none>}"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
echo "Run tag: ${RUN_TAG:-<none>} | epochs: $NUM_EPOCHS | extra args: ${EXTRA_ARGS:-<none>}"

# The files also drift (edited together locally, synced to Sol separately)
# -- see pipeline2_controlnet.sbatch (job 62606132). pipeline2_compositional.py
# reuses Config.unet_lora_rank + imports several names from
# pipeline2_controlnet.py, so check BOTH resolve before paying for staging.
# `cd $PROJECT_DIR` first so the import can't resolve against a submit-dir
# copy (the 62908089 trap above).
echo "== project import + config sanity check =="
( cd "$PROJECT_DIR" && python -c "
from pipeline2_carla_v2 import Config
cfg = Config()
for f in ['unet_lora_rank', 'hole_pixel_weight', 'coarse_cache_version', 'height_max']:
    assert hasattr(cfg, f), f'Config on Sol missing {f} -- re-sync pipeline2_carla_v2.py'
import pipeline2_controlnet                       # must import (peft, diffusers, ...)
import pipeline2_compositional as pc              # the new file itself
_ = pc.SLConfig()
print('sanity OK | SLConfig:', pc.SLConfig().__dict__)
" )
echo "=================================="

# --- STATIC CHECK: a method that is CALLED but never DEFINED -------------
# Job 63539936 died at epoch 401 step 0 with
#   AttributeError: 'CompositionalTrainer' object has no attribute '_flip_aug'
# The call site had been added to train_epoch; the method body had not. It
# burned a queue slot, ~50 min of staging and a day of wall clock to learn
# that. selfcall_check.py finds it by AST in ~0.2 s -- no GPU, no diffusers,
# no data, no checkpoint -- so it runs here, ahead of every expensive step.
# Verified to flag the exact 63539936 line on the pre-fix file and to pass
# cleanly on all four project files.
# Cross-module contracts, declared in pipeline2_provenance.CONTRACT_MANIFEST
# (Sol's gate after job 63752033): signatures and return types this module
# must keep for the evaluation to load its checkpoints. Static, ~2 s.
echo "== cross-module contracts =="
( cd "$PROJECT_DIR" && python pipeline2_provenance.py check_contracts ) || exit 1

echo "== static self-call check =="
( cd "$PROJECT_DIR" && python selfcall_check.py \
        pipeline2_compositional.py pipeline2_controlnet.py pipeline2_carla_v2.py )
echo "==========================="

# --- UNIT TESTS on the geometry that just broke ---------------------------
# ~2 s, numpy only. Pulls _flip_aug, compose_delta_deg, sample_syn_delta_pair
# and train() out of the file by AST and runs them, so it tests the copy in
# $PROJECT_DIR, not a local one. Guards the flip augmentation field by field
# (sin(yaw) negates, cos(yaw) does not, pose X negates, actor crops mirror
# with their layout, padded slots stay empty, unflipped rows stay
# bit-identical) and pins the train() epoch range that made the pre-flight a
# no-op.
echo "== compositional unit tests =="
( cd "$PROJECT_DIR" && python test_compositional.py pipeline2_compositional.py )
echo "=============================="

# --- AMODAL TESTS (2026-10-05) ---------------------------------------------
# CPU, ~1 min, no data: the capture geometry and file format, the occlusion
# cue, the slot<->instance join, and both amodal loss terms (gradient reaches
# the asset encoder; the target-view term is masked to the actor and carries
# the moved depth rank). Runs for every job: the trainer imports amodal_data.
echo "== amodal tests =="
( cd "$PROJECT_DIR" && python test_amodal.py )
echo "=================="

# --- AMODAL FRONT-END TESTS (2026-10-21) -------------------------------------
# The person completer (window, the `allowed` invariant, a tiny overfit,
# save/load/hash) and the renderer with it: a zero move renders identically
# with and without a completer, a move that uncovers a hidden part draws it
# as the person, the coarse cache is keyed by the completer's hash, and a
# checkpoint's completer is restored or refused. CPU, under a minute; the
# renderer half may not be skipped here (REQUIRE_FRONTEND=1).
echo "== amodal front-end tests =="
( cd "$PROJECT_DIR" && REQUIRE_FRONTEND=1 AMODAL_COMPLETER_DEVICE=cpu python test_amodal_completer.py )
echo "============================="

# --- PARITY / GROUNDED-TOKEN / GRADIENT-PROBE TESTS (2026-10-15) ------------
# The RECIPE=parity switches against pipeline2_controlnet's rules, the
# region-masked attention on a tiny REAL diffusers UNet + ControlNet (masking
# reaches every layer; a padded actor's tokens change nothing), the composer's
# actor isolation, tgt_box through extract_actor_assets and the flip, the
# per-term gradient probe. CPU, under a minute.
echo "== parity + grounded-token tests =="
( cd "$PROJECT_DIR" && python test_parity_grounding.py )
echo "==================================="

# --- ACTOR-STREAM DROPOUT + ACTOR GUIDANCE TESTS (2026-10-19) ---------------
# --actor_dropout_p in _anchor_loss (bit-identical at 0 and under the no-token
# ablation, no random draw there, never in validation; dropped rows' actor keys
# masked under pad masking and grounded tokens) and three-branch actor guidance
# in both samplers (None / == guidance / no actors = the two-branch sampler;
# the no-actor third masks every actor key), the second sampled score, the
# resume guard and the SLConfig round trip, on a tiny REAL UNet + ControlNet.
# CPU, about a minute.
echo "== actor dropout + actor guidance tests =="
( cd "$PROJECT_DIR" && python test_actor_guidance.py )
echo "=========================================="

# --- TRAINING-PATH FIXES (2026-10-15, second review) -----------------------
# Padded actor slots masked out of attention (a masked sequence == the same
# attention over only the real tokens, on a tiny real UNet + ControlNet);
# heads clipped apart from the generator; the NLL term reusing the anchor's
# forward; batch building one step ahead (order, errors, overlap, timing);
# conditioning moved to the GPU once; validation every N epochs; batched
# guidance == two passes; best.pt without optimizer state; the fused EMA.
# CPU (CUDA parts skipped without a GPU), about a minute.
echo "== training-path fix tests =="
( cd "$PROJECT_DIR" && python test_training_fixes.py )
echo "============================="

# --- GEOMETRY + CAMERA-MOVE TESTS (2026-09-23 fixes) ------------------------
# CPU, synthetic data, well under a minute. Pins the camera-move convention
# (incl. a point-by-point check against CARLA's matrices when `carla` is
# importable), the zero-move / analytic-warp renderer checks, the legacy
# FOV/tag/pitch fixes, the town splits, and the 7-value delta through both
# backends. A failure here means every coarse render would be wrong.
echo "== geometry + backend smoke tests =="
( cd "$PROJECT_DIR" && python test_geometry.py && python test_backends_smoke.py )
echo "===================================="

# --- DATA: the fixed-geometry collection must be there ---------------------
# Every model trained before 2026-09-24 learned from legacy data with a
# flipped pitch, 90-vs-70 deg FOV maps and a CARLA tag table that read walls
# as people; the new code refuses those checkpoints outright. This run trains
# on carla_data_v4 only. The summary also says how many >= 40 deg turns it
# holds -- zero means the large-move supplement has not been collected (see
# `collect --move_profile large`), and the model will not be able to do them.
V4=/scratch/vshonnav/deepcamera/carla_data_v4
if [ ! -d "$V4" ]; then
    echo "MISSING: $V4 -- copy the carla_data_v4 collection to Sol first" >&2
    exit 1
fi
# Samples that fail the GT-depth warp test (a camera inside or against
# something; check_geometry.py over every sample, 2026-09-26). The list is
# committed with the code, so Sol's copy gets the same quarantine as the
# local one. Idempotent, and done before the data is staged.
[ -f "$PROJECT_DIR/carla_data_v4_quarantine.tsv" ] || {
    echo "MISSING: $PROJECT_DIR/carla_data_v4_quarantine.tsv -- rsync it with the code" >&2; exit 1; }
( cd "$PROJECT_DIR" && python check_geometry.py --data_dir "$V4" \
      --quarantine carla_data_v4_quarantine.tsv )
echo "== carla_data_v4 summary =="
( cd "$PROJECT_DIR" && python - "$V4" <<'PYEOF'
import collections, glob, json, os, sys
from pipeline2_carla_v2 import CameraMove
root = sys.argv[1]
towns, big, n = collections.Counter(), collections.Counter(), 0
for c in glob.glob(os.path.join(root, "Town*_*", "camera.json")):
    if not os.path.isfile(os.path.join(os.path.dirname(c), "actors.json")):
        continue
    t = os.path.basename(os.path.dirname(c)).rsplit("_", 1)[0]
    towns[t] += 1
    n += 1
    if abs(CameraMove.from_camera_json(json.load(open(c))).yaw_right_deg) >= 40:
        big[t] += 1
print(f"{n} finished samples | per town {dict(sorted(towns.items()))}")
print(f"turns >= 40 deg: {sum(big.values())} ({dict(sorted(big.items()))})")
if not big:
    print("WARNING: no >= 40 deg turns -- collect the large-move supplement "
          "(pipeline2_carla_v2.py collect --move_profile large) before relying "
          "on this run for 40-60 deg views")
PYEOF
)
echo "==========================="

echo "== disk usage check =="
df -h /scratch/vshonnav
du -sh /scratch/vshonnav/deepcamera/checkpoints_comp_v4 2>/dev/null || true
echo "======================"

# --- PRE-FLIGHT, before paying for ~1h of staging --------------------------
# Three jobs in a row (62908089 missing-file, 62908990 OOM, 63098303
# backward-through-a-freed-graph) each completed the full rsync and THEN died
# on their first training step. This runs 3 real train + 3 val batches and a
# sample grid straight off the persistent /scratch copies -- ~2 min, no
# staging, no checkpoint written -- so that whole class of bug surfaces
# before the hour, not after it.
#
# 63539936: THIS BLOCK RAN AND CAUGHT NOTHING, because it did nothing at all.
# It was invoked with `--num_epochs 1 --resume checkpoint_epoch0400.pt`, so
# train() computed range(401, 2) -- EMPTY -- logged "Training complete." and
# returned 0. `set -e` saw a clean exit, the job went on to rsync for 50
# minutes and then died on its first real step, which is exactly the outcome
# this block exists to prevent. EVERY --smoke_steps invocation carrying a
# --resume had been a silent no-op the same way.
#
# Three independent fixes, because a zero exit status was trusted once and
# will not be again:
#   a) train() now forces last_epoch = start_epoch whenever smoke_steps is
#      set, so --num_epochs cannot skip a pre-flight; and it raises
#      SystemExit (non-zero) instead of returning 0 on an empty range.
#   b) --num_epochs is gone from the invocation below. It was never
#      meaningful for a pre-flight, and it is what did the damage.
#   c) the sentinel grep: the run has to SAY it ran. Exit 0 is not evidence.
echo "== pre-flight (3 steps, persistent data, no checkpointing) =="
# Subshell `cd $PROJECT_DIR` so this tests the SAME copy of the file the
# real run below will use -- without it, python resolves the submit-dir
# copy instead, which is precisely the 62908089 trap. Output goes to a
# throwaway dir so a pre-flight can never touch best.pt or the real
# samples/ (it does not checkpoint anyway, but belt and braces).
PREFLIGHT_OUT="${TMPDIR:-/tmp}/preflight.${SLURM_JOB_ID}"
PREFLIGHT_LOG="${TMPDIR:-/tmp}/preflight.${SLURM_JOB_ID}.log"
# `set -o pipefail` is in effect (top of file), so a python failure still
# stops the job despite the pipe into tee.
# No --resume: this is a fresh run (the legacy checkpoints are refused by
# design). The pre-flight also exercises the new latent-cache guard, which
# re-encodes the first batch's targets and stops training if the cache serves
# a latent that does not match its image (the 63750583 bug).
( cd "$PROJECT_DIR" && python pipeline2_compositional.py train \
    --data_dir "$V4" \
    --output_dir "$PREFLIGHT_OUT" \
    --coarse_cache_dir /scratch/vshonnav/deepcamera/coarse_cache_v4data \
    --batch_size 8 \
    --smoke_steps 3 \
    --ablation "$ABLATION" \
    ${RECIPE_ARGS[@]+"${RECIPE_ARGS[@]}"} \
    ${AMODAL_ARGS[@]+"${AMODAL_ARGS[@]}"} \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --mixed_precision bf16 \
    ${COMPILE_ARGS[@]+"${COMPILE_ARGS[@]}"} \
  ) 2>&1 | tee "$PREFLIGHT_LOG"

# THE SENTINEL. train() prints PREFLIGHT_OK only after a non-zero number of
# train batches, val batches and a sample grid have actually run. Its absence
# means either the pre-flight silently did nothing (the 63539936 failure) or
# the copy of pipeline2_compositional.py in $PROJECT_DIR is old enough not to
# print it -- which is its own thing worth stopping for.
if ! grep -q "PREFLIGHT_OK" "$PREFLIGHT_LOG"; then
    echo "PRE-FLIGHT DID NOT REPORT PREFLIGHT_OK." >&2
    echo "Either it exited 0 without running a single step -- exactly how job" >&2
    echo "63539936 got through -- or the pipeline2_compositional.py in" >&2
    echo "$PROJECT_DIR predates the sentinel. Re-sync and resubmit. Refusing" >&2
    echo "to pay for ~1h of staging on an unverified build." >&2
    rm -rf "$PREFLIGHT_OUT"
    exit 1
fi
rm -rf "$PREFLIGHT_OUT" "$PREFLIGHT_LOG"
echo "== pre-flight passed (PREFLIGHT_OK seen) =="

# --- paths -------------------------------------------------------------
LOCAL="${TMPDIR:-/tmp}/vshonnav.${SLURM_JOB_ID}"
mkdir -p "$LOCAL"
echo "Staging to $LOCAL ..."

# PARALLEL STAGING. One rsync stream gets ~5 MB/s out of BeeGFS on this many
# small files: 64114659 spent 2 h 18 min here on the 40 GB of data with a
# near-empty cache, and 64285523 sat 4 h+ once the cache held every train/val
# render plus its VAE latents (~70k more files) -- long enough for Research
# Computing to flag the idle GPU and schedule the job for cancellation. The
# cost is per-file latency, not bandwidth, so N rsyncs over disjoint slices of
# the file list run close to N times faster. Temp files of a concurrent cache
# writer (*.tmp*) are skipped, and a file that vanishes before or during the
# copy (--ignore-missing-args, rsync exit 24) is not an error.
STAGE_STREAMS="${STAGE_STREAMS:-12}"
stage() {   # stage SRC DST: copy SRC/ into DST/ with $STAGE_STREAMS rsyncs
    local src=$1 dst=$2 list p s rc=0 pids=()
    list=$(mktemp "$LOCAL/.stage.XXXXXX")
    ( cd "$src" && find . ! -type d ! -name '*.tmp*' ) > "$list"
    split -n "r/$STAGE_STREAMS" "$list" "$list.part."
    mkdir -p "$dst"
    for p in "$list".part.*; do
        rsync -a --ignore-missing-args --files-from="$p" "$src/" "$dst/" &
        pids+=($!)
    done
    for p in "${pids[@]}"; do
        wait "$p" || { s=$?; [ "$s" -eq 24 ] || rc=$s; }
    done
    echo "  staged $(wc -l < "$list") files from $src ($STAGE_STREAMS streams, rc=$rc): $(date)"
    rm -f "$list" "$list".part.*
    return "$rc"
}

# A NEW cache directory: the renderer changed (sky rule, cache v6), and the
# legacy coarse_cache/ belongs to the legacy data. Empty on the first run;
# epoch 1 fills it (~2 h) and it is synced back at the end for next time.
mkdir -p /scratch/vshonnav/deepcamera/coarse_cache_v4data
stage /scratch/vshonnav/deepcamera/coarse_cache_v4data "$LOCAL/coarse_cache"
stage "$V4"                                            "$LOCAL/carla_data"   # ~40 GB
if [ "$AMODAL_NEEDS_DATA" = "1" ]; then
    stage /scratch/vshonnav/deepcamera/coarse_cache_amodal "$LOCAL/coarse_cache_amodal"
    stage "$AMODAL_SRC"                                    "$LOCAL/carla_data_amodal"
fi
amodal_args "$LOCAL/carla_data_amodal" "$LOCAL/coarse_cache_amodal"
# rsync -a /scratch/vshonnav/real_street/          "$LOCAL/real_street/"   # uncomment with --real_dir
df -h "$LOCAL"
echo "Staging done: $(date)"

DATA_DIR="$LOCAL/carla_data"
CACHE_DIR="$LOCAL/coarse_cache"
PROJECT_DIR=/scratch/vshonnav/deepcamera
# A NEW checkpoint directory. Never train into checkpoints_comp/: _prune()
# keeps the last 3 checkpoint_epoch*.pt of whatever is in the directory and
# best.pt is overwritten by name, so mixing runs would delete the legacy
# checkpoints and mislabel which run a best.pt came from.
# Since 2026-10-03 the trainer REFUSES a fresh run into a directory that
# already holds checkpoints (stale_run_files) -- after staging, so ~20 min
# lost rather than a run's checkpoints. Before the first run of the
# no-pixel-loss recipe, move the blurry v4 run aside on Sol:
#   mv /scratch/vshonnav/deepcamera/checkpoints_comp_v4 /scratch/vshonnav/deepcamera/checkpoints_comp_v4_blurry_64114659
OUT_DIR=$PROJECT_DIR/checkpoints_comp_v4
if [ "$ABLATION" != "none" ]; then
    OUT_DIR=${OUT_DIR}_abl_${ABLATION}
fi
if [ "$AMODAL" != "0" ]; then
    OUT_DIR=${OUT_DIR}${AMODAL_SUFFIX}
fi
if [ -n "$RUN_TAG" ]; then
    OUT_DIR=${OUT_DIR}_${RUN_TAG}
fi
mkdir -p "$OUT_DIR"
cd "$PROJECT_DIR" || exit 1

echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "GPU        : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Start time : $(date)"
echo "Data dir   : $DATA_DIR"
echo "Checkpoint : $OUT_DIR"
echo "=========================================="

# --- run -------------------------------------------------------------------
# History:
#  * 62908990 -- OOM at epoch 1 (all loss terms in one backward, fp32).
#  * 62917472 -- smoke test passed (3 epochs). Found ident/inv flat because
#    they sampled all timesteps; fixed with consistency_t_max=250.
#  * 63136347 -- epochs 101-200, ~13 min/epoch. Recipe v2 ran clean and
#    the rebalance worked (equiv's weighted share collapsed as intended,
#    val_anchor 0.049 -> 0.034). BUT val_psnr_x0 went 20.90 -> 21.05 in
#    100 epochs and the NEW pixel/perceptual terms moved only 8%/3%.
#    ROOT CAUSE FOUND, and it invalidates the 'plateau' reading of BOTH
#    this run and 62970486: ExponentialLR(gamma=0.95) stepped once per
#    EPOCH with its state restored across resumes, so
#      lr = 1e-4 * 0.95^(N-1)  ->  epoch 44: 1.1e-5 (9x down)
#                                  epoch 100: 6.2e-7 (160x down)
#                                  epoch 200: 3.7e-9 (27,000x down)
#    The PSNR 'plateau' at epoch 44 is exactly where the LR stopped
#    mattering. The pixel loss was introduced at epoch 101 into a model
#    training at 6e-7 -- it could not possibly have moved. The sibling
#    ControlNet backend independently hit the same bug (~1e-25 by epoch
#    900). NOTHING here was ever evidence of a model or loss ceiling.
#  * 63098303 -- recipe v2, died on the FIRST step of epoch 101:
#    'backward through the graph a second time'. _pixel_loss returns l1
#    AND perceptual, which SHARE one graph (both descend from the same
#    decoded pred_img), and train_epoch backward'd them separately -- the
#    first call freed the graph out from under the second. Fixed with a
#    bw_joint() helper that backwards their weighted SUM in one call.
#    Cost ~1h of staging to discover, which is why the PRE-FLIGHT block
#    above now exists.
#  * 62970486 -- 100 epochs, ~20.4 min/epoch (~34h wall). THE BREAKTHROUGH
#    RUN and the one that exposed the next bug:
#      + MODE COLLAPSE IS SOLVED. Epoch-100 samples actually reconstruct the
#        target scene (the museum facade, the brick block, the arcade all
#        recognisably match tgt) -- vs epoch 3 where 6 of 8 val samples
#        produced the identical unrelated "pine tree" image. The
#        compositional conditioning works.
#      + The low-t fix worked mechanically: ident 0.23->0.05, inv 0.34->0.075.
#      - BUT train_equiv ROSE 0.076 -> 0.283 and ended as 58% OF TOTAL LOSS,
#        while the anchor (the only ground-truth-tied term) was 18%. Equiv
#        compares two MODEL outputs, so its cheapest minimiser is making G
#        delta-invariant again -- at w=0.5 it was an active pull back toward
#        the collapse the run had just escaped. Same class of bug as the
#        ControlNet backend's lambda_recon=0.5.
#      - val_psnr_x0 climbed 19.84 -> ~20.9 by epoch 44 then went FLAT for
#        56 more epochs. Samples are recognisable but hazy/washed out --
#        unsurprising, since every loss term was a latent MSE and the model
#        had NO pixel supervision anywhere.
#
# THIS RUN changes the recipe (all defaults in SLConfig, all overridable):
#   1. w_compose 0.5 -> 0.05, plus a 10-epoch linear warmup ramp on all
#      three consistency weights, so they can't dominate early again.
#   2. NEW pixel-space anchor: L1 + VGG-perceptual on the decoded low-t x0
#      vs tgt_rgb (w_pixel=1.0, w_percep=0.5), gated by heavy_every. This
#      is the direct fix for the haziness -- the first term in this trainer
#      that optimises pixels at all.
#   3. min-SNR-gamma=5 on the anchor (standard fix for a flat epsilon-loss).
#   4. consistency_every=4 -- the 3 consistency terms are ~4 of the ~6 UNet
#      forwards/step, so this should take ~20.4 -> ~9-11 min/epoch. THE
#      iteration-speed lever.
#   5. cond_dropout_p=0.1 trains a null embedding so `infer --guidance_scale`
#      (classifier-free guidance) becomes available. Free during training.
# RESUMING from epoch 100 -- that checkpoint solved mode collapse and is
# worth keeping; load_checkpoint tolerates the composer's new null_token.
#
# Escape hatches if it OOMs or stalls: --consistency_every 8, --w_pixel 0
# --w_percep 0, --no_grad_checkpoint (faster, more memory), --no_compile.
# THIS RUN: the LR fix. Resumes the epoch-200 weights (they are fine --
# they solved mode collapse) but with a LIVE learning rate:
#   * --lr_schedule cosine, built PER RUN over epochs 201-400 and stepped
#     per batch, warming up over 300 steps to 1e-4 then decaying to a
#     FLOOR of 5e-6 (vs the old schedule's 1.3e-13 at epoch 400).
#   * load_checkpoint no longer restores lr_sched state -- that restore
#     is what compounded the decay across resumes.
#   * the LR is now printed every epoch. Not logging it is why this hid.
# Also: w_percep 0.5 -> 0.15 and w_pixel 1.0 -> 2.0 (63136347's logs put
# perceptual at ~5.5x the anchor's gradient share), and train_epoch now
# prints every term's RAW mean plus its WEIGHTED SHARE of the gradient
# budget -- the check that would have caught lambda_recon=0.5,
# w_compose=0.5 and w_percep=0.5 a run earlier each time.
# And the sample grid finally uses classifier-free guidance (scale 3.0);
# the null embedding has been trained since 63136347 but sample()
# defaulted to 1.0, so no grid has ever used it. Free sharpness.
# THIS RUN fixes the measurement, then the model.
#
# 63231002 proved the LR fix worked mechanically (lr 1e-4 -> 5e-6 cosine,
# raw_anchor 0.0326 -> 0.0254, a real 22% fit improvement) yet val_psnr_x0
# stayed ~20.9 and raw_percep sat at ~1.42 for 200 epochs. Two causes, both
# now fixed:
#
#  1. val_psnr_x0 WAS MEANINGLESS. validate() called _pred with no t_max,
#     so t ~ U(0,1000); a single-step x0 estimate at high t is nearly pure
#     noise, making ~20.9 dB an irreducible floor that could not move no
#     matter how good the model got. That number drove the 'plateau'
#     reading of 62970486, 63136347 AND 63231002. It is now capped at
#     pixel_t_max and renamed val_psnr_x0_lowt, and a REAL metric was
#     added: _sampled_eval runs the actual multi-step sampler with CFG on a
#     FIXED 16-image val subset with a FIXED seed and reports sampled_psnr
#     + sampled_lpips every 5 epochs. best.pt is now chosen by
#     sampled_lpips. THIS is the number to read from here on.
#
#  2. The pixel/perceptual term decoded an x0 estimate at t<=250, where
#     that estimate is still badly wrong -- so ~40% of the gradient budget
#     went into a term whose value was mostly sampling noise and which
#     therefore never moved. Now pixel_t_max=100.
#
# Two more changes, both aimed at the generalisation gap 63231002 exposed
# (train anchor -22% while val went flat, on 4500 scenes / 381M params):
#  3. EMA (decay 0.999) over all trainable weights. validate, the sampled
#     eval, the sample grid and best.pt all now use the EMA weights.
#  4. Horizontal-flip augmentation (p=0.5), TRAIN ONLY. Geometrically
#     exact -- negates yaw, mirrors actor u -> 1-u and camera-space X.
#     Free 2x data. Verified involutive before shipping.
#
#  * 63539936 -- died at epoch 401, step 0:
#      AttributeError: 'CompositionalTrainer' object has no attribute
#      '_flip_aug'
#    The flip-augmentation CALL SITE was added to train_epoch and the METHOD
#    BODY was not. Nothing subtle about the bug; what matters is the two ways
#    it got all the way to a compute node.
#      1. The pre-flight block above -- added after 63098303 for exactly this
#         class of failure -- ran with `--num_epochs 1 --resume
#         checkpoint_epoch0400.pt`, so range(401, 2) was empty. It printed
#         "Training complete." and exited 0 without executing a step. It has
#         been a no-op on every resume since it was written. Fixed three ways
#         in the pre-flight block above; see the comment there.
#      2. Nothing checked, statically, that a called method exists. That is a
#         0.2-second AST question and it now runs in the sanity block as
#         selfcall_check.py, ahead of the module loads.
#    _flip_aug is now defined and its geometry is verified rather than
#    asserted: involution (flip twice == identity) on every field, plus
#    field-by-field checks that sin(yaw) negates while cos(yaw) does not,
#    that pose X negates while Y/Z/log Z/w/h/class do not, that actor crops
#    mirror with their layout, that padded actor slots keep tgt_uv = 0, and
#    that unflipped rows come back bit-identical.
#
# THIS RUN also carries two fixes that are about the PAPER, not the crash:
#   * _load_bundle now APPLIES the checkpoint's EMA weights. It was saving
#     them and ignoring them on load, so `infer`, `probe_equivariance`,
#     `eval_perception` and every path in pipeline2_provenance were scoring a
#     set of weights that best.pt was never selected for (best.pt is chosen
#     under `with self.ema.apply()`). With decay 0.999 those are different
#     models. Since provenance is the evaluation half of the paper, that was
#     a live threat to the headline numbers.
#   * the in-training sampled metric is renamed sampled_lpips ->
#     sampled_vggp. It is raw VGG16 relu1_2/2_2/3_3 feature distance with no
#     learned calibration, i.e. NOT LPIPS. pipeline2_provenance's
#     PerceptualScorer already says so in its own docstring; this backend was
#     the last place in the project still using the wrong word, and a
#     mislabelled metric is a bad thing to carry into a submission.
#
# The un-clamped compose_delta_deg + sample_syn_delta_pair change is in too.
# Measured over 200k draws: the OLD independent-sample-then-clamp scheme
# clamped the composed delta on 68.0% of samples (pitch 14.5%, yaw 25.0%,
# height 50.1%) -- i.e. for two thirds of samples the equivariance term's
# one-shot target was a DIFFERENT CAMERA than the sequential path reached.
# The paired sampler keeps the composition exact and in range on 100% of
# draws, with both legs individually in range and a median |d2| of ~40 deg
# (no degenerate second move). That reopens the question of whether
# w_compose 0.5 -> 0.05 was the right call: the rising train_equiv it was
# meant to fix has a simpler explanation in the clamp. Worth re-testing
# w_compose AFTER this run establishes a clean baseline -- not during.
#
#  * 63750583 -- epochs 401-550, ran clean, and made the model WORSE: the
#    epoch-550 samples are blurry and mirror-smeared where epoch 400's were
#    sharp. Cause: the new flip augmentation. It mirrored `tgt`, but the
#    anchor, pixel and NLL losses fetch the target LATENT from VAELatentCache,
#    which is keyed by sample name and only encodes the image it is handed on
#    a cache MISS. The cache was warm, so every mirrored row trained against
#    its UNmirrored latent -- half of every batch said "given the mirrored
#    scene, produce the original". The logs show it at the 400 -> 401 boundary:
#    raw_pix jumped 3.5x (0.058 -> 0.200) even though pixel_t_max fell
#    250 -> 100 in the same run, which should have made it smaller, and
#    raw_anchor, falling for 200 epochs, reversed (0.025 -> 0.037).
#    Fixed: mirrored rows are re-keyed (FLIP_KEY_SUFFIX) so the cache stores
#    the mirrored latent, and _check_latent_cache now re-encodes the first
#    batch of every epoch and STOPS training if any cached latent disagrees
#    with its image -- a guard for the whole bug class, not just flips.
#    Reproduced against the real VAELatentCache in test_backends_smoke.py.
#    Second finding: the selection metric rewards blur. The sharp epoch-400
#    weights scored vggp 3.34 / 11.92 dB at the pre-flight; the visibly
#    blurrier epoch-550 ones 2.55 / 12.25 dB. best.pt is now chosen by
#    vggp * max(1, 0.8 / sampled_sharp), where sampled_sharp is the Laplacian-
#    energy ratio of generated to target (1.0 = as sharp as ground truth).
#
# THIS RUN is a FRESH start on carla_data_v4 with everything above plus:
#   * the renderer's sky rule fixed (coarse cache v6). It labelled every hole
#     above the topmost filled pixel of its column as sky; on 40 real v4 pairs
#     49% of that "sky" was road or building (57% at >= 20 deg turns),
#     12-18% of every frame -- the conditioning told the model "sky" over road.
#     Now sky = the pixel's ray lands on sky in the source photo: 1.0% wrong.
#   * the sampled eval reports small and LARGE turns separately (half of its
#     fixed subset is the largest-|yaw| val samples): sampled_*_std/_large.
#
# Escape hatches: --flip_aug_p 0 , --ema_decay 0 , --sampled_eval_every 999.
python pipeline2_compositional.py train \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUT_DIR" \
    --coarse_cache_dir "$CACHE_DIR" \
    --batch_size 8 \
    --num_epochs "$NUM_EPOCHS" \
    --lr 1e-4 \
    --lr_schedule cosine \
    --save_every 5 \
    --ablation "$ABLATION" \
    ${RECIPE_ARGS[@]+"${RECIPE_ARGS[@]}"} \
    ${AMODAL_ARGS[@]+"${AMODAL_ARGS[@]}"} \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --mixed_precision bf16 \
    ${COMPILE_ARGS[@]+"${COMPILE_ARGS[@]}"}
    # RECIPE=parity, what to watch: the new "gradient" table (each term's own
    #   gradient norm and its share; the pre-clip norm and how often the clip
    #   engaged), raw_recon, sampled_sharp moving toward ControlNet's ~1.1, and
    #   the sampled score against cap (1.955) / ControlNet (1.954), epochs 60-100.
    # AMODAL=1, what to watch: the "loss composition" table's amod_enc and
    #   amod_tgt shares (the weights are first guesses -- see SLConfig; aim
    #   for ~10-25% each and adjust with EXTRA_ARGS="--w_amodal_enc ..."),
    #   raw_amod_enc falling, and sampled_sharp staying >= ~1 (amod_tgt is a
    #   latent epsilon-MSE, not a pixel x0 loss, but this project has been
    #   bitten by auxiliary terms three times).
    # AMODAL=data: amod_enc reads 0 (it does not run) and amod_tgt is the
    #   plain masked loss on the real target. Give it EXACTLY the arm's
    #   EXTRA_ARGS (--w_amodal_tgt, --amodal_every, ...) or it is no control.
    # To continue after a timeout, add:
    #   --resume "$OUT_DIR"     (its newest checkpoint; or one checkpoint file)
    # (the LR schedule is rebuilt over the remaining epochs by design; add
    # --lr_origin_epoch 1 to continue the original one instead).
    # checkpoints carry ControlNet + composer + uncertainty head + the UNet
    # LoRA adapter (+ discriminator if --real_dir was used) -- still far
    # smaller than a full SD .pth. _prune keeps the last 3 + best.pt.
    #
    # WHAT TO WATCH, in priority order:
    #   train_pix / train_percep -- should fall steadily. If they don't, the
    #     pixel anchor isn't helping and the haziness has another cause.
    #   sampled_psnr / sampled_vggp / sampled_sharp -- THE numbers. Every 5
    #     epochs on a fixed 16-image val subset (8 first-N + 8 largest turns),
    #     fixed seed, real multi-step sampler with CFG, EMA weights.
    #     sampled_sharp well below ~0.8 means the output is going soft, even
    #     if vggp improves -- 63750583's failure. The "by turn size" line is
    #     the 40-60 deg signal.
    #   "latent-cache consistency: min corr" at each epoch start -- ~1.0.
    #     Training stops by itself if it drops below 0.9.
    #   train_equiv -- should now stay SMALL (it's weighted 10x lower and
    #     ramped). If it climbs back to dominate, cut w_compose again.
    #   min/epoch in the timestamps -- confirm the consistency_every=4
    #     speedup actually landed (~9-11 vs 20.4).

echo "Training finished: $(date)"

# Sync the coarse-render + VAE-latent cache back (this run may have added
# new 'tgt' VAE latents for val samples the ControlNet runs never touched).
# Non-fatal -- see pipeline2_controlnet.sbatch for why.
set +e
echo "Syncing cache back to persistent storage ..."
rsync -a "$CACHE_DIR/" /scratch/vshonnav/deepcamera/coarse_cache_v4data/
if [ "$AMODAL_NEEDS_DATA" = "1" ]; then
    rsync -a "$LOCAL/coarse_cache_amodal/" /scratch/vshonnav/deepcamera/coarse_cache_amodal/
fi
echo "Cache sync done: $(date)"
set -e
