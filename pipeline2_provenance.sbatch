#!/bin/bash

#SBATCH -N 1
#SBATCH -c 6
#SBATCH --mem=48G                # RealStreet-style estimator parse isn't used here
                                  # (CARLA GT maps), but scene_from_image does load
                                  # Depth-Anything + Mask2Former for the real-photo
                                  # commands at the bottom.
#SBATCH -G a100:1                # inference only, but the login node has no GPU
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-08:00:00            # FULL RUN: both backends, the whole val split (792),
                                  # split, all figures. Measured basis: job 63529983 did
                                  # n=200 provenance in 14 min and n=200 identity in 14
                                  # min, so n=500 is ~35 min each, x2 backends = ~2.5h,
                                  # plus the new perceptual scorer (~+10%), five model
                                  # loads per backend, and figures. 8h is deliberate
                                  # slack: this run is meant to produce the paper's
                                  # numbers in ONE queue wait rather than four.
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE

# --- environment (identical block to pipeline2_controlnet.sbatch) ----------
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load mamba/latest
source activate deepcamera
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# --- dependency gate: CHECK the env, never modify it -----------------------
# Until 2026-10-19 every job ran `mamba install -c conda-forge libstdcxx-ng`
# against the SHARED deepcamera env (the training scripts also ran an unpinned
# pip install). Jobs 66072260 / 66072291 / 66072292 / 66072323, submitted
# within two minutes of each other, all died on their first project import
# with "No module named 'cv2'": OpenCV was gone from the env. Several jobs
# re-solving one env at the same moment is a known way to break it. So jobs no
# longer install anything. Install a missing package ONCE, from a login node,
# with none of your jobs running, then resubmit:
#   module load mamba/latest && source activate deepcamera
#   pip install opencv-python-headless        # or whatever the gate names
# lpips is optional: without it the calibrated *_lpcal_* columns are skipped.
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

PROJECT_DIR=/scratch/vshonnav/deepcamera
# 2026-09-25: carla_data_v4 (fixed geometry, held-out towns). Every legacy
# result used the pre-fix renderer -- including a sky rule that filed ~half
# of its "sky" pixels (road and facades, measured) into the easy stratum --
# so nothing produced from here may be paired with a legacy JSON.
DATA_DIR=$PROJECT_DIR/carla_data_v4

# WHICH HELD-OUT SPLIT. val = Town02 (development: tune, debug, iterate).
# test = Town05 (the thesis numbers; run it once the recipe is frozen, and
# never tune on it). Pass through sbatch: --export=ALL,SPLIT=test
# TEST-TOWN PLAN (declared 2026-10-27, before any test-split result exists).
# Models, each its epoch-100 checkpoint (latest, no selection on test):
#   compositional_parity_grounded_alift (METHOD), compositional_parity_grounded,
#   controlnet_alift, controlnet -- the 2x2 of refiner x amodal completer.
# Seeds: K=3 (EVAL_SEED 0, 1, 2), one job each scoring all four, merged with
# merge_seeds into test_seeds3; the merged root carries the numbers.
# Headline rows, fixed now: per-actor psnr_model / percep_model (all, person,
# heavily_occluded); whole-image psnr_all and percep_disocc; and, from
# pipeline2_amodal_eval.sbatch SPLIT=test (one seed), hidden person parts
# (person / occluded). Everything else is secondary. No setting is tuned on
# test; a failed job is rerun as is, not changed.
# Added AFTER the results (2026-10-27): the per-seed tables showed psnr_all
# moving by up to 0.23 dB between seeds, so compare now also reports
# seed-aware intervals on merged roots. Same rows, same data; only the
# intervals widen. Per-actor verdicts are unchanged by it.
SPLIT="${SPLIT:-val}"
case "$SPLIT" in
    val|test) ;;
    *) echo "SPLIT must be val or test, got '$SPLIT'" >&2; exit 1 ;;
esac
echo "Split: $SPLIT"

# WHICH BACKEND TO EVALUATE.
#   sbatch pipeline2_provenance.sbatch                      -> compositional
#   BACKEND=controlnet sbatch pipeline2_provenance.sbatch   -> ControlNet
#
# Default is compositional: it holds the method contribution (per-actor amodal
# codes, scene-graph-conditioned composition, the cycle/equivariance terms),
# and it is the branch whose numbers the paper rests on. The ControlNet branch
# is the ablation -- evaluate it too, with the SAME commands, so the comparison
# is apples-to-apples rather than two differently-defined metrics.
#
# --export=NONE wipes the submitting shell, so BACKEND must be passed through
# sbatch's own export, not inherited: use --export=ALL,BACKEND=controlnet, or
# just edit the default here.
# BACKENDS is now a LIST. The default runs BOTH, because the comparison IS the
# result: compositional carries the method contribution, ControlNet is the
# ablation that says whether the scene-graph conditioning is what does the
# work. Running them in one job also means one queue wait and one set of
# numbers that landed together, rather than two runs someone has to remember
# were measured against the same code.
BACKENDS="${BACKENDS:-compositional controlnet}"
# Matched ablations (week 4) are named compositional_abl_<ablation>; each reads
# checkpoints_comp_v4_abl_<ablation>/ and writes its own results dir, e.g.
#   --export=ALL,SPLIT=val,BACKENDS="compositional compositional_abl_no_actor_tokens"
# The ablation itself is restored from the checkpoint (ck["slc"]), so the
# evaluation conditions the model exactly as it was trained.
# Any other compositional run is compositional_<suffix> -> checkpoints_comp_v4_<suffix>/,
# i.e. the dir pipeline2_compositional.sbatch writes for RUN_TAG=<suffix>
# (2026-10-07 backbone runs: compositional_cap, compositional_nocons). An
# ablation on a recipe variant is compositional_abl_<ablation>_<tag>, e.g.
# ABLATION=no_actor_tokens RUN_TAG=cap -> compositional_abl_no_actor_tokens_cap.
# Likewise controlnet_<tag> -> checkpoints_cn_v4_<tag>/ (2026-10-25: AMODAL_LIFT=1
# in pipeline2_controlnet.sbatch writes checkpoints_cn_v4_alift). Paired with
# METHOD (the fair comparison when METHOD shares its front-end) and with
# plain controlnet (what the front-end does to the baseline):
#   --export=ALL,SPLIT=val,FIGURES=0,SWEEP=0,GALLERY=0,METHOD=compositional_parity_grounded_alift,BACKENDS="controlnet_alift"
#
# METHOD (2026-10-10) is the reference run: every other compositional backend
# is compared against it AND against ControlNet, and the gallery shows its 30
# worst people. Default plain `compositional` = what every earlier job did,
# with the same output names. The cap backbone tied ControlNet (64893407), so
# its ablations pair with cap, not with the small model:
#   --export=ALL,SPLIT=val,METHOD=compositional_cap,BACKENDS="compositional_cap compositional_abl_no_actor_tokens_cap controlnet"
# METHOD (and controlnet) need not be in BACKENDS if their results are already
# under this RESULTS_ROOT from an earlier job, but rescoring them in the same
# job keeps every number on the same code.
# Any compositional name may also carry an actor-guidance alias __ag<value>
# (2026-10-19): the same checkpoint sampled with --actor_guidance <value>, into
# its own results dir -- see split_backend below. Not controlnet, and not a
# compositional_abl_no_actor_tokens* run: neither has an actor stream to guide.
# Names are validated (and the comparisons planned) by pipeline2_provenance.py
# plan_compares, below, once the modules are known to be in step.
METHOD="${METHOD:-compositional}"
echo "Backends this run: $BACKENDS | reference method: $METHOD"
# No coarse_cache here on purpose: pipeline2_provenance.py renders every view
# fresh through CoarseRenderer (it needs the instance map, which the cache does
# not store), so it neither reads nor writes the cache the training job stages.
# That is what makes running the two jobs at the same time safe on that axis.
# Per-backend results dir: the whole point of running both is comparing them,
# and a shared directory would have the second run silently overwrite the
# first's JSONs -- the same class of "two different models, one set of numbers"
# hazard the checkpoint snapshot below exists to prevent.
# One results root per data generation AND split: `compare` pairs whatever
# JSONs sit under the root, so val, test and legacy must never share one.
RESULTS_ROOT=$PROJECT_DIR/paper_results_v4/$SPLIT
# KNOWN-REGION BLEND (2026-10-11). KNOWN_BLEND=1 samples EVERY backend of the
# run with the coarse render's known latent cells pinned (ControlNet's
# known_blend, since 83d25d6 also in the compositional sampler) -- one setting
# for all backends, so the comparison stays fair -- into its own results root
# (<split>_kb1): `compare` pairs only like with like. With it on, KEPT is ~0 by
# construction (the observed pixels ARE the coarse render's); read D-LIFT /
# P-LIFT and per-actor scores. Sweep 65611842 (control run 64893406, epoch 90,
# val n=64, guidance 3): whole-image PSNR 15.94 -> 17.30, P-LIFT 0.042 -> 0.067,
# per-actor P-LIFT -0.098 -> -0.105. Default 0 = off, results as before.
# BUT on the two models that matter it HURTS every number (sweeps 65616510 /
# 65616511, same 64 val images, guidance 3): ControlNet PSNR 19.79 -> 19.15,
# P-LIFT 0.274 -> 0.249, actor P-LIFT +0.062 -> -0.096; cap 19.23 -> 18.68,
# 0.214 -> 0.192, +0.028 -> -0.103. A good model keeps handed content better
# than the coarse render it would be pinned to; blending only rescued the weak
# control. Keep it OFF for the tables (defaults were searched and are best).
#   sbatch --export=ALL,KNOWN_BLEND=1,METHOD=...,BACKENDS="..." pipeline2_provenance.sbatch
KNOWN_BLEND="${KNOWN_BLEND:-0}"
KB_ARGS=()
if [ "$KNOWN_BLEND" != "0" ]; then
    KB_ARGS=(--known_blend "$KNOWN_BLEND")
    RESULTS_ROOT=${RESULTS_ROOT}_kb${KNOWN_BLEND}
fi
# ESTIMATED GEOMETRY (2026-10-28). GEOMETRY=estimated lifts every source photo
# from the estimators a real photo gets (Depth Anything + Mask2Former; eval_all
# --geometry estimated) instead of CARLA's ground truth, into its own root
# (<split>_estgeo[_h<CAMERA_HEIGHT>]). The scored actors stay the ground
# truth's, so `compare` pairs it with the GT root actor for actor. The
# estimators' maps are cached in geometry_cache/ and shared by every backend
# and seed. CAMERA_HEIGHT=<m> rescales predicted depth to that camera height
# (default: the depth model's own scale). Only eval_all runs this way, so
# FIGURES=0 SWEEP=0 GALLERY=0. The two models must be in the HF cache: download
# them once on a LOGIN node (compute nodes may be offline):
#   python -c "from transformers import pipeline, AutoImageProcessor, Mask2FormerForUniversalSegmentation as M; pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf'); AutoImageProcessor.from_pretrained('facebook/mask2former-swin-small-cityscapes-panoptic'); M.from_pretrained('facebook/mask2former-swin-small-cityscapes-panoptic')"
#   sbatch --export=ALL,SPLIT=val,GEOMETRY=estimated,FIGURES=0,SWEEP=0,GALLERY=0,METHOD=...,BACKENDS="..." pipeline2_provenance.sbatch
# After the evals (2026-10-30, plan Week 1 C), the same job pairs each backend
# with ITS OWN ground-truth run on the same images and actors (compare
# --results_root_b; geo_<backend>.json: estimated MINUS GT, what the estimators
# cost that model) -- the GT run must already sit under the GT root, the same
# path without _estgeo -- and runs inspect_geometry (INSPECT_N samples, default
# 200): where the estimated scenes go wrong; INSPECT=0 skips it (2026-11-01:
# pipeline2_geometry_diag.sbatch does it more fully). The Week 1 job, the four
# 2x2 models:
#   sbatch -t 0-10:00:00 --export=ALL,SPLIT=val,GEOMETRY=estimated,FIGURES=0,SWEEP=0,GALLERY=0,METHOD=compositional_parity_grounded_alift,BACKENDS="compositional_parity_grounded_alift compositional_parity_grounded controlnet_alift controlnet" pipeline2_provenance.sbatch
# The calibrations and the edge filter (DEPTH_RULER, DEPTH_SCALE, DEPTH_EDGE) are
# below. 2026-11-10: DEPTH_CROSSFIT=<dir> predicts depth with the model
# fine-tuned on the training towns, cross-fitted by town
# (pipeline2_depth_finetune.sbatch's folder; root _<dir name>).
GEOMETRY="${GEOMETRY:-gt}"
GEO_ARGS=()
GEO_SUFFIX=""
case "$GEOMETRY" in
    gt) ;;
    estimated)
        GEO_ARGS=(--geometry estimated --geometry_cache "$PROJECT_DIR/geometry_cache")
        GEO_SUFFIX=_estgeo
        if [ -n "${CAMERA_HEIGHT:-}" ]; then
            case "$CAMERA_HEIGHT" in
                *[!0-9.]*|.*|*.) echo "CAMERA_HEIGHT must be metres like 1.6, got '$CAMERA_HEIGHT'" >&2; exit 1 ;;
            esac
            GEO_ARGS+=(--camera_height "$CAMERA_HEIGHT")
            GEO_SUFFIX=${GEO_SUFFIX}_h${CAMERA_HEIGHT}
        fi
        # 2026-10-31: the calibrations without a known camera height (both
        # constants from pipeline2_geometry_diag.sbatch's fit on the training
        # towns). DEPTH_RULER=<m>: people as rulers; DEPTH_SCALE=<s>: divide
        # predicted depth by s. Each adds to the root's name.
        if [ -n "${DEPTH_RULER:-}" ]; then
            case "$DEPTH_RULER" in
                *[!0-9.]*|.*|*.) echo "DEPTH_RULER must be metres like 1.7, got '$DEPTH_RULER'" >&2; exit 1 ;;
            esac
            GEO_ARGS+=(--depth_ruler "$DEPTH_RULER")
            GEO_SUFFIX=${GEO_SUFFIX}_r${DEPTH_RULER}
        fi
        if [ -n "${DEPTH_SCALE:-}" ]; then
            case "$DEPTH_SCALE" in
                *[!0-9.]*|.*|*.) echo "DEPTH_SCALE must be a factor like 1.44, got '$DEPTH_SCALE'" >&2; exit 1 ;;
            esac
            GEO_ARGS+=(--depth_global_scale "$DEPTH_SCALE")
            GEO_SUFFIX=${GEO_SUFFIX}_s${DEPTH_SCALE}
        fi
        # 2026-11-01: DEPTH_EDGE=<tau> leaves the pixels on a depth edge out of
        # the lifted scene (eval_all --depth_edge_tau; pick tau from
        # pipeline2_geometry_diag.sbatch's ruler_edge variants). Root: _e<tau>.
        if [ -n "${DEPTH_EDGE:-}" ]; then
            case "$DEPTH_EDGE" in
                *[!0-9.]*|.*|*.) echo "DEPTH_EDGE must be 1/m like 0.01, got '$DEPTH_EDGE'" >&2; exit 1 ;;
            esac
            GEO_ARGS+=(--depth_edge_tau "$DEPTH_EDGE")
            GEO_SUFFIX=${GEO_SUFFIX}_e${DEPTH_EDGE}
        fi
        # 2026-11-10: DEPTH_CROSSFIT=<dir> predicts depth with the model fine-tuned
        # on the training towns, cross-fitted by town (finetune_depth.py's folder,
        # pipeline2_depth_finetune.sbatch): val / test frames from its all/.
        # Root: _<dir name>.
        if [ -n "${DEPTH_CROSSFIT:-}" ]; then
            [ -d "$DEPTH_CROSSFIT" ] || { echo "DEPTH_CROSSFIT: no folder $DEPTH_CROSSFIT" >&2; exit 1; }
            case "$(basename "$DEPTH_CROSSFIT")" in
                *[!A-Za-z0-9_.-]*) echo "DEPTH_CROSSFIT's folder name must be plain (letters, digits, _ . -)" >&2; exit 1 ;;
            esac
            GEO_ARGS+=(--depth_crossfit "$DEPTH_CROSSFIT")
            GEO_SUFFIX=${GEO_SUFFIX}_$(basename "$DEPTH_CROSSFIT")
        fi
        RESULTS_ROOT=${RESULTS_ROOT}${GEO_SUFFIX}
        case "${INSPECT_N:-200}" in
            ''|*[!0-9]*) echo "INSPECT_N must be a sample count, got '$INSPECT_N'" >&2; exit 1 ;;
        esac
        ;;
    *) echo "GEOMETRY must be gt or estimated, got '$GEOMETRY'" >&2; exit 1 ;;
esac
# SEED-AVERAGED EVALUATION (2026-10-19). EVAL_SEED=k samples EVERY backend
# with sampler seed k (eval_all --seed: one seed for all samples and both
# backends, so the pairing holds) into its own root <root>_seed<k>. Seed 0 is
# the plain root, i.e. every earlier result. Declare K before looking, run
# one job per seed, then average per sample and compare the merged root:
#   python pipeline2_provenance.py merge_seeds --backends <B...> \
#       --roots <root> <root>_seed1 <root>_seed2 --out_root <root>_seeds3
#   python pipeline2_provenance.py compare --results_root <root>_seeds3 ...
# On a merged root, compare also re-reads each seed's own pass and prints
# SEED-AWARE INTERVALS (2026-10-27): every image in a pass starts from the same
# noise latent, so a seed shifts the whole table and the image bootstrap alone
# misses it. Quote those intervals for a merged root.
# A seed pass only needs eval_all:
#   sbatch --export=ALL,EVAL_SEED=1,FIGURES=0,SWEEP=0,GALLERY=0,METHOD=...,BACKENDS="..." pipeline2_provenance.sbatch
EVAL_SEED="${EVAL_SEED:-0}"
case "$EVAL_SEED" in
    ''|*[!0-9]*) echo "EVAL_SEED must be a non-negative integer, got '$EVAL_SEED'" >&2; exit 1 ;;
esac
EVAL_SEED=$((10#$EVAL_SEED))                  # "02" -> 2: one name per seed
SEED_ARGS=()
if [ "$EVAL_SEED" != "0" ]; then
    SEED_ARGS=(--seed "$EVAL_SEED")
    RESULTS_ROOT=${RESULTS_ROOT}_seed${EVAL_SEED}
fi
# RESULTS_SUFFIX (optional) is appended the same way, to keep a variant's
# results apart: compare pairs whatever sits under one root.
RESULTS_SUFFIX="${RESULTS_SUFFIX:-}"
if [ -n "$RESULTS_SUFFIX" ]; then
    case "$RESULTS_SUFFIX" in
        *[!A-Za-z0-9_-]*) echo "RESULTS_SUFFIX may only use [A-Za-z0-9_-], got '$RESULTS_SUFFIX'" >&2; exit 1 ;;
    esac
    RESULTS_ROOT=${RESULTS_ROOT}_${RESULTS_SUFFIX}
fi
# FIGURES=0 skips export_views / orbit / edit_scene in every backend; SWEEP=0
# skips the inference-knob sweep. Both on by default, as before.
FIGURES="${FIGURES:-1}"
SWEEP="${SWEEP:-1}"
# SWEEP_AG="3 4 5 6": actor-token guidance as a third sweep axis, for the
# compositional backends with an actor stream only -- not controlnet, not a
# compositional_abl_no_actor_tokens* run (an __ag alias sweeps at its own
# value; 'none' keeps the off setting in the grid). It multiplies the sweep's
# cost by up to the number of values: cells the sampler runs two-branch anyway
# (e.g. a value equal to the guidance) are scored once, as off.
# Default empty = the sweep as before.
SWEEP_AG="${SWEEP_AG:-}"
AG_VALUE_RE='^([0-9]+([.p][0-9]+)?|none|off)$'
for v in $SWEEP_AG; do
    [[ "$v" =~ $AG_VALUE_RE ]] || {
        echo "SWEEP_AG: bad value '$v' (numbers >= 0, 4.5 or 4p5, or none)" >&2; exit 1; }
done
if [ "$GEOMETRY" = "estimated" ] && { [ "$FIGURES" != "0" ] || [ "$SWEEP" != "0" ] \
        || [ "${GALLERY:-1}" != "0" ]; }; then
    echo "GEOMETRY=estimated runs eval_all only: set FIGURES=0 SWEEP=0 GALLERY=0" \
         "(those commands lift from ground truth)" >&2
    exit 1
fi
echo "Known-region blend: $KNOWN_BLEND | eval seed: $EVAL_SEED | results root: $RESULTS_ROOT"
mkdir -p "$RESULTS_ROOT"
cd "$PROJECT_DIR" || exit 1

# The drift trap that cost job 62908089 an hour: python auto-adds the SUBMIT
# directory to sys.path, so `import pipeline2_provenance` can resolve against
# a copy that is NOT the one $PROJECT_DIR holds. Check the explicit paths.
echo "== required source files present in \$PROJECT_DIR =="
for f in pipeline2_carla_v2.py pipeline2_controlnet.py pipeline2_compositional.py pipeline2_provenance.py \
         check_geometry.py carla_data_v4_quarantine.tsv amodal_data.py amodal_completer.py; do
    [ -f "$PROJECT_DIR/$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- rsync it to Sol" >&2; exit 1; }
done
# ONE declarative gate instead of a hand-written assert list. That list is
# what failed job 63752033: it had just been extended for the compositional
# module and pp.Bundle, but not for pipeline2_controlnet._apply_ema_shadow --
# a function whose contract changed in the same edit. The dependencies now live
# in pipeline2_provenance.CONTRACT_MANIFEST, beside the code that uses them,
# and this walks the declaration, so adding a cross-module call updates the
# gate automatically. Static only (signatures + return annotations): ~2 seconds,
# no GPU, no model download. A drift check, not a smoke test.
python pipeline2_provenance.py check_contracts || {
    echo "FATAL: modules on Sol are out of step -- re-sync the files named above." >&2
    exit 1
}
if [ "$GEOMETRY" = "estimated" ]; then
    python -c "
from pipeline2_carla_v2 import Config
from transformers import AutoConfig
c = Config()
for m in (c.depth_model_id, c.seg_model_id):
    AutoConfig.from_pretrained(m)
print('estimators available:', c.depth_model_id, '+', c.seg_model_id)
" || { echo "FATAL: GEOMETRY=estimated needs both estimator models in the HF cache --" \
            "download them on a login node (see GEOMETRY above)" >&2; exit 1; }
fi
python -c "
import pipeline2_provenance as pp
print('provenance layer OK | MIN_ACTOR_PX', pp.MIN_ACTOR_PX,
      '| IGNORE_VISIBILITY', pp.IGNORE_VISIBILITY,
      '| backends: controlnet + compositional')
"
# The accepted backend names and the paired comparisons live in
# pipeline2_provenance.py (backend_name_ok / compare_plan, in its selftest), so
# this script cannot drift from them. A bad name stops the job here, before
# any GPU work. One 'a b file' line per comparison, a minus b.
COMPARE_PLAN=$(python pipeline2_provenance.py plan_compares --method "$METHOD" --backends $BACKENDS) || {
    echo "FATAL: bad BACKENDS / METHOD -- see the message above." >&2; exit 1; }
# Plan rows only, in case an import printed something to stdout.
COMPARE_PLAN=$(grep -E '^[A-Za-z0-9_]+ [A-Za-z0-9_]+ head_to_head[A-Za-z0-9_]*\.json$' <<< "$COMPARE_PLAN") || {
    echo "FATAL: plan_compares printed no comparisons" >&2; exit 1; }
echo "Paired comparisons planned (a - b -> file):"
echo "$COMPARE_PLAN" | sed 's/^/  /'
echo "=============================================="

# Samples that fail the GT-depth warp test (a camera inside or against
# something; check_geometry.py over every sample, 2026-09-26) never enter
# val or test numbers. Same committed list as the training jobs; idempotent.
[ -f "$PROJECT_DIR/carla_data_v4_quarantine.tsv" ] || {
    echo "MISSING: $PROJECT_DIR/carla_data_v4_quarantine.tsv -- rsync it with the code" >&2; exit 1; }
python check_geometry.py --data_dir "$DATA_DIR" --quarantine carla_data_v4_quarantine.tsv


# ── SELFTEST: now OPT-IN ────────────────────────────────────────────────────
# It caught two real bugs (63376493's CPU/CUDA generator, 63427339's stray
# batch axis) back when a plumbing mistake cost a whole queue slot to find.
# That is no longer the failure mode: _FailureTracker aborts eval_provenance
# and eval_identity after 3 consecutive sample failures, so a broken run now
# dies about two minutes in regardless. The 30-second gate has stopped paying
# for itself on every submit.
#
# It is still the cheapest way to check a REGRESSION after editing this file,
# and it needs nothing a login node does not have:
#     python pipeline2_provenance.py selftest
# Set SELFTEST=1 to run it inline here.
if [ "${SELFTEST:-0}" = "1" ]; then
    echo "== selftest (stubbed network, no GPU needed) =="
    python pipeline2_provenance.py selftest --output_dir "${TMPDIR:-/tmp}/selftest.${SLURM_JOB_ID}"
    rm -rf "${TMPDIR:-/tmp}/selftest.${SLURM_JOB_ID}"
    echo "== selftest passed =="
else
    echo "== selftest skipped (SELFTEST=1 to enable) =="
fi

# ─────────────────────────────────────────────────────────────────────────────
#  ONE BACKEND, END TO END
# ─────────────────────────────────────────────────────────────────────────────
FAILED_BACKENDS=""

# ACTOR-GUIDANCE ALIASES (2026-10-19). <name>__ag<value> is compositional run
# <name> -- the SAME checkpoint dir -- sampled with --actor_guidance <value>
# ('p' = decimal point: __ag5, __ag4p5), into its own results dir, so the
# compare loop pairs the inference lever against the run it is applied to.
# Make the alias METHOD to get alias - base and alias - controlnet:
#   --export=ALL,METHOD=compositional_parity_adrop__ag5,BACKENDS="compositional_parity_adrop__ag5 compositional_parity_adrop controlnet"
# plan_compares (above) has already validated every name and refused a
# controlnet alias; this uses the same pattern as
# pipeline2_provenance.split_backend_alias. Sets BK_BASE and BK_AG ("" = off).
split_backend () {
    local re='^(.+)__ag([0-9]+(p[0-9]+)?)$'
    if [[ "$1" =~ $re ]]; then
        BK_BASE="${BASH_REMATCH[1]}"; BK_AG="${BASH_REMATCH[2]//p/.}"
    else
        BK_BASE="$1"; BK_AG=""
    fi
}

# NOTE ON ERROR HANDLING IN HERE. This function is invoked as
# `if run_backend "$B"; then`, and bash suppresses errexit for the ENTIRE body
# of a function called from a condition context. So `set -e` does nothing in
# here and every failure that should stop this backend has to say so
# explicitly with `|| return 1`. Getting that wrong would be the worst of both
# worlds: a step fails, the script sails on, and the backend reports success
# with half its results missing.
run_backend () {
    local BACKEND="$1"
    local OUT_DIR RESULTS SRC_CKPT CKPT BASE AG
    local -a AG_ARGS=()
    # The checkpoint dir comes from the BASE name; results go under the full
    # (alias) name. AG_ARGS reaches eval_all and every figure command.
    split_backend "$BACKEND"; BASE=$BK_BASE; AG=$BK_AG
    if [ -n "$AG" ]; then
        if [ "$BASE" = controlnet ] || [[ "$BASE" == controlnet_* ]]; then
            echo "FATAL($BACKEND): controlnet has no actor stream to guide" >&2; return 1
        fi
        AG_ARGS=(--actor_guidance "$AG")
    fi
    case "$BASE" in
        compositional) OUT_DIR=$PROJECT_DIR/checkpoints_comp_v4 ;;
        controlnet)    OUT_DIR=$PROJECT_DIR/checkpoints_cn_v4 ;;
        controlnet_*)  OUT_DIR=$PROJECT_DIR/checkpoints_cn_v4_${BASE#controlnet_} ;;
        compositional_*) OUT_DIR=$PROJECT_DIR/checkpoints_comp_v4_${BASE#compositional_} ;;
    esac
    RESULTS=$RESULTS_ROOT/$BACKEND
    mkdir -p "$RESULTS"

    echo ""
    echo "############################################################"
    echo "# BACKEND: $BACKEND"
    echo "# checkpoints: $OUT_DIR"
    echo "# results:     $RESULTS"
    [ -z "$AG" ] || echo "# actor guidance: $AG (alias of $BASE)"
    echo "# started:     $(date)"
    echo "############################################################"

    # verify_checkpoints is plain torch.load + an "epoch" lookup, so it is
    # backend-agnostic despite living in pipeline2_controlnet.py.
    # CKPT_SELECT=best|latest. Default `latest`, and that default is a
    # correction, not a preference.
    #
    # Job 63532968 ran both backends from best.pt and the ablation came out
    # backwards -- ControlNet beat the compositional method on PSNR, disocc and
    # D-LIFT. But the two best.pt files were not chosen the same way.
    # ControlNet's was selected on decoded-sample PSNR. The compositional one
    # was epoch 298, selected by val_anchor -- an epsilon-MSE that
    # CompositionalTrainer._sampled_eval was written specifically to replace,
    # because it does not track output quality. Epochs 390-400 were sitting in
    # the same directory, trained with cosine LR, EMA and flip augmentation
    # that epoch 298 never saw.
    #
    # Comparing a method to its ablation through a checkpoint selected by a
    # metric the method's own authors discarded is not an ablation. Until both
    # sides have a best.pt chosen on sampled quality, `latest` is the closest
    # thing to a like-for-like comparison available.
    SRC_CKPT=$(python "$PROJECT_DIR/pipeline2_controlnet.py" verify_checkpoints \
        --output_dir "$OUT_DIR" --print_newest_only) || {
        echo "FATAL($BACKEND): no loadable checkpoint in $OUT_DIR" >&2; return 1; }
    if [ "${CKPT_SELECT:-latest}" = "best" ] && \
       python -c "import torch,sys; torch.load('$OUT_DIR/best.pt', map_location='cpu'); sys.exit(0)" 2>/dev/null; then
        SRC_CKPT="$OUT_DIR/best.pt"
    fi
    echo "Checkpoint selection: ${CKPT_SELECT:-latest} -> $SRC_CKPT"

    # ── SNAPSHOT BEFORE EVALUATING ──────────────────────────────────────────
    # A training job may be writing to the same $OUT_DIR. Two hazards, one of
    # them silent: _prune_old_checkpoints can unlink a periodic checkpoint
    # mid-eval, and best.pt is rewritten whenever training beats its bar -- so
    # the separate python processes below could each load a DIFFERENT model and
    # nothing in the output would say so. Copying once to node-local disk and
    # evaluating the frozen copy removes both, and makes the run reproducible.
    CKPT="${TMPDIR:-/tmp}/eval_ckpt.${SLURM_JOB_ID}.${BACKEND}.pt"
    cp "$SRC_CKPT" "$CKPT" || {
        echo "FATAL($BACKEND): could not snapshot $SRC_CKPT" >&2; return 1; }
    echo "Snapshotted $SRC_CKPT -> $CKPT ($(du -h "$CKPT" | cut -f1))"
    RUN_AG="$AG" RUN_SEED="$EVAL_SEED" python - "$SRC_CKPT" "$CKPT" "$RESULTS/run_info.json" <<'PY'
import json, sys, torch, datetime, os
import pipeline2_provenance as pp
src, snap, out = sys.argv[1:4]
ck = torch.load(snap, map_location="cpu")
info = {
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "source_checkpoint": src, "snapshot_path": snap,
    "epoch": ck.get("epoch"), "backend": pp.detect_backend(ck),
    "best_metric": ck.get("best_metric", "psnr"), "best_psnr": ck.get("best_psnr"),
    "trained_cond_dropout": (ck.get("config") or {}).get("cond_dropout_prob"),
    "unet_lora_rank": (ck.get("config") or {}).get("unet_lora_rank"),
    "hole_pixel_weight": (ck.get("config") or {}).get("hole_pixel_weight"),
    # What best.pt was actually selected on, when the trainer records it.
    # CompositionalTrainer.maybe_save_best now selects on sampled_lpips; a
    # checkpoint without this predates that and was selected on val_anchor.
    "best_sampled": ck.get("best_sampled"),
    "has_ema_shadow": bool((ck.get("ema") or {}).get("shadow")),
}
# WHICH RECIPE trained this checkpoint. Job 63532968's ablation was misleading
# precisely because the two sides came from different training recipes and
# different best-selection criteria, and nothing in the output said so. These
# fields are read straight from the compositional trainer's saved SLConfig, so
# a stale checkpoint announces itself in the results rather than in someone's
# memory of which run wrote it.
slc = ck.get("slc") or {}
info["recipe"] = {
    "has_sampled_eval": "sampled_eval_every" in slc,
    "lr_schedule": slc.get("lr_schedule"),
    "ema_decay": slc.get("ema_decay"),
    "flip_aug_p": slc.get("flip_aug_p"),
    "w_pixel": slc.get("w_pixel"),
    "w_percep": slc.get("w_percep"),
    "w_compose": slc.get("w_compose"),
}
info["selection"] = os.environ.get("CKPT_SELECT", "latest")
info["recipe"]["ema_decay_slc"] = slc.get("ema_decay")
info["recipe"]["sample_guidance"] = slc.get("sample_guidance")
# How this backend was SAMPLED in this job (2026-10-19): an __ag alias's
# actor guidance, and EVAL_SEED.
info["actor_guidance"] = float(os.environ["RUN_AG"]) if os.environ.get("RUN_AG") else None
info["eval_seed"] = int(os.environ.get("RUN_SEED") or 0)
json.dump(info, open(out, "w"), indent=2)
print("run_info:", {k: info[k] for k in ("epoch", "backend", "selection")},
      "| recipe:", info["recipe"])
PY


    # ── 1. HEADLINE TABLE ───────────────────────────────────────────────────────
    # Read GENERATIVE LIFT first. It is the single number that says whether the
    # diffusion stage is earning its place: model-minus-coarse PSNR restricted to
    # pixels no observed geometry reached. If it is negative at large deltas, the
    # paper's central claim is in trouble and no amount of extra training epochs
    # addresses it -- the honest move then is known_blend plus a reframed claim.
    # ── EVALS: ONE SAMPLING PASS, BOTH TABLES ───────────────────────────────
    # eval_provenance and eval_identity used to be two commands. Both walked the
    # same 500-sample val split, parsed the same scenes, rendered the same
    # coarse views, and ran the same 30-step CFG sampler with the same fixed
    # seed -- producing identical images -- and each loaded the full SD stack to
    # do it. Job 63636572 spent 115 minutes across two backends on one pass of
    # actual work. eval_all does it once. Same metrics, same JSONs.
    #
    # N_SAMPLES=0 (the default) scores the WHOLE split, so the per-stratum means
    # carry no sampling caveat. It used to be a fixed 500 -- the entire val split
    # until Town02 was topped up to 792, and the top-up is where its large turns
    # are: job 64285497's first 500 held 8 of the 230 turns >= 40 deg, so its
    # turn_40_60 row was n=8. Samples are read in name order, so a cap always
    # drops the newest collection, never a random subset. Timing (64285497):
    # n=500 took ~35 min (compositional) / ~25 min (ControlNet) per backend.
    N_SAMPLES="${N_SAMPLES:-0}"
    if [ "$N_SAMPLES" = "0" ]; then N_LABEL="whole $SPLIT split"; else N_LABEL="first $N_SAMPLES"; fi
    #
    # READ P-LIFT FIRST, THEN D-LIFT. Job 63532968 settled what D-LIFT alone can
    # say: negative in every stratum for both backends, with the coarse baseline
    # landing at ~13.2 dB -- exactly where a flat mid-grey rectangle lands
    # against a natural image. PSNR is minimised by the conditional mean, so on
    # a 100%-invented stratum a grey fill beats a sharp wrong guess by
    # construction. P-LIFT is the instrument that can decide it, and on 63636572
    # it did: compositional 0.0880 vs ControlNet 0.0690, RISING across delta
    # terciles (0.082/0.089/0.092) while ControlNet stayed flat.
    #
    # And check the PER-ACTOR FIDELITY table -- it needs no embedding headroom,
    # and it is where the crowded-scene claim actually lives (63636572:
    # compositional per-actor P-LIFT 0.1350 vs 0.0900, +50%).
    echo "== eval_all ($N_LABEL; provenance + per-actor in one pass) =="
    python pipeline2_provenance.py eval_all \
        --checkpoint "$CKPT" --data_dir "$DATA_DIR" --split "$SPLIT" \
        --n_samples "$N_SAMPLES" --min_identity_box 28 --mixed_precision bf16 \
        ${KB_ARGS[@]+"${KB_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
        ${AG_ARGS[@]+"${AG_ARGS[@]}"} ${GEO_ARGS[@]+"${GEO_ARGS[@]}"} \
        --out_provenance "$RESULTS/provenance_eval.json" \
        --out_identity "$RESULTS/identity_eval.json" || {
        echo "FATAL($BACKEND): eval_all failed" >&2; rm -f "$CKPT"; return 1; }

    # ── STEPPED LARGE-TURN PASS (STEPPED=1, off by default) ─────────────────
    # The same eval with every view generated in <= 20 deg steps, each fed
    # back into the scene (generate_view_progressive). Small moves are
    # generated exactly as above, so the difference lives in the turn_40_60 /
    # turn_60_up rows. Separate root so `compare` pairs stepped with stepped.
    # Roughly doubles eval time when the split has many large turns.
    if [ "${STEPPED:-0}" = "1" ]; then
        echo "== eval_all, STEPPED (--max_step_deg 20) =="
        mkdir -p "$RESULTS_ROOT/stepped/$BACKEND"
        python pipeline2_provenance.py eval_all \
            --checkpoint "$CKPT" --data_dir "$DATA_DIR" --split "$SPLIT" \
            --n_samples "$N_SAMPLES" --min_identity_box 28 --mixed_precision bf16 \
            --max_step_deg 20 ${KB_ARGS[@]+"${KB_ARGS[@]}"} \
            ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} ${AG_ARGS[@]+"${AG_ARGS[@]}"} \
            ${GEO_ARGS[@]+"${GEO_ARGS[@]}"} \
            --out_provenance "$RESULTS_ROOT/stepped/$BACKEND/provenance_eval.json" \
            --out_identity "$RESULTS_ROOT/stepped/$BACKEND/identity_eval.json" \
            || echo "WARN($BACKEND): stepped eval failed -- one-shot results above are unaffected" >&2
    fi

    # FIGURES=0 (2026-10-19): a seed pass or a quick re-score needs only the
    # tables above.
    if [ "$FIGURES" = "0" ]; then
        echo "== figures skipped (FIGURES=0): export_views / orbit / edit_scene =="
        rm -f "$CKPT"
        echo "# BACKEND $BACKEND finished: $(date)"
        return 0
    fi

    # ── 3/4/5. FIGURES ──────────────────────────────────────────────────────────
    # These carry the differentiation argument visually: labelled views from ONE
    # input, a counterfactual actor edit, and the 60-degree sweep.
    #
    # Job 63445461 produced NONE of them, because it required
    # $PROJECT_DIR/real_street/demo.jpg and that file does not exist. A figure set
    # that only materialises when someone remembers to stage a photo is a figure
    # set that does not exist. So: use the real photo when it is there, and fall
    # back to a CARLA val sample otherwise.
    #
    # The fallback is NOT equivalent and the logs and exported metadata both say
    # so. A CARLA sample goes through the GT depth/seg path, which demonstrates the
    # method but NOT the "works on an ordinary photograph, no driving log required"
    # claim -- and that claim is the entire differentiation against OmniRe. Stage a
    # real photo at $REAL_IMG before the figures go in the paper.
    REAL_IMG=$PROJECT_DIR/real_street/demo.jpg
    if [ -f "$REAL_IMG" ]; then
        SRC_ARGS=(--image "$REAL_IMG")
        echo "Figures from REAL PHOTO: $REAL_IMG"
    else
        # -1 = pick the CROWDIEST val sample, preferring frames with people.
        # Job 63529983 used index 0, which contains ZERO people and ONE vehicle;
        # at +/-60 degrees its orbit reported 0 actors visible. A crowded-scene
        # paper illustrated with an empty road is worse than no figure at all.
        SRC_ARGS=(--data_dir "$DATA_DIR" --split "$SPLIT" --sample_index -1)
        echo "Figures from the crowdiest CARLA val sample (no real photo at $REAL_IMG)."
        echo "  -> demonstrates the method, NOT the single-real-photo claim."
    fi

    echo "== export_views (one input -> 7 labelled views) =="
    python pipeline2_provenance.py export_views \
        --checkpoint "$CKPT" "${SRC_ARGS[@]}" \
        --output_dir "$RESULTS/exported_views" \
        --yaws -60 -40 -20 0 20 40 60 --mixed_precision bf16 ${KB_ARGS[@]+"${KB_ARGS[@]}"} \
        ${AG_ARGS[@]+"${AG_ARGS[@]}"} \
        || echo "WARN($BACKEND): export_views failed -- evals above are unaffected" >&2

    echo "== orbit (the 60-degree sweep figure) =="
    python pipeline2_provenance.py orbit \
        --checkpoint "$CKPT" "${SRC_ARGS[@]}" \
        --output "$RESULTS/orbit.png" --max_yaw 60 --steps 7 \
        --save_frames --mixed_precision bf16 ${KB_ARGS[@]+"${KB_ARGS[@]}"} \
        ${AG_ARGS[@]+"${AG_ARGS[@]}"} \
        || echo "WARN($BACKEND): orbit failed -- evals above are unaffected" >&2
    # The same sweep generated STEPPED: outward from 0 deg, <= 20 deg per step,
    # each frame built on the one before. Side by side with orbit.png it is the
    # large-turn figure: one-shot vs stepped at +/-40 and +/-60 deg.
    echo "== orbit, stepped (--max_step_deg 20) =="
    python pipeline2_provenance.py orbit \
        --checkpoint "$CKPT" "${SRC_ARGS[@]}" \
        --output "$RESULTS/orbit_stepped.png" --max_yaw 60 --steps 7 \
        --max_step_deg 20 --mixed_precision bf16 ${KB_ARGS[@]+"${KB_ARGS[@]}"} \
        ${AG_ARGS[@]+"${AG_ARGS[@]}"} \
        || echo "WARN($BACKEND): stepped orbit failed -- evals above are unaffected" >&2

    # edit_scene needs a real instance id. export_views above logs them, and
    # edit_scene itself prints the available list and refuses on a bad one -- so
    # discover it here rather than hard-coding a guess (the previous version
    # guessed "1" and wrapped the call in set +e to survive being wrong).
    # `python -c`, not a heredoc: this lives inside a shell function, and a
    # heredoc terminator must sit at column 0, so indenting the block would
    # silently break both the terminator and the Python indentation.
    # Pick the actor AND the camera together. Job 63532968 hard-coded
    # --delta_yaw 40 and got an actor that is not visible there at all (the
    # orbit log shows 0 actors at +40), so the whole diff test measured
    # sampling noise; the ControlNet side skipped it outright. The exported
    # annotations already record, per view, which actors were labelled and
    # whether they were ignore-flagged -- so take the largest non-ignored actor
    # and the yaw of the view it appeared in.
    # 64285497 skipped this for BOTH backends with 7 labelled actors on view 03:
    # the reader asked for images[].camera_delta.yaw_deg, export_views writes
    # images[].camera_move.yaw_right_deg, and the KeyError was swallowed into
    # "no actor". The error now goes to stderr.
    read -r EDIT_ID EDIT_YAW <<< "$(python -c 'import json,sys
try:
    d=json.load(open(sys.argv[1]))
    yaw={im["id"]: im["camera_move"]["yaw_right_deg"] for im in d["images"]}
    c=[(x["area"], x["instance_id"], yaw.get(x["image_id"], 0.0))
       for x in d["annotations"] if not x.get("ignore")]
    if c:
        c.sort(reverse=True)
        print(c[0][1], c[0][2])
    else:
        print("")
except Exception as e:
    print("cannot pick an actor from annotations.json: %r" % (e,), file=sys.stderr)
    print("")' "$RESULTS/exported_views/annotations.json")"
    if [ -n "${EDIT_ID:-}" ]; then
        # edit_scene now samples a second time with no edit and a different seed,
        # and reports the EXCESS over that sampling-noise floor. 63529983's raw
        # "89.9% of pixels changed" was unreadable without it: the scene was 85%
        # hole, and reverse diffusion reorganises hole content between any two
        # samples. Read EXCESS and the inside/outside split, never the raw number.
        echo "== edit_scene (counterfactual: remove actor $EDIT_ID at yaw $EDIT_YAW) =="
        python pipeline2_provenance.py edit_scene \
            --checkpoint "$CKPT" "${SRC_ARGS[@]}" \
            --edit "remove:$EDIT_ID" --delta_yaw "${EDIT_YAW:-0}" \
            --output "$RESULTS/edit_remove.png" --mixed_precision bf16 ${KB_ARGS[@]+"${KB_ARGS[@]}"} \
            ${AG_ARGS[@]+"${AG_ARGS[@]}"} \
            || echo "WARN($BACKEND): edit_scene failed -- evals above are unaffected" >&2
    else
        echo "No non-ignored actor in the exported views -- skipping edit_scene."
    fi


    rm -f "$CKPT"
    echo "# BACKEND $BACKEND finished: $(date)"
    return 0
}

for B in $BACKENDS; do
    # Deliberately NOT `set -e` fatal per backend: if compositional dies, the
    # ControlNet numbers are still worth having, and vice versa. Every section
    # writes its own JSON as it completes, so a partial run leaves usable
    # results rather than nothing. The job still exits non-zero at the end if
    # anything failed, so the FAIL email is not suppressed.
    if run_backend "$B"; then
        echo "OK: $B"
    else
        echo "FAILED: $B (continuing with the remaining backends)" >&2
        FAILED_BACKENDS="$FAILED_BACKENDS $B"
    fi
done

# ── THE ABLATION TABLE ──────────────────────────────────────────────────────
# Both backends, same metrics, same samples, same code -- which is the only
# reason a difference between them means anything. Printed here so the
# comparison is in the job log, not something to be reassembled later from two
# JSONs and a memory of which run used which definition.
echo ""
echo "== cross-backend summary =="
python pipeline2_provenance.py summarize \
    --results_root "$RESULTS_ROOT" \
    --output "$RESULTS_ROOT/ablation.json" || \
    echo "summarize failed (results themselves are still on disk)" >&2

# ── PAIRED HEAD-TO-HEAD ─────────────────────────────────────────────────────
# The summary above prints two columns and leaves "is that difference real?"
# to the reader. Both backends scored the SAME samples, so the comparison is
# paired and the answer is a bootstrap away -- no GPU, seconds. It also fits
# each backend's lift against camera delta, which is where the interesting
# claim lives: job 63636572 had compositional's perceptual lift RISING across
# delta terciles (0.082 -> 0.089 -> 0.092) while ControlNet's stayed flat.
# "Our advantage grows with viewpoint change" needs a slope and a CI, not three
# tercile means read off a log.
# ── FREE QUALITY: sweep the inference knobs ─────────────────────────────────
# sample_guidance has been 3.0 since the line was written, described in its own
# comment as a first guess, and nothing has ever measured it. Guidance is pure
# inference, so whatever this finds applies to the checkpoints already on disk
# -- no retraining. ~15 min per backend at n=64 x 5 settings, and the parse and
# coarse render are shared across settings so only the sampler repeats.
# Non-fatal: it is an optimisation, not a result the run depends on.
# SWEEP=0 skips it (2026-10-19); it does not depend on EVAL_SEED, so a seed
# pass would only repeat it.
if [ "$SWEEP" != "0" ]; then
    for B in $BACKENDS; do
        echo ""
        echo "== inference-knob sweep ($B) =="
        CK="$RESULTS_ROOT/$B/run_info.json"
        SRC=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['source_checkpoint'])" "$CK" 2>/dev/null) || SRC=""
        # Actor guidance: an alias sweeps at its own value; SWEEP_AG is a grid
        # axis for the plain compositional backends with an actor stream only
        # (a no-actor-token ablation would score copies of its off cells
        # under other labels; sweep would collapse them, this skips asking).
        split_backend "$B"
        SW_AG_ARGS=()
        if [ -n "$BK_AG" ]; then
            SW_AG_ARGS=(--actor_guidance "$BK_AG")
        elif [ -n "$SWEEP_AG" ]; then
            case "$BK_BASE" in
                controlnet|controlnet_*|compositional_abl_no_actor_tokens*) ;;
                *) read -r -a SW_AG <<< "$SWEEP_AG"
                   SW_AG_ARGS=(--actor_guidances "${SW_AG[@]}") ;;
            esac
        fi
        if [ -n "$SRC" ]; then
            # Always on VAL, whatever $SPLIT is: choosing settings on the test
            # town and then reporting on it would bias the test numbers.
            # --known_blends 0 1: known-region compositing (both backends since
            # 2026-10-11) -- doubles the sweep, but it is the largest inference
            # lever on PSNR, and the setting chosen here must be used for EVERY
            # backend in the reported tables.
            python pipeline2_provenance.py sweep \
                --checkpoint "$SRC" --data_dir "$DATA_DIR" --split val \
                --n_samples 64 --guidance 1 2 3 5 7 --known_blends 0 1 --mixed_precision bf16 \
                ${SW_AG_ARGS[@]+"${SW_AG_ARGS[@]}"} \
                --output "$RESULTS_ROOT/$B/sweep.json" \
                || echo "WARN: sweep failed for $B -- evals are unaffected" >&2
        fi
    done
else
    echo ""
    echo "== inference-knob sweep skipped (SWEEP=0) =="
fi

# ACTOR GALLERY (2026-10-07; GALLERY=0 to skip, a few GPU minutes). The 30
# people the method scored WORST against the coarse render, re-rendered by
# every backend of this run: real | coarse | one column per backend. 64738175
# had the method's people perceptually worse than its own coarse input
# (-0.057) while ControlNet's were better (+0.020) -- this is what they look
# like. The people are METHOD's worst. Non-fatal.
if [ "${GALLERY:-1}" = "1" ] && [ -f "$RESULTS_ROOT/$METHOD/identity_eval.json" ]; then
    G_CKPTS=(); G_LABELS=(); G_AGS=(); G_AG_ARGS=()
    G_SUFFIX=""; [ "$METHOD" = compositional ] || G_SUFFIX="_$METHOD"   # keeps earlier galleries
    for B in $BACKENDS; do
        SRC=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['source_checkpoint'])" \
              "$RESULTS_ROOT/$B/run_info.json" 2>/dev/null) || SRC=""
        split_backend "$B"
        [ -n "$SRC" ] && { G_CKPTS+=("$SRC"); G_LABELS+=("$B"); G_AGS+=("${BK_AG:-none}"); }
    done
    # Each column sampled as its backend was scored (2026-10-19): an __ag
    # alias with its actor guidance, everything at this job's EVAL_SEED.
    for v in ${G_AGS[@]+"${G_AGS[@]}"}; do
        [ "$v" = none ] || { G_AG_ARGS=(--actor_guidances "${G_AGS[@]}"); break; }
    done
    if [ "${#G_CKPTS[@]}" -gt 0 ]; then
        echo ""
        echo "== actor gallery: 30 worst people by $METHOD's lift (${G_LABELS[*]}) =="
        python pipeline2_provenance.py actor_gallery \
            --checkpoints "${G_CKPTS[@]}" --labels "${G_LABELS[@]}" \
            --identity_json "$RESULTS_ROOT/$METHOD/identity_eval.json" \
            --data_dir "$DATA_DIR" --split "$SPLIT" --n 30 --category person \
            --which worst --mixed_precision bf16 \
            ${G_AG_ARGS[@]+"${G_AG_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
            --output "$RESULTS_ROOT/gallery_people_worst${G_SUFFIX}.png" \
            || echo "WARN: actor_gallery failed -- evals are unaffected" >&2
    fi
fi

# The plan printed at the top (compare_plan): METHOD - controlnet first, then
# each other compositional backend against METHOD -- for an ablation, the
# paired difference is what that one piece contributes -- and against
# ControlNet, which is what a recipe variant (a RUN_TAG run) has to close.
# A pair is skipped, not failed, when either side has no results under this
# root (evaluate both in this job, or earlier with the same SPLIT).
while read -r A B F; do
    [ -n "$A" ] || continue
    if [ ! -f "$RESULTS_ROOT/$A/provenance_eval.json" ] || [ ! -f "$RESULTS_ROOT/$B/provenance_eval.json" ]; then
        echo "WARN: no $A or no $B results under $RESULTS_ROOT -- skipping $A - $B" >&2
        continue
    fi
    echo ""; echo "== paired head-to-head ($A - $B) -> $F =="
    python pipeline2_provenance.py compare --results_root "$RESULTS_ROOT" \
        --backend_a "$A" --backend_b "$B" --output "$RESULTS_ROOT/$F" < /dev/null || \
        echo "compare failed for $A - $B (both provenance_eval.json files are still on disk)" >&2
done <<< "$COMPARE_PLAN"
if [ "${STEPPED:-0}" = "1" ] && [ -d "$RESULTS_ROOT/stepped" ]; then
    read -r STEP_A STEP_B STEP_F <<< "$COMPARE_PLAN"   # line 1 is METHOD - controlnet
    echo ""
    echo "== paired head-to-head, STEPPED generation ($METHOD - controlnet) =="
    python pipeline2_provenance.py compare \
        --results_root "$RESULTS_ROOT/stepped" \
        --backend_a "$METHOD" --backend_b controlnet \
        --output "$RESULTS_ROOT/stepped/$STEP_F" || \
        echo "stepped compare failed" >&2
fi

# Estimated geometry: each backend against its own ground-truth run, then
# inspect_geometry (see ESTIMATED GEOMETRY above).
if [ "$GEOMETRY" = "estimated" ]; then
    GT_ROOT=${RESULTS_ROOT/$GEO_SUFFIX/}
    for B in $BACKENDS; do
        [ -f "$RESULTS_ROOT/$B/provenance_eval.json" ] || continue
        if [ ! -f "$GT_ROOT/$B/provenance_eval.json" ]; then
            echo "WARN: no ground-truth run of $B under $GT_ROOT -- skipping its estimated-vs-GT" \
                 "pairing (run this job without GEOMETRY=estimated for it first)" >&2
            continue
        fi
        echo ""; echo "== $B: estimated MINUS ground-truth geometry -> geo_${B}.json =="
        python pipeline2_provenance.py compare --results_root "$RESULTS_ROOT" --backend_a "$B" \
            --results_root_b "$GT_ROOT" --backend_b "$B" --output "$RESULTS_ROOT/geo_${B}.json" \
            < /dev/null || echo "compare failed for $B estimated - GT" >&2
    done
    if [ "${INSPECT:-1}" = "0" ]; then
        echo ""; echo "== inspect_geometry skipped (INSPECT=0) =="
    else
    echo ""; echo "== inspect_geometry: where the estimated scenes go wrong =="
    python pipeline2_provenance.py inspect_geometry --data_dir "$DATA_DIR" --split "$SPLIT" \
        --geometry_cache "$PROJECT_DIR/geometry_cache" \
        ${CAMERA_HEIGHT:+--camera_height "$CAMERA_HEIGHT"} ${DEPTH_RULER:+--depth_ruler "$DEPTH_RULER"} \
        ${DEPTH_SCALE:+--depth_global_scale "$DEPTH_SCALE"} ${DEPTH_EDGE:+--edge_taus "$DEPTH_EDGE"} \
        ${DEPTH_CROSSFIT:+--depth_crossfit "$DEPTH_CROSSFIT"} \
        --n_samples "${INSPECT_N:-200}" --output_dir "$RESULTS_ROOT/inspect_geometry" < /dev/null \
        || echo "WARN: inspect_geometry failed -- the evals are unaffected" >&2
    fi
fi

# ── ARCHIVE THIS RUN ────────────────────────────────────────────────────────
# Every run overwrites paper_results/<backend>/*.json. That is convenient until
# you want to know whether a change moved anything: jobs 63636572 and 63803367
# produced P-LIFT diffs of +0.0192 and +0.0199 -- a 0.0007 wobble against a
# 0.0199 effect, which is the harness's own noise floor and the single most
# useful calibration number here. It survived only because it happened to be in
# two slurm logs. Keeping a per-job copy makes that measurable on purpose:
# re-run anything twice and `compare` the archives to see what this harness
# cannot resolve.
#
# Cheap: the JSONs are a few hundred KB; figures stay in the live directory.
ARCHIVE="$RESULTS_ROOT/_runs/${SLURM_JOB_ID}"
mkdir -p "$ARCHIVE"
for B in $BACKENDS; do
    if [ -d "$RESULTS_ROOT/$B" ]; then
        mkdir -p "$ARCHIVE/$B"
        cp "$RESULTS_ROOT/$B"/*.json "$ARCHIVE/$B/" 2>/dev/null || true
    fi
done
cp "$RESULTS_ROOT"/*.json "$ARCHIVE/" 2>/dev/null || true
echo "Archived this run's JSONs to $ARCHIVE"

echo ""
echo "All results under $RESULTS_ROOT"
find "$RESULTS_ROOT" -maxdepth 2 -type f | sort

if [ -n "$FAILED_BACKENDS" ]; then
    echo "" >&2
    echo "RUN INCOMPLETE -- failed backends:$FAILED_BACKENDS" >&2
    exit 1
fi
echo "Full run complete: $(date)"
