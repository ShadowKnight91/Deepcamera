#!/bin/bash

#SBATCH -N 1                     # 1 node
#SBATCH -c 12                    # cores (train_loader num_workers=4 + val_loader num_workers=2 + main process, plus headroom)
#SBATCH --mem=64G                # system memory
#SBATCH -G a100:1                # 1x A100 GPU
#SBATCH -p public                # partition
#SBATCH -q public                # QOS
#SBATCH -t 3-00:00:00            # walltime -- a FRESH baseline on carla_data_v4
                                  # (10-13k train pairs vs 4.5k before), plus ~2 h in
                                  # epoch 1 building the new v6 coarse cache. Nothing
                                  # has to fit in one job: the discovery block below
                                  # resumes automatically, and --psnr_patience hands
                                  # the GPU back when sample_psnr stops improving.
#SBATCH -o slurm.%j.out          # stdout log
#SBATCH -e slurm.%j.err          # stderr log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE            # purge the submitting shell's environment -- see note below

# =============================================================================
# 2026-09-25: MERGED. This file is Sol's latest (lean data, pre-flight,
# cfg_sweep, plateau stop, call-surface checks) carried onto the local
# 2026-09-23/25 geometry fixes, and pointed at a FRESH run:
#   * every checkpoint in checkpoints_cn/ was trained on legacy data (pitch
#     sign flipped, 90-vs-70 deg FOV maps, a tag table that read walls as
#     people, a renderer that called road "sky") and uses the old 5-value
#     camera encoding; the current code refuses to load them. This run starts
#     from scratch in checkpoints_cn_v4/ and resumes itself from there.
#   * the ControlNet backend is the in-house BASELINE the compositional
#     method is compared against, so its recipe should match that run's
#     wherever the comparison depends on it -- see the curriculum note below.
# =============================================================================

# --- environment setup -----------------------------------------------------
# NOTE: "module load" + "source activate", NOT "conda activate". --export=NONE
# gives a clean environment, unless sbatch --export=ALL,... overrides it.
set -euo pipefail
export PYTHONUNBUFFERED=1

module load mamba/latest
# sbatch --export=ALL,... copies the submitting shell, conda env included. Leave
# that env first, with nounset off: a compiler package's (de)activate script
# reads unset variables (20 Nov: flash3d's stopped two jobs here under set -u).
set +u
for _ in 1 2 3; do [ "${CONDA_SHLVL:-0}" -gt 0 ] && source deactivate || break; done
source activate deepcamera
set -u

# job 62500936: diffusers -> Pillow -> libLerc.so.4 needs GLIBCXX_3.4.29, which
# resolved to Sol's older SYSTEM libstdc++. Give the env its own and prefer it.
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
# libstdcxx-ng (job 62500936, above) is already in the env; the gate checks it.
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

PROJECT_DIR=/scratch/vshonnav/deepcamera
PERSIST_DATA=$PROJECT_DIR/carla_data_v4
PERSIST_CACHE=$PROJECT_DIR/coarse_cache_v4data     # shared with the compositional
                                                   # run: same renderer output, same
                                                   # tgt latents, atomic writes
OUT_DIR=$PROJECT_DIR/checkpoints_cn_v4             # NEVER the legacy checkpoints_cn/

# AMODAL FRONT-END BASELINE (2026-10-25). The compositional alift run (66434703)
# beat ControlNet by +1.15 dB on hidden person parts, but only it had the
# person completer, whose coarse render alone (15.19 dB) already beats both
# refiners. This trains ControlNet on the SAME completed coarse render -- same
# completer file, same recipe as checkpoints_cn_v4 otherwise -- so
# alift - controlnet_alift is the method's share and controlnet_alift -
# controlnet the completer's. The completed coarse cache (v7ac<hash>) is the
# one the alift run already wrote to $PERSIST_CACHE, so epoch 1 should not
# re-render. Evaluate with METHOD=compositional_parity_grounded_alift,
# BACKENDS="controlnet_alift" (pipeline2_provenance.sbatch) and RUNS=
# "checkpoints_cn_v4_alift" (pipeline2_amodal_eval.sbatch).
#   sbatch --export=ALL,AMODAL_LIFT=1 pipeline2_controlnet.sbatch
#     -> checkpoints_cn_v4_alift  (vs checkpoints_cn_v4)
# RESULT (train 66600678: 100 epochs clean, 10.5 min/epoch on the warm cache;
# eval_amodal 66639482, val, per person, frame-cluster CIs). Hidden person
# parts, pooled: ControlNet 13.18 -> 15.08 with the completer; parity_grounded
# 13.98 -> 15.74. The two effects add: the completer +0.77 [0.48, 1.07] on
# ControlNet (+0.79 on the method; +1.77 where it painted), the method +0.38
# [0.13, 0.63] over ControlNet with the completer on both (+0.36 without).
# With the completer on both, the method also wins person observed +0.35,
# unseen +0.34, vehicle observed +0.24, occluded +0.30 (vehicle unseen tie).
# Provenance 66659655 (same front-end, so the LIFT rows are valid here):
# alift - controlnet_alift per actor +0.22 [0.18, 0.27], people +0.24, heavily
# occluded +0.24, VGG better in every stratum; whole image +0.05 tie. The
# completer on ControlNet: per actor and whole image tie (its gain is on the
# hidden parts only); percep_disocc -0.0045 (d -0.09), over a hole mask the
# completer itself shrinks, so not quite like for like.
AMODAL_LIFT="${AMODAL_LIFT:-0}"
AMODAL_COMPLETER="${AMODAL_COMPLETER:-$PROJECT_DIR/amodal_completer/completer.pt}"
AMODAL_ARGS=()
case "$AMODAL_LIFT" in
    0) ;;
    1) [ -f "$AMODAL_COMPLETER" ] || {
           echo "MISSING: $AMODAL_COMPLETER -- run pipeline2_amodal_lift.sbatch first" >&2; exit 1; }
       for f in amodal_completer.py test_amodal_completer.py; do
           [ -f "$PROJECT_DIR/$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- rsync it to Sol" >&2; exit 1; }
       done
       AMODAL_ARGS=(--amodal_completer "$AMODAL_COMPLETER")
       OUT_DIR=${OUT_DIR}_alift ;;
    *) echo "AMODAL_LIFT must be 0 or 1, got '$AMODAL_LIFT'" >&2; exit 1 ;;
esac
# THE METHOD'S ACTOR TERMS (2026-12-20, plan "C1 ATTRIBUTION"). The method's
# ACTOR_WEIGHT / ACTOR_BLANK (pipeline2_compositional.sbatch), same names, values
# and functions, on the method's own boxes (its 24 nearest actors, grown by the
# completer: use with AMODAL_LIFT=1, as the method has it). The train set then
# loads its source maps (the estimators' under GEOMETRY=estimated) for the boxes;
# nothing else about the run changes.
#   ACTOR_WEIGHT=2  -> _aw2   the noise loss counts actor cells 3x (--actor_loss_weight)
#   ACTOR_BLANK=30  -> _ab30  one actor's box blanked in the conditioning image on 30% of
#                             rows (--actor_blank_p)
#   sbatch --export=ALL,AMODAL_LIFT=1,ACTOR_WEIGHT=2,ACTOR_BLANK=30,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,SEG_CROSSFIT=/scratch/vshonnav/deepcamera/seg_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_controlnet.sbatch
#     -> checkpoints_cn_v4_alift_aw2_ab30_est_sft (backend controlnet_alift_aw2_ab30_est_sft),
#        A2aw: A2 (checkpoints_cn_v4_alift_est_sft) plus the method's actor terms
ACTOR_WEIGHT="${ACTOR_WEIGHT:-0}"
ACTOR_BLANK="${ACTOR_BLANK:-0}"
case "$ACTOR_WEIGHT" in ''|*[!0-9]*) echo "ACTOR_WEIGHT must be a whole number (0 = off), got '$ACTOR_WEIGHT'" >&2; exit 1 ;; esac
case "$ACTOR_BLANK" in ''|*[!0-9]*) echo "ACTOR_BLANK must be a percentage 0-100 (0 = off), got '$ACTOR_BLANK'" >&2; exit 1 ;; esac
[ "$ACTOR_BLANK" -le 100 ] || { echo "ACTOR_BLANK must be a percentage 0-100, got '$ACTOR_BLANK'" >&2; exit 1; }
ACTOR_ARGS=()
if [ "$ACTOR_WEIGHT" != "0" ]; then
    ACTOR_ARGS+=(--actor_loss_weight "$ACTOR_WEIGHT")
    OUT_DIR=${OUT_DIR}_aw$ACTOR_WEIGHT
fi
if [ "$ACTOR_BLANK" != "0" ]; then
    ACTOR_ARGS+=(--actor_blank_p "$(printf '0.%02d' "$ACTOR_BLANK" | sed 's/^0\.100$/1.0/')")
    OUT_DIR=${OUT_DIR}_ab$ACTOR_BLANK
fi
# ESTIMATED GEOMETRY (2026-11-11, plan Week 3 C: the retrain on estimated
# geometry). GEOMETRY=estimated trains the baseline on coarse renders lifted
# from the estimators' maps of each source photo, exactly as
# pipeline2_compositional.sbatch GEOMETRY=estimated trains the method, so the
# two meet the same geometry errors. The maps come from $GEOMETRY_CACHE, which
# pipeline2_estgeo_precompute.sbatch fills first. Same settings as there and as
# pipeline2_provenance.sbatch: DEPTH_CROSSFIT=<dir>, DEPTH_SCALE=<s>,
# DEPTH_RULER=<m>, DEPTH_EDGE=<tau>; GEO_TAG=<name> for a second setting.
#   sbatch --export=ALL,AMODAL_LIFT=1,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_controlnet.sbatch
#     -> checkpoints_cn_v4_alift_est  (vs checkpoints_cn_v4_alift)
GEOMETRY="${GEOMETRY:-gt}"
GEOMETRY_CACHE="${GEOMETRY_CACHE:-$PROJECT_DIR/geometry_cache}"
GEO_ARGS=()
case "$GEOMETRY" in
    gt) if [ -n "${DEPTH_CROSSFIT:-}${SEG_CROSSFIT:-}${DEPTH_SCALE:-}${DEPTH_RULER:-}${DEPTH_EDGE:-}" ]; then
            echo "DEPTH_CROSSFIT / SEG_CROSSFIT / DEPTH_SCALE / DEPTH_RULER / DEPTH_EDGE apply to GEOMETRY=estimated only" >&2
            exit 1
        fi ;;
    estimated)
        [ -d "$GEOMETRY_CACHE" ] || {
            echo "MISSING: $GEOMETRY_CACHE -- run pipeline2_estgeo_precompute.sbatch first" >&2; exit 1; }
        GEO_ARGS=(--geometry estimated --geometry_cache "$GEOMETRY_CACHE")
        if [ -n "${DEPTH_CROSSFIT:-}" ]; then
            [ -d "$DEPTH_CROSSFIT" ] || { echo "DEPTH_CROSSFIT: no folder $DEPTH_CROSSFIT" >&2; exit 1; }
            GEO_ARGS+=(--depth_crossfit "$DEPTH_CROSSFIT")
        fi
        if [ -n "${SEG_CROSSFIT:-}" ]; then
            [ -d "$SEG_CROSSFIT" ] || { echo "SEG_CROSSFIT: no folder $SEG_CROSSFIT" >&2; exit 1; }
            GEO_ARGS+=(--seg_crossfit "$SEG_CROSSFIT")
        fi
        for kv in "DEPTH_SCALE:--depth_global_scale" "DEPTH_RULER:--depth_ruler" \
                  "DEPTH_EDGE:--depth_edge_tau"; do
            geo_name=${kv%%:*}; geo_flag=${kv#*:}; geo_val=${!geo_name:-}
            if [ -n "$geo_val" ]; then
                case "$geo_val" in
                    *[!0-9.]*|.*|*.) echo "$geo_name must be a number like 0.965, got '$geo_val'" >&2; exit 1 ;;
                esac
                GEO_ARGS+=("$geo_flag" "$geo_val")
            fi
        done
        OUT_DIR=${OUT_DIR}_est${SEG_CROSSFIT:+_sft}${GEO_TAG:+_$GEO_TAG} ;;
    *) echo "GEOMETRY must be gt or estimated, got '$GEOMETRY'" >&2; exit 1 ;;
esac
# VEHICLE-PROXY CUT (2026-11-12; plan, AMODAL TRACK, CUT). PROXY_CARVE=1 trains on
# coarse renders with each vehicle's proxy mesh cut wherever the source photo
# saw past it (--proxy_carve): the box no longer stands in front of people the
# photo showed, or of the bodies the completer drew. The setting has its own
# coarse-cache key (..p1..), is saved in the checkpoint, and every evaluation of
# the run renders the same way. Give both refiners the same setting.
#   sbatch --export=ALL,AMODAL_LIFT=1,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02,PROXY_CARVE=1 pipeline2_controlnet.sbatch
#     -> checkpoints_cn_v4_alift_est_pc
PROXY_CARVE="${PROXY_CARVE:-0}"
CARVE_ARGS=()
case "$PROXY_CARVE" in
    0) ;;
    1) CARVE_ARGS=(--proxy_carve)
       OUT_DIR=${OUT_DIR}_pc ;;
    *) echo "PROXY_CARVE must be 0 or 1, got '$PROXY_CARVE'" >&2; exit 1 ;;
esac
echo "Amodal lift: $AMODAL_LIFT | geometry: $GEOMETRY | args: ${AMODAL_ARGS[*]:-<none>} ${ACTOR_ARGS[*]:-} ${GEO_ARGS[*]:-} ${CARVE_ARGS[*]:-} | checkpoints: $OUT_DIR"

if [ ! -d "$PERSIST_DATA" ]; then
    echo "MISSING: $PERSIST_DATA -- copy the carla_data_v4 collection to Sol first" >&2
    exit 1
fi
mkdir -p "$PERSIST_CACHE" "$OUT_DIR"
# Samples that fail the GT-depth warp test (a camera inside or against
# something; check_geometry.py over every sample, 2026-09-26). The list is
# committed with the code, so Sol's copy gets the same quarantine as the
# local one. Idempotent, and done before the data is read or staged.
[ -f "$PROJECT_DIR/carla_data_v4_quarantine.tsv" ] || {
    echo "MISSING: $PROJECT_DIR/carla_data_v4_quarantine.tsv -- rsync it with the code" >&2; exit 1; }
( cd "$PROJECT_DIR" && python check_geometry.py --data_dir "$PERSIST_DATA" \
      --quarantine carla_data_v4_quarantine.tsv )

# job 62606132 (Config field) and 63230997 (function signature) both died on
# files that were edited together locally and synced to Sol separately. The
# call surface this sbatch depends on is checked here, in seconds.
echo "== project config + call-surface sanity check =="
PYTHONPATH=$PROJECT_DIR python -c "
import inspect
from pipeline2_carla_v2 import Config, CARLADataset, CoarseRenderer, CameraMove
cfg = Config()
required = ['lambda_recon', 'hole_pixel_weight', 'camera_actor_bias_k', 'unet_lora_rank',
            'unet_unfrozen_lr', 'cond_dropout_prob', 'cfg_guidance_scale', 'ema_decay',
            'validate_every', 'eval_n_samples', 'cn_lr_decay', 'cn_lr_min_frac',
            'known_blend', 'coarse_cache_version', 'source_geometry', 'proxy_carve']
missing = [f for f in required if not hasattr(cfg, f)]
if missing:
    raise SystemExit(f'Config on Sol is missing fields the current code needs: {missing} '
                     f'-- re-sync pipeline2_carla_v2.py to Sol before running')
print('Config sanity OK:', {f: getattr(cfg, f) for f in required})
assert cfg.coarse_cache_version >= 6, 'pre-sky-fix pipeline2_carla_v2.py -- re-sync it'
import pipeline2_controlnet as pc
tr = inspect.signature(pc.ControlNetTrainer.__init__).parameters
for p in ['lean_data', 'smoke_steps', 'psnr_patience',
          'hole_weight_final', 'hole_weight_ramp_epochs', 'best_metric',
          'flip_aug_p', 'sharpness_floor', 'actor_loss_weight', 'actor_blank_p']:
    assert p in tr, f'ControlNetTrainer has no {p}= parameter -- re-sync pipeline2_controlnet.py'
assert 'lr_schedule_origin' in inspect.signature(pc.ControlNetTrainer.load_checkpoint).parameters
assert hasattr(pc.ControlNetTrainer, '_lr_scale')
assert pc.DeltaEncoder(8).net[0].in_features == 7, 'pre-CameraMove pipeline2_controlnet.py'
print('Call-surface sanity OK')
import peft; print('peft', peft.__version__)
"
# Cross-module contracts (provenance declares them; static, ~2 s).
( cd "$PROJECT_DIR" && python pipeline2_provenance.py check_contracts )
echo "=================================="

# Geometry + camera-move + backend tests (CPU, < 2 min).
echo "== geometry + backend smoke tests =="
( cd "$PROJECT_DIR" && python test_geometry.py && python test_backends_smoke.py ) || exit 1
if [ "$AMODAL_LIFT" = "1" ]; then
    # The completer on the real renderer, and ControlNet's --amodal_completer
    # path. REQUIRE_FRONTEND: on Sol a failed import is a failure, not a skip.
    ( cd "$PROJECT_DIR" && REQUIRE_FRONTEND=1 AMODAL_COMPLETER_DEVICE=cpu python test_amodal_completer.py ) || exit 1
fi
echo "===================================="

# job 62707108: a checkpoint save to /scratch failed mid-write during an ASU Sol
# /scratch filesystem outage. Cheap, and useful context regardless of which
# failure mode shows up next.
echo "== disk usage check =="
df -h /scratch/vshonnav
du -sh "$OUT_DIR" 2>/dev/null || true
echo "======================"

# --- resume discovery ------------------------------------------------------
# jobs 62906707/62908489: --resume pointed at checkpoints an outage had damaged.
# This finds whatever actually survived. Three outcomes, deliberately distinct:
#   a loadable checkpoint           -> resume from it
#   NO checkpoint files at all      -> a fresh start (the first job of a run)
#   checkpoint files, none loadable -> FATAL. Starting fresh over a damaged run
#                                      would silently throw its progress away.
echo "== resume checkpoint discovery =="
RESUME_ARGS=()
if RESUME_CKPT_PATH=$(python $PROJECT_DIR/pipeline2_controlnet.py verify_checkpoints \
        --output_dir "$OUT_DIR" --print_newest_only); then
    RESUME_ARGS=(--resume "$RESUME_CKPT_PATH" --lr_schedule_origin global)
    echo "Resuming from: $RESUME_CKPT_PATH"
elif compgen -G "$OUT_DIR/checkpoint_epoch*.pt" > /dev/null; then
    echo "FATAL: $OUT_DIR has checkpoint files but none loads -- rerun" >&2
    echo "verify_checkpoints without --print_newest_only for the per-file report." >&2
    exit 1
else
    RESUME_CKPT_PATH=""
    echo "No checkpoints in $OUT_DIR -- FRESH START."
fi
# --lr_schedule_origin global on resume: this run's epochs were all trained at
# a live LR (the legacy dead-LR epochs that motivated `run` are not in this
# directory), so a resumed epoch should continue the decay, not restart it.
echo "=================================="

# --- is the new coarse cache warm? ----------------------------------------
# Sol's --lean_data skips the per-sample source maps and relies on the cache.
# With the renderer's sky fix the cache moved to v6 and starts EMPTY, so the
# first job must render (and therefore load) everything. Decided here per
# sample, not guessed: lean only when every train+val sample is cached.
echo "== coarse cache coverage =="
CACHE_WARM=$(cd "$PROJECT_DIR" && python - "$PERSIST_DATA" "$PERSIST_CACHE" "${AMODAL_ARGS[1]:-}" \
        "$GEOMETRY" "$GEOMETRY_CACHE" "${DEPTH_CROSSFIT:-}" "${DEPTH_SCALE:-}" "${DEPTH_RULER:-}" \
        "${DEPTH_EDGE:-}" "$PROXY_CARVE" "${SEG_CROSSFIT:-}" <<'PYEOF'
import os, sys
from pipeline2_carla_v2 import Config, CARLADataset, enable_estimated_geometry
cfg = Config()
data, cache, completer, geometry, geo_cache, xf, scale, ruler, edge, carve, sx = sys.argv[1:12]
cfg.amodal_completer = completer or None   # the key the trainer will read (v7ac<hash>)
cfg.proxy_carve = carve == "1"             # ...with p1 under PROXY_CARVE=1
names = [d.name for sp in ("train", "val")
         for d in CARLADataset(data, cfg, split=sp, lean=True).samples]
num = lambda s: float(s) if s else None
# ...plus the geometry's hash under GEOMETRY=estimated (v..g<hash>): set after
# the sample list is read, which needs no source maps.
enable_estimated_geometry(cfg, geometry, geo_cache if geometry == "estimated" else None,
                          depth_crossfit=xf or None, depth_global_scale=num(scale),
                          depth_ruler=num(ruler), depth_edge_tau=num(edge),
                          seg_crossfit=sx or None)
v = cfg.coarse_cache_key()
miss = sum(not os.path.isfile(os.path.join(cache, f"{n}_v{v}.npz")) for n in names)
print(1 if names and miss == 0 else 0)
print(f"coarse cache v{v}: {len(names) - miss}/{len(names)} train+val samples cached",
      file=sys.stderr)
PYEOF
)
LEAN_ARGS=()
if [ "$CACHE_WARM" = "1" ]; then
    LEAN_ARGS=(--lean_data)
    echo "Cache WARM -> --lean_data, cache-only staging (Sol's fast path)."
else
    echo "Cache not warm -> full data loading + data staging this job."
fi
echo "==========================="

cd "$PROJECT_DIR" || exit 1

# ─────────────────────────────────────────────────────────────────────────────
#  PRE-FLIGHT -- 3 train + 3 val batches + a scored 2-image grid, ~2 min,
#  persistent storage, no staging, no checkpoint written.
# ─────────────────────────────────────────────────────────────────────────────
# 63230997 spent 55 minutes staging 19 GB and THEN died in load_checkpoint --
# the fourth job to pay for a full stage before dying on its first real step.
#
# 2026-09-25: THIS BLOCK HAD NEVER RUN A STEP ON A RESUME. It was invoked with
# `--num_epochs 1 --resume <epoch-900 checkpoint>`, so train()'s loop was
# range(901, 2) -- empty. It logged "Training complete.", exited 0, and this
# script printed "pre-flight passed". (Reproduced against Sol's code; the
# compositional backend had the identical bug and job 63539936 paid for it.)
# Fixed three ways: train() forces one epoch in smoke mode, refuses an empty
# range with a non-zero exit, and prints PREFLIGHT_OK, which is grepped below
# -- exit 0 alone is no longer taken as evidence that anything ran.
echo "== pre-flight (3 steps, persistent data, no checkpointing) =="
PREFLIGHT_OUT="${TMPDIR:-/tmp}/preflight.${SLURM_JOB_ID}"
PREFLIGHT_LOG="${TMPDIR:-/tmp}/preflight.${SLURM_JOB_ID}.log"
# `set -o pipefail` is in effect, so a python failure still stops the job.
python pipeline2_controlnet.py train \
    --data_dir "$PERSIST_DATA" \
    --output_dir "$PREFLIGHT_OUT" \
    --coarse_cache_dir "$PERSIST_CACHE" \
    --batch_size 12 \
    --smoke_steps 3 \
    --flip_aug_p 0.5 \
    --best_metric vggp_sharp \
    --mixed_precision bf16 \
    --no_compile \
    ${AMODAL_ARGS[@]+"${AMODAL_ARGS[@]}"} \
    ${GEO_ARGS[@]+"${GEO_ARGS[@]}"} \
    ${CARVE_ARGS[@]+"${CARVE_ARGS[@]}"} \
    ${ACTOR_ARGS[@]+"${ACTOR_ARGS[@]}"} \
    ${LEAN_ARGS[@]+"${LEAN_ARGS[@]}"} ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} 2>&1 | tee "$PREFLIGHT_LOG"
if ! grep -q "PREFLIGHT_OK" "$PREFLIGHT_LOG"; then
    echo "PRE-FLIGHT DID NOT REPORT PREFLIGHT_OK -- it ran no step, or the" >&2
    echo "pipeline2_controlnet.py in $PROJECT_DIR predates the sentinel. Refusing" >&2
    echo "to pay for staging on an unverified build." >&2
    rm -rf "$PREFLIGHT_OUT"
    exit 1
fi
rm -rf "$PREFLIGHT_OUT" "$PREFLIGHT_LOG"
# --no_compile above is deliberate: torch.compile costs minutes of warmup that
# would defeat a 2-minute gate, and it is the most-proven part of the pipeline.
echo "== pre-flight passed (PREFLIGHT_OK seen) =="

# ─────────────────────────────────────────────────────────────────────────────
#  MEASURE THE FREE KNOBS -- only when there is a checkpoint to measure
# ─────────────────────────────────────────────────────────────────────────────
# cfg_guidance_scale and known_blend are INFERENCE-ONLY: they change output
# quality on an existing checkpoint at zero training cost. Also prints the
# COARSE RENDER's own PSNR -- the do-nothing baseline. Non-fatal.
if [ -n "$RESUME_CKPT_PATH" ]; then
    echo "== cfg_sweep on $RESUME_CKPT_PATH (inference-only, ~minutes) =="
    set +e
    python pipeline2_controlnet.py cfg_sweep \
        --checkpoint "$RESUME_CKPT_PATH" \
        --data_dir "$PERSIST_DATA" \
        --coarse_cache_dir "$PERSIST_CACHE" \
        --output "$OUT_DIR/cfg_sweep_${SLURM_JOB_ID}.png" \
        --scales 1 2 3 5 \
        --known_blends 0 0.6 1.0 \
        --n_samples 4 \
        --mixed_precision bf16
    echo "cfg_sweep exit: $? (non-fatal -- read the table above, then the PNG)"
    set -e
    echo "=============================================="
fi

# --- staging -----------------------------------------------------------
# Warm cache (--lean_data): stage the cache only and read the few remaining
# per-sample files (src_rgb, tgt_rgb, camera.json) from /scratch directly --
# Sol's fast path. If build_wait_minutes in the per-epoch timing line climbs
# into minutes, BeeGFS latency is the cause: drop --lean_data.
# Cold cache: stage the data too; epoch 1 renders every sample from it.
LOCAL="${TMPDIR:-/tmp}/vshonnav.${SLURM_JOB_ID}"
mkdir -p "$LOCAL"
echo "Staging to $LOCAL ..."
rsync -a "$PERSIST_CACHE/" "$LOCAL/coarse_cache/"
if [ "$CACHE_WARM" = "1" ]; then
    DATA_DIR="$PERSIST_DATA"                 # read directly; lean
else
    rsync -a "$PERSIST_DATA/" "$LOCAL/carla_data/"   # ~40 GB
    DATA_DIR="$LOCAL/carla_data"
    if [ "$GEOMETRY" = "estimated" ]; then
        # A cold cache loads every sample's estimator maps (its source maps)
        # all run long, so they are staged like the data. The staged copy goes
        # AFTER GEO_ARGS on the command line, where the later flag wins.
        rsync -a "$GEOMETRY_CACHE/" "$LOCAL/geometry_cache/"
        GEO_ARGS+=(--geometry_cache "$LOCAL/geometry_cache")
    fi
fi
CACHE_DIR="$LOCAL/coarse_cache"
df -h "$LOCAL"
echo "Staging done: $(date)"

echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "GPU        : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Start time : $(date)"
echo "Data dir   : $DATA_DIR"
echo "Cache dir  : $CACHE_DIR (staged)"
echo "Checkpoint : $OUT_DIR"
echo "Resume     : ${RESUME_CKPT_PATH:-none (fresh start)}"
echo "=========================================="

# --- run ---------------------------------------------------------------
# LR: base * max(0.995**e, 0.1), a pure function of the epoch index -- no
# scheduler object to serialise or restore (63230997 died restoring one, and
# a successful restore would have pinned a 500-epoch run to the floor). A
# startup guard refuses to begin below 1e-7.
#
# ── DISOCCLUSION CURRICULUM: DELIBERATELY OFF ───────────────────────────────
# --hole_weight_final / --best_metric provenance are wired and encode a real
# idea: Config.hole_pixel_weight=0.3 DOWN-weights disoccluded pixels, the
# regime the thesis claims. But this run is the BASELINE for the compositional
# method, which trains at a constant 0.3 and selects best.pt differently.
# Turning the curriculum on HERE ONLY would add one more difference between
# the two backends to the list the ablation is already fighting (capacity,
# losses, EMA, flip augmentation). Turn it on for both runs, or neither.
#
# --batch_size 12 (epoch-900 history: 25.7 of 80 GB at batch 4, ~1.7 GB per
# sample of activations) with --lr 1.5e-4 (~sqrt(3) for the 3x batch).
#
# --psnr_patience 20: stop after 20 consecutively SCORED epochs (~80 epochs at
# --save_every 4) without a new best sample_psnr, and hand the GPU back.
#
# Escape hatches: --no_prefetch, --cond_dropout_prob 0, --no_ema,
# --no_unfreeze_up_blocks, --no_compile, --known_blend 0, --psnr_patience 0.
# MATCHED TO THE COMPOSITIONAL RUN (2026-09-28; proposal: "held equal: data,
# splits, evaluation, epoch budget, one checkpoint rule, augmentation"):
#   --num_epochs 100       same epoch budget as pipeline2_compositional.sbatch
#                          (was 300)
#   --flip_aug_p 0.5       same flip augmentation (was none), latent cache
#                          re-keyed, checked every epoch
#   --best_metric vggp_sharp  best.pt by the compositional rule -- sampled VGG
#                          distance x blur penalty on the SAME 16 fixed val
#                          images (8 first + 8 largest turns) -- was PSNR
#   --save_every 5         scored on the compositional cadence (was 4)
#   --psnr_patience 0      no early stop: the method has none (was 20)
# Left as each model's own recipe, reported as differences: batch 12 vs 8,
# lr 1.5e-4 with 0.995/epoch decay vs 1e-4 cosine, ~898M vs ~381M trainable.
python pipeline2_controlnet.py train \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUT_DIR" \
    --coarse_cache_dir "$CACHE_DIR" \
    --batch_size 12 \
    --num_epochs 100 \
    --lr 1.5e-4 \
    --save_every 5 \
    --validate_every 5 \
    --eval_n_samples 8 \
    --psnr_patience 0 \
    --flip_aug_p 0.5 \
    --best_metric vggp_sharp \
    --mixed_precision bf16 \
    --cond_dropout_prob 0.1 \
    --cfg_guidance_scale 3.0 \
    ${AMODAL_ARGS[@]+"${AMODAL_ARGS[@]}"} \
    ${GEO_ARGS[@]+"${GEO_ARGS[@]}"} \
    ${CARVE_ARGS[@]+"${CARVE_ARGS[@]}"} \
    ${ACTOR_ARGS[@]+"${ACTOR_ARGS[@]}"} \
    ${LEAN_ARGS[@]+"${LEAN_ARGS[@]}"} ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
    # JUDGING THIS RUN, in order:
    #  (0) "Sampled eval (best.pt rule vggp_sharp ...)" every 5 epochs: the
    #      SAME numbers, on the same 16 images, as the compositional run's
    #      sampled_vggp / sampled_sharp -- read the two logs side by side.
    #      "latent-cache check: consistent" must appear every epoch.
    #  (1) sample_psnr and the grid -- the grid is the check that PSNR is not
    #      just rewarding blur (the compositional run proved it can).
    #  (2) sample_psnr_known vs coarse_psnr_known: below the coarse render in
    #      non-hole regions = the model is destroying fidelity it was handed,
    #      and Config.known_blend is the fix.
    #  (3) the timing/lr line: LR where the schedule says, build_wait_minutes
    #      near zero (epoch 1 is slower: it fills the v6 cache).
    # The thesis numbers come from pipeline2_provenance.sbatch, not from here.

echo "Training finished: $(date)"

# Sync the coarse-render + VAE-latent cache back. Job 62502744 found this cache
# starting EVERY run at "0 already cached" for want of this block. Non-fatal:
# training already checkpointed successfully by this point.
set +e
echo "Syncing coarse cache back to persistent storage ..."
rsync -a "$CACHE_DIR/" "$PERSIST_CACHE/"
echo "Cache sync done: $(date)"
set -e
