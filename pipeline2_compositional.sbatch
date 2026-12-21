#!/bin/bash

#SBATCH -N 1
#SBATCH -c 12
#SBATCH --mem=80G
#SBATCH -G a100:1
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 3-00:00:00
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# SceneLift-C, the method: train on carla_data_v4 (frozen SD 1.5 + ControlNet +
# grounded per-actor tokens). The defaults ARE the recipe of record:
# RECIPE=parity, GROUNDED=1, AMODAL_LIFT=1.
#
#   sbatch pipeline2_compositional.sbatch
#       -> checkpoints_comp_v4_parity_grounded_alift
#   sbatch --export=ALL,TOK_GRID=4 pipeline2_compositional.sbatch
#       -> ..._alift_g4          a 4 x 4 token grid per actor (default 2 x 2)
#   sbatch --export=ALL,TOK_GRID=4,ACTOR_CROP=whole pipeline2_compositional.sbatch
#       -> ..._alift_g4_whole    tokens from the WHOLE actor: the completer's
#                                texture where the photo hid it (SLConfig.actor_crop)
#   ACTOR_WEIGHT=2  -> ..._aw2   the loss counts actor cells 3x (SLConfig.actor_loss_weight)
#   ACTOR_BLANK=30  -> ..._ab30  on 30% of rows one actor's box is blanked in the render,
#                                so it is drawn from its tokens (SLConfig.actor_blank_p)
#                                The recipe since 16 Nov (SPRINT 3's R1):
#                                TOK_GRID=4,ACTOR_CROP=whole,ACTOR_WEIGHT=2,ACTOR_BLANK=30
#   COMPOSER_DEPTH=0 -> ..._cd0  no composer transformer. The Neural-Assets-style
#                                baseline (SPRINT 4): GROUNDED=0,ABLATION=no_depth_rank,
#                                COMPOSER_DEPTH=0 (+ the same ACTOR_WEIGHT / ACTOR_BLANK;
#                                it is given the method's 24 actors)
#   (AMODAL_LAYERS and W_VIS, the person layers and the who-hides-whom head, were
#    deleted on 16 Nov; commit ab579f5 has them. Setting either is refused.)
#   INIT_FROM=<checkpoint dir or .pt> -> ..._ft   a NEW run from that checkpoint's EMA weights
#                                (grown inputs start at zero), lr 9e-5 (the reference's last),
#                                NUM_EPOCHS 25 unless set: the SPRINT 2 fine-tunes. A dir means
#                                its LATEST checkpoint_epoch*.pt, as the eval jobs score (best.pt
#                                is picked on 16 images: the reference's is epoch 75, 0.30 dB
#                                per person below epoch 100 on val; F0-F2 of 14 Nov used it)
#   ADAPTER_BASE=<ControlNet-baseline checkpoint dir or .pt> -> ..._oa   (9 Dec) the OBJECT
#                                ADAPTER: that baseline frozen (EMA weights), the object
#                                stream added through a gated, box-grounded second
#                                cross-attention that starts at zero (SLConfig.adapter_base).
#                                Needs GROUNDED=1; with INIT_FROM only the object stream is
#                                taken from that (joint-model) checkpoint
#   GEOMETRY=estimated,DEPTH_CROSSFIT=...,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02   -> ..._est
#   PROXY_CARVE=1 -> ..._pc      ABLATION=no_actor_tokens -> checkpoints_comp_v4_abl_no_actor_tokens_...
#   AMODAL_LIFT=0 / GROUNDED=0 / RECIPE=none switch a piece of the recipe off.
#   RUN_TAG=name replaces the "parity" stem; EXTRA_ARGS="..." appends trainer
#   flags; NUM_EPOCHS (100); GRAD_CKPT=1 if batch 12 does not fit.
#   After a timeout: EXTRA_ARGS="--resume /scratch/vshonnav/deepcamera/<checkpoint dir> --lr_origin_epoch 1"
#
# The job checks the environment and the code on Sol, runs the test files and a
# 3-step pre-flight on the persistent data, stages the data to node-local disk,
# trains (100 epochs: about 28 h on an A100), and syncs the caches back.
# What to watch: sampled_psnr / sampled_vggp / sampled_sharp every 5 epochs
# (16 fixed val images, EMA weights), and "latent-cache consistency" near 1.0.
# Evaluate with pipeline2_provenance.sbatch (backend name: compositional_<the
# checkpoint folder's suffix>). The recipe's history: README.md section 7.5 and
# new_weekly_plan.txt; this script as it was: _archive/2026-11-14/.

set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load mamba/latest
# sbatch --export=ALL,... copies the submitting shell, conda env included. Leave
# that env first, with nounset off: a compiler package's (de)activate script
# reads unset variables (20 Nov: flash3d's stopped two jobs here under set -u).
set +u
for _ in 1 2 3; do [ "${CONDA_SHLVL:-0}" -gt 0 ] && source deactivate || break; done
source activate deepcamera
set -u

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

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

ABLATION="${ABLATION:-none}"
case "$ABLATION" in
    none|no_actor_tokens|no_layout|no_depth_rank|source_labels) ;;
    *) echo "ABLATION must be none|no_actor_tokens|no_layout|no_depth_rank|source_labels, got '$ABLATION'" >&2
       exit 1 ;;
esac
echo "Matched ablation: $ABLATION"

RECIPE="${RECIPE:-parity}"
GROUNDED="${GROUNDED:-1}"
TOK_GRID="${TOK_GRID:-2}"
ACTOR_CROP="${ACTOR_CROP:-box}"
ACTOR_WEIGHT="${ACTOR_WEIGHT:-0}"
ACTOR_BLANK="${ACTOR_BLANK:-0}"
case "$ACTOR_WEIGHT" in ''|*[!0-9]*) echo "ACTOR_WEIGHT must be a whole number (0 = off), got '$ACTOR_WEIGHT'" >&2; exit 1 ;; esac
case "$ACTOR_BLANK" in ''|*[!0-9]*) echo "ACTOR_BLANK must be a percentage 0-100 (0 = off), got '$ACTOR_BLANK'" >&2; exit 1 ;; esac
[ "$ACTOR_BLANK" -le 100 ] || { echo "ACTOR_BLANK must be a percentage 0-100, got '$ACTOR_BLANK'" >&2; exit 1; }
case "$TOK_GRID" in [1-8]) ;; *) echo "TOK_GRID must be 1-8 (tokens per actor = its square), got '$TOK_GRID'" >&2; exit 1 ;; esac
case "$ACTOR_CROP" in box|whole) ;; *) echo "ACTOR_CROP must be box or whole, got '$ACTOR_CROP'" >&2; exit 1 ;; esac
COMPILE="${COMPILE:-0}"
RECIPE_ARGS=()
case "$RECIPE" in
    none) ;;
    parity)
        RECIPE_ARGS=(--unet_lora_rank 128 --unfreeze_up_blocks
                     --min_snr_gamma 0 --cfg_null_image --w_recon 0.03
                     --anchor_weight_norm --ema_decay 0.9995
                     --lr_schedule cn --lr_warmup_steps 0
                     --batch_size 12 --lr 1.5e-4
                     --mask_pad_tokens --clip_heads_separately)
        [ "${GRAD_CKPT:-0}" = "1" ] || RECIPE_ARGS+=(--no_grad_checkpoint)
        RUN_TAG="${RUN_TAG:-parity}" ;;
    *) echo "RECIPE must be parity or none, got '$RECIPE'" >&2; exit 1 ;;
esac
case "$GROUNDED" in
    0) ;;
    1) RECIPE_ARGS+=(--grounded_tokens --actor_tok_grid "$TOK_GRID" --max_actors 24)
       RUN_TAG="${RUN_TAG:+${RUN_TAG}_}grounded" ;;
    *) echo "GROUNDED must be 0 or 1, got '$GROUNDED'" >&2; exit 1 ;;
esac
AMODAL_LIFT="${AMODAL_LIFT:-1}"
AMODAL_COMPLETER="${AMODAL_COMPLETER:-/scratch/vshonnav/deepcamera/amodal_completer/completer.pt}"
case "$AMODAL_LIFT" in
    0) ;;
    1) [ -f "$AMODAL_COMPLETER" ] || {
           echo "MISSING: $AMODAL_COMPLETER -- run pipeline2_amodal_lift.sbatch first" >&2; exit 1; }
       RECIPE_ARGS+=(--amodal_completer "$AMODAL_COMPLETER")
       RUN_TAG="${RUN_TAG:+${RUN_TAG}_}alift" ;;
    *) echo "AMODAL_LIFT must be 0 or 1, got '$AMODAL_LIFT'" >&2; exit 1 ;;
esac
if [ "$TOK_GRID" != "2" ]; then
    [ "$GROUNDED" = "1" ] || { echo "TOK_GRID needs GROUNDED=1" >&2; exit 1; }
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}g$TOK_GRID"
fi
if [ "$ACTOR_CROP" = "whole" ]; then
    RECIPE_ARGS+=(--actor_crop whole)
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}whole"
fi
if [ "$ACTOR_WEIGHT" != "0" ]; then
    RECIPE_ARGS+=(--actor_loss_weight "$ACTOR_WEIGHT")
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}aw$ACTOR_WEIGHT"
fi
if [ "$ACTOR_BLANK" != "0" ]; then
    RECIPE_ARGS+=(--actor_blank_p "$(printf '0.%02d' "$ACTOR_BLANK" | sed 's/^0\.100$/1.0/')")
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}ab$ACTOR_BLANK"
fi
# COMPOSER_DEPTH=0 (2026-11-16): no composer transformer. With GROUNDED=0 and
# ABLATION=no_depth_rank it is Neural Assets' token design, the SPRINT 4 baseline.
COMPOSER_DEPTH="${COMPOSER_DEPTH:-}"
if [ -n "$COMPOSER_DEPTH" ]; then
    case "$COMPOSER_DEPTH" in *[!0-9]*) echo "COMPOSER_DEPTH must be a layer count, got '$COMPOSER_DEPTH'" >&2; exit 1 ;; esac
    RECIPE_ARGS+=(--composer_depth "$COMPOSER_DEPTH")
    # Ungrounded tokens keep the nearest 10 actors by default; the method
    # (GROUNDED=1) keeps 24. The baseline gets the method's 24, so the
    # comparison is about the token design, not how many actors have tokens.
    [ "$GROUNDED" = "1" ] || RECIPE_ARGS+=(--max_actors 24)
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}cd$COMPOSER_DEPTH"
fi
case "${AMODAL_LAYERS:-0}${W_VIS:-0}" in
    00) ;;
    *) echo "AMODAL_LAYERS / W_VIS: the person layers and the who-hides-whom head were deleted" \
            "on 16 Nov 2026 (commit ab579f5 has them)" >&2; exit 1 ;;
esac
# ADAPTER_BASE (9 Dec, plan PUSH l): the OBJECT ADAPTER on a frozen ControlNet
# baseline. A folder means its latest checkpoint_epoch*.pt (the one the eval
# jobs score). With INIT_FROM, only the object stream comes from that checkpoint.
ADAPTER_BASE="${ADAPTER_BASE:-}"
if [ -n "$ADAPTER_BASE" ]; then
    [ "$GROUNDED" = "1" ] || { echo "ADAPTER_BASE needs GROUNDED=1" >&2; exit 1; }
    if [ -d "$ADAPTER_BASE" ]; then
        BASE_DIR="$ADAPTER_BASE"
        ADAPTER_BASE=$(ls "$BASE_DIR"/checkpoint_epoch*.pt 2>/dev/null | sort | tail -n 1)
        [ -n "$ADAPTER_BASE" ] || { echo "ADAPTER_BASE: no checkpoint_epoch*.pt in $BASE_DIR" >&2; exit 1; }
    fi
    [ -f "$ADAPTER_BASE" ] || { echo "ADAPTER_BASE: no checkpoint $ADAPTER_BASE" >&2; exit 1; }
    RECIPE_ARGS+=(--adapter_base "$ADAPTER_BASE")
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}oa"
fi
INIT_FROM="${INIT_FROM:-}"
if [ -n "$INIT_FROM" ]; then
    if [ -d "$INIT_FROM" ]; then
        INIT_DIR="$INIT_FROM"
        INIT_FROM=$(ls "$INIT_DIR"/checkpoint_epoch*.pt 2>/dev/null | sort | tail -n 1)
        [ -n "$INIT_FROM" ] || { echo "INIT_FROM: no checkpoint_epoch*.pt in $INIT_DIR" >&2; exit 1; }
    fi
    [ -f "$INIT_FROM" ] || { echo "INIT_FROM: no checkpoint $INIT_FROM" >&2; exit 1; }
    RECIPE_ARGS+=(--init_from "$INIT_FROM" --lr 9e-5)
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}ft"
    NUM_EPOCHS="${NUM_EPOCHS:-25}"
fi
GEOMETRY="${GEOMETRY:-gt}"
GEOMETRY_CACHE="${GEOMETRY_CACHE:-/scratch/vshonnav/deepcamera/geometry_cache}"
case "$GEOMETRY" in
    gt) if [ -n "${DEPTH_CROSSFIT:-}${SEG_CROSSFIT:-}${DEPTH_SCALE:-}${DEPTH_RULER:-}${DEPTH_EDGE:-}" ]; then
            echo "DEPTH_CROSSFIT / SEG_CROSSFIT / DEPTH_SCALE / DEPTH_RULER / DEPTH_EDGE apply to GEOMETRY=estimated only" >&2
            exit 1
        fi ;;
    estimated)
        [ -d "$GEOMETRY_CACHE" ] || {
            echo "MISSING: $GEOMETRY_CACHE -- run pipeline2_estgeo_precompute.sbatch first" >&2; exit 1; }
        RECIPE_ARGS+=(--geometry estimated --geometry_cache "$GEOMETRY_CACHE")
        if [ -n "${DEPTH_CROSSFIT:-}" ]; then
            [ -d "$DEPTH_CROSSFIT" ] || { echo "DEPTH_CROSSFIT: no folder $DEPTH_CROSSFIT" >&2; exit 1; }
            RECIPE_ARGS+=(--depth_crossfit "$DEPTH_CROSSFIT")
        fi
        if [ -n "${SEG_CROSSFIT:-}" ]; then
            [ -d "$SEG_CROSSFIT" ] || { echo "SEG_CROSSFIT: no folder $SEG_CROSSFIT" >&2; exit 1; }
            RECIPE_ARGS+=(--seg_crossfit "$SEG_CROSSFIT")
        fi
        for kv in "DEPTH_SCALE:--depth_global_scale" "DEPTH_RULER:--depth_ruler" \
                  "DEPTH_EDGE:--depth_edge_tau"; do
            geo_name=${kv%%:*}; geo_flag=${kv#*:}; geo_val=${!geo_name:-}
            if [ -n "$geo_val" ]; then
                case "$geo_val" in
                    *[!0-9.]*|.*|*.) echo "$geo_name must be a number like 0.965, got '$geo_val'" >&2; exit 1 ;;
                esac
                RECIPE_ARGS+=("$geo_flag" "$geo_val")
            fi
        done
        RUN_TAG="${RUN_TAG:+${RUN_TAG}_}est${SEG_CROSSFIT:+_sft}${GEO_TAG:+_$GEO_TAG}" ;;
    *) echo "GEOMETRY must be gt or estimated, got '$GEOMETRY'" >&2; exit 1 ;;
esac
PROXY_CARVE="${PROXY_CARVE:-0}"
case "$PROXY_CARVE" in
    0) ;;
    1) RECIPE_ARGS+=(--proxy_carve)
       RUN_TAG="${RUN_TAG:+${RUN_TAG}_}pc" ;;
    *) echo "PROXY_CARVE must be 0 or 1, got '$PROXY_CARVE'" >&2; exit 1 ;;
esac
COMPILE_ARGS=(--no_compile)
[ "$COMPILE" = "1" ] && COMPILE_ARGS=()
echo "Recipe: $RECIPE | grounded: $GROUNDED (token grid $TOK_GRID) | actor crop: $ACTOR_CROP | amodal lift: $AMODAL_LIFT | init from: ${INIT_FROM:-<none>} | geometry: $GEOMETRY | args: ${RECIPE_ARGS[*]:-<none>}"
RUN_TAG="${RUN_TAG:-}"
NUM_EPOCHS="${NUM_EPOCHS:-100}"

read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
echo "Run tag: ${RUN_TAG:-<none>} | epochs: $NUM_EPOCHS | extra args: ${EXTRA_ARGS:-<none>}"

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

echo "== cross-module contracts =="
( cd "$PROJECT_DIR" && python pipeline2_provenance.py check_contracts ) || exit 1

echo "== static self-call check =="
( cd "$PROJECT_DIR" && python selfcall_check.py \
        pipeline2_compositional.py pipeline2_controlnet.py pipeline2_carla_v2.py )
echo "==========================="

echo "== compositional unit tests =="
( cd "$PROJECT_DIR" && python test_compositional.py pipeline2_compositional.py )
echo "=============================="

echo "== amodal tests =="
( cd "$PROJECT_DIR" && python test_amodal.py )
echo "=================="

echo "== amodal front-end tests =="
( cd "$PROJECT_DIR" && REQUIRE_FRONTEND=1 AMODAL_COMPLETER_DEVICE=cpu python test_amodal_completer.py )
echo "============================="

echo "== parity + grounded-token tests =="
( cd "$PROJECT_DIR" && python test_parity_grounding.py )
echo "==================================="

echo "== actor dropout + actor guidance tests =="
( cd "$PROJECT_DIR" && python test_actor_guidance.py )
echo "=========================================="

echo "== training-path fix tests =="
( cd "$PROJECT_DIR" && python test_training_fixes.py )
echo "============================="

echo "== geometry + backend smoke tests =="
( cd "$PROJECT_DIR" && python test_geometry.py && python test_backends_smoke.py )
echo "===================================="

V4=/scratch/vshonnav/deepcamera/carla_data_v4
if [ ! -d "$V4" ]; then
    echo "MISSING: $V4 -- copy the carla_data_v4 collection to Sol first" >&2
    exit 1
fi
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

echo "== pre-flight (3 steps, persistent data, no checkpointing) =="
PREFLIGHT_OUT="${TMPDIR:-/tmp}/preflight.${SLURM_JOB_ID}"
PREFLIGHT_LOG="${TMPDIR:-/tmp}/preflight.${SLURM_JOB_ID}.log"
( cd "$PROJECT_DIR" && python pipeline2_compositional.py train \
    --data_dir "$V4" \
    --output_dir "$PREFLIGHT_OUT" \
    --coarse_cache_dir /scratch/vshonnav/deepcamera/coarse_cache_v4data \
    --batch_size 8 \
    --smoke_steps 3 \
    --ablation "$ABLATION" \
    ${RECIPE_ARGS[@]+"${RECIPE_ARGS[@]}"} \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --mixed_precision bf16 \
    ${COMPILE_ARGS[@]+"${COMPILE_ARGS[@]}"} \
  ) 2>&1 | tee "$PREFLIGHT_LOG"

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

LOCAL="${TMPDIR:-/tmp}/vshonnav.${SLURM_JOB_ID}"
mkdir -p "$LOCAL"
echo "Staging to $LOCAL ..."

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

mkdir -p /scratch/vshonnav/deepcamera/coarse_cache_v4data
stage /scratch/vshonnav/deepcamera/coarse_cache_v4data "$LOCAL/coarse_cache"
stage "$V4"                                            "$LOCAL/carla_data"   # ~40 GB
GEO_STAGED_ARGS=()
if [ "$GEOMETRY" = "estimated" ]; then
    stage "$GEOMETRY_CACHE" "$LOCAL/geometry_cache"
    GEO_STAGED_ARGS=(--geometry_cache "$LOCAL/geometry_cache")
fi

df -h "$LOCAL"
echo "Staging done: $(date)"

DATA_DIR="$LOCAL/carla_data"
CACHE_DIR="$LOCAL/coarse_cache"
PROJECT_DIR=/scratch/vshonnav/deepcamera
OUT_DIR=$PROJECT_DIR/checkpoints_comp_v4
if [ "$ABLATION" != "none" ]; then
    OUT_DIR=${OUT_DIR}_abl_${ABLATION}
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
    ${GEO_STAGED_ARGS[@]+"${GEO_STAGED_ARGS[@]}"} \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --mixed_precision bf16 \
    ${COMPILE_ARGS[@]+"${COMPILE_ARGS[@]}"}

echo "Training finished: $(date)"

set +e
echo "Syncing cache back to persistent storage ..."
rsync -a "$CACHE_DIR/" /scratch/vshonnav/deepcamera/coarse_cache_v4data/
echo "Cache sync done: $(date)"
set -e
