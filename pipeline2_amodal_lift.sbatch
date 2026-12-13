#!/bin/bash
#SBATCH -N 1                     # 1 node
#SBATCH -c 12                    # cores (8 data workers for the completer + rendering)
#SBATCH --mem=64G
#SBATCH -G a100:1                # 1x A100 (the completer is small; most time is data)
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-10:00:00            # ~1 h staging, ~2-3 h training, ~1 h for the two checks
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# THE AMODAL FRONT-END, step 1 of 2 (2026-10-21; amodal_completer.py's header
# says why). One job:
#   1. train the person completer on carla_data_amodal's TRAIN towns, keep the
#      epoch with the best hidden-part IoU on Town02 -> $OUT/completer.pt (+ .json)
#   2. THE CHECK that decides whether step 2 is worth its GPU-day: eval_amodal on
#      the COARSE RENDER alone (no checkpoint, no diffusion) over the val split,
#      WITHOUT and WITH the completer, paired by compare_amodal. The rows that
#      matter: "person / occluded" -- the coarse render's PSNR and VGG on parts
#      of people that were behind something in the photo and are in view after
#      the move -- and the front-end block under the table (how much of that
#      part the coarse render covers and labels "person": ~0 today).
#   sbatch pipeline2_amodal_lift.sbatch
# Step 2, only if the check improves person / occluded:
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1,AMODAL_LIFT=1 pipeline2_compositional.sbatch
# Options: EPOCHS (default 20), FORCE=1 to retrain over an existing completer
# (the old file is moved aside: a run trained on it needs it to be evaluated).
# REAL_PEOPLE=<folder> REAL_FRAC=0.3|1 (2026-11-14): with real people behind
# pasted occluders, into amodal_completer_real<FRAC>/ (see below).
#
# ORACLE CEILINGS (2026-10-29; amodal_strategy.md, step B). ORACLE=1 trains
# nothing: with the existing completer it runs the coarse-render check four
# ways on val -- no completer, the completer, the completer's output replaced
# by the TRUE whole-body mask (--oracle mask), and by the true mask AND true
# hidden colours (--oracle mask_rgb) -- and pairs them with compare_amodal:
#   compare_completer   completer - none      (the original check, repeated)
#   compare_oracle      mask - completer, mask_rgb - completer
#   compare_colour      mask_rgb - mask
# completer -> mask is what a better MASK can buy; mask -> mask_rgb what better
# COLOURS can buy; what stays below the visible parts' score is the flat
# billboard. Each oracle run also logs, in the source view, where the true
# hidden pixels go (inside `allowed`, inside the window, added) and the
# completer's own recall and precision of them. Val only (development), read in
# place (one pass each, no staging): four coarse-only passes, roughly half an
# hour to 45 minutes each (the two-check run above took about an hour).
#   sbatch -t 0-05:00:00 --export=ALL,ORACLE=1 pipeline2_amodal_lift.sbatch
#
# B2 (2026-10-30; amodal_strategy.md B). The ceilings (job 66956254) showed
# `allowed` keeps only 60% of the true hidden pixels. ORACLE=free runs ONE pass,
# --oracle mask_rgb_free (the true mask and colours outside `allowed` too), and
# pairs it with ORACLE=1's mask_rgb run (compare_free: what the rule costs). Its
# log splits the excluded pixels by what the photo shows there. About 15 min:
#   sbatch -t 0-01:00:00 --export=ALL,ORACLE=free pipeline2_amodal_lift.sbatch
#
# THE HIDDEN-PART METRIC SUITE (2026-10-30; amodal_strategy.md F and the band).
# eval_amodal now also records the strict hidden part (the ground truth's
# 1-2 px wider outline taken out), low-frequency PSNR and a people-at-least-
# 20%-hidden stratum. ORACLE_OUT=<folder> sends the oracle runs elsewhere than
# oracle_val, so the earlier results stay; re-running ORACLE=1 there measures
# the band and repeats the ceilings under the strict definition (~50 min):
#   sbatch -t 0-02:00:00 --export=ALL,ORACLE=1,ORACLE_OUT=oracle_val_suite pipeline2_amodal_lift.sbatch
#
# SILHOUETTE (2026-11-12; amodal_strategy.md F). With ORACLE=1 or free,
# SILHOUETTE=1 adds --silhouette to every pass: the panoptic segmenter on the
# coarse render and the real target, so each run also records silhouette recall
# per part and the best segment IoU per person (the hidden limbs too, on a
# capture with skeletons). The completer against no completer on that row is
# the first read of the real completer on it. Use a new ORACLE_OUT (~1.5 h):
#   sbatch -t 0-03:00:00 --export=ALL,ORACLE=1,ORACLE_OUT=oracle_val_sil,SILHOUETTE=1 pipeline2_amodal_lift.sbatch
#
# Every run prints its mode first. A .out with no "== mode:" line came from a
# copy of this file older than the oracle: it ignores ORACLE=1 and takes the
# training path (job 66936428 did), so copy the current one to Sol.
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
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PROJECT_DIR=/scratch/vshonnav/deepcamera
AMODAL_SRC=$PROJECT_DIR/carla_data_amodal
OUT=$PROJECT_DIR/amodal_completer
EPOCHS="${EPOCHS:-20}"
FORCE="${FORCE:-0}"
# REAL PEOPLE (2026-11-14, SPRINT 2 idea 3): REAL_PEOPLE=<prepare_real folder>
# with REAL_FRAC=0.3 (that share of the items: real people behind pasted
# occluders) or REAL_FRAC=1 (real only, the simulator-free control) trains a
# completer into its own folder, amodal_completer_real<FRAC>, and scores it
# on the held-out real people as well as on Town02.
REAL_PEOPLE="${REAL_PEOPLE:-}"
REAL_FRAC="${REAL_FRAC:-0}"
REAL_ARGS=()
if [ -n "$REAL_PEOPLE" ]; then
    [ -d "$REAL_PEOPLE" ] || { echo "REAL_PEOPLE: no folder $REAL_PEOPLE" >&2; exit 1; }
    case "$REAL_FRAC" in 0|0.0|*[!0-9.]*|.*|*.) echo "REAL_FRAC must be in (0, 1], got '$REAL_FRAC'" >&2; exit 1 ;; esac
    REAL_ARGS=(--real_people "$REAL_PEOPLE" --real_frac "$REAL_FRAC")
    OUT="${OUT}_real${REAL_FRAC//./p}"
fi
ORACLE="${ORACLE:-0}"
case "$ORACLE" in 0|1|free) ;; *) echo "ORACLE must be 0, 1 or free, got '$ORACLE'" >&2; exit 1 ;; esac
ORACLE_OUT="${ORACLE_OUT:-oracle_val}"
SILHOUETTE="${SILHOUETTE:-0}"
case "$SILHOUETTE" in 0|1) ;; *) echo "SILHOUETTE must be 0 or 1, got '$SILHOUETTE'" >&2; exit 1 ;; esac
[ "$SILHOUETTE" = "0" ] || [ "$ORACLE" != "0" ] || { echo "SILHOUETTE=1 is for the coarse-render checks: set ORACLE=1 (or free)" >&2; exit 1; }
case "$ORACLE_OUT" in ''|*[!A-Za-z0-9_.-]*) echo "ORACLE_OUT must be a folder name, got '$ORACLE_OUT'" >&2; exit 1 ;; esac
case "$ORACLE" in
    1)    echo "== mode: oracle ceilings -- trains nothing, measures $OUT/completer.pt ==" ;;
    free) echo "== mode: oracle without the allowed rule (B2) -- trains nothing, measures $OUT/completer.pt ==" ;;
    *)    echo "== mode: train the completer ($EPOCHS epochs), then the check ==" ;;
esac

echo "== environment check =="
python - <<'PY'
import importlib, sys
missing = []
for name in ("torch", "numpy", "cv2", "scipy", "sklearn", "trimesh", "torchvision",
             "diffusers", "accelerate", "peft"):
    try:
        importlib.import_module(name)
    except Exception as e:
        missing.append(f"{name}: {type(e).__name__}: {e}")
if missing:
    sys.exit("MISSING from the deepcamera env:\n  - " + "\n  - ".join(missing))
import torch
print("cuda:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY

echo "== required source files present in \$PROJECT_DIR =="
for f in pipeline2_carla_v2.py pipeline2_controlnet.py pipeline2_compositional.py \
         pipeline2_provenance.py amodal_data.py amodal_capture.py amodal_completer.py \
         test_amodal_completer.py; do
    [ -f "$PROJECT_DIR/$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- rsync it to Sol" >&2; exit 1; }
done
[ -d "$AMODAL_SRC" ] || { echo "MISSING: $AMODAL_SRC -- copy carla_data_amodal to Sol first" >&2; exit 1; }
( cd "$PROJECT_DIR" && python pipeline2_provenance.py check_contracts ) || exit 1

echo "== amodal front-end tests (CPU, < 1 min) =="
( cd "$PROJECT_DIR" && REQUIRE_FRONTEND=1 AMODAL_COMPLETER_DEVICE=cpu python test_amodal_completer.py )

if [ "$ORACLE" != "0" ]; then
    [ -f "$OUT/completer.pt" ] || {
        echo "MISSING: $OUT/completer.pt -- the oracle runs are measured against it" >&2; exit 1; }
    OD=$OUT/$ORACLE_OUT
    if [ "$ORACLE" = "1" ]; then
        runs="none completer mask mask_rgb"
        pairs=("completer:none completer" "oracle:completer mask mask_rgb" "colour:mask mask_rgb")
        need=--oracle
    else                                      # B2: one pass, paired with ORACLE=1's mask_rgb
        runs=mask_rgb_free
        pairs=("free:mask_rgb mask_rgb_free")
        need=mask_rgb_free
        [ -f "$OD/coarse_val_mask_rgb.json" ] || {
            echo "MISSING: $OD/coarse_val_mask_rgb.json -- ORACLE=free is paired with" \
                 "ORACLE=1's runs; run that first" >&2; exit 1; }
    fi
    # a pipeline2_provenance.py older than the oracle would only fail at the
    # first pass that needs it, up to an hour in
    help=$(cd "$PROJECT_DIR" && python pipeline2_provenance.py coarse_amodal --help)
    case "$help" in
        *"$need"*) ;;
        *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no coarse_amodal $need" \
                "-- copy the current one to Sol" >&2; exit 1 ;;
    esac
    if [ "$SILHOUETTE" = "1" ]; then
        case "$help" in
            *--silhouette*) ;;
            *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no coarse_amodal --silhouette" \
                    "-- copy the current one to Sol" >&2; exit 1 ;;
        esac
    fi
    mkdir -p "$OD"
    for run in $runs; do
        args=()
        case "$run" in
            none) ;;
            completer) args=(--amodal_completer "$OUT/completer.pt") ;;
            *) args=(--amodal_completer "$OUT/completer.pt" --oracle "$run") ;;
        esac
        [ "$SILHOUETTE" = "0" ] || args+=(--silhouette)
        echo "== oracle ceilings: coarse render, $run, val: $(date) =="
        ( cd "$PROJECT_DIR" && python pipeline2_provenance.py coarse_amodal \
              --data_dir "$AMODAL_SRC" --split val ${args[@]+"${args[@]}"} \
              --output "$OD/coarse_val_$run.json" )
    done
    for pair in "${pairs[@]}"; do
        name=${pair%%:*}
        files=()
        for run in ${pair#*:}; do files+=("$OD/coarse_val_$run.json"); done
        echo "== compare_$name: ${pair#*:} =="
        ( cd "$PROJECT_DIR" && python pipeline2_provenance.py compare_amodal "${files[@]}" \
              --output "$OD/compare_$name.json" --data_dir "$AMODAL_SRC" )
    done
    echo "Oracle ceilings in $OD: $(date)"
    exit 0
fi

mkdir -p "$OUT"
if [ -f "$OUT/completer.pt" ]; then
    if [ "$FORCE" != "1" ]; then
        echo "$OUT/completer.pt already exists and this job would train a new one; nothing was changed." >&2
        echo "To measure the existing completer use ORACLE=1. FORCE=1 is only for replacing it on" >&2
        echo "purpose: it is moved aside, and runs trained on it still need it to be evaluated." >&2
        exit 1
    fi
    old="$OUT/completer.$(date +%Y%m%d_%H%M%S).pt"
    mv "$OUT/completer.pt" "$old"
    [ -f "$OUT/completer.pt.json" ] && mv "$OUT/completer.pt.json" "$old.json"
    echo "moved the previous completer aside: $old"
fi

# Stage the amodal data to local disk: 20 epochs re-read every train sample,
# and BeeGFS small-file latency would dominate (see pipeline2_compositional's
# PARALLEL STAGING note).
LOCAL="${TMPDIR:-/tmp}/vshonnav.${SLURM_JOB_ID}"
mkdir -p "$LOCAL"
STAGE_STREAMS="${STAGE_STREAMS:-12}"
stage() {   # stage SRC DST: copy SRC/ into DST/ with $STAGE_STREAMS rsyncs
    local src=$1 dst=$2 list p s rc=0 pids=()
    list=$(mktemp "$LOCAL/.stage.XXXXXX")
    ( cd "$src" && find . ! -type d ! -name '*.tmp*' ! -path './_coarse_cache/*' ) > "$list"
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
stage "$AMODAL_SRC" "$LOCAL/carla_data_amodal"
AMODAL_DIR="$LOCAL/carla_data_amodal"

echo "== 1. train the completer ($EPOCHS epochs): $(date) =="
( cd "$PROJECT_DIR" && python amodal_completer.py train --amodal_dir "$AMODAL_DIR" \
      --output "$OUT/completer.pt" --epochs "$EPOCHS" --workers 8 \
      ${REAL_ARGS[@]+"${REAL_ARGS[@]}"} )
cat "$OUT/completer.pt.json"
if [ -n "$REAL_PEOPLE" ]; then
    echo "== 1b. held-out real people behind pasted occluders: $(date) =="
    ( cd "$PROJECT_DIR" && python amodal_completer.py validate --checkpoint "$OUT/completer.pt" \
          --real_people "$REAL_PEOPLE" --output "$OUT/real_people_val.json" )
fi

echo "== 2. the check: coarse render without vs with the completer, val: $(date) =="
( cd "$PROJECT_DIR" && python pipeline2_provenance.py coarse_amodal --data_dir "$AMODAL_DIR" \
      --split val --output "$OUT/coarse_val_without.json" )
( cd "$PROJECT_DIR" && python pipeline2_provenance.py coarse_amodal --data_dir "$AMODAL_DIR" \
      --split val --amodal_completer "$OUT/completer.pt" --output "$OUT/coarse_val_with.json" )
( cd "$PROJECT_DIR" && python pipeline2_provenance.py compare_amodal \
      "$OUT/coarse_val_without.json" "$OUT/coarse_val_with.json" \
      --output "$OUT/compare_coarse_val.json" --data_dir "$AMODAL_DIR" )
echo "Results in $OUT: $(date)"
echo "Next, if person / occluded improved:"
echo "  sbatch --export=ALL,RECIPE=parity,GROUNDED=1,AMODAL_LIFT=1 pipeline2_compositional.sbatch"
