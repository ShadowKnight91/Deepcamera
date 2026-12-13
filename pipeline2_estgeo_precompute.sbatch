#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8                     # the photos are decoded in data workers
#SBATCH --mem=48G
#SBATCH -G a100:1                # the estimators
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-04:00:00            # ~15,000 frames at ~0.15 s each: under an hour; the rest is margin
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# THE ESTIMATORS' MAPS FOR EVERY SOURCE PHOTO (2026-11-11, plan Week 2-3 C:
# "precompute estimated depth / segmentation / instances for train, val and
# test"). Fills the estimator cache -- $PROJECT_DIR/geometry_cache, the one
# eval_all GEOMETRY=estimated and the geometry diagnostic already use -- for
# whole splits, so a run can TRAIN on estimated geometry: the trainers read
# these maps in their data workers (--geometry estimated) and refuse a missing
# one. Frames an evaluation already ran are served from the cache, not redone.
# The cache holds the RAW maps; the calibration and the edge filter are applied
# on load, so they need no precompute of their own.
#   sbatch --export=ALL,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft pipeline2_estgeo_precompute.sbatch
# Optional:
#   DEPTH_CROSSFIT=<dir>   depth from the model fine-tuned on the training towns,
#                          each frame from the fold that never saw its town
#                          (pipeline2_depth_finetune.sbatch). Without it: the
#                          off-the-shelf depth model.
#   SEG_CROSSFIT=<dir>     the same for the labels and instances (2026-11-16:
#                          ESTIMATOR=seg pipeline2_depth_finetune.sbatch). The
#                          cache folder is keyed by both, so a new folder fills.
#   SPLITS="train val test"  which splits (default: all three)
#   N=0                    0 = every frame; N = the first N of each split (a smoke test)
# Then the retrain (plan Week 3 C), with the settings the declared reading of
# job 938367 gave (plan Week 2 C (d)):
#   sbatch --export=ALL,RECIPE=parity,GROUNDED=1,AMODAL_LIFT=1,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_compositional.sbatch
#   sbatch --export=ALL,AMODAL_LIFT=1,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_controlnet.sbatch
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
DATA_DIR=$PROJECT_DIR/carla_data_v4
GEOMETRY_CACHE=$PROJECT_DIR/geometry_cache
SPLITS="${SPLITS:-train val test}"
N="${N:-0}"
case "$N" in ''|*[!0-9]*) echo "N must be a frame count, got '$N'" >&2; exit 1 ;; esac
for s in $SPLITS; do
    case "$s" in train|val|test) ;; *) echo "SPLITS must name train, val and/or test, got '$s'" >&2; exit 1 ;; esac
done
XF_ARGS=()
if [ -n "${DEPTH_CROSSFIT:-}" ]; then
    [ -d "$DEPTH_CROSSFIT" ] || { echo "DEPTH_CROSSFIT: no folder $DEPTH_CROSSFIT" >&2; exit 1; }
    case "$(basename "$DEPTH_CROSSFIT")" in
        *[!A-Za-z0-9_.-]*) echo "DEPTH_CROSSFIT's folder name must be plain (letters, digits, _ . -)" >&2; exit 1 ;;
    esac
    XF_ARGS=(--depth_crossfit "$DEPTH_CROSSFIT")
fi
if [ -n "${SEG_CROSSFIT:-}" ]; then
    [ -d "$SEG_CROSSFIT" ] || { echo "SEG_CROSSFIT: no folder $SEG_CROSSFIT" >&2; exit 1; }
    XF_ARGS+=(--seg_crossfit "$SEG_CROSSFIT")
fi
cd "$PROJECT_DIR"
for f in pipeline2_carla_v2.py pipeline2_controlnet.py pipeline2_compositional.py \
         pipeline2_provenance.py amodal_data.py amodal_completer.py test_geometry.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
[ -d "$DATA_DIR" ] || { echo "MISSING: $DATA_DIR" >&2; exit 1; }
python pipeline2_provenance.py check_contracts || {
    echo "FATAL: modules on Sol are out of step -- re-sync the files named above." >&2; exit 1; }
echo "== geometry tests (CPU, ~1 min) =="
python test_geometry.py
python -c "
from transformers import AutoConfig
from pipeline2_carla_v2 import Config
c = Config()
for m in (c.depth_model_id, c.seg_model_id):
    AutoConfig.from_pretrained(m)
print('estimators available:', c.depth_model_id, c.seg_model_id)
" || {
    echo "FATAL: an estimator is not in the HF cache -- download it on a login node" >&2
    exit 1; }
if [ -n "${DEPTH_CROSSFIT:-}" ]; then
    python -c "
import sys
from pipeline2_carla_v2 import crossfit_signature
print('cross-fit folds:', crossfit_signature(sys.argv[1]))
" "$DEPTH_CROSSFIT" || {
        echo "FATAL: $DEPTH_CROSSFIT is not a finished cross-fit folder (finetune_depth.py)" >&2
        exit 1; }
fi
if [ -n "${SEG_CROSSFIT:-}" ]; then
    python -c "
import sys
from pipeline2_carla_v2 import crossfit_signature
print('segmenter folds:', crossfit_signature(sys.argv[1]))
" "$SEG_CROSSFIT" || {
        echo "FATAL: $SEG_CROSSFIT is not a finished cross-fit folder (finetune_seg.py)" >&2
        exit 1; }
fi
mkdir -p "$GEOMETRY_CACHE"
echo "== precompute_geometry: $SPLITS -> $GEOMETRY_CACHE =="
# shellcheck disable=SC2086
python pipeline2_provenance.py precompute_geometry --data_dir "$DATA_DIR" \
    --geometry_cache "$GEOMETRY_CACHE" --splits $SPLITS --n_samples "$N" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" ${XF_ARGS[@]+"${XF_ARGS[@]}"}
echo "Done: $(date)"
