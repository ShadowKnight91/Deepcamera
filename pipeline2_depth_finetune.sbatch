#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8                     # the image processor runs in the data workers
#SBATCH --mem=48G
#SBATCH -G a100:1
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-03:00:00            # ~30-60 min a fold: 8000 steps of 8 images, then 2 x 200 frames scored
#SBATCH --array=0-4              # the folds: holdout_Town01/03/04/10HD, all
#SBATCH -o slurm.%A_%a.out
#SBATCH -e slurm.%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# AN ESTIMATOR FINE-TUNED ON THE TRAINING TOWNS, CROSS-FITTED BY TOWN. One array
# task per fold: holdout_<Town> trains on the other training towns and serves
# <Town>'s frames; all trains on every training town and serves val, test and
# the fresh town. Each task runs the script's selftest first (CPU, about a
# minute), then trains, then scores the frames it never saw against the base
# model: the last lines of its .out, and finetune.json.
#   ESTIMATOR=depth (default): the metric depth model (2026-11-10, plan Week 2 C
#       (d); finetune_depth.py) -> $PROJECT_DIR/depth_ft
#           sbatch pipeline2_depth_finetune.sbatch
#   ESTIMATOR=seg: the panoptic segmenter (2026-11-16, SPRINT 4: the labels
#       oracle found the instances to be the lever; finetune_seg.py) -> seg_ft
#           sbatch --export=ALL,ESTIMATOR=seg pipeline2_depth_finetune.sbatch
# Optional: OUT=<dir>, STEPS=8000, BATCH=8.
# Then the estimator cache with it (pipeline2_estgeo_precompute.sbatch, with
# SEG_CROSSFIT=<OUT>), and every estimated-geometry job takes SEG_CROSSFIT too.
# The base model must be in the HF cache (the geometry jobs already put it there).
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
ESTIMATOR="${ESTIMATOR:-depth}"
case "$ESTIMATOR" in
    depth) SCRIPT=finetune_depth.py; OUT_NAME=depth_ft ;;
    seg)   SCRIPT=finetune_seg.py;   OUT_NAME=seg_ft ;;
    *) echo "ESTIMATOR must be depth or seg, got '$ESTIMATOR'" >&2; exit 1 ;;
esac
OUT="${OUT:-$PROJECT_DIR/$OUT_NAME}"
STEPS="${STEPS:-8000}"
BATCH="${BATCH:-8}"
TASK="${SLURM_ARRAY_TASK_ID:-}"
for v in "$STEPS" "$BATCH"; do
    case "$v" in ''|*[!0-9]*) echo "STEPS and BATCH must be counts, got '$v'" >&2; exit 1 ;; esac
done
case "$TASK" in
    ''|*[!0-9]*) echo "no array task id ('$TASK'): submit with sbatch, which runs tasks 0-4" >&2; exit 1 ;;
esac
cd "$PROJECT_DIR"
for f in finetune_depth.py finetune_seg.py pipeline2_carla_v2.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
[ -d "$DATA_DIR" ] || { echo "MISSING: $DATA_DIR" >&2; exit 1; }
echo "== $SCRIPT selftest (CPU, tiny model) =="
python "$SCRIPT" selftest
echo "== the folds =="
python "$SCRIPT" folds --data_dir "$DATA_DIR"
echo "== $ESTIMATOR fold $TASK -> $OUT =="
python "$SCRIPT" train --data_dir "$DATA_DIR" --output_dir "$OUT" --fold_index "$TASK" \
    --steps "$STEPS" --batch_size "$BATCH" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "Done: $(date)"
