#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8                     # the image processor runs in the data workers
#SBATCH --mem=48G
#SBATCH -G a100:1
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-03:00:00            # ~30-60 min a fold: 8000 steps of 8 images, then 2 x 200 frames scored
#SBATCH --array=0-4              # finetune_depth.py folds: holdout_Town01/03/04/10HD, all
#SBATCH -o slurm.%A_%a.out
#SBATCH -e slurm.%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# THE DEPTH MODEL FINE-TUNED ON THE TRAINING TOWNS, CROSS-FITTED BY TOWN
# (2026-11-10, plan Week 2 C (d); finetune_depth.py has the details). One array
# task per fold: holdout_<Town> trains on the other training towns and gives
# depth to <Town>'s frames; all trains on every training town and gives depth to
# val, test and the fresh town. Each task runs finetune_depth.py's selftest
# first (CPU, under a minute), then trains, then scores the frames it never saw
# against the base model: the last lines of its .out, and finetune.json.
#   sbatch pipeline2_depth_finetune.sbatch
# Optional: OUT=<dir> (default $PROJECT_DIR/depth_ft), STEPS=8000, BATCH=8.
# Then the diagnostic with it (its declared reading: plan Week 2 C (d)):
#   sbatch --dependency=afterok:<this job's id> --export=ALL,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEFAULT=0 pipeline2_geometry_diag.sbatch
# The base model must be in the HF cache (the geometry jobs already put it there).
set -euo pipefail
export PYTHONUNBUFFERED=1
module load mamba/latest
source activate deepcamera
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PROJECT_DIR=/scratch/vshonnav/deepcamera
DATA_DIR=$PROJECT_DIR/carla_data_v4
OUT="${OUT:-$PROJECT_DIR/depth_ft}"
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
for f in finetune_depth.py pipeline2_carla_v2.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
[ -d "$DATA_DIR" ] || { echo "MISSING: $DATA_DIR" >&2; exit 1; }
echo "== finetune_depth.py selftest (CPU, tiny model) =="
python finetune_depth.py selftest
echo "== the folds =="
python finetune_depth.py folds --data_dir "$DATA_DIR"
echo "== fold $TASK -> $OUT =="
python finetune_depth.py train --data_dir "$DATA_DIR" --output_dir "$OUT" --fold_index "$TASK" \
    --steps "$STEPS" --batch_size "$BATCH" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "Done: $(date)"
