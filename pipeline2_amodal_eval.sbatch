#!/bin/bash
#SBATCH -N 1                     # 1 node
#SBATCH -c 8                     # cores (data loading for the probe + eval)
#SBATCH --mem=48G
#SBATCH -G a100:1                # 1x A100
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 1-00:00:00            # ~1-3 h per run for eval_amodal over the val split
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# AMODAL EVALUATION of trained runs (paper-plan option 3, 2026-10-06).
# For every run directory in RUNS (relative to /scratch/vshonnav/deepcamera),
# on its LATEST checkpoint_epoch*.pt:
#   probe_amodal  (compositional runs only) does the frozen actor code hold the
#                 HIDDEN appearance? fresh decoder vs random-encoder / no-code
#                 controls -> amodal_results/probe_<run>.json
#   eval_amodal   generated target view scored per actor on observed /
#                 occluded / unseen pixels -> amodal_results/eval_<split>_<run>.json
# then compare_amodal: paired differences against the FIRST run in RUNS.
#
#   sbatch --export=ALL,RUNS="checkpoints_comp_v4 checkpoints_comp_v4_amodal" pipeline2_amodal_eval.sbatch
# The full set, reference first (the arm must beat BOTH controls):
#   RUNS="checkpoints_comp_v4 checkpoints_comp_v4_amodal checkpoints_comp_v4_amodal_data
#         checkpoints_comp_v4_amodal_inputs"
# Optional: SPLIT=test (thesis numbers), DO_PROBE=0 or DO_EVAL=0.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module load mamba/latest
source activate deepcamera
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PROJECT_DIR=/scratch/vshonnav/deepcamera
AMODAL_DIR=$PROJECT_DIR/carla_data_amodal
OUT=$PROJECT_DIR/amodal_results
SPLIT="${SPLIT:-val}"
DO_PROBE="${DO_PROBE:-1}"
DO_EVAL="${DO_EVAL:-1}"
RUNS="${RUNS:-}"
[ -n "$RUNS" ] || { echo "set RUNS=\"<run dir> [<run dir> ...]\" (first = reference)" >&2; exit 1; }
[ -d "$AMODAL_DIR" ] || { echo "MISSING: $AMODAL_DIR -- unzip carla_data_amodal there first" >&2; exit 1; }
cd "$PROJECT_DIR"
for f in pipeline2_compositional.py pipeline2_provenance.py amodal_data.py amodal_capture.py test_amodal.py \
         amodal_completer.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
echo "== amodal tests (CPU, ~1 min) =="
python test_amodal.py
mkdir -p "$OUT"

EVALS=()
for run in $RUNS; do
    dir=$PROJECT_DIR/$run
    ckpt=$(ls "$dir"/checkpoint_epoch*.pt 2>/dev/null | sort | tail -n 1 || true)
    [ -n "$ckpt" ] || { echo "SKIP $run: no checkpoint_epoch*.pt in $dir" >&2; continue; }
    name=$(basename "$run")
    echo "== $name: $ckpt =="
    if [ "$DO_PROBE" = "1" ] && [[ "$name" == checkpoints_comp* ]]; then
        python pipeline2_compositional.py probe_amodal --checkpoint "$ckpt" \
            --amodal_dir "$AMODAL_DIR" --output "$OUT/probe_$name.json"
    fi
    if [ "$DO_EVAL" = "1" ]; then
        python pipeline2_provenance.py eval_amodal --checkpoint "$ckpt" \
            --data_dir "$AMODAL_DIR" --split "$SPLIT" --mixed_precision bf16 \
            --output "$OUT/eval_${SPLIT}_$name.json"
        EVALS+=("$OUT/eval_${SPLIT}_$name.json")
    fi
done

if [ "${#EVALS[@]}" -ge 2 ]; then
    echo "== paired comparison (vs ${EVALS[0]}) =="
    python pipeline2_provenance.py compare_amodal "${EVALS[@]}" \
        --output "$OUT/compare_${SPLIT}.json"
fi
echo "Results in $OUT: $(date)"
