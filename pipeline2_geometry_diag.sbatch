#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8                     # the variants' coarse renders are CPU work
#SBATCH --mem=48G
#SBATCH -G a100:1                # the estimators, on the training-town frames
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-06:00:00            # ~1.5 h per model set: fit (300 train frames) + 200 val frames x 15 renders
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# WHERE THE ESTIMATED-GEOMETRY DROP COMES FROM (2026-10-31, plan Week 2 C).
# inspect_geometry on the val split with its partial oracles and depth
# calibrations (GEO_VARIANTS in pipeline2_provenance.py): every frame rendered
# with one thing from the ground truth (scale, labels, depth), and with each
# calibration a real photo could use (one global factor, people as rulers, a
# fixed or a known camera height). The calibrations' constants are fitted
# first on FIT_N frames spread over the TRAINING towns, never on val. No model
# is sampled: coarse renders only. The val estimator maps come from the
# geometry_cache the 30 Oct val job filled; the training frames' are computed
# here (GPU) and cached for later.
#   sbatch pipeline2_geometry_diag.sbatch
# Optional:
#   N=200 FIT_N=300               val frames inspected / training frames fitted on
#   DEPTH_MODELS="<hf id> ..."    also with each of these metric depth models
#   SEG_MODELS="<hf id> ..."      ... and each of these panoptic models
# Extra models must be in the HF cache: download them on a LOGIN node first,
#   python -c "from transformers import pipeline; pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf')"
#   python -c "from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation as M; m='facebook/mask2former-swin-large-cityscapes-panoptic'; AutoImageProcessor.from_pretrained(m); M.from_pretrained(m)"
# 2026-11-01 (after job 3801): the DEPTH SHAPE variants too -- remap (a
# depth-dependent factor fitted on the training towns), lowfreq_oracle and
# edge_oracle (how much of the shape loss is smooth, how much a perfect point
# filter buys), and the edge filter on top of the ruler at each EDGE_TAUS
# (default 0.005,0.01,0.02 1/m; 'none' = skip) -- with the fill columns that
# score holes and smears alike. Only the default set is needed for them:
#   sbatch pipeline2_geometry_diag.sbatch
# 2026-11-10 (plan Week 2 C (d), after job 855731): the depth model fine-tuned
# on the training towns, cross-fitted by town (pipeline2_depth_finetune.sbatch
# fills the folder):
#   DEPTH_CROSSFIT=<dir>          also the set crossfit_<dir name>: the fit
#                                 frames' depth from the folds that never saw
#                                 their towns, val's from all/; the edge variants
#                                 on whichever calibration leaves the least scale
#                                 error on the fit frames (--edge_base auto)
#   DEFAULT=0                     skip the default set (job 855731 has it)
#   sbatch --export=ALL,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEFAULT=0 pipeline2_geometry_diag.sbatch
# Its estimators run afresh (a cache of their own): about 2 h.
# Results: paper_results_v4/geometry_diag/<set>/inspect_geometry.json (+ .png,
# inspect_variants.png); the tables are in this job's .err. An earlier run's
# files in <set>/ are moved into <set>/before_<their time>/ first.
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
OUT=$PROJECT_DIR/paper_results_v4/geometry_diag
N="${N:-200}"
FIT_N="${FIT_N:-300}"
EDGE_TAUS="${EDGE_TAUS:-0.005,0.01,0.02}"
for v in "$N" "$FIT_N"; do
    case "$v" in ''|*[!0-9]*) echo "N and FIT_N must be frame counts, got '$v'" >&2; exit 1 ;; esac
done
case "$EDGE_TAUS" in
    none) ;;
    ''|*[!0-9.,]*|,*|*,|*,,*) echo "EDGE_TAUS must be 1/m values like 0.005,0.01 (or none), got '$EDGE_TAUS'" >&2; exit 1 ;;
esac
DEFAULT="${DEFAULT:-1}"
case "$DEFAULT" in 0|1) ;; *) echo "DEFAULT must be 0 or 1, got '$DEFAULT'" >&2; exit 1 ;; esac
if [ -n "${DEPTH_CROSSFIT:-}" ]; then
    [ -d "$DEPTH_CROSSFIT" ] || { echo "DEPTH_CROSSFIT: no folder $DEPTH_CROSSFIT" >&2; exit 1; }
    case "$(basename "$DEPTH_CROSSFIT")" in
        *[!A-Za-z0-9_.-]*) echo "DEPTH_CROSSFIT's folder name must be plain (letters, digits, _ . -)" >&2; exit 1 ;;
    esac
fi
if [ "$DEFAULT" = "0" ] && [ -z "${DEPTH_CROSSFIT:-}${DEPTH_MODELS:-}${SEG_MODELS:-}" ]; then
    echo "DEFAULT=0 with no DEPTH_CROSSFIT, DEPTH_MODELS or SEG_MODELS: nothing to run" >&2; exit 1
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
import sys
from transformers import AutoConfig
from pipeline2_carla_v2 import Config
c = Config()
for m in [c.depth_model_id, c.seg_model_id] + sys.argv[1:]:
    AutoConfig.from_pretrained(m)
print('estimators available:', c.depth_model_id, c.seg_model_id, *sys.argv[1:])
" ${DEPTH_MODELS:-} ${SEG_MODELS:-} || {
    echo "FATAL: an estimator is not in the HF cache -- download it on a login node (see the top)" >&2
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
mkdir -p "$OUT"

run() {
    local name=$1; shift
    echo ""; echo "== inspect_geometry: $name =="
    if [ -f "$OUT/$name/inspect_geometry.json" ]; then
        local keep="$OUT/$name/before_$(date -r "$OUT/$name/inspect_geometry.json" +%Y%m%dT%H%M)"
        mkdir -p "$keep"
        mv "$OUT/$name"/inspect_*.json "$OUT/$name"/inspect_*.png "$keep"/ 2>/dev/null || true
        echo "(the earlier $name results are in $keep)"
    fi
    python pipeline2_provenance.py inspect_geometry --data_dir "$DATA_DIR" --split val \
        --geometry_cache "$PROJECT_DIR/geometry_cache" --n_samples "$N" \
        --fit_split train --fit_n "$FIT_N" --edge_taus "$EDGE_TAUS" \
        --output_dir "$OUT/$name" "$@" < /dev/null \
        || echo "WARN: inspect_geometry $name failed" >&2
}
if [ "$DEFAULT" = "1" ]; then run default; else echo "(the default set skipped: DEFAULT=0)"; fi
for m in ${DEPTH_MODELS:-}; do run "depth_${m##*/}" --depth_model "$m"; done
for m in ${SEG_MODELS:-}; do run "seg_${m##*/}" --seg_model "$m"; done
if [ -n "${DEPTH_CROSSFIT:-}" ]; then
    run "crossfit_$(basename "$DEPTH_CROSSFIT")" --depth_crossfit "$DEPTH_CROSSFIT" --edge_base auto
fi
echo "Results in $OUT: $(date)"
