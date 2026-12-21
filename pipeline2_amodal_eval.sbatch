#!/bin/bash
#SBATCH -N 1                     # 1 node
#SBATCH -c 8                     # cores (data loading for the eval)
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
#   eval_amodal   generated target view scored per actor on observed /
#                 occluded / unseen pixels -> amodal_results/eval_<split>_<run>.json
# then compare_amodal: paired differences against the FIRST run in RUNS.
#
#   sbatch --export=ALL,RUNS="checkpoints_comp_v4 checkpoints_comp_v4_amodal" pipeline2_amodal_eval.sbatch
# The full set, reference first (the arm must beat BOTH controls):
#   RUNS="checkpoints_comp_v4 checkpoints_comp_v4_amodal checkpoints_comp_v4_amodal_data
#         checkpoints_comp_v4_amodal_inputs"
# Optional: SPLIT=test (thesis numbers). DO_PROBE is accepted and ignored: the
# token-route probe (probe_amodal) went with that arm on 2026-11-14.
#
# 2026-11-12, the measurements the fresh-town plan still needed:
#   SILHOUETTE=1        also run the panoptic segmenter on every generated view,
#                       coarse render and real target: silhouette recall per
#                       part, segment IoU, and -- where the capture recorded
#                       skeletons.npz -- the hidden limbs found. Needs the
#                       segmenter in the HF cache (pre-download on a login node).
#   GEOMETRY=estimated  lift the source photo from the estimators, with
#                       GEOMETRY_CACHE, DEPTH_CROSSFIT, SEG_CROSSFIT, DEPTH_SCALE, DEPTH_RULER
#                       and DEPTH_EDGE as in pipeline2_provenance.sbatch. The
#                       scored actors and hidden parts stay the ground truth's.
#                       Files get an _est... tag, so both geometries can sit in
#                       one folder; pair them afterwards with compare_amodal
#                       (eval_val_<run>.json eval_val_est..._<run>.json).
#   AMODAL_DIR=...      another amodal dataset (default carla_data_amodal).
#   OUT_TAG=name        write into amodal_results/<name> (keeps a job's files apart).
# Val, the retrained pair's settings (Week 3 C), both refiners with the completer:
#   sbatch --export=ALL,RUNS="checkpoints_cn_v4_alift checkpoints_comp_v4_parity_grounded_alift",DO_PROBE=0,SILHOUETTE=1,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_amodal_eval.sbatch
#
# SPLIT=fresh is the untouched test town. It runs ONLY as the declared final
# evaluation (fresh_town_capture_plan.md section 5): AMODAL_DIR must be the
# frozen folder, FRESH_DECLARED the date the plan was declared, and the data
# must still match manifest_fresh.json.
# FRESH-TOWN PLAN, declared 2026-12-01 by the user ("you can run it now")
# before any fresh-town image or number. The full plan is in
# pipeline2_provenance.sbatch (FRESH-TOWN PLAN) and new_weekly_plan.txt j.3.
# This job's part is the hidden-part rows, one seed, ControlNet first (the
# reference, as on val):
#   - estimated geometry, the val recipe: RUNS="checkpoints_cn_v4_alift_est_sft
#     checkpoints_comp_v4_parity_grounded_alift_g4_whole_aw2_ab30_est_sft",
#     GEOMETRY=estimated, DEPTH_CROSSFIT depth_ft, SEG_CROSSFIT seg_ft,
#     DEPTH_SCALE 0.965, DEPTH_EDGE 0.02;
#   - ground-truth geometry: RUNS="checkpoints_cn_v4_alift
#     checkpoints_comp_v4_parity_grounded_alift_g4_whole_aw2_ab30_ft".
# Both with SILHOUETTE=1 and AMODAL_DIR carla_data_fresh. SD's own decoder, as
# on val and Town05: this job has no decoder switch.
# Rows: strict hidden PSNR, low-frequency PSNR and VGG on people at least 20%
# hidden, silhouette recall and the hidden limbs found. compare_amodal
# resamples whole camera positions. These rows are reported beside C1; the
# verdict is the per-actor row's.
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

PROJECT_DIR=/scratch/vshonnav/deepcamera
AMODAL_DIR="${AMODAL_DIR:-$PROJECT_DIR/carla_data_amodal}"
OUT=$PROJECT_DIR/amodal_results${OUT_TAG:+/$OUT_TAG}
SPLIT="${SPLIT:-val}"
SILHOUETTE="${SILHOUETTE:-0}"
GEOMETRY="${GEOMETRY:-gt}"
GEOMETRY_CACHE="${GEOMETRY_CACHE:-$PROJECT_DIR/geometry_cache}"
MEASURE_ARGS=()
TAG=""
case "$GEOMETRY" in
    gt)
        for v in DEPTH_CROSSFIT SEG_CROSSFIT DEPTH_SCALE DEPTH_RULER DEPTH_EDGE; do
            [ -z "${!v:-}" ] || { echo "$v is for GEOMETRY=estimated" >&2; exit 1; }
        done ;;
    estimated)
        MEASURE_ARGS+=(--geometry estimated --geometry_cache "$GEOMETRY_CACHE")
        TAG="est"
        if [ -n "${DEPTH_CROSSFIT:-}" ]; then
            [ -d "$DEPTH_CROSSFIT" ] || { echo "MISSING: DEPTH_CROSSFIT=$DEPTH_CROSSFIT" >&2; exit 1; }
            MEASURE_ARGS+=(--depth_crossfit "$DEPTH_CROSSFIT"); TAG="${TAG}_xf"
        fi
        if [ -n "${SEG_CROSSFIT:-}" ]; then        # 2026-11-16: the fine-tuned segmenter
            [ -d "$SEG_CROSSFIT" ] || { echo "MISSING: SEG_CROSSFIT=$SEG_CROSSFIT" >&2; exit 1; }
            MEASURE_ARGS+=(--seg_crossfit "$SEG_CROSSFIT"); TAG="${TAG}_sxf"
        fi
        [ -z "${DEPTH_SCALE:-}" ] || { MEASURE_ARGS+=(--depth_global_scale "$DEPTH_SCALE"); TAG="${TAG}_s$DEPTH_SCALE"; }
        [ -z "${DEPTH_RULER:-}" ] || { MEASURE_ARGS+=(--depth_ruler "$DEPTH_RULER"); TAG="${TAG}_r$DEPTH_RULER"; }
        [ -z "${DEPTH_EDGE:-}" ] || { MEASURE_ARGS+=(--depth_edge_tau "$DEPTH_EDGE"); TAG="${TAG}_e$DEPTH_EDGE"; }
        # 2026-11-13, the LABELS ORACLE: the estimated depth with the simulator's
        # labels and instance ids (what the segmenter's misses cost hidden people)
        case "${EST_LABELS:-estimated}" in
            estimated) ;;
            gt) MEASURE_ARGS+=(--est_labels gt); TAG="${TAG}_lgt" ;;
            *) echo "EST_LABELS must be estimated or gt, got '${EST_LABELS}'" >&2; exit 1 ;;
        esac ;;
    *) echo "GEOMETRY must be gt or estimated, got '$GEOMETRY'" >&2; exit 1 ;;
esac
case "$SILHOUETTE" in
    1) MEASURE_ARGS+=(--silhouette) ;;
    0) ;;
    *) echo "SILHOUETTE must be 0 or 1, got '$SILHOUETTE'" >&2; exit 1 ;;
esac
# REVEAL=1 (2026-11-14, SPRINT 2): reveal edits -- the actors that hide a person in
# the new view removed, the view regenerated, the revealed part scored against the
# occluder-free re-render (ground-truth geometry only). compare_amodal pairs them.
REVEAL="${REVEAL:-0}"
case "$REVEAL" in
    1) [ "$GEOMETRY" = "gt" ] || { echo "REVEAL=1 needs GEOMETRY=gt (occluders are matched by simulator id)" >&2; exit 1; }
       MEASURE_ARGS+=(--reveal) ;;
    0) ;;
    *) echo "REVEAL must be 0 or 1, got '$REVEAL'" >&2; exit 1 ;;
esac
STEM="${SPLIT}${TAG:+_$TAG}"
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
CI_ARGS=()
if [ "$SPLIT" = "fresh" ]; then
    CI_ARGS=(--ci_unit position)   # declared 9 Nov: a missing camera position is an error here
    [ -n "${FRESH_DECLARED:-}" ] || { echo "SPLIT=fresh is the untouched test town: it runs only as the declared final evaluation. Set FRESH_DECLARED=<the date the plan was declared> (fresh_town_capture_plan.md section 5)." >&2; exit 1; }
    for f in freeze_manifest.py manifest_fresh.json; do
        [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- the frozen set's manifest and its checker" >&2; exit 1; }
    done
    echo "== the fresh town against its frozen manifest =="
    python freeze_manifest.py check --data_dir "$AMODAL_DIR" --manifest manifest_fresh.json
    export SCENELIFT_FRESH_DECLARED="$FRESH_DECLARED"
fi
echo "== cross-module contracts =="
python pipeline2_provenance.py check_contracts || {
    echo "Stale code on Sol: copy every file of this commit (the silhouette rows need the 3 Nov amodal_capture.py)." >&2; exit 1; }
echo "== amodal tests (CPU, ~1 min) =="
python test_amodal.py
mkdir -p "$OUT"
echo "split $SPLIT | geometry $GEOMETRY ${TAG:+($TAG) }| silhouette $SILHOUETTE | data $AMODAL_DIR | out $OUT"

EVALS=()
for run in $RUNS; do
    dir=$PROJECT_DIR/$run
    ckpt=$(ls "$dir"/checkpoint_epoch*.pt 2>/dev/null | sort | tail -n 1 || true)
    [ -n "$ckpt" ] || { echo "SKIP $run: no checkpoint_epoch*.pt in $dir" >&2; continue; }
    name=$(basename "$run")
    echo "== $name: $ckpt =="
    if [ "$DO_EVAL" = "1" ]; then
        python pipeline2_provenance.py eval_amodal --checkpoint "$ckpt" \
            --data_dir "$AMODAL_DIR" --split "$SPLIT" --mixed_precision bf16 \
            ${MEASURE_ARGS[@]+"${MEASURE_ARGS[@]}"} \
            --output "$OUT/eval_${STEM}_$name.json"
        EVALS+=("$OUT/eval_${STEM}_$name.json")
    fi
done

if [ "${#EVALS[@]}" -ge 2 ]; then
    echo "== paired comparison (vs ${EVALS[0]}) =="
    # --data_dir (2026-11-09): CIs resample whole camera positions (camera.json)
    python pipeline2_provenance.py compare_amodal "${EVALS[@]}" \
        --output "$OUT/compare_${STEM}.json" --data_dir "$AMODAL_DIR" ${CI_ARGS[@]+"${CI_ARGS[@]}"}
fi
echo "Results in $OUT: $(date)"
