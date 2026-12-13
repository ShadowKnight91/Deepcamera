#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8                     # the coarse renderer is CPU work
#SBATCH --mem=48G
#SBATCH -G a100:1                # the estimators, the segmenter, the completer
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-05:00:00            # four coarse-only passes over val, about 40 min each
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# THE VEHICLE-PROXY CUT UNDER THE RETRAIN'S GEOMETRY (2026-11-12; plan, AMODAL
# TRACK, CUT and TOLERANCE). Config.proxy_carve cuts each vehicle's proxy mesh
# wherever the source photo saw past it. On the capture PC it passed its
# declared reading on ground-truth geometry (people's visible parts +0.47 dB in
# the coarse render) and did nothing on estimated geometry -- but only the base
# depth model could be tried there. This job tries it where the retrain lives:
# the fine-tuned, cross-fitted depth, and the TRAINED completer in place of the
# oracle. Coarse render only: no checkpoint, no diffusion, nothing is trained.
#
# Four passes over val (carla_data_amodal, Town02), silhouette rows on:
#   est_plain / est_cut   estimated geometry (the settings below), cut off / on
#   gt_plain  / gt_cut    ground-truth geometry, cut off / on
# then compare_amodal pairs each cut run with its plain run (cut minus plain).
#   sbatch --export=ALL,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_cut_check.sbatch
# Results: amodal_results/cut_check/{coarse_val_<run>,compare_<est|gt>}.json
#
# Reading, declared 12 Nov before any output (new_weekly_plan.txt, TOLERANCE):
# the cut is taken up again for the estimated pair only if est_cut - est_plain
# shows people's visible parts ("person  observed", per person) gaining
# >= 0.3 dB with the interval above 0, and vehicles' unseen sides ("vehicle
# unseen") losing at most 0.15 dB. Otherwise it stays off there.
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
AMODAL_DIR="${AMODAL_DIR:-$PROJECT_DIR/carla_data_amodal}"
COMPLETER="${AMODAL_COMPLETER:-$PROJECT_DIR/amodal_completer/completer.pt}"
GEOMETRY_CACHE="${GEOMETRY_CACHE:-$PROJECT_DIR/geometry_cache}"
OUT=$PROJECT_DIR/amodal_results/${OUT_TAG:-cut_check}
N="${N:-0}"
case "$N" in ''|*[!0-9]*) echo "N must be a frame count (0 = all of val), got '$N'" >&2; exit 1 ;; esac
EST_ARGS=(--geometry estimated --geometry_cache "$GEOMETRY_CACHE")
if [ -n "${DEPTH_CROSSFIT:-}" ]; then
    [ -d "$DEPTH_CROSSFIT" ] || { echo "DEPTH_CROSSFIT: no folder $DEPTH_CROSSFIT" >&2; exit 1; }
    EST_ARGS+=(--depth_crossfit "$DEPTH_CROSSFIT")
fi
for kv in "DEPTH_SCALE:--depth_global_scale" "DEPTH_RULER:--depth_ruler" "DEPTH_EDGE:--depth_edge_tau"; do
    name=${kv%%:*}; flag=${kv#*:}; val=${!name:-}
    if [ -n "$val" ]; then
        case "$val" in
            *[!0-9.]*|.*|*.) echo "$name must be a number like 0.965, got '$val'" >&2; exit 1 ;;
        esac
        EST_ARGS+=("$flag" "$val")
    fi
done
cd "$PROJECT_DIR"
for f in pipeline2_carla_v2.py pipeline2_controlnet.py pipeline2_compositional.py pipeline2_provenance.py \
         amodal_data.py amodal_capture.py amodal_completer.py test_geometry.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
[ -d "$AMODAL_DIR" ] || { echo "MISSING: $AMODAL_DIR" >&2; exit 1; }
[ -f "$COMPLETER" ] || { echo "MISSING: $COMPLETER -- the trained person completer" >&2; exit 1; }
python pipeline2_provenance.py check_contracts || {
    echo "FATAL: modules on Sol are out of step -- copy every file of this commit." >&2; exit 1; }
echo "== geometry tests (CPU, ~1 min; the cut's own checks are the last block) =="
python test_geometry.py
help=$(python pipeline2_provenance.py coarse_amodal --help)
case "$help" in
    *--proxy_carve*) ;;
    *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no coarse_amodal --proxy_carve" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
echo "estimated geometry: ${EST_ARGS[*]} | completer $COMPLETER | data $AMODAL_DIR | out $OUT"

for run in est_plain est_cut gt_plain gt_cut; do
    args=(--amodal_completer "$COMPLETER" --silhouette)
    case "$run" in est_*) args+=("${EST_ARGS[@]}") ;; esac
    case "$run" in *_cut) args+=(--proxy_carve) ;; esac
    echo "== coarse render, $run, val: $(date) =="
    python pipeline2_provenance.py coarse_amodal --data_dir "$AMODAL_DIR" --split val \
        --n_samples "$N" "${args[@]}" --output "$OUT/coarse_val_$run.json"
done
for geo in est gt; do
    echo "== compare_$geo: ${geo}_cut minus ${geo}_plain =="
    python pipeline2_provenance.py compare_amodal "$OUT/coarse_val_${geo}_plain.json" \
        "$OUT/coarse_val_${geo}_cut.json" --output "$OUT/compare_$geo.json" --data_dir "$AMODAL_DIR"
done
echo "Cut check in $OUT: $(date)"
