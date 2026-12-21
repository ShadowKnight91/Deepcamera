#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -G a100:1
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-04:00:00            # ~30-60 min at 64 samples x 6 settings
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# INFERENCE-KNOB SWEEP ON ONE CHECKPOINT (2026-10-11). No training: scores a
# grid of guidance scale x known-region blend on the VAL town (never test --
# choosing settings on the held-out town would bias the reported numbers) and
# prints PSNR, P-LIFT and per-actor P-LIFT per cell. Known-region blending pins
# the pixels the coarse render already reprojected from the photo instead of
# regenerating them; it is the largest inference lever on PSNR. Whatever
# setting is chosen must then be used for EVERY backend in the tables.
#
#   sbatch --export=ALL,CKPT=checkpoints_comp_v4_amodal_data/checkpoint_epoch0090.pt pipeline2_sweep.sbatch
# Optional: GUIDANCE="1.5 2 3" (default), KNOWN_BLENDS="0 1" (default), N=64.
# Works for ControlNet checkpoints too. Output: sweep_<checkpoint>.json next to it.
# ACTOR_GUIDANCES="none 3 4 5 6" (2026-10-19, compositional only): actor-token
# guidance as a third grid axis ('none' = off, keeps the baseline in the grid;
# 4.5 or 4p5). In distribution only for a checkpoint trained with
# actor_dropout_p > 0. Output sweep_<checkpoint>_ag.json. Default empty = the
# 2-D sweep exactly as before. Cells the sampler runs two-branch anyway (e.g.
# a value equal to the guidance, or a no-actor-token ablation checkpoint) are
# scored once, as off, with a warning.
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
DATA_DIR=$PROJECT_DIR/carla_data_v4
CKPT="${CKPT:-}"
GUIDANCE="${GUIDANCE:-1.5 2 3}"
KNOWN_BLENDS="${KNOWN_BLENDS:-0 1}"
N="${N:-64}"
ACTOR_GUIDANCES="${ACTOR_GUIDANCES:-}"
[ -n "$CKPT" ] || { echo "set CKPT=<checkpoint, absolute or relative to $PROJECT_DIR>" >&2; exit 1; }
cd "$PROJECT_DIR"
case "$CKPT" in /*) ;; *) CKPT="$PROJECT_DIR/$CKPT" ;; esac
[ -f "$CKPT" ] || { echo "MISSING: $CKPT" >&2; exit 1; }
for f in pipeline2_provenance.py pipeline2_compositional.py pipeline2_controlnet.py pipeline2_carla_v2.py amodal_data.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
python pipeline2_provenance.py check_contracts

OUT="$(dirname "$CKPT")/sweep_$(basename "$CKPT" .pt).json"
read -r -a G <<< "$GUIDANCE"
read -r -a K <<< "$KNOWN_BLENDS"
AG_ARGS=()
if [ -n "$ACTOR_GUIDANCES" ]; then
    read -r -a AGV <<< "$ACTOR_GUIDANCES"
    AG_ARGS=(--actor_guidances "${AGV[@]}")
    OUT="$(dirname "$CKPT")/sweep_$(basename "$CKPT" .pt)_ag.json"   # keeps the 2-D sweep
fi
echo "== sweep: $CKPT | guidance ${G[*]} | known_blend ${K[*]} | actor_guidance ${ACTOR_GUIDANCES:-off} | n=$N (val) =="
python pipeline2_provenance.py sweep \
    --checkpoint "$CKPT" --data_dir "$DATA_DIR" --split val \
    --n_samples "$N" --guidance "${G[@]}" --known_blends "${K[@]}" \
    ${AG_ARGS[@]+"${AG_ARGS[@]}"} \
    --mixed_precision bf16 --output "$OUT"
echo "Results: $OUT ($(date))"
