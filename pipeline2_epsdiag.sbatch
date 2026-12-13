#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -G a100:1
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-02:00:00            # ~15-30 min at 200 frames x 3 checkpoints
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# NOISE-PREDICTION ERROR BY TIMESTEP (2026-10-15). No training. Loads every
# checkpoint at once and, on the same VAL frames with the same noise, measures
# each one's teacher-forced error at t = 10 ... 900, unweighted, split into
# all / known / hole / actor cells, conditional and guided, paired against the
# FIRST checkpoint. Question: does min-SNR-gamma 5 (method, not ControlNet)
# leave the method's final denoising steps under-trained? Its signature is a
# method penalty at t <= 100 that vanishes by t >= 300.
#
#   sbatch pipeline2_epsdiag.sbatch
# Default CKPTS: ControlNet first (the reference), then cap and the small method,
# all epoch 100 (what provenance 65574876 scored). Override with
#   --export=ALL,CKPTS="a.pt b.pt",N=200
# Output: eps_by_t.json in the project dir (or OUT=...).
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
CKPTS="${CKPTS:-checkpoints_cn_v4/checkpoint_epoch0100.pt checkpoints_comp_v4_cap/checkpoint_epoch0100.pt checkpoints_comp_v4/checkpoint_epoch0100.pt}"
N="${N:-200}"
OUT="${OUT:-$PROJECT_DIR/eps_by_t.json}"
cd "$PROJECT_DIR"
for f in pipeline2_provenance.py pipeline2_compositional.py pipeline2_controlnet.py pipeline2_carla_v2.py amodal_data.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
read -r -a CK <<< "$CKPTS"
for i in "${!CK[@]}"; do
    case "${CK[$i]}" in /*) ;; *) CK[$i]="$PROJECT_DIR/${CK[$i]}" ;; esac
    [ -f "${CK[$i]}" ] || { echo "MISSING: ${CK[$i]}" >&2; exit 1; }
done
python pipeline2_provenance.py check_contracts

echo "== eps_by_t: ${CK[*]} | n=$N (val) =="
python pipeline2_provenance.py eps_by_t \
    --checkpoints "${CK[@]}" --data_dir "$DATA_DIR" --split val \
    --n_samples "$N" --mixed_precision bf16 --output "$OUT"
echo "Results: $OUT ($(date))"
