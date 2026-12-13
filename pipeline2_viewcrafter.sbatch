#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -G a100:1                # ViewCrafter_25: 23.5 GB, ~2 min per sample (50 DDIM steps)
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-08:00:00            # generate: ~3.5 h for 100 samples; export/score: < 1 h
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# VIEWCRAFTER ON OUR COARSE RENDERS (2026-10-27). The first external baseline:
# ViewCrafter's video-diffusion refiner, zero-shot, given the SAME coarse
# renders our refiners get (the camera path from the photo to the target), and
# scored with our metrics on the same 16:9 band of rows and the same samples.
# Three stages, one job each:
#   STAGE=export    deepcamera env, CPU work. pipeline2_provenance.py export_band
#                   -> viewcrafter_band/inputs_<FRONTEND>/ (+ manifest.json)
#   STAGE=generate  ViewCrafter env. viewcrafter_band.py, seed SEED
#                   -> viewcrafter_band/vc_<FRONTEND>_seed<SEED>/<sample>.png
#   STAGE=score     deepcamera env. eval_all on the band for ViewCrafter's images
#                   and for our two models with the same front-end, seed SEED
#                   -> paper_results_v4/test_band_<FRONTEND>[_seed<SEED>]/
#   STAGE=diagnose  deepcamera env, CPU. Where ViewCrafter's seed-SEED images lose:
#                   shift, frame offset, colour cast, redrawn texture (+ a grid)
#                   -> viewcrafter_band/diagnose_<TAG>_seed<SEED>.json / .png
#   STAGE=realphoto deepcamera env. One real photo (IMAGE=, TAG=real_<name>): the
#                   FRONTEND pair's views for the declared moves, and ViewCrafter's
#                   inputs for the same renders (REAL PHOTO PLAN below)
#                   -> viewcrafter_band/inputs_<TAG>/ and viewcrafter_band/<TAG>/
#   STAGE=realfigure deepcamera env, CPU. That photo's grid with ViewCrafter's
#                   seed-SEED views -> viewcrafter_band/<TAG>_seed<SEED>.png / .json
# FRONTEND=alift (default): the person completer, against
#   compositional_parity_grounded_alift and controlnet_alift. FRONTEND=plain:
#   no completer, against compositional_parity_grounded and controlnet.
#
#   sbatch --export=ALL,STAGE=export,FRONTEND=alift pipeline2_viewcrafter.sbatch
#   sbatch --export=ALL,STAGE=generate,FRONTEND=alift,SEED=0 pipeline2_viewcrafter.sbatch
#   sbatch --export=ALL,STAGE=score,FRONTEND=alift,SEED=0 pipeline2_viewcrafter.sbatch
# THE VIEWCRAFTER ENV (2026-10-28), once, on a login node. Conda installs only
# Python and av (PyPI has no av 10.0.0 wheel, and building it needs FFmpeg
# headers Sol lacks); everything else comes from pip, PyTorch3D from its
# official wheel. A conda install of PyTorch3D is what left the first env
# without its Python 3.9 packages (job 66757981).
#   mamba create -n vc39 -c conda-forge python=3.9.16 av=10.0.0 -y
#   source activate vc39 && cd /scratch/vshonnav/ViewCrafter
#   grep -v '^av==' requirements.txt > requirements_noav.txt
#   pip install -r requirements_noav.txt fvcore iopath
#   pip install --no-index --no-cache-dir pytorch3d \
#       -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu117_pyt1131/download.html
# The generate stage checks this env's imports before it touches the GPU.
#
# A pipeline check on val first (looks only; nothing is tuned on it):
#   sbatch --export=ALL,STAGE=export,SPLIT=val,N=3,TAG=check pipeline2_viewcrafter.sbatch
#   sbatch --export=ALL,STAGE=generate,SPLIT=val,TAG=check,SEED=0,LIMIT=3,VIDEO=1 pipeline2_viewcrafter.sbatch
#
# VIEWCRAFTER PLAN (declared 2026-10-27, before any ViewCrafter output exists).
# Town05, N=100 samples drawn with select_seed 2026 (export_band); band rows
# 112-400 of 512 (the centred 16:9 band, x2 to 576x1024); 25 frames along
# CameraMove.interpolate; ViewCrafter_25 at its own defaults (50 DDIM steps,
# CFG 7.5, guidance rescale 0.7, eta 1.0); seeds 0/1/2 for every model, merged,
# seed-aware intervals. Headline rows as in the TEST-TOWN PLAN: per-actor
# psnr_model / percep_model (all, person, heavily occluded), psnr_all,
# percep_disocc. Primary comparison: compositional_parity_grounded_alift -
# viewcrafter (FRONTEND=alift); then controlnet_alift - viewcrafter, and the
# same two with FRONTEND=plain. ViewCrafter is zero-shot (not trained on
# CARLA): say so next to every number. Nothing is tuned on test.
# Added AFTER the results (2026-10-28): STAGE=diagnose, because ViewCrafter
# lost KEPT by 4.6 dB in 100/100 images. It checks the comparison (alignment,
# colour) and changes no number. Seed 0 (job 66875308): the path is
# registered (an identity model scores shift 0), ViewCrafter's own outputs
# sit ~1.5 band px low and lag the yaw; undoing the shift gains 0.3 dB, a
# per-image colour fit at most 1.1 dB. It scores 2.2 dB below copying its
# input on known pixels; our method scores 2.4 dB above it.
#
# REAL PHOTO PLAN (declared 2026-10-28, before any output). One street photo,
# real_photos/auckland_queen_st.jpg (Queen St, Auckland; supplied by the
# author; for research only -- a paper figure needs a licensed image or blurred
# faces). Letterboxed into the 70 deg frame so its 16:9 fills the band.
# Estimated geometry: Depth Anything V2 metric outdoor small + Mask2Former
# Cityscapes, depth scaled to a 1.5 m camera, parsed at 2x. The five moves of
# pipeline2_provenance.real_moves: turn right 10 deg, step right 1 m, orbit
# 15 deg left / 25 deg right around a point straight ahead at the central
# person's distance, rise 1 m + tilt down 8 deg. FRONTEND=alift (method and
# ControlNet, both with the completer), ViewCrafter on the same renders, seed 0.
# Qualitative: a single photo has no target view. The one number is each
# model's PSNR against its own coarse render on the pixels it had (how much of
# its input it kept).
#   sbatch --export=ALL,STAGE=realphoto,TAG=real_queenst,IMAGE=real_photos/auckland_queen_st.jpg pipeline2_viewcrafter.sbatch
#   sbatch --export=ALL,STAGE=generate,TAG=real_queenst,SEED=0 pipeline2_viewcrafter.sbatch
#   sbatch --export=ALL,STAGE=realfigure,TAG=real_queenst,SEED=0 pipeline2_viewcrafter.sbatch
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module load mamba/latest
# sbatch --export=ALL,... copies the submitting shell, conda env included. Leave
# that env first, with nounset off: a compiler package's (de)activate script
# reads unset variables (20 Nov: flash3d's stopped two jobs here under set -u).
set +u
for _ in 1 2 3; do [ "${CONDA_SHLVL:-0}" -gt 0 ] && source deactivate || break; done
set -u

PROJECT_DIR=/scratch/vshonnav/deepcamera
VC_DIR="${VC_DIR:-/scratch/vshonnav/ViewCrafter}"
VC_ENV="${VC_ENV:-vc39}"
DATA_DIR=$PROJECT_DIR/carla_data_v4
COMPLETER=$PROJECT_DIR/amodal_completer/completer.pt
STAGE="${STAGE:-}"
FRONTEND="${FRONTEND:-alift}"
SPLIT="${SPLIT:-test}"
N="${N:-100}"
SEED="${SEED:-0}"
TAG="${TAG:-$FRONTEND}"
LIMIT="${LIMIT:-0}"
VIDEO="${VIDEO:-0}"
case "$FRONTEND" in
    alift) FE_ARGS=(--amodal_completer "$COMPLETER")
           MODELS="checkpoints_comp_v4_parity_grounded_alift:compositional_parity_grounded_alift checkpoints_cn_v4_alift:controlnet_alift" ;;
    plain) FE_ARGS=()
           MODELS="checkpoints_comp_v4_parity_grounded:compositional_parity_grounded checkpoints_cn_v4:controlnet" ;;
    *) echo "FRONTEND must be alift or plain, got '$FRONTEND'" >&2; exit 1 ;;
esac
case "$SEED" in ''|*[!0-9]*) echo "SEED must be a non-negative integer" >&2; exit 1 ;; esac
SEED=$((10#$SEED))
INPUTS=$PROJECT_DIR/viewcrafter_band/inputs_$TAG
VC_OUT=$PROJECT_DIR/viewcrafter_band/vc_${TAG}_seed$SEED
REAL_OUT=$PROJECT_DIR/viewcrafter_band/$TAG          # STAGE=realphoto / realfigure
ROOT=$PROJECT_DIR/paper_results_v4/${SPLIT}_band_$TAG
[ "$SEED" = "0" ] || ROOT=${ROOT}_seed$SEED
cd "$PROJECT_DIR"
for f in pipeline2_provenance.py pipeline2_carla_v2.py pipeline2_controlnet.py \
         pipeline2_compositional.py viewcrafter_band.py amodal_completer.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
echo "stage=$STAGE frontend=$FRONTEND split=$SPLIT seed=$SEED inputs=$INPUTS"

case "$STAGE" in
export)
    source activate deepcamera
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    [ "$FRONTEND" = "plain" ] || [ -f "$COMPLETER" ] || { echo "MISSING: $COMPLETER" >&2; exit 1; }
    python pipeline2_provenance.py check_contracts
    python pipeline2_provenance.py export_band --data_dir "$DATA_DIR" --split "$SPLIT" \
        --n "$N" --select_seed 2026 --output_dir "$INPUTS" ${FE_ARGS[@]+"${FE_ARGS[@]}"}
    ;;
generate)
    # ViewCrafter's torch 1.13 rejects expandable_segments (a torch >= 2.1
    # option) when CUDA starts: job 66764997, at model.to(device).
    unset PYTORCH_CUDA_ALLOC_CONF
    source activate "$VC_ENV"
    [ -f "$INPUTS/manifest.json" ] || { echo "MISSING: $INPUTS/manifest.json -- run STAGE=export first" >&2; exit 1; }
    [ -f "$VC_DIR/checkpoints/model.ckpt" ] || { echo "MISSING: $VC_DIR/checkpoints/model.ckpt" >&2; exit 1; }
    # The env's OWN interpreter, named explicitly, every import ViewCrafter's
    # code needs, and a CUDA start, all checked before the model loads: job
    # 66757981 ran a Python >= 3.11 out of the old env and died on `import
    # cv2`; 66764997 got as far as model.to(device) before CUDA refused to start.
    PY="${CONDA_PREFIX:-}/bin/python"
    [ -x "$PY" ] || { echo "MISSING: $PY -- the $VC_ENV env has no python; build it (header)" >&2; exit 1; }
    (cd "$VC_DIR" && "$PY" -c "import sys, cv2, torch, pytorch3d; from pytorch3d.structures import Pointclouds; import viewcrafter, configs.infer_config; torch.zeros(1, device='cuda'); print('python', sys.version.split()[0], sys.executable, '| torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), '| pytorch3d', pytorch3d.__version__, '| cv2', cv2.__version__)") || {
        echo "FATAL: the $VC_ENV env cannot import ViewCrafter's modules or start CUDA (above)." >&2; exit 1; }
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    VC_ARGS=()
    [ "$LIMIT" = "0" ] || VC_ARGS+=(--limit "$LIMIT")
    [ "$VIDEO" = "0" ] || VC_ARGS+=(--save_video)
    "$PY" "$PROJECT_DIR/viewcrafter_band.py" --viewcrafter_dir "$VC_DIR" --inputs "$INPUTS" \
        --out "$VC_OUT" --seed "$SEED" ${VC_ARGS[@]+"${VC_ARGS[@]}"}
    ;;
score)
    source activate deepcamera
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    [ -f "$INPUTS/manifest.json" ] || { echo "MISSING: $INPUTS/manifest.json" >&2; exit 1; }
    python pipeline2_provenance.py check_contracts
    mkdir -p "$ROOT"
    echo "== viewcrafter (external images, seed $SEED) =="
    python pipeline2_provenance.py eval_all --external_dir "$VC_OUT" --external_name viewcrafter \
        --band_manifest "$INPUTS/manifest.json" --data_dir "$DATA_DIR" --split "$SPLIT" \
        --min_identity_box 28 --seed "$SEED" \
        --out_provenance "$ROOT/viewcrafter/provenance_eval.json" \
        --out_identity "$ROOT/viewcrafter/identity_eval.json"
    for pair in $MODELS; do
        dir=${pair%%:*}; backend=${pair##*:}
        ckpt=$PROJECT_DIR/$dir/checkpoint_epoch0100.pt
        [ -f "$ckpt" ] || { echo "MISSING: $ckpt" >&2; exit 1; }
        echo "== $backend ($ckpt, seed $SEED) =="
        # The same flags as pipeline2_provenance.sbatch's eval_all, so these
        # are the test runs' own images, cut to the band.
        python pipeline2_provenance.py eval_all --checkpoint "$ckpt" \
            --band_manifest "$INPUTS/manifest.json" --data_dir "$DATA_DIR" --split "$SPLIT" \
            --min_identity_box 28 --mixed_precision bf16 --seed "$SEED" \
            --out_provenance "$ROOT/$backend/provenance_eval.json" \
            --out_identity "$ROOT/$backend/identity_eval.json"
    done
    echo "Results in $ROOT"
    ;;
diagnose)
    # Where ViewCrafter's images lose (2026-10-28): spatial shift, frame
    # offset, colour cast, or redrawn texture, on the band's known pixels.
    source activate deepcamera
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    [ -f "$INPUTS/manifest.json" ] || { echo "MISSING: $INPUTS/manifest.json" >&2; exit 1; }
    [ -d "$VC_OUT" ] || { echo "MISSING: $VC_OUT -- run STAGE=generate first" >&2; exit 1; }
    python pipeline2_provenance.py diagnose_external --data_dir "$DATA_DIR" \
        --band_manifest "$INPUTS/manifest.json" --external_dir "$VC_OUT" \
        --output "$PROJECT_DIR/viewcrafter_band/diagnose_${TAG}_seed$SEED.json" \
        --grid "$PROJECT_DIR/viewcrafter_band/diagnose_${TAG}_seed$SEED.png"
    ;;
realphoto)
    # One real photo (2026-10-28): the FRONTEND pair's views for the declared
    # moves and ViewCrafter's inputs for the same renders, from estimated
    # geometry. Then STAGE=generate and STAGE=realfigure with the same TAG.
    source activate deepcamera
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    case "$TAG" in real_*) ;; *)
        echo "a real photo needs TAG=real_<name>, got '$TAG': its inputs must not mix" \
             "with the Town05 band's" >&2; exit 1 ;;
    esac
    [ -n "${IMAGE:-}" ] && [ -f "$IMAGE" ] || {
        echo "MISSING: IMAGE=<photo, relative to $PROJECT_DIR>, got '${IMAGE:-}'" >&2; exit 1; }
    python pipeline2_provenance.py check_contracts
    CKPTS=(); NAMES=()
    for pair in $MODELS; do
        dir=${pair%%:*}; backend=${pair##*:}
        ckpt=$PROJECT_DIR/$dir/checkpoint_epoch0100.pt
        [ -f "$ckpt" ] || { echo "MISSING: $ckpt" >&2; exit 1; }
        CKPTS+=("$ckpt"); NAMES+=("$backend")
    done
    python pipeline2_provenance.py real_photo --image "$IMAGE" --checkpoints "${CKPTS[@]}" \
        --names "${NAMES[@]}" --inputs_dir "$INPUTS" --output_dir "$REAL_OUT" \
        --camera_height "${CAMERA_HEIGHT:-1.5}" --seed "$SEED" --mixed_precision bf16
    ;;
realfigure)
    source activate deepcamera
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    [ -f "$REAL_OUT/real_photo.json" ] || {
        echo "MISSING: $REAL_OUT/real_photo.json -- run STAGE=realphoto first" >&2; exit 1; }
    FIG_ARGS=()
    if [ -d "$VC_OUT" ]; then
        FIG_ARGS=(--external_dir "$VC_OUT")
    else
        echo "no ViewCrafter outputs at $VC_OUT (STAGE=generate) -- our models only" >&2
    fi
    python pipeline2_provenance.py real_photo_figure --inputs_dir "$INPUTS" \
        --output_dir "$REAL_OUT" --output "$PROJECT_DIR/viewcrafter_band/${TAG}_seed$SEED.png" \
        ${FIG_ARGS[@]+"${FIG_ARGS[@]}"}
    ;;
*)
    echo "set STAGE=export, generate, score, diagnose, realphoto or realfigure" >&2; exit 1 ;;
esac
echo "Done: $(date)"
