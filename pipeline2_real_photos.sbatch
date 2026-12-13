#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8                     # the coarse renderer is CPU work
#SBATCH --mem=48G
#SBATCH -G a100:1
#SBATCH -p public
#SBATCH -q public
#SBATCH -t 0-04:00:00            # 46 photos x 6 views x 4 models: about 2 h
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE
#
# THE REAL-PHOTO BATCH (2026-11-13; new_weekly_plan.txt, Week 4 D).
# Every photograph in real_photos/ through the five declared camera moves and
# the zero move, for each model, from ONE estimated scene per photo:
#   real_results/<TAG>/<photo>/canvas.png, coarse|hole/<move>.png,
#                              <model>/<move>.png, vae.png, vae_x2.png
#   real_results/<TAG>/real_photos.json   the scores, per photo and per model
# The photos are not in git (identifiable people, research use only): copy the
# folder to $PROJECT_DIR/real_photos yourself. real_photos_exclude.txt (in the
# repo) names the files left out: not a photograph, a duplicate, a screen
# capture. Nothing is left out for what it shows.
#
#   sbatch pipeline2_real_photos.sbatch
#   sbatch --export=ALL,LIMIT=3,TAG=smoke pipeline2_real_photos.sbatch        # 3 photos, ~10 min
#   sbatch --export=ALL,MODELS=NONE,TAG=scenes pipeline2_real_photos.sbatch   # scenes only, no refiner
# REAL STEREO (2026-11-19): PAIRS_DIR=<folder> (left/, right/, calib.json; for
# Cityscapes, pipeline2_provenance.py stereo_cityscapes writes one) runs
# real_stereo instead: each left photo moved its pair's baseline right, every
# model scored against the right photo -> real_results/stereo_<TAG>/.
#   sbatch -t 0-08:00:00 --export=ALL,PAIRS_DIR=/scratch/vshonnav/deepcamera/real_stereo/cityscapes_val,TAG=cityscapes_val,CAMERA_HEIGHT=1.18 pipeline2_real_photos.sbatch
# EXTERNALS (2026-11-21, with PAIRS_DIR): "name:folder ..." -- an outside
# model's views of the same pairs (flash3d_carla.py export_pairs), scored beside
# the models and paired with them. Set it in the shell, then --export=ALL:
#   export EXTERNALS="flash3d:flash3d_carla/export_nuscenes_run1 flash3d_re10k:flash3d_carla/export_nuscenes_re10k"
# VC_INPUTS=1 also writes ViewCrafter's inputs per photo (25 frames per move:
# about an hour more of CPU) to viewcrafter_band/inputs_real_<TAG>/<photo>.
#
# MODELS: backend names as in pipeline2_provenance.sbatch. The FIRST one's
# completer builds the scenes; the four below share it.
#   compositional_parity_grounded_alift_g4_whole_aw2_ab30_est_sft controlnet_alift_est_sft
#       THE pair for photos (19 Nov: the frozen recipe on both fine-tuned estimators)
#   compositional_parity_grounded_alift_g4_whole_aw2_ab30_ft controlnet_alift
#       for the record (the simulator's geometry); all four have the completer f452519c34
#
# The photos' scale (pipeline2_provenance.calibrate_photo): people as rulers at
# 1.7 m, else the ground 1.5 m below the camera, else the depth model's scale
# x 0.6; depth edges above 0.02 are not lifted. DEPTH_RULER, CAMERA_HEIGHT,
# DEPTH_FALLBACK and DEPTH_EDGE override them (0 = off). The vehicle proxies
# are cut where the photo saw past them (13 Nov: +1.3 dB toward the photo at
# the zero move); PROXY_CARVE=0 leaves them whole.
#
# Reading, declared 13 Nov before any refined view of a photo existed (plan,
# Week 4 D), the retrained pair, paired over photos:
#   (1) method minus ControlNet on zero and zero_people (the rows with a real
#       target: a camera that does not move should hand the photo back);
#   (2) each model minus vae on zero_people: within 0.5 dB the refiner is at
#       the autoencoder's ceiling; more than 2 dB below, known_blend is tried
#       on val before anything is built;
#   (3) vae_x2 minus vae on zero_people: >= 2 dB with the interval's lower end
#       above 1 dB -> build the actor pass (each actor's region refined at
#       twice the resolution); under 1 dB -> not built.
# kept does not rank the two pairs, and nothing here is a novel-view score.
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
IMAGE_DIR="${IMAGE_DIR:-$PROJECT_DIR/real_photos}"
EXCLUDE_FILE="${EXCLUDE_FILE:-$PROJECT_DIR/real_photos_exclude.txt}"
COMPLETER="${AMODAL_COMPLETER:-$PROJECT_DIR/amodal_completer/completer.pt}"
MODELS="${MODELS:-compositional_parity_grounded_alift_g4_whole_aw2_ab30_est_sft controlnet_alift_est_sft compositional_parity_grounded_alift_g4_whole_aw2_ab30_ft controlnet_alift}"
TAG="${TAG:-set1}"
SEED="${SEED:-0}"
LIMIT="${LIMIT:-0}"
VC_INPUTS="${VC_INPUTS:-0}"
PAIRS_DIR="${PAIRS_DIR:-}"
EXTERNALS="${EXTERNALS:-}"
PROXY_CARVE="${PROXY_CARVE:-1}"
[ -z "$EXTERNALS" ] || [ -n "$PAIRS_DIR" ] || {
    echo "EXTERNALS needs PAIRS_DIR: only real_stereo scores outside views" >&2; exit 1; }
case "$PROXY_CARVE" in 0|1) ;; *) echo "PROXY_CARVE must be 0 or 1, got '$PROXY_CARVE'" >&2; exit 1 ;; esac
case "$SEED" in ''|*[!0-9]*) echo "SEED must be a non-negative integer, got '$SEED'" >&2; exit 1 ;; esac
case "$LIMIT" in ''|*[!0-9]*) echo "LIMIT must be a photo count (0 = all), got '$LIMIT'" >&2; exit 1 ;; esac
case "$TAG" in ''|*[!A-Za-z0-9_.-]*) echo "TAG must be a plain name, got '$TAG'" >&2; exit 1 ;; esac
case "$VC_INPUTS" in 0|1) ;; *) echo "VC_INPUTS must be 0 or 1, got '$VC_INPUTS'" >&2; exit 1 ;; esac
SEED=$((10#$SEED))
OUT=$PROJECT_DIR/real_results/$TAG
[ "$SEED" = "0" ] || OUT=${OUT}_seed$SEED

cd "$PROJECT_DIR"
for f in pipeline2_carla_v2.py pipeline2_controlnet.py pipeline2_compositional.py \
         pipeline2_provenance.py amodal_completer.py; do
    [ -f "$f" ] || { echo "MISSING: $PROJECT_DIR/$f -- copy the code to Sol first" >&2; exit 1; }
done
if [ -n "$PAIRS_DIR" ]; then
    [ -f "$PAIRS_DIR/calib.json" ] || {
        echo "MISSING: $PAIRS_DIR/calib.json -- make the pairs with pipeline2_provenance.py" \
             "stereo_cityscapes, and copy the folder to Sol" >&2; exit 1; }
else
    [ -d "$IMAGE_DIR" ] || {
        echo "MISSING: $IMAGE_DIR -- copy the photos to Sol (they are not in git)" >&2; exit 1; }
    [ -f "$EXCLUDE_FILE" ] || {
        echo "MISSING: $EXCLUDE_FILE -- the list of files left out (in the repo)" >&2; exit 1; }
fi
python pipeline2_provenance.py check_contracts || {
    echo "FATAL: modules on Sol are out of step -- copy every file of this commit." >&2; exit 1; }
help=$(python pipeline2_provenance.py real_photos --help)
case "$help" in
    *--no_proxy_carve*) ;;
    *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no real_photos --no_proxy_carve" >&2; exit 1 ;;
esac
if [ -n "$EXTERNALS" ]; then
    case "$(python pipeline2_provenance.py real_stereo --help)" in
        *--external_dirs*) ;;
        *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no real_stereo --external_dirs" >&2; exit 1 ;;
    esac
fi

ARGS=(--exclude_file "$EXCLUDE_FILE" --seed "$SEED" --mixed_precision bf16)
[ "$LIMIT" = "0" ] || ARGS+=(--limit "$LIMIT")
[ "$VC_INPUTS" = "0" ] || ARGS+=(--inputs_dir "$PROJECT_DIR/viewcrafter_band/inputs_real_$TAG")
[ "$PROXY_CARVE" = "1" ] || ARGS+=(--no_proxy_carve)
for kv in "CAMERA_HEIGHT:--camera_height" "DEPTH_RULER:--depth_ruler" \
          "DEPTH_FALLBACK:--depth_fallback" "DEPTH_EDGE:--depth_edge_tau"; do
    name=${kv%%:*}; flag=${kv#*:}; val=${!name:-}
    if [ -n "$val" ]; then
        case "$val" in
            *[!0-9.]*|.*|*.) echo "$name must be a number like 1.7 (0 = off), got '$val'" >&2; exit 1 ;;
        esac
        ARGS+=("$flag" "$val")
    fi
done

if [ "$MODELS" = "NONE" ]; then
    [ -f "$COMPLETER" ] || { echo "MISSING: $COMPLETER -- the trained person completer" >&2; exit 1; }
    ARGS+=(--amodal_completer "$COMPLETER")
else
    CKPTS=(); NAMES=()
    for backend in $MODELS; do
        case "$backend" in
            compositional)   dir=checkpoints_comp_v4 ;;
            controlnet)      dir=checkpoints_cn_v4 ;;
            compositional_*) dir=checkpoints_comp_v4_${backend#compositional_} ;;
            controlnet_*)    dir=checkpoints_cn_v4_${backend#controlnet_} ;;
            *) echo "MODELS: '$backend' is not a backend name (compositional[_<suffix>] or" \
                    "controlnet[_<tag>])" >&2; exit 1 ;;
        esac
        # The newest checkpoint, as pipeline2_provenance.sbatch evaluates by default.
        ckpt=$(python pipeline2_controlnet.py verify_checkpoints \
            --output_dir "$PROJECT_DIR/$dir" --print_newest_only) || {
            echo "MISSING: no loadable checkpoint in $PROJECT_DIR/$dir ($backend)" >&2; exit 1; }
        echo "$backend -> $ckpt"
        CKPTS+=("$ckpt"); NAMES+=("$backend")
    done
    ARGS+=(--checkpoints "${CKPTS[@]}" --names "${NAMES[@]}")
fi

if [ -n "$PAIRS_DIR" ]; then
    OUT=$PROJECT_DIR/real_results/stereo_$TAG
    [ "$SEED" = "0" ] || OUT=${OUT}_seed$SEED
    SARGS=(--seed "$SEED" --mixed_precision bf16)
    [ "$LIMIT" = "0" ] || SARGS+=(--limit "$LIMIT")
    [ -z "${CAMERA_HEIGHT:-}" ] || SARGS+=(--camera_height "$CAMERA_HEIGHT")
    [ -z "${DEPTH_RULER:-}" ] || SARGS+=(--depth_ruler "$DEPTH_RULER")
    [ "$MODELS" = "NONE" ] || SARGS+=(--checkpoints "${CKPTS[@]}" --names "${NAMES[@]}")
    # 2026-11-23: PROV_DECODER=<prov_decoder.py checkpoint> decodes every model's
    # latents with the conditioning image at full resolution. Give it its own TAG.
    if [ -n "${PROV_DECODER:-}" ]; then
        [ -f "$PROV_DECODER" ] || { echo "PROV_DECODER: no file $PROV_DECODER" >&2; exit 1; }
        SARGS+=(--prov_decoder "$PROV_DECODER")
        echo "provenance decoder: $PROV_DECODER"
    fi
    # 2026-11-24, the object levers (compositional refiner only): TTF_STEPS,
    # TTF_LR (test-time token fitting). Own TAG too.
    [ -z "${TTF_STEPS:-}" ] || SARGS+=(--actor_ttf_steps "$TTF_STEPS")
    [ -z "${TTF_LR:-}" ] || SARGS+=(--actor_ttf_lr "$TTF_LR")
    echo "object levers: TTF_STEPS=${TTF_STEPS:-0}"
    # 2026-11-25: DEPTH_DIR=<flash3d_carla.py export_depth folder> lifts each left
    # photo with that depth (UniDepth's) instead of Depth Anything's; DEPTH_AS_IS=1
    # skips the people ruler, camera height and fallback scale. Own TAG too.
    if [ -n "${DEPTH_DIR:-}" ]; then
        [ -f "$DEPTH_DIR/export.json" ] || {
            echo "MISSING: $DEPTH_DIR/export.json -- export the depth first (flash3d_carla.py export_depth)" >&2; exit 1; }
        case "$(python pipeline2_provenance.py real_stereo --help)" in
            *--depth_dir*) ;;
            *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no real_stereo --depth_dir" >&2; exit 1 ;;
        esac
        SARGS+=(--depth_dir "$DEPTH_DIR")
    fi
    case "${DEPTH_AS_IS:-0}" in
        0) ;;
        1) SARGS+=(--depth_as_is) ;;
        *) echo "DEPTH_AS_IS must be 0 or 1, got '$DEPTH_AS_IS'" >&2; exit 1 ;;
    esac
    echo "depth: ${DEPTH_DIR:-Depth Anything} | as is: ${DEPTH_AS_IS:-0}"
    # 2026-11-27: KEEP_SEEN=1 also scores every model with the camera's own pixels
    # put back (<model>+seen), the seen render and seen + inpainting. Own TAG too.
    case "${KEEP_SEEN:-0}" in
        0) ;;
        1) case "$(python pipeline2_provenance.py real_stereo --help)" in
               *--keep_seen*) ;;
               *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no real_stereo --keep_seen" >&2; exit 1 ;;
           esac
           SARGS+=(--keep_seen) ;;
        *) echo "KEEP_SEEN must be 0 or 1, got '$KEEP_SEEN'" >&2; exit 1 ;;
    esac
    echo "keep the camera's pixels: ${KEEP_SEEN:-0}"
    # 2026-11-27: DEPTH_SCALE=<factor> multiplies DEPTH_DIR's depth (fit it on
    # training pairs only); SEEN_BLUR="0.5 1 1.5" (KEEP_SEEN=1) adds blurred
    # seen_inpaint rows, the perception-distortion curve. Own TAG.
    [ -z "${DEPTH_SCALE:-}" ] || SARGS+=(--depth_scale "$DEPTH_SCALE")
    # shellcheck disable=SC2206
    [ -z "${SEEN_BLUR:-}" ] || SARGS+=(--seen_blur $SEEN_BLUR)
    echo "depth scale: ${DEPTH_SCALE:-1} | seen blur: ${SEEN_BLUR:-none}"
    # 2026-12-07: MEAN_OF=K scores the pixel mean of K samples per model view
    # (real_stereo --mean_of; K times the sampling time). Own TAG.
    case "${MEAN_OF:-1}" in
        1) ;;
        ''|*[!0-9]*|0) echo "MEAN_OF must be a positive integer, got '$MEAN_OF'" >&2; exit 1 ;;
        *) case "$(python pipeline2_provenance.py real_stereo --help)" in
               *--mean_of*) ;;
               *) echo "STALE: $PROJECT_DIR/pipeline2_provenance.py has no real_stereo --mean_of" >&2; exit 1 ;;
           esac
           SARGS+=(--mean_of "$MEAN_OF") ;;
    esac
    echo "mean of samples: ${MEAN_OF:-1}"
    if [ -n "$EXTERNALS" ]; then
        EDIRS=(); ENAMES=()
        for kv in $EXTERNALS; do
            en=${kv%%:*}; ed=${kv#*:}
            case "$en" in ''|*[!A-Za-z0-9_.-]*) echo "EXTERNALS: '$kv' is not name:folder" >&2; exit 1 ;; esac
            [ "$ed" != "$kv" ] && [ -n "$ed" ] || { echo "EXTERNALS: '$kv' is not name:folder" >&2; exit 1; }
            [ -f "$ed/export.json" ] || {
                echo "MISSING: $ed/export.json -- export the views first (flash3d_carla.py export_pairs)" >&2; exit 1; }
            EDIRS+=("$ed"); ENAMES+=("$en")
        done
        SARGS+=(--external_dirs "${EDIRS[@]}" --external_names "${ENAMES[@]}")
        echo "external views: ${ENAMES[*]}"
    fi
    n=$(find "$PAIRS_DIR/left" -maxdepth 1 -type f | wc -l)
    echo "stereo pairs: $n in $PAIRS_DIR | models: $MODELS | out: $OUT"
    [ "$n" -gt 0 ] || { echo "MISSING: no left image in $PAIRS_DIR/left" >&2; exit 1; }
    mkdir -p "$OUT"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    python pipeline2_provenance.py real_stereo --pairs_dir "$PAIRS_DIR" --output_dir "$OUT" "${SARGS[@]}"
    echo "Real stereo in $OUT: $(date)"
    exit 0
fi

n=$(find "$IMAGE_DIR" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \
    -o -iname '*.webp' \) | wc -l)
echo "photos: $n files in $IMAGE_DIR (before the exclusions) | models: $MODELS | out: $OUT"
[ "$n" -gt 0 ] || { echo "MISSING: no photo in $IMAGE_DIR" >&2; exit 1; }
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python pipeline2_provenance.py real_photos --image_dir "$IMAGE_DIR" --output_dir "$OUT" "${ARGS[@]}"
echo "Real photos in $OUT: $(date)"
