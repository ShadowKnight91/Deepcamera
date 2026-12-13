"""
Pipeline 2: Object-Centric 3D Scene Composition for Novel View Synthesis
=========================================================================
Full implementation for multi-object novel view synthesis using:
  - Panoptic segmentation  (Mask2Former)
  - Metric depth           (Depth Anything v2 / ZoeDepth)
  - SMPL body fitting      (4DHumans / simplified proxy)
  - CAD mesh retrieval     (trimesh — procedural or ShapeNet file loading)
  - Scene graph            (spatial relationship reasoning)
  - Differentiable render  (PyTorch3D)
  - Diffusion refinement   (ControlNet on Stable Diffusion)

Mesh handling uses trimesh throughout (replaces open3d).
  pip install trimesh

Training data: CARLA simulator (synthetic urban scenes)
Target: 30-60 degree viewpoint shift (pitch + yaw + height)

v2 changes — focused on crowded, multi-object scenes (many people + cars
in one frame) rather than single-object 2D-to-2D synthesis:
  1. The refinement network now actually sees rendered people/vehicles
     during training. v1's training loop silently dropped every
     foreground object and trained on background-only renders, which
     meant the network never learned to correct people/cars at all —
     it only ever saw them for the first time at inference.
  2. CARLA's instance-segmentation sensor is now collected and used for
     ground-truth instance IDs. v1 fell back to connected-component
     labelling, which fuses adjacent same-class objects (e.g. two people
     standing shoulder to shoulder) into a single blob — the opposite of
     what a crowded-scene pipeline needs. The IDs are stable, opaque
     instance labels used for mask separation and per-instance loss.
  3. The coarse renderer is vectorised (numpy, no CARLA/torch dependency)
     instead of a nested per-triangle-per-pixel Python loop, so cost
     scales with scene content instead of falling over once a scene has
     dozens of instances.
  4. Objects get real per-vertex / per-UV appearance sampled from the
     source photo instead of one flat averaged colour per triangle.
  5. Training adds a per-instance crop loss (on top of the whole-image
     losses) so individual object identity/position is explicitly
     scored, not just overall image similarity.
  6. A z-buffer/hole-mask bug is fixed: v1 marked every pixel "filled"
     (including disoccluded regions) before computing the hole mask, so
     the refinement network never received a real "you need to
     hallucinate this" signal — the single most important signal for a
     genuine viewpoint change.

Usage:
  # Collect CARLA data (now also captures per-instance labels)
  python pipeline2_carla_v2.py collect --carla_host localhost --carla_port 2000 --output_dir ./carla_data

  # Train the refinement model
  python pipeline2_carla_v2.py train --data_dir ./carla_data --output_dir ./checkpoints

  # Run inference on a single image
  python pipeline2_carla_v2.py infer --checkpoint ./checkpoints/best.pth \
      --image input.jpg --delta_pitch 30 --delta_yaw 20 --delta_height 5

NOTE on CARLA sensor semantics: raw_data is BGRA, so depth decoding must
use R=index 2 and B=index 0. Re-collect any dataset gathered before that
fix. Instance-segmentation IDs are correctly decoded from B/G, but stock
CARLA encodes Unreal Engine object IDs there, *not* Python carla.Actor.id
values. Treat them as opaque instance labels: they correctly separate
objects, but cannot be joined to actors.json without a custom CARLA build
or an explicit geometric association step.

Author: Vishnu
"""

# ─────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import gc
import re
import sys
import copy
import json
import math
import zlib
import time
import random
import socket
import hashlib
import logging
import argparse
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import scipy.ndimage as ndimage
from sklearn.linear_model import RANSACRegressor

import trimesh
import trimesh.creation
import trimesh.transformations as tf_trimesh

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


_DEVICE_CACHE: Optional[str] = None


def _resolve_device() -> str:
    """
    Pick the compute device (cached + logged once per process). Note:
    PyTorch ROCm/HIP builds (AMD GPUs) alias the whole `torch.cuda` API, so
    an AMD card PyTorch can actually use still reports here as "cuda" -- no
    separate branch needed. What does NOT work: AMD RDNA4 (e.g. Radeon RX
    9070 XT, gfx1201) on Windows, or without a ROCm >= 6.3 PyTorch build on
    Linux -- there torch.cuda.is_available() is False and we fall back to
    CPU. That's fine for `collect` (IO/CPU bound; CARLA's own renderer uses
    the GPU directly), but unusably slow for `train`/`eval` -- run those on
    a CUDA box or a ROCm Linux setup.
    """
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown GPU"
        log.info(f"Compute device: cuda ({name}, torch {torch.__version__})")
        _DEVICE_CACHE = "cuda"
    else:
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            log.info("Compute device: mps (Apple Silicon)")
            _DEVICE_CACHE = "mps"
        else:
            log.warning("Compute device: CPU -- no usable CUDA/ROCm GPU found. "
                        "`collect` is fine; `train`/`eval` will be far too slow.")
            _DEVICE_CACHE = "cpu"
    return _DEVICE_CACHE

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    # Image resolution
    image_w: int = 512
    image_h: int = 512

    # Camera: assumed intrinsics when unknown
    fov_deg: float = 70.0          # horizontal field of view

    # ── Camera move sampled per sample during CARLA collection ────────────
    # ONE convention for the whole codebase -- see CameraMove:
    #   pitch_down  + = target camera tilts DOWN     yaw_right  + = turns RIGHT
    #   tx, ty, tz  = target camera position in the SOURCE camera frame
    #                 (x right, y DOWN, z forward); a lift of h metres is ty=-h
    # Collections made before 2026-09-23 stored CARLA's own pitch (+ = nose
    # UP, sampled from +5..25) while the renderer drew + as tilt DOWN, so every
    # legacy coarse render was tilted the wrong way by 2x the pitch change.
    # CameraMove.from_camera_json converts those files; do not add a second
    # convention anywhere.
    #
    # Move types (sampling weights in move_type_weights):
    #   inplace -- turn/tilt on the spot + lift. Pure rotation has no parallax,
    #              so it is mostly "extend the frame", not "see behind things".
    #   orbit   -- circle the targeted actor, keeping it in view: the move this
    #              project is actually about (parallax + disocclusion).
    #   lateral -- slide sideways (+ lift): parallax without a big rotation.
    move_type_weights: Dict[str, float] = field(default_factory=lambda: {
        "inplace": 0.25, "orbit": 0.50, "lateral": 0.25})
    pitch_down_min: float = 0.0     # tilt-down range, all move types (deg)
    pitch_down_max: float = 20.0
    yaw_min:    float = -25.0       # inplace: turn range (deg)
    yaw_max:    float =  25.0
    yaw_abs_min: float = 0.0        # inplace: minimum |turn|. 0 = uniform on
                                    # [yaw_min, yaw_max] (the standard profile);
                                    # > 0 = |turn| in [yaw_abs_min, yaw_max],
                                    # either sign (the large profile)
    height_min: float =  0.5        # inplace: lift range (metres above source)
    height_max: float =  4.0        # (also the LEGACY 5-dim delta normaliser)
    orbit_min_deg:    float = 10.0  # orbit: |angle| around the targeted actor
    orbit_max_deg:    float = 40.0
    orbit_lift_max:   float = 3.0
    orbit_max_pivot_m: float = 25.0  # farther targeted actor -> orbit_fallback instead
    orbit_fallback:   str   = "lateral"   # move type used when no actor is close
                                          # enough to orbit ("inplace" in the large
                                          # profile: a lateral shift is not a turn)
    move_profile:     str   = "standard"  # set by apply_move_profile; recorded
                                          # in every camera.json
                                     # (a 40 deg orbit about an actor 50 m away moves the
                                     # camera ~34 m, and the actor is a speck)
    lateral_min_m:    float = 1.0   # lateral: |sideways shift|
    lateral_max_m:    float = 4.0
    lateral_lift_max: float = 2.0
    move_yaw_jitter_deg: float = 5.0   # orbit/lateral: extra heading jitter
    move_scale_m:     float = 8.0   # translation normaliser in the 7-dim delta
    # LEGACY collector range, CARLA convention (+ = nose UP). Only documents
    # what pre-2026-09-23 camera.json files contain; nothing samples it now.
    pitch_min:  float =  5.0
    pitch_max:  float = 25.0

    # Coarse renderer (see CoarseRenderer.render).
    #   splat_radius: each projected background point is written over a disc of
    #     this pixel radius, not a single pixel. A 1-px forward splat of a
    #     reprojected point cloud leaves most of the target frame empty -- this
    #     is what made v1 coarse renders ~90% holes. 0 recovers the old
    #     single-pixel behaviour.
    #   sky_fill_min_px: sky is not warped (this dataset's large pitch-up
    #     deltas reveal sky the source never photographed). Holes above the
    #     rendered skyline are filled with the median of the source's sky
    #     pixels; below this count, fall back to a fixed sky colour.
    #   lift_actor_points: also lift each actor's OWN observed pixels into
    #     the point cloud (tagged with its instance id), so visible surfaces
    #     reproject exactly; the billboard/mesh proxy then only fills what the
    #     source never saw. Proxies are depth-tested proxy_depth_bias_m
    #     further away so the observed points win wherever both exist.
    #   splat_depth_tol: within a splat disc, contributions within this
    #     RELATIVE depth of the nearest one count as the same surface, and among
    #     those the point projecting closest to the pixel wins. (Plain
    #     nearest-depth-wins shifts every slanted surface up to splat_radius px
    #     toward the camera.) 0.10 keeps real occlusion edges -- a person at
    #     9 m in front of a wall at 25 m is far outside it.
    splat_radius:    int = 2
    splat_depth_tol: float = 0.10
    sky_fill_min_px: int = 200
    lift_actor_points:  bool  = True
    proxy_depth_bias_m: float = 0.5

    # NPC population spawned into the CARLA world before collection, so
    # scenes are actually crowded instead of relying on traffic already
    # present. Tuned against ~155 spawn points on a typical CARLA town —
    # scale up/down with --num_npc_vehicles/--num_npc_walkers if your map
    # is bigger/smaller. v3 collection: modestly above the v2 counts
    # (v2 audited at only ~0.6% person/vehicle pixel coverage -- 0.9
    # people, 1.9 vehicles/frame -- so the object-centric losses had
    # almost no foreground). Two hard limits: (1) walkers + vehicles must
    # stay under CARLA's Detour crowd cap (MAX_AGENTS = 500 in stock
    # builds) or overflow logs "agent not added to the crowd"; (2) on
    # Windows, ~450 agents + 8 camera sensors exhausted the server around
    # sample ~400. 120 + 250 = 370 stays clear of both.
    num_npc_vehicles: int = 120
    num_npc_walkers:  int = 250

    # Source-camera spawn points are chosen from the k nearest to a
    # randomly targeted currently-alive NPC actor, so cameras land where
    # the crowd actually is instead of uniformly across the whole map
    # (spawning NPCs alone wasn't enough — a large town spreads a few
    # hundred actors thin enough that random cameras rarely see any).
    # NOTE: a fixed-radius "any actor within R metres" filter was tried
    # first and measured as statistically a no-op — with 350+ actors
    # across a compact town, nearly every spawn point already had *some*
    # actor within any reasonable radius, so it didn't narrow the choice
    # at all. Targeting one specific actor's nearest points can't
    # saturate like that regardless of actor density.
    # v3: tightened 5 -> 3 so source cameras land closer to a crowd centre.
    camera_actor_bias_k: int = 3

    # Minimum person+vehicle pixel count the SOURCE view must have for a
    # sample to be kept (see collect_sample). Yaw-aiming at a target
    # actor's XY location doesn't check line-of-sight, so it can aim
    # straight at something a building/parked car/etc. is blocking —
    # measured via a real trial where crowd density stayed statistically
    # flat vs. the fully unaimed baseline despite aiming succeeding on
    # every sample. v3: raised 100 -> 1200 px (~0.5% of a 512x512 frame).
    # 3000 was tried first but rejected so many placements that the run did
    # ~10x the world-ticks per saved sample, which is what pushed the
    # Windows server over the edge mid-collection. 1200 still lifts the
    # floor 12x without the retry storm.
    min_source_fg_pixels: int = 1200
    # NOTE: until 2026-09-23 this counted CARLA tags 4|10, which in CARLA
    # >= 0.9.14 are WALLS and TERRAIN, not pedestrians and vehicles (see
    # CARLA_TAG_TO_SIMPLE). Every "crowd density" number and every
    # fg-rejection decision before that date measured walls/terrain.

    # Target-view sanity checks for orbit/lateral moves (collect_sample): such
    # a move can put the camera inside a wall or a parked car, or lose the
    # targeted actor. Reject instead of keeping a garbage pair.
    min_target_fg_pixels: int   = 400
    near_depth_m:         float = 0.75
    max_target_near_frac: float = 0.02
    # 2026-09-26, GT-depth warp test over all 15,095 carla_data_v4 samples:
    # 161 failed, most with a camera pressed against something -- the SOURCE
    # inside a bus or a tree canopy (the source view was never checked), or
    # the target ~1 m from a hanging sign (closer than 2 m, not 0.75 m).
    # Another ~0.6% passed only on a sliver of overlap: the source camera
    # sat on a van roof or against a bus window. Both views now get both
    # rules (camera_blocked); the 0.75 m rule keeps its old field name.
    # 25% within 2 m keeps views with a lamp post, branch or car bonnet in
    # the foreground (99% of passing targets are under 9%) and rejects
    # "mostly a surface a metre away".
    near2_depth_m:        float = 2.0
    max_near2_frac:       float = 0.25
    # CARLA runs in SYNCHRONOUS mode during collection so all 8 cameras
    # capture the same simulation frame. Before 2026-09-23 nothing set world
    # synchronous mode (only the Traffic Manager), so source, target, RGB and
    # depth could come from different ticks while cars moved. Every image's
    # frame id is now checked.
    sync_delta_seconds:   float = 0.05

    # Scene-level splits for town-prefixed datasets (<Town>_<id> dirs). A
    # legacy dataset (plain <id> dirs, one town) falls back to the old "first
    # val_split of the directory list" split, which shares every camera
    # location with training -- fine for debugging, NOT for claims.
    train_towns: Tuple[str, ...] = ("Town01", "Town03", "Town04", "Town10HD")
    val_towns:   Tuple[str, ...] = ("Town02",)
    test_towns:  Tuple[str, ...] = ("Town05",)
    # The fresh test town (fresh_town_capture_plan.md; frozen 2026-11-12 as
    # manifest_fresh.json): split "fresh". Scored once, after its plan is
    # declared (pipeline2_provenance.require_fresh_declared). Naming it here
    # also keeps its frames out of TRAIN: a town in no list is added there.
    fresh_towns: Tuple[str, ...] = ("Town15",)
    # Town of un-prefixed (pre-2026-09-23) sample dirs when they sit in a
    # town-split dataset: every legacy collection log shows Town10HD_Opt, a
    # TRAIN town, so old samples add training data and never leak into
    # val/test. None = leave them out.
    legacy_town: Optional[str] = "Town10HD"

    # Legacy data: RGB was captured at fov_deg but depth/seg/instance at
    # CARLA's default 90 deg (only the RGB blueprint was given a fov), so the
    # maps did not overlay the image. CARLADataset resamples them onto the RGB
    # grid when camera.json has no "sensor_fov" record. New collections set
    # the fov on all eight cameras and record it.
    legacy_fov_fix:     bool  = True
    legacy_aux_fov_deg: float = 90.0

    # Real-photo estimators (SceneParser; CARLA training uses GT maps). The
    # depth model MUST be metric -- everything downstream back-projects in
    # metres. (Before 2026-09-23 this read Depth-Anything's 0-255 preview
    # image, which is min-max-normalised INVERSE depth, as metres.)
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    seg_model_id:   str = "facebook/mask2former-swin-small-cityscapes-panoptic"
    # Real-photo parsing fails loudly if a model can't load; True swaps in
    # placeholder depth/segmentation (smoke tests only).
    allow_dummy_parsers: bool = False
    # Real photos only (CARLA samples use GT depth). The metric depth model
    # gets the SHAPE right but its SCALE follows the camera height it
    # assumes, not the photo's: on 60 held-out CARLA source views
    # (2026-09-27) predicted / true depth was 1.28x median, 0.99-1.91x across
    # images, correlation -0.92 with camera height; AbsRel 0.12 once each
    # image is scaled. Set this to the camera's height above the ground
    # (hand-held photo: ~1.5 m) and SceneParser rescales the predicted depth
    # so the fitted ground plane lies that far below the camera: 1.09x
    # (1.00-1.25) on the same images. A rotation-only move renders the same
    # either way; translations (orbit, lateral) need the right scale.
    # None = the depth model's own scale. CLI: --camera_height.
    real_camera_height_m: Optional[float] = None
    # Two more ways to the photo's scale when its camera height is unknown
    # (2026-10-31, plan Week 2 C; CARLA's source camera sits 2-5 m above the
    # road, and on 200 val views the model's own scale was 1.44x too far,
    # 1.11-1.90x p10-p90). SceneParser.calibrate_depth tries the camera
    # height first, then:
    #   real_depth_ruler_m  people as rulers: per image, the factor that makes
    #       the median standing person the estimators found this tall
    #       (ruler_heights says who qualifies; ~1.7 m, or the value
    #       inspect_geometry --fit_split train fits);
    #   real_depth_global_scale  one factor for every image: predicted depth
    #       is DIVIDED by it -- the model's median bias on this camera, fitted
    #       on the training towns (inspect_geometry --fit_split train).
    # Each falls through to the next when it finds nothing to measure.
    # CLI: --depth_ruler, --depth_global_scale.
    real_depth_ruler_m: Optional[float] = None
    real_depth_global_scale: Optional[float] = None
    # Depth edges (2026-11-01, plan Week 2 C). A predicted depth map is smooth
    # across an occlusion edge, so the pixels there lift to points BETWEEN the
    # two surfaces, and a moved camera smears them across the gap the edge
    # opens (job 3801: at the true scale the depth's shape still cost 2.6 dB of
    # coarse PSNR, and inspect_variants.png shows the streaks). With this set,
    # the pixels whose inverse depth spans more than this many 1/m within a
    # (2 DEPTH_EDGE_RADIUS + 1)^2 window (depth_edges) are not lifted: the
    # renderer leaves a hole there, as at a ground-truth edge, an actor's proxy
    # covers its own, and actors take their depth from the rest of their mask
    # (actor_depth). Predicted depth only; None = off. CLI: --depth_edge_tau.
    real_depth_edge_tau: Optional[float] = None
    # A fine-tuned depth model, cross-fitted by town (2026-11-10, plan Week 2
    # C (d): job 855731 put more than 1 dB in the depth's shape both at the
    # scale of regions and at edges, which no calibration or point filter
    # reaches). A folder finetune_depth.py fills: holdout_<Town>/ per training
    # town (trained on the others) and all/ (trained on every training town).
    # Estimated geometry for a CARLA frame then takes its depth from the model
    # that never saw the frame's town: holdout_<its town>/ for a training
    # town, all/ for any other (crossfit_depth_model). Frames are named by
    # their sample (pipeline2_provenance._estimated_parse); a photo without a
    # town keeps depth_model_id. None = depth_model_id for every frame.
    # CLI: --depth_crossfit.
    depth_crossfit_dir: Optional[str] = None
    # The panoptic segmenter fine-tuned the same way (2026-11-16, SPRINT 4: the
    # labels oracle found the instances to be the lever -- with the simulator's
    # instances the method's lead on people under estimated depth came back,
    # +0.12 [+0.04, +0.20] from a tie). finetune_seg.py fills the same layout:
    # holdout_<Town>/ and all/ (crossfit_seg_model). None = seg_model_id for
    # every frame. CLI: --seg_crossfit.
    seg_crossfit_dir: Optional[str] = None
    # ANOTHER DEPTH MODEL'S MAPS (2026-11-25): a folder flash3d_carla.py
    # export_depth fills, <sample>.npz with "depth" in metres (UniDepth's, from
    # each photo with its true K). Estimated geometry then lifts each frame with
    # that depth instead of depth_model_id's (the segmenter still runs); not
    # with depth_crossfit_dir. geometry_tag records the maps' model, not the
    # folder. None = off. CLI: --depth_dir.
    depth_dir: Optional[str] = None
    # WHERE A TRAINING BATCH'S SOURCE MAPS COME FROM (2026-11-11, plan Week 3 C:
    # the retrain on estimated geometry). "gt": CARLA's depth / labels /
    # instances, as every run before. "estimated": the estimators' maps for the
    # source photo -- the scene eval_all --geometry estimated builds -- read
    # from the estimator cache (geometry_cache_dir, filled beforehand by
    # pipeline2_provenance.py precompute_geometry) and put at the photo's scale
    # by the calibrations above. CARLADataset then hands THOSE out as src_depth
    # / src_seg / src_instance, so a training batch's coarse render and its
    # actor tokens are built from exactly what a real photo would give, with
    # the errors the model meets at test time. The target view stays the
    # simulator's. source_geometry_key is the hash of everything that scene
    # depends on (geometry_tag): it names the coarse and latent caches
    # (coarse_cache_key) and a resume may not change it.
    # CLI (both trainers): --geometry estimated --geometry_cache DIR.
    source_geometry: str = "gt"
    geometry_cache_dir: Optional[str] = None
    source_geometry_key: str = ""

    # Stock CARLA's instance camera emits Unreal Engine object IDs, while
    # actors.json contains Python carla.Actor.id values. They are different
    # namespaces, so metadata must not be joined by ID. Set this only when
    # using a custom CARLA build that deliberately writes carla.Actor.id into
    # the instance-segmentation B/G bytes.
    instance_ids_match_actor_ids: bool = False

    # Trainer._build_coarse_batch caches its (expensive, fully
    # deterministic per sample) coarse render + hole mask to disk instead
    # of recomputing them every epoch. Bump this whenever a change to
    # SceneParser/PersonModule/VehicleModule/BackgroundModule/SceneGraph/
    # CoarseRenderer would change their output — old cache files are
    # keyed by this number, so a bump makes stale ones simply get
    # ignored (and regenerated) instead of silently serving wrong
    # renders from before the change.
    #   v2: disc splat for background points (CoarseRenderer.render).
    #   v3: skyline-aware sky fill replaces the flat cyan placeholder for
    #       holes above the rendered skyline.
    #   v4: height_max 8 -> 4 changes how delta[4] decodes to metres in
    #       _build_coarse_batch, so any reused cache would render the wrong
    #       camera height. (New v3-collection data gets a fresh cache anyway.)
    #   v5: 2026-09-23 geometry fixes -- CARLA >=0.9.14 semantic tags,
    #       legacy pitch sign, legacy depth/seg FOV resample, every non-sky
    #       pixel lifted (actors' own pixels too), person billboards fitted to
    #       their box with a mask alpha, translation moves, and the cache now
    #       also stores the TARGET-view segmentation.
    # v6 (2026-09-25): the renderer's SKY rule changed -- see
    # CoarseRenderer.render. v5 renders labelled every hole above the topmost
    # filled pixel of its column as sky (seg 7, sky-coloured fill); on 40 real
    # carla_data_v4 pairs 49% of that "sky" was road or building in the
    # ground-truth target (57% for turns >= 20 deg), 12-18% of every frame.
    coarse_cache_version: int = 6

    # AMODAL FRONT-END (2026-10-21, amodal_completer.py). A trained person
    # completer, or None (every run before it). With one, each person is lifted
    # as a billboard over their WHOLE body -- the part another object hid in the
    # photo included -- instead of only the pixels the photo shows, so a move
    # that uncovers the hidden part draws it and labels it "person". Completed
    # pixels only ever lie behind something nearer or beyond the frame, so a
    # zero move renders exactly as without it. The tag is the file's hash: it
    # names the cache (coarse_cache_key) and is saved with the run, and
    # apply_saved_frontend makes every evaluation render with the completer
    # its checkpoint was trained on.
    amodal_completer: Optional[str] = None
    amodal_completer_tag: str = ""

    # PROXY CUT (2026-11-12; new_weekly_plan.txt, AMODAL TRACK, PROXY). A
    # vehicle's proxy mesh is a box (a body and a cabin) around the car, larger
    # than the car from every side, and its faces were drawn over whatever
    # stood behind the box's corners: on val over 29% of the hidden-person
    # pixels a completion should fill, and over people the photo showed. With
    # proxy_carve the renderer leaves out every point of the mesh the SOURCE
    # photo saw past -- its source pixel shows something farther, so nothing
    # can be there (CoarseRenderer._carved). The far sides the mesh exists for
    # stay. False = every render before it. It changes coarse renders, so it
    # is in the cache key (renderer_key_suffix), saved with the run, and
    # restored by apply_saved_frontend, like the completer.
    proxy_carve: bool = False

    # Vehicle categories tracked (matching CARLA actor blueprints)
    vehicle_categories: List[str] = field(default_factory=lambda: [
        "sedan", "suv", "truck", "bus", "motorcycle", "bicycle"
    ])

    # Known vehicle dimensions (height, width, length) in metres
    vehicle_dims: Dict[str, Tuple[float,float,float]] = field(default_factory=lambda: {
        "sedan":      (1.45, 1.80, 4.50),
        "suv":        (1.70, 1.90, 4.70),
        "truck":      (2.50, 2.55, 7.00),
        "bus":        (3.20, 2.55, 12.0),
        "motorcycle": (1.15, 0.70, 2.20),
        "bicycle":    (1.10, 0.50, 1.80),
    })

    # Average person height
    person_height_m: float = 1.70

    # Scene graph edge thresholds
    occlusion_overlap_thresh:  float = 0.10   # IoU threshold for occlusion edge
    beside_separation_factor:  float = 1.5    # times combined width
    against_plane_thresh_m:    float = 0.50   # metres to wall

    # Mesh alignment optimisation
    align_lr:           float = 0.05
    align_iterations:   int   = 200
    align_candidates:   int   = 5
    silhouette_weight:  float = 0.50
    depth_weight:       float = 0.30
    ground_weight:      float = 0.20

    # Training
    batch_size:     int   = 4
    num_epochs:     int   = 50
    lr:             float = 1e-4
    lr_decay:       float = 0.95
    save_every:     int   = 5
    val_split:      float = 0.10

    # Discriminator stabilisation. A real 50-epoch run showed classic
    # collapse: D_loss 0.32 (epoch 1) -> 0.0000 (epoch 50), val_pixel
    # peaking at epoch 2 and never improving again for the remaining 48
    # epochs, matching visible hallucinated-texture artifacts in the
    # sample grids. All three below attack the same problem from
    # different angles -- D was simply outrunning G:
    d_lr_multiplier:    float = 0.1   # was 0.5x G's lr; D learns far slower now
    d_label_smoothing:  float = 0.9   # "real" target 0.9 not 1.0 (one-sided;
                                       # "fake" target stays exactly 0.0 --
                                       # smoothing both is known to teach D
                                       # the wrong thing about fake data)
    d_update_every:     int   = 2     # step D on 1 batch out of every N,
                                       # G steps every batch regardless

    # Diffusion refinement
    unet_channels:        List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    controlnet_strength:  float = 0.40   # how strongly geometry guides generation
    noise_level:          float = 0.30

    # Loss weights. History: started 1.0 / 0.5 / 0.1 / 0.5. Went pixel-heavy
    # with GAN off (10 / 0.1 / 0 / 3) to check the net could learn structure
    # at all -- it can, but L1-dominant + no GAN converges to a blurry mean.
    # Now: GAN back on (small, to resist instability), perceptual raised, to
    # push the residual toward sharp/plausible instead of averaged.
    lambda_pixel:       float = 10.0
    lambda_perceptual:  float = 0.3
    # Lowered 0.05 -> 0.02: even at 0.05 this became the #2 contributor to
    # G's total loss by epoch 50 of a real run (reconstructed: ~21.6 raw,
    # ~26% of total) because D collapsed to near-zero loss (unbounded BCE
    # blows up against a saturated discriminator) -- see d_lr_multiplier /
    # d_label_smoothing / d_update_every below for the actual fix (stopping
    # D from collapsing in the first place); this is a lower ceiling on the
    # damage if it partially happens anyway.
    lambda_adversarial: float = 0.02
    lambda_instance:    float = 3.0   # per-instance crop loss (crowded scenes)
    fg_pixel_weight:    float = 5.0   # extra pixel-loss weight on person/vehicle boxes
    hole_pixel_weight:  float = 0.3   # pixel-loss weight INSIDE holes -- the target
                                     # is known there, so down-weight rather than
                                     # zero it (was effectively 0)
    lambda_recon:       float = 0.03  # pipeline2_controlnet.py ControlNetTrainer only:
                                     # weight on the direct x0-vs-coarse-latent
                                     # reconstruction term (non-hole regions only),
                                     # on top of the noise-prediction loss. Was 0.5
                                     # (an unvalidated first guess) -- job 62608581's
                                     # logged components showed recon_mse's natural
                                     # scale is ~0.85-1.15 vs noise_mse's ~0.04-0.09,
                                     # so 0.5 gave recon ~5-13x MORE weighted
                                     # influence than the actual diffusion objective.
                                     # It optimized (recon_mse 1.15->0.84 over 40
                                     # epochs) by wrecking noise_mse (0.040->0.093,
                                     # visibly degraded/hazy samples) -- total_loss
                                     # went down while real quality went down with
                                     # it, exactly the failure mode logging both
                                     # components separately was meant to catch.
                                     # 0.03 targets recon's weighted contribution
                                     # being comparable to, not dominant over,
                                     # noise_mse. Recalibrate again from the logged
                                     # numbers if needed, same as lambda_adversarial
                                     # was tuned from 0.05 to 0.02 off real data.
    unet_lora_rank:     int   = 128   # pipeline2_controlnet.py ControlNetTrainer only:
                                     # rank of the LoRA adapter on the SD UNet's attention
                                     # projections (to_q/to_k/to_v/to_out.0). Was 16 --
                                     # bumped 8x after the 350-epoch run (job with
                                     # training_history.json reaching epoch 350) confirmed
                                     # rank-16 LoRA plateaued: 200 epochs of it (150-350),
                                     # val_total_loss dead flat ~0.07-0.08, epoch-350
                                     # samples visually identical to every prior grid --
                                     # same generic "downtown" hallucination -- while
                                     # lora_stats showed the adapter weights themselves
                                     # kept growing the whole time. Weights moving but
                                     # output not = capacity ceiling, not a duration
                                     # problem. 128 is still a guess, but a much larger
                                     # one; paired with unfreezing up_blocks below, since
                                     # attention-only LoRA can't reach the ResNet convs
                                     # where a lot of texture/style actually lives.
    unet_unfrozen_lr:  float = 1e-5   # pipeline2_controlnet.py ControlNetTrainer only:
                                     # LR for the SD UNet up_blocks (decoder) when they're
                                     # unfrozen (see unfreeze_unet_up_blocks). Its own
                                     # param group, an order of magnitude below cfg.lr
                                     # (1e-4) -- the standard discipline for gently
                                     # fine-tuning pretrained diffusion weights without
                                     # catastrophically forgetting the SD prior. Down_blocks
                                     # + mid stay frozen (ControlNet already provides a
                                     # trainable parallel encoder); only the synthesis half
                                     # gets to move, which is what "make the output look
                                     # like CARLA not a stock photo" actually needs.
    cond_dropout_prob:  float = 0.1   # pipeline2_controlnet.py ControlNetTrainer only:
                                     # probability of replacing BOTH the ControlNet
                                     # conditioning image and the camera-delta tokens
                                     # with a fixed "no information" signal for a given
                                     # training sample -- classifier-free-guidance-style
                                     # dropout, the same trick text-to-image diffusion
                                     # models use to train an unconditional branch when
                                     # there's no prompt here to drop instead. Added
                                     # 2026-09-11: probe_delta_sensitivity and the
                                     # ControlNet-residual check both confirmed BOTH
                                     # conditioning paths reach unet() and do influence
                                     # the output, yet the frozen SD1.5 photo prior still
                                     # dominates on harder (larger camera-delta) samples
                                     # -- textbook CFG territory, which exists precisely
                                     # to let inference amplify a weak-but-real
                                     # conditioning signal against a strong unconditional
                                     # prior. Without ever training a real unconditional
                                     # branch there is no valid "prior direction" to guide
                                     # away from at sampling time, so this has to be a
                                     # training-time change, not just an inference one.
    cfg_guidance_scale: float = 3.0   # pipeline2_controlnet.py sample_novel_view only:
                                     # classifier-free-guidance scale used AT INFERENCE/
                                     # sampling, never in the training loss. 1.0 = no
                                     # guidance (the old behavior, exactly, and what's
                                     # still used automatically whenever cond_dropout_prob
                                     # is 0 -- see the guidance_scale call sites). >1
                                     # extrapolates away from the unconditional
                                     # prediction, amplifying the (ControlNet cond, delta)
                                     # signal's actual effect on the output. Standard SD
                                     # guidance scales are 3-9; 3.0 is a first guess, not
                                     # tuned -- guiding against an untrained/undertrained
                                     # unconditional branch produces garbage, not better
                                     # tracking, so this is only meaningful once a run has
                                     # actually trained under cond_dropout_prob > 0.
    ema_decay:         float = 0.9995  # pipeline2_controlnet.py ControlNetTrainer only:
                                     # exponential-moving-average decay for ControlNet +
                                     # DeltaEncoder + UNet LoRA + unfrozen up_blocks
                                     # params, used ONLY for save_sample_images/generation
                                     # (train/validate keep computing loss on the raw,
                                     # currently-optimized weights, so those curves stay
                                     # exactly as meaningful as before). Added alongside
                                     # CFG: conditioning dropout makes a dropped-out step a
                                     # very different training signal than a conditioned
                                     # one, and EMA is the standard, ~free way diffusion
                                     # training damps that step-to-step noise out of the
                                     # weights actually used to sample images. Also a
                                     # plausible fix for job 62954391's one corrupted/
                                     # glitchy sample-grid output -- a raw-weight snapshot
                                     # can land on a noisy step, an EMA snapshot averages
                                     # that away. 0.9995 is diffusers' typical default at
                                     # this scale of run (~1/(1-0.9995)=2000-step window,
                                     # a couple epochs at this dataset's ~1125 steps/epoch).
    cn_lr_decay:       float = 0.995  # pipeline2_controlnet.py ControlNetTrainer ONLY --
                                     # deliberately NOT the shared `lr_decay` above, which
                                     # pipeline2_carla_v2's own GAN trainer still uses for
                                     # opt_g/opt_d (this project has already been bitten
                                     # once by two workstreams sharing a hyperparameter --
                                     # see unet_lora_rank moving into the compositional
                                     # backend's SLConfig).
                                     #
                                     # THE BUG THIS FIXES. ControlNetTrainer applied
                                     # ExponentialLR(gamma=lr_decay=0.95) once per epoch,
                                     # which is fine for the ~50-epoch runs that default was
                                     # chosen for and catastrophic past ~150. Measured
                                     # against the runs actually performed:
                                     #   epoch 100 -> lr 5.9e-7    epoch 200 -> lr 3.5e-9
                                     #   epoch 450 -> lr 9.5e-15   epoch 900 -> lr 8.9e-25
                                     # So the "capacity ceiling" of rank-16 LoRA, the
                                     # "convergence" at epoch 900, and job 63033664's
                                     # frozen output (individual val samples moved <0.1 dB
                                     # of PSNR across 213 epochs) all have a much simpler
                                     # available explanation than any of the model-side
                                     # stories that were built on top of them: the
                                     # optimizer had effectively stopped moving. Loss went
                                     # flat because learning stopped, not because learning
                                     # finished.
                                     # 0.995 over 900 epochs decays to ~1.1% before the
                                     # floor below clamps it -- an actual schedule across
                                     # the run's real length rather than a collapse in its
                                     # first 10%.
    cn_lr_min_frac:    float = 0.1    # pipeline2_controlnet.py ControlNetTrainer only:
                                     # hard floor on the LR schedule, as a fraction of the
                                     # base LR. 0.1 of a 1.5e-4 base = 1.5e-5, a normal
                                     # diffusion fine-tuning LR -- chosen so that a run
                                     # RESUMING at a high absolute epoch index (901+, where
                                     # 0.995^e has long since bottomed out) still trains at
                                     # a real rate instead of inheriting a dead schedule
                                     # from epochs that were themselves wasted. The
                                     # scheduler is also switched from ExponentialLR to a
                                     # CLOSED-FORM LambdaLR for this: ExponentialLR's step()
                                     # multiplies the CURRENT group lr by gamma, so its
                                     # behaviour across a resume depends on whether
                                     # opt.load_state_dict happened to succeed that run --
                                     # which in this project it often did NOT (the
                                     # "Optimizer state didn't match" warning). A schedule
                                     # whose value depends on which warnings fired is not a
                                     # schedule. base_lr * f(epoch) is reproducible.
    known_blend:       float = 0.0    # pipeline2_controlnet.py sample_novel_view only:
                                     # strength (0-1) of RePaint-style known-region
                                     # compositing at SAMPLING time -- at every denoising
                                     # step, the non-hole regions are replaced by the
                                     # coarse render's own latents re-noised to that step,
                                     # so only holes are freely generated. 0 = off (the
                                     # behavior of every run so far). Motivated by job
                                     # 63033664's measurement: decoded samples sat at
                                     # 13.75 dB PSNR and individual samples moved <0.1 dB
                                     # across 213 epochs -- the output is converged and is
                                     # NOT pixel-aligned with the target even where the
                                     # conditioning already holds the correct reprojected
                                     # pixels. Regenerating those through a diffusion prior
                                     # can only lose fidelity that was already in hand.
                                     # Defaults OFF because it is untested: measure it
                                     # first with `cfg_sweep --known_blends 0 0.6 1.0`,
                                     # which also prints the coarse render's own PSNR as
                                     # the do-nothing baseline, then set this from evidence.
                                     # (This project has been burned by shipping an
                                     # unvalidated guess before -- see lambda_recon=0.5.)
    validate_every:     int   = 1     # pipeline2_controlnet.py ControlNetTrainer only:
                                     # run the full 500-sample validation pass every N
                                     # epochs instead of every epoch. Added 2026-09-12
                                     # for runtime: val_noise_mse has never once driven a
                                     # decision in this project (every call has come from
                                     # the sample grid -- see the module docstring's
                                     # "Why"), so paying ~125 extra forward batches EVERY
                                     # epoch for it is close to pure waste. 1 keeps the
                                     # old behavior exactly; the sbatch runs 5.
    eval_n_samples:     int   = 8     # pipeline2_controlnet.py ControlNetTrainer only:
                                     # how many fixed validation samples save_sample_images
                                     # decodes and SCORES (PSNR/SSIM vs the real target)
                                     # each time it runs. Was effectively 4 (one batch) and
                                     # unscored. 8 is a compromise: enough that the mean
                                     # isn't dominated by one sample, few enough that the
                                     # 30-step sampling loop (doubled again by CFG) stays a
                                     # small slice of an epoch. The SAME samples every time
                                     # (val_loader is shuffle=False, sampling seed fixed),
                                     # so epoch-to-epoch and run-to-run comparisons are
                                     # paired, which is what makes small n tolerable.
    residual_solid_gain: float = 0.15  # RefinementUNet: how much the net may
                                       # correct the coarse OUTSIDE holes (1.0 =
                                       # free rein, as inside holes). Small keeps
                                       # the splat-filled geometry from being
                                       # blurred away.
    instance_min_area:  int   = 64    # px; ignore slivers when building instance crops

    # Optional local ShapeNet-style mesh directory (see VehicleLibrary).
    # None => always use procedural box meshes.
    shapenet_root: Optional[str] = None

    # Device -- see _resolve_device (handles CUDA, AMD/ROCm, MPS, CPU fallback)
    device: str = field(default_factory=_resolve_device)

    @property
    def focal_length(self) -> float:
        """Compute focal length in pixels from FOV and image width."""
        return (self.image_w / 2.0) / math.tan(math.radians(self.fov_deg / 2.0))

    @property
    def cx(self) -> float:
        return self.image_w / 2.0

    @property
    def cy(self) -> float:
        return self.image_h / 2.0

    def coarse_cache_key(self) -> str:
        """What names a cached coarse render (and its VAE latents): the
        renderer version, plus the completer's hash when the amodal front-end
        is on -- "6" for every run before it, "7ac<hash>" with it -- plus
        "g<hash>" when the source maps are the estimators' (source_geometry;
        geometry_key_suffix). Ground-truth geometry keeps the old names."""
        if not self.amodal_completer:
            return (str(self.coarse_cache_version) + self.renderer_key_suffix()
                    + self.geometry_key_suffix())
        if not self.amodal_completer_tag:
            from amodal_completer import file_tag
            self.amodal_completer_tag = file_tag(self.amodal_completer)
        return (f"{AMODAL_LIFT_CACHE_VERSION}ac{self.amodal_completer_tag}"
                + self.renderer_key_suffix() + self.geometry_key_suffix())

    def renderer_key_suffix(self) -> str:
        """"" for the renderer of every run before 2026-11-12; "p<version>"
        with proxy_carve, so a render made with the vehicle proxies cut is
        never served to a run without the cut, or the other way round."""
        return f"p{PROXY_CARVE_VERSION}" if getattr(self, "proxy_carve", False) else ""

    def geometry_key_suffix(self) -> str:
        """"" with ground-truth source maps. With estimated ones, "g" + the hash
        of geometry_tag(self): the estimators, the calibration, the edge filter
        and the cross-fit folds' weights, so a render made under any other
        setting is never served. Recomputed when one of those settings changes
        (the cross-fit folder's records are read once per setting, not once per
        sample)."""
        if getattr(self, "source_geometry", "gt") != "estimated":
            return ""
        state = (self.depth_model_id, self.seg_model_id, float(self.fov_deg),
                 self.real_camera_height_m, self.real_depth_ruler_m,
                 self.real_depth_global_scale, self.real_depth_edge_tau,
                 self.depth_crossfit_dir, getattr(self, "seg_crossfit_dir", None),
                 getattr(self, "depth_dir", None))
        memo = self.__dict__.get("_geometry_key_memo")
        if memo is None or memo[0] != state:
            memo = (state, geometry_hash(geometry_tag(self)))
            self._geometry_key_memo = memo
            self.source_geometry_key = memo[1]
        return "g" + memo[1]


# The coarse-cache version of renders made WITH a person completer (v6's
# renderer + completed billboards). Without one, Config.coarse_cache_version.
AMODAL_LIFT_CACHE_VERSION = 7

# Config.proxy_carve (CoarseRenderer._carved): when a point of a vehicle's
# proxy mesh is cut, by what the source photo shows at the point's pixel.
#   the vehicle itself   cut when the photo's depth is farther than the point
#                        by more than max(PROXY_CARVE_ABS_M, PROXY_CARVE_REL *
#                        depth): the point floats in front of the car's own
#                        visible surface. Wide, so a box face lying just
#                        outside the real bodywork stays.
#   anything else        cut unless the photo's surface is NEARER than the
#                        point by more than max(PROXY_CARVE_OTHER_ABS_M,
#                        PROXY_CARVE_OTHER_REL * depth): the photo shows the
#                        road, a person or the sky at or beyond the point, so
#                        the car is not there. Only a point clearly behind
#                        what the photo shows is unseen, and kept.
# With PREDICTED depth (parsed["depth_predicted"]) neither rule's margin holds:
# the photo's depth is itself off by a tenth or more, so "at or beyond the
# point" is not something it can say. There a point is cut only when the
# photo's depth is farther than it by more than max(PROXY_CARVE_ABS_M,
# PROXY_CARVE_PRED_REL * depth), whatever the pixel shows (2026-11-12, after the
# first estimated-geometry check: the tight rule cost vehicles' unseen sides
# 0.16 dB there). 0.15 is about the base depth model's relative error once its
# scale is fixed (0.14), and twice the fine-tuned model's (0.07).
# The version names the rule in the cache key (Config.renderer_key_suffix).
PROXY_CARVE_VERSION = 1
PROXY_CARVE_ABS_M, PROXY_CARVE_REL = 0.3, 0.05
PROXY_CARVE_OTHER_ABS_M, PROXY_CARVE_OTHER_REL = 0.1, 0.02
PROXY_CARVE_PRED_REL = 0.15


def locate_completer(path: str, tag: str = "") -> str:
    """A checkpoint names its completer by the absolute path it was trained
    with (Sol's /scratch/...). Elsewhere -- this PC, after copying checkpoints
    over -- the same file may sit in another folder: $SCENELIFT_COMPLETER (a
    file), or <repo>/checkpoints/amodal_completer/<its name>. A copy is used
    only when its hash is the checkpoint's; otherwise `path` comes back
    unchanged, and the caller says it is missing."""
    if Path(path).is_file():
        return path
    here = Path(__file__).resolve().parent
    cands = [os.environ.get("SCENELIFT_COMPLETER", ""),
             str(here / "checkpoints" / "amodal_completer" / Path(path).name)]
    for c in cands:
        if c and Path(c).is_file():
            from amodal_completer import file_tag
            if not tag or file_tag(c) == tag:
                log.info(f"Completer {path} not here; using the identical copy {c} (hash {tag or '-'})")
                return c
    return path


def apply_saved_frontend(cfg: Config, saved: Optional[dict], source: str = "checkpoint") -> None:
    """Make `cfg` render the way a checkpoint was trained: its saved Config
    (ck["cfg"] / ck["config"]) names the person completer, or none. The file
    must still be there with the same hash -- a completer retrained under the
    same name would draw different people from the ones the run learned on.
    One cfg serves one front-end: loading a second checkpoint with a different
    one into the same cfg (eps_by_t, actor_gallery) is refused rather than
    letting the last load decide how the first is rendered."""
    saved = saved or {}
    path, tag = saved.get("amodal_completer"), saved.get("amodal_completer_tag") or ""
    if path:
        path = locate_completer(path, tag)
    want = (path, tag) if path else (None, "")
    have = getattr(cfg, "_frontend_from", None)
    if have is not None and have[1] != want:
        raise SystemExit(f"{source} was trained with amodal completer {want[0] or 'none'} "
                         f"(hash {want[1] or '-'}), but {have[0]} in this same process "
                         f"with {have[1][0] or 'none'}: evaluate them in separate runs.")
    if path:
        if not Path(path).is_file():
            raise SystemExit(f"{source} was trained with the amodal completer {path}, "
                             f"which is not there. Restore it (hash {tag}).")
        from amodal_completer import file_tag
        now = file_tag(path)
        if tag and now != tag:
            raise SystemExit(f"{source} was trained with amodal completer {path} at hash "
                             f"{tag}; the file now has hash {now}. Restore the original, "
                             f"or retrain the run on the new completer.")
        tag = tag or now
    cfg.amodal_completer, cfg.amodal_completer_tag = (path, tag) if path else (None, "")
    cfg._frontend_from = (source, want)
    if path:
        log.info(f"Front-end: amodal person completer {path} (hash {tag}) -- from {source}")
    # The renderer's proxy cut (2026-11-12) is part of the front-end too: a run
    # trained on renders with the vehicle proxies cut is evaluated on such
    # renders, and one from before on the old ones. One cfg, one setting.
    carve = bool(saved.get("proxy_carve", False))
    had = getattr(cfg, "_carve_from", None)
    if had is not None and had[1] != carve:
        raise SystemExit(f"{source} was trained {'with' if carve else 'without'} the vehicle-proxy "
                         f"cut (proxy_carve), but {had[0]} in this same process "
                         f"{'with' if had[1] else 'without'} it: evaluate them in separate runs.")
    cfg.proxy_carve, cfg._carve_from = carve, (source, carve)
    if carve:
        log.info(f"Front-end: vehicle proxies cut where the photo saw past them -- from {source}")
    # Which geometry the checkpoint was TRAINED on (2026-11-11), for the result
    # headers only: "" = ground truth, as every checkpoint before. It does not
    # set how this process lifts a photo -- an evaluation chooses that itself
    # (eval_all --geometry), so a run trained on the estimators' maps is scored
    # on ground truth too, and the other way round.
    trained = ""
    if saved.get("source_geometry") == "estimated":
        trained = saved.get("source_geometry_key") or "unrecorded"
        log.info(f"Trained on ESTIMATED geometry (key {trained}) -- from {source}")
    cfg._trained_geometry = trained


def enable_amodal_completer(cfg: Config, path: Optional[str]) -> None:
    """--amodal_completer for a TRAINING run (both backends): check the file
    loads as a completer and record its absolute path and hash in `cfg`, which
    the checkpoint saves. Before the trainer is built -- the coarse and latent
    caches are keyed by it (coarse_cache_key). None = the front-end off."""
    if not path:
        log.info("Amodal front-end: off (people lifted from their visible pixels)")
        return
    from amodal_completer import AmodalCompleter
    path = str(Path(path).absolute())
    if not Path(path).is_file():
        raise SystemExit(f"--amodal_completer {path}: no such file "
                         f"(train one with amodal_completer.py train)")
    comp = AmodalCompleter(path, device=torch.device("cpu"))   # format + geometry check
    cfg.amodal_completer, cfg.amodal_completer_tag = path, comp.tag
    log.info(f"Amodal front-end: ON | completer {path} (hash {comp.tag}, val "
             f"{json.dumps(comp.val) if comp.val else 'unrecorded'}) | coarse cache "
             f"key v{cfg.coarse_cache_key()}")


def add_renderer_args(p) -> None:
    """--proxy_carve for a TRAINING run (both trainers) and the coarse-only
    evaluations. A checkpoint evaluation takes it from the checkpoint."""
    p.add_argument("--proxy_carve", action="store_true",
                   help="Cut each vehicle's proxy mesh wherever the source photo saw past "
                        "it (Config.proxy_carve; new_weekly_plan.txt PROXY). Changes the "
                        "coarse renders: its own cache key, saved with the run")


def enable_proxy_carve(cfg: Config, on: bool) -> None:
    """--proxy_carve for a training run: set before the completer and the
    geometry are enabled (their log lines print the cache key) and before the
    trainer is built (the coarse and latent caches are keyed by it)."""
    cfg.proxy_carve = bool(on)
    if on:
        log.info(f"Vehicle proxies: CUT where the source photo saw past them "
                 f"(rule v{PROXY_CARVE_VERSION}: in front of the car's own surface by "
                 f"more than max({PROXY_CARVE_ABS_M} m, {PROXY_CARVE_REL:.0%}), or not "
                 f"behind anything else by more than max({PROXY_CARVE_OTHER_ABS_M} m, "
                 f"{PROXY_CARVE_OTHER_REL:.0%}))")


def check_resume_frontend(cfg: Config, saved: Optional[dict], path: str) -> None:
    """The amodal front-end changes every coarse render: a resume may not add,
    drop or swap the completer. `saved` is the checkpoint's Config dict."""
    saved = saved or {}
    was_c = saved.get("amodal_completer_tag") or ""
    now_c = getattr(cfg, "amodal_completer_tag", "") or ""
    if was_c != now_c:
        raise SystemExit(f"{path} was trained with amodal completer "
                         f"{saved.get('amodal_completer') or 'none'} (hash "
                         f"{was_c or '-'}), this run has "
                         f"{getattr(cfg, 'amodal_completer', None) or 'none'} (hash "
                         f"{now_c or '-'}): resume with the same --amodal_completer, or "
                         f"start a fresh run.")
    # So does the renderer's proxy cut (2026-11-12). Checkpoints from before
    # the field were trained without it.
    was_p, now_p = bool(saved.get("proxy_carve", False)), bool(getattr(cfg, "proxy_carve", False))
    if was_p != now_p:
        raise SystemExit(f"{path} was trained {'with' if was_p else 'without'} the vehicle-proxy "
                         f"cut, this run is {'with' if now_p else 'without'} it: resume "
                         f"{'with' if was_p else 'without'} --proxy_carve, or start a fresh run.")
    # So does the source geometry (2026-11-11): a run trained on the estimators'
    # maps may not continue on CARLA's, or on another depth model or
    # calibration. Checkpoints from before the field are ground truth.
    was_g = ""
    if saved.get("source_geometry") == "estimated":
        was_g = saved.get("source_geometry_key") or "unrecorded"
    now_g = cfg.geometry_key_suffix()[1:]
    if was_g != now_g:
        raise SystemExit(f"{path} was trained on "
                         f"{'estimated geometry ' + was_g if was_g else 'ground-truth geometry'}, "
                         f"this run is on "
                         f"{'estimated geometry ' + now_g if now_g else 'ground-truth geometry'}: "
                         f"resume with the same --geometry settings, or start a fresh run.")


CFG = Config()


# ─────────────────────────────────────────────────────────────────────────────
#  MOVE PROFILES (collector)
# ─────────────────────────────────────────────────────────────────────────────
# Named overrides of the collector's move ranges. "standard" is the default
# Config exactly -- the ranges carla_data_v4 was collected with: in-place turns
# up to 25 deg, orbits 10-40 deg (+5 jitter), lateral 1-4 m. Measured on 1,500
# of its samples, NO pair exceeds 44 deg and only 1.6% exceed 40 deg, so a
# model trained on it has never seen the 40-60 deg moves the thesis targets.
#
# "large" is the supplement that fixes that. Collect it INTO THE SAME
# DIRECTORY with a higher --num_samples: resume numbering is by count, so
#   collect --town Town01 --num_samples 3300 --move_profile large
# adds Town01_002500 .. Town01_003299 as large moves and touches nothing
# already collected. Orbits are weighted up because they keep the targeted
# actor in view, which is what makes a 60 deg view about something; a 60 deg
# in-place turn with a 70 deg lens keeps ~15% of the frame and is close to
# unconditional generation. Lateral is off: a sideways slide is not a turn.
MOVE_PROFILES: Dict[str, dict] = {
    "standard": {},
    "large": dict(
        move_type_weights={"inplace": 0.3, "orbit": 0.7, "lateral": 0.0},
        yaw_abs_min=40.0, yaw_min=-60.0, yaw_max=60.0,
        orbit_min_deg=40.0, orbit_max_deg=60.0,
        # A 60 deg orbit about an actor 20 m away already moves the camera
        # 20 m; beyond that the actor is small and the camera likely ends up
        # inside a facade (rejected by the near-depth check anyway).
        orbit_max_pivot_m=20.0,
        orbit_fallback="inplace",
    ),
}


def apply_move_profile(cfg: "Config", name: str) -> "Config":
    """Apply MOVE_PROFILES[name] to cfg in place (and return it)."""
    if name not in MOVE_PROFILES:
        raise ValueError(f"unknown move profile {name!r}; "
                         f"choose from {sorted(MOVE_PROFILES)}")
    for k, v in MOVE_PROFILES[name].items():
        if not hasattr(cfg, k):
            raise AttributeError(f"move profile {name!r} sets unknown Config.{k}")
        setattr(cfg, k, dict(v) if isinstance(v, dict) else v)
    cfg.move_profile = name
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
#  LABELS -- CARLA semantic tags -> this project's 8 simple classes
# ─────────────────────────────────────────────────────────────────────────────
# Simple classes used everywhere downstream (one-hot conditioning, actor
# extraction, background lifting):
#   0 other   1 person   2 vehicle   3 road   4 sidewalk   5 building/structure
#   6 vegetation   7 sky
#
# CARLA >= 0.9.14 tags (Cityscapes-style; verified 2026-09-23 against
# carla.CityObjectLabel in the installed 0.9.16 client):
#   1 Roads  2 Sidewalks  3 Buildings  4 Walls  5 Fences  6 Poles
#   7 TrafficLight  8 TrafficSigns  9 Vegetation  10 Terrain  11 Sky
#   12 Pedestrians  13 Rider  14 Car  15 Truck  16 Bus  17 Train
#   18 Motorcycle  19 Bicycle  20 Static  21 Dynamic  22 Other  23 Water
#   24 RoadLines  25 Ground  26 Bridge  27 RailTrack  28 GuardRail
#
# THE BUG THIS REPLACES. The code used the pre-0.9.14 numbering (4 pedestrian,
# 10 vehicle, 7 road, 8 sidewalk, 2 building) against a 0.9.15/0.9.16 server,
# so "people" were walls, "vehicles" were terrain, "road" was traffic lights,
# and real pedestrians, cars, roads and buildings all fell into "other" --
# which BackgroundModule never lifted. The raw tags on disk are correct, so
# relabelling at load time recovers every existing collection.
CARLA_TAG_TO_SIMPLE: Dict[int, int] = {
    12: 1, 13: 1,                                   # pedestrians, riders
    14: 2, 15: 2, 16: 2, 17: 2, 18: 2, 19: 2,       # car .. bicycle
    1: 3, 24: 3, 25: 3, 27: 3,                      # road, road lines, ground, rail
    2: 4,                                           # sidewalk
    3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5, 20: 5, 26: 5, 28: 5,   # built structure
    9: 6, 10: 6,                                    # vegetation, terrain
    11: 7,                                          # sky
}
CARLA_PERSON_TAGS  = (12, 13)
CARLA_VEHICLE_TAGS = (14, 15, 16, 17, 18, 19)
CARLA_SKY_TAG      = 11
N_SIMPLE_CLASSES   = 8

_CARLA_TAG_LUT = np.zeros(256, dtype=np.int64)
for _tag, _simple in CARLA_TAG_TO_SIMPLE.items():
    _CARLA_TAG_LUT[_tag] = _simple


def carla_tags_to_simple(seg_raw: np.ndarray) -> np.ndarray:
    """Raw CARLA semantic tags (any int dtype) -> simple 0-7 labels (int64)."""
    return _CARLA_TAG_LUT[np.clip(np.asarray(seg_raw).astype(np.int64), 0, 255)]


_TOWN_RE = re.compile(r"^(Town[0-9A-Za-z]+?)(?:_Opt)?_(\d{6})$")


def town_base_name(map_name: str) -> str:
    """'Carla/Maps/Town10HD_Opt' -> 'Town10HD' (layered _Opt maps share the
    same geometry as their base town, so they are one town for splits)."""
    name = str(map_name).replace("\\", "/").split("/")[-1]
    return name[:-4] if name.endswith("_Opt") else name


def unique_tmp_suffix(ext: str) -> str:
    """'.tmp<host>-<pid><ext>' for a write-then-rename into a directory other
    jobs share (the coarse and VAE-latent caches on /scratch). A PID alone
    repeats across the nodes of a cluster, so two jobs could share one temp
    file; host + PID cannot."""
    host = re.sub(r"[^A-Za-z0-9_-]", "_", socket.gethostname().split(".")[0]) or "host"
    return f".tmp{host}-{os.getpid()}{ext}"


def sample_town(sample_name: str) -> Optional[str]:
    """'Town05_000123' -> 'Town05'; legacy '000123' -> None."""
    m = _TOWN_RE.match(sample_name)
    return m.group(1) if m else None


# Config.depth_crossfit_dir's layout (2026-11-10): what finetune_depth.py
# writes. A fold is finished once its finetune.json is in: it is written last.
CROSSFIT_ALL = "all"
CROSSFIT_PREFIX = "holdout_"
CROSSFIT_RECORD = "finetune.json"


def crossfit_depth_model(crossfit_dir: str, town: str, what: str = "depth",
                         script: str = "finetune_depth.py") -> str:
    """The checkpoint folder a frame from `town` takes its depth (or, with
    what="labels", its segmentation) from: holdout_<town>/ when there is one
    (a training town: that model never saw it), else all/. Refuses a town
    all/ trained on that has no finished holdout_<town>/ -- its frames would
    get estimates fitted on themselves."""
    root = Path(crossfit_dir)
    fold = root / f"{CROSSFIT_PREFIX}{town}"
    if (fold / CROSSFIT_RECORD).exists():
        return str(fold)
    rec = root / CROSSFIT_ALL / CROSSFIT_RECORD
    if not rec.exists():
        raise FileNotFoundError(f"{rec} is missing: {script} has not finished the "
                                f"'{CROSSFIT_ALL}' fold of {root}")
    if town in json.loads(rec.read_text()).get("train_towns", []):
        raise ValueError(f"{town} is one of {root / CROSSFIT_ALL}'s training towns but "
                         f"{fold} is not finished: its frames would get {what} from a model "
                         f"trained on them. Run {script} --fold {fold.name}.")
    return str(root / CROSSFIT_ALL)


def crossfit_seg_model(crossfit_dir: str, town: str) -> str:
    """crossfit_depth_model for Config.seg_crossfit_dir (finetune_seg.py)."""
    return crossfit_depth_model(crossfit_dir, town, what="labels", script="finetune_seg.py")


def crossfit_signature(crossfit_dir: str) -> dict:
    """What a cross-fit folder's depth depends on: the base model and each
    finished fold's weights (sha256, 12 hex). Keys the estimator cache, so
    retraining a fold re-runs the estimators. Refuses a folder without all/."""
    root = Path(crossfit_dir)
    folds, bases = {}, set()
    for rec in sorted(root.glob(f"*/{CROSSFIT_RECORD}")):
        r = json.loads(rec.read_text())
        folds[rec.parent.name] = str(r["weights_sha256"])[:12]
        bases.add(r.get("base_model"))
    if CROSSFIT_ALL not in folds:
        raise FileNotFoundError(f"{root / CROSSFIT_ALL / CROSSFIT_RECORD} is missing: "
                                f"not a finished cross-fit folder")
    if len(bases) != 1:
        raise ValueError(f"{root}: folds fine-tuned from different base models {sorted(map(str, bases))}")
    return {"base": bases.pop(), "folds": folds}


# ─────────────────────────────────────────────────────────────────────────────
#  ESTIMATED GEOMETRY: what an estimated scene depends on, and its cache
# ─────────────────────────────────────────────────────────────────────────────
# Moved here from pipeline2_provenance.py on 2026-11-11, bodies unchanged, so
# that TRAINING reads the estimators' maps through the same code EVALUATION
# does (pipeline2_provenance imports them back under its old names). The
# evaluation builds an estimated scene with _estimated_parse there; a training
# batch gets the same maps from CARLADataset (Config.source_geometry). One
# definition of the cache's folder name, its file format and the calibration
# is what makes the two scenes the same scene.
#
# The cache: <cache_dir>/<hash of the RAW geometry_tag>/<sample>.npz holds the
# estimators' maps for one photo, depth at the model's own scale, with the
# photo's hash. The calibrations and the edge filter are cheap and
# deterministic, so they are applied on load (calibrate_estimated): every
# setting shares one estimator pass.
ESTGEO_VERSION = 1
EST_KEYS = ("depth_map", "label_map", "instance_map", "confidence")
CALIBRATION_CFG = ("real_camera_height_m", "real_depth_ruler_m", "real_depth_global_scale",
                   "real_depth_edge_tau")
GEOMETRY_CHOICES = ("gt", "estimated")


def geometry_tag(cfg: "Config") -> dict:
    """What an estimated scene depends on besides the photo. Written into every
    result header (compare and merge_seeds read it); the RAW estimators' tag
    (raw_geometry_cfg) keys the cache. The 2026-10-31 depth calibrations
    (Config.real_depth_ruler_m / real_depth_global_scale) and the 2026-11-01
    edge filter (real_depth_edge_tau) appear only when set, so every earlier
    tag, and the cache directory it names, stays as it was. So does the
    2026-11-10 cross-fitted depth (Config.depth_crossfit_dir): its base model
    and each fold's weights (crossfit_signature), never the folder's path."""
    tag = {"mode": "estimated", "depth_model": cfg.depth_model_id,
           "seg_model": cfg.seg_model_id, "fov_deg": float(cfg.fov_deg),
           "camera_height_m": cfg.real_camera_height_m, "version": ESTGEO_VERSION}
    if getattr(cfg, "real_depth_ruler_m", None):
        tag["depth_ruler_m"] = float(cfg.real_depth_ruler_m)
    if getattr(cfg, "real_depth_global_scale", None):
        tag["depth_global_scale"] = float(cfg.real_depth_global_scale)
    if getattr(cfg, "real_depth_edge_tau", None):
        tag["depth_edge_tau"] = float(cfg.real_depth_edge_tau)
    if getattr(cfg, "depth_crossfit_dir", None):
        tag["depth_crossfit"] = crossfit_signature(cfg.depth_crossfit_dir)
    if getattr(cfg, "seg_crossfit_dir", None):          # 2026-11-16: the same, for labels
        tag["seg_crossfit"] = crossfit_signature(cfg.seg_crossfit_dir)
    if getattr(cfg, "depth_dir", None):                  # 2026-11-25: another model's maps
        tag["depth_model"] = export_depth_model(cfg.depth_dir)
        tag["depth_source"] = "export"
    return tag


_EXPORT_DEPTH_MODELS: Dict[str, str] = {}


def export_depth_model(depth_dir: str) -> str:
    """The model a Config.depth_dir folder's maps came from (its export.json,
    flash3d_carla.py export_depth): what geometry_tag records in place of the
    folder's path. Read once per folder."""
    key = str(Path(depth_dir).resolve())
    if key not in _EXPORT_DEPTH_MODELS:
        f = Path(key) / "export.json"
        if not f.is_file():
            raise SystemExit(f"--depth_dir {depth_dir}: no export.json (flash3d_carla.py "
                             f"export_depth writes one)")
        model = json.loads(f.read_text()).get("model")
        if not model or json.loads(f.read_text()).get("kind") != "depth":
            raise SystemExit(f"{f}: not an export_depth folder (kind 'depth' with a model)")
        _EXPORT_DEPTH_MODELS[key] = str(model)
    return _EXPORT_DEPTH_MODELS[key]


def geometry_hash(tag: dict) -> str:
    """10 hex of a geometry_tag: the estimator cache's folder name (of the raw
    tag) and Config.source_geometry_key (of the whole one)."""
    return hashlib.sha1(json.dumps(tag, sort_keys=True).encode()).hexdigest()[:10]


def raw_geometry_cfg(cfg: "Config") -> "Config":
    """cfg without the calibrations and the edge filter: what the raw maps
    depend on."""
    c = copy.copy(cfg)
    for k in CALIBRATION_CFG:
        setattr(c, k, None)
    return c


def with_depth_edges(parsed: dict, cfg: "Config") -> dict:
    """parsed["depth_edges"] from its (calibrated) depth under
    Config.real_depth_edge_tau, as SceneParser.parse adds them."""
    tau = getattr(cfg, "real_depth_edge_tau", None)
    if tau:
        parsed["depth_edges"] = depth_edges(parsed["depth_map"], tau)
    return parsed


def calibrate_estimated(raw: dict, cfg: "Config") -> dict:
    """The raw maps at the photo's scale (SceneParser.calibrate_depth under
    cfg) and with their depth edges: what SceneParser.parse returns."""
    depth, calib = SceneParser(cfg).calibrate_depth(raw["depth_map"], raw["label_map"],
                                                    raw["instance_map"])
    return with_depth_edges({**raw, "depth_map": depth, **calib, "depth_predicted": True}, cfg)


def depth_model_for(cfg: "Config", name: str) -> Optional[str]:
    """The depth checkpoint for the frame of sample `name` under
    Config.depth_crossfit_dir: the fold that never saw its town (an un-prefixed
    legacy name counts as Config.legacy_town). None = Config.depth_model_id."""
    root = getattr(cfg, "depth_crossfit_dir", None)
    if not root:
        return None
    town = sample_town(name) or cfg.legacy_town
    if not town:
        raise ValueError(f"--depth_crossfit: sample {name!r} names no town")
    return crossfit_depth_model(root, town)


def seg_model_for(cfg: "Config", name: str) -> Optional[str]:
    """depth_model_for's twin under Config.seg_crossfit_dir: the segmenter
    fold that never saw the frame's town. None = Config.seg_model_id."""
    root = getattr(cfg, "seg_crossfit_dir", None)
    if not root:
        return None
    town = sample_town(name) or cfg.legacy_town
    if not town:
        raise ValueError(f"--seg_crossfit: sample {name!r} names no town")
    return crossfit_seg_model(root, town)


def estimator_cache_folder(cache_dir, cfg: "Config") -> Path:
    """Where the raw maps of cfg's estimators live under cache_dir."""
    return Path(cache_dir) / geometry_hash(geometry_tag(raw_geometry_cfg(cfg)))


def photo_from_tensor(rgb: torch.Tensor) -> np.ndarray:
    """A CARLADataset image tensor ((3, H, W), [-1, 1]) as the (H, W, 3) uint8
    photo the estimators see. ONE conversion for the evaluation, the
    precompute and the training set: the cache checks the photo's hash, and
    another rounding would be another photo."""
    return ((rgb.permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).astype(np.uint8)


def photo_sha1(image_np: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(image_np).tobytes()).hexdigest()[:16]


def read_estimator_cache(f, img_sha: Optional[str]) -> Optional[dict]:
    """One cached photo's RAW maps (EST_KEYS, depth_scale,
    camera_height_est_m), or None when the file holds a different photo
    (img_sha None = do not check). An unreadable file raises."""
    with np.load(f, allow_pickle=False) as z:
        if img_sha is not None and str(z["image_sha1"]) != img_sha:
            return None
        h = float(z["camera_height_est_m"])
        return {**{k: z[k] for k in EST_KEYS}, "depth_scale": float(z["depth_scale"]),
                "camera_height_est_m": None if math.isnan(h) else h}


def write_estimator_cache(folder, name: str, parsed: dict, img_sha: str, tag: dict) -> Path:
    """Write one photo's raw maps (atomically: concurrent passes share the
    cache) and, once per folder, the tag that names it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "geometry.json").exists():
        (folder / "geometry.json").write_text(json.dumps(tag, indent=2))
    h = parsed.get("camera_height_est_m")
    f = folder / f"{name}.npz"
    tmp = folder / f".{name}.{os.getpid()}.npz"
    np.savez_compressed(tmp, **{k: parsed[k] for k in EST_KEYS},
                        depth_scale=np.float64(parsed.get("depth_scale", 1.0)),
                        camera_height_est_m=np.float64(np.nan if h is None else h),
                        image_sha1=np.str_(img_sha))
    os.replace(tmp, f)
    return f


def add_geometry_args(p) -> None:
    """--geometry and the estimated scene's settings for a TRAINING run (both
    trainers). The same names eval_all takes, so a retrain and its evaluation
    are given the same settings."""
    p.add_argument("--geometry", choices=GEOMETRY_CHOICES, default="gt",
                   help="Where the source maps come from. gt (default): CARLA's depth, "
                        "labels and instances. estimated: the estimators' maps for the "
                        "source photo, from --geometry_cache -- the scene a real photo "
                        "gives (Config.source_geometry; plan Week 3 C)")
    p.add_argument("--geometry_cache", default=None, metavar="DIR",
                   help="--geometry estimated: the estimator cache, filled first by "
                        "pipeline2_provenance.py precompute_geometry (the same DIR "
                        "eval_all --geometry_cache uses)")
    p.add_argument("--depth_crossfit", default=None, metavar="DIR",
                   help="--geometry estimated: depth from the model fine-tuned on the "
                        "training towns, each frame from the fold that never saw its town "
                        "(finetune_depth.py; Config.depth_crossfit_dir)")
    p.add_argument("--seg_crossfit", default=None, metavar="DIR",
                   help="--geometry estimated: labels and instances from the segmenter "
                        "fine-tuned on the training towns, each frame from the fold that "
                        "never saw its town (finetune_seg.py; Config.seg_crossfit_dir)")
    p.add_argument("--depth_global_scale", type=float, default=None, metavar="S",
                   help="--geometry estimated: divide predicted depth by S "
                        "(Config.real_depth_global_scale)")
    p.add_argument("--depth_ruler", type=float, default=None, metavar="M",
                   help="--geometry estimated: people as rulers, the median standing "
                        "person M metres tall (Config.real_depth_ruler_m)")
    p.add_argument("--depth_edge_tau", type=float, default=None, metavar="T",
                   help="--geometry estimated: leave pixels on a depth edge (inverse "
                        "depth spanning more than T 1/m) out of the lift "
                        "(Config.real_depth_edge_tau)")
    p.add_argument("--camera_height", type=float, default=None, metavar="M",
                   help="--geometry estimated: rescale predicted depth to a camera M "
                        "metres above the ground (Config.real_camera_height_m)")


def enable_estimated_geometry(cfg: "Config", geometry: str = "gt",
                              geometry_cache: Optional[str] = None,
                              depth_crossfit: Optional[str] = None,
                              depth_global_scale: Optional[float] = None,
                              depth_ruler: Optional[float] = None,
                              depth_edge_tau: Optional[float] = None,
                              camera_height: Optional[float] = None,
                              seg_crossfit: Optional[str] = None) -> None:
    """--geometry for a TRAINING run (both backends): set `cfg` so that
    CARLADataset hands out the estimators' source maps. Before the trainer is
    built, and after enable_amodal_completer -- the coarse and latent caches
    are keyed by both (coarse_cache_key). Refuses a cache folder that was not
    precomputed for these estimators: a training run does not run them."""
    if geometry not in GEOMETRY_CHOICES:
        raise SystemExit(f"--geometry must be one of {GEOMETRY_CHOICES}, got {geometry!r}")
    extras = {"--geometry_cache": geometry_cache, "--depth_crossfit": depth_crossfit,
              "--depth_global_scale": depth_global_scale, "--depth_ruler": depth_ruler,
              "--depth_edge_tau": depth_edge_tau, "--camera_height": camera_height,
              "--seg_crossfit": seg_crossfit}
    if geometry == "gt":
        given = [k for k, v in extras.items() if v]
        if given:
            raise SystemExit(f"{', '.join(given)} apply to --geometry estimated only "
                             f"(ground-truth depth is never predicted, scaled or filtered)")
        log.info("Source geometry: ground truth (CARLA depth / labels / instances)")
        return
    if not geometry_cache:
        raise SystemExit("--geometry estimated needs --geometry_cache DIR, filled by "
                         "pipeline2_provenance.py precompute_geometry")
    if depth_crossfit:
        crossfit_signature(depth_crossfit)                 # refuses an unfinished folder
        cfg.depth_crossfit_dir = str(depth_crossfit)
    if seg_crossfit:
        crossfit_signature(seg_crossfit)
        cfg.seg_crossfit_dir = str(seg_crossfit)
    cfg.real_depth_global_scale = depth_global_scale or None
    cfg.real_depth_ruler_m = depth_ruler or None
    cfg.real_depth_edge_tau = depth_edge_tau or None
    cfg.real_camera_height_m = camera_height or None
    cfg.source_geometry = "estimated"
    cfg.geometry_cache_dir = str(Path(geometry_cache).absolute())
    folder = estimator_cache_folder(cfg.geometry_cache_dir, cfg)
    if not folder.is_dir():
        raise SystemExit(
            f"--geometry estimated: {folder} does not exist -- no estimator cache for "
            f"these estimators under {cfg.geometry_cache_dir}. Fill it first:\n"
            f"  python pipeline2_provenance.py precompute_geometry --data_dir DATA "
            f"--geometry_cache {cfg.geometry_cache_dir}"
            + (f" --depth_crossfit {depth_crossfit}" if depth_crossfit else "")
            + (f" --seg_crossfit {seg_crossfit}" if seg_crossfit else ""))
    key = cfg.geometry_key_suffix()
    log.info(f"Source geometry: ESTIMATED | {json.dumps(geometry_tag(cfg), sort_keys=True)}")
    log.info(f"  estimator cache {folder} | coarse cache key v{cfg.coarse_cache_key()} "
             f"(geometry {key})")


def reserved_sample_ids(output_dir: Path, town: str) -> Tuple[set, int]:
    """(ids the collector must not write, number of FINISHED samples) for
    <town>_NNNNNN dirs. Finished samples (actors.json written) and every
    quarantined name are reserved; new samples take the first free id.
    Numbering by count alone (until 2026-09-26) reused the name of a finished
    sample whenever some had been quarantined: the large-move supplements
    overwrote Town03_002499, Town04_002498/2499 and Town10HD_002498/2499.
    Unfinished dirs (no actors.json, e.g. a crash mid-write) are redone."""
    output_dir, prefix = Path(output_dir), f"{town}_"
    taken = {int(d.name[len(prefix):]) for d in output_dir.glob(prefix + "[0-9]" * 6)
             if (d / "actors.json").is_file()}
    finished = len(taken)
    quarantined = output_dir / "_quarantine"
    if quarantined.is_dir():
        taken |= {int(d.name[len(prefix):]) for d in quarantined.glob(prefix + "[0-9]" * 6)}
    return taken, finished


def camera_blocked(depth_m: np.ndarray, cfg: "Config") -> bool:
    """True when a view's camera is inside or pressed against something: more
    than max_target_near_frac of it closer than near_depth_m, or more than
    max_near2_frac closer than near2_depth_m. The collector applies it to the
    source AND the target view (Config.near2_depth_m explains why)."""
    return (float((depth_m < cfg.near_depth_m).mean()) > cfg.max_target_near_frac
            or float((depth_m < cfg.near2_depth_m).mean()) > cfg.max_near2_frac)


# ─────────────────────────────────────────────────────────────────────────────
#  CAMERA MOVE -- the single definition of "source camera -> target camera"
# ─────────────────────────────────────────────────────────────────────────────
DELTA_DIM = 7   # network encoding: [sin p, cos p, sin y, cos y, tx/S, ty/S, tz/S]


def _wrap_deg(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


@dataclass
class CameraMove:
    """
    Where the target camera is, relative to the source camera, expressed in
    the SOURCE camera frame (x right, y DOWN, z forward -- the frame every
    back-projection in this file uses: X = (u-cx)*Z/f, Y = (v-cy)*Z/f).

        pitch_down_deg  + = target camera tilts DOWN (toward the ground)
        yaw_right_deg   + = target camera turns RIGHT
        tx, ty, tz      target camera position, metres; a lift of h is ty=-h

    A source-frame point p maps to the target frame as R @ (p - t) with
    R = Rx(pitch_down) @ Ry(yaw_right). For a level source camera this is
    exactly CARLA's intrinsic yaw-then-pitch rotation, which is why the
    collector keeps source cameras level.

    Everything that encodes, decodes, renders or reports a camera move goes
    through this class. Before 2026-09-23 the encoding was duplicated in six
    places with a sign disagreement between the data and the renderer.
    """
    pitch_down_deg: float = 0.0
    yaw_right_deg:  float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    move_type: str = "inplace"

    # ── geometry ─────────────────────────────────────────────────────────
    def rotation(self) -> np.ndarray:
        """3x3, source-frame -> target-frame (see class docstring).

        Signs verified numerically, not just derived: with pitch_down=+20 a
        point straight ahead of the source lands ABOVE the target image
        centre (the camera looked down), and with yaw_right=+90 a point 10 m
        to the source camera's right lands dead ahead."""
        p = math.radians(self.pitch_down_deg)
        y = math.radians(self.yaw_right_deg)
        Rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, math.cos(p), -math.sin(p)],
                       [0.0, math.sin(p),  math.cos(p)]], dtype=np.float32)
        Ry = np.array([[math.cos(y), 0.0, -math.sin(y)],
                       [0.0,         1.0,  0.0],
                       [math.sin(y), 0.0,  math.cos(y)]], dtype=np.float32)
        return (Rx @ Ry).astype(np.float32)

    def translation(self) -> np.ndarray:
        return np.array([self.tx, self.ty, self.tz], dtype=np.float32)

    def to_target(self, pts: np.ndarray) -> np.ndarray:
        """(N,3) source-frame points -> (N,3) target-frame points."""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        return (self.rotation() @ (pts - self.translation()).T).T

    # ── legacy 3-number view ─────────────────────────────────────────────
    @property
    def height_m(self) -> float:
        """Lift above the source camera (the old 'delta_height')."""
        return -self.ty

    @classmethod
    def from_pitch_yaw_height(cls, pitch_down_deg: float, yaw_right_deg: float,
                              height_m: float = 0.0,
                              move_type: str = "inplace") -> "CameraMove":
        return cls(float(pitch_down_deg), float(yaw_right_deg),
                   0.0, -float(height_m), 0.0, move_type)

    @classmethod
    def orbit_about(cls, theta_deg: float, pivot_x: float, pivot_z: float,
                    pitch_down_deg: float = 0.0, lift_m: float = 0.0,
                    move_type: str = "orbit") -> "CameraMove":
        """
        Orbit the camera by theta_deg (+ = the camera swings to the LEFT and
        turns RIGHT) around a vertical axis through the source-frame point
        (pivot_x, *, pivot_z), turning with it so the pivot keeps its image
        bearing -- the collector's orbit move, expressed without CARLA.
        """
        th = math.radians(theta_deg)
        c, s = math.cos(th), math.sin(th)
        # The camera's offset from the pivot, (-px, -pz), rotated by the same
        # yaw that turns forward (0, 1) into (sin, cos) in the x-z plane.
        vx, vz = -pivot_x, -pivot_z
        return cls(pitch_down_deg, theta_deg,
                   pivot_x + vx * c + vz * s, -lift_m, pivot_z - vx * s + vz * c,
                   move_type)

    # ── camera.json ──────────────────────────────────────────────────────
    @classmethod
    def from_camera_json(cls, camera: dict) -> "CameraMove":
        """
        New files (2026-09-23+) carry a "move" record in this class's own
        convention. Legacy files only have delta{pitch,yaw,height} with pitch
        in CARLA's convention (+ = nose UP), which is negated here -- the
        whole legacy pitch-sign bug is fixed by this one line.
        """
        m = camera.get("move")
        if m is not None:
            return cls(float(m["pitch_down_deg"]), float(m["yaw_right_deg"]),
                       float(m.get("tx", 0.0)), float(m.get("ty", 0.0)),
                       float(m.get("tz", 0.0)), str(m.get("type", "inplace")))
        d = camera["delta"]
        return cls(-float(d["pitch"]), float(d["yaw"]),
                   0.0, -float(d["height"]), 0.0, "inplace")

    def as_dict(self) -> dict:
        return {"pitch_down_deg": round(self.pitch_down_deg, 4),
                "yaw_right_deg": round(self.yaw_right_deg, 4),
                "tx": round(self.tx, 4), "ty": round(self.ty, 4),
                "tz": round(self.tz, 4), "type": self.move_type}

    # ── network encoding ─────────────────────────────────────────────────
    def encode(self, cfg: "Config" = None) -> torch.Tensor:
        """(DELTA_DIM,) float32: [sin p, cos p, sin y, cos y, tx/S, ty/S, tz/S]."""
        S = (cfg or CFG).move_scale_m
        p = math.radians(self.pitch_down_deg)
        y = math.radians(self.yaw_right_deg)
        return torch.tensor([math.sin(p), math.cos(p), math.sin(y), math.cos(y),
                             self.tx / S, self.ty / S, self.tz / S],
                            dtype=torch.float32)

    @classmethod
    def decode(cls, vec, cfg: "Config" = None,
               move_type: str = "inplace") -> "CameraMove":
        """Inverse of encode (angles via atan2, so exact past +/-90 deg)."""
        S = (cfg or CFG).move_scale_m
        v = vec.detach().cpu().tolist() if torch.is_tensor(vec) else list(vec)
        v = [float(x) for x in v]
        if len(v) != DELTA_DIM:
            raise ValueError(
                f"camera delta has {len(v)} values, expected {DELTA_DIM}. A "
                f"5-value delta is the pre-2026-09-23 encoding (and a model "
                f"trained on it predates the geometry fixes -- retrain).")
        return cls(math.degrees(math.atan2(v[0], v[1])),
                   math.degrees(math.atan2(v[2], v[3])),
                   v[4] * S, v[5] * S, v[6] * S, move_type)

    # ── summaries ────────────────────────────────────────────────────────
    def angle_deg(self) -> float:
        return math.hypot(self.pitch_down_deg, self.yaw_right_deg)

    def shift_m(self) -> float:
        return math.sqrt(self.tx ** 2 + self.ty ** 2 + self.tz ** 2)

    def scaled(self, k: float) -> "CameraMove":
        return CameraMove(self.pitch_down_deg * k, self.yaw_right_deg * k,
                          self.tx * k, self.ty * k, self.tz * k, self.move_type)

    # ── paths: one big move as several small ones ────────────────────────
    def interpolate(self, s: float) -> "CameraMove":
        """
        The camera a fraction s in [0, 1] of the way along this move.

        Pitch and lift interpolate linearly. The horizontal part is the
        interesting one. Any planar rigid move with a nonzero turn is a pure
        ROTATION about one fixed centre p (the move's instantaneous centre of
        rotation), and p can be solved for exactly from (yaw, tx, tz): with
        Rot the 2-D rotation orbit_about applies, t = (I - Rot) p, and
        (I - Rot) is invertible for any yaw != 0. Turning by s*yaw about that
        same centre gives:
          * an orbit -> the arc about its pivot, so the orbited actor keeps its
            image bearing at EVERY intermediate step, not just the last one
            (a straight-line chord would cut inside the circle and sweep it
            across the frame);
          * an in-place turn -> p = 0, a pure turn on the spot;
          * a lateral slide with small heading jitter -> a very wide circle,
            indistinguishable from the straight line.
        s = 0 is the source camera and s = 1 is exactly this move, for every
        move type. Below 1e-3 rad of yaw the move is a pure translation and
        is interpolated along the straight line.
        """
        s = float(s)
        th = math.radians(self.yaw_right_deg)
        if abs(th) < 1e-3:
            tx, tz = self.tx * s, self.tz * s
        else:
            a, b = 1.0 - math.cos(th), math.sin(th)
            det = a * a + b * b
            # (I - Rot) = [[a, -b], [b, a]]; its inverse is [[a, b], [-b, a]] / det
            px = (a * self.tx + b * self.tz) / det
            pz = (-b * self.tx + a * self.tz) / det
            c, sn = math.cos(th * s), math.sin(th * s)
            vx, vz = -px, -pz
            tx = px + vx * c + vz * sn
            tz = pz - vx * sn + vz * c
        return CameraMove(self.pitch_down_deg * s, self.yaw_right_deg * s,
                          tx, self.ty * s, tz, self.move_type)

    def steps_for(self, max_step_deg: float = 20.0,
                  max_step_m: float = 4.0) -> int:
        """How many equal steps keep every step under both limits.

        20 deg is the default because that is where CamTrol++ (Sep 2026, in
        the related-work sheet) measures single-step diffusion NVS starting
        to degrade, and it is inside the range this project's data covers
        densely (median orbit 24.5 deg). max_step_deg <= 0 disables stepping."""
        if max_step_deg <= 0:
            return 1
        k = math.ceil(self.angle_deg() / max_step_deg - 1e-9)
        if max_step_m > 0:
            k = max(k, math.ceil(self.shift_m() / max_step_m - 1e-9))
        return max(1, int(k))

    def path(self, max_step_deg: float = 20.0,
             max_step_m: float = 4.0) -> List["CameraMove"]:
        """The intermediate cameras, ending exactly at this move."""
        k = self.steps_for(max_step_deg, max_step_m)
        return [self.interpolate((i + 1) / k) for i in range(k)]


def check_delta_dim(state_dict: dict, where: str, first_layer_key: str):
    """Fail loudly (not with a bare shape error) on a pre-fix checkpoint."""
    w = state_dict.get(first_layer_key)
    if w is not None and w.dim() == 2 and w.shape[1] != DELTA_DIM:
        raise RuntimeError(
            f"{where}: checkpoint expects a {w.shape[1]}-value camera delta; "
            f"this code uses {DELTA_DIM}. It was trained before the 2026-09-23 "
            f"geometry fixes (wrong semantic tags, pitch sign and FOV), so its "
            f"weights learned from misaligned inputs anyway -- retrain it.")


def fov_resample(arr: np.ndarray, src_fov_deg: float, dst_fov_deg: float,
                 interp: int = cv2.INTER_NEAREST) -> np.ndarray:
    """
    Resample a map captured at src_fov onto the pixel grid of a camera with
    dst_fov at the same pose and resolution. Same camera centre and axis, so
    this is an exact affine map of pixel coordinates about the principal
    point; planar depth is unchanged along a ray, so depth maps resample
    exactly too. Used to fix legacy data (depth/seg/instance at 90 deg vs
    RGB at 70 deg).
    """
    if src_fov_deg is None or abs(src_fov_deg - dst_fov_deg) < 1e-6:
        return arr
    H, W = arr.shape[:2]
    s = (math.tan(math.radians(dst_fov_deg) / 2.0)
         / math.tan(math.radians(src_fov_deg) / 2.0))
    # Scale about the image centre in OpenCV's index convention (pixel i's
    # centre is at i, so the centre of the frame is at (W-1)/2).
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    # dst pixel (u', v') samples src pixel (cx + s(u'-cx), cy + s(v'-cy)).
    M = np.float32([[s, 0.0, cx * (1.0 - s)],
                    [0.0, s, cy * (1.0 - s)]])
    src = arr
    squeeze = False
    if arr.dtype in (np.int32, np.int64, np.uint32):
        src = arr.astype(np.float32)      # warpAffine has no int32/64 path
        squeeze = True
    out = cv2.warpAffine(src, M, (W, H), flags=interp | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return np.rint(out).astype(arr.dtype) if squeeze else out.astype(arr.dtype)

# ─────────────────────────────────────────────────────────────────────────────
#  CARLA DATA COLLECTOR
# ─────────────────────────────────────────────────────────────────────────────
class CARLACollector:
    """
    Connects to a running CARLA server and collects paired image data:
      - Source image (RGB, depth, segmentation) at a random urban camera pose
      - Target image (RGB, depth, segmentation) at a perturbed camera pose
      - Camera parameters for both views
      - Actor metadata (pedestrians and vehicles with bounding boxes)

    Requires CARLA Python API to be on PYTHONPATH:
      export PYTHONPATH=$PYTHONPATH:/path/to/CARLA/PythonAPI/carla/dist/carla-*.egg

    Server notes from the 2026-09-24 trial on CARLA 0.9.16 / Windows:
      - Run the server at the DEFAULT (Epic) quality. With
        -quality-level=Low, repositioning the cameras around Town05 crashed
        the server (EXCEPTION_ACCESS_VIOLATION) within a few moves, with or
        without the instance camera and NPCs; at Epic, 80 moves were clean.
      - A server killed mid-run is left in synchronous mode and looks hung to
        the next client: restart it. Collection resumes from the samples
        already on disk.
      - Validate a fresh collection with check_geometry.py before training.
    """

    # Semantic tags come from the module-level CARLA_TAG_TO_SIMPLE table
    # (CARLA >= 0.9.14 numbering). This class used to carry the pre-0.9.14
    # numbers (4 = pedestrian, 10 = vehicle), which on the 0.9.15/0.9.16
    # servers this project ran are WALLS and TERRAIN.

    def __init__(self, host: str = "localhost", port: int = 2000,
                 output_dir: str = "./carla_data", cfg: Config = CFG):
        self.host = host
        self.port = port
        self.output_dir = Path(output_dir)
        self.cfg = cfg
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.town = "unknown"
        self._weather_name = "map_default"
        self._orig_settings = None
        self._tm = None
        self._reject_counts: Dict[str, int] = {}

        try:
            import carla
            self.carla = carla
        except ImportError:
            raise ImportError(
                "CARLA Python API not found.\n"
                "Install CARLA and add its egg to PYTHONPATH:\n"
                "  export PYTHONPATH=$PYTHONPATH:/path/to/CARLA/PythonAPI/carla/dist/carla-*.egg"
            )

    def connect(self, town: Optional[str] = None):
        """Connect to the CARLA server, loading `town` first if it is not
        already the current map. Sample directories are prefixed with the
        town, which is what CARLADataset's scene-level splits key on."""
        self.client = self.carla.Client(self.host, self.port)
        # 60s (was 10): a busy scene -- hundreds of NPCs + 8 camera sensors
        # -- can make individual RPCs slow enough to trip a 10s deadline
        # during a normal tick, which then looks like a crash. Only a real
        # server hang should time out here.
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()
        current = town_base_name(self.world.get_map().name)
        if town and town_base_name(town) != current:
            log.info(f"Loading map {town} (current: {current}) ...")
            self.client.set_timeout(300.0)          # map loads are slow
            self.world = self.client.load_world(town)
            self.client.set_timeout(60.0)
        self.bp_lib = self.world.get_blueprint_library()
        self.town = town_base_name(self.world.get_map().name)
        log.info(f"Connected to CARLA at {self.host}:{self.port}")
        log.info(f"Map: {self.world.get_map().name} (town tag: {self.town})")
        return self

    def _spawn_npc_vehicles(self, n: int) -> list:
        """
        Spawn n autopilot-driven NPC vehicles at random free spawn points,
        so collected scenes actually contain traffic instead of relying on
        whatever (if anything) another process already put in the world.
        """
        vehicle_bps = [bp for bp in self.bp_lib.filter("vehicle.*")
                       if int(bp.get_attribute("number_of_wheels")) == 4]
        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        tm = self.client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        self._tm = tm        # _restore_settings reuses THIS handle
        tm_port = tm.get_port()

        spawned = []
        for sp in spawn_points:
            if len(spawned) >= n:
                break
            bp = random.choice(vehicle_bps)
            if bp.has_attribute("color"):
                bp.set_attribute(
                    "color", random.choice(bp.get_attribute("color").recommended_values)
                )
            actor = self.world.try_spawn_actor(bp, sp)
            if actor is None:
                continue
            actor.set_autopilot(True, tm_port)
            spawned.append(actor)

        if n > 0 and len(spawned) < 0.5 * n:
            log.error(
                f"Only spawned {len(spawned)}/{n} NPC vehicles (<50%% yield). "
                f"Likely causes: not enough free spawn points on this map for "
                f"the requested count, or most spawn points are already "
                f"occupied by static/pre-existing traffic. Lower "
                f"--num_npc_vehicles or check for spawn collisions before "
                f"trusting density in the collected data."
            )
        else:
            log.info(f"Spawned {len(spawned)}/{n} NPC vehicles")
        return spawned

    def _spawn_npc_walkers(self, n: int) -> Tuple[list, list]:
        """
        Spawn n pedestrian actors with AI walker controllers set to
        wander to random navigable destinations, so scenes have people
        in them for the crowd/occlusion objective. Returns (walkers,
        controllers) — both must be destroyed by the caller.
        """
        walker_bps = list(self.bp_lib.filter("walker.pedestrian.*"))
        controller_bp = self.bp_lib.find("controller.ai.walker")

        walkers = []
        nav_failures = 0
        # Retry each slot instead of one-shot: the v3 collection got only
        # ~50% of requested walkers (0.9 people/frame, unchanged from v2)
        # because a single get_random_location_from_navigation() + one
        # try_spawn_actor often returns None (sparse nav point or a spawn
        # collision). Loop until we have n, capped at n*8 total attempts.
        # The +0.6 m Z nudge avoids clipping the ground on spawn.
        attempts = 0
        max_attempts = max(1, n) * 8
        while len(walkers) < n and attempts < max_attempts:
            attempts += 1
            loc = self.world.get_random_location_from_navigation()
            if loc is None:
                nav_failures += 1
                continue
            loc.z += 0.6
            bp = random.choice(walker_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            actor = self.world.try_spawn_actor(bp, self.carla.Transform(loc))
            if actor is None:
                continue
            walkers.append(actor)

        if n > 0 and nav_failures > 0.8 * n:
            log.error(
                f"get_random_location_from_navigation() failed on "
                f"{nav_failures}/{n} attempts — this map most likely has no "
                f"pedestrian navigation mesh loaded (common right after a "
                f"fresh client.get_world()/load_world() call, or on a custom "
                f"OpenDRIVE-only map). Walker spawning cannot work until the "
                f"nav mesh is available: try waiting a few ticks after "
                f"connecting before spawning, or confirm the town you're "
                f"using ships one. Proceeding with {len(walkers)}/{n} "
                f"walkers — collected scenes will be missing pedestrians."
            )

        self.world.tick()   # walkers must exist before controllers can attach

        controllers = []
        for walker in walkers:
            controller = self.world.spawn_actor(
                controller_bp, self.carla.Transform(), attach_to=walker
            )
            controllers.append(controller)

        self.world.tick()   # controllers must exist before start()/go_to_location()

        for controller in controllers:
            controller.start()
            dest = self.world.get_random_location_from_navigation()
            if dest is not None:
                controller.go_to_location(dest)
            controller.set_max_speed(1.0 + random.random())

        if n > 0 and len(walkers) < 0.5 * n and nav_failures <= 0.8 * n:
            log.error(
                f"Only spawned {len(walkers)}/{n} NPC walkers (<50%% yield, "
                f"navigation mesh looked OK). Likely spawn collisions or "
                f"blocked nav points — lower --num_npc_walkers or investigate "
                f"before trusting pedestrian density in the collected data."
            )
        else:
            log.info(f"Spawned {len(walkers)}/{n} NPC walkers")
        return walkers, controllers

    def _spawn_index_near_actors(self, spawn_points: list, k: int
                                  ):
        """
        Pick a spawn-point index from among the k nearest to ONE randomly
        targeted currently-alive vehicle or pedestrian actor, biasing
        source-camera placement toward wherever the NPC population
        currently is. Returns (index, distance_to_target_actor_m,
        target_loc), or None if no actors are alive to target.
        target_loc is returned so the caller can also aim the camera's
        yaw at it — proximity alone does not put the actor in frame,
        since spawn points have a fixed road-aligned orientation that has
        no relation to where a nearby actor actually is.

        A fixed-radius "any actor within R metres" filter was tried first
        and measured (via a real trial + audit) to be statistically a
        no-op: with 350+ actors spread across a compact town, nearly
        every spawn point already had *some* actor within any reasonable
        radius, so it never narrowed the candidate set. Targeting one
        specific actor's nearest points can't saturate like that
        regardless of overall actor density.
        """
        actors = (list(self.world.get_actors().filter("vehicle.*")) +
                  list(self.world.get_actors().filter("walker.pedestrian.*")))
        if not actors:
            return None

        target_loc = random.choice(actors).get_location()
        sp_xy = np.array([[sp.location.x, sp.location.y] for sp in spawn_points],
                          dtype=np.float64)
        dists = np.hypot(sp_xy[:, 0] - target_loc.x, sp_xy[:, 1] - target_loc.y)
        k = min(k, len(spawn_points))
        nearest_k = np.argsort(dists)[:k]
        chosen = int(random.choice(nearest_k))
        return chosen, float(dists[chosen]), target_loc

    def _destroy_npcs(self, vehicles: list, walkers: list, controllers: list):
        """Tear down all spawned NPC actors, best-effort.

        Vehicles are released from this process's Traffic Manager BEFORE they
        are destroyed, and everything goes through batch commands (CARLA's
        generate_traffic.py pattern): destroying autopilot vehicles one by
        one raced the TM thread and aborted the process on 0.9.16 / Windows.
        """
        cmd = self.carla.command
        for c in controllers:
            try:
                c.stop()
            except Exception:
                pass
        try:
            if vehicles and self._tm is not None:
                port = self._tm.get_port()
                self.client.apply_batch_sync(
                    [cmd.SetAutopilot(v.id, False, port) for v in vehicles])
            self.client.apply_batch_sync(
                [cmd.DestroyActor(a.id) for a in controllers + walkers + vehicles])
        except Exception as e:
            log.warning(f"NPC teardown incomplete: {e}")

    def _make_camera_bp(self, sensor_type: str, w: int, h: int,
                        fov: float = 70.0):
        """
        Camera blueprint. The fov is set on EVERY camera type. Until
        2026-09-23 only sensor.camera.rgb got it, so depth / semantic /
        instance cameras ran at CARLA's default 90 deg while RGB ran at 70:
        same 512x512 grid, different fields of view, so no map lined up with
        the image except at the very centre (CARLADataset resamples legacy
        data; see fov_resample).
        """
        bp = self.bp_lib.find(sensor_type)
        bp.set_attribute("image_size_x", str(w))
        bp.set_attribute("image_size_y", str(h))
        bp.set_attribute("fov", str(fov))
        return bp

    def _sample_move(self, base_transform, pivot_loc):
        """
        Pick a move type and build (CameraMove, target carla.Transform).

        The source camera is level (collect_sample zeroes its pitch/roll), so
        CameraMove's yaw-then-pitch rotation is exact. The translation is
        computed from the two world locations, and collect_sample cross-checks
        it against CARLA's own transform matrices.
        """
        cfg = self.cfg
        types, weights = zip(*cfg.move_type_weights.items())
        mtype = random.choices(types, weights=weights, k=1)[0]
        src_loc = base_transform.location
        src_yaw = base_transform.rotation.yaw
        pitch_down = random.uniform(cfg.pitch_down_min, cfg.pitch_down_max)
        jitter = cfg.move_yaw_jitter_deg

        if mtype == "orbit" and (pivot_loc is None or math.hypot(
                pivot_loc.x - src_loc.x, pivot_loc.y - src_loc.y) > cfg.orbit_max_pivot_m):
            mtype = cfg.orbit_fallback
        if mtype == "orbit":
            # Rotate the camera position about the targeted actor and turn the
            # heading by the same angle, so the actor stays at the same image
            # bearing (up to the jitter) while the camera sees it from a new side.
            theta = (random.uniform(cfg.orbit_min_deg, cfg.orbit_max_deg)
                     * random.choice((-1.0, 1.0)))
            c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
            dx, dy = src_loc.x - pivot_loc.x, src_loc.y - pivot_loc.y
            lift = random.uniform(0.0, cfg.orbit_lift_max)
            tgt_loc = self.carla.Location(x=pivot_loc.x + c * dx - s * dy,
                                          y=pivot_loc.y + s * dx + c * dy,
                                          z=src_loc.z + lift)
            yaw_right = theta + random.uniform(-jitter, jitter)
        elif mtype == "lateral":
            side = (random.uniform(cfg.lateral_min_m, cfg.lateral_max_m)
                    * random.choice((-1.0, 1.0)))
            r = math.radians(src_yaw)
            lift = random.uniform(0.0, cfg.lateral_lift_max)
            tgt_loc = self.carla.Location(x=src_loc.x - side * math.sin(r),
                                          y=src_loc.y + side * math.cos(r),
                                          z=src_loc.z + lift)
            yaw_right = random.uniform(-2.0 * jitter, 2.0 * jitter)
        else:
            # "inplace"
            mtype = "inplace"
            lift = random.uniform(cfg.height_min, cfg.height_max)
            tgt_loc = self.carla.Location(x=src_loc.x, y=src_loc.y,
                                          z=src_loc.z + lift)
            if cfg.yaw_abs_min > 0:
                hi = max(abs(cfg.yaw_min), abs(cfg.yaw_max))
                yaw_right = (random.uniform(cfg.yaw_abs_min, hi)
                             * random.choice((-1.0, 1.0)))
            else:
                yaw_right = random.uniform(cfg.yaw_min, cfg.yaw_max)

        # CARLA/Unreal convention: + pitch = nose UP, + yaw = turn RIGHT.
        target = self.carla.Transform(
            tgt_loc, self.carla.Rotation(pitch=-pitch_down,
                                         yaw=src_yaw + yaw_right, roll=0.0))

        # Translation in the level source camera frame: x right, y down,
        # z forward. Unreal is X forward / Y right / Z up, and a camera with
        # yaw psi has forward (cos, sin) and right (-sin, cos) in the XY plane.
        r = math.radians(src_yaw)
        wx = tgt_loc.x - src_loc.x
        wy = tgt_loc.y - src_loc.y
        wz = tgt_loc.z - src_loc.z
        move = CameraMove(pitch_down_deg=pitch_down,
                          yaw_right_deg=_wrap_deg(yaw_right),
                          tx=-wx * math.sin(r) + wy * math.cos(r),
                          ty=-wz,
                          tz=wx * math.cos(r) + wy * math.sin(r),
                          move_type=mtype)
        return move, target

    def _relative_pose_ue(self, src_tf, tgt_tf) -> Optional[list]:
        """Target pose in the source camera's local Unreal frame (4x4), from
        CARLA's own matrices -- an independent check on _sample_move's
        hand-derived translation. None if this carla build lacks get_matrix."""
        if not (hasattr(src_tf, "get_inverse_matrix") and hasattr(tgt_tf, "get_matrix")):
            return None
        rel = (np.asarray(src_tf.get_inverse_matrix(), dtype=np.float64)
               @ np.asarray(tgt_tf.get_matrix(), dtype=np.float64))
        return rel.round(5).tolist()

    def _set_weather(self, mode: str):
        """'keep' leaves the map's weather alone; 'random' picks a daylight
        preset; any other value is a carla.WeatherParameters preset name."""
        presets = ("ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon",
                   "ClearSunset", "CloudySunset", "SoftRainNoon")
        if mode == "keep":
            self._weather_name = "map_default"
            return
        name = random.choice(presets) if mode == "random" else mode
        self.world.set_weather(getattr(self.carla.WeatherParameters, name))
        self._weather_name = name

    def _reject(self, reason: str):
        self._reject_counts[reason] = self._reject_counts.get(reason, 0) + 1
        return None


    def _carla_image_to_numpy(self, image) -> np.ndarray:
        """Convert CARLA RGB image to HxWx3 uint8 numpy array."""
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        return arr[:, :, :3][:, :, ::-1].copy()   # BGRA → RGB

    def _carla_depth_to_metres(self, image) -> np.ndarray:
        """
        Convert CARLA depth buffer (encoded in RGB) to metric depth in metres.
        CARLA depth encoding: depth = (R + G*256 + B*65536) / (256^3 - 1) * 1000

        raw_data is BGRA (see _carla_image_to_numpy / _carla_seg_to_labels:
        index 2 is red), so R is the least-significant byte at index 2 and
        B is the most-significant byte at index 0 — NOT the reverse.
        """
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4)).astype(np.float32)
        depth = (arr[:,:,2] + arr[:,:,1]*256.0 + arr[:,:,0]*65536.0)
        depth = depth / (256.0**3 - 1.0) * 1000.0   # metres
        return depth

    def _carla_seg_to_labels(self, image) -> np.ndarray:
        """Convert CARLA semantic segmentation image to label map (HxW uint8)."""
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        return arr[:, :, 2].copy()   # red channel = semantic ID in CARLA

    def _carla_instance_to_ids(self, image) -> np.ndarray:
        """
        Convert a CARLA sensor.camera.instance_segmentation buffer to a
        per-instance label map (HxW int32). Per CARLA's documented
        encoding, a pixel [R, G, B] = [10, 20, 55] is a vehicle (tag 10,
        red channel) with instance ID 20-55, i.e. id = G*256 + B — the
        red channel is the semantic tag, the green channel is the HIGH
        byte, and the blue channel is the LOW byte. In stock CARLA this
        value is Unreal Engine's object ID, not Python carla.Actor.id.
        Pixels with id 0 are background/no labelled object. This is the
        ground-truth instance signal used to keep adjacent same-class
        objects (e.g. two pedestrians standing next to each other)
        separate instead of merging them. It must be treated as an opaque
        label unless a custom CARLA build guarantees actor-ID encoding.

        raw_data is BGRA, so blue is index 0 and green is index 1 — red
        (index 2, the semantic tag) plays no part in the ID.
        """
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4)).astype(np.int32)
        instance_id = arr[:, :, 0] + arr[:, :, 1] * 256
        return instance_id.astype(np.int32)

    def _spawn_spectator_camera(self, transform, sensor_type: str,
                                 w: int, h: int, fov: float = 70.0):
        """Spawn a sensor at a given world transform."""
        bp = self._make_camera_bp(sensor_type, w, h, fov)
        actor = self.world.spawn_actor(bp, transform)
        return actor

    _SENSOR_SPECS = [
        ("src_rgb",      "sensor.camera.rgb"),
        ("src_depth",    "sensor.camera.depth"),
        ("src_seg",      "sensor.camera.semantic_segmentation"),
        ("src_instance", "sensor.camera.instance_segmentation"),
        ("tgt_rgb",      "sensor.camera.rgb"),
        ("tgt_depth",    "sensor.camera.depth"),
        ("tgt_seg",      "sensor.camera.semantic_segmentation"),
        ("tgt_instance", "sensor.camera.instance_segmentation"),
    ]

    def _spawn_persistent_sensors(self):
        """
        Spawn the 8 camera sensors (4 source-view + 4 target-view types)
        ONCE for the whole collection run. collect_sample() repositions
        these same sensors via set_transform() every sample instead of
        spawning fresh ones and destroying them again.

        A full 5000-sample run spawning+destroying 8 sensors per sample
        is 40,000 create/destroy operations — well past where CARLA's
        streaming layer is documented to start throwing session/stream
        assertion crashes (community reports put the threshold around
        1500-3000; see carla-simulator/carla issues #8578 and #5812).
        Reusing 8 long-lived sensors avoids that entirely, and is
        faster too (actor spawn is one of the more expensive CARLA RPCs).

        Call this AFTER any warmup ticks / NPC spawning that also tick
        the world, so those ticks can't leave a stale frame sitting in
        a sensor's queue before the first real sample reads it.
        """
        import queue
        w, h, fov = self.cfg.image_w, self.cfg.image_h, self.cfg.fov_deg
        placeholder = self.carla.Transform()   # repositioned before first use

        self._sensors = {}
        self._queues  = {}
        for key, sensor_type in self._SENSOR_SPECS:
            actor = self._spawn_spectator_camera(placeholder, sensor_type, w, h, fov)
            q = queue.Queue()
            actor.listen(q.put)
            self._sensors[key] = actor
            self._queues[key]  = q
        log.info(f"Spawned {len(self._sensors)} persistent sensors "
                 f"(reused across all samples)")

    def _destroy_persistent_sensors(self):
        """Tear down the 8 persistent sensors once, at the end of the run."""
        for actor in getattr(self, "_sensors", {}).values():
            try:
                actor.stop()
                actor.destroy()
            except Exception:
                pass
        self._sensors = {}
        self._queues  = {}

    def _drain_queue(self, q):
        """Discard any already-queued frames without blocking."""
        import queue
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _get_vehicle_category(self, actor) -> str:
        """Map CARLA vehicle blueprint id to our category string."""
        bp_id = actor.type_id.lower()
        if "motorcycle" in bp_id or "bike" in bp_id and "bicycle" not in bp_id:
            return "motorcycle"
        if "bicycle" in bp_id:
            return "bicycle"
        if "bus" in bp_id:
            return "bus"
        if "truck" in bp_id or "van" in bp_id:
            return "truck"
        if "vehicle.tesla" in bp_id or "vehicle.toyota" in bp_id \
                or "vehicle.mercedes" in bp_id:
            return "sedan"
        return "sedan"   # default

    def _before_capture(self):
        """Called after the 8 sensors are moved to this sample's poses and
        before the tick that captures it. No-op here (carla_data_v4 was
        collected this way). amodal_capture.AmodalCollector overrides it to
        let the renderer settle after the camera jump and then freeze time."""

    def collect_sample(self, sample_id: int,
                       spawn_point_idx: Optional[int] = None) -> Optional[str]:
        """
        Collect one training pair: source + target view of the SAME
        simulation frame. Returns the sample directory, or None if the pair
        was rejected (the caller just tries again).

        Requires _spawn_persistent_sensors() first (collect_dataset does it)
        and a world in synchronous mode (collect_dataset sets it).
        """
        cfg = self.cfg
        spawn_points = self.world.get_map().get_spawn_points()
        target_dist_m = None
        pivot = None
        if spawn_point_idx is None:
            result = self._spawn_index_near_actors(spawn_points, cfg.camera_actor_bias_k)
            if result is not None:
                spawn_point_idx, target_dist_m, pivot = result
            else:
                spawn_point_idx = random.randint(0, len(spawn_points) - 1)
        base_transform = spawn_points[spawn_point_idx]

        # Level source camera (see _sample_move), aimed at the targeted actor
        # with +/-15 deg jitter so crowded shots are not all centred.
        base_transform.rotation.pitch = 0.0
        base_transform.rotation.roll = 0.0
        if pivot is not None:
            dx = pivot.x - base_transform.location.x
            dy = pivot.y - base_transform.location.y
            base_transform.rotation.yaw = (math.degrees(math.atan2(dy, dx))
                                           + random.uniform(-15.0, 15.0))
        base_transform.location.z += random.uniform(2.0, 5.0)

        move, target_transform = self._sample_move(base_transform, pivot)

        if sample_id % 20 == 0:
            where = (f"{target_dist_m:.1f}m from a live actor" if target_dist_m is not None
                     else "at a random spawn point (no live actors)")
            log.info(f"  [{self.town} {sample_id}] camera {where} | {move.move_type}: "
                     f"pitch_down={move.pitch_down_deg:.1f} yaw={move.yaw_right_deg:.1f} "
                     f"t=({move.tx:.1f},{move.ty:.1f},{move.tz:.1f})m")

        # Reposition the 8 persistent sensors and drain their queues, so a
        # frame from before this reposition can never be read as this one.
        for key in ("src_rgb", "src_depth", "src_seg", "src_instance"):
            self._sensors[key].set_transform(base_transform)
            self._drain_queue(self._queues[key])
        for key in ("tgt_rgb", "tgt_depth", "tgt_seg", "tgt_instance"):
            self._sensors[key].set_transform(target_transform)
            self._drain_queue(self._queues[key])
        self._before_capture()

        # Synchronous: every camera renders THIS frame. Sensor data streams in
        # asynchronously, so images from the between-sample ticks can still
        # arrive after the drain above -- read each queue until the image of
        # this exact frame (CARLA's synchronous_mode.py pattern). Taking the
        # first image instead rejected ~6 attempts per saved sample.
        frame_id = int(self.world.tick())
        collected = {}
        for key, q in self._queues.items():
            deadline = time.time() + 10.0
            img = None
            while time.time() < deadline:
                try:
                    cand = q.get(timeout=max(0.01, deadline - time.time()))
                except Exception:
                    break
                if cand.frame == frame_id:
                    img = cand
                    break
                if cand.frame > frame_id:        # cannot happen in sync mode
                    return self._reject("frame_mismatch")
            if img is None:
                log.warning(f"Timeout collecting {key} for frame {frame_id}")
                return self._reject("sensor_timeout")
            collected[key] = img

        src_seg = self._carla_seg_to_labels(collected["src_seg"])
        fg_tags = CARLA_PERSON_TAGS + CARLA_VEHICLE_TAGS
        if int(np.isin(src_seg, fg_tags).sum()) < cfg.min_source_fg_pixels:
            return self._reject("source_no_actors")
        src_depth = self._carla_depth_to_metres(collected["src_depth"])
        if camera_blocked(src_depth, cfg):
            return self._reject("source_inside_geometry")

        tgt_depth = self._carla_depth_to_metres(collected["tgt_depth"])
        tgt_seg   = self._carla_seg_to_labels(collected["tgt_seg"])
        if camera_blocked(tgt_depth, cfg):
            return self._reject("target_inside_geometry")
        if int(np.isin(tgt_seg, fg_tags).sum()) < cfg.min_target_fg_pixels:
            return self._reject("target_no_actors")

        src_rgb      = self._carla_image_to_numpy(collected["src_rgb"])
        src_instance = self._carla_instance_to_ids(collected["src_instance"])
        tgt_rgb      = self._carla_image_to_numpy(collected["tgt_rgb"])
        tgt_instance = self._carla_instance_to_ids(collected["tgt_instance"])

        # Cross-check the hand-derived translation against CARLA's matrices.
        rel_ue = self._relative_pose_ue(base_transform, target_transform)
        if rel_ue is not None:
            ue_t = (rel_ue[1][3], -rel_ue[2][3], rel_ue[0][3])   # right, down, fwd
            err = math.dist(ue_t, (move.tx, move.ty, move.tz))
            if err > 0.02:
                log.warning(f"  sample {sample_id}: translation cross-check off by "
                            f"{err:.3f} m (ours {move.translation().round(3).tolist()}, "
                            f"CARLA {np.round(ue_t, 3).tolist()})")

        actors_meta = []
        for actor in self.world.get_actors().filter("vehicle.*"):
            bbox = actor.bounding_box
            loc  = actor.get_location()
            actors_meta.append({
                "id":       actor.id,
                "type":     "vehicle",
                "category": self._get_vehicle_category(actor),
                "location": [loc.x, loc.y, loc.z],
                "extent":   [bbox.extent.x, bbox.extent.y, bbox.extent.z],
            })
        for actor in self.world.get_actors().filter("walker.*"):
            loc = actor.get_location()
            actors_meta.append({
                "id":       actor.id,
                "type":     "person",
                "category": "person",
                "location": [loc.x, loc.y, loc.z],
                "extent":   [0.4, 0.4, 0.85],
            })

        def _tf(t):
            return {"x": t.location.x, "y": t.location.y, "z": t.location.z,
                    "pitch": t.rotation.pitch, "yaw": t.rotation.yaw,
                    "roll": t.rotation.roll}

        fov = cfg.fov_deg
        camera_meta = {
            "format": 2,                       # 2 = 2026-09-23 geometry fixes
            "town": self.town,
            "weather": self._weather_name,
            "move_profile": self.cfg.move_profile,   # standard / large
            "frame": frame_id,
            "source": _tf(base_transform),
            "target": _tf(target_transform),
            # THE record CameraMove.from_camera_json reads (its convention).
            "move": move.as_dict(),
            "rel_pose_ue": rel_ue,
            # All eight cameras share this fov now -- the legacy loader keys
            # its depth/seg resample on this record being ABSENT.
            "sensor_fov": {"rgb": fov, "depth": fov, "seg": fov, "instance": fov},
            "intrinsics": {"fx": cfg.focal_length, "fy": cfg.focal_length,
                           "cx": cfg.cx, "cy": cfg.cy},
        }
        if move.move_type == "inplace":
            # Old-style record, CARLA convention (+ = nose UP), for tools that
            # predate "move". Deliberately omitted for orbit/lateral: an old
            # reader would silently drop the translation and render the wrong
            # camera, and a KeyError is better than that.
            camera_meta["delta"] = {"pitch": -move.pitch_down_deg,
                                    "yaw": move.yaw_right_deg,
                                    "height": move.height_m}

        sample_dir = self.output_dir / f"{self.town}_{sample_id:06d}"
        sample_dir.mkdir(exist_ok=True)

        # Compact dtypes: every loader casts on read (float32 / int64), so
        # this is transparent downstream and roughly halves disk use.
        cv2.imwrite(str(sample_dir / "src_rgb.png"),   src_rgb[:, :, ::-1])
        cv2.imwrite(str(sample_dir / "tgt_rgb.png"),   tgt_rgb[:, :, ::-1])
        np.save(str(sample_dir / "src_depth.npy"),     src_depth.astype(np.float16))
        np.save(str(sample_dir / "tgt_depth.npy"),     tgt_depth.astype(np.float16))
        np.save(str(sample_dir / "src_seg.npy"),       src_seg.astype(np.uint8))
        np.save(str(sample_dir / "tgt_seg.npy"),       tgt_seg.astype(np.uint8))
        np.save(str(sample_dir / "src_instance.npy"),  src_instance.astype(np.uint16))
        np.save(str(sample_dir / "tgt_instance.npy"),  tgt_instance.astype(np.uint16))

        with open(sample_dir / "camera.json", "w") as f:
            json.dump(camera_meta, f, indent=2)
        # actors.json LAST: resume counts a sample as finished by this file.
        with open(sample_dir / "actors.json", "w") as f:
            json.dump(actors_meta, f, indent=2)

        return str(sample_dir)

    def _enable_sync(self):
        """Synchronous mode + fixed step, remembering what to restore."""
        s = self.world.get_settings()
        self._orig_settings = (s.synchronous_mode, s.fixed_delta_seconds)
        s.synchronous_mode = True
        s.fixed_delta_seconds = self.cfg.sync_delta_seconds
        self.world.apply_settings(s)
        log.info(f"World set to synchronous mode (dt={self.cfg.sync_delta_seconds}s)")

    def _restore_settings(self):
        """Leave the server asynchronous again: a server left in synchronous
        mode with no client ticking it looks frozen to the next user.

        Called BEFORE the actors are destroyed (CARLA's generate_traffic.py
        order), and only ever on the Traffic Manager handle this process
        created: calling client.get_trafficmanager() afresh after the NPC
        vehicles were gone aborted the whole process on 0.9.16 / Windows."""
        if self._orig_settings is None:
            return
        try:
            s = self.world.get_settings()
            s.synchronous_mode, s.fixed_delta_seconds = self._orig_settings
            self.world.apply_settings(s)
            if self._tm is not None:
                self._tm.set_synchronous_mode(False)
        except Exception as e:
            log.warning(f"could not restore world settings (server down?): {e}")
        self._orig_settings = None

    def collect_dataset(self, num_samples: int = 5000,
                        num_npc_vehicles: Optional[int] = None,
                        num_npc_walkers:  Optional[int] = None,
                        town: Optional[str] = None,
                        weather: str = "keep",
                        weather_every: int = 200,
                        ticks_between: int = 4):
        """
        Collect until `num_samples` finished samples exist for this town
        (resumable: finished samples are counted, not redone).

        num_samples is the TOTAL for the town, so a wrapper can restart the
        simulator and call this again with the same number, or step the
        number up chunk by chunk after restarting the simulator.
        """
        self.connect(town)
        n_vehicles = self.cfg.num_npc_vehicles if num_npc_vehicles is None else num_npc_vehicles
        n_walkers  = self.cfg.num_npc_walkers  if num_npc_walkers  is None else num_npc_walkers

        npc_vehicles, npc_walkers, npc_controllers = [], [], []
        self._reject_counts = {}
        saved = 0
        try:
            self._enable_sync()
            # A freshly loaded world's nav mesh can need a few ticks before
            # get_random_location_from_navigation() works.
            for _ in range(5):
                self.world.tick()
            self._set_weather(weather)
            npc_vehicles = self._spawn_npc_vehicles(n_vehicles)
            npc_walkers, npc_controllers = self._spawn_npc_walkers(n_walkers)
            for _ in range(20):          # let traffic and walkers get moving
                self.world.tick()

            # Spawned once and reused via set_transform() (tens of thousands
            # of spawn/destroy calls crash CARLA's streaming layer).
            self._spawn_persistent_sensors()

            taken, saved = reserved_sample_ids(self.output_dir, self.town)
            next_id = 0
            if saved:
                log.info(f"Resume: {saved} finished {self.town} samples already on disk "
                         f"({len(taken) - saved} more names reserved by _quarantine/).")
            log.info(f"Collecting {self.town} up to {num_samples} samples in {self.output_dir}")

            todo = max(0, num_samples - saved)
            max_attempts = max(50, todo * 10)
            attempts = 0
            consecutive_errors = 0
            while saved < num_samples:
                attempts += 1
                if attempts > max_attempts:
                    log.warning(f"Too many rejected attempts ({attempts}); stopping. "
                                f"Rejections: {self._reject_counts}")
                    break
                if weather != "keep" and attempts % weather_every == 0:
                    self._set_weather(weather)
                for _ in range(ticks_between):   # let the crowd move on
                    self.world.tick()
                try:
                    while next_id in taken:
                        next_id += 1
                    path = self.collect_sample(next_id)
                    consecutive_errors = 0
                except RuntimeError as e:
                    # Nearly always an RPC timeout = server hung. Bail after a
                    # few so the wrapper can restart CARLA (resume makes that cheap).
                    consecutive_errors += 1
                    log.warning(f"collect_sample failed ({consecutive_errors}/8): {e}")
                    if consecutive_errors >= 8:
                        log.error("CARLA unresponsive 8x in a row -- aborting. "
                                  "Restart the simulator and re-run to resume.")
                        break
                    time.sleep(5.0)
                    continue

                if path is not None:
                    saved += 1
                    taken.add(next_id)
                    if saved % 100 == 0:
                        log.info(f"  {self.town}: {saved}/{num_samples} saved "
                                 f"(attempts {attempts}, rejections {self._reject_counts})")
                    if saved % 250 == 0:
                        gc.collect()
        except BaseException:
            # Logged HERE, before teardown: CARLA's client can abort() the
            # whole process inside the cleanup below, which would otherwise
            # swallow the exception that actually ended the run.
            log.exception("collection loop stopped by an exception")
            raise
        finally:
            self._restore_settings()
            for name, fn in (("sensor teardown", self._destroy_persistent_sensors),
                             ("NPC teardown", lambda: self._destroy_npcs(
                                 npc_vehicles, npc_walkers, npc_controllers))):
                try:
                    fn()
                except Exception as e:
                    log.warning(f"{name} failed (server likely down): {e}")

        log.info(f"Collection finished: {saved} {self.town} samples in {self.output_dir} "
                 f"| rejections: {self._reject_counts}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────────────────────────
class CARLADataset(Dataset):
    """
    Loads paired (source, target) CARLA samples.

    SPLITS. Town-prefixed datasets (<Town>_<id> directories, collector
    format 2) are split by TOWN -- Config.train_towns / val_towns /
    test_towns -- so validation and test scenes are never seen in training.
    Split "fresh" is Config.fresh_towns, the untouched test town: never part
    of train, and read only by the declared final evaluation.
    Un-prefixed legacy dirs mixed into such a dataset count as
    Config.legacy_town (Town10HD, a train town). A dataset with ONLY legacy
    dirs falls back to the old "first val_split of the sorted directories"
    split, which shares every camera location with training: fine for
    debugging, never for a claim (and it has no test split).

    LEGACY FIXES, applied at load time to files written before 2026-09-23
    (recognised by the absence of camera.json["sensor_fov"] / ["move"]):
      - semantic tags relabelled with the CARLA >= 0.9.14 table
        (CARLA_TAG_TO_SIMPLE -- the old table read walls as people and
        terrain as vehicles);
      - depth / seg / instance resampled from CARLA's default 90 deg onto the
        70 deg RGB grid (fov_resample -- only RGB was given a fov);
      - pitch converted from CARLA's + = UP to this code's + = DOWN
        (CameraMove.from_camera_json).
    The raw files are never modified.

    lean=True skips the TARGET-view depth/seg/instance maps, which only the
    GAN trainer and a few evaluations read.

    lean="cache" additionally skips the SOURCE depth/seg/instance maps and
    the actor metadata, returning zero placeholders of the right shapes (so
    batches still collate) and "src_maps_loaded": False. Those are read only
    by CoarseBatchBuilder.render_raw on a coarse-cache MISS, which then raises
    a named error rather than rendering from zeros. This is Sol's
    --lean_data for the ControlNet trainer (it let jobs skip staging the data
    tree), carried onto the 2026-09-23 layout: the conditioning's labels now
    come from the TARGET-view seg the cache stores, so unlike Sol's version
    it no longer needs src_seg either. src_rgb stays: the trainer takes the
    batch size and the sample grid's source column from it. Only valid once
    the coarse cache is warm, and never for the compositional trainer, which
    builds its actor tokens from the source maps every step.
    """

    def __init__(self, data_dir: str, cfg: Config = CFG,
                 split: str = "train", val_split: float = 0.10,
                 lean=False):
        if lean not in (False, True, "cache"):
            raise ValueError(f"lean must be False, True or 'cache', got {lean!r}")
        self.lean_cache = lean == "cache"
        from collections import Counter
        self.cfg = cfg
        self.split = split
        self.lean = lean
        # Config.source_geometry (2026-11-11): the SOURCE maps are the
        # estimators', read from the estimator cache (_load_estimated).
        self.estimated = getattr(cfg, "source_geometry", "gt") == "estimated"
        self._est_dir = None
        if self.estimated:
            if not getattr(cfg, "geometry_cache_dir", None):
                raise ValueError("Config.source_geometry = 'estimated' needs "
                                 "Config.geometry_cache_dir (enable_estimated_geometry sets both)")
            self._est_dir = estimator_cache_folder(cfg.geometry_cache_dir, cfg)

        dirs = sorted(d for d in Path(data_dir).iterdir()
                      if d.is_dir() and not d.name.startswith(("_", ".")))
        towns = {d.name: sample_town(d.name) for d in dirs}
        self.town_split = any(t is not None for t in towns.values())

        if self.town_split:
            n_legacy = sum(t is None for t in towns.values())
            if n_legacy:
                log.info(f"{n_legacy} un-prefixed legacy sample dirs -> town "
                         f"{cfg.legacy_town!r} (Config.legacy_town)")
                towns = {k: (v if v is not None else cfg.legacy_town)
                         for k, v in towns.items()}
            lists = {"train": set(cfg.train_towns), "val": set(cfg.val_towns),
                     "test": set(cfg.test_towns),
                     "fresh": set(getattr(cfg, "fresh_towns", ()))}
            if split not in lists:
                raise ValueError(f"split must be train/val/test/fresh, got {split!r}")
            self.samples = [d for d in dirs if towns[d.name] in lists[split]]
            if split == "train":
                known = set().union(*lists.values())
                extra = [d for d in dirs
                         if towns[d.name] is not None and towns[d.name] not in known]
                if extra:
                    log.warning(f"{len(extra)} samples come from towns in no split "
                                f"list ({sorted({towns[d.name] for d in extra})}) "
                                f"-- adding them to TRAIN")
                    self.samples += extra
            by_town = dict(Counter(towns[d.name] for d in self.samples))
            log.info(f"Dataset [{split}]: {len(self.samples)} samples | by town {by_town}")
        else:
            if split == "test":
                raise ValueError(
                    f"{data_dir} holds only legacy single-town samples, so it has "
                    f"no held-out test town. Collect Config.test_towns first.")
            n_val = max(1, int(len(dirs) * val_split))
            self.samples = dirs[n_val:] if split == "train" else dirs[:n_val]
            log.info(f"Dataset [{split}]: {len(self.samples)} samples (legacy split)")
            if split != "train":
                log.warning("LEGACY single-town split: these samples share camera "
                            "locations with the training set. Use for debugging, "
                            "not for held-out numbers.")

        self._town_of = {d.name: (towns[d.name] or "legacy") for d in self.samples}
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=[0.5, 0.5, 0.5],
                                     std=[0.5, 0.5, 0.5])

    def __len__(self):
        return len(self.samples)

    def _fit(self, arr: np.ndarray, interp: int) -> np.ndarray:
        W, H = self.cfg.image_w, self.cfg.image_h
        if arr.shape[:2] == (H, W):
            return arr
        return cv2.resize(arr, (W, H), interpolation=interp)

    def _load_image(self, path: Path) -> torch.Tensor:
        """Load image as (3, H, W) float tensor in [-1, 1]."""
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self._fit(img, cv2.INTER_AREA)
        t = self.to_tensor(img)           # [0, 1]
        return self.normalize(t)          # [-1, 1]

    def _load_depth(self, path: Path, src_fov: Optional[float]) -> torch.Tensor:
        """(1, H, W) float32 metres on the RGB pixel grid."""
        d = self._fit(np.load(str(path)).astype(np.float32), cv2.INTER_NEAREST)
        d = fov_resample(d, src_fov, self.cfg.fov_deg)
        d = np.clip(d, 0.1, 100.0)
        return torch.from_numpy(d).unsqueeze(0)

    def _load_seg(self, path: Path, src_fov: Optional[float]) -> torch.Tensor:
        """(1, H, W) int64 simple 0-7 labels on the RGB pixel grid."""
        s = self._fit(np.load(str(path)).astype(np.uint8), cv2.INTER_NEAREST)
        s = fov_resample(s, src_fov, self.cfg.fov_deg)
        return torch.from_numpy(carla_tags_to_simple(s)).unsqueeze(0)

    def _load_instance(self, path: Path, src_fov: Optional[float]) -> torch.Tensor:
        """
        Opaque per-instance labels as (1, H, W) int64, nearest-neighbour only
        so distinct ids never blend into a bogus intermediate id.
        """
        inst = self._fit(np.load(str(path)).astype(np.int32), cv2.INTER_NEAREST)
        inst = fov_resample(inst, src_fov, self.cfg.fov_deg)
        return torch.from_numpy(inst.astype(np.int64)).unsqueeze(0)

    def _load_estimated(self, name: str, src_rgb: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        (src_depth, src_seg, src_instance) from the ESTIMATORS for this
        sample's source photo, in the shapes and dtypes the ground-truth
        loaders return: the cached raw maps, put at the photo's scale by cfg's
        calibration (calibrate_estimated). Exactly the parse
        pipeline2_provenance._estimated_parse hands the evaluation.

        The labels are already the simple 0-7 ones and the instances are the
        estimators' own ids (0 off people and vehicles), so neither is remapped.
        A missing file is an error, not a reason to run the estimators here:
        this runs in DataLoader workers, once per sample per epoch.
        """
        f = self._est_dir / f"{name}.npz"
        if not f.exists():
            raise RuntimeError(
                f"estimator cache MISS for {name}: {f} is not there. Config.source_geometry "
                f"= 'estimated' reads the estimators' maps, it does not run them. Fill the "
                f"cache for this split first (pipeline2_provenance.py precompute_geometry "
                f"--geometry_cache {self.cfg.geometry_cache_dir}).")
        raw = read_estimator_cache(f, photo_sha1(photo_from_tensor(src_rgb)))
        if raw is None:
            raise RuntimeError(
                f"estimator cache {f} holds a DIFFERENT photo than {name}'s source image: "
                f"it was filled from another dataset with the same sample names (the amodal "
                f"collection restarts at 0), or the image was re-collected. Use a cache of "
                f"this dataset's own.")
        parsed = calibrate_estimated(raw, self.cfg)
        return (torch.from_numpy(np.asarray(parsed["depth_map"], np.float32)).unsqueeze(0),
                torch.from_numpy(np.asarray(parsed["label_map"]).astype(np.int64)).unsqueeze(0),
                torch.from_numpy(np.asarray(parsed["instance_map"]).astype(np.int64)).unsqueeze(0))

    def _load_camera(self, path: Path) -> dict:
        with open(str(path)) as f:
            return json.load(f)

    def _load_actors(self, path: Path) -> list:
        if not path.exists():
            return []
        with open(str(path)) as f:
            return json.load(f)

    def _aux_fov(self, camera: dict) -> Optional[float]:
        """FOV the depth/seg/instance maps were captured at, or None when they
        already share the RGB grid."""
        sfov = camera.get("sensor_fov")
        if sfov is None:
            return self.cfg.legacy_aux_fov_deg if self.cfg.legacy_fov_fix else None
        rgb = float(sfov.get("rgb", self.cfg.fov_deg))
        if abs(rgb - self.cfg.fov_deg) > 1e-3:
            raise ValueError(f"RGB was captured at fov {rgb} but Config.fov_deg is "
                             f"{self.cfg.fov_deg}; intrinsics would be wrong.")
        aux = float(sfov.get("depth", rgb))
        return None if abs(aux - rgb) < 1e-3 else aux

    def __getitem__(self, idx: int) -> dict:
        sample_dir = self.samples[idx]
        camera   = self._load_camera(sample_dir / "camera.json")
        aux_fov  = self._aux_fov(camera)

        src_rgb   = self._load_image(sample_dir / "src_rgb.png")
        tgt_rgb   = self._load_image(sample_dir / "tgt_rgb.png")
        if self.lean_cache:
            # Placeholders; see the class docstring. render_raw refuses them.
            h, w = src_rgb.shape[-2:]
            src_depth = torch.zeros(1, h, w, dtype=torch.float32)
            src_seg = torch.zeros(1, h, w, dtype=torch.long)
            src_instance = torch.zeros_like(src_seg)
        elif self.estimated:
            src_depth, src_seg, src_instance = self._load_estimated(sample_dir.name, src_rgb)
        else:
            src_depth = self._load_depth(sample_dir / "src_depth.npy", aux_fov)
            src_seg   = self._load_seg(sample_dir / "src_seg.npy", aux_fov)

            # Datasets collected before v2 have no instance maps; fall back to
            # all-zero so they still load (without the per-instance losses).
            src_inst_path = sample_dir / "src_instance.npy"
            src_instance = (self._load_instance(src_inst_path, aux_fov)
                            if src_inst_path.exists() else torch.zeros_like(src_seg))

        move = CameraMove.from_camera_json(camera)
        intrinsics = camera["intrinsics"]
        K = torch.tensor([
            [intrinsics["fx"], 0.0,             intrinsics["cx"]],
            [0.0,             intrinsics["fy"], intrinsics["cy"]],
            [0.0,             0.0,              1.0             ],
        ], dtype=torch.float32)

        out = {
            "src_rgb":      src_rgb,      # (3, H, W) [-1, 1]
            "tgt_rgb":      tgt_rgb,      # (3, H, W) [-1, 1]  <- ground truth
            "src_depth":    src_depth,    # (1, H, W) metres, RGB grid
            "src_seg":      src_seg,      # (1, H, W) int64 simple 0-7 labels
            "src_instance": src_instance, # (1, H, W) int64 opaque labels
            # (DELTA_DIM,) CameraMove.encode -- decode with CameraMove.decode.
            "delta":        move.encode(self.cfg),
            "move_type":    move.move_type,
            "town":         self._town_of[sample_dir.name],
            "K":            K,
            "sample_id":    idx,
            # Stable per-sample key (the directory name) independent of index,
            # split or shuffle -- keys the coarse-render and VAE-latent caches.
            "sample_name":  sample_dir.name,
            # JSON string so the default collate_fn batches it as a list of
            # strings without a custom collate for variable-length actor lists.
            "actors_meta_json": ("[]" if self.lean_cache else
                                 json.dumps(self._load_actors(sample_dir / "actors.json"))),
            # False = the source maps above are placeholders (lean="cache").
            "src_maps_loaded": not self.lean_cache,
        }
        if not self.lean:
            out["tgt_depth"] = self._load_depth(sample_dir / "tgt_depth.npy", aux_fov)
            out["tgt_seg"]   = self._load_seg(sample_dir / "tgt_seg.npy", aux_fov)
            tgt_inst_path = sample_dir / "tgt_instance.npy"
            out["tgt_instance"] = (self._load_instance(tgt_inst_path, aux_fov)
                                   if tgt_inst_path.exists()
                                   else torch.zeros_like(out["tgt_seg"]))
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  SCENE PARSER
# ─────────────────────────────────────────────────────────────────────────────
class SceneParser:
    """
    Parses a single input image into per-pixel (depth, label, instance_id,
    confidence) representation.

    CARLA samples use the ground-truth depth / semantic / instance maps.
    Real photos go through a METRIC monocular depth model
    (Config.depth_model_id) and Mask2Former panoptic segmentation
    (Config.seg_model_id).

    Three real-photo bugs fixed 2026-09-23:
      - depth came from the HF pipeline's "depth" field, a min-max normalised
        0-255 preview of RELATIVE inverse depth, and was used as metres (so it
        was inverted and unscaled). Now: result["predicted_depth"] of a metric
        model, in metres.
      - the Cityscapes -> simple table mixed labelIds with the trainIds the
        model outputs (road came out as "other", fences as vegetation...).
        Now keyed by the model's own class NAMES (config.id2label).
      - instances were keyed on segments_info["isthing"], a field the HF
        panoptic post-processor never emits, so no real photo ever produced a
        person or vehicle instance. Now every person/vehicle segment is one.

    Real-photo back-projection assumes the photo has Config.fov_deg; a metric
    depth model's scale is only as right as that assumption. Its scale also
    follows the camera height it assumes: Config.real_camera_height_m
    rescales predicted depth to a known height (scale_to_camera_height).
    """

    # Mask2Former-Cityscapes class names (normalised: lower case, spaces).
    CITYSCAPES_NAME_TO_SIMPLE = {
        "person": 1, "rider": 1,
        "car": 2, "truck": 2, "bus": 2, "train": 2,
        "motorcycle": 2, "bicycle": 2,
        "road": 3,
        "sidewalk": 4,
        "building": 5, "wall": 5, "fence": 5, "pole": 5,
        "traffic light": 5, "traffic sign": 5,
        "vegetation": 6, "terrain": 6,
        "sky": 7,
    }

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg
        self._depth_model = None
        self._seg_model   = None
        # Other depth checkpoints a parse asked for by name (parse's
        # depth_model, 2026-11-10: the cross-fitted fine-tunes), each loaded
        # once. _depth_model stays Config.depth_model_id's. The same for the
        # segmenter (2026-11-16, parse's seg_model): (processor, model, the
        # class -> simple-label table) per checkpoint.
        self._depth_models: Dict[str, object] = {}
        self._seg_models: Dict[str, tuple] = {}

    def _model_unavailable(self, what: str, err: Exception) -> str:
        """Dummy estimators only on explicit opt-in: a silent placeholder
        depth or segmentation produces confident garbage downstream."""
        if not self.cfg.allow_dummy_parsers:
            raise RuntimeError(
                f"Could not load the {what} model ({err}). On a cluster node "
                f"without internet, pre-download it into the HF cache from a "
                f"login node. Set Config.allow_dummy_parsers=True only for "
                f"smoke tests.") from err
        log.warning(f"Could not load the {what} model: {err}. Using a DUMMY "
                    f"placeholder (allow_dummy_parsers=True).")
        return "dummy"

    def _lazy_load_depth_model(self, model_id: Optional[str] = None):
        """Load a metric depth model on first use: Config.depth_model_id, or
        `model_id` (an HF id or a local checkpoint folder) when given and
        different. Returns it."""
        own = model_id is None or model_id == self.cfg.depth_model_id
        name = self.cfg.depth_model_id if own else model_id
        have = self._depth_model if own else self._depth_models.get(name)
        if have is not None:
            return have
        try:
            from transformers import pipeline as hf_pipeline
            model = hf_pipeline(
                task="depth-estimation",
                model=name,
                device=0 if self.cfg.device == "cuda" else -1
            )
        except Exception as e:
            model = self._model_unavailable("depth", e)
        if not isinstance(model, str):              # "dummy" (allow_dummy_parsers)
            kind = getattr(model.model.config, "depth_estimation_type", None)
            if kind != "metric":
                raise ValueError(
                    f"{name} predicts {kind or 'relative'} depth, "
                    f"not metres. The coarse renderer back-projects depth as metric "
                    f"Z, so use a metric checkpoint (e.g. "
                    f"depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf).")
            log.info(f"Loaded metric depth model {name}")
        if own:
            self._depth_model = model
        else:
            self._depth_models[name] = model
        return model

    def _lazy_load_seg_model(self, model_id: Optional[str] = None):
        """Load Mask2Former on first use: Config.seg_model_id, or `model_id`
        (an HF id or a local checkpoint folder: finetune_seg.py's folds) when
        given and different. Returns (processor, model, class -> simple label),
        model "dummy" under allow_dummy_parsers."""
        own = model_id is None or model_id == self.cfg.seg_model_id
        if own and self._seg_model is not None:
            return (getattr(self, "_seg_processor", None), self._seg_model,
                    getattr(self, "_seg_id_to_simple", {}))
        if not own and model_id in self._seg_models:
            return self._seg_models[model_id]
        model_name = self.cfg.seg_model_id if own else model_id
        try:
            from transformers import (
                Mask2FormerForUniversalSegmentation,
                AutoImageProcessor
            )
            processor = AutoImageProcessor.from_pretrained(model_name)
            model = Mask2FormerForUniversalSegmentation.from_pretrained(
                model_name
            ).to(self.cfg.device)
            model.eval()
        except Exception as e:
            model, processor, table = self._model_unavailable("segmentation", e), None, {}
        else:
            id2label = model.config.id2label
            table = self.class_id_map(id2label)
            unmapped = sorted(str(n) for k, n in id2label.items() if table[int(k)] == 0)
            log.info(f"Loaded {model_name}"
                     + (f" (classes mapped to 'other': {unmapped})" if unmapped else ""))
        if own:
            self._seg_processor, self._seg_model, self._seg_id_to_simple = processor, model, table
        else:
            self._seg_models[model_name] = (processor, model, table)
        return processor, model, table

    @classmethod
    def class_id_map(cls, id2label: dict) -> Dict[int, int]:
        """Model class id -> simple label, resolved from the model's own class
        names (never from hard-coded ids)."""
        out = {}
        for k, name in id2label.items():
            norm = str(name).lower().replace("_", " ").replace("-", " ").strip()
            out[int(k)] = cls.CITYSCAPES_NAME_TO_SIMPLE.get(norm, 0)
        return out

    def estimate_depth(self, image_np: np.ndarray, model_id: Optional[str] = None) -> np.ndarray:
        """
        Metric depth (planar Z, metres) for a HxWx3 RGB image, HxW float32.
        model_id: another checkpoint than Config.depth_model_id (2026-11-10).
        """
        model = self._lazy_load_depth_model(model_id)
        h, w = image_np.shape[:2]

        if isinstance(model, str) and model == "dummy":
            y_coords = np.linspace(1.0, 50.0, h)[:, None]
            return np.tile(y_coords, (1, w)).astype(np.float32)

        from PIL import Image as PILImage
        result = model(PILImage.fromarray(image_np))
        pred = result["predicted_depth"]
        pred = (pred.detach().float().cpu().numpy() if torch.is_tensor(pred)
                else np.asarray(pred, dtype=np.float32))
        pred = np.squeeze(pred).astype(np.float32)
        # Recent transformers resize predicted_depth to the input size; older
        # ones return it at the model's working resolution.
        if pred.shape != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(pred, 0.1, 100.0)

    def scale_to_camera_height(self, depth_map: np.ndarray, label_map: np.ndarray,
                               height_m: float) -> Tuple[np.ndarray, dict]:
        """
        Rescale PREDICTED metric depth so the ground plane fitted to its
        road/sidewalk pixels (fit_ground_plane) lies height_m below the
        camera. Scaling depth scales every back-projected point, so the
        plane's distance from the camera scales by the same factor.

        Leaves the depth unscaled (with a warning) when there is no plausible
        ground -- too little road/sidewalk, or a camera tilted more than
        ~17 deg -- or when the implied factor is outside 0.25-4x, which means
        the fit found something other than the ground.
        Returns (depth, {"depth_scale", "camera_height_est_m"}).
        """
        info = {"depth_scale": 1.0, "camera_height_est_m": None}
        est = self.ground_height(depth_map, label_map)
        if est is None:
            log.warning(f"camera-height calibration: no plausible ground plane "
                        f"({int(np.isin(label_map, SIMPLE_GROUND_LABELS).sum())} road/sidewalk "
                        f"px, or the camera is tilted > ~17 deg) -- depth left at the "
                        f"model's scale")
            return depth_map, info
        scale = height_m / est
        info["camera_height_est_m"] = round(est, 3)
        if not 0.25 <= scale <= 4.0:
            log.warning(f"camera-height calibration: the fitted ground is {est:.2f} m "
                        f"below the camera, a x{scale:.2f} rescale to {height_m} m -- "
                        f"implausible, depth left at the model's scale")
            return depth_map, info
        info["depth_scale"] = round(scale, 4)
        log.info(f"camera-height calibration: ground {est:.2f} m below the camera in "
                 f"the predicted depth -> depth x{scale:.3f} for {height_m} m")
        return np.clip(depth_map * scale, 0.1, 100.0).astype(np.float32), info

    def ground_height(self, depth_map: np.ndarray, label_map: np.ndarray) -> Optional[float]:
        """The ground plane's distance below the camera, in the depth map's
        metres: fit_ground_plane on the back-projected road/sidewalk pixels.
        None when there is no plausible ground. On ground-truth depth this is
        the camera's true height (inspect_geometry's 'known height' oracle)."""
        h, w = depth_map.shape
        f = (w / 2.0) / math.tan(math.radians(self.cfg.fov_deg / 2.0))
        ys, xs = np.nonzero(np.isin(label_map, SIMPLE_GROUND_LABELS))
        z = depth_map[ys, xs].astype(np.float64)
        pts = np.column_stack([(xs - w / 2.0) * z / f, (ys - h / 2.0) * z / f, z])
        plane = fit_ground_plane({"point_cloud": pts, "labels": label_map[ys, xs]})
        if plane is None:
            return None
        a, b, c = plane
        return float(c / math.sqrt(1.0 + a * a + b * b))

    def calibrate_depth(self, depth_map: np.ndarray, label_map: np.ndarray,
                        instance_map: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
        """
        PREDICTED depth at the photo's scale, by the first configured method
        that finds something to measure (Config.real_camera_height_m, then
        real_depth_ruler_m, then real_depth_global_scale). With none
        configured the depth is returned as it is.
        Returns (depth, {"depth_scale": the factor applied, "camera_height_est_m",
        "depth_calibration": none / height / ruler / global, "ruler_people":
        how many people the ruler measured}).
        """
        cfg = self.cfg
        info = {"depth_scale": 1.0, "camera_height_est_m": None,
                "depth_calibration": "none", "ruler_people": 0}
        if cfg.real_camera_height_m:
            out, h = self.scale_to_camera_height(depth_map, label_map, cfg.real_camera_height_m)
            info.update(h)
            if out is not depth_map:             # a new array only when it rescaled
                info["depth_calibration"] = "height"
                return out, info
        if cfg.real_depth_ruler_m and instance_map is not None:
            hs = ruler_heights(depth_map, label_map, instance_map, cfg.focal_length)
            info["ruler_people"] = len(hs)
            if hs:
                scale = float(cfg.real_depth_ruler_m) / float(np.median(hs))
                if 0.25 <= scale <= 4.0:
                    info.update(depth_scale=round(scale, 4), depth_calibration="ruler")
                    return np.clip(depth_map * scale, 0.1, 100.0).astype(np.float32), info
        if cfg.real_depth_global_scale:
            scale = 1.0 / float(cfg.real_depth_global_scale)
            info.update(depth_scale=round(scale, 4), depth_calibration="global")
            return np.clip(depth_map * scale, 0.1, 100.0).astype(np.float32), info
        return depth_map, info

    def segment(self, image_np: np.ndarray, model_id: Optional[str] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run panoptic segmentation, with Config.seg_model_id or another
        checkpoint (`model_id`: a cross-fitted fine-tune, crossfit_seg_model).
        Returns:
          label_map:    HxW int32  simple 0-7 labels
          instance_map: HxW int32  one id per person/vehicle segment, 0 elsewhere
        """
        processor, model, table = self._lazy_load_seg_model(model_id)
        h, w = image_np.shape[:2]

        if model == "dummy":
            label_map    = np.zeros((h, w), dtype=np.int32)
            instance_map = np.zeros((h, w), dtype=np.int32)
            label_map[int(h*0.75):, :]  = 3    # road
            label_map[:int(h*0.15), :]  = 7    # sky
            return label_map, instance_map

        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(image_np)
        inputs  = processor(images=pil_img, return_tensors="pt")
        inputs  = {k: v.to(self.cfg.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        result = processor.post_process_panoptic_segmentation(
            outputs,
            target_sizes=[(h, w)]
        )[0]

        seg_map = result["segmentation"].cpu().numpy()   # HxW segment ids
        label_map    = np.zeros((h, w), dtype=np.int32)
        instance_map = np.zeros((h, w), dtype=np.int32)

        inst_counter = 1
        for seg_info in result["segments_info"]:
            mask   = (seg_map == seg_info["id"])
            simple = table.get(int(seg_info["label_id"]), 0)
            label_map[mask] = simple
            if simple in (1, 2):          # each person/vehicle segment is an instance
                instance_map[mask] = inst_counter
                inst_counter += 1

        return label_map, instance_map

    def parse(self, image_np: np.ndarray,
              gt_depth:    Optional[np.ndarray] = None,
              gt_seg:      Optional[np.ndarray] = None,
              gt_instance: Optional[np.ndarray] = None,
              gt_seg_is_simple: bool = False,
              calibrate: bool = True,
              depth_model: Optional[str] = None,
              seg_model: Optional[str] = None
              ) -> dict:
        """
        Full scene parsing.
        If GT data is provided (training on CARLA), use it directly.
        Otherwise run estimator models.

        Args:
          gt_instance: optional (H, W) per-actor instance-ID map from
            CARLA's instance-segmentation sensor. When given, it is used
            directly as ground-truth instance identity -- this is what keeps
            two adjacent same-class objects (e.g. a crowd of pedestrians)
            separate. When absent, falls back to connected components, which
            WILL fuse touching same-class objects.
          gt_seg_is_simple: True if gt_seg is ALREADY in the simple 0-7
            scheme (anything out of a CARLADataset batch is); False means raw
            CARLA semantic tags, remapped with carla_tags_to_simple.
          calibrate: False returns predicted depth at the model's own scale
            and no depth_edges -- the raw maps pipeline2_provenance caches
            and calibrates on load (2026-11-01).
          depth_model: the depth checkpoint to predict with instead of
            Config.depth_model_id (2026-11-10: a cross-fitted fine-tune,
            crossfit_depth_model). Predicted depth only.
          seg_model: the same for the segmenter (2026-11-16,
            crossfit_seg_model). Estimated labels only.

        Returns dict with keys:
          depth_map:    (H, W) float32  metric depth in metres
          label_map:    (H, W) int32    simple 0-7 label
          instance_map: (H, W) int32    instance id, 0 = not an actor
          confidence:   (H, W) float32  per-pixel depth confidence [0, 1]
          depth_scale:  float  factor applied by the camera-height
                        calibration (1.0 = none; GT depth is never scaled)
          camera_height_est_m: the ground's distance below the camera in
                        the UNSCALED predicted depth, or None
        """
        # Depth
        if gt_depth is not None:
            depth_map = gt_depth.astype(np.float32)
        elif depth_model is None:
            depth_map = self.estimate_depth(image_np)
        else:
            depth_map = self.estimate_depth(image_np, depth_model)

        # Segmentation
        if gt_seg is not None:
            if gt_seg_is_simple:
                label_map = gt_seg.astype(np.int32)
            else:
                label_map = carla_tags_to_simple(gt_seg).astype(np.int32)

            thing_mask = (label_map == 1) | (label_map == 2)   # person, vehicle

            if gt_instance is not None:
                instance_map = np.where(thing_mask,
                                         gt_instance.astype(np.int32), 0)
            else:
                instance_map = np.zeros_like(label_map)
                inst_counter = 1
                for thing_label in [1, 2]:  # person, vehicle
                    cls_mask = (label_map == thing_label)
                    labeled, n_comps = ndimage.label(cls_mask)
                    for i in range(1, n_comps + 1):
                        instance_map[labeled == i] = inst_counter
                        inst_counter += 1
        elif seg_model is None:
            label_map, instance_map = self.segment(image_np)
        else:
            label_map, instance_map = self.segment(image_np, seg_model)

        # Predicted depth only: put it at the photo's scale (see
        # Config.real_camera_height_m and calibrate_depth). Needs the labels,
        # so it runs here.
        calib = {"depth_scale": 1.0, "camera_height_est_m": None}
        if gt_depth is None and calibrate:
            depth_map, calib = self.calibrate_depth(depth_map, label_map, instance_map)

        # Confidence: lower at depth discontinuities
        depth_grad = np.gradient(depth_map)
        grad_mag   = np.sqrt(depth_grad[0]**2 + depth_grad[1]**2)
        confidence = 1.0 / (1.0 + grad_mag / (depth_map + 1e-6))
        confidence = confidence.astype(np.float32)

        out = {
            "depth_map":    depth_map,
            "label_map":    label_map,
            "instance_map": instance_map,
            "confidence":   confidence,
            **calib,
        }
        if gt_depth is None:
            out["depth_predicted"] = True      # what the proxy cut's margins follow
        # Predicted depth only: the pixels left out of the lift (see
        # Config.real_depth_edge_tau), found on the calibrated depth.
        if gt_depth is None and calibrate and self.cfg.real_depth_edge_tau:
            out["depth_edges"] = depth_edges(depth_map, self.cfg.real_depth_edge_tau)
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  PERSON MODULE
# ─────────────────────────────────────────────────────────────────────────────
class PersonModule:
    """
    Lifts each detected person into a 3D representation.
    Uses a simplified SMPL-proxy (bounding box billboard + depth) for the
    training stage. Full SMPL integration via 4DHumans is straightforward
    to plug in once the pipeline is running.
    """

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg

    def extract_instances(self, parsed: dict, image_np: np.ndarray,
                           actors_meta: Optional[list] = None) -> list:
        """
        Extract all person instances from the scene parse result.

        Args:
          actors_meta: optional CARLA actor list (training only), and
            only usable when parsed["instance_map"] values are actually
            carla.Actor.id — NOT true for stock CARLA (see
            Config.instance_ids_match_actor_ids; both Pipeline2.run and
            Trainer._build_coarse_batch pass None here unless that flag
            is set). When it IS usable, each instance's true height is
            looked up instead of estimated from pixels+depth, which is
            strictly better (a single monocular depth/pixel estimate is
            noisy; the sim ground truth isn't) — otherwise this falls
            back to the pixel+depth estimate below for every instance.

        Returns list of person dicts.
        """
        persons = []
        label_map    = parsed["label_map"]
        instance_map = parsed["instance_map"]
        depth_map    = parsed["depth_map"]

        actors_by_id = {}
        if actors_meta:
            actors_by_id = {int(a["id"]): a for a in actors_meta
                            if a.get("type") == "person"}

        person_pixels = (label_map == 1)   # label 1 = person
        instance_ids  = np.unique(instance_map[person_pixels])
        instance_ids  = instance_ids[instance_ids > 0]

        for inst_id in instance_ids:
            mask = (instance_map == inst_id) & person_pixels
            if mask.sum() < 100:   # skip tiny detections
                continue

            # 2D bounding box
            ys, xs = np.where(mask)
            y_min, y_max = ys.min(), ys.max()
            x_min, x_max = xs.min(), xs.max()

            # Depth: median over the mask, off any depth edge (actor_depth)
            median_depth = actor_depth(depth_map, mask, parsed.get("depth_edges"))

            # Estimate 3D position of person centroid
            u_c = (x_min + x_max) / 2.0
            v_c = (y_min + y_max) / 2.0
            X = (u_c - self.cfg.cx) * median_depth / self.cfg.focal_length
            Y = (v_c - self.cfg.cy) * median_depth / self.cfg.focal_length
            Z = median_depth

            matched_actor = actors_by_id.get(int(inst_id))
            if matched_actor is not None and "extent" in matched_actor:
                # CARLA bounding-box extent is a half-extent; z is up.
                est_height = max(0.5, min(2.5, 2.0 * matched_actor["extent"][2]))
            else:
                # Estimate height in metres from pixel height and depth
                pixel_height = y_max - y_min
                est_height   = pixel_height * median_depth / self.cfg.focal_length
                est_height   = max(0.5, min(2.5, est_height))  # clamp to human range

            # Extract person crop for texture
            crop = image_np[y_min:y_max+1, x_min:x_max+1].copy()

            persons.append({
                "instance_id": int(inst_id),
                "mask":        mask,
                "bbox":        (x_min, y_min, x_max, y_max),
                "depth_m":     median_depth,
                "position_3d": np.array([X, Y, Z], dtype=np.float32),
                "height_m":    est_height,
                "width_m":     est_height * 0.35,    # typical aspect ratio
                "crop":        crop,
                "type":        "person",
            })

        if persons and getattr(self.cfg, "amodal_completer", None):
            # The amodal front-end (Config.amodal_completer): each person the
            # completer finds partly hidden gets person["amodal"] -- the whole
            # body's box, texture and mask -- which build_3d_proxy spans the
            # billboard over. All of this frame's people in one forward pass.
            from amodal_completer import get_completer
            comp = get_completer(self.cfg.amodal_completer,
                                 getattr(self.cfg, "amodal_completer_tag", "") or None)
            done = comp.complete(image_np, depth_map,
                                 [(p["mask"], p["depth_m"]) for p in persons],
                                 self.cfg.focal_length)
            for p, a in zip(persons, done):
                if a is not None:
                    p["amodal"] = a

        return persons

    def build_3d_proxy(self, person: dict) -> dict:
        """
        Camera-facing billboard proxy: a vertical rectangle at the person's
        median depth spanning exactly their SOURCE-view box, textured with the
        box crop at native resolution and cut out by the person's own mask
        (alpha). A zero camera move therefore puts every person pixel back
        where it came from, and the non-person pixels of the box (background
        between the legs, beside the arms) are left to the point cloud at
        their true depth instead of being pasted at the person's.

        Until 2026-09-23 the rectangle was 0.35 x height_m wide whatever the
        box's real shape, and was textured with the whole box -- background
        included -- resized to 64x128, so even a zero move distorted people.
        (height_m / width_m remain on the person dict as size estimates.)
        In production: replace with an SMPL mesh (4DHumans).

        With the amodal front-end (person["amodal"], set by extract_instances
        under Config.amodal_completer) the rectangle spans the WHOLE body's box
        instead, textured with the photo where visible and the completion where
        hidden, and cut out by the whole-body mask; "completed" (texture space)
        marks the hidden part for the renderer's provenance map. Same depth,
        same pixel convention, so the visible pixels land exactly as before.
        """
        am = person.get("amodal")
        if am is not None:
            ax0, ay0, ax1, ay1 = (int(v) for v in am["box"])      # exclusive
            x0, y0, x1, y1 = ax0, ay0, ax1 - 1, ay1 - 1           # this function's inclusive box
        else:
            x0, y0, x1, y1 = (int(v) for v in person["bbox"])
        d = float(person["depth_m"])
        f, cx, cy = self.cfg.focal_length, self.cfg.cx, self.cfg.cy

        # Pixel i covers [i - 0.5, i + 0.5] in this file's projection
        # convention (back-projection uses the integer pixel index). Y is
        # DOWN, so the top edge (head) has the smaller Y.
        Xl, Xr = (x0 - 0.5 - cx) * d / f, (x1 + 0.5 - cx) * d / f
        Yt, Yb = (y0 - 0.5 - cy) * d / f, (y1 + 0.5 - cy) * d / f
        vertices = np.array([
            [Xl, Yt, d],   # top-left
            [Xr, Yt, d],   # top-right
            [Xr, Yb, d],   # bottom-right
            [Xl, Yb, d],   # bottom-left
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        uvs = np.array([
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ], dtype=np.float32)

        completed = None
        if am is not None:
            texture, alpha, completed = am["texture"], am["alpha"], am["hidden"]
        else:
            texture = person["crop"]
            alpha = person["mask"][y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
        if texture.size == 0 or alpha.shape != texture.shape[:2]:
            texture = np.zeros((1, 1, 3), dtype=np.uint8)
            alpha = np.zeros((1, 1), dtype=np.uint8)
            completed = None

        return {
            "vertices":    vertices,
            "faces":       faces,
            "uvs":         uvs,
            "texture":     texture,
            "alpha":       alpha,
            "completed":   completed,
            "type":        "person_billboard",
            "instance_id": person["instance_id"],
            "depth_m":     person["depth_m"],
            "position_3d": person["position_3d"],
        }


# ─────────────────────────────────────────────────────────────────────────────
#  VEHICLE MODULE
# ─────────────────────────────────────────────────────────────────────────────
class VehicleLibrary:
    """
    CAD mesh library for vehicles using trimesh.

    Two modes:
      1. Procedural (default) — generates watertight box-based meshes via
         trimesh.creation for each vehicle category with slight shape variations.
         Ready to use with no external data.

      2. File-based (production) — loads real mesh files (.obj / .glb / .ply)
         from a local ShapeNet or Objaverse directory using trimesh.load().
         Set shapenet_root in Config to activate.

    The interface (get_candidates) is identical in both modes so the rest of
    the pipeline does not need to change.
    """

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg
        # Optional: path to a local ShapeNet-style mesh directory.
        # Structure expected: <shapenet_root>/<category>/<mesh_id>/model.obj
        self.shapenet_root = getattr(cfg, "shapenet_root", None)

    # ── Trimesh helpers ───────────────────────────────────────────────────────

    def _make_box_mesh(self, length: float, width: float,
                       height: float) -> trimesh.Trimesh:
        """
        Create a watertight box mesh using trimesh.creation.box().
        Dimensions: long axis = X (length), depth = Z (width), up = Y (height).
        The mesh is centred at the origin.
        """
        # trimesh.creation.box takes extents = (x, y, z)
        mesh = trimesh.creation.box(extents=(length, height, width))
        # A box centred at the origin is symmetric, so Y-up vs. Y-down
        # doesn't matter here — but it DOES matter once boxes get offset
        # and stacked (see _make_vehicle_mesh, which is Y-down like the
        # rest of this file, not Y-up).
        return mesh

    def _make_vehicle_mesh(self, category: str,
                            h: float, w: float, l: float) -> trimesh.Trimesh:
        """
        Build a slightly more realistic vehicle proxy mesh using trimesh
        by combining a main body box with a cabin box on top.
        Still procedural — no external files needed.

        The stacking below is written Y-up (larger Y = higher — the
        natural way to reason about "cabin sits on top of body"), then
        flipped to Y-down once at the end. Y-down is what every other
        camera-space quantity in this file uses (PersonModule,
        CoarseRenderer, and this class's own _align_mesh / ground-plane
        fit all back-project via Y=(v-cy)*depth/focal, where v is the
        image row — increasing downward). These vertices become camera-
        space coordinates directly once _align_mesh translates the
        mesh's centroid to the vehicle's real position; without the
        flip, the cabin/roof would sit at a LARGER camera-Y (further
        down the rendered image) than the body/wheels — every
        procedurally-built vehicle would render upside-down. A
        symmetric single box (motorcycle/bicycle/bus, below) is
        unaffected by the flip since it's centred on Y=0 either way —
        only the asymmetric body+cabin stack actually depends on it.
        """
        if category in ("motorcycle", "bicycle"):
            # Single thin box for two-wheelers
            mesh = self._make_box_mesh(l, w, h)
        elif category == "bus":
            # Single tall rectangular box
            mesh = self._make_box_mesh(l, w, h)
        else:
            # Cars, SUVs, trucks: body + cabin stacked
            body_h   = h * 0.55
            cabin_h  = h * 0.45
            body_l   = l
            cabin_l  = l * 0.55
            cabin_w  = w * 0.90

            body  = self._make_box_mesh(body_l, w, body_h)
            cabin = self._make_box_mesh(cabin_l, cabin_w, cabin_h)

            # Shift body down so its top is at Y=0, cabin sits on top
            # (Y-up at this point — flipped to Y-down below)
            body_tf = np.eye(4)
            body_tf[1, 3] = -body_h / 2.0
            body.apply_transform(body_tf)

            cabin_tf = np.eye(4)
            cabin_tf[1, 3] = cabin_h / 2.0
            cabin.apply_transform(cabin_tf)

            # Merge into one mesh
            mesh = trimesh.util.concatenate([body, cabin])
            # Re-centre so bottom sits at Y = -h/2 (still Y-up)
            mesh.apply_translation([0.0, -h / 2.0, 0.0])

        # Y-up -> Y-down, see docstring above.
        mesh.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
        return mesh

    def _trimesh_to_dict(self, mesh: trimesh.Trimesh,
                          category: str,
                          h: float, w: float, l: float,
                          candidate_id: int) -> dict:
        """Convert a trimesh.Trimesh to the dict format used by the pipeline."""
        return {
            "vertices":     mesh.vertices.astype(np.float32),
            "faces":        mesh.faces.astype(np.int32),
            "category":     category,
            "dims":         (h, w, l),
            "candidate_id": candidate_id,
            "trimesh_obj":  mesh,          # keep full object for advanced ops
        }

    # ── ShapeNet file loading (production mode) ───────────────────────────────

    def _load_shapenet_candidates(self, category: str,
                                   n: int) -> list:
        """
        Load up to n mesh files from a local ShapeNet directory using
        trimesh.load(). Falls back to procedural if files are unavailable.

        Expected directory layout:
          <shapenet_root>/<category>/
              <id_0>/model.obj
              <id_1>/model.obj
              ...
        """
        cat_dir = Path(self.shapenet_root) / category
        if not cat_dir.exists():
            log.warning(f"ShapeNet dir not found for '{category}': {cat_dir}. "
                        f"Falling back to procedural meshes.")
            return []

        mesh_files = sorted(cat_dir.rglob("model.obj"))[:n * 3]
        if not mesh_files:
            # Also try .glb and .ply
            mesh_files = sorted(cat_dir.rglob("*.glb"))[:n * 3]
        if not mesh_files:
            mesh_files = sorted(cat_dir.rglob("*.ply"))[:n * 3]

        if not mesh_files:
            log.warning(f"No mesh files found in {cat_dir}. "
                        f"Falling back to procedural meshes.")
            return []

        base_h, base_w, base_l = self.cfg.vehicle_dims.get(
            category, (1.45, 1.80, 4.50)
        )
        candidates = []
        for i, mf in enumerate(mesh_files[:n]):
            try:
                loaded = trimesh.load(str(mf), force="mesh")

                # Normalise: centre at origin, scale to known dimensions
                loaded.apply_translation(-loaded.centroid)
                extents = loaded.extents   # (x, y, z)
                if extents.min() < 1e-6:
                    continue
                # Scale so longest axis = vehicle length
                scale_factor = base_l / extents.max()
                loaded.apply_scale(scale_factor)

                candidates.append(
                    self._trimesh_to_dict(loaded, category,
                                          base_h, base_w, base_l, i)
                )
                log.debug(f"Loaded ShapeNet mesh: {mf.name}")
            except Exception as e:
                log.debug(f"Could not load {mf}: {e}")

        return candidates

    # ── Public interface ──────────────────────────────────────────────────────

    def get_candidates(self, category: str, aspect_ratio: float,
                       n: int = 5) -> list:
        """
        Return up to n mesh candidates for the given vehicle category.

        If shapenet_root is configured and contains meshes for this category,
        those are returned (trimesh.load). Otherwise, procedural box meshes
        generated with trimesh.creation are returned.

        Each candidate is a dict with keys:
          vertices (np.float32), faces (np.int32), category, dims,
          candidate_id, trimesh_obj.
        """
        if category not in self.cfg.vehicle_dims:
            category = "sedan"

        # Try ShapeNet first if configured
        if self.shapenet_root is not None:
            file_candidates = self._load_shapenet_candidates(category, n)
            if file_candidates:
                return file_candidates

        # Procedural fallback using trimesh.creation
        base_h, base_w, base_l = self.cfg.vehicle_dims[category]
        candidates = []

        for i in range(n):
            # ±10 % variation to simulate mesh library diversity.
            # DETERMINISTIC per (category, candidate): this used the global
            # np.random, so parsing the same photo twice built different
            # vehicle proxies -- different alignments, different instance maps
            # -- and two evaluation runs (e.g. one per backend) could not be
            # paired actor by actor. Sol's copy carried an equivalent fix
            # ("seeding fix in VehicleLibrary._make_vehicle_mesh", referenced
            # by pipeline2_provenance.compare). crc32, not hash(): Python
            # salts str hashes per process.
            rng   = np.random.default_rng(
                zlib.crc32(f"{category}:{i}".encode())).uniform(-0.10, 0.10, 3)
            h     = float(base_h * (1.0 + rng[0]))
            w     = float(base_w * (1.0 + rng[1]))
            l     = float(base_l * (1.0 + rng[2]))

            mesh  = self._make_vehicle_mesh(category, h, w, l)
            candidates.append(
                self._trimesh_to_dict(mesh, category, h, w, l, i)
            )

        return candidates

    # ── Trimesh utility methods used by VehicleModule ─────────────────────────

    @staticmethod
    def apply_transform_to_dict(mesh_dict: dict,
                                 transform_4x4: np.ndarray) -> dict:
        """
        Apply a 4×4 homogeneous transform to mesh vertices in-place
        (uses trimesh_obj if present for correctness, else numpy).
        Returns the updated dict.
        """
        updated = mesh_dict.copy()
        if "trimesh_obj" in mesh_dict and mesh_dict["trimesh_obj"] is not None:
            m = mesh_dict["trimesh_obj"].copy()
            m.apply_transform(transform_4x4)
            updated["vertices"]    = m.vertices.astype(np.float32)
            updated["faces"]       = m.faces.astype(np.int32)
            updated["trimesh_obj"] = m
        else:
            verts_h = np.hstack([
                mesh_dict["vertices"],
                np.ones((len(mesh_dict["vertices"]), 1), dtype=np.float32)
            ])
            transformed = (transform_4x4 @ verts_h.T).T[:, :3]
            updated["vertices"] = transformed.astype(np.float32)
        return updated

    @staticmethod
    def scale_mesh_dict(mesh_dict: dict, scale: float) -> dict:
        """Uniform scale around mesh centroid using trimesh."""
        updated = mesh_dict.copy()
        if "trimesh_obj" in mesh_dict and mesh_dict["trimesh_obj"] is not None:
            m = mesh_dict["trimesh_obj"].copy()
            m.apply_scale(scale)
            updated["vertices"]    = m.vertices.astype(np.float32)
            updated["trimesh_obj"] = m
        else:
            centre = mesh_dict["vertices"].mean(axis=0)
            updated["vertices"] = (centre
                                   + (mesh_dict["vertices"] - centre) * scale
                                   ).astype(np.float32)
        return updated

    @staticmethod
    def translate_mesh_dict(mesh_dict: dict,
                             translation: np.ndarray) -> dict:
        """Translate mesh vertices by a 3-vector."""
        updated = mesh_dict.copy()
        if "trimesh_obj" in mesh_dict and mesh_dict["trimesh_obj"] is not None:
            m = mesh_dict["trimesh_obj"].copy()
            m.apply_translation(translation.astype(float))
            updated["vertices"]    = m.vertices.astype(np.float32)
            updated["trimesh_obj"] = m
        else:
            updated["vertices"] = (mesh_dict["vertices"]
                                   + translation).astype(np.float32)
        return updated

    @staticmethod
    def get_bottom_y(mesh_dict: dict) -> float:
        """
        Return the Y coordinate of a mesh's bottom (ground-contact
        point). Meshes here are in Y-down camera-space convention (see
        _make_vehicle_mesh) — larger Y is further down — so "bottom" is
        the MAXIMUM Y, not the minimum.
        """
        if "trimesh_obj" in mesh_dict and mesh_dict["trimesh_obj"] is not None:
            return float(mesh_dict["trimesh_obj"].bounds[1, 1])
        return float(mesh_dict["vertices"][:, 1].max())


class VehicleModule:
    """
    Detects vehicles, classifies them, retrieves matching CAD meshes,
    aligns meshes to the image using silhouette + depth constraints,
    and transfers texture from the visible surface.
    """

    def __init__(self, cfg: Config = CFG):
        self.cfg     = cfg
        self.library = VehicleLibrary(cfg)

        # Category → simple integer for classification head
        self.cat_to_idx = {c: i for i, c in enumerate(cfg.vehicle_categories)}
        self.idx_to_cat = {i: c for c, i in self.cat_to_idx.items()}

    def _find_actor(self, actors_meta: Optional[list],
                     instance_id: int) -> Optional[dict]:
        """Look up a specific vehicle actor by its CARLA id."""
        if not actors_meta:
            return None
        for a in actors_meta:
            if a.get("type") == "vehicle" and int(a.get("id", -1)) == int(instance_id):
                return a
        return None

    def _classify_from_seg(self, actors_meta: Optional[list],
                            instance_id: int) -> str:
        """
        Use CARLA actor metadata to get THIS instance's vehicle category
        (training only). instance_id must be a real per-actor id (see
        SceneParser.parse / CARLACollector._carla_instance_to_ids) — with
        the old connected-component instance ids this lookup would have
        no meaningful id to match against, which is why this used to just
        return the first vehicle in the scene for every instance. Falls
        back to 'sedan' if metadata is unavailable or this id isn't found.
        """
        actor = self._find_actor(actors_meta, instance_id)
        return actor.get("category", "sedan") if actor is not None else "sedan"

    def _compute_aspect_ratio(self, mask: np.ndarray) -> float:
        ys, xs = np.where(mask)
        if len(xs) < 2:
            return 1.0
        pixel_w = xs.max() - xs.min()
        pixel_h = ys.max() - ys.min()
        return float(pixel_w) / (float(pixel_h) + 1e-6)

    def _estimate_ground_plane(self, depth_map: np.ndarray,
                                label_map: np.ndarray
                                ) -> Optional[np.ndarray]:
        """
        Fit a 3D plane to road pixels using RANSAC.
        Returns plane coefficients [a, b, c, d] such that ax+by+cz+d=0,
        or None if fitting fails.
        """
        road_mask = (label_map == 3)  # label 3 = road
        ys, xs = np.where(road_mask)
        if len(xs) < 50:
            return None

        # Sample to speed up RANSAC
        # Seeded for the same reason as get_candidates: the ground plane feeds
        # every vehicle alignment, so an unseeded sample made scene graphs
        # differ between runs on the same photo.
        sample_idx = np.random.default_rng(0).choice(len(xs), min(2000, len(xs)),
                                                     replace=False)
        xs_s = xs[sample_idx]
        ys_s = ys[sample_idx]
        ds   = depth_map[ys_s, xs_s]

        # Back-project to 3D
        X = (xs_s - self.cfg.cx) * ds / self.cfg.focal_length
        Y = (ys_s - self.cfg.cy) * ds / self.cfg.focal_length
        Z = ds

        pts_3d = np.column_stack([X, Y, Z])

        # Fit plane: Y ≈ aX + bZ + c  (road is approximately horizontal)
        try:
            ransac = RANSACRegressor(residual_threshold=0.15, max_trials=100,
                                     random_state=0)
            ransac.fit(pts_3d[:, [0, 2]], pts_3d[:, 1])
            a, b = ransac.estimator_.coef_
            c    = ransac.estimator_.intercept_
            # Plane: aX - Y + bZ + c = 0  →  normal = [a, -1, b], d = c
            normal = np.array([a, -1.0, b], dtype=np.float32)
            norm   = np.linalg.norm(normal)
            if norm < 1e-6:
                return None
            normal /= norm
            d = c / norm
            return np.array([normal[0], normal[1], normal[2], d],
                             dtype=np.float32)
        except Exception:
            return None

    def _align_mesh(self, mesh: dict, mask: np.ndarray,
                    depth_map: np.ndarray,
                    ground_plane: Optional[np.ndarray],
                    gt_dims_hwl: Optional[Tuple[float, float, float]] = None,
                    edges: Optional[np.ndarray] = None
                    ) -> Tuple[dict, float]:
        """
        Optimise mesh pose (translation + uniform scale) to fit the visible
        vehicle silhouette and depth map.

        Uses VehicleLibrary trimesh helpers so that trimesh_obj stays in
        sync with the numpy vertex array throughout.

        Args:
          gt_dims_hwl: optional (height, width, length) in metres from
            CARLA's actor bounding box (training only). When given, this
            is used as the scale target instead of the pixel+depth size
            estimate below — a single-view pixel/depth estimate is noisy
            (depth error, partial occlusion shrinks the visible bbox),
            while the sim's own bounding box is exact. Position is still
            estimated from pixels+depth either way (turning GT *position*
            into a fix here would additionally require the source camera's
            world pose threaded through several more call sites, which
            felt like scope creep beyond what was asked for — noting it
            here in case that's worth doing later).
          edges: the parse's depth_edges, if any -- the depth is then taken
            off them (actor_depth).

        Returns (aligned_mesh_dict, alignment_score).
        """
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return mesh, 0.0

        # ── 1. Estimate 3D centroid of the vehicle ────────────────────────
        median_depth = actor_depth(depth_map, mask, edges)
        u_c = float(xs.mean())
        v_c = float(ys.mean())

        X_c = (u_c - self.cfg.cx) * median_depth / self.cfg.focal_length
        Y_c = (v_c - self.cfg.cy) * median_depth / self.cfg.focal_length
        Z_c = median_depth

        target_pos  = np.array([X_c, Y_c, Z_c], dtype=np.float32)

        # ── 2. Translate mesh centroid to vehicle position ────────────────
        mesh_centre = mesh["vertices"].mean(axis=0)
        aligned     = VehicleLibrary.translate_mesh_dict(
            mesh, target_pos - mesh_centre
        )

        # ── 3. Uniform scale to match the vehicle's real-world size ───────
        if gt_dims_hwl is not None:
            target_h, target_w, _ = gt_dims_hwl
        else:
            pixel_h  = float(ys.max() - ys.min())
            pixel_w  = float(xs.max() - xs.min())
            target_h = pixel_h * median_depth / self.cfg.focal_length
            target_w = pixel_w * median_depth / self.cfg.focal_length

        cat_h, cat_w, _ = self.cfg.vehicle_dims.get(
            mesh["category"], (1.45, 1.80, 4.50)
        )
        scale_h  = target_h / (cat_h + 1e-6)
        scale_w  = target_w / (cat_w + 1e-6)
        scale    = float(np.clip((scale_h + scale_w) / 2.0, 0.5, 3.0))

        aligned  = VehicleLibrary.scale_mesh_dict(aligned, scale)

        # ── 4. Snap bottom to ground plane via trimesh helper ─────────────
        if ground_plane is not None:
            a, b, c, d = ground_plane
            avg_x      = float(aligned["vertices"][:, 0].mean())
            avg_z      = float(aligned["vertices"][:, 2].mean())
            bottom_y   = VehicleLibrary.get_bottom_y(aligned)
            if abs(b) > 1e-6:
                y_ground   = -(a * avg_x + c * avg_z + d) / b
                correction = y_ground - bottom_y
                aligned    = VehicleLibrary.translate_mesh_dict(
                    aligned,
                    np.array([0.0, correction, 0.0], dtype=np.float32)
                )

        # ── 5. Silhouette score ───────────────────────────────────────────
        score = self._silhouette_score(aligned["vertices"], mask, depth_map)
        return aligned, score

    def _silhouette_score(self, vertices: np.ndarray,
                          target_mask: np.ndarray,
                          depth_map: np.ndarray) -> float:
        """
        Project vertices onto image plane and compute silhouette IoU
        against the target mask.
        """
        h, w = target_mask.shape
        fx, fy = self.cfg.focal_length, self.cfg.focal_length
        cx, cy = self.cfg.cx, self.cfg.cy

        Z = vertices[:, 2]
        valid = Z > 0.1
        if valid.sum() < 3:
            return 0.0

        u = (vertices[valid, 0] * fx / Z[valid] + cx).astype(int)
        v = (vertices[valid, 1] * fy / Z[valid] + cy).astype(int)

        in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u = u[in_bounds]
        v = v[in_bounds]

        if len(u) == 0:
            return 0.0

        # Build projected mask by filling convex hull of projected points.
        # NOTE: target_mask is a bool array; cv2.fillConvexPoly rejects
        # bool images outright ("data type = bool is not supported"), so
        # this has to be a real uint8 buffer, converted back to bool only
        # for the IoU arithmetic below. This was a pre-existing crash on
        # any call into vehicle alignment — caught while testing Fix 1,
        # since v1's training loop never actually reached this code path
        # (it skipped vehicles entirely; see _build_coarse_batch).
        proj_mask = np.zeros(target_mask.shape, dtype=np.uint8)
        pts = np.column_stack([u, v]).astype(np.int32)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(proj_mask, hull, 1)
        proj_mask = proj_mask.astype(bool)

        intersection = (proj_mask & target_mask).sum()
        union        = (proj_mask | target_mask).sum()
        return float(intersection) / (float(union) + 1e-6)

    def _transfer_texture(self, mesh: dict, image_np: np.ndarray,
                           mask: np.ndarray) -> np.ndarray:
        """
        Project image colours onto the mesh faces that are visible
        from the source camera. Returns a 128x128 RGB texture map.
        """
        h_img, w_img = image_np.shape[:2]
        texture_size  = 128
        texture       = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)

        vertices = mesh["vertices"]
        fx, fy   = self.cfg.focal_length, self.cfg.focal_length
        cx, cy   = self.cfg.cx, self.cfg.cy

        Z  = vertices[:, 2]
        valid = Z > 0.1
        if valid.sum() < 3:
            # Fallback: use median colour of visible pixels
            median_colour = np.median(image_np[mask], axis=0).astype(np.uint8)
            texture[:, :] = median_colour
            return texture

        u  = np.clip((vertices[:, 0] * fx / (Z + 1e-6) + cx).astype(int),
                     0, w_img - 1)
        v  = np.clip((vertices[:, 1] * fy / (Z + 1e-6) + cy).astype(int),
                     0, h_img - 1)

        visible = valid & mask[np.clip(v, 0, h_img-1), np.clip(u, 0, w_img-1)]

        colours = image_np[v[visible], u[visible]]
        if len(colours) > 0:
            median_colour = np.median(colours, axis=0).astype(np.uint8)
            texture[:, :] = median_colour

        return texture

    def _sample_vertex_colors(self, vertices: np.ndarray, image_np: np.ndarray,
                               mask: np.ndarray) -> np.ndarray:
        """
        Sample a per-vertex RGB colour by projecting each mesh vertex into
        the source image (same pinhole model used everywhere in this file
        — vertices are already in source-camera space, so no extra
        rotation is needed here).

        This replaces "one flat averaged colour for the whole vehicle"
        with real per-vertex appearance — a car's roof, windows and
        bumper get their own sampled colours instead of blurring into one
        blob. Vertices that project outside the image, or land outside
        this instance's own mask (i.e. the unseen far side of the
        vehicle, or a point occluded by something in front of it), fall
        back to the median colour of the visible pixels — a single photo
        genuinely has no information about a surface it can't see, so
        this is a real fallback and not a shortcut.

        Returns (V, 3) float32 array in [0, 1].
        """
        h_img, w_img = image_np.shape[:2]
        fx, fy = self.cfg.focal_length, self.cfg.focal_length
        cx, cy = self.cfg.cx, self.cfg.cy

        Z = vertices[:, 2]
        valid_z = Z > 0.1

        visible_pixels = image_np[mask]
        if len(visible_pixels) > 0:
            fallback = np.median(visible_pixels, axis=0).astype(np.float32) / 255.0
        else:
            fallback = np.array([0.5, 0.5, 0.5], dtype=np.float32)

        colors = np.tile(fallback, (len(vertices), 1)).astype(np.float32)

        u = np.zeros(len(vertices))
        v = np.zeros(len(vertices))
        u[valid_z] = vertices[valid_z, 0] * fx / Z[valid_z] + cx
        v[valid_z] = vertices[valid_z, 1] * fy / Z[valid_z] + cy

        ui = np.clip(np.round(u), 0, w_img - 1).astype(np.int32)
        vi = np.clip(np.round(v), 0, h_img - 1).astype(np.int32)

        in_bounds = valid_z & (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)
        on_object = np.zeros(len(vertices), dtype=bool)
        on_object[in_bounds] = mask[vi[in_bounds], ui[in_bounds]]

        use_sample = in_bounds & on_object
        colors[use_sample] = (image_np[vi[use_sample], ui[use_sample]]
                               .astype(np.float32) / 255.0)

        return colors

    def extract_instances(self, parsed: dict, image_np: np.ndarray,
                           actors_meta: Optional[list] = None) -> list:
        """
        Extract all vehicle instances and build aligned 3D mesh proxies.

        Args:
          actors_meta: optional CARLA actor list (training only). When
            parsed["instance_map"] carries real per-actor IDs, each
            instance is matched to its actual actor here, which fixes
            two things at once: (1) category comes from THIS vehicle
            (previously every vehicle in a scene silently got whichever
            category happened to be first in actors_meta — see
            _classify_from_seg), and (2) scale comes from the sim's
            exact bounding box instead of a noisy pixel/depth estimate,
            which also means we only need ONE mesh candidate instead of
            searching cfg.align_candidates of them — the search existed
            to guess a size we now already know.
        """
        vehicles = []
        label_map    = parsed["label_map"]
        instance_map = parsed["instance_map"]
        depth_map    = parsed["depth_map"]
        edges        = parsed.get("depth_edges")

        ground_plane = self._estimate_ground_plane(depth_map, label_map)

        vehicle_pixels = (label_map == 2)  # label 2 = vehicle
        instance_ids   = np.unique(instance_map[vehicle_pixels])
        instance_ids   = instance_ids[instance_ids > 0]

        for inst_id in instance_ids:
            mask = (instance_map == inst_id) & vehicle_pixels
            if mask.sum() < 200:
                continue

            matched_actor = self._find_actor(actors_meta, int(inst_id))
            category      = (matched_actor.get("category", "sedan")
                              if matched_actor is not None else "sedan")
            aspect_ratio  = self._compute_aspect_ratio(mask)

            gt_dims_hwl = None
            n_candidates = self.cfg.align_candidates
            if matched_actor is not None and "extent" in matched_actor:
                ex = matched_actor["extent"]   # CARLA half-extents [x,y,z]
                gt_dims_hwl = (2.0 * ex[2], 2.0 * ex[1], 2.0 * ex[0])  # h, w, l
                n_candidates = 1   # size is already known — no need to search

            candidates = self.library.get_candidates(
                category, aspect_ratio, n=n_candidates
            )

            best_mesh, best_score = None, -1.0
            for cand in candidates:
                aligned, score = self._align_mesh(
                    cand, mask, depth_map, ground_plane, gt_dims_hwl=gt_dims_hwl,
                    edges=edges
                )
                if score > best_score:
                    best_mesh, best_score = aligned, score

            if best_mesh is None:
                continue

            texture = self._transfer_texture(best_mesh, image_np, mask)
            vertex_colors = self._sample_vertex_colors(
                best_mesh["vertices"], image_np, mask
            )
            best_mesh["texture"]       = texture
            best_mesh["vertex_colors"] = vertex_colors
            best_mesh["instance_id"]   = int(inst_id)
            best_mesh["align_score"]   = best_score
            best_mesh["type"]          = "vehicle"

            ys, xs = np.where(mask)
            median_depth = actor_depth(depth_map, mask, edges)
            u_c = float(xs.mean())
            v_c = float(ys.mean())
            X_c = (u_c - self.cfg.cx) * median_depth / self.cfg.focal_length
            Y_c = (v_c - self.cfg.cy) * median_depth / self.cfg.focal_length

            best_mesh["position_3d"] = np.array([X_c, Y_c, median_depth],
                                                  dtype=np.float32)
            best_mesh["depth_m"]     = median_depth
            best_mesh["mask"]        = mask
            if getattr(self.cfg, "proxy_carve", False):
                # Where the mesh stood when the photo was taken: what the
                # photo saw past is decided there (CoarseRenderer._carved). An
                # edit that moves the vehicle moves "vertices" and leaves
                # these, so the same parts of the car stay cut.
                best_mesh["carve_vertices"] = np.asarray(best_mesh["vertices"],
                                                         np.float32).copy()

            vehicles.append(best_mesh)

        return vehicles


# ─────────────────────────────────────────────────────────────────────────────
#  BACKGROUND MODULE
# ─────────────────────────────────────────────────────────────────────────────
class BackgroundModule:
    """
    Builds a 3D representation of background elements:
      road surface (plane), buildings (vertical planes), sky (dome),
      vegetation and other stuff (depth-lifted point cloud).
    """

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg

    def _backproject_pixels(self, depth_map: np.ndarray,
                             mask: np.ndarray) -> np.ndarray:
        """
        Back-project masked pixels to 3D using pinhole model.
        Returns (N, 3) array of 3D points.
        """
        ys, xs = np.where(mask)
        ds = depth_map[ys, xs]
        X  = (xs - self.cfg.cx) * ds / self.cfg.focal_length
        Y  = (ys - self.cfg.cy) * ds / self.cfg.focal_length
        Z  = ds
        return np.column_stack([X, Y, Z]).astype(np.float32)

    @staticmethod
    def lift_mask(parsed: dict, lift_actor_points: bool) -> Tuple[np.ndarray, np.ndarray]:
        """(lift, sky): the pixels the background point cloud is built from,
        and the source sky its colour fill is sampled from. Every non-sky
        pixel is lifted (actors' own pixels too with lift_actor_points).
        parsed["valid"], when present, marks the pixels the photo covers: a
        letterboxed real photo (pipeline2_provenance.real_photo, 2026-10-28)
        has nothing above and below its rows, and those are neither lifted
        nor read as sky. Absent = every pixel, as before.
        parsed["depth_edges"], when present (predicted depth under
        Config.real_depth_edge_tau, 2026-11-01), marks pixels on a depth
        edge: not lifted, so they leave a hole instead of a smear."""
        label_map = parsed["label_map"]
        sky = (label_map == 7)
        lift = ~sky
        if not lift_actor_points:
            lift &= (label_map != 1) & (label_map != 2)
        valid = parsed.get("valid")
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            lift &= valid
            sky &= valid
        edges = parsed.get("depth_edges")
        if edges is not None:
            lift &= ~np.asarray(edges, dtype=bool)
        return lift, sky

    def build(self, parsed: dict, image_np: np.ndarray) -> dict:
        """
        Lift every non-sky pixel into one coloured, labelled point cloud.

        Until 2026-09-23 only labels 3-6 (road, sidewalk, building,
        vegetation) were lifted. Everything else -- poles, props, unlabelled
        pixels and, through the wrong CARLA tag table, most of every CARLA
        scene -- never entered the point cloud and came out as holes. Now
        all labels except sky are lifted. With cfg.lift_actor_points the
        actors' own pixels are lifted too, tagged with their instance id, so
        observed actor surfaces reproject exactly (and an edit can drop or
        move them with the actor); CoarseRenderer draws an actor's proxy only
        where none of that actor's own points landed.

        Sky is not lifted: CARLA's sky depth is a far-plane placeholder, and
        the sky a moved camera needs was mostly never photographed.
        CoarseRenderer fills holes above the rendered skyline with the
        median source sky colour instead.
        """
        depth_map = parsed["depth_map"]
        label_map = parsed["label_map"]
        inst_map  = parsed.get("instance_map")

        lift, sky_mask = self.lift_mask(parsed, self.cfg.lift_actor_points)

        pts  = self._backproject_pixels(depth_map, lift)
        cols = image_np[lift].astype(np.float32) / 255.0
        lbls = label_map[lift].astype(np.int32)
        if inst_map is not None:
            ids = np.where((lbls == 1) | (lbls == 2),
                           inst_map[lift].astype(np.int32), 0)
        else:
            ids = np.zeros(len(lbls), dtype=np.int32)

        if len(pts) == 0:
            pts  = np.zeros((0, 3), dtype=np.float32)
            cols = np.zeros((0, 3), dtype=np.float32)
            lbls = np.zeros(0, dtype=np.int32)
            ids  = np.zeros(0, dtype=np.int32)

        out = {
            "point_cloud":  pts,     # (N, 3) float32, source camera frame
            "colours":      cols,    # (N, 3) float32 [0,1]
            "labels":       lbls,    # (N,) int32 simple 0-6
            "instance_ids": ids,     # (N,) int32 actor instance id, 0 = background
            "sky_colours":  image_np[sky_mask].astype(np.float32) / 255.0,
            "sky_mask":     sky_mask,
        }
        if getattr(self.cfg, "proxy_carve", False):
            # What the source photo saw, for the proxy cut: its depth, and the
            # pixels that depth can be trusted at (inside the photo, off the
            # predicted depth's edge ramps).
            ok = np.ones(depth_map.shape, dtype=bool)
            for key, keep in (("valid", True), ("depth_edges", False)):
                m = parsed.get(key)
                if m is not None:
                    ok &= np.asarray(m, dtype=bool) == keep
            out["carve_depth"] = np.asarray(depth_map, np.float32)
            out["carve_ok"] = ok
            out["carve_inst"] = (None if inst_map is None else
                                 np.where((label_map == 1) | (label_map == 2),
                                          inst_map, 0).astype(np.int32))
            out["carve_predicted"] = bool(parsed.get("depth_predicted", False))
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  SCENE GRAPH
# ─────────────────────────────────────────────────────────────────────────────
class SceneGraph:
    """
    Builds a graph of spatial relationships between instances.
    Nodes: foreground instances (persons + vehicles).
    Edges: OCCLUDES, BESIDE, RESTING_ON, AGAINST.

    Used to determine correct depth ordering in the target view
    and to enforce physical plausibility constraints.
    """

    EDGE_OCCLUDES    = "occludes"
    EDGE_BESIDE      = "beside"
    EDGE_RESTING_ON  = "resting_on"
    EDGE_AGAINST     = "against"

    def __init__(self, cfg: Config = CFG):
        self.cfg   = cfg
        self.nodes = {}   # instance_id → object dict
        self.edges = []   # list of (id_a, id_b, edge_type, payload)

    def add_node(self, obj: dict):
        self.nodes[obj["instance_id"]] = obj

    def _mask_iou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        inter = (mask_a & mask_b).sum()
        union = (mask_a | mask_b).sum()
        return float(inter) / (float(union) + 1e-6)

    def infer_edges(self, persons: list, vehicles: list,
                    background: dict):
        """
        Automatically infer all edges from instance geometry.
        """
        all_objs = persons + vehicles

        for i, obj_a in enumerate(all_objs):
            for j, obj_b in enumerate(all_objs):
                if j <= i:
                    continue

                iou = self._mask_iou(obj_a["mask"], obj_b["mask"])

                # OCCLUDES edge: significant mask overlap
                if iou > self.cfg.occlusion_overlap_thresh:
                    # Shallower depth = in front
                    if obj_a["depth_m"] < obj_b["depth_m"]:
                        self.edges.append((
                            obj_a["instance_id"],
                            obj_b["instance_id"],
                            self.EDGE_OCCLUDES,
                            {"depth_diff": obj_b["depth_m"] - obj_a["depth_m"]}
                        ))
                    else:
                        self.edges.append((
                            obj_b["instance_id"],
                            obj_a["instance_id"],
                            self.EDGE_OCCLUDES,
                            {"depth_diff": obj_a["depth_m"] - obj_b["depth_m"]}
                        ))

                # BESIDE edge: similar depth, lateral separation
                elif abs(obj_a["depth_m"] - obj_b["depth_m"]) < 3.0:
                    pos_a = obj_a["position_3d"]
                    pos_b = obj_b["position_3d"]
                    lateral_sep = abs(pos_a[0] - pos_b[0])
                    self.edges.append((
                        obj_a["instance_id"],
                        obj_b["instance_id"],
                        self.EDGE_BESIDE,
                        {"lateral_separation_m": float(lateral_sep)}
                    ))

            # RESTING_ON: everything rests on road plane
            self.edges.append((
                obj_a["instance_id"],
                -1,   # -1 = ground plane
                self.EDGE_RESTING_ON,
                {}
            ))

    def get_depth_order(self, delta_yaw_deg: float = 0.0,
                        delta_pitch_deg: float = 0.0,
                        move: Optional[CameraMove] = None) -> List[int]:
        """
        Instance IDs sorted front-to-back (ascending Z) in the target view.

        `move` is the full camera move; the two angles are the legacy
        rotation-only form (this file's convention, + pitch = tilt DOWN).
        Translation used to be ignored here, which is wrong once the camera
        orbits or shifts sideways -- near actors swap order under parallax.
        """
        if move is None:
            move = CameraMove.from_pitch_yaw_height(delta_pitch_deg, delta_yaw_deg)
        ids = list(self.nodes)
        if not ids:
            return []
        pos = np.stack([np.asarray(self.nodes[i]["position_3d"], dtype=np.float32)
                        for i in ids])
        z = move.to_target(pos)[:, 2]
        return [ids[j] for j in np.argsort(z, kind="stable")]


# ─────────────────────────────────────────────────────────────────────────────
#  COARSE RENDERER
# ─────────────────────────────────────────────────────────────────────────────
class CoarseRenderer:
    """
    Renders all scene objects from the target camera pose.
    Produces a coarse composite image by:
      1. Forward-splatting the lifted point cloud (every observed non-sky
         pixel, actors' own pixels included) into the target view
      2. Rasterising actor proxies (person billboards, vehicle meshes) where
         the actor's own points did not land -- i.e. surfaces the source
         never saw
      3. Compositing, then filling what is left (sky above the skyline,
         grey elsewhere) and reporting it as the hole mask

    This is a CPU/numpy implementation suitable for training data generation.
    For real-time use, replace with PyTorch3D.

    Pixel convention: pixel (u, v) is centred on the continuous projection
    coordinate (u, v), matching BackgroundModule's integer back-projection,
    so a zero move reproduces every observed pixel in place.
    """

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg

    def _rotation_matrix(self, pitch_deg: float, yaw_deg: float,
                          height_m: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Legacy (R, t) for a rotate-and-lift move; the geometry itself lives in
        CameraMove (see that class for the convention and its verification).
        """
        m = CameraMove.from_pitch_yaw_height(pitch_deg, yaw_deg, height_m)
        return m.rotation(), m.translation()

    def _project_points(self, pts_3d: np.ndarray,
                         R: np.ndarray, t: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Transform source-frame 3D points into the target frame, R @ (p - t)
        (t = target camera position in the source frame), and project.
        Returns continuous (u, v) and target-frame depth Z; points behind the
        near plane get u = v = -1.
        """
        pts_transformed = (R @ (pts_3d - t).T).T   # (N, 3)
        Z = pts_transformed[:, 2]
        valid = Z > 0.05

        u = np.full(len(pts_3d), -1.0, dtype=np.float32)
        v = np.full(len(pts_3d), -1.0, dtype=np.float32)

        u[valid] = (pts_transformed[valid, 0] * self.cfg.focal_length
                    / Z[valid] + self.cfg.cx)
        v[valid] = (pts_transformed[valid, 1] * self.cfg.focal_length
                    / Z[valid] + self.cfg.cy)

        return u, v, Z

    def _carved(self, carve: tuple, tri_src: np.ndarray, bary: tuple,
                z_verts: np.ndarray, inst_id: int = 0) -> np.ndarray:
        """
        Config.proxy_carve: which fragments of one proxy triangle the SOURCE
        photo saw past. Each fragment's 3D point, in the source camera frame
        where the mesh was fitted (tri_src, (3, 3)), is projected into the
        source photo, and cut by what the photo shows at that pixel:
          - vehicle `inst_id` itself: cut when the photo's depth is farther
            than the point by more than the wide tolerance -- the point
            floats in front of the car's own visible surface;
          - anything else (road, a person, a wall, the sky): cut unless that
            surface is nearer than the point by more than the tight tolerance
            -- the camera saw it at or beyond the point, so the car is not
            there (the PROXY_CARVE_* constants).
        A point clearly behind what the photo shows, outside its frame, or on
        a pixel without trusted depth is kept: the photo says nothing about
        it, and that is the unseen side the mesh is for.
        With predicted depth (carve[3]) the one rule for every pixel is the
        cautious one: cut only when the photo's depth is farther than the
        point by more than max(PROXY_CARVE_ABS_M, PROXY_CARVE_PRED_REL * depth).

        bary: the triangle's screen-space barycentric weights in the target
        view; z_verts its vertices' target-frame depths. 1/z is what is
        linear on the screen, so the point is interpolated with w/z weights.
        """
        depth, ok, inst, predicted = carve
        q = [w / z for w, z in zip(bary, z_verts)]
        qs = q[0] + q[1] + q[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            P = sum((qi / qs)[..., None] * np.asarray(v, np.float64)
                    for qi, v in zip(q, tri_src))
        Z = P[..., 2]
        front = np.isfinite(Z) & (Z > 0.05)
        Zs = np.where(front, Z, 1.0)
        Xs, Ys = np.where(front, P[..., 0], 0.0), np.where(front, P[..., 1], 0.0)
        Hs, Ws = depth.shape
        us = np.round(Xs * self.cfg.focal_length / Zs + self.cfg.cx).astype(np.int64)
        vs = np.round(Ys * self.cfg.focal_length / Zs + self.cfg.cy).astype(np.int64)
        seen = front & (us >= 0) & (us < Ws) & (vs >= 0) & (vs < Hs)
        uc, vc = np.clip(us, 0, Ws - 1), np.clip(vs, 0, Hs - 1)
        if ok is not None:
            seen &= ok[vc, uc]
        D = depth[vc, uc]
        if predicted:
            return seen & (D > Zs + np.maximum(PROXY_CARVE_ABS_M, PROXY_CARVE_PRED_REL * Zs))
        own = (inst[vc, uc] == inst_id) if (inst is not None and inst_id) else np.zeros(D.shape, bool)
        wide = np.maximum(PROXY_CARVE_ABS_M, PROXY_CARVE_REL * Zs)
        tight = np.maximum(PROXY_CARVE_OTHER_ABS_M, PROXY_CARVE_OTHER_REL * Zs)
        return seen & np.where(own, D > Zs + wide, D > Zs - tight)

    def _fill_triangle(self, render: np.ndarray, z_buf: np.ndarray,
                        filled: np.ndarray, pts_2d: np.ndarray,
                        z_verts: np.ndarray, W: int, H: int,
                        vertex_colors: Optional[np.ndarray] = None,
                        uvs: Optional[np.ndarray] = None,
                        texture: Optional[np.ndarray] = None,
                        alpha: Optional[np.ndarray] = None,
                        seg: Optional[np.ndarray] = None, label: int = 0,
                        inst: Optional[np.ndarray] = None, inst_id: int = 0,
                        own_points: Optional[np.ndarray] = None,
                        flag_tex: Optional[np.ndarray] = None,
                        flag_out: Optional[np.ndarray] = None,
                        carve: Optional[tuple] = None,
                        tri_src: Optional[np.ndarray] = None) -> None:
        """
        Rasterise one triangle with vectorised barycentric interpolation and a
        z-test. Modifies render/z_buf/filled (and seg/inst when given) in
        place.

        Colour comes from vertex_colors (vehicles) or uvs+texture (person
        billboards; `alpha` cuts the texture out to the person's mask).
        own_points, when given, is the per-pixel instance id written by the
        point cloud: this proxy never draws over pixels where its OWN
        observed points landed, whatever the depths say -- the observed
        surface is exact, the proxy is a guess about the unseen side.
        flag_out, when given, is a per-pixel bool map set from the texture-
        space flag_tex (a billboard's "completed" texels) wherever this
        triangle draws, and cleared where it draws without one -- so after
        the z-test it says which visible pixels the amodal completion painted.
        carve + tri_src (Config.proxy_carve): the source photo's (depth, trusted-
        pixel mask, instance ids, depth-is-predicted) and this triangle's vertices where
        the mesh was fitted; fragments the photo saw past are not drawn
        (_carved).
        """
        u0, v0 = pts_2d[0]; u1, v1 = pts_2d[1]; u2, v2 = pts_2d[2]
        z0, z1, z2 = z_verts

        u_min = max(int(np.floor(min(u0, u1, u2))), 0)
        u_max = min(int(np.ceil(max(u0, u1, u2))), W - 1)
        v_min = max(int(np.floor(min(v0, v1, v2))), 0)
        v_max = min(int(np.ceil(max(v0, v1, v2))), H - 1)
        if u_min > u_max or v_min > v_max:
            return

        # Sample at integer pixel coordinates (see the class docstring).
        pu, pv = np.meshgrid(np.arange(u_min, u_max + 1, dtype=np.float64),
                              np.arange(v_min, v_max + 1, dtype=np.float64))

        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-12:
            return   # degenerate (zero-area) triangle

        w0 = ((v1 - v2) * (pu - u2) + (u2 - u1) * (pv - v2)) / denom
        w1 = ((v2 - v0) * (pu - u2) + (u0 - u2) * (pv - v2)) / denom
        w2 = 1.0 - w0 - w1

        # Inside-triangle test that works for either winding order
        inside = ((w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)) | \
                 ((w0 <=  1e-9) & (w1 <=  1e-9) & (w2 <=  1e-9))
        if not np.any(inside):
            return

        win = (slice(v_min, v_max + 1), slice(u_min, u_max + 1))
        z_interp = w0 * z0 + w1 * z1 + w2 * z2
        zbuf_win = z_buf[win]
        closer = inside & (z_interp > 0) & (z_interp < zbuf_win)
        if own_points is not None and inst_id:
            closer &= own_points[win] != inst_id
        if not np.any(closer):
            return
        if carve is not None and tri_src is not None:     # Config.proxy_carve
            closer &= ~self._carved(carve, tri_src, (w0, w1, w2), z_verts, inst_id)
            if not np.any(closer):
                return

        flag = None
        if vertex_colors is not None:
            vc0, vc1, vc2 = vertex_colors
            col = (w0[..., None] * vc0 + w1[..., None] * vc1
                   + w2[..., None] * vc2)
        elif uvs is not None and texture is not None:
            uv0, uv1, uv2 = uvs
            uv_i = (w0[..., None] * uv0 + w1[..., None] * uv1
                    + w2[..., None] * uv2)
            th, tw = texture.shape[:2]
            tu = np.clip(np.floor(uv_i[..., 0] * tw).astype(np.int64), 0, tw - 1)
            tv = np.clip(np.floor((1.0 - uv_i[..., 1]) * th).astype(np.int64), 0, th - 1)
            col = texture[tv, tu].astype(np.float64) / 255.0
            if alpha is not None:
                closer &= alpha[tv, tu] > 0
                if not np.any(closer):
                    return
            if flag_tex is not None:
                flag = flag_tex[tv, tu].astype(bool)
        else:
            col = np.full(pu.shape + (3,), 0.5, dtype=np.float64)

        render[win][closer] = col[closer]
        zbuf_win[closer] = z_interp[closer]
        filled[win][closer] = True
        if seg is not None:
            seg[win][closer] = label
        if inst is not None:
            inst[win][closer] = inst_id
        if flag_out is not None:
            flag_out[win][closer] = flag[closer] if flag is not None else False

    def render(self, persons: list, vehicles: list,
               background: dict, scene_graph: Optional[SceneGraph],
               delta_pitch: float = 0.0, delta_yaw: float = 0.0,
               delta_height: float = 0.0, *,
               move: Optional[CameraMove] = None,
               return_instance_map: bool = False,
               return_sky_mask: bool = False,
               return_seg: bool = False,
               return_depth: bool = False,
               return_outside: bool = False,
               return_completed: bool = False,
               return_seen: bool = False) -> tuple:
        """
        Render the scene from the target camera.

        The camera is `move` (a CameraMove). The three legacy numbers are
        the rotate-and-lift special case, in this file's convention
        (+ pitch = tilt DOWN, + yaw = turn right, + height = up); they are
        ignored when `move` is given.

        Returns (coarse, hole) followed, in this order, by whichever of these
        were requested:
          instance (H,W) int32 : actor instance id owning each pixel,
                                 z-buffer-correct; 0 = no actor
          sky      (H,W) uint8 : holes whose viewing ray lands on SKY in the
                                 source photo (a subset of hole). Sky is at
                                 infinity, so this depends on the rotation
                                 alone and is exact for any translation.
          seg      (H,W) int32 : TARGET-view simple 0-7 labels: projected
                                 point labels, 1/2 under actor proxies, 7 in
                                 the sky fill, 0 in the other holes
          depth    (H,W) float32: target-frame Z of whatever landed, metres;
                                 0 in holes (check_geometry compares it with
                                 CARLA's target depth)
          outside  (H,W) uint8 : holes whose viewing ray leaves the source
                                 camera's frustum: never observed from any
                                 angle, pure extrapolation rather than
                                 disocclusion. Dominant for large turns.
          completed (H,W) uint8: pixels painted by the amodal completion of a
                                 person (Config.amodal_completer): a body part
                                 the photo showed something in front of. All
                                 zero without a completer.
          seen (H,W,3) uint8, seen_sky (H,W) uint8 (two maps, last): the
                                 camera's own pixels, resampled (_seen_view):
                                 every pixel a lifted point won, re-coloured
                                 from the source photo by a backward warp,
                                 and the sky holes warped at infinity
                                 (seen_sky, a subset of hole). Elsewhere it
                                 is the coarse render.

        coarse (H,W,3) uint8 RGB. hole (H,W) uint8, 1 where no observed
        geometry and no proxy landed -- snapshotted BEFORE the placeholder
        fill. Everything the refiner puts there is invented, which is what
        the provenance evaluation measures.
        """
        H, W = self.cfg.image_h, self.cfg.image_w
        render   = np.zeros((H, W, 3), dtype=np.float32)
        z_buf    = np.full((H, W), np.inf, dtype=np.float32)
        filled   = np.zeros((H, W), dtype=bool)
        seg      = np.zeros((H, W), dtype=np.int32)
        inst     = np.zeros((H, W), dtype=np.int32)

        if move is None:
            move = CameraMove.from_pitch_yaw_height(delta_pitch, delta_yaw,
                                                    delta_height)
        R, t = move.rotation(), move.translation()

        # ── 1. Point cloud (vectorised) ────────────────────────────────────
        pts  = background["point_cloud"]
        cols = background["colours"]
        n    = len(pts)
        lbls = background.get("labels")
        ids  = background.get("instance_ids")
        if lbls is None or len(lbls) != n:
            lbls = np.zeros(n, dtype=np.int32)
        if ids is None or len(ids) != n:
            ids = np.zeros(n, dtype=np.int32)

        if n > 0:
            u_arr, v_arr, z_arr = self._project_points(pts, R, t)

            ui_all = np.round(u_arr).astype(np.int64)
            vi_all = np.round(v_arr).astype(np.int64)
            valid  = ((ui_all >= 0) & (ui_all < W) &
                      (vi_all >= 0) & (vi_all < H) & (z_arr > 0.05))
            ui_v, vi_v, z_v = ui_all[valid], vi_all[valid], z_arr[valid]
            uf_v, vf_v = u_arr[valid], v_arr[valid]
            src_idx = np.flatnonzero(valid)

            # Splat each projected point over a small disc: a 1-px forward
            # splat of a reprojected point cloud leaves most target pixels
            # empty (points spread apart under the warp), which is what made
            # v1 coarse renders ~90% holes. splat_radius=0 = single pixel.
            r = self.cfg.splat_radius
            offs = [(dy, dx)
                    for dy in range(-r, r + 1)
                    for dx in range(-r, r + 1)
                    if dy * dy + dx * dx <= r * r]
            us = np.concatenate([ui_v + dx for _dy, dx in offs])
            vs = np.concatenate([vi_v + dy for dy, _dx in offs])
            zs = np.tile(z_v, len(offs))
            which = np.tile(src_idx, len(offs))
            # Squared distance from each pixel to the point's exact projection.
            dist = ((us - np.tile(uf_v, len(offs))) ** 2
                    + (vs - np.tile(vf_v, len(offs))) ** 2)
            inb = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
            us, vs, zs, which, dist = us[inb], vs[inb], zs[inb], which[inb], dist[inb]
            pix = vs * W + us

            def first_per_pixel(keys_minor, pix_sub):
                # Index (into pix_sub) of each pixel's first entry when sorted
                # by (pixel, keys_minor). Explicit, because "last write wins"
                # for repeated indices in a fancy assignment is not a numpy
                # guarantee.
                order = np.lexsort((keys_minor, pix_sub))
                ps = pix_sub[order]
                first = np.ones(len(order), dtype=bool)
                first[1:] = ps[1:] != ps[:-1]
                return order[first]

            # 1. The front surface at each pixel: its nearest contribution.
            zmin = np.full(H * W, np.inf, dtype=np.float32)
            near = first_per_pixel(zs, pix)
            zmin[pix[near]] = zs[near]
            # 2. On that surface (within splat_depth_tol), the point whose
            #    projection is closest to the pixel centre.
            front = np.flatnonzero(zs <= zmin[pix] * (1.0 + self.cfg.splat_depth_tol))
            sel = front[first_per_pixel(dist[front], pix[front])]
            p, k = pix[sel], which[sel]

            render.reshape(-1, 3)[p] = cols[k]
            z_buf.reshape(-1)[p]     = zs[sel]
            filled.reshape(-1)[p]    = True
            seg.reshape(-1)[p]       = lbls[k]
            inst.reshape(-1)[p]      = ids[k]

        own_points = inst.copy()   # which actor's OBSERVED points own a pixel
        # return_seen: what the points alone left, before any proxy
        z_pts = z_buf.copy() if return_seen else None
        f_pts = filled.copy() if return_seen else None
        completed = np.zeros((H, W), dtype=bool) if return_completed else None
        # Config.proxy_carve: the source photo's depth, for cutting vehicle
        # meshes where it saw past them (BackgroundModule.build put it there).
        carve = None
        if getattr(self.cfg, "proxy_carve", False) and background.get("carve_depth") is not None:
            carve = (background["carve_depth"], background.get("carve_ok"),
                     background.get("carve_inst"), bool(background.get("carve_predicted")))

        # ── 2. Actor proxies (vectorised per triangle, z-tested) ───────────
        actors = ([(o, 1) for o in persons] + [(o, 2) for o in vehicles])
        by_id = {int(o["instance_id"]): (o, lab) for o, lab in actors}
        if scene_graph is not None and scene_graph.nodes:
            order_ids = [i for i in scene_graph.get_depth_order(move=move)
                         if i in by_id]
            order_ids += [i for i in by_id if i not in set(order_ids)]
        else:
            order_ids = list(by_id)

        for inst_id in reversed(order_ids):   # back to front (ties only)
            obj, lab = by_id[inst_id]
            if "vertices" not in obj:
                continue
            verts = obj["vertices"]
            faces = obj["faces"]
            vertex_colors = obj.get("vertex_colors")
            uvs     = obj.get("uvs")
            texture = obj.get("texture")
            alpha   = obj.get("alpha")

            u_v, v_v, z_v = self._project_points(verts, R, t)
            # only vehicles are cut: a person's billboard is already its mask
            fitted = obj.get("carve_vertices") if (carve is not None and lab == 2) else None

            for face in faces:
                i0, i1, i2 = face
                z_verts = np.array([z_v[i0], z_v[i1], z_v[i2]], dtype=np.float64)
                if z_verts.min() <= 0.05:
                    continue   # crosses the near plane; no clipping here
                pts_2d  = np.array([[u_v[i0], v_v[i0]],
                                     [u_v[i1], v_v[i1]],
                                     [u_v[i2], v_v[i2]]], dtype=np.float64)
                face_vertex_colors = None
                if vertex_colors is not None:
                    face_vertex_colors = (vertex_colors[i0],
                                           vertex_colors[i1],
                                           vertex_colors[i2])
                face_uvs = None
                if uvs is not None and texture is not None:
                    face_uvs = (uvs[i0], uvs[i1], uvs[i2])

                self._fill_triangle(render, z_buf, filled, pts_2d, z_verts,
                                     W, H, vertex_colors=face_vertex_colors,
                                     uvs=face_uvs, texture=texture, alpha=alpha,
                                     seg=seg, label=lab, inst=inst,
                                     inst_id=int(inst_id), own_points=own_points,
                                     flag_tex=obj.get("completed"), flag_out=completed,
                                     carve=None if fitted is None else carve,
                                     tri_src=None if fitted is None else fitted[[i0, i1, i2]])

        # ── 3. Hole mask: snapshot BEFORE the placeholder fill ─────────────
        hole_mask = (~filled).astype(np.uint8)

        # Which holes are SKY? Until 2026-09-25 (coarse cache v5): any hole
        # above the topmost filled pixel of its column. That is only right
        # when the column's top was observed. A column with no geometry at
        # all -- everything beyond the source frame after a turn -- was sky
        # from top to bottom, road included, and so was the unobserved top
        # of any column that only kept a strip of road. Measured on 40 real
        # carla_data_v4 pairs: 49% of that "sky" was not sky in the ground-
        # truth target (57% for turns >= 20 deg), 12-18% of every frame. It
        # told the refiner "sky" (seg 7, sky colour) over road, and moved
        # those pixels out of the provenance evaluation's disoccluded stratum
        # into its easy one.
        #
        # Now: sky is at infinity, so whether a pixel sees sky depends on the
        # camera ROTATION only. Turn its ray into the source frame; it is sky
        # exactly when it lands on a sky pixel of the source photo. A ray
        # that leaves the source frustum was never observed from anywhere --
        # its hole is `outside`, grey, seg 0: an honest "unknown" rather than
        # a coin-flip guess.
        unfilled = ~filled
        sky_cols = background.get("sky_colours")
        if sky_cols is not None and len(sky_cols) >= self.cfg.sky_fill_min_px:
            sky_rgb = np.median(sky_cols, axis=0).astype(np.float32)
        else:
            sky_rgb = np.array([0.53, 0.81, 0.92], dtype=np.float32)

        vv_g, uu_g = np.mgrid[0:H, 0:W]
        f_ = self.cfg.focal_length
        d_t = np.stack([(uu_g - self.cfg.cx) / f_, (vv_g - self.cfg.cy) / f_,
                        np.ones((H, W))], axis=-1)
        d_s = d_t @ R.astype(np.float64)              # R^T d, row-vector form
        zs_ = d_s[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            us_ = np.rint(self.cfg.cx + f_ * d_s[..., 0] / zs_)
            vs_ = np.rint(self.cfg.cy + f_ * d_s[..., 1] / zs_)
        inside = ((zs_ > 1e-6) & np.isfinite(us_) & np.isfinite(vs_)
                  & (us_ >= 0) & (us_ < W) & (vs_ >= 0) & (vs_ < H))
        src_sky = background.get("sky_mask")
        sky_hole = np.zeros((H, W), dtype=bool)
        if src_sky is not None and np.shape(src_sky) == (H, W):
            ui = np.where(inside, us_, 0).astype(np.int64)
            vi = np.where(inside, vs_, 0).astype(np.int64)
            sky_hole = unfilled & inside & np.asarray(src_sky, dtype=bool)[vi, ui]
        outside = unfilled & ~inside

        render[sky_hole]             = sky_rgb
        render[unfilled & ~sky_hole] = np.float32(0.5)
        seg[sky_hole] = 7
        above_sky = sky_hole                          # name kept for the returns

        # rint, not a truncating cast: x/255*255 lands just below x for many
        # values, which darkened every reprojected pixel by one level.
        out = [np.rint(np.clip(render, 0, 1) * 255).astype(np.uint8), hole_mask]
        if return_instance_map:
            out.append(inst)
        if return_sky_mask:
            out.append(above_sky.astype(np.uint8))
        if return_seg:
            out.append(seg)
        if return_depth:
            out.append(np.where(filled, z_buf, 0.0).astype(np.float32))
        if return_outside:
            out.append(outside.astype(np.uint8))
        if return_completed:
            out.append(completed.astype(np.uint8))
        if return_seen:
            # a proxy writes only strictly nearer, so an unchanged z is a point's
            point_px = f_pts & (z_buf == z_pts)
            out.extend(self._seen_view(background, R, t, out[0], z_pts, point_px,
                                       sky_hole, d_s))
        return tuple(out)

    SEEN_DEPTH_TOL = 0.05   # a corner is on the same surface within 5% depth

    @staticmethod
    def _bilinear(img: np.ndarray, ok: np.ndarray, u: np.ndarray, v: np.ndarray,
                  ref_d: Optional[np.ndarray] = None, depth: Optional[np.ndarray] = None,
                  tol: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """img (H,W,C) sampled at continuous (u, v) from the corners where ok
        (and, with depth, within tol * ref_d of ref_d), renormalised over those.
        Returns (values, got): got = at least one corner counted."""
        H, W = ok.shape
        x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fx, fy = u - x0, v - y0
        acc = np.zeros(u.shape + (img.shape[-1],), np.float64)
        wsum = np.zeros(u.shape, np.float64)
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                          (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            xc, yc = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
            good = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H) & ok[yc, xc]
            if depth is not None:
                good &= np.abs(depth[yc, xc] - ref_d) <= tol * ref_d
            w = np.where(good, w, 0.0)
            acc += w[..., None] * img[yc, xc]
            wsum += w
        got = wsum > 1e-6
        return np.where(got[..., None], acc / np.maximum(wsum, 1e-6)[..., None], 0.0), got

    def _seen_view(self, background: dict, R: np.ndarray, t: np.ndarray,
                   coarse: np.ndarray, z_pts: np.ndarray, point_px: np.ndarray,
                   sky_hole: np.ndarray, d_s: np.ndarray) -> list:
        """
        [seen (H,W,3) uint8, seen_sky (H,W) uint8]: the camera's own pixels,
        resampled instead of splatted (2026-11-27, plan PUSH e).

        The forward splat colours each pixel with ONE point's colour, so a
        forward move -- which magnifies everything near -- turns the photo into
        blocks. Here every pixel a lifted point won is carried back through the
        move at that point's depth into the source photo and sampled there
        bilinearly, from corners on the same surface only (SEEN_DEPTH_TOL).
        The source photo is the point cloud's own: each point back at the pixel
        it was lifted from, so nothing beyond `background` is needed.

        Sky holes are warped at infinity: the ray turned into the source frame
        (rotation only, as the sky mask itself is decided) and sampled from the
        source's sky pixels, instead of the median sky colour. seen_sky marks
        where that sampling found sky. Everywhere else `seen` is the coarse.
        """
        H, W = point_px.shape
        f, cx, cy = self.cfg.focal_length, self.cfg.cx, self.cfg.cy
        R, t = np.asarray(R, np.float64), np.asarray(t, np.float64)
        pts, cols = background["point_cloud"], background["colours"]
        src = np.zeros((H, W, 3), np.float64)
        src_d = np.zeros((H, W), np.float64)
        src_ok = np.zeros((H, W), bool)
        if len(pts):
            Z = pts[:, 2].astype(np.float64)
            k = np.flatnonzero(Z > 1e-6)
            us = np.rint(pts[k, 0] * f / Z[k] + cx).astype(np.int64)
            vs = np.rint(pts[k, 1] * f / Z[k] + cy).astype(np.int64)
            inb = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
            k, us, vs = k[inb], us[inb], vs[inb]
            src[vs, us] = cols[k]
            src_d[vs, us] = Z[k]
            src_ok[vs, us] = True
        out = coarse.copy()
        vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
        z = np.where(point_px, z_pts, 1.0).astype(np.float64)
        Xs = np.stack([(uu - cx) * z / f, (vv - cy) * z / f, z], -1) @ R + t   # R^T x + t
        m = point_px & (Xs[..., 2] > 0.05)
        with np.errstate(divide="ignore", invalid="ignore"):
            su = np.where(m, cx + f * Xs[..., 0] / Xs[..., 2], 0.0)
            sv = np.where(m, cy + f * Xs[..., 1] / Xs[..., 2], 0.0)
        rgb, got = self._bilinear(src, src_ok, su, sv, np.where(m, Xs[..., 2], 1.0),
                                  src_d, self.SEEN_DEPTH_TOL)
        use = m & got
        out[use] = np.rint(np.clip(rgb[use], 0, 1) * 255).astype(np.uint8)
        seen_sky = np.zeros((H, W), bool)
        sky_src = background.get("sky_mask")
        sky_cols = background.get("sky_colours")
        if (sky_src is not None and np.shape(sky_src) == (H, W) and sky_cols is not None
                and len(sky_cols) and sky_hole.any()):
            sky_src = np.asarray(sky_src, bool)
            if int(sky_src.sum()) == len(sky_cols):
                sky_img = np.zeros((H, W, 3), np.float64)
                sky_img[sky_src] = sky_cols
                with np.errstate(divide="ignore", invalid="ignore"):
                    qu = np.where(sky_hole, cx + f * d_s[..., 0] / d_s[..., 2], 0.0)
                    qv = np.where(sky_hole, cy + f * d_s[..., 1] / d_s[..., 2], 0.0)
                rgb, got = self._bilinear(sky_img, sky_src, qu, qv)
                seen_sky = sky_hole & got
                out[seen_sky] = np.rint(np.clip(rgb[seen_sky], 0, 1) * 255).astype(np.uint8)
        return [out, seen_sky.astype(np.uint8)]


# ─────────────────────────────────────────────────────────────────────────────
#  GROWING THE SCENE: lift a generated view back into 3D (large moves)
# ─────────────────────────────────────────────────────────────────────────────
# A 60 deg move in one shot hands the refiner a coarse render that is mostly
# hole: the task collapses into near-unconditional generation. Stepping it
# (CameraMove.path) only helps if what each step invents is carried into the
# next -- otherwise step 3 sees the same holes step 1 did. These three
# functions do that carrying: give each invented pixel a depth, lift it into
# the source-frame point cloud, and let the renderer treat it like observed
# geometry at the next step. The actors are NOT lifted: they stay the proxies
# built from the source photo, so their geometry cannot drift across steps.
SIMPLE_GROUND_LABELS = (3, 4)          # road, sidewalk
LIFTED_GROUND_LABEL = 3
LIFTED_STRUCTURE_LABEL = 5
# People as rulers (SceneParser.calibrate_depth, Config.real_depth_ruler_m).
RULER_MIN_PX = 100                     # PersonModule's floor for a person
RULER_MIN_ASPECT = 1.5                 # standing: this many times taller than wide
RULER_FEET_LABELS = (3, 4, 6)          # road, sidewalk, vegetation / terrain


def ruler_heights(depth_map: np.ndarray, label_map: np.ndarray, instance_map: np.ndarray,
                  focal_length: float, border_px: int = 2) -> List[float]:
    """
    Heights, in the depth map's metres, of the people a parse found who can
    serve as rulers: at least RULER_MIN_PX pixels; the box clear of the frame
    edge (a body the frame cuts is shorter than it is); standing-shaped,
    RULER_MIN_ASPECT times taller than wide (not a fragment); and on their
    feet -- at least half of the three rows just below the mask's lowest
    pixels is ground, so no car or crowd hides the legs. Each is lifted as
    PersonModule lifts it: pixel height times the median depth over the
    mask, over the focal length.
    """
    h, w = label_map.shape
    person = label_map == 1
    out = []
    for iid in np.unique(instance_map[person]):
        if iid <= 0:
            continue
        m = (instance_map == iid) & person
        if int(m.sum()) < RULER_MIN_PX:
            continue
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if y0 < border_px or x0 < border_px or y1 >= h - border_px or x1 >= w - border_px:
            continue
        if (y1 - y0 + 1) < RULER_MIN_ASPECT * (x1 - x0 + 1):
            continue
        below = label_map[y1 + 1:y1 + 4][:, np.unique(xs[ys >= y1 - 1])]
        if not below.size or float(np.isin(below, RULER_FEET_LABELS).mean()) < 0.5:
            continue
        out.append(float((y1 - y0) * float(np.median(depth_map[m])) / focal_length))
    return out


# Depth edges (Config.real_depth_edge_tau).
DEPTH_EDGE_RADIUS = 2                  # depth_edges' window: 5 x 5 pixels
ACTOR_DEPTH_MIN_KEEP = 0.25            # actor_depth: share of a mask that must be off the edges


def depth_edges(depth_map: np.ndarray, tau: float,
                radius: int = DEPTH_EDGE_RADIUS) -> np.ndarray:
    """
    (H, W) bool: the pixels on a depth edge -- where inverse depth spans more
    than `tau` (1/m) within the (2 radius + 1)^2 window around the pixel.

    Inverse depth because a plane's is linear in the pixel position: a road
    seen from 2.3 m changes by 1 / (f h) = 0.0012 1/m per row (f = 366 px), so
    0.005 across the window, while a person 20 m in front of a wall 40 m away
    spans 0.025 however wide the model's ramp between them. And because a
    camera move of b metres puts f b times two points' inverse-depth difference
    in pixels between them: an edge `tau` lets through can smear at most f tau
    pixels per metre moved (3.7 px at tau = 0.01).
    """
    disp = 1.0 / np.clip(np.asarray(depth_map, np.float32), 0.1, None)
    k = 2 * radius + 1
    return (ndimage.maximum_filter(disp, size=k, mode="nearest")
            - ndimage.minimum_filter(disp, size=k, mode="nearest")) > tau


def actor_depth(depth_map: np.ndarray, mask: np.ndarray,
                edges: Optional[np.ndarray] = None) -> float:
    """An actor's depth: the median over its mask, leaving out the pixels on a
    depth edge (depth_edges) when at least ACTOR_DEPTH_MIN_KEEP of the mask is
    off them. A predicted map ramps toward the background over an actor's rim,
    which pulls the median back (job 3801: people 8% too far at the true
    scale). Without `edges`, the plain median as before."""
    if edges is not None:
        keep = mask & ~edges
        if keep.any() and keep.sum() >= ACTOR_DEPTH_MIN_KEEP * mask.sum():
            return float(np.median(depth_map[keep]))
    return float(np.median(depth_map[mask]))


def fit_ground_plane(background: dict, max_range_m: float = 60.0,
                     min_points: int = 200) -> Optional[np.ndarray]:
    """
    Least-squares ground plane y = a*x + b*z + c in the SOURCE camera frame
    (y down), from the lifted road/sidewalk points, with two rounds of
    outlier trimming (kerbs, lane furniture). Returns (a, b, c) or None when
    there is too little ground, or the fit is not a plausible ground (it must
    lie below the camera and be within ~17 deg of level).
    """
    pts = background.get("point_cloud")
    lbl = background.get("labels")
    if pts is None or lbl is None or len(pts) == 0 or len(lbl) != len(pts):
        return None
    m = (np.isin(lbl, SIMPLE_GROUND_LABELS)
         & (pts[:, 2] > 0.5) & (pts[:, 2] < max_range_m))
    if int(m.sum()) < min_points:
        return None
    P = pts[m].astype(np.float64)
    if len(P) > 50000:
        P = P[np.random.default_rng(0).choice(len(P), 50000, replace=False)]
    A = np.c_[P[:, 0], P[:, 2], np.ones(len(P))]
    coef = np.linalg.lstsq(A, P[:, 1], rcond=None)[0]
    for _ in range(2):
        r = np.abs(A @ coef - P[:, 1])
        keep = r <= max(3.0 * float(np.median(r)), 0.05)
        if int(keep.sum()) < min_points:
            break
        coef = np.linalg.lstsq(A[keep], P[keep, 1], rcond=None)[0]
    a, b, c = (float(x) for x in coef)
    if c <= 0.2 or abs(a) > 0.3 or abs(b) > 0.3:
        return None
    return np.array([a, b, c], dtype=np.float64)


def pushpull_fill(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """
    Fill the unknown pixels of a 2-D map smoothly from the known ones.

    Push-pull (Gortler et al. 1996): average values and validity down an
    image pyramid, then fill each level's gaps from the level above. Every
    filled value is a convex combination of known values, so it can never
    leave their range -- unlike cv2.inpaint on float32, which returned 1/0.88
    deep inside a large hole whose every known value was 1/25. Known pixels
    are returned unchanged; any hole size, including a whole frame half.
    """
    known = known.astype(bool)
    if known.all() or not known.any():
        return values.astype(np.float32).copy()
    v = np.where(known, values, 0.0).astype(np.float32)
    w = known.astype(np.float32)
    pyr = [(v, w)]
    while min(v.shape) > 1:
        size = (max(1, v.shape[1] // 2), max(1, v.shape[0] // 2))
        v = cv2.resize(v, size, interpolation=cv2.INTER_AREA)
        w = cv2.resize(w, size, interpolation=cv2.INTER_AREA)
        pyr.append((v, w))
    v, w = pyr[-1]
    est = np.where(w > 1e-8, v / np.maximum(w, 1e-8), 0.0).astype(np.float32)
    for v, w in reversed(pyr[:-1]):
        up = cv2.resize(est, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)
        wc = np.clip(w, 0.0, 1.0)
        # v is premultiplied: weight*mean. Blend in the coarser estimate for
        # whatever weight this level is missing.
        est = (v + (1.0 - wc) * up).astype(np.float32)
    return np.where(known, values, est).astype(np.float32)


def complete_hole_depth(depth: np.ndarray, fill_mask: np.ndarray,
                        move: CameraMove, cfg: "Config",
                        ground: Optional[np.ndarray] = None,
                        max_depth_m: float = 80.0
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Give every `fill_mask` pixel of a target-view depth map a depth.

    depth: (H,W) target-frame Z from CoarseRenderer.render(return_depth=True),
    0 where nothing landed. Returns (completed depth, on_ground) where
    on_ground marks the filled pixels whose depth came from the ground plane.
    A filled pixel gets 0 (= do not lift) if neither source reaches it
    within max_depth_m.

    Two estimates, and the NEARER one along each ray wins -- a ray hits
    either the ground or whatever stands on it first:
      1. inverse depth filled from the surrounding known pixels
         (pushpull_fill). Inverse depth, not depth, because for any PLANE 1/Z
         is an affine function of (u, v): smooth interpolation of it
         continues a facade or a road far better than interpolating Z.
      2. the ray's exact intersection with the fitted ground plane, which is
         what keeps a large disoccluded stretch of road from being extruded
         vertically off the nearest building edge.
    """
    H, W = depth.shape
    out = depth.astype(np.float32).copy()
    on_ground = np.zeros((H, W), dtype=bool)
    fill_mask = fill_mask.astype(bool)
    if not fill_mask.any():
        return out, on_ground
    known = depth > 0
    if known.any():
        inv = np.where(known, 1.0 / np.maximum(depth, 1e-3), 0.0).astype(np.float32)
        inv_fill = pushpull_fill(inv, known)
    else:
        inv_fill = np.full((H, W), 1.0 / max_depth_m, np.float32)

    if ground is not None:
        R = move.rotation().astype(np.float64)
        t = move.translation().astype(np.float64)
        vv, uu = np.nonzero(fill_mask)
        d_t = np.stack([(uu - cfg.cx) / cfg.focal_length,
                        (vv - cfg.cy) / cfg.focal_length,
                        np.ones(len(uu))], axis=1)
        d_s = d_t @ R                         # R^T d, row-vector form
        a, b, c = ground
        denom = d_s[:, 1] - a * d_s[:, 0] - b * d_s[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (a * t[0] + b * t[2] + c - t[1]) / denom
        ok = np.isfinite(lam) & (lam > 0.3) & (lam < max_depth_m)
        inv_g = np.zeros((H, W), np.float32)
        inv_g[vv[ok], uu[ok]] = 1.0 / lam[ok]
        on_ground = fill_mask & (inv_g > inv_fill)
        inv_fill = np.where(on_ground, inv_g, inv_fill)

    z = np.where(inv_fill > 1.0 / max_depth_m,
                 1.0 / np.maximum(inv_fill, 1e-6), 0.0).astype(np.float32)
    out[fill_mask] = z[fill_mask]
    on_ground &= out > 0
    return out, on_ground


def lift_view_into_background(background: dict, image_rgb: np.ndarray,
                              depth: np.ndarray, mask: np.ndarray,
                              labels: np.ndarray, move: CameraMove,
                              cfg: "Config") -> dict:
    """
    A COPY of `background` with the `mask` pixels of a target-view image
    added as points. Inverse of the renderer's projection: back-project at
    the given target-frame depth, then p_src = R^T p_tgt + t. Re-rendering
    at the same `move` therefore puts every lifted pixel back where it came
    from, with its colour. Lifted points get instance id 0 (they are not an
    observed actor) and the given simple labels. Pixels with depth <= 0 are
    skipped.
    """
    mask = mask.astype(bool) & (depth > 0)
    vv, uu = np.nonzero(mask)
    n0 = len(background["point_cloud"])
    if len(vv) == 0:
        return dict(background)
    z = depth[vv, uu].astype(np.float64)
    p_t = np.stack([(uu - cfg.cx) * z / cfg.focal_length,
                    (vv - cfg.cy) * z / cfg.focal_length, z], axis=1)
    p_s = p_t @ move.rotation().astype(np.float64) + move.translation().astype(np.float64)
    out = dict(background)
    out["point_cloud"] = np.concatenate(
        [np.asarray(background["point_cloud"], np.float32), p_s.astype(np.float32)], 0)
    out["colours"] = np.concatenate(
        [np.asarray(background["colours"], np.float32),
         image_rgb[vv, uu].astype(np.float32) / 255.0], 0)
    for key, new in (("labels", labels[vv, uu]),
                     ("instance_ids", np.zeros(len(vv)))):
        old = background.get(key)
        old = (np.zeros(n0, np.int32) if old is None or len(old) != n0
               else np.asarray(old))
        out[key] = np.concatenate([old, new.astype(old.dtype)], 0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  REFINEMENT NETWORK (ControlNet-style)
# ─────────────────────────────────────────────────────────────────────────────
class ControlNetEncoder(nn.Module):
    """
    Lightweight ControlNet encoder branch.
    Processes the conditioning stack and produces feature maps
    at 4 resolution levels to inject into the main U-Net decoder.
    """

    def __init__(self, in_channels: int, channels: List[int]):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.downs  = nn.ModuleList()
        c_in = in_channels
        for c_out in channels:
            # Same-resolution conv only — downsampling is a separate step
            # below, applied AFTER the feature for this stage is captured.
            # (Previously the stride-2 conv was bundled INTO this block
            # before capture, so every returned feature was already one
            # downsample ahead of where RefinementUNet.forward's decoder
            # loop expects it — see forward()'s docstring note.)
            self.blocks.append(nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.GroupNorm(min(8, c_out), c_out),
                nn.SiLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.GroupNorm(min(8, c_out), c_out),
                nn.SiLU(),
            ))
            self.downs.append(nn.Conv2d(c_out, c_out, 3, padding=1, stride=2))
            c_in = c_out
        # Zero-conv layers (ControlNet initialisation)
        self.zero_convs = nn.ModuleList([
            nn.Conv2d(c, c, 1) for c in channels
        ])
        for zc in self.zero_convs:
            nn.init.zeros_(zc.weight)
            nn.init.zeros_(zc.bias)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Returns one feature map per stage, at resolutions [H, H/2, H/4,
        H/8] for an H-sized input (channels growing as configured) —
        i.e. the SAME resolutions as RefinementUNet's own `enc_feats`
        (captured before that stage's downsample too), so
        `ctrl_features[-(i+1)]` lines up spatially with `enc_feats_rev[i]`
        at every decoder step. The previous version captured features
        AFTER an internal downsample, landing one level short at
        [H/2, H/4, H/8, H/16] instead — which `torch.cat` can't
        reconcile with the decoder's actual tensor at that step; this
        never surfaced as an error until the first real forward pass.
        """
        features = []
        h = x
        for block, down, zc in zip(self.blocks, self.downs, self.zero_convs):
            h = block(h)             # same resolution as h going in
            features.append(zc(h))   # capture BEFORE downsampling
            h = down(h)              # now downsample for the next stage
        return features


class UNetBlock(nn.Module):
    """Standard residual U-Net block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int = 0):
        super().__init__()
        self.conv1  = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2  = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1  = nn.GroupNorm(min(8, out_ch), out_ch)
        self.norm2  = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act    = nn.SiLU()
        self.skip   = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.time_proj = (nn.Linear(time_emb_dim, out_ch)
                          if time_emb_dim > 0 else None)

    def forward(self, x: torch.Tensor,
                t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class RefinementUNet(nn.Module):
    """
    U-Net that takes the coarse render + conditioning and produces
    the refined novel view image.

    Inputs (channel-concatenated):
      - Coarse render:    3 ch (RGB)
      - Hole mask:        1 ch
      - Source image:     3 ch (appearance reference)
      - Semantic map:     8 ch (one-hot TARGET-view labels, 8 classes)
    Total input: 15 channels. The camera move (DELTA_DIM values, see
    CameraMove.encode) enters as a time-like embedding, not as channels.

    Output:
      - Refined image:    3 ch (RGB)
    """

    N_CATEGORIES = 8    # 0=unknown, 1=person, 2=vehicle, ... 7=sky

    def __init__(self, cfg: Config = CFG):
        super().__init__()
        self.cfg = cfg
        ch       = cfg.unet_channels   # e.g. [64, 128, 256, 512]

        # Camera delta → time-like embedding
        self.delta_embed = nn.Sequential(
            nn.Linear(DELTA_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, 256),
            nn.SiLU(),
        )

        # Input: 3 (coarse) + 1 (hole) + 3 (src) + 8 (seg one-hot) = 15 ch
        # Camera delta injected via time embedding
        in_channels = 3 + 1 + 3 + self.N_CATEGORIES

        # ControlNet encoder for conditioning
        self.ctrl_encoder = ControlNetEncoder(in_channels, ch)

        # Main U-Net encoder
        self.enc_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        c_in = in_channels
        for c_out in ch:
            self.enc_blocks.append(UNetBlock(c_in, c_out, time_emb_dim=256))
            self.down_samples.append(nn.Conv2d(c_out, c_out, 3, stride=2, padding=1))
            c_in = c_out

        # Bottleneck
        self.bottleneck = UNetBlock(ch[-1], ch[-1], time_emb_dim=256)

        # U-Net decoder
        self.dec_blocks   = nn.ModuleList()
        self.up_samples   = nn.ModuleList()
        ch_rev = list(reversed(ch))
        for i, c_out in enumerate(ch_rev):
            c_skip = c_out
            c_ctrl = c_out
            c_in_dec = (ch_rev[i-1] if i > 0 else ch[-1]) + c_skip + c_ctrl
            self.up_samples.append(nn.ConvTranspose2d(
                ch_rev[i-1] if i > 0 else ch[-1],
                ch_rev[i-1] if i > 0 else ch[-1],
                2, stride=2
            ))
            self.dec_blocks.append(UNetBlock(c_in_dec, c_out, time_emb_dim=256))

        # Output head
        self.out_conv = nn.Sequential(
            nn.Conv2d(ch[0], 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 3, 1),
            nn.Tanh(),
        )

    def forward(self, coarse: torch.Tensor, hole_mask: torch.Tensor,
                src_image: torch.Tensor, seg_onehot: torch.Tensor,
                delta: torch.Tensor) -> torch.Tensor:
        """
        Args:
          coarse:     (B, 3, H, W) coarse render in [-1, 1]
          hole_mask:  (B, 1, H, W) binary float
          src_image:  (B, 3, H, W) source image in [-1, 1]
          seg_onehot: (B, 8, H, W) one-hot category map
          delta:      (B, 5)       camera delta encoding

        Returns:
          (B, 3, H, W) refined image in [-1, 1]
        """
        # Time-like embedding from camera delta
        t_emb = self.delta_embed(delta)   # (B, 256)

        # Build conditioning tensor
        x = torch.cat([coarse, hole_mask, src_image, seg_onehot], dim=1)
        # (B, 15, H, W)

        # ControlNet features
        ctrl_features = self.ctrl_encoder(x)   # list of 4 feature maps

        # Encoder
        enc_feats = []
        h = x
        for enc_block, down in zip(self.enc_blocks, self.down_samples):
            h = enc_block(h, t_emb)
            enc_feats.append(h)
            h = down(h)

        # Bottleneck
        h = self.bottleneck(h, t_emb)

        # Decoder with skip connections + ControlNet injection
        enc_feats_rev = list(reversed(enc_feats))
        for i, (up, dec_block) in enumerate(
                zip(self.up_samples, self.dec_blocks)):
            h = up(h)
            skip = enc_feats_rev[i]
            ctrl = ctrl_features[-(i+1)]

            # Match spatial size (may differ by 1 pixel due to striding)
            if h.shape[2:] != skip.shape[2:]:
                h = F.interpolate(h, size=skip.shape[2:],
                                  mode="bilinear", align_corners=False)

            h = torch.cat([h, skip, ctrl], dim=1)
            h = dec_block(h, t_emb)

        # Residual output: predict a correction to the coarse render, not
        # the whole image from scratch through a 32x32 bottleneck. The
        # correction is gated -- full strength inside holes (nothing real
        # there to preserve), only cfg.residual_solid_gain outside them, so
        # the splat + sky-filled geometry survives instead of being blurred
        # away (an ungated residual just learned raw ~= mean - coarse).
        # Was: return self.out_conv(h)
        raw = self.out_conv(h)
        if raw.shape[2:] != coarse.shape[2:]:
            raw = F.interpolate(raw, size=coarse.shape[2:],
                                mode="bilinear", align_corners=False)
        g = self.cfg.residual_solid_gain
        gate = g + (1.0 - g) * hole_mask          # (B,1,H,W): g outside, 1 inside
        return (coarse + raw * gate).clamp(-1.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
#  DISCRIMINATOR (for adversarial loss)
# ─────────────────────────────────────────────────────────────────────────────
class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator. Classifies 70×70 image patches as real/fake.
    """

    def __init__(self, in_ch: int = 6):
        # in_ch: 3 (coarse) + 3 (real/generated) = 6
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, stride=1, padding=1),
            nn.GroupNorm(8, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, stride=1, padding=1),
        )

    def forward(self, coarse: torch.Tensor,
                image: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([coarse, image], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
#  PERCEPTUAL LOSS (VGG features)
# ─────────────────────────────────────────────────────────────────────────────
class PerceptualLoss(nn.Module):
    """
    Computes perceptual loss using VGG16 feature maps.
    Uses relu1_2, relu2_2, relu3_3 layers.
    """

    def __init__(self, device: str = "cpu"):
        super().__init__()
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        except Exception:
            from torchvision.models import vgg16
            vgg = vgg16(pretrained=False).features

        self.slice1 = nn.Sequential(*[vgg[i] for i in range(4)])
        self.slice2 = nn.Sequential(*[vgg[i] for i in range(4, 9)])
        self.slice3 = nn.Sequential(*[vgg[i] for i in range(9, 16)])

        for p in self.parameters():
            p.requires_grad = False

        self.to(device)

        # ImageNet normalisation
        self.register_buffer("mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer("std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        # x in [-1, 1] → ImageNet normalised
        x = (x + 1.0) / 2.0
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        pred_n   = self._normalise(pred)
        target_n = self._normalise(target)

        loss = 0.0
        p, t = pred_n, target_n
        for slc in [self.slice1, self.slice2, self.slice3]:
            p = slc(p)
            t = slc(t)
            loss += F.l1_loss(p, t.detach())

        return loss


# ─────────────────────────────────────────────────────────────────────────────
#  FULL PIPELINE (INFERENCE)
# ─────────────────────────────────────────────────────────────────────────────
class Pipeline2:
    """
    Full Pipeline 2 inference wrapper.
    Orchestrates: SceneParser → PersonModule → VehicleModule →
                  BackgroundModule → SceneGraph → CoarseRenderer →
                  RefinementUNet → output image
    """

    def __init__(self, refinement_model: Optional[RefinementUNet] = None,
                 cfg: Config = CFG, device: str = "cpu"):
        """
        refinement_model is optional so this class can also be built as
        a "parts only" scene-composition pipeline — person/vehicle/
        background extraction + coarse rendering, no refinement network
        attached — for callers that bring their own refinement model
        (see pipeline2_controlnet.py's ControlNetTrainer, which reuses
        person_mod/vehicle_mod/bg_mod via CoarseBatchBuilder but trains
        a ControlNet+SD backbone instead of RefinementUNet). run() below
        still requires self.net and will raise clearly if called on a
        parts-only instance.
        """
        self.cfg         = cfg
        self.device      = device
        self.parser      = SceneParser(cfg)
        self.person_mod  = PersonModule(cfg)
        self.vehicle_mod = VehicleModule(cfg)
        self.bg_mod      = BackgroundModule(cfg)
        self.renderer    = CoarseRenderer(cfg)
        self.net         = refinement_model.to(device).eval() \
            if refinement_model is not None else None

        self.normalize   = T.Normalize(mean=[0.5]*3, std=[0.5]*3)
        self.to_tensor   = T.ToTensor()

    def _seg_to_onehot(self, label_map: np.ndarray,
                        n_classes: int = 8) -> torch.Tensor:
        """Convert HxW label map to (1, n_classes, H, W) one-hot tensor."""
        h, w = label_map.shape
        onehot = np.zeros((n_classes, h, w), dtype=np.float32)
        for c in range(n_classes):
            onehot[c] = (label_map == c).astype(np.float32)
        return torch.from_numpy(onehot).unsqueeze(0)

    def _encode_delta(self, move: CameraMove) -> torch.Tensor:
        """(1, DELTA_DIM) network encoding of a camera move."""
        return move.encode(self.cfg).unsqueeze(0)

    def build_scene(self, parsed: dict, image_np: np.ndarray,
                    actors_meta: Optional[list] = None) -> dict:
        """
        Parsed source view -> the composable scene: person billboards,
        vehicle meshes, the lifted point cloud and the scene graph. The one
        implementation behind Pipeline2.run, CoarseBatchBuilder.render_raw
        and the provenance / compositional scene builders.

        actors_meta must be None unless Config.instance_ids_match_actor_ids:
        stock CARLA instance labels are Unreal object ids, not carla.Actor
        ids, and a false join would hand an actor the wrong size.
        """
        persons_raw = self.person_mod.extract_instances(
            parsed, image_np, actors_meta=actors_meta)
        persons_3d = [self.person_mod.build_3d_proxy(p) for p in persons_raw]
        for p_raw, p_3d in zip(persons_raw, persons_3d):
            p_3d["mask"]        = p_raw["mask"]
            p_3d["depth_m"]     = p_raw["depth_m"]
            p_3d["position_3d"] = p_raw["position_3d"]
            p_3d["bbox"]        = p_raw["bbox"]
            p_3d["crop"]        = p_raw["crop"]
            p_3d["height_m"]    = p_raw["height_m"]

        vehicles_3d = self.vehicle_mod.extract_instances(
            parsed, image_np, actors_meta=actors_meta)

        background = self.bg_mod.build(parsed, image_np)

        graph = SceneGraph(self.cfg)
        for obj in persons_3d + vehicles_3d:
            graph.add_node(obj)
        graph.infer_edges(persons_3d, vehicles_3d, background)
        return {"persons": persons_3d, "vehicles": vehicles_3d,
                "background": background, "graph": graph}

    def render_scene(self, scene: dict, move: CameraMove, **kw) -> tuple:
        """CoarseRenderer.render on a build_scene() result."""
        return self.renderer.render(scene["persons"], scene["vehicles"],
                                    scene["background"], scene["graph"],
                                    move=move, **kw)

    @torch.no_grad()
    def run(self, image_np: np.ndarray,
            delta_pitch: float = 0.0, delta_yaw: float = 0.0,
            delta_height: float = 0.0,
            gt_depth:    Optional[np.ndarray] = None,
            gt_seg:      Optional[np.ndarray] = None,
            gt_instance: Optional[np.ndarray] = None,
            actors_meta: Optional[list]       = None,
            gt_seg_is_simple: bool = False,
            move: Optional[CameraMove] = None
            ) -> dict:
        """
        Run the full pipeline on a single image.

        Args:
          image_np:     (H, W, 3) uint8 RGB input image
          move:         the camera move (CameraMove). If None, built from
                        delta_pitch (+ = tilt down), delta_yaw (+ = turn
                        right) and delta_height (+ = up), metres/degrees.
          gt_depth / gt_seg / gt_instance: CARLA ground truth when available
          actors_meta:  CARLA actor list (only used when
                        Config.instance_ids_match_actor_ids)
          gt_seg_is_simple: True when gt_seg is already simple 0-7 labels
                        (anything from a CARLADataset batch)

        Returns dict with:
          coarse_render: (H, W, 3) uint8
          hole_mask:     (H, W) uint8
          target_seg:    (H, W) int32  target-view labels (the conditioning)
          refined:       (H, W, 3) uint8
          parsed:        scene parse dict
        """
        if self.net is None:
            raise RuntimeError(
                "Pipeline2.run() needs a refinement model, but this "
                "instance was built without one (refinement_model=None) "
                "-- it's a parts-only instance for scene composition. "
                "Pass a RefinementUNet to Pipeline2() to use run()."
            )
        if move is None:
            move = CameraMove.from_pitch_yaw_height(delta_pitch, delta_yaw,
                                                    delta_height)

        H, W = self.cfg.image_h, self.cfg.image_w
        image_np = cv2.resize(image_np, (W, H))

        parsed = self.parser.parse(image_np, gt_depth, gt_seg, gt_instance,
                                    gt_seg_is_simple=gt_seg_is_simple)
        instance_actor_meta = (
            actors_meta if self.cfg.instance_ids_match_actor_ids else None
        )
        scene = self.build_scene(parsed, image_np, instance_actor_meta)
        coarse, hole_mask, seg_tgt = self.render_scene(scene, move,
                                                       return_seg=True)

        coarse_t     = self.normalize(self.to_tensor(coarse)).unsqueeze(0).to(self.device)
        hole_t       = torch.from_numpy(hole_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        src_t        = self.normalize(self.to_tensor(image_np)).unsqueeze(0).to(self.device)
        # TARGET-view labels: the coarse render and hole mask are target-view,
        # so the seg channels must be too (they used to be the source's).
        seg_onehot   = self._seg_to_onehot(seg_tgt).to(self.device)
        delta_t      = self._encode_delta(move).to(self.device)

        refined_t    = self.net(coarse_t, hole_t, src_t, seg_onehot, delta_t)
        refined_np = (refined_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
                      + 1.0) / 2.0 * 255.0
        refined_np = np.clip(refined_np, 0, 255).astype(np.uint8)

        return {
            "coarse_render": coarse,
            "hole_mask":     hole_mask,
            "target_seg":    seg_tgt,
            "refined":       refined_np,
            "parsed":        parsed,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────────────────────────
class CoarseBatchBuilder:
    """
    Shared coarse-render pipeline (scene parse -> mesh alignment -> render,
    with on-disk caching) for any training loop that needs a rendered
    coarse conditioning image from a CARLADataset batch. Extracted out of
    Trainer so this (expensive, fully deterministic-per-sample) computation
    and its cache are written and read exactly once no matter which
    downstream model consumes it — Trainer (GAN) and pipeline2_controlnet.py
    both use this same class, so a cache warmed by one benefits the other.

    Value range/dtype is deliberately left to the caller: render_raw()
    returns raw numpy (uint8 coarse image, uint8 hole mask, int32 TARGET-view
    seg map), not tensors — the GAN trainer wants [-1,1] normalized, a diffusion
    ControlNet wants [0,1], and this class shouldn't need to know which.
    """

    def __init__(self, cfg: Config, pipeline2: "Pipeline2", data_dir: str,
                 cache_dir: Optional[str] = None, use_cache: bool = True):
        self.cfg       = cfg
        self.pipeline  = pipeline2
        self.use_cache = use_cache
        # Defaults to a subdirectory of data_dir (not output_dir) so the
        # cache is scoped to "this dataset" and reused across different
        # training runs/configs against it, rather than rebuilt per run;
        # override cache_dir if data_dir is a read-only/shared mount.
        self.cache_dir = Path(cache_dir) if cache_dir else Path(data_dir) / "_coarse_cache"
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._renderer = CoarseRenderer(cfg)

    def cache_status(self) -> str:
        """One-line summary for a startup log message."""
        if not self.use_cache:
            return "DISABLED (--no_coarse_cache) — recomputing every sample every epoch"
        n_cached = len(list(self.cache_dir.glob(f"*_v{self.cfg.coarse_cache_key()}.npz")))
        return f"ENABLED at {self.cache_dir} (v{self.cfg.coarse_cache_key()}, {n_cached} already cached)"

    def _load_cache(self, sample_name: str
                     ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Read a cached (coarse, hole, target seg), or None on a miss/corrupt file."""
        if not self.use_cache:
            return None
        path = self.cache_dir / f"{sample_name}_v{self.cfg.coarse_cache_key()}.npz"
        if not path.exists():
            return None
        try:
            with np.load(path) as npz:
                return npz["coarse"], npz["hole"], npz["seg"].astype(np.int32)
        except Exception as e:
            log.warning(f"Coarse-cache read failed for {sample_name}, "
                        f"recomputing: {e}")
            return None

    def _save_cache(self, sample_name: str, coarse: np.ndarray, hole: np.ndarray,
                    seg: np.ndarray):
        """
        Write a (coarse, hole, target seg) triple to the cache. Writes to a temp file
        then renames into place (atomic on both POSIX and Windows) so a
        second job writing the same cache concurrently (e.g. two sbatch
        runs sharing one data_dir) can't leave a torn/corrupt file for a
        third reader — worst case is redundant work, never corruption.
        """
        if not self.use_cache:
            return
        path = self.cache_dir / f"{sample_name}_v{self.cfg.coarse_cache_key()}.npz"
        tmp_path = path.with_suffix(unique_tmp_suffix(".npz"))
        try:
            np.savez_compressed(tmp_path, coarse=coarse, hole=hole,
                                seg=seg.astype(np.uint8))
            os.replace(tmp_path, path)
        except Exception as e:
            log.warning(f"Coarse-cache write failed for {sample_name}: {e}")
            tmp_path.unlink(missing_ok=True)

    def compute_instance_boxes(self, seg_np: np.ndarray,
                                instance_np: np.ndarray,
                                min_area: int = 64
                                ) -> List[Tuple[int, int, int, int]]:
        """
        (y0, y1, x0, x1) pixel boxes for each foreground (person/vehicle)
        instance, from a simple-labelled seg map + real instance-ID map.
        Used to build a per-instance crop loss.
        """
        boxes = []
        fg_mask = (seg_np == 1) | (seg_np == 2)
        ids = np.unique(instance_np[fg_mask])
        ids = ids[ids > 0]
        for iid in ids:
            m = (instance_np == iid) & fg_mask
            if m.sum() < min_area:
                continue
            ys, xs = np.where(m)
            boxes.append((int(ys.min()), int(ys.max()) + 1,
                          int(xs.min()), int(xs.max()) + 1))
        return boxes

    def render_raw(self, batch: dict, index: int) -> tuple:
        """
        Compute (or fetch from cache) the raw coarse render for ONE
        sample at `index` in a collated CARLADataset batch.

        Returns (coarse uint8 HxWx3 RGB, hole uint8 HxW, seg int32 HxW),
        where seg is the TARGET-view simple 0-7 label map rendered with the
        coarse image. (Until 2026-09-23 this returned the SOURCE-view seg,
        so 8 of the 12 conditioning channels described a different view
        from the coarse render beside them.)
        """
        sample_name = batch["sample_name"][index]
        cached = self._load_cache(sample_name)
        if cached is not None:
            return cached

        loaded = batch.get("src_maps_loaded")
        if loaded is not None and not bool(loaded[index]):
            raise RuntimeError(
                f"coarse-render cache MISS for {sample_name} with the dataset in "
                f"lean='cache' mode (--lean_data): the source depth/seg/instance "
                f"maps were deliberately not loaded, so there is nothing to render "
                f"from. Warm the cache first (one epoch without --lean_data), or "
                f"check --coarse_cache_dir and Config.coarse_cache_version "
                f"(v{self.cfg.coarse_cache_key()}).")

        src_np = ((batch["src_rgb"][index].permute(1, 2, 0).numpy()
                   + 1.0) / 2.0 * 255).astype(np.uint8)
        depth_np = batch["src_depth"][index, 0].numpy()
        # Already simple 0-7 labels (CARLADataset._load_seg remaps at load
        # time), so `parsed` is built here rather than via SceneParser.parse.
        seg_np = batch["src_seg"][index, 0].numpy().astype(np.int32)
        instance_np = batch["src_instance"][index, 0].numpy().astype(np.int32)
        actors_meta = json.loads(batch["actors_meta_json"][index])
        # Config.source_geometry = "estimated" (2026-11-11): the batch's source
        # maps are the estimators' (CARLADataset._load_estimated), so this is
        # the scene pipeline2_provenance.scene_from_carla_batch_estimated
        # builds: no simulator metadata, and the pixels on a depth edge left
        # out of the lift (Config.real_depth_edge_tau).
        estimated = getattr(self.cfg, "source_geometry", "gt") == "estimated"
        instance_actor_meta = (
            actors_meta if self.cfg.instance_ids_match_actor_ids and not estimated else None
        )
        move = CameraMove.decode(batch["delta"][index], self.cfg)

        thing_mask = (seg_np == 1) | (seg_np == 2)   # person, vehicle
        parsed = {
            "depth_map":    depth_np,
            "label_map":    seg_np,
            "instance_map": np.where(thing_mask, instance_np, 0),
            "confidence":   np.ones_like(depth_np, dtype=np.float32),
        }
        if estimated:
            parsed["depth_predicted"] = True
            parsed = with_depth_edges(parsed, self.cfg)
        scene = self.pipeline.build_scene(parsed, src_np, instance_actor_meta)
        coarse, hole, seg_tgt = self._renderer.render(
            scene["persons"], scene["vehicles"], scene["background"],
            scene["graph"], move=move, return_seg=True)
        self._save_cache(sample_name, coarse, hole, seg_tgt)
        return coarse, hole, seg_tgt


class Trainer:
    """
    Trains the RefinementUNet on paired CARLA data.
    Uses pixel loss + perceptual loss + adversarial loss.
    Saves checkpoints and logs metrics to a JSON file.
    """

    def __init__(self, cfg: Config, data_dir: str, output_dir: str,
                 coarse_cache_dir: Optional[str] = None,
                 use_coarse_cache: bool = True):
        self.cfg        = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device     = cfg.device

        # Models
        self.generator     = RefinementUNet(cfg).to(self.device)
        self.discriminator = PatchDiscriminator(in_ch=6).to(self.device)
        self.perceptual    = PerceptualLoss(device=self.device)
        self.pipeline      = Pipeline2(self.generator, cfg, self.device)

        # See _build_coarse_batch: caches the expensive, fully
        # deterministic-per-sample coarse render instead of recomputing
        # it from scratch every epoch.
        self.coarse_builder = CoarseBatchBuilder(
            cfg, self.pipeline, data_dir,
            cache_dir=coarse_cache_dir, use_cache=use_coarse_cache
        )

        # Optimisers
        self.opt_g = optim.AdamW(self.generator.parameters(),
                                  lr=cfg.lr, betas=(0.5, 0.999))
        self.opt_d = optim.AdamW(self.discriminator.parameters(),
                                  lr=cfg.lr * cfg.d_lr_multiplier, betas=(0.5, 0.999))

        self.sched_g = optim.lr_scheduler.ExponentialLR(
            self.opt_g, gamma=cfg.lr_decay)
        self.sched_d = optim.lr_scheduler.ExponentialLR(
            self.opt_d, gamma=cfg.lr_decay)

        # Data
        train_ds = CARLADataset(data_dir, cfg, split="train",
                                 val_split=cfg.val_split)
        val_ds   = CARLADataset(data_dir, cfg, split="val",
                                 val_split=cfg.val_split)

        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True
        )
        self.val_loader   = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=2, pin_memory=True
        )

        self.history   = []
        self._best_val = float("inf")

        log.info(f"Trainer initialised | device={self.device} "
                 f"| train={len(train_ds)} | val={len(val_ds)}")
        log.info(f"Coarse-render cache: {self.coarse_builder.cache_status()}")

    def _build_coarse_batch(self, batch: dict
                             ) -> Tuple[torch.Tensor, torch.Tensor,
                                        torch.Tensor, list]:
        """
        Build coarse renders for a batch using the full pipeline stages
        1-3a — including persons and vehicles. v1 rendered background
        only here (see the module docstring, Fix 1): the refinement
        network never saw a rendered person or vehicle during training,
        only at inference, which is a train/inference mismatch on
        exactly the objects this pipeline is supposed to handle.

        Runs on CPU for each sample, then stacks into batch tensors. The
        expensive part (scene parse -> mesh alignment -> render) is a
        pure function of that sample's on-disk data — same source image,
        same delta, every epoch — so it's cached to disk on first
        computation and reused for the rest of training instead of
        redone from scratch every epoch (previously: up to num_epochs x
        redundant CPU work on the most expensive stage of each step; see
        Config.coarse_cache_version and Trainer.__init__). The one
        non-determinism this freezes is VehicleLibrary's +/-10% random
        size jitter across its cfg.align_candidates search when no GT
        size is available (the default) — incidental noise from a
        best-fit search, not intentional augmentation, so losing it
        across epochs isn't expected to matter and arguably helps by
        giving the network a stable target instead of a moving one.

        Returns (coarse_batch, hole_batch, seg_onehot_batch, instance_boxes)
        where instance_boxes is a list (len B) of lists of (y0,y1,x0,x1)
        target-view foreground boxes, used by the per-instance loss.
        """
        B = batch["src_rgb"].shape[0]
        coarse_list      = []
        hole_list        = []
        seg_onehot_list  = []
        instance_boxes   = []

        to_tensor = T.ToTensor()
        normalize = T.Normalize([0.5]*3, [0.5]*3)

        for i in range(B):
            coarse, hole, seg_np = self.coarse_builder.render_raw(batch, i)

            coarse_t = normalize(to_tensor(coarse))   # (3, H, W) [-1,1]
            hole_t   = torch.from_numpy(hole.astype(np.float32)).unsqueeze(0)

            # One-hot seg
            n_cls   = RefinementUNet.N_CATEGORIES
            onehot  = np.zeros((n_cls, self.cfg.image_h, self.cfg.image_w),
                                dtype=np.float32)
            for c in range(n_cls):
                onehot[c] = (seg_np == c).astype(np.float32)

            coarse_list.append(coarse_t)
            hole_list.append(hole_t)
            seg_onehot_list.append(torch.from_numpy(onehot))

            # Target-view instance boxes for the per-instance loss (Fix 5)
            tgt_seg_np  = batch["tgt_seg"][i, 0].numpy().astype(np.int32)
            tgt_inst_np = batch["tgt_instance"][i, 0].numpy().astype(np.int32)
            instance_boxes.append(self.coarse_builder.compute_instance_boxes(
                tgt_seg_np, tgt_inst_np, min_area=self.cfg.instance_min_area
            ))

        coarse_batch    = torch.stack(coarse_list,     dim=0).to(self.device)
        hole_batch      = torch.stack(hole_list,       dim=0).to(self.device)
        seg_onehot_batch = torch.stack(seg_onehot_list, dim=0).to(self.device)

        return coarse_batch, hole_batch, seg_onehot_batch, instance_boxes

    def _compute_instance_loss(self, refined: torch.Tensor,
                                target: torch.Tensor,
                                instance_boxes: list) -> torch.Tensor:
        """
        Per-instance crop L1 loss (Fix 5). The whole-image losses above
        can look fine on average while individual objects in a crowded
        scene are still wrong (merged, duplicated, misplaced, or just
        blurry) — a handful of bad pixels per instance barely moves a
        whole-image average. This scores each foreground instance's own
        crop directly instead of leaving it to average out.
        """
        losses = []
        for b, boxes in enumerate(instance_boxes):
            for (y0, y1, x0, x1) in boxes:
                if y1 <= y0 or x1 <= x0:
                    continue
                pred_crop = refined[b:b+1, :, y0:y1, x0:x1]
                tgt_crop  = target[b:b+1, :, y0:y1, x0:x1]
                losses.append(F.l1_loss(pred_crop, tgt_crop))
        if len(losses) == 0:
            return torch.zeros((), device=refined.device)
        return torch.stack(losses).mean()

    def _compute_generator_loss(self, refined: torch.Tensor,
                                 target: torch.Tensor,
                                 coarse: torch.Tensor,
                                 hole_mask: torch.Tensor,
                                 instance_boxes: Optional[list] = None
                                 ) -> dict:
        """Compute combined pixel + perceptual + adversarial + per-instance
        generator loss."""
        # Pixel loss weighting (B, 1, H, W):
        #   - full weight outside holes, cfg.hole_pixel_weight inside them
        #     (the target IS known in holes, so learn it -- just trust it
        #     a bit less than the geometry-backed pixels)
        #   - further upweighted inside the target-view person/vehicle
        #     boxes; foreground is <1% of pixels, so a plain mean lets the
        #     network ignore exactly the objects this pipeline exists to render
        weight = (1.0 - hole_mask) + self.cfg.hole_pixel_weight * hole_mask
        if instance_boxes is not None:
            for b, boxes in enumerate(instance_boxes):
                for (y0, y1, x0, x1) in boxes:
                    if y1 <= y0 or x1 <= x0:
                        continue
                    weight[b, :, y0:y1, x0:x1] *= self.cfg.fg_pixel_weight
        pixel_loss  = (weight * F.l1_loss(refined, target,
                                           reduction="none")).mean()

        # Perceptual loss
        perc_loss = self.perceptual(refined, target)

        # Adversarial loss (generator wants discriminator to predict 'real')
        fake_score  = self.discriminator(coarse, refined)
        adv_loss    = F.binary_cross_entropy_with_logits(
            fake_score,
            torch.ones_like(fake_score)
        )

        if instance_boxes is not None:
            instance_loss = self._compute_instance_loss(refined, target, instance_boxes)
        else:
            instance_loss = torch.zeros((), device=refined.device)

        total = (self.cfg.lambda_pixel       * pixel_loss
                 + self.cfg.lambda_perceptual * perc_loss
                 + self.cfg.lambda_adversarial * adv_loss
                 + self.cfg.lambda_instance    * instance_loss)

        return {
            "total":       total,
            "pixel":       pixel_loss.item(),
            "perceptual":  perc_loss.item(),
            "adversarial": adv_loss.item(),
            "instance":    instance_loss.item(),
        }

    def _compute_discriminator_loss(self, refined: torch.Tensor,
                                     target: torch.Tensor,
                                     coarse: torch.Tensor) -> torch.Tensor:
        """
        Standard GAN discriminator loss, with one-sided label smoothing
        (see Config.d_label_smoothing): the "real" target is < 1.0, so D
        can never drive its own loss to exactly zero by becoming
        arbitrarily confident on real images. "Fake" target stays exactly
        0.0 -- smoothing that side too is known to actively teach D wrong
        things about what fake data looks like (Salimans et al., 2016).
        """
        real_score = self.discriminator(coarse, target)
        fake_score = self.discriminator(coarse, refined.detach())

        real_loss  = F.binary_cross_entropy_with_logits(
            real_score, torch.full_like(real_score, self.cfg.d_label_smoothing)
        )
        fake_loss  = F.binary_cross_entropy_with_logits(
            fake_score, torch.zeros_like(fake_score)
        )
        return (real_loss + fake_loss) * 0.5

    def train_epoch(self, epoch: int) -> dict:
        self.generator.train()
        self.discriminator.train()

        metrics = {"g_total": 0.0, "g_pixel": 0.0, "g_perc": 0.0,
                   "g_adv": 0.0, "g_instance": 0.0, "d_loss": 0.0}
        n_batches = 0
        n_d_updates = 0

        for batch_idx, batch in enumerate(self.train_loader):
            target = batch["tgt_rgb"].to(self.device)   # ground truth
            src    = batch["src_rgb"].to(self.device)
            delta  = batch["delta"].to(self.device)

            # Build coarse renders (on CPU, small batch)
            try:
                coarse, hole, seg_oh, instance_boxes = self._build_coarse_batch(batch)
            except Exception as e:
                log.warning(f"Batch {batch_idx}: coarse render failed: {e}")
                continue

            # ── Generator forward ─────────────────────────────────────────
            refined = self.generator(coarse, hole, src, seg_oh, delta)

            # ── Discriminator update (throttled — see Config.d_update_every)
            # D is only stepped on 1 batch out of every N; it still gets
            # scored every batch (cheap, no backward) so the logged D=
            # value stays a live read of D's current state, not stale.
            update_d = (batch_idx % self.cfg.d_update_every == 0)
            if update_d:
                d_loss = self._compute_discriminator_loss(refined, target, coarse)
                self.opt_d.zero_grad()
                d_loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
                self.opt_d.step()
                n_d_updates += 1
            else:
                with torch.no_grad():
                    d_loss = self._compute_discriminator_loss(refined, target, coarse)

            # ── Generator update ──────────────────────────────────────────
            self.opt_g.zero_grad()
            g_losses = self._compute_generator_loss(
                refined, target, coarse, hole, instance_boxes
            )
            g_losses["total"].backward()
            nn.utils.clip_grad_norm_(self.generator.parameters(), 1.0)
            self.opt_g.step()

            metrics["g_total"]    += g_losses["total"].item()
            metrics["g_pixel"]    += g_losses["pixel"]
            metrics["g_perc"]     += g_losses["perceptual"]
            # Previously computed every batch and then silently dropped
            # before logging — this is the exact number that had to be
            # reconstructed by hand from G's total loss last time to
            # diagnose the D collapse. Tracked properly now.
            metrics["g_adv"]      += g_losses["adversarial"]
            metrics["g_instance"] += g_losses["instance"]
            metrics["d_loss"]     += d_loss.item()
            n_batches += 1

            if batch_idx % 20 == 0:
                log.info(
                    f"  Epoch {epoch} [{batch_idx}/{len(self.train_loader)}] "
                    f"G={g_losses['total'].item():.4f} "
                    f"D={d_loss.item():.4f}"
                    f"{'' if update_d else ' (scored only)'} "
                    f"adv={g_losses['adversarial']:.4f} "
                    f"inst={g_losses['instance']:.4f}"
                )

        if n_batches > 0:
            for k in metrics:
                metrics[k] /= n_batches

        return metrics

    @torch.no_grad()
    def validate(self) -> dict:
        self.generator.eval()
        metrics = {"val_pixel": 0.0, "val_perc": 0.0, "val_instance": 0.0}
        n = 0

        for batch in self.val_loader:
            target = batch["tgt_rgb"].to(self.device)
            src    = batch["src_rgb"].to(self.device)
            delta  = batch["delta"].to(self.device)

            try:
                coarse, hole, seg_oh, instance_boxes = self._build_coarse_batch(batch)
            except Exception:
                continue

            refined = self.generator(coarse, hole, src, seg_oh, delta)

            pixel_loss = F.l1_loss(refined, target).item()
            perc_loss  = self.perceptual(refined, target).item()
            inst_loss  = self._compute_instance_loss(
                refined, target, instance_boxes
            ).item()
            metrics["val_pixel"]    += pixel_loss
            metrics["val_perc"]     += perc_loss
            metrics["val_instance"] += inst_loss
            n += 1

        if n > 0:
            for k in metrics:
                metrics[k] /= n

        return metrics

    def _checkpoint_dict(self, epoch: int, metrics: dict) -> dict:
        return {
            "epoch":       epoch,
            "generator":   self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "opt_g":       self.opt_g.state_dict(),
            "opt_d":       self.opt_d.state_dict(),
            # Schedulers and history are needed for a resume to actually
            # continue training rather than silently restart the LR decay
            # from scratch and drop everything trained before this point
            # from training_history.json — see main()'s --resume handling.
            "sched_g":     self.sched_g.state_dict(),
            "sched_d":     self.sched_d.state_dict(),
            "history":     self.history,
            "best_val":    self._best_val,
            "metrics":     metrics,
            "config":      self.cfg.__dict__,
        }

    def save_checkpoint(self, epoch: int, metrics: dict):
        """
        Routine checkpoint for resuming training later (see --save_every).
        Does NOT track "best" — see maybe_save_best, called every epoch
        from train() regardless of this method's cadence.
        """
        path = self.output_dir / f"checkpoint_epoch{epoch:04d}.pth"
        torch.save(self._checkpoint_dict(epoch, metrics), path)
        log.info(f"  Checkpoint saved: {path}")

    def maybe_save_best(self, epoch: int, metrics: dict) -> bool:
        """
        Save best.pth if this epoch's val_pixel improves on the best
        seen so far. Called every epoch from train(), independent of
        --save_every.

        Previously this check ran ONLY inside save_checkpoint(), which
        itself only runs on save_every-interval epochs — so a genuinely
        best epoch landing between checkpoint intervals was silently
        never saved as best, and lost for good once training moved past
        it (observed for real: a 10-epoch run with save_every=2 had its
        best val_pixel at epoch 7, an odd/non-checkpoint epoch, which
        would have gone unrecorded under the old logic). Decoupling this
        from the checkpoint cadence means best.pth always reflects the
        actual best epoch, whatever --save_every is set to.
        """
        if metrics.get("val_pixel", float("inf")) >= self._best_val:
            return False
        self._best_val = metrics["val_pixel"]
        best_path = self.output_dir / "best.pth"
        torch.save(self._checkpoint_dict(epoch, metrics), best_path)
        log.info(f"  → New best checkpoint saved "
                 f"(val_pixel={self._best_val:.4f}, epoch={epoch})")
        return True

    def save_sample_images(self, epoch: int, n_samples: int = 4):
        """Save visual comparison: source | coarse | refined | target."""
        self.generator.eval()
        out_dir = self.output_dir / "samples"
        out_dir.mkdir(exist_ok=True)

        batch = next(iter(self.val_loader))
        target = batch["tgt_rgb"].to(self.device)
        src    = batch["src_rgb"].to(self.device)
        delta  = batch["delta"].to(self.device)

        try:
            coarse, hole, seg_oh, _instance_boxes = self._build_coarse_batch(batch)
        except Exception:
            return

        with torch.no_grad():
            refined = self.generator(coarse, hole, src, seg_oh, delta)

        def tensor_to_uint8(t):
            return ((t.cpu().permute(1,2,0).numpy() + 1.0)
                    / 2.0 * 255).clip(0,255).astype(np.uint8)

        n = min(n_samples, src.shape[0])
        rows = []
        for i in range(n):
            row = np.concatenate([
                tensor_to_uint8(src[i]),
                tensor_to_uint8(coarse[i]),
                tensor_to_uint8(refined[i]),
                tensor_to_uint8(target[i]),
            ], axis=1)
            rows.append(row)

        grid = np.concatenate(rows, axis=0)
        save_path = out_dir / f"epoch_{epoch:04d}.png"
        cv2.imwrite(str(save_path), grid[:, :, ::-1])
        log.info(f"  Sample images saved: {save_path}")

    def train(self, start_epoch: int = 1):
        log.info(f"Starting training for {self.cfg.num_epochs} epochs"
                 + (f" (resuming from epoch {start_epoch})" if start_epoch > 1 else ""))
        log.info(f"Output: {self.output_dir}")

        for epoch in range(start_epoch, self.cfg.num_epochs + 1):
            log.info(f"\n{'='*60}")
            log.info(f"Epoch {epoch}/{self.cfg.num_epochs}")

            train_metrics = self.train_epoch(epoch)
            val_metrics   = self.validate()

            self.sched_g.step()
            self.sched_d.step()

            all_metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            self.history.append(all_metrics)

            log.info(
                f"  Train: G={train_metrics['g_total']:.4f} "
                f"(pixel={train_metrics['g_pixel']:.4f}, "
                f"perc={train_metrics['g_perc']:.4f}, "
                f"adv={train_metrics['g_adv']:.4f}, "
                f"instance={train_metrics['g_instance']:.4f}) "
                f"D={train_metrics['d_loss']:.4f}"
            )
            log.info(
                f"  Val:   pixel={val_metrics['val_pixel']:.4f} "
                f"perc={val_metrics['val_perc']:.4f} "
                f"instance={val_metrics['val_instance']:.4f}"
            )

            self.maybe_save_best(epoch, all_metrics)

            if epoch % self.cfg.save_every == 0 or epoch == self.cfg.num_epochs:
                self.save_checkpoint(epoch, all_metrics)
                self.save_sample_images(epoch)

        # Save training history
        history_path = self.output_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        log.info(f"\nTraining complete. History saved to {history_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = np.mean((pred.astype(float) - target.astype(float))**2)
    if mse < 1e-10:
        return 100.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """Simplified SSIM for 3-channel images."""
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    p = pred.astype(float)
    t = target.astype(float)

    mu_p  = ndimage.uniform_filter(p,  size=11)
    mu_t  = ndimage.uniform_filter(t,  size=11)
    sig_pp = ndimage.uniform_filter(p*p, size=11) - mu_p**2
    sig_tt = ndimage.uniform_filter(t*t, size=11) - mu_t**2
    sig_pt = ndimage.uniform_filter(p*t, size=11) - mu_p*mu_t

    ssim_map = ((2*mu_p*mu_t + C1) * (2*sig_pt + C2)) / \
               ((mu_p**2 + mu_t**2 + C1) * (sig_pp + sig_tt + C2))
    return float(ssim_map.mean())


@torch.no_grad()
def evaluate(model: RefinementUNet, data_dir: str,
             cfg: Config = CFG, n_samples: int = 100,
             split: str = "val") -> dict:
    """
    PSNR / SSIM of the refined view against the ground-truth target, overall
    and per move type (inplace / orbit / lateral). Use split="test" (the
    held-out town) for any number that goes in the thesis.
    """
    model.eval()
    pipeline = Pipeline2(model, cfg, cfg.device)

    val_ds     = CARLADataset(data_dir, cfg, split=split)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    scores: Dict[str, Dict[str, list]] = {}

    for idx, batch in enumerate(val_loader):
        if idx >= n_samples:
            break

        src_np = ((batch["src_rgb"][0].permute(1,2,0).numpy()
                   + 1.0) / 2.0 * 255).astype(np.uint8)
        tgt_np = ((batch["tgt_rgb"][0].permute(1,2,0).numpy()
                   + 1.0) / 2.0 * 255).astype(np.uint8)
        move_type = batch["move_type"][0]
        move = CameraMove.decode(batch["delta"][0], cfg, move_type)

        result  = pipeline.run(
            src_np, move=move,
            gt_depth=batch["src_depth"][0, 0].numpy(),
            gt_seg=batch["src_seg"][0, 0].numpy().astype(np.int32),
            gt_instance=batch["src_instance"][0, 0].numpy().astype(np.int32),
            actors_meta=json.loads(batch["actors_meta_json"][0]),
            gt_seg_is_simple=True,       # CARLADataset already remapped
        )

        refined = result["refined"]
        for key in ("all", move_type):
            bucket = scores.setdefault(key, {"psnr": [], "ssim": []})
            bucket["psnr"].append(compute_psnr(refined, tgt_np))
            bucket["ssim"].append(compute_ssim(refined, tgt_np))

    def summarise(b):
        return {"psnr_mean": float(np.mean(b["psnr"])),
                "psnr_std":  float(np.std(b["psnr"])),
                "ssim_mean": float(np.mean(b["ssim"])),
                "ssim_std":  float(np.std(b["ssim"])),
                "n_samples": len(b["psnr"])}

    all_b = scores.get("all", {"psnr": [float("nan")], "ssim": [float("nan")]})
    metrics = summarise(all_b)
    metrics["split"] = split
    metrics["by_move_type"] = {k: summarise(v) for k, v in scores.items() if k != "all"}

    log.info(f"Evaluation results [{split}]:")
    log.info(f"  PSNR: {metrics['psnr_mean']:.2f} ± {metrics['psnr_std']:.2f} dB")
    log.info(f"  SSIM: {metrics['ssim_mean']:.4f} ± {metrics['ssim_std']:.4f}")
    for k, m in metrics["by_move_type"].items():
        log.info(f"    {k:8s} n={m['n_samples']:4d}  PSNR {m['psnr_mean']:.2f}  "
                 f"SSIM {m['ssim_mean']:.4f}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline 2: Object-Centric Novel View Synthesis"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # ── Collect ──────────────────────────────────────────────────────────────
    collect_p = subparsers.add_parser("collect", help="Collect CARLA dataset")
    collect_p.add_argument("--carla_host",   default="localhost")
    collect_p.add_argument("--carla_port",   type=int, default=2000)
    collect_p.add_argument("--output_dir",   default="./carla_data")
    collect_p.add_argument("--num_samples",  type=int, default=5000)
    collect_p.add_argument("--num_npc_vehicles", type=int, default=None,
                            help="NPC vehicles to spawn before collecting (default: Config.num_npc_vehicles)")
    collect_p.add_argument("--num_npc_walkers",  type=int, default=None,
                            help="NPC pedestrians to spawn before collecting (default: Config.num_npc_walkers)")
    collect_p.add_argument("--camera_actor_bias_k", type=int, default=None,
                            help="Source-camera spawn points are chosen from the k nearest "
                                 "to a randomly targeted live actor (default: Config.camera_actor_bias_k)")
    collect_p.add_argument("--min_source_fg_pixels", type=int, default=None,
                            help="Reject a sample if its source view has fewer than this many "
                                 "person+vehicle pixels — catches aimed-at targets blocked by "
                                 "occlusion (default: Config.min_source_fg_pixels)")
    collect_p.add_argument("--town", default=None,
                            help="Load this map first (e.g. Town03). Sample dirs are named "
                                 "<Town>_<id>, and the dataset splits by town "
                                 "(Config.train_towns / val_towns / test_towns). "
                                 "Default: whatever map the server has loaded.")
    collect_p.add_argument("--weather", default="keep",
                            help="keep (map default), random (daylight presets, re-drawn "
                                 "every --weather_every samples) or a carla.WeatherParameters "
                                 "preset name such as ClearNoon")
    collect_p.add_argument("--weather_every", type=int, default=200)
    collect_p.add_argument("--move_profile", default="standard",
                            choices=sorted(MOVE_PROFILES),
                            help="Camera-move ranges. standard = the carla_data_v4 "
                                 "ranges (turns <= 25 deg, orbits 10-40 deg). large = "
                                 "40-60 deg orbits and turns. Append a large supplement "
                                 "to an existing town by raising --num_samples: "
                                 "resume numbering is by count, so nothing already "
                                 "collected is touched")
    collect_p.add_argument("--ticks_between", type=int, default=4,
                            help="Simulation ticks between samples so NPCs move on")

    # ── Train ─────────────────────────────────────────────────────────────────
    train_p = subparsers.add_parser("train", help="Train refinement network")
    train_p.add_argument("--data_dir",    required=True)
    train_p.add_argument("--output_dir",  default="./checkpoints")
    train_p.add_argument("--batch_size",  type=int, default=4)
    train_p.add_argument("--num_epochs",  type=int, default=50)
    train_p.add_argument("--lr",          type=float, default=1e-4)
    train_p.add_argument("--save_every",  type=int, default=None,
                          help="Checkpoint every N epochs (default: Config.save_every=5). "
                               "On a long unattended job, lower this so a crash/walltime "
                               "cutoff before epoch 5 doesn't lose everything.")
    train_p.add_argument("--resume",      default=None,
                          help="Path to a specific checkpoint file to resume from, e.g. "
                               "<output_dir>/checkpoint_epoch0010.pth or <output_dir>/best.pth "
                               "-- there is no 'latest.pth', checkpoints are named by epoch")
    train_p.add_argument("--coarse_cache_dir", default=None,
                          help="Where to cache coarse renders (default: <data_dir>/_coarse_cache). "
                               "Override if data_dir is a read-only/shared mount.")
    train_p.add_argument("--no_coarse_cache", action="store_true",
                          help="Disable the coarse-render cache entirely (recompute every "
                               "epoch, like before) -- for debugging a rendering change "
                               "without needing to bump Config.coarse_cache_version.")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    eval_p = subparsers.add_parser("eval", help="Evaluate on validation set")
    eval_p.add_argument("--data_dir",    required=True)
    eval_p.add_argument("--checkpoint",  required=True)
    eval_p.add_argument("--n_samples",   type=int, default=100)
    eval_p.add_argument("--split",       default="val", choices=["val", "test"],
                         help="val = Config.val_towns, test = the held-out Config.test_towns")

    # ── Infer ─────────────────────────────────────────────────────────────────
    infer_p = subparsers.add_parser("infer", help="Run inference on single image")
    infer_p.add_argument("--image",        required=True)
    infer_p.add_argument("--checkpoint",   required=True)
    infer_p.add_argument("--output",       default="novel_view.png")
    infer_p.add_argument("--delta_pitch",  type=float, default=10.0,
                          help="degrees, + = tilt DOWN")
    infer_p.add_argument("--delta_yaw",    type=float, default=20.0,
                          help="degrees, + = turn right")
    infer_p.add_argument("--delta_height", type=float, default=1.0,
                          help="metres, + = up")
    infer_p.add_argument("--tx", type=float, default=0.0,
                          help="metres, + = move right (source camera frame)")
    infer_p.add_argument("--tz", type=float, default=0.0,
                          help="metres, + = move forward (source camera frame)")
    infer_p.add_argument("--camera_height", type=float, default=None,
                          help="metres above the ground the photo was taken from "
                               "(hand-held: ~1.5); rescales the predicted depth to "
                               "it (Config.real_camera_height_m). Default: the depth "
                               "model's own scale")

    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path: str,
                                cfg: Config) -> RefinementUNet:
    ckpt  = torch.load(checkpoint_path, map_location=cfg.device)
    check_delta_dim(ckpt["generator"], checkpoint_path, "delta_embed.0.weight")
    model = RefinementUNet(cfg).to(cfg.device)
    model.load_state_dict(ckpt["generator"])
    model.eval()
    log.info(f"Loaded model from {checkpoint_path} "
             f"(epoch {ckpt.get('epoch', '?')})")
    return model


def main():
    args = parse_args()
    cfg  = Config()

    if args.mode == "collect":
        if args.camera_actor_bias_k is not None:
            cfg.camera_actor_bias_k = args.camera_actor_bias_k
        if args.min_source_fg_pixels is not None:
            cfg.min_source_fg_pixels = args.min_source_fg_pixels
        apply_move_profile(cfg, args.move_profile)
        log.info(f"Move profile: {args.move_profile} "
                 f"(inplace |yaw| {cfg.yaw_abs_min:g}-{max(abs(cfg.yaw_min), abs(cfg.yaw_max)):g}, "
                 f"orbit {cfg.orbit_min_deg:g}-{cfg.orbit_max_deg:g} deg, "
                 f"weights {cfg.move_type_weights})")
        collector = CARLACollector(
            host=args.carla_host,
            port=args.carla_port,
            output_dir=args.output_dir,
            cfg=cfg
        )
        collector.collect_dataset(
            num_samples=args.num_samples,
            num_npc_vehicles=args.num_npc_vehicles,
            num_npc_walkers=args.num_npc_walkers,
            town=args.town,
            weather=args.weather,
            weather_every=args.weather_every,
            ticks_between=args.ticks_between,
        )
        # Everything is saved and the server released. The CARLA 0.9.16
        # client aborts during interpreter shutdown (Traffic Manager teardown,
        # "Fatal Python error: Aborted", exit code 3) even after a clean run,
        # so skip the C++ static destructors: exit 0 means the run finished.
        logging.shutdown()
        os._exit(0)

    elif args.mode == "train":
        cfg.batch_size = args.batch_size
        cfg.num_epochs = args.num_epochs
        cfg.lr         = args.lr
        if args.save_every is not None:
            cfg.save_every = args.save_every

        trainer = Trainer(cfg, args.data_dir, args.output_dir,
                          coarse_cache_dir=args.coarse_cache_dir,
                          use_coarse_cache=not args.no_coarse_cache)

        start_epoch = 1
        if args.resume is not None:
            ckpt = torch.load(args.resume, map_location=cfg.device)
            check_delta_dim(ckpt["generator"], args.resume, "delta_embed.0.weight")
            trainer.generator.load_state_dict(ckpt["generator"])
            trainer.discriminator.load_state_dict(ckpt["discriminator"])
            trainer.opt_g.load_state_dict(ckpt["opt_g"])
            trainer.opt_d.load_state_dict(ckpt["opt_d"])
            # Older checkpoints (saved before this fix) won't have these
            # keys -- fall back to a fresh schedule/history rather than
            # KeyError, since model/optimizer weights alone are still a
            # valid (if imperfect) resume.
            if "sched_g" in ckpt:
                trainer.sched_g.load_state_dict(ckpt["sched_g"])
            if "sched_d" in ckpt:
                trainer.sched_d.load_state_dict(ckpt["sched_d"])
            trainer.history   = ckpt.get("history", [])
            trainer._best_val = ckpt.get("best_val", float("inf"))
            start_epoch = ckpt.get("epoch", 0) + 1
            log.info(f"Resumed from {args.resume} "
                     f"(epoch {ckpt.get('epoch', '?')}, continuing at epoch {start_epoch})")

        trainer.train(start_epoch=start_epoch)

    elif args.mode == "eval":
        model   = load_model_from_checkpoint(args.checkpoint, cfg)
        metrics = evaluate(model, args.data_dir, cfg, args.n_samples, split=args.split)
        metrics_path = Path(args.checkpoint).parent / f"eval_metrics_{args.split}.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        log.info(f"Metrics saved to {metrics_path}")

    elif args.mode == "infer":
        cfg.real_camera_height_m = args.camera_height
        model = load_model_from_checkpoint(args.checkpoint, cfg)
        pipeline = Pipeline2(model, cfg, cfg.device)

        image_np = cv2.imread(args.image)
        if image_np is None:
            raise FileNotFoundError(f"Image not found: {args.image}")
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)

        move = CameraMove(pitch_down_deg=args.delta_pitch,
                          yaw_right_deg=args.delta_yaw,
                          tx=args.tx, ty=-args.delta_height, tz=args.tz,
                          move_type="user")
        result = pipeline.run(image_np, move=move)

        cv2.imwrite(args.output,
                    result["refined"][:, :, ::-1])   # RGB → BGR
        log.info(f"Novel view saved to {args.output}")

        # Also save intermediate outputs
        stem = Path(args.output).stem
        out_dir = Path(args.output).parent
        cv2.imwrite(str(out_dir / f"{stem}_coarse.png"),
                    result["coarse_render"][:, :, ::-1])
        cv2.imwrite(str(out_dir / f"{stem}_hole_mask.png"),
                    result["hole_mask"] * 255)
        log.info("Coarse render and hole mask also saved.")


if __name__ == "__main__":
    main()
