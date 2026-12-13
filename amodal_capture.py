"""
amodal_capture.py -- collect CARLA pairs WITH occluder-free ("amodal") renders
==============================================================================
Option 3 of the paper plan, the ideal version: every collected pair also gets
re-renders of the SAME simulation frame in which each actor the source photo
shows has everything in front of it removed. The actor's pixels in those
renders are its amodal appearance -- including what the van in front of it
hid -- from the source camera AND from the target camera. The format is
documented in amodal_data.py.

HOW ONE SAMPLE IS CAPTURED
  0. SETTLE, THEN FREEZE (CARLACollector._before_capture, called between
     moving the 8 cameras and the capture tick). Two measured effects:
     a) The first frame after a camera jump is not a settled render: frozen
        in time, it differs from the same view 4 frames later by 28-30 dB,
        converging ~3 dB per frame (temporal AA history and LOD fades from the
        previous pose; in the first test, distant trees floated in the sky).
        So the renderer gets settle_after_move normal 50 ms ticks first.
        (carla_data_v4 captured every pair on that first frame. Its images
        look clean at a glance, but they carry this; worth knowing when
        reading its co-visible PSNR.)
     b) Then the step is cut from 50 ms to 2^-13 s (~0.12 ms) and
     freeze_ticks uncaptured ticks run BEFORE the pair is taken. Measured on
     the 0.9.16 server (2026-10-05, 80 AI walkers): between two consecutive
     0.1 ms ticks a walker moves 0.07 cm, the instance maps differ on 0.01% of
     pixels and RGB agrees at 38 dB -- the world is frozen. But the FIRST tiny
     tick after a 50 ms one still differs by a full step or more (a walker
     moved 15 cm, 2% of instance pixels changed), and the first version of
     this file, which took the pair on a normal tick and only the re-renders
     on tiny ones, got walkers 3-6 px off their originals (visible-part PSNR
     10-15 dB). So the pair AND every re-render are taken on frozen ticks.
     2^-13 rather than 1e-4 because it is exact in float32, which stops the
     client's "settings were not correctly set" retry loop.
  1. CARLACollector.collect_sample (pipeline2_carla_v2, unchanged) captures
     and saves the normal pair. Nothing has ticked since, so the world still
     holds exactly that frame.
  2. Every person/vehicle id in the source instance map (>= 80 px, nearest
     first) is matched to a carla object by back-projecting its pixels with
     the GT depth and counting how many land inside each object's oriented
     bounding box. CARLA's instance ids are Unreal object ids, not
     carla.Actor ids (pipeline2_carla_v2's module note), so this geometric
     join is the only link -- and step 5 verifies it.
  3. The matched objects are split into LAYERS: objects whose projected boxes
     overlap in either view never share a layer, so nothing in a layer can
     hide anything else in it.
  4. For each layer: every other car is moved 500 m below the map
     (destroying them one by one crashes the 0.9.16 server -- see
     CARLACollector._destroy_npcs), and every other PEDESTRIAN is hidden by
     its skeleton: its current animated pose is frozen into its custom pose
     (get_pose_from_animation + show_pose -- 0% of instance pixels change) and
     the root bone is moved 500 m down; showing it puts the saved root back
     (silhouette exact). Walkers are never teleported and their AI is never
     touched. History: a teleported AI walker is snapped straight back by the
     client-side crowd navigation (0/40 stayed hidden), so the first working
     version stopped and restarted the controllers -- and CARLA's walker
     navigation then crashed the client every ~25 samples (stack overflow in
     go_to_location on walkers it had just killed: stop() turns a walker's
     collisions back on). Parked cars are switched off with
     World.enable_environment_objects, and so is every map object whose
     bounding box contains a pixel that sits in front of a layer member (poles,
     signs, trees, walls...). One settle tick, one captured tick, then a
     second pass hides anything still in front and re-captures. Still frozen
     (step 0): between the pair and the last re-render a 15 m/s car moves
     about 2 cm.
  5. Per actor and per view: the amodal mask is the actor's id in the
     re-render. QA recorded with it: does the original visible mask lie inside
     it (contain), does the re-render reproduce the original visible pixels
     (agree_psnr), is anything left in front (residual). The trainer gates on
     these (amodal_data.AmodalGate), so thresholds can change without
     recollecting.
  6. Everything is restored (positions, physics, map objects, step size) in a
     finally block, then actors.json is written LAST, as before -- a crash
     mid-capture leaves an unfinished dir that resume redoes. The usual
     --ticks_between 50 ms ticks then move the crowd on.

Side effect: the frozen pair has almost no motion blur (UE blurs by
per-frame motion), so moving actors are slightly sharper than in
carla_data_v4. This dataset feeds only the amodal terms, never the anchor.

ADDED 2026-10-30 for the fresh test town (fresh_town_capture_plan.md):
  * Band QA on every record (view_record -> band_qa): hidden, band and
    band-near-the-outline pixel counts; amodal_data documents them.
  * Walker skeletons: skeletons.npz per sample, every in-view walker's bones
    at the captured frame, projected into both views with visibility
    (save_skeletons documents the file). On by default; --no_skeletons.
  * --occlusion_rich: aim the camera at a walker 5-25 m away and keep a frame
    only if at least --min_occluded_people matched walkers are at least
    --cue_min_frac covered by something nearer (stage 2, on the rendered
    depth, before any re-render). Stage 1 applies the same count to boxes
    alone before anything is rendered, at a looser threshold, and lets a
    --precheck_audit share of its rejects through so its misses are
    measured. Every placement is a line in selection_log.jsonl.
  * band_check: a few natural frames, each with two extra renders -- a repeat
    of the frozen frame, and one with the walkers frozen and settled but
    nothing hidden -- then `report` reads where the band comes from.
  * report: the numbers the band check and the pilot need.

CHANGED 2026-11-03, after the first Town15 run (fresh_town_capture_plan.md,
amendments): one frame per ~2,200 placements, 105 s each.
  * --target_min_neighbors (default 1): occlusion_rich aims at a walker with
    company and a spawn point in the ring (0 = the original choice).
  * fg_precheck (default on; --no_fg_precheck): before stage 1, a placement
    whose padded person/vehicle boxes cannot cover min_source_fg_pixels is
    rejected without rendering ("fg_precheck", never audited) -- such a frame
    was rendered and then rejected as source_no_actors (42% of the wall time).
  * report: stage 1's lost share divided by ALL audited rejects (it used the
    ones reaching stage 2, ~3x too high), plus the same estimate in people
    strictly >= 20% hidden, the pixel-floor count and the targeting levels.

CHANGED 2026-11-09 (fresh_town_capture_plan.md 8.6): two adjacent Town15
spawn points held 15.6% of 1,954 frames, and the same few people stood in
front of them frame after frame (40 effective camera positions of 170).
  * --max_per_position N (default 0 = off): a placement whose spawn point
    already holds N frames in output_dir is rejected before anything renders
    ("position_cap"). A camera position is the spawn point's x, y at 0.1 m
    (position_key): the collector only changes its height and heading.
  * position_cap (no CARLA): the same cap on frames already captured -- the
    first N per position in capture order are kept, the rest listed in
    <data_dir>_quarantine.tsv and, with --apply, MOVED into
    <data_dir>/_quarantine/ (the loader skips it; the collector keeps its
    names reserved). Capped this way and then collected with the flag, a
    folder holds what a capped run from the start would have kept.
  * every selection-log row records its camera position; report adds the
    position spread of the frames on disk.

Usage (needs the CARLA 0.9.16 server running at its default Epic quality, as
for pipeline2_carla_v2.py collect; the `deepcamera` conda env has carla+cv2):

  python amodal_capture.py collect --output_dir ./carla_data_amodal \\
      --town Town01 --num_samples 1500 --weather random
  python amodal_capture.py collect --output_dir ./carla_data_amodal \\
      --town Town01 --num_samples 1900 --weather random --move_profile large

  # where the band comes from (about an hour): 30 natural frames, then the verdict
  python amodal_capture.py band_check --town Town10HD --num_npc_walkers 250

  # occlusion-rich collection in the town the survey picks (the pilot: --num_samples 50)
  python amodal_capture.py collect --output_dir ./carla_data_fresh \\
      --town Town15 --num_samples 2000 --num_npc_walkers 300 --weather random \\
      --occlusion_rich

  # contact sheets + QA table for a few samples (no CARLA needed)
  python amodal_capture.py inspect --data_dir ./carla_data_amodal --n 12

  # acceptance, hidden-people histogram, band and skeleton checks (no CARLA)
  python amodal_capture.py report --data_dir ./carla_data_fresh

  # geometry / format self-test (no CARLA, no data)
  python amodal_capture.py selftest

Sample dirs keep the normal <Town>_<id> names, so check_geometry.py, the audit
and CARLADataset work on this dataset unchanged. KEEP IT IN ITS OWN DIRECTORY
(and its own coarse/latent cache): the names restart at 0 and collide with
carla_data_v4's.
"""
import os
import sys
import json
import math
import time
import random
import shutil
import logging
import argparse
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from amodal_data import (
    AMODAL_FILE, AMODAL_FORMAT, VIEWS, STATUS_OK, STATUS_ID_MISMATCH,
    STATUS_NOT_RENDERED, STATUS_NO_MATCH, STATUS_NAMES, CLS_PERSON,
    CLS_VEHICLE, KIND_WALKER, KIND_VEHICLE, KIND_PARKED, empty_view_record,
    save_amodal, load_amodal, AmodalGate, summarize, hidden_fraction,
    BAND_ABS_TOL, BAND_REL_TOL, BAND_EDGE_PX, has_band_qa, strict_hidden_fraction,
)

log = logging.getLogger("amodal_capture")

# Raw CARLA (>= 0.9.14) semantic tags -- the same table pipeline2_carla_v2
# uses (CARLA_TAG_TO_SIMPLE). Repeated here so the geometry below and the
# selftest import without torch; selftest checks they agree.
PERSON_TAGS = (12, 13)                    # pedestrian, rider
VEHICLE_TAGS = (14, 15, 16, 17, 18, 19)   # car, truck, bus, train, motorcycle, bicycle
# Never an occluder to remove: ground-like surfaces and sky. Hiding the road
# under a pedestrian would change the scene far more than it reveals.
GROUND_TAGS = (1, 2, 10, 11, 23, 24, 25, 27)
MIN_ACTOR_PX = 80                         # extract_actor_assets' threshold

# band_check's declared reading (fresh_town_capture_plan.md 4a; band_verdict)
BAND_MIN_WIDTH = 0.1      # band px per outline px below which there is no band to explain
BAND_EXPLAINS = 0.5       # an effect explains the band if it redraws >= half its rim
# Walker skeletons (4b): skeletons.npz, see save_skeletons
SKELETON_FILE = "skeletons.npz"
SKELETON_FORMAT = 1
SKEL_OUT, SKEL_HIDDEN, SKEL_SHOWN = 0, 1, 2
SKEL_TOL_ABS, SKEL_TOL_REL = 0.30, 0.01   # a bone sits up to ~0.3 m behind the surface shown
SKEL_TOL_OWN = 0.05                       # ...unless that surface is known to be the walker's own
# The skeleton sanity check is read on BODY bones (amended 2026-11-03): CARLA's
# 66 bones include 42 hand/finger bones, at the edge of a 1-2 px hand at these
# distances, and crl_root, on the ground between the feet. On the Town10HD pilot
# they were inside the amodal mask 0.69 / 0.35 of the time, the body 0.95.
SKEL_EXTREMITY_TOKENS = ("hand", "thumb", "index", "middle", "ring", "pinky", "finger")


def is_body_bone(name: str) -> bool:
    n = str(name).lower()
    return n != "crl_root" and not any(t in n for t in SKEL_EXTREMITY_TOKENS)
# Occlusion-rich selection (section 3)
SELECTION_LOG = "selection_log.jsonl"
PRECHECK_STATIC_MAX_M = 2.0   # stage 1 uses map objects of half-footprint up to this (poles,
                              # signs, trees, bus stops); buildings' and walls' boxes are too crude
PRECHECK_STEP_PX = 3          # stage 1 samples a box's pixels on this grid
QUARANTINE_DIR = "_quarantine"   # pipeline2_carla_v2's: loaders skip it, names stay reserved


def position_key(town: str, x: float, y: float) -> str:
    """A camera position: the spawn point's x, y at 0.1 m (the collector
    changes only the camera's height and heading). Same string as
    pipeline2_provenance.camera_position_key, the unit its CIs resample."""
    return f"{town}@{round(float(x), 1):.1f},{round(float(y), 1):.1f}"


def frame_position(sample_dir) -> Optional[str]:
    """position_key of a saved frame, from its camera.json; None without one."""
    sd = Path(sample_dir)
    try:
        cam = json.loads((sd / "camera.json").read_text())
        s = cam["source"]
        return position_key(cam.get("town") or sd.name.rsplit("_", 1)[0], s["x"], s["y"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def finished_frames(data_dir) -> List[Path]:
    """The sample dirs the collector counts as finished (actors.json written),
    top level only: _quarantine/ is not part of the set."""
    d = Path(data_dir)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "actors.json").is_file())


def position_counts(data_dir) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for p in finished_frames(data_dir):
        k = frame_position(p)
        if k is not None:
            out[k] = out.get(k, 0) + 1
    return out


def effective_positions(counts) -> float:
    """1 / sum(p^2): how many equally used positions give the same spread."""
    v = np.array([c for c in (counts.values() if isinstance(counts, dict) else counts) if c],
                 np.float64)
    return float(1.0 / ((v / v.sum()) ** 2).sum()) if v.size else 0.0


def plan_position_cap(data_dir, max_per_position: int) -> dict:
    """The first max_per_position frames at each camera position, in capture
    order (the selection log's 'saved' rows; finished frames it does not list
    follow in name order), are kept; the rest are over the cap. A frame with
    no camera pose is kept and listed."""
    if max_per_position < 1:
        raise SystemExit("max_per_position must be >= 1")
    data_dir = Path(data_dir)
    frames = {p.name: p for p in finished_frames(data_dir)}
    order: List[str] = []
    seen = set()
    logp = data_dir / SELECTION_LOG
    if logp.is_file():
        with open(logp) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                s = r.get("sample")
                if r.get("result") == "saved" and s in frames and s not in seen:
                    order.append(s)
                    seen.add(s)
    unlogged = sorted(set(frames) - seen)
    order += unlogged
    n: Dict[str, int] = {}
    kept, over, no_pose = [], [], []
    for s in order:
        k = frame_position(frames[s])
        if k is None:
            no_pose.append(s)
            kept.append(s)
            continue
        if n.get(k, 0) >= max_per_position:
            over.append(dict(sample=s, position=k, rank=n[k] + 1))
            n[k] += 1
            continue
        n[k] = n.get(k, 0) + 1
        kept.append(s)
    before = position_counts(data_dir)
    after = dict(before)
    for o in over:
        after[o["position"]] -= 1
    return dict(max_per_position=int(max_per_position), frames=len(order), kept=kept,
                over=over, no_pose=no_pose, unlogged=unlogged, before=before, after=after)


def apply_position_cap(data_dir, max_per_position: int, apply: bool = False,
                       tsv: Optional[str] = None) -> dict:
    """position_cap: report the plan; with apply, list the over-cap frames in
    the quarantine TSV and MOVE them into <data_dir>/_quarantine/ (never
    deleted; moving one back restores it)."""
    data_dir = Path(data_dir)
    plan = plan_position_cap(data_dir, max_per_position)
    b, a = plan["before"], plan["after"]
    top = lambda c: ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:4])
    log.info(f"position cap {max_per_position} on {data_dir}: {plan['frames']} frames at "
             f"{len(b)} positions (effective {effective_positions(b):.1f}; busiest {top(b)})")
    log.info(f"  keep {len(plan['kept'])}, over the cap {len(plan['over'])} -> effective "
             f"{effective_positions(a):.1f}, busiest {top(a)}")
    if plan["unlogged"]:
        log.warning(f"  {len(plan['unlogged'])} finished frames are not in {SELECTION_LOG}; "
                    f"ordered after the logged ones, by name")
    if plan["no_pose"]:
        log.warning(f"  {len(plan['no_pose'])} frames have no camera.json pose and are kept "
                    f"(e.g. {plan['no_pose'][:3]})")
    tsv = Path(tsv) if tsv else data_dir.resolve().parent / f"{data_dir.resolve().name}_quarantine.tsv"
    plan["tsv"] = str(tsv)
    if not apply:
        log.info(f"  dry run: nothing moved. --apply lists them in {tsv} and moves them into "
                 f"{data_dir / QUARANTINE_DIR}")
        return plan
    q = data_dir / QUARANTINE_DIR
    clash = [o["sample"] for o in plan["over"] if (q / o["sample"]).exists()]
    if clash:
        raise SystemExit(f"position_cap: {q} already holds {clash[:3]} -- refusing to overwrite")
    listed = set()
    if tsv.is_file():
        for line in tsv.read_text().splitlines():
            if line and not line.startswith("#") and not line.startswith("sample\t"):
                listed.add(line.split("\t", 1)[0])
    new = [o for o in plan["over"] if o["sample"] not in listed]
    if new:
        head = "" if tsv.is_file() else (
            f"# {data_dir.name} samples excluded from training and evaluation, moved into\n"
            f"# {data_dir.name}/{QUARANTINE_DIR}/ by: python amodal_capture.py position_cap "
            f"--data_dir DATA --max_per_position N --apply\n"
            f"# cause position_cap: beyond the first N frames shot from one camera position\n"
            f"# (spawn point x, y at 0.1 m), in capture order (fresh_town_capture_plan.md 8.6).\n"
            f"sample\tcause\tposition\trank_at_position\tmax_per_position\n")
        with open(tsv, "a") as f:
            f.write(head + "".join(f"{o['sample']}\tposition_cap\t{o['position']}\t{o['rank']}\t"
                                   f"{max_per_position}\n" for o in new))
    q.mkdir(exist_ok=True)
    for o in plan["over"]:
        shutil.move(str(data_dir / o["sample"]), str(q / o["sample"]))
    log.info(f"  moved {len(plan['over'])} frames into {q}; {len(new)} new rows in {tsv}")
    plan["moved"] = len(plan["over"])
    return plan


class RestoreFailed(Exception):
    """The world could not be put back after a capture. NOT a RuntimeError on
    purpose: collect_dataset retries RuntimeErrors, and retrying on a world
    with hidden actors would quietly collect wrong data. This ends the run."""


class PlacementRejected(Exception):
    """Stage 1 of the occlusion-rich selection turned a camera placement down
    before anything was rendered or saved (raised from _before_capture,
    caught in AmodalCollector.collect_sample). Not a RuntimeError either:
    collect_dataset would count it as server trouble. `reason` is the
    selection log's result: "occlusion_precheck" (the occlusion count, which
    the audit samples) or "fg_precheck" (the pixel floor, never audited --
    such a frame cannot be saved)."""

    def __init__(self, reason: str = "occlusion_precheck"):
        super().__init__(reason)
        self.reason = reason


# ─────────────────────────────────────────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AmodalConfig:
    max_members: int = 14        # nearest ids per sample (the encoder keeps 10)
    hide_radius_m: float = 150.0  # move away every car/walker this close to a camera
    hide_depth_m: float = 500.0   # ...this far below where it stands
    step_s: float = 2.0 ** -13    # frozen simulation step (s); see step 0
    settle_after_move: int = 4    # normal-step ticks after the cameras jump (step 0a)
    freeze_ticks: int = 1         # uncaptured frozen ticks before the pair
    settle_ticks: int = 6         # uncaptured frozen ticks before each re-render
                                  # (temporal AA keeps a ghost of a removed occluder
                                  # for a few frames -- exactly on the revealed pixels;
                                  # measured 2026-10-05 with --debug_settle: after 3
                                  # ticks the revealed pixels still drifted 2.5 dB
                                  # more than the visible ones over the next 6)
    log_every: int = 20           # progress line (incl. live actor counts) every N samples
    # Keep the crowd at the requested size. With NO amodal capture at all, the
    # 120-vehicle / 250-walker Town10HD crowd lost 16 walker controllers and 5
    # walkers in 40 s of simulated time (2026-10-05): pedestrians hit by
    # traffic are killed and CARLA's walker navigation destroys their
    # controllers, leaving them standing still. A 1,500-sample run simulates
    # ~1,000 s, so without this the crowd thins and freezes as a run goes on
    # (carla_data_v4's collector has the same decay). Every N saved samples the
    # WHOLE crowd is replaced: batch teardown (CARLACollector._destroy_npcs,
    # the generate_traffic.py pattern the collector already uses at shutdown)
    # and a fresh spawn. The first version instead destroyed the controller-
    # less walkers one batch at a time; CARLA's own client-side walker
    # navigation also destroys dead walkers ("failed to destroy actor ... not
    # found" when it got there second) and a run died silently (exit 127)
    # right at one of those top-ups.
    refresh_every: int = 100
    debug_settle: int = 0         # >0: per layer, N more frames, and log how much the
                                  # revealed/visible pixels still change (meta)
    occluder_passes: int = 2      # extra re-renders to remove what is still in front
    occluder_margin_m: float = 0.3   # in front of the box by more than this = occluder
    occluder_min_pts: int = 4     # back-projected pixels inside a map object to hide it
    match_min_frac: float = 0.5   # pixels inside the matched object's box
    box_pad_px: int = 4           # layer conflict test pad
    # Layer boxes are the objects' boxes grown by these (m). CARLA's walker
    # box is 0.38 m wide (extent 0.188), narrower than a stride or an arm
    # swing: at 0.05 m, two people whose boxes did not touch still overlapped
    # on screen, shared a layer, and one hid part of the other -- 834 of the
    # first 1,571 "could not remove" pixels (2026-10-05) were pedestrians.
    walker_pad_m: float = 0.30
    vehicle_pad_m: float = 0.15
    min_ok_members: int = 1       # reject the sample below this many OK actors
    crop_pad_px: int = 2
    # Occlusion-rich selection (fresh_town_capture_plan.md section 3). Off by
    # default: the training captures keep the natural distribution.
    occlusion_rich: bool = False
    min_occluded_people: int = 2   # keep a frame with at least this many matched walkers
    cue_min_frac: float = 0.20     # ...whose box is at least this much covered by something
                                   # nearer in the rendered depth (stage 2, occlusion_cue)
    precheck_min_frac: float = 0.10  # the same count from boxes alone, before rendering
                                     # (stage 1, box_occlusion_cues); looser on purpose
    precheck_audit: float = 0.05   # share of stage-1 rejects rendered anyway: what stage 1
                                   # throws away is measured, not assumed
    precheck_max_dist_m: float = 40.0
    placement_tries: int = 40      # camera placements per collect_sample call
    target_min_m: float = 5.0      # camera spawn point this far from the targeted walker
    target_max_m: float = 25.0
    # 2026-11-03 (fresh_town_capture_plan.md, amendments): the first Town15 run
    # (300 walkers on a large campus, 8 in view per frame) saved one frame per
    # ~2,200 placements: 74% of placements had 0-1 walkers within 40 m, and 42%
    # of the wall time went to renders below the collector's own pixel floor.
    #   target_min_neighbors  aim at a walker with at least this many OTHER
    #                         walkers within target_cluster_m that also has a
    #                         spawn point in the target_min_m..target_max_m ring;
    #                         0 = the original choice (any walker). Placement
    #                         only: the declared stage-2 rule is unchanged.
    #   fg_precheck           before stage 1, reject a placement whose person +
    #                         vehicle boxes (padded by fg_pad_m, within
    #                         fg_max_m) cannot cover Config.min_source_fg_pixels
    #                         (fg_area_bound, an upper bound): collect_sample
    #                         rejects such a frame as "source_no_actors" after
    #                         rendering it anyway, so nothing that could be
    #                         saved is lost and it is never audited.
    target_cluster_m: float = 10.0
    target_min_neighbors: int = 1
    fg_precheck: bool = True
    fg_pad_m: float = 0.3
    fg_max_m: float = 200.0
    # 2026-11-09 (fresh_town_capture_plan.md 8.6): at most this many frames per
    # camera position (position_key) in output_dir; a placement at a full
    # position is rejected before anything renders ("position_cap"). Frames
    # already on disk are capped first with the position_cap command. 0 = off.
    max_per_position: int = 0
    record_skeletons: bool = True  # skeletons.npz per sample (4b)
    band_check: bool = False       # two extra renders per sample to diagnose the band (4a)


# ─────────────────────────────────────────────────────────────────────────────
#  GEOMETRY (pure numpy; CARLA conventions)
# ─────────────────────────────────────────────────────────────────────────────
def ue_matrix(x=0.0, y=0.0, z=0.0, pitch=0.0, yaw=0.0, roll=0.0) -> np.ndarray:
    """4x4 world-from-local of a carla.Transform -- the same formula as
    carla.Transform.get_matrix() (LibCarla geom/Transform.h). Angles in deg.
    Local frame is Unreal's: X forward, Y right, Z up."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
        [sp, -cp * sr, cp * cr, z],
        [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def tf_matrix(d: dict) -> np.ndarray:
    """camera.json "source"/"target" record -> world-from-camera(UE local)."""
    return ue_matrix(d["x"], d["y"], d["z"], d["pitch"], d["yaw"], d["roll"])


@dataclass
class Camera:
    """A pinhole camera in CARLA's world. Camera coords are this project's:
    x right, y down, z forward (z = CARLA's planar depth)."""
    M: np.ndarray            # 4x4 world-from-UE-local
    f: float
    cx: float
    cy: float
    W: int
    H: int

    def __post_init__(self):
        self.Minv = np.linalg.inv(self.M)

    @property
    def origin(self) -> np.ndarray:
        return self.M[:3, 3]

    def world_to_cam(self, P: np.ndarray) -> np.ndarray:
        L = P @ self.Minv[:3, :3].T + self.Minv[:3, 3]       # UE local
        return np.stack([L[:, 1], -L[:, 2], L[:, 0]], axis=1)

    def cam_to_world(self, C: np.ndarray) -> np.ndarray:
        L = np.stack([C[:, 2], C[:, 0], -C[:, 1]], axis=1)
        return L @ self.M[:3, :3].T + self.M[:3, 3]

    def project(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        C = self.world_to_cam(P)
        z = np.maximum(C[:, 2], 1e-3)
        return self.f * C[:, 0] / z + self.cx, self.f * C[:, 1] / z + self.cy, C[:, 2]

    def backproject(self, us: np.ndarray, vs: np.ndarray, z: np.ndarray) -> np.ndarray:
        C = np.stack([(us - self.cx) * z / self.f, (vs - self.cy) * z / self.f, z], axis=1)
        return self.cam_to_world(C)

    def ray_dirs(self, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
        """World-space directions scaled so the parameter along them IS
        camera z."""
        C = np.stack([(us - self.cx) / self.f, (vs - self.cy) / self.f,
                      np.ones_like(us, dtype=np.float64)], axis=1)
        L = np.stack([C[:, 2], C[:, 0], -C[:, 1]], axis=1)
        return L @ self.M[:3, :3].T


_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                  dtype=np.float64)


@dataclass
class OBB:
    """Oriented box: world point p is inside iff |R^T (p - c)| <= extent."""
    center: np.ndarray
    R: np.ndarray            # world-from-local rotation
    extent: np.ndarray

    def padded(self, pad_m: float = 0.0, pad_frac: float = 0.0) -> "OBB":
        return OBB(self.center, self.R, self.extent * (1.0 + pad_frac) + pad_m)

    def corners(self) -> np.ndarray:
        return (_SIGNS * self.extent) @ self.R.T + self.center

    def contains(self, P: np.ndarray) -> np.ndarray:
        L = (P - self.center) @ self.R
        return np.all(np.abs(L) <= self.extent, axis=1)

    def ray_entry(self, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """Parameter t (= camera z for Camera.ray_dirs) where each ray enters
        the box; inf for a miss. Rays starting inside get t = 0."""
        o = (origin - self.center) @ self.R
        d = dirs @ self.R
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
            t1 = (-self.extent - o) * inv
            t2 = (self.extent - o) * inv
        lo = np.nanmax(np.minimum(t1, t2), axis=1)
        hi = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = hi >= np.maximum(lo, 0.0)
        return np.where(hit, np.maximum(lo, 0.0), np.inf)


def obb_from_parts(M_owner: np.ndarray, bb_loc, bb_rot, extent) -> OBB:
    """Box of an actor: bounding_box location/rotation are relative to the
    actor's transform (M_owner). For a map object pass M_owner = identity:
    EnvironmentObject.bounding_box is already in world space."""
    Mb = ue_matrix(bb_loc[0], bb_loc[1], bb_loc[2], bb_rot[0], bb_rot[1], bb_rot[2])
    M = M_owner @ Mb
    return OBB(center=M[:3, 3].copy(), R=M[:3, :3].copy(),
               extent=np.asarray(extent, dtype=np.float64))


def actor_obb(tf, bb) -> OBB:
    """Box of a carla.Actor from its transform and bounding_box."""
    M = ue_matrix(tf.location.x, tf.location.y, tf.location.z,
                  tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll)
    return obb_from_parts(M, (bb.location.x, bb.location.y, bb.location.z),
                          (bb.rotation.pitch, bb.rotation.yaw, bb.rotation.roll),
                          (bb.extent.x, bb.extent.y, bb.extent.z))


def box2d(cam: Camera, obb: OBB) -> Optional[Tuple[int, int, int, int, float, float]]:
    """(x0, y0, x1, y1, zmin, zmax) of the box's projection, clipped to the
    image, or None when it is behind the camera or off-frame."""
    u, v, z = cam.project(obb.corners())
    if np.all(z <= 0.1):
        return None
    if np.any(z <= 0.1):        # straddles the image plane: be conservative
        x0, y0, x1, y1 = 0, 0, cam.W, cam.H
    else:
        x0, x1 = int(math.floor(u.min())), int(math.ceil(u.max())) + 1
        y0, y1 = int(math.floor(v.min())), int(math.ceil(v.max())) + 1
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(cam.W, x1), min(cam.H, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1, float(max(z.min(), 0.1)), float(z.max())


def boxes_overlap(a, b, pad: int) -> bool:
    if a is None or b is None:
        return False
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0]
                or a[3] + pad <= b[1] or b[3] + pad <= a[1])


# ─────────────────────────────────────────────────────────────────────────────
#  SCENE OBJECTS, MATCHING AND LAYERS (pure numpy given the object list)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SceneObject:
    key: int                 # carla.Actor.id or EnvironmentObject.id
    kind: int                # KIND_WALKER / KIND_VEHICLE / KIND_PARKED
    obb: OBB


def candidate_ids(seg: np.ndarray, inst: np.ndarray, depth: np.ndarray,
                  max_n: int) -> List[dict]:
    """Person/vehicle ids of a view, >= MIN_ACTOR_PX, nearest first -- the
    same population extract_actor_assets draws its tokens from."""
    out = []
    fg = np.isin(seg, PERSON_TAGS + VEHICLE_TAGS)
    for iid in np.unique(inst[fg]):
        if iid <= 0:
            continue
        m = (inst == iid) & fg
        n = int(m.sum())
        if n < MIN_ACTOR_PX:
            continue
        tags = seg[m]
        n_person = int(np.isin(tags, PERSON_TAGS).sum())
        out.append(dict(inst_id=int(iid), mask=m, area=n,
                        zmed=float(np.median(depth[m])),
                        cls=CLS_PERSON if n_person * 2 >= n else CLS_VEHICLE,
                        rider=bool(np.isin(tags, (13,)).any())))
    out.sort(key=lambda c: c["zmed"])
    return out[:max_n]


def match_ids(cands: List[dict], depth: np.ndarray, cam: Camera,
              objects: List[SceneObject], min_frac: float,
              max_pts: int = 600, rng=None, info: Optional[list] = None) -> Dict[int, int]:
    """inst_id -> index into `objects`, by 3-D containment of the id's
    back-projected pixels. People match walkers; riders and vehicles match
    vehicle actors or parked cars. `info`, if given, receives one diagnostic
    row per candidate (best and runner-up fractions)."""
    rng = rng or np.random.default_rng(0)
    centers = np.array([o.obb.center for o in objects]) if objects else np.zeros((0, 3))
    out = {}
    for c in cands:
        ys, xs = np.nonzero(c["mask"])
        if ys.size > max_pts:
            pick = rng.choice(ys.size, max_pts, replace=False)
            ys, xs = ys[pick], xs[pick]
        P = cam.backproject(xs.astype(np.float64), ys.astype(np.float64),
                            depth[ys, xs].astype(np.float64))
        mid = np.median(P, axis=0)
        near = np.nonzero(np.linalg.norm(centers - mid, axis=1) < 20.0)[0]
        want_walker = c["cls"] == CLS_PERSON and not c["rider"]
        best, best_n, second_n = None, 0, 0
        for j in near:
            o = objects[j]
            if want_walker != (o.kind == KIND_WALKER):
                continue
            n = int(o.obb.padded(0.15, 0.10).contains(P).sum())
            if n > best_n:
                best, best_n, second_n = int(j), n, best_n
            elif n > second_n:
                second_n = n
        if best is not None and best_n >= min_frac * len(P):
            out[c["inst_id"]] = best
        if info is not None:
            info.append(dict(inst_id=c["inst_id"], cls=c["cls"], area=c["area"],
                             zmed=round(c["zmed"], 2), n_near=int(len(near)),
                             best_key=(objects[best].key if best is not None else None),
                             best_kind=(objects[best].kind if best is not None else None),
                             best_frac=round(best_n / max(1, len(P)), 3),
                             second_frac=round(second_n / max(1, len(P)), 3)))
    return out


def assign_layers(units: List[int], boxes: Dict[int, list], pad: int) -> Dict[int, int]:
    """Greedy colouring: unit -> layer, so no two units whose padded boxes
    overlap in ANY view share a layer. `units` arrive nearest first, so the
    near (most-occluding, most-occluded-by-nothing) ones land in layer 0."""
    layer_of, layers = {}, []
    for u in units:
        for li, members in enumerate(layers):
            if not any(boxes_overlap(bu, bm, pad)
                       for m in members
                       for bu, bm in zip(boxes[u], boxes[m])):
                members.append(u)
                layer_of[u] = li
                break
        else:
            layers.append([u])
            layer_of[u] = len(layers) - 1
    return layer_of


def front_pixels(cam: Camera, obb: OBB, depth: np.ndarray, seg: np.ndarray,
                 inst: np.ndarray, own_ids, margin: float
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixels whose ray hits the (padded) box but whose depth is in front of
    where the ray enters it by > margin, excluding ground/sky and the
    object's own ids -- i.e. whatever stands between the camera and the
    object. -> (ys, xs, hull) with hull = (H,W) bool of pixels whose ray hits
    the box."""
    b = box2d(cam, obb)
    H, W = depth.shape
    hull = np.zeros((H, W), bool)
    if b is None:
        return np.zeros(0, int), np.zeros(0, int), hull
    x0, y0, x1, y1 = b[:4]
    vv, uu = np.mgrid[y0:y1, x0:x1]
    us, vs = uu.ravel().astype(np.float64), vv.ravel().astype(np.float64)
    t = obb.ray_entry(cam.origin, cam.ray_dirs(us, vs)).reshape(vv.shape)
    hit = np.isfinite(t)
    hull[y0:y1, x0:x1] = hit
    d = depth[y0:y1, x0:x1]
    occ = (hit & (d < t - margin)
           & ~np.isin(seg[y0:y1, x0:x1], GROUND_TAGS)
           & ~np.isin(inst[y0:y1, x0:x1], list(own_ids)))
    ys, xs = np.nonzero(occ)
    return ys + y0, xs + x0, hull


def objects_containing(P: np.ndarray, objects: List[SceneObject], idx: np.ndarray,
                       min_pts: int, pad_m: float = 0.10) -> List[int]:
    """Indices (into objects) among `idx` whose padded box holds >= min_pts
    of the points P."""
    if P.shape[0] == 0 or idx.size == 0:
        return []
    out = []
    lo, hi = P.min(axis=0), P.max(axis=0)
    for j in idx:
        o = objects[j].obb
        r = float(np.linalg.norm(o.extent)) + pad_m
        if np.any(o.center < lo - r) or np.any(o.center > hi + r):
            continue
        if int(o.padded(pad_m).contains(P).sum()) >= min_pts:
            out.append(int(j))
    return out


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return float("nan")
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-10 else 10.0 * math.log10(255.0 ** 2 / mse)


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def view_record(inst_id: int, orig: dict, layer: dict, front_ys, front_xs,
                pad: int) -> dict:
    """One actor in one view: crop of its re-rendered (amodal) mask plus the
    QA numbers amodal_data documents."""
    r = empty_view_record()
    fg = np.isin(orig["seg"], PERSON_TAGS + VEHICLE_TAGS)
    visible = (orig["inst"] == inst_id) & fg
    amodal = layer["inst"] == inst_id
    r["visible_px"] = int(visible.sum())
    r["amodal_px"] = int(amodal.sum())
    if r["amodal_px"] == 0:
        return r
    if r["visible_px"]:
        r["contain"] = float((visible & amodal).sum() / r["visible_px"])
        r["agree_psnr"] = psnr_u8(orig["rgb"][visible], layer["rgb"][visible])
    if len(front_ys):
        near = dilate(amodal, 8)
        r["residual"] = float(near[front_ys, front_xs].sum() / r["amodal_px"])
    r["hidden_px"], r["band_px"], r["band_edge_px"] = band_qa(
        visible, amodal, orig["depth"], orig["seg"], layer["depth"])
    H, W = amodal.shape
    ys, xs = np.nonzero(amodal)
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad)
    r["box"] = (int(x0), int(y0), int(x1), int(y1))
    r["rgb"] = layer["rgb"][y0:y1, x0:x1].copy()
    r["mask"] = amodal[y0:y1, x0:x1].copy()
    r["depth"] = layer["depth"][y0:y1, x0:x1].astype(np.float16)
    return r


def square_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Pixels within r of `mask` in the max norm -- the neighbourhood the B2
    analysis measured the band in."""
    import cv2
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


# ─────────────────────────────────────────────────────────────────────────────
#  BAND QA, OCCLUSION CUES, SKELETONS (pure numpy; the collector calls them)
# ─────────────────────────────────────────────────────────────────────────────
def band_qa(visible: np.ndarray, amodal: np.ndarray, orig_depth: np.ndarray,
            orig_seg: np.ndarray, amodal_depth: np.ndarray) -> Tuple[int, int, int]:
    """(hidden_px, band_px, band_edge_px) of one actor in one view, as
    amodal_data's file note defines them: hidden pixels at which the ORIGINAL
    frame shows nothing nearer than the re-rendered actor, or shows ground or
    sky (never removed, so they cannot have hidden it), are the band."""
    hidden = amodal & ~visible
    n_hid = int(hidden.sum())
    if n_hid == 0:
        return 0, 0, 0
    ys, xs = np.nonzero(hidden)
    z = amodal_depth[ys, xs].astype(np.float64)
    rim = ((orig_depth[ys, xs] >= z - (BAND_ABS_TOL + BAND_REL_TOL * z))
           | np.isin(orig_seg[ys, xs], GROUND_TAGS))
    edge = square_dilate(visible, BAND_EDGE_PX)[ys, xs]
    return n_hid, int(rim.sum()), int((rim & edge).sum())


def outline_change(vis0: np.ndarray, vis1: np.ndarray, r: int = BAND_EDGE_PX) -> dict:
    """How another render of the same frame redraws one actor's visible mask
    vis0 as vis1 (band_check): pixels gained and lost, the gained ones within
    r of vis0, and vis0's outline length to normalise by."""
    import cv2
    inner = cv2.erode(vis0.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    gained, lost = vis1 & ~vis0, vis0 & ~vis1
    return dict(visible_px=int(vis0.sum()), outline_px=int((vis0 & ~inner).sum()),
                gained_px=int(gained.sum()), lost_px=int(lost.sum()),
                gained_edge_px=int((gained & square_dilate(vis0, r)).sum()))


def fg_area_bound(cam: Camera, boxes: List[OBB], stop_at: Optional[int] = None) -> int:
    """An UPPER BOUND on the person + vehicle pixels of the frame `cam` sees,
    from boxes alone: the sum of each box's projected rectangle, clipped to the
    image (box2d; a box straddling the image plane counts the whole frame,
    overlapping boxes count twice). The rectangle holds the projection of the
    whole box, so of anything inside it -- pass boxes padded for arms and
    mirrors. Stops adding once the sum reaches stop_at."""
    tot = 0
    for b in boxes:
        r = box2d(cam, b)
        if r is not None:
            tot += (r[2] - r[0]) * (r[3] - r[1])
            if stop_at is not None and tot >= stop_at:
                break
    return int(tot)


def box_occlusion_cues(cam: Camera, boxes: List[OBB], targets: List[int], margin: float,
                       step: int = PRECHECK_STEP_PX, min_box_px: int = MIN_ACTOR_PX * 3 // 2,
                       max_dist_m: float = 40.0) -> List[Optional[float]]:
    """Stage 1 of the occlusion-rich selection, from boxes alone (nothing is
    rendered yet): per target box, the share of the pixels it covers (sampled
    every `step` px) where another box is nearer by more than `margin`. None
    for a target off-frame, farther than max_dist_m, or whose box covers
    fewer than min_box_px pixels (too small to become an 80 px candidate).
    Boxes are cruder than bodies both ways; stage 2 decides on real depth."""
    b2 = [box2d(cam, b) for b in boxes]
    out: List[Optional[float]] = []
    for t in targets:
        bt = b2[t]
        zc = float(cam.world_to_cam(boxes[t].center[None])[0, 2])
        if (bt is None or zc <= 0.1 or zc > max_dist_m
                or (bt[2] - bt[0]) * (bt[3] - bt[1]) < min_box_px):
            out.append(None)
            continue
        x0, y0, x1, y1, _zmin, zmax = bt
        vv, uu = np.mgrid[y0 + step // 2:y1:step, x0 + step // 2:x1:step]
        dirs = cam.ray_dirs(uu.ravel().astype(np.float64), vv.ravel().astype(np.float64))
        tt = boxes[t].ray_entry(cam.origin, dirs)
        hull = np.isfinite(tt)
        if not hull.any():
            out.append(None)
            continue
        cov = np.zeros_like(hull)
        for j, bj in enumerate(b2):
            if j == t or bj is None or bj[4] >= zmax or not boxes_overlap(bt, bj, 0):
                continue
            tj = boxes[j].ray_entry(cam.origin, dirs)
            cov |= np.isfinite(tj) & (tj < tt - margin)
        out.append(float(cov[hull].sum() / hull.sum()))
    return out


def occlusion_cue(cam: Camera, obb: OBB, depth: np.ndarray, seg: np.ndarray,
                  inst: np.ndarray, own_ids, margin: float) -> float:
    """Stage 2, on the rendered source frame: the share of the pixels the
    actor's box covers in which something other than ground, sky or the actor
    is nearer than the box by more than `margin` (front_pixels over its hull)."""
    ys, _xs, hull = front_pixels(cam, obb, depth, seg, inst, own_ids, margin)
    n = int(hull.sum())
    return float(ys.size / n) if n else 0.0


def skeleton_projection(world: np.ndarray, cam: Camera, depth: np.ndarray,
                        inst: np.ndarray, own_ids: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Bones (n_w, n_b, 3) in world metres, nan = missing ->
      uvz (n_w, n_b, 3) float32  pixel u, v and camera z (nan where missing)
      vis (n_w, n_b) uint8       SKEL_OUT: missing, behind the camera or off
                                 frame; SKEL_HIDDEN: the pixel shows something
                                 else nearer than the bone; SKEL_SHOWN: otherwise.
    A bone sits inside the body, up to ~0.3 m behind the surface the camera
    sees, so "nearer" allows SKEL_TOL_ABS + SKEL_TOL_REL * z -- or only
    SKEL_TOL_OWN when the walker's instance id is known (own_ids (n_w,), 0 =
    unknown), and then a pixel showing the walker itself always counts as
    shown: an arm behind its own torso is not what the amodal claim means by
    hidden."""
    n_w, n_b = world.shape[:2]
    P = world.reshape(-1, 3).astype(np.float64)
    uvz = np.full((P.shape[0], 3), np.nan)
    vis = np.zeros(P.shape[0], np.uint8)
    idx = np.nonzero(np.all(np.isfinite(P), axis=1))[0]
    if idx.size:
        u, v, z = cam.project(P[idx])
        uvz[idx] = np.stack([u, v, z], axis=1)
        H, W = depth.shape
        ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
        k = np.nonzero((z > 0.1) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H))[0]
        own = np.repeat(np.asarray(own_ids, np.int64), n_b)[idx[k]]
        known = own > 0
        tol = np.where(known, SKEL_TOL_OWN, SKEL_TOL_ABS + SKEL_TOL_REL * z[k])
        mine = known & (inst[vi[k], ui[k]] == own)
        nearer = depth[vi[k], ui[k]] < z[k] - tol
        vis[idx[k]] = np.where(nearer & ~mine, SKEL_HIDDEN, SKEL_SHOWN)
    return uvz.reshape(n_w, n_b, 3).astype(np.float32), vis.reshape(n_w, n_b)


def save_skeletons(path, names: List[str], walker_ids, inst_ids, world: np.ndarray,
                   views: Dict[str, Tuple[np.ndarray, np.ndarray]], meta: dict) -> None:
    """<sample_dir>/skeletons.npz (np.savez_compressed, no pickled objects):
      format       ()            int32    SKELETON_FORMAT
      meta_json    ()            str      tolerances, read failures
      bone_names   (n_b,)        str      as CARLA names them (crl_Head__C, ...)
      walker_id    (n_w,)        int64    carla.Actor.id = amodal.npz obj_key (kind 0)
      inst_id      (n_w,)        int32    its source-view instance id when matched
                                          (= amodal.npz inst_id), else 0
      world        (n_w, n_b, 3) float32  bone positions, world metres, nan = missing
      {v}_uvz      (n_w, n_b, 3) float32  projection into view v (skeleton_projection)
      {v}_vis      (n_w, n_b)    uint8    SKEL_OUT / SKEL_HIDDEN / SKEL_SHOWN
    Every walker whose box reaches either view, at the captured frame."""
    path = Path(path)
    out = dict(format=np.int32(SKELETON_FORMAT), meta_json=np.array(json.dumps(meta)),
               bone_names=np.array(list(names), dtype=str),
               walker_id=np.array(list(walker_ids), np.int64),
               inst_id=np.asarray(inst_ids, np.int32).reshape(-1),
               world=np.asarray(world, np.float32).reshape(len(walker_ids), len(names), 3))
    for v, (uvz, vis) in views.items():
        out[f"{v}_uvz"] = np.asarray(uvz, np.float32)
        out[f"{v}_vis"] = np.asarray(vis, np.uint8)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)


def load_skeletons(path) -> dict:
    """skeletons.npz -> dict of its arrays plus "meta" (a sample dir works too)."""
    path = Path(path)
    if path.is_dir():
        path = path / SKELETON_FILE
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if int(out.get("format", -1)) != SKELETON_FORMAT:
        raise ValueError(f"{path}: skeleton format {out.get('format')}, this code reads "
                         f"{SKELETON_FORMAT}")
    out["meta"] = json.loads(str(out.pop("meta_json")))
    out["bone_names"] = [str(s) for s in out["bone_names"]]
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  COLLECTOR
# ─────────────────────────────────────────────────────────────────────────────
def _collector_base():
    """Import the heavy module only when actually collecting (selftest and
    inspect run without torch)."""
    import pipeline2_carla_v2 as p2
    return p2


def make_collector_class():
    p2 = _collector_base()

    class AmodalCollector(p2.CARLACollector):
        """CARLACollector + the amodal re-renders. collect_dataset (resume,
        NPC spawning, teardown) is inherited unchanged."""

        def __init__(self, *a, amodal_cfg: Optional[AmodalConfig] = None, **kw):
            super().__init__(*a, **kw)
            self.acfg = amodal_cfg or AmodalConfig()
            self._env = None
            self._amodal_stats: Dict[str, float] = {}
            self._sel: dict = {}          # this placement's selection-log row
            self._placement = None        # (source, target) transform of the last _sample_move

        # -- map objects ------------------------------------------------------
        def _load_env_objects(self):
            """Every map object once per town: parked vehicles (can be
            actors in the encoder's eyes) and everything else that can stand
            in front of an actor."""
            carla = self.carla
            L = carla.CityObjectLabel
            vehicle_labels = {int(L.Car), int(L.Truck), int(L.Bus),
                              int(L.Motorcycle), int(L.Bicycle), int(L.Train)}
            never = {int(L.Roads), int(L.Sidewalks), int(L.Terrain), int(L.Ground),
                     int(L.RoadLines), int(L.Water), int(L.Sky), int(L.RailTrack)}
            parked, static = [], []
            for e in self.world.get_environment_objects(L.Any):
                lab = int(e.type)
                if lab in never:
                    continue
                bb = e.bounding_box
                obb = obb_from_parts(np.eye(4),
                                     (bb.location.x, bb.location.y, bb.location.z),
                                     (bb.rotation.pitch, bb.rotation.yaw, bb.rotation.roll),
                                     (bb.extent.x, bb.extent.y, bb.extent.z))
                so = SceneObject(key=int(e.id), kind=KIND_PARKED, obb=obb)
                (parked if lab in vehicle_labels else static).append(so)
            self._env = dict(parked=parked, static=static,
                             static_centers=np.array([s.obb.center for s in static])
                             if static else np.zeros((0, 3)))
            log.info(f"[amodal] map objects: {len(parked)} parked vehicles, "
                     f"{len(static)} other hideable objects")

        def collect_dataset(self, num_samples=5000, num_npc_vehicles=None,
                            num_npc_walkers=None, **kw):
            cap = self.acfg.max_per_position
            if cap > 0:
                # Refused BEFORE connecting: frames over the cap still in the
                # folder would count towards num_samples and stay in the set.
                plan = plan_position_cap(self.output_dir, cap)
                if plan["over"]:
                    raise SystemExit(
                        f"--max_per_position {cap}: {len(plan['over'])} frames in "
                        f"{self.output_dir} are beyond the first {cap} at their camera "
                        f"position. Cap them first (they are moved, not deleted):\n"
                        f"  python amodal_capture.py position_cap --data_dir "
                        f"{self.output_dir} --max_per_position {cap} --apply")
                self._pos_counts = position_counts(self.output_dir)
                full = sum(v >= cap for v in self._pos_counts.values())
                log.info(f"[amodal] position cap {cap}: {sum(self._pos_counts.values())} frames "
                         f"on disk at {len(self._pos_counts)} positions, {full} of them full")
            self._want_vehicles = (self.cfg.num_npc_vehicles if num_npc_vehicles is None
                                   else num_npc_vehicles)
            self._want_walkers = (self.cfg.num_npc_walkers if num_npc_walkers is None
                                  else num_npc_walkers)
            self._extra = dict(vehicles=[], walkers=[], controllers=[])
            self._refreshed_at = 0
            return super().collect_dataset(num_samples=num_samples,
                                           num_npc_vehicles=num_npc_vehicles,
                                           num_npc_walkers=num_npc_walkers, **kw)

        def _destroy_npcs(self, vehicles, walkers, controllers):
            ex = getattr(self, "_extra", None) or dict(vehicles=[], walkers=[], controllers=[])
            alive = {a.id for a in self.world.get_actors()}
            keep = lambda xs: [a for a in xs if a.id in alive]
            super()._destroy_npcs(keep(list(vehicles) + ex["vehicles"]),
                                  keep(list(walkers) + ex["walkers"]),
                                  keep(list(controllers) + ex["controllers"]))

        def _refresh_crowd(self):
            """See AmodalConfig.refresh_every. Runs between samples, at the
            normal step: tear the whole crowd down in one batch and spawn a
            fresh one, then let it get moving (as collect_dataset does)."""
            acts = self.world.get_actors()
            vehicles = list(acts.filter("vehicle.*"))
            walkers = list(acts.filter("walker.pedestrian.*"))
            ctrls = list(acts.filter("controller.ai.walker"))
            n_ctrl = len(ctrls)
            super()._destroy_npcs(vehicles, walkers, ctrls)
            for _ in range(2):
                self.world.tick()
            v2 = self._spawn_npc_vehicles(self._want_vehicles)
            w2, c2 = self._spawn_npc_walkers(self._want_walkers)
            self._extra = dict(vehicles=v2, walkers=w2, controllers=c2)
            for _ in range(20):
                self.world.tick()
            self._wctrl = None
            log.info(f"[amodal] crowd refresh: replaced {len(vehicles)} vehicles, "
                     f"{len(walkers)} walkers ({n_ctrl} still had a controller) with "
                     f"{len(v2)} / {len(w2)} fresh ones")

        def connect(self, town=None):
            super().connect(town)
            self._load_env_objects()
            return self

        # -- the hide / show mechanics ----------------------------------------
        WALKER_ROOT = "crl_root"

        def _set_dynamic(self, show_ids, hide_ids, orig_tf, is_vehicle):
            """Hide / show cars and walkers. Cars: moved 500 m down (physics
            off while hidden) or back to their recorded transform, one batched
            RPC. Walkers: their frozen custom pose with the root bone moved
            down, or the saved root put back (_freeze_walkers)."""
            cmd = self.carla.command
            roots = getattr(self, "_bone_root", {})
            for a, down_m in [(a, self.acfg.hide_depth_m) for a in hide_ids if not is_vehicle[a]] \
                    + [(a, 0.0) for a in show_ids if not is_vehicle[a]]:
                r = roots.get(a)
                act = self.world.get_actor(a) if r is not None else None
                if act is None:
                    continue
                act.set_bones(self.carla.WalkerBoneControlIn([(self.WALKER_ROOT, self.carla.Transform(
                    self.carla.Location(r.location.x, r.location.y, r.location.z - down_m),
                    r.rotation))]))
            batch = []
            for a in hide_ids:
                if not is_vehicle[a]:
                    continue
                tf = orig_tf[a]
                down = self.carla.Transform(
                    self.carla.Location(tf.location.x, tf.location.y,
                                        tf.location.z - self.acfg.hide_depth_m),
                    tf.rotation)
                if is_vehicle[a]:
                    batch.append(cmd.SetSimulatePhysics(a, False))
                batch.append(cmd.ApplyTransform(a, down))
            for a in show_ids:
                if not is_vehicle[a]:
                    continue
                batch.append(cmd.ApplyTransform(a, orig_tf[a]))
                batch.append(cmd.SetSimulatePhysics(a, True))
            if batch:
                for r in self.client.apply_batch_sync(batch):
                    if r.error:
                        log.debug(f"[amodal] batch command: {r.error}")

        def _restore(self, dyn_ids, env_ids, orig_tf, is_vehicle) -> dict:
            """Put every hidden car/walker back and switch map objects on, then
            check on one frozen tick that nothing is still under the map. An
            actor that will not come back is destroyed -- the crowd top-up
            replaces it -- so later samples never see a street with actors
            missing. Small displacements (a restored walker nudged 0.5 m by a
            car's collision) are counted, not fatal: the first version aborted
            a run over exactly that. Only a failing RPC ends the run."""
            out = dict(displaced=0, destroyed=0)
            try:
                self._set_dynamic(dyn_ids, [], orig_tf, is_vehicle)
                self._set_env(env_ids, True)
                under = []
                for attempt in range(2):
                    self._tick_quiet(1)
                    under = []
                    for a in dyn_ids:
                        act = self.world.get_actor(a)
                        if act is None or not act.is_alive:
                            continue
                        loc = act.get_location()
                        if loc.z < orig_tf[a].location.z - 0.5 * self.acfg.hide_depth_m:
                            under.append(a)
                        elif attempt == 0 and loc.distance(orig_tf[a].location) > 0.5:
                            out["displaced"] += 1
                    if not under:
                        return out
                    self._set_dynamic(under, [], orig_tf, is_vehicle)
                cmd = self.carla.command
                if self._tm is not None:
                    self.client.apply_batch_sync(
                        [cmd.SetAutopilot(a, False, self._tm.get_port()) for a in under])
                self.client.apply_batch_sync([cmd.DestroyActor(a) for a in under])
                out["destroyed"] = len(under)
                log.warning(f"[amodal] {len(under)} actors would not come back from under "
                            f"the map; destroyed them ({under[:5]}) -- the top-up replaces them")
                return out
            except Exception as e:
                log.error(f"[amodal] RESTORE FAILED ({e}) -- the world may be "
                          f"left with hidden actors; restart the server")
                raise RestoreFailed("amodal restore failed") from e

        def _freeze_walkers(self, walker_ids) -> dict:
            """Freeze each walker's current animated pose into its custom pose
            and display that (no visible change), so the root bone can move
            it. -> walker id -> saved root-bone relative transform. A walker
            that refuses (e.g. one CARLA is removing) is left alone: it can
            then not be hidden, and the residual QA says so if it mattered."""
            out = {}
            for a in walker_ids:
                act = self.world.get_actor(a)
                if act is None or not act.is_alive:
                    continue
                try:
                    act.get_pose_from_animation()
                    bones = {b.name: b.relative for b in act.get_bones().bone_transforms}
                    root = bones[self.WALKER_ROOT]
                    act.blend_pose(1.0)
                    act.show_pose()
                    out[a] = root
                except Exception as e:
                    log.debug(f"[amodal] could not freeze walker {a}: {e}")
            return out

        def _unfreeze_walkers(self, frozen: dict):
            """Root back, custom pose off: the walkers animate again."""
            for a, r in frozen.items():
                act = self.world.get_actor(a)
                if act is None or not act.is_alive:
                    continue
                try:
                    act.set_bones(self.carla.WalkerBoneControlIn([(self.WALKER_ROOT, r)]))
                    act.hide_pose()
                    act.blend_pose(0.0)
                except Exception as e:
                    log.debug(f"[amodal] could not unfreeze walker {a}: {e}")

        def _tick(self) -> int:
            """world.tick(), tolerating CARLA's DEFERRED "actor not found"
            errors: a per-actor RPC on a walker the client-side navigation has
            just destroyed (it removes walkers killed by traffic) is reported
            as an exception from a LATER tick. Ticking again is safe."""
            for _ in range(3):
                try:
                    return int(self.world.tick())
                except RuntimeError as e:
                    if "not be found" not in str(e) and "not found" not in str(e):
                        raise
                    log.debug(f"[amodal] deferred actor error ignored: {e}")
            return int(self.world.tick())

        def _set_env(self, ids, enabled: bool):
            if ids:
                self.world.enable_environment_objects(set(int(i) for i in ids), enabled)

        def _tick_views(self) -> Dict[str, dict]:
            """One synchronous tick; the 8 images of exactly that frame,
            decoded per view (same frame matching as collect_sample)."""
            frame_id = self._tick()
            got = {}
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
                    if cand.frame > frame_id:
                        raise RuntimeError(f"sensor {key} ahead of frame {frame_id}")
                if img is None:
                    raise RuntimeError(f"timeout collecting {key} for frame {frame_id}")
                got[key] = img
            out = {}
            for v in VIEWS:
                out[v] = dict(
                    rgb=self._carla_image_to_numpy(got[f"{v}_rgb"]),
                    depth=self._carla_depth_to_metres(got[f"{v}_depth"]),
                    seg=self._carla_seg_to_labels(got[f"{v}_seg"]).astype(np.int32),
                    inst=self._carla_instance_to_ids(got[f"{v}_instance"]))
            return out

        def _tick_quiet(self, n: int):
            for _ in range(n):
                self._tick()

        # -- one sample ---------------------------------------------------------
        def _set_step(self, dt):
            """Set fixed_delta_seconds; returns the previous value."""
            s = self.world.get_settings()
            old = s.fixed_delta_seconds
            if old != dt:
                s.fixed_delta_seconds = dt
                self.world.apply_settings(s)
            return old

        def _before_capture(self):
            """Step 0: settle the renderer after the camera jump, then freeze.
            occlusion_rich: stage 1 first, so a placement it turns down costs
            no render at all."""
            if self.acfg.occlusion_rich:
                self._precheck()
            self._tick_quiet(self.acfg.settle_after_move)
            self._normal_dt = self._set_step(self.acfg.step_s)
            self._tick_quiet(self.acfg.freeze_ticks)

        # -- camera positions and their cap (max_per_position, 2026-11-09) --
        def _spawn_index_near_actors(self, spawn_points, k):
            """The placement below, then the camera position it lands on:
            recorded in the selection log, and checked against
            max_per_position BEFORE anything is moved or rendered. With the cap
            on and no live actor to aim at, the base's random spawn point is
            drawn here, so it is checked too."""
            res = self._choose_spawn_index(spawn_points, k)
            if res is None and self.acfg.max_per_position > 0 and spawn_points:
                res = (random.randint(0, len(spawn_points) - 1), None, None)
            if res is not None:
                loc = spawn_points[res[0]].location
                self._position_check(position_key(self.town, loc.x, loc.y))
            return res

        def _position_check(self, key: str):
            sel = getattr(self, "_sel", None)
            if sel is not None:
                sel["position"] = key
            cap = self.acfg.max_per_position
            if cap <= 0:
                return
            if getattr(self, "_pos_counts", None) is None:
                self._pos_counts = position_counts(self.output_dir)
            if self._pos_counts.get(key, 0) >= cap:
                raise PlacementRejected("position_cap")
            self._placed_key = key

        # -- occlusion-rich selection (fresh_town_capture_plan.md section 3) --
        def _choose_spawn_index(self, spawn_points, k):
            """occlusion_rich: aim at a random WALKER, from a spawn point
            target_min_m..target_max_m away (the k nearest if none is), where
            people are big enough to be candidates. Otherwise the base
            behaviour (any actor, one of the k nearest points)."""
            walkers = (list(self.world.get_actors().filter("walker.pedestrian.*"))
                       if self.acfg.occlusion_rich and spawn_points else [])
            if not walkers:
                return super()._spawn_index_near_actors(spawn_points, k)
            acfg = self.acfg
            sp = np.array([[p.location.x, p.location.y] for p in spawn_points], np.float64)
            if acfg.target_min_neighbors <= 0:          # the original choice, unchanged
                target = random.choice(walkers).get_location()
                d = np.hypot(sp[:, 0] - target.x, sp[:, 1] - target.y)
                ring = np.nonzero((d >= acfg.target_min_m) & (d <= acfg.target_max_m))[0]
                if ring.size == 0:
                    ring = np.argsort(d)[:max(1, k)]
                i = int(random.choice(ring.tolist()))
                return i, float(d[i]), target
            # Clustered walkers (AmodalConfig.target_min_neighbors): a walker
            # with company, and a spawn point in the ring to see it from.
            # Fallbacks, logged as `level`: any walker with a ring point, then
            # the original choice.
            locs = [w.get_location() for w in walkers]
            wl = np.array([[l.x, l.y] for l in locs], np.float64)
            d_ws = np.hypot(wl[:, None, 0] - sp[None, :, 0], wl[:, None, 1] - sp[None, :, 1])
            in_ring = (d_ws >= acfg.target_min_m) & (d_ws <= acfg.target_max_m)
            has_ring = in_ring.any(axis=1)
            d_ww = np.hypot(wl[:, None, 0] - wl[None, :, 0], wl[:, None, 1] - wl[None, :, 1])
            nb = (d_ww <= acfg.target_cluster_m).sum(axis=1) - 1
            eligible = has_ring & (nb >= acfg.target_min_neighbors)
            if eligible.any():
                level, pool = "cluster", np.nonzero(eligible)[0]
            elif has_ring.any():
                level, pool = "ring", np.nonzero(has_ring)[0]
            else:
                level, pool = "nearest", np.arange(len(walkers))
            w = int(random.choice(pool.tolist()))
            ring = np.nonzero(in_ring[w])[0]
            if ring.size == 0:
                ring = np.argsort(d_ws[w])[:max(1, k)]
            i = int(random.choice(ring.tolist()))
            if self._sel is not None:
                self._sel["target"] = dict(level=level, neighbors=int(nb[w]),
                                           eligible=int(eligible.sum()), walkers=len(walkers),
                                           dist_m=round(float(d_ws[w, i]), 1))
            return i, float(d_ws[w, i]), locs[w]

        def _sample_move(self, base_transform, pivot_loc):
            move, target = super()._sample_move(base_transform, pivot_loc)
            self._placement = (base_transform, target)      # for _precheck
            return move, target

        def _fg_boxes(self, origin: np.ndarray) -> List[OBB]:
            """The pixel floor's boxes (fg_precheck): every walker, vehicle and
            parked vehicle within fg_max_m of the camera -- whatever the
            collector's person + vehicle pixel count can come from -- padded by
            fg_pad_m (a walker's box is narrower than a stride or an arm swing)."""
            acfg = self.acfg
            out = []
            for pattern in ("walker.pedestrian.*", "vehicle.*"):
                for a in self.world.get_actors().filter(pattern):
                    tf = a.get_transform()
                    if math.dist((tf.location.x, tf.location.y, tf.location.z),
                                 origin) <= acfg.fg_max_m:
                        out.append(actor_obb(tf, a.bounding_box).padded(acfg.fg_pad_m))
            parked = self._env["parked"]
            if parked:
                if "parked_centers" not in self._env:
                    self._env["parked_centers"] = np.array([o.obb.center for o in parked])
                near = np.nonzero(np.linalg.norm(self._env["parked_centers"] - origin, axis=1)
                                  <= acfg.fg_max_m)[0]
                out += [parked[j].obb.padded(acfg.fg_pad_m) for j in near]
            return out

        def _precheck_boxes(self, origin: np.ndarray) -> Tuple[List[OBB], List[int]]:
            """Stage 1's boxes near the source camera: every vehicle and
            walker actor, the parked cars, and the map objects of half-footprint
            up to PRECHECK_STATIC_MAX_M. -> (boxes, indices of the walkers)."""
            r = self.acfg.precheck_max_dist_m + 30.0
            boxes, targets = [], []
            for pattern in ("walker.pedestrian.*", "vehicle.*"):
                for a in self.world.get_actors().filter(pattern):
                    tf = a.get_transform()
                    if math.dist((tf.location.x, tf.location.y, tf.location.z), origin) > r:
                        continue
                    if pattern.startswith("walker"):
                        targets.append(len(boxes))
                    boxes.append(actor_obb(tf, a.bounding_box))
            boxes += [o.obb for o in self._env["parked"]
                      if np.linalg.norm(o.obb.center - origin) <= r]
            st = self._env["static"]
            if st:
                near = np.nonzero(np.linalg.norm(self._env["static_centers"] - origin, axis=1) <= r)[0]
                boxes += [st[j].obb for j in near
                          if max(st[j].obb.extent[0], st[j].obb.extent[1]) <= PRECHECK_STATIC_MAX_M]
            return boxes, targets

        def _precheck(self):
            """Stage 1 on the placement _sample_move just made: raise
            PlacementRejected unless at least min_occluded_people walkers reach
            precheck_min_frac (box_occlusion_cues) -- except that a
            precheck_audit share of those rejects goes on, marked, so the
            pilot measures what stage 1 throws away."""
            acfg, cfg = self.acfg, self.cfg
            src = self._placement[0]
            cam = Camera(ue_matrix(src.location.x, src.location.y, src.location.z,
                                   src.rotation.pitch, src.rotation.yaw, src.rotation.roll),
                         cfg.focal_length, cfg.cx, cfg.cy, cfg.image_w, cfg.image_h)
            if acfg.fg_precheck:
                bound = fg_area_bound(cam, self._fg_boxes(cam.origin),
                                      stop_at=int(cfg.min_source_fg_pixels))
                self._sel["stage1"] = dict(fg_bound=bound, fg_need=int(cfg.min_source_fg_pixels))
                if bound < cfg.min_source_fg_pixels:
                    raise PlacementRejected("fg_precheck")
            boxes, targets = self._precheck_boxes(cam.origin)
            cues = [c for c in box_occlusion_cues(cam, boxes, targets, acfg.occluder_margin_m,
                                                  max_dist_m=acfg.precheck_max_dist_m)
                    if c is not None]
            n = sum(c >= acfg.precheck_min_frac for c in cues)
            st = dict(walkers=len(cues), n_cue=n, need=acfg.min_occluded_people,
                      thr=acfg.precheck_min_frac, max_cue=round(max(cues, default=0.0), 3))
            self._sel["stage1"] = {**self._sel.get("stage1", {}), **st}
            st = self._sel["stage1"]
            if n >= acfg.min_occluded_people:
                return
            if random.random() < acfg.precheck_audit:
                st["audit"] = True
                return
            raise PlacementRejected()

        def _reject(self, reason: str):
            sel = getattr(self, "_sel", None)
            if sel is not None:
                sel.setdefault("result", reason)
            return super()._reject(reason)

        def _log_selection(self, path):
            """One line per camera placement in <output_dir>/selection_log.jsonl
            (occlusion_rich): what each stage saw and what became of it, so the
            selection is documented and its acceptance rate reportable."""
            row = dict(self._sel)
            row.setdefault("result", "saved" if path is not None else "error")
            row.update(t=round(time.time(), 3), town=self.town,
                       sample=Path(path).name if path is not None else None)
            try:
                with open(self.output_dir / SELECTION_LOG, "a") as f:
                    f.write(json.dumps(row) + "\n")
            except OSError as e:
                log.warning(f"[amodal] could not write the selection log: {e}")

        def collect_sample(self, sample_id: int, spawn_point_idx=None):
            done = int(self._amodal_stats.get("samples", 0))
            if (self.acfg.refresh_every and done - getattr(self, "_refreshed_at", 0)
                    >= self.acfg.refresh_every):
                self._refreshed_at = done
                self._refresh_crowd()
            # occlusion_rich tries up to placement_tries placements per call:
            # collect_dataset caps its attempts at 10 per wanted sample, and an
            # occlusion-rich frame can take more placements than that.
            tries = max(1, self.acfg.placement_tries) if self.acfg.occlusion_rich else 1
            for attempt in range(tries):
                self._sel = dict(sample_id=int(sample_id), attempt=attempt)
                self._normal_dt = None
                self._placed_key = None
                path = None
                try:
                    path = self._collect_frozen(sample_id, spawn_point_idx)
                except PlacementRejected as e:
                    path = self._reject(e.reason)
                finally:
                    if self._normal_dt is not None:
                        try:
                            self._set_step(self._normal_dt)
                        except Exception as e:
                            log.error(f"[amodal] could not restore the step size: {e}")
                            raise RestoreFailed("step size restore failed") from e
                    if self.acfg.occlusion_rich:
                        self._log_selection(path)
                if path is not None:
                    if self._placed_key is not None:          # max_per_position
                        self._pos_counts[self._placed_key] = \
                            self._pos_counts.get(self._placed_key, 0) + 1
                    return path
            return None

        def _collect_frozen(self, sample_id: int, spawn_point_idx=None):
            if spawn_point_idx is not None:
                # a given spawn point skips _spawn_index_near_actors: same check
                loc = self.world.get_map().get_spawn_points()[spawn_point_idx].location
                self._position_check(position_key(self.town, loc.x, loc.y))
            path = super().collect_sample(sample_id, spawn_point_idx)
            if path is None:
                return None
            sd = Path(path)
            pending = sd / "actors.json.pending"
            os.replace(sd / "actors.json", pending)    # unfinished until amodal is in
            try:
                reason = self._capture_amodal(sd)
            except RestoreFailed:
                shutil.rmtree(sd, ignore_errors=True)
                raise
            except RuntimeError:
                shutil.rmtree(sd, ignore_errors=True)
                raise                                  # server trouble: the loop retries
            except Exception as e:
                log.exception(f"[amodal] {sd.name}: capture failed")
                reason = f"error_{type(e).__name__}"
            if reason is not None:
                shutil.rmtree(sd, ignore_errors=True)
                return self._reject(f"amodal_{reason}")
            os.replace(pending, sd / "actors.json")
            return path

        def _read_skeletons(self, walker_ids: List[int], inst_of: Dict[int, int],
                            cams: Dict[str, Camera], orig: Dict[str, dict]) -> dict:
            """Bones of each walker (get_bones() world transforms) at the
            captured frame, projected into both views (skeleton_projection).
            A walker whose bones cannot be read keeps a nan row, counted."""
            names: List[str] = []
            index: Dict[str, int] = {}
            rows, failed = [], 0
            for a in walker_ids:
                pts = {}
                try:
                    for b in self.world.get_actor(a).get_bones().bone_transforms:
                        loc = b.world.location
                        pts[b.name] = (loc.x, loc.y, loc.z)
                except Exception as e:
                    failed += 1
                    log.debug(f"[amodal] could not read walker {a}'s bones: {e}")
                for nm in pts:
                    if nm not in index:
                        index[nm] = len(names)
                        names.append(nm)
                rows.append(pts)
            world = np.full((len(rows), len(names), 3), np.nan, np.float32)
            for w, pts in enumerate(rows):
                for nm, p in pts.items():
                    world[w, index[nm]] = p
            inst_ids = np.array([inst_of.get(a, 0) for a in walker_ids], np.int32)
            views = {v: skeleton_projection(world, cams[v], orig[v]["depth"], orig[v]["inst"],
                                            inst_ids) for v in VIEWS}
            return dict(names=names, walker_ids=list(walker_ids), inst_ids=inst_ids,
                        world=world, views=views, failed=failed)

        def _load_original(self, sd: Path) -> Tuple[dict, Dict[str, dict]]:
            import cv2
            with open(sd / "camera.json") as f:
                camera = json.load(f)
            orig = {}
            for v in VIEWS:
                orig[v] = dict(
                    rgb=cv2.imread(str(sd / f"{v}_rgb.png"))[:, :, ::-1].copy(),
                    depth=np.load(sd / f"{v}_depth.npy").astype(np.float32),
                    seg=np.load(sd / f"{v}_seg.npy").astype(np.int32),
                    inst=np.load(sd / f"{v}_instance.npy").astype(np.int32))
            return camera, orig

        def _capture_amodal(self, sd: Path) -> Optional[str]:
            """Returns None on success, else a short rejection reason."""
            t0 = time.time()
            acfg, cfg = self.acfg, self.cfg
            camera, orig = self._load_original(sd)
            H, W = orig["src"]["depth"].shape
            cams = {"src": Camera(tf_matrix(camera["source"]), cfg.focal_length,
                                  cfg.cx, cfg.cy, W, H),
                    "tgt": Camera(tf_matrix(camera["target"]), cfg.focal_length,
                                  cfg.cx, cfg.cy, W, H)}

            # scene objects at THIS frame (actor transforms are the cached
            # state of the last tick -- the captured one; nothing has ticked)
            actors = (list(self.world.get_actors().filter("vehicle.*"))
                      + list(self.world.get_actors().filter("walker.pedestrian.*")))
            orig_tf, is_vehicle, dyn = {}, {}, []
            org = np.stack([cams["src"].origin, cams["tgt"].origin])
            for a in actors:
                tf = a.get_transform()
                loc = np.array([tf.location.x, tf.location.y, tf.location.z])
                if np.min(np.linalg.norm(org - loc, axis=1)) > acfg.hide_radius_m:
                    continue
                orig_tf[a.id] = tf
                veh = a.type_id.startswith("vehicle.")
                is_vehicle[a.id] = veh
                obb = actor_obb(tf, a.bounding_box)
                # Only what can appear in either image is ever moved: an actor
                # outside both views cannot stand in front of anything in them.
                # Moving fewer walkers matters -- each one's AI controller has to
                # be stopped and restarted, and CARLA's client-side walker
                # navigation crashed the collector (exit 127, right after "failed
                # to destroy actor ... not found") every ~25 samples when ~100+
                # were cycled per sample.
                grown = obb.padded(acfg.walker_pad_m if not veh else acfg.vehicle_pad_m, 0.10)
                if all(box2d(cams[v], grown) is None for v in VIEWS):
                    del orig_tf[a.id], is_vehicle[a.id]
                    continue
                dyn.append(SceneObject(a.id, KIND_VEHICLE if veh else KIND_WALKER, obb))
            parked = [o for o in self._env["parked"]
                      if np.min(np.linalg.norm(org - o.obb.center, axis=1)) <= acfg.hide_radius_m]
            objects = dyn + parked
            st_all = self._env["static"]
            st_near = (np.nonzero(np.min(np.linalg.norm(
                self._env["static_centers"][:, None, :] - org[None], axis=2), axis=1)
                <= acfg.hide_radius_m + 50.0)[0] if len(st_all) else np.zeros(0, int))

            # 2. candidates + matching
            cands = candidate_ids(orig["src"]["seg"], orig["src"]["inst"],
                                  orig["src"]["depth"], acfg.max_members)
            if not cands:
                return "no_candidates"
            match_info: list = []
            match = match_ids(cands, orig["src"]["depth"], cams["src"], objects,
                              acfg.match_min_frac, info=match_info)
            # one UNIT per matched object (a rider and its bike are one unit)
            units: List[int] = []
            for c in cands:
                j = match.get(c["inst_id"])
                if j is not None and j not in units:
                    units.append(j)
            if not units:
                return "no_match"
            ids_of = {u: [c["inst_id"] for c in cands if match.get(c["inst_id"]) == u]
                      for u in units}

            # 2b. the occlusion cue (stage 2 of the occlusion-rich selection), on
            # the rendered source frame, before any re-render. Always recorded
            # (report calibrates it against the strict hidden fraction); it
            # rejects a frame only with occlusion_rich.
            cue_rows = []
            for u in units:
                if objects[u].kind != KIND_WALKER:
                    continue
                cue = occlusion_cue(cams["src"], objects[u].obb.padded(0.05),
                                    orig["src"]["depth"], orig["src"]["seg"],
                                    orig["src"]["inst"], ids_of[u], acfg.occluder_margin_m)
                cue_rows.append(dict(obj_key=int(objects[u].key),
                                     inst_ids=[int(i) for i in ids_of[u]], cue=round(cue, 4)))
            n_cue = sum(r["cue"] >= acfg.cue_min_frac for r in cue_rows)
            self._sel["stage2"] = dict(walkers=len(cue_rows), n_cue=n_cue,
                                       need=acfg.min_occluded_people, thr=acfg.cue_min_frac,
                                       cues=[r["cue"] for r in cue_rows])
            if acfg.occlusion_rich and n_cue < acfg.min_occluded_people:
                return "occlusion_cue"

            # 2c. every in-view walker's skeleton at THIS frame (nothing has
            # ticked since the pair; bones are read before any walker is frozen)
            skel = None
            if acfg.record_skeletons:
                inst_of = {objects[u].key: ids_of[u][0] for u in units
                           if objects[u].kind == KIND_WALKER}
                skel = self._read_skeletons([o.key for o in dyn if o.kind == KIND_WALKER],
                                            inst_of, cams, orig)

            # 2d. band_check, first repeat: one more frozen tick with nothing
            # changed. Does the renderer redraw the same outlines?
            ticks = 0
            band_rows = None
            fg_tags = PERSON_TAGS + VEHICLE_TAGS
            if acfg.band_check:
                rep = self._tick_views()["src"]
                ticks += 1
                band_rows = []
                for c in cands:
                    vis1 = (rep["inst"] == c["inst_id"]) & np.isin(rep["seg"], fg_tags)
                    seg_mis = (orig["src"]["inst"] == c["inst_id"]) & ~c["mask"]
                    band_rows.append(dict(inst_id=c["inst_id"], cls=c["cls"],
                                          seg_mismatch_px=int(seg_mis.sum()),
                                          r0=outline_change(c["mask"], vis1)))

            # 3. layers
            def layer_obb(u):
                pad = acfg.walker_pad_m if objects[u].kind == KIND_WALKER else acfg.vehicle_pad_m
                return objects[u].obb.padded(pad, 0.10)
            boxes = {u: [box2d(cams[v], layer_obb(u)) for v in VIEWS] for u in units}
            layer_of = assign_layers(units, boxes, acfg.box_pad_px)
            n_layers = max(layer_of.values()) + 1

            # static occluders per unit, first guess from the ORIGINAL frames
            def occluders_for(u, views) -> List[int]:
                found = set()
                for v in VIEWS:
                    a = views[v]
                    ys, xs, _hull = front_pixels(cams[v], objects[u].obb.padded(0.05),
                                                 a["depth"], a["seg"], a["inst"],
                                                 ids_of[u], acfg.occluder_margin_m)
                    if ys.size == 0:
                        continue
                    if ys.size > 3000:
                        pick = np.random.default_rng(0).choice(ys.size, 3000, replace=False)
                        ys, xs = ys[pick], xs[pick]
                    P = cams[v].backproject(xs.astype(np.float64), ys.astype(np.float64),
                                            a["depth"][ys, xs].astype(np.float64))
                    found.update(st_all[j].key for j in
                                 objects_containing(P, st_all, st_near, acfg.occluder_min_pts))
                return sorted(found)

            occ_of = {u: set(occluders_for(u, orig)) for u in units}

            # 4. re-render, layer by layer
            members_by_unit = {}
            dyn_ids = [o.key for o in dyn]
            parked_keys = {o.key for o in parked}
            hidden_dyn: set = set()
            hidden_env: set = set()
            meta_debug: dict = {}
            n_static_hidden = 0
            # Walkers are hidden by their skeleton (step 4): freeze every in-view
            # walker's pose now, unfreeze in the finally below -- nothing
            # between here and there returns early.
            frozen: dict = {}
            try:
                frozen = self._freeze_walkers([a for a in orig_tf if not is_vehicle[a]])
                self._bone_root = frozen
                if band_rows is not None:
                    # band_check, second repeat: walkers frozen and settled
                    # exactly as for a layer, but nothing hidden
                    self._tick_quiet(acfg.settle_ticks)
                    rep = self._tick_views()["src"]
                    ticks += acfg.settle_ticks + 1
                    for row, c in zip(band_rows, cands):
                        vis1 = (rep["inst"] == c["inst_id"]) & np.isin(rep["seg"], fg_tags)
                        row["r1"] = outline_change(c["mask"], vis1)
                for li in range(n_layers):
                    layer_units = [u for u in units if layer_of[u] == li]
                    keep_dyn = {objects[u].key for u in layer_units
                                if objects[u].kind != KIND_PARKED}
                    keep_env = {objects[u].key for u in layer_units
                                if objects[u].kind == KIND_PARKED}
                    want_env = (parked_keys - keep_env) | set().union(
                        *[occ_of[u] for u in layer_units])
                    want_dyn = set(dyn_ids) - keep_dyn
                    show = sorted(hidden_dyn - want_dyn)
                    self._set_dynamic(show, sorted(want_dyn - hidden_dyn),
                                      orig_tf, is_vehicle)
                    self._set_env(sorted(hidden_env - want_env), True)
                    self._set_env(sorted(want_env - hidden_env), False)
                    hidden_dyn, hidden_env = want_dyn, want_env
                    self._tick_quiet(acfg.settle_ticks)
                    views = self._tick_views()
                    ticks += acfg.settle_ticks + 1
                    for _p in range(acfg.occluder_passes):
                        more = set()
                        for u in layer_units:
                            more.update(set(occluders_for(u, views)) - hidden_env)
                        if not more:
                            break
                        self._set_env(sorted(more), False)
                        hidden_env = hidden_env | more
                        for u in layer_units:
                            occ_of[u] |= more
                        self._tick_quiet(acfg.settle_ticks)
                        views = self._tick_views()
                        ticks += acfg.settle_ticks + 1
                    n_static_hidden += len(hidden_env - parked_keys)
                    if acfg.debug_settle:
                        dbg = meta_debug.setdefault("settle", [])
                        later = [self._tick_views() for _k in range(acfg.debug_settle)]
                        ticks += acfg.debug_settle
                        for u in layer_units:
                            for iid in ids_of[u]:
                                for v in VIEWS:
                                    amo = views[v]["inst"] == iid
                                    vis = (orig[v]["inst"] == iid) & amo
                                    hid = amo & ~vis
                                    row = dict(inst_id=iid, view=v, layer=li,
                                               hidden_px=int(hid.sum()), visible_px=int(vis.sum()))
                                    for k, fr in enumerate(later, start=1):
                                        row[f"hid_psnr_{k}"] = round(psnr_u8(views[v]["rgb"][hid], fr[v]["rgb"][hid]), 2)
                                        row[f"vis_psnr_{k}"] = round(psnr_u8(views[v]["rgb"][vis], fr[v]["rgb"][vis]), 2)
                                    dbg.append(row)
                    # 5. records
                    for u in layer_units:
                        recs = []
                        for iid in ids_of[u]:
                            m = dict(inst_id=iid, kind=objects[u].kind, obj_key=objects[u].key,
                                     layer=li, cls=next(c["cls"] for c in cands
                                                        if c["inst_id"] == iid))
                            for v in VIEWS:
                                ys, xs, _h = front_pixels(cams[v], objects[u].obb.padded(0.05),
                                                          views[v]["depth"], views[v]["seg"],
                                                          views[v]["inst"], ids_of[u],
                                                          acfg.occluder_margin_m)
                                m[v] = view_record(iid, orig[v], views[v], ys, xs,
                                                   acfg.crop_pad_px)
                                if m[v]["residual"] > 0.01 and len(ys):
                                    # what could not be removed, by semantic tag
                                    near = dilate(views[v]["inst"] == iid, 8)[ys, xs]
                                    tags, cnt = np.unique(views[v]["seg"][ys[near], xs[near]],
                                                          return_counts=True)
                                    rid, rc = np.unique(views[v]["inst"][ys[near], xs[near]],
                                                        return_counts=True)
                                    layer_ids = {i2 for u2 in layer_units for i2 in ids_of[u2]}
                                    meta_debug.setdefault("residual_tags", []).append(
                                        dict(inst_id=iid, view=v, layer=li,
                                             residual=round(m[v]["residual"], 3),
                                             tags={int(t): int(c) for t, c in zip(tags, cnt)},
                                             ids={int(t): int(c) for t, c in zip(rid, rc)},
                                             same_layer=[int(t) for t in rid if int(t) in layer_ids],
                                             orig_ids_here=[int(t) for t in rid
                                                            if (orig[v]["inst"] == t).any()]))
                            if m["src"]["amodal_px"] == 0:
                                m["status"] = STATUS_NOT_RENDERED
                            elif m["src"]["contain"] < 0.5:
                                m["status"] = STATUS_ID_MISMATCH
                            else:
                                m["status"] = STATUS_OK
                            recs.append(m)
                        members_by_unit[u] = recs
            finally:
                restore_info = {}
                try:
                    restore_info = self._restore(sorted(hidden_dyn), sorted(hidden_env),
                                                 orig_tf, is_vehicle)
                finally:
                    self._unfreeze_walkers(frozen)
                    self._bone_root = {}
                    try:
                        self._tick()      # flush deferred errors here, not in collect_dataset
                    except Exception as e:
                        raise RestoreFailed(f"tick after restore failed: {e}") from e

            members = []
            for c in cands:                       # nearest first, like the encoder
                j = match.get(c["inst_id"])
                if j is None:
                    members.append(dict(inst_id=c["inst_id"], cls=c["cls"], kind=-1,
                                        obj_key=0, layer=-1, status=STATUS_NO_MATCH,
                                        src=empty_view_record(), tgt=empty_view_record()))
                    continue
                members.extend(m for m in members_by_unit[j] if m["inst_id"] == c["inst_id"])
            n_ok = sum(m["status"] == STATUS_OK for m in members)
            if n_ok < acfg.min_ok_members:
                return "none_ok"
            if band_rows is not None:
                meta_debug["band_check"] = dict(rows=band_rows)
            if skel is not None:
                meta_debug["skeletons"] = dict(walkers=len(skel["walker_ids"]),
                                               bones=len(skel["names"]), failed=skel["failed"])
            meta = dict(format=AMODAL_FORMAT, capture=asdict(acfg),
                        n_candidates=len(cands), n_matched=len(match),
                        n_units=len(units), n_layers=n_layers, ticks=ticks,
                        static_hidden=n_static_hidden, match=match_info,
                        restore=restore_info, occlusion_cue=cue_rows,
                        seconds=round(time.time() - t0, 3),
                        statuses={STATUS_NAMES[k]: sum(m["status"] == k for m in members)
                                  for k in STATUS_NAMES}, **meta_debug)
            save_amodal(sd / AMODAL_FILE, members, meta)
            if skel is not None:
                save_skeletons(sd / SKELETON_FILE, skel["names"], skel["walker_ids"],
                               skel["inst_ids"], skel["world"], skel["views"],
                               dict(frame_seconds=meta["seconds"], failed=skel["failed"],
                                    tol_abs=SKEL_TOL_ABS, tol_rel=SKEL_TOL_REL,
                                    tol_own=SKEL_TOL_OWN))
            st = self._amodal_stats
            for k, val in (("samples", 1), ("seconds", meta["seconds"]),
                           ("layers", n_layers), ("ok", n_ok), ("members", len(members))):
                st[k] = st.get(k, 0) + val
            if int(st["samples"]) % self.acfg.log_every == 1 or self.acfg.log_every == 1:
                n = st["samples"]
                alive = self.world.get_actors()
                log.info(f"[amodal] {sd.name}: {n_ok}/{len(members)} ok, {n_layers} layers, "
                         f"{ticks} ticks, {meta['seconds']:.1f}s | running mean "
                         f"{st['seconds'] / n:.1f}s, {st['ok'] / n:.1f} ok/sample | alive: "
                         f"{len(alive.filter('walker.pedestrian.*'))} walkers, "
                         f"{len(alive.filter('controller.ai.walker'))} controllers, "
                         f"{len(alive.filter('vehicle.*'))} vehicles")
            return None

    return AmodalCollector


def cleanup_server(host: str, port: int) -> int:
    """A crashed collector can leave its crowd, its sensors and synchronous
    mode on the server; the next run would then spawn a second crowd on top.
    Same batch-destroy order as CARLACollector._destroy_npcs."""
    import carla
    c = carla.Client(host, port)
    c.set_timeout(60.0)
    w = c.get_world()
    s = w.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = False, None
    w.apply_settings(s)
    try:
        c.get_trafficmanager().set_synchronous_mode(False)
    except Exception:
        pass
    acts = w.get_actors()
    ctrls = list(acts.filter("controller.ai.walker"))
    for ct in ctrls:
        try:
            ct.stop()
        except Exception:
            pass
    groups = [ctrls, list(acts.filter("sensor.*")), list(acts.filter("walker.*")),
              list(acts.filter("vehicle.*"))]
    for g in groups:
        if g:
            c.apply_batch_sync([carla.command.DestroyActor(a.id) for a in g])
    left = w.get_actors()
    n = sum(len(left.filter(f)) for f in ("controller.ai.walker", "sensor.*", "walker.*", "vehicle.*"))
    print(f"cleanup: destroyed {sum(len(g) for g in groups)} actors, {n} left; server asynchronous")
    return 0 if n == 0 else 1


# ─────────────────────────────────────────────────────────────────────────────
#  INSPECT (no CARLA)
# ─────────────────────────────────────────────────────────────────────────────
def inspect(data_dir: str, n: int, out_dir: str, gate: AmodalGate):
    """Contact sheets (per actor: original crop | amodal crop | hidden part,
    for both views) and a dataset QA table."""
    import cv2
    data_dir, out = Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in data_dir.iterdir()
                  if d.is_dir() and (d / AMODAL_FILE).is_file() and (d / "actors.json").is_file())
    rows, sums = [], {}
    for k, d in enumerate(dirs):
        rec = load_amodal(d)
        s = summarize(rec, gate)
        s["sample"] = d.name
        s["seconds"] = rec.meta.get("seconds")
        rows.append(s)
        for key, val in s.items():
            if isinstance(val, (int, float)) and val == val:
                sums[key] = sums.get(key, 0.0) + val
        if k >= n:
            continue
        tiles = []
        for v in VIEWS:
            img = cv2.imread(str(d / f"{v}_rgb.png"))[:, :, ::-1]
            inst = np.load(d / f"{v}_instance.npy").astype(np.int32)
            for i in range(rec.n):
                c = rec.crop(i, v)
                if c is None:
                    continue
                (x0, y0, x1, y1), rgb, mask, _dep = c
                vis = inst[y0:y1, x0:x1] == int(rec["inst_id"][i])
                a = img[y0:y1, x0:x1].copy()
                b = rgb.copy(); b[~mask] = (b[~mask] * 0.25).astype(np.uint8)
                hid = mask & ~vis
                cimg = rgb.copy(); cimg[~hid] = (cimg[~hid] * 0.15).astype(np.uint8)
                ok = gate.usable(rec, i, v)
                tile = np.concatenate([a, b, cimg], axis=1)
                hgt = 96
                tile = cv2.resize(tile, (max(1, int(tile.shape[1] * hgt / tile.shape[0])), hgt),
                                  interpolation=cv2.INTER_NEAREST)
                lab = (f"{v} id{int(rec['inst_id'][i])} L{int(rec['layer'][i])} "
                       f"hid{hidden_fraction(rec, i, v):.2f} "
                       f"psnr{float(rec[f'{v}_agree_psnr'][i]):.0f} "
                       f"{'OK' if ok else 'GATED'}")
                tile = np.ascontiguousarray(tile)
                cv2.putText(tile, lab, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (0, 255, 0) if ok else (255, 60, 60), 1, cv2.LINE_AA)
                tiles.append(tile)
        if not tiles:
            continue
        wmax = max(t.shape[1] for t in tiles)
        sheet = np.concatenate([np.pad(t, ((0, 2), (0, wmax - t.shape[1]), (0, 0)))
                                for t in tiles], axis=0)
        cv2.imwrite(str(out / f"{d.name}_amodal.png"), sheet[:, :, ::-1])
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(out / "amodal_qa.tsv", "w") as f:
            f.write("\t".join(keys) + "\n")
            for r in rows:
                f.write("\t".join(str(r.get(k, "")) for k in keys) + "\n")
        N = len(rows)
        log.info(f"{N} amodal samples in {data_dir}")
        for key in ("n", "layers", "src_usable", "src_occluded_usable", "tgt_usable",
                    "status_ok", "status_no_match", "status_id_mismatch",
                    "status_not_rendered", "seconds"):
            if key in sums:
                log.info(f"  mean {key:<22} {sums[key] / N:.2f}")
    log.info(f"contact sheets + amodal_qa.tsv -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  REPORT (no CARLA): the band_check verdict and the pilot's numbers
# ─────────────────────────────────────────────────────────────────────────────
def band_verdict(t: dict) -> Tuple[str, str]:
    """The declared reading of a band_check run (fresh_town_capture_plan.md
    4a) from person totals in the source view: outline_px; band_px and
    band_edge_px of the amodal re-renders; r0_gained_edge_px (a plain repeat
    of the frozen frame) and r1_gained_edge_px (walkers frozen and settled as
    for a layer, nothing hidden). -> (code, sentence)."""
    if t.get("outline_px", 0) <= 0:
        return "NO_DATA", "no person outlines were measured"
    width = t["band_px"] / t["outline_px"]
    rim = max(1, t["band_edge_px"])
    s0, s1 = t["r0_gained_edge_px"] / rim, t["r1_gained_edge_px"] / rim
    if width < BAND_MIN_WIDTH:
        return ("NOT_REPRODUCED",
                f"the re-renders add {width:.2f} band px per outline px (< {BAND_MIN_WIDTH}): "
                f"this capture has no band; look at what differs from the val capture")
    if s0 >= BAND_EXPLAINS:
        return ("RENDERER",
                f"an unchanged repeat of the frozen frame redraws {s0:.0%} of the band's rim: "
                f"the renderer is not repeatable at silhouettes; fix the capture settings "
                f"or keep recording the band and drop it")
    if s1 >= BAND_EXPLAINS:
        return ("FREEZE",
                f"freezing and settling the walkers, with nothing hidden, redraws {s1:.0%} of "
                f"the rim: the custom pose or the settle ticks move silhouettes")
    return ("HIDING",
            f"repeats redraw only {s0:.0%} / {s1:.0%} of the rim: the band comes from hiding "
            f"the occluders; record it per actor (band QA) and drop it in the metric "
            f"(occluded_strict)")


def _ratio(a, b) -> float:
    return float(a) / b if b else float("nan")


def report(data_dir: str, out_path: Optional[str] = None,
           gate: Optional[AmodalGate] = None) -> dict:
    """What a capture directory holds, for the band_check run and the pilot:
      selection   from selection_log.jsonl: placements, acceptance, what each
                  stage rejected, the audit's estimate of stage 1's misses,
                  wall seconds per saved frame
      people      usable people (source view, AmodalGate): hidden-fraction
                  histograms, plain and strict (band removed), people at
                  least 20% / 50% strictly hidden, frames needed for 1,000
      band        band share of the hidden pixels; band_check's verdict
      cue         stage 2's cue against the strict hidden fraction
      skeletons   bones per walker, visibility shares, and the sanity check
                  that a matched walker's bones fall inside its amodal mask
    Prints a summary and writes <data_dir>/capture_report.json (or out_path)."""
    data_dir = Path(data_dir)
    gate = gate or AmodalGate()
    R: dict = {"data_dir": str(data_dir)}

    logp = data_dir / SELECTION_LOG
    if logp.is_file():
        with open(logp) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        res = [r.get("result") for r in rows]
        passed = lambda r: r["stage2"]["n_cue"] >= r["stage2"]["need"]
        aud = [r for r in rows if (r.get("stage1") or {}).get("audit")]
        aud2 = [r for r in aud if r.get("stage2")]
        aud_pass = sum(passed(r) for r in aud2)
        s2 = [r for r in rows if r.get("stage2")]
        s2_pass = sum(passed(r) for r in s2)
        s1_rej = res.count("occlusion_precheck")
        # P(a stage-1 reject would pass stage 2) over ALL audited rejects: one
        # that a later check (source_no_actors, ...) turns down never reaches
        # stage 2 either. Until 2026-11-03 this divided by the audited rejects
        # that REACHED stage 2, which overstated the loss by len(aud)/len(aud2)
        # (~3x on the first Town15 run: 0.87 instead of ~0.69).
        pass_rate = _ratio(aud_pass, len(aud))
        lost = s1_rej * pass_rate if aud else float("nan")
        aud_saved = {r.get("sample") for r in aud if r.get("result") == "saved"}
        levels: Dict[str, int] = {}
        for r in rows:
            lv = (r.get("target") or {}).get("level")
            if lv:
                levels[lv] = levels.get(lv, 0) + 1
        saved = res.count("saved")
        t = [r["t"] for r in rows if "t" in r]
        other: Dict[str, int] = {}
        for x in res:
            if x not in ("saved", "occlusion_precheck", "amodal_occlusion_cue", "fg_precheck",
                         "position_cap"):
                other[str(x)] = other.get(str(x), 0) + 1
        R["selection"] = dict(
            placements=len(rows), saved=saved, acceptance=_ratio(saved, len(rows)),
            fg_prechecked=res.count("fg_precheck"),
            position_capped=res.count("position_cap"),
            target_levels=levels,
            stage1_rejected=s1_rej, audited=len(aud), audited_reaching_stage2=len(aud2),
            audited_passing_stage2=aud_pass,
            # of all placements that would pass stage 2, the share stage 1 threw away
            stage1_lost_share=_ratio(lost, lost + (s2_pass - aud_pass)) if aud else float("nan"),
            stage2_evaluated=len(s2), stage2_passed=s2_pass,
            stage2_rejected=res.count("amodal_occlusion_cue"), other_results=other,
            wall_seconds_per_saved=_ratio(max(t) - min(t), saved) if len(t) > 1 else float("nan"))

    dirs = sorted(d for d in data_dir.iterdir()
                  if d.is_dir() and (d / AMODAL_FILE).is_file() and (d / "actors.json").is_file())
    people, cue_pairs, frame_secs = [], [], []
    bt = dict(outline_px=0, band_px=0, band_edge_px=0, hidden_px=0, seg_mismatch_px=0,
              r0_gained_px=0, r0_lost_px=0, r0_gained_edge_px=0,
              r1_gained_px=0, r1_lost_px=0, r1_gained_edge_px=0, rows=0)
    sk = dict(frames=0, walkers=0, matched=0, failed=0, bones=set(),
              src_vis=[0, 0, 0], in_amodal_shown=[0, 0], in_amodal_hidden=[0, 0],
              in_amodal_shown_body=[0, 0], in_amodal_hidden_body=[0, 0])
    n_qa = 0
    for d in dirs:
        rec = load_amodal(d)
        frame_secs.append(float(rec.meta.get("seconds") or 0.0))
        qa = has_band_qa(rec, "src")
        n_qa += int(qa)
        by_id = {int(rec["inst_id"][i]): i for i in range(rec.n)}
        usable = {i for i in range(rec.n)
                  if int(rec["cls"][i]) == CLS_PERSON and gate.usable(rec, i, "src")}
        for i in sorted(usable):
            people.append(dict(sample=d.name, hid=hidden_fraction(rec, i, "src"),
                               strict=strict_hidden_fraction(rec, i, "src"),
                               hidden_px=int(rec["src_hidden_px"][i]) if qa else 0,
                               band_px=int(rec["src_band_px"][i]) if qa else 0,
                               band_edge_px=int(rec["src_band_edge_px"][i]) if qa else 0))
        thr = float(rec.meta.get("capture", {}).get("cue_min_frac", AmodalConfig.cue_min_frac))
        for row in rec.meta.get("occlusion_cue", []):
            i = by_id.get(int(row["inst_ids"][0]))
            if i in usable and qa:
                cue_pairs.append((row["cue"] >= thr, strict_hidden_fraction(rec, i, "src") >= 0.2))
        for row in (rec.meta.get("band_check") or {}).get("rows", []):
            i = by_id.get(int(row["inst_id"]))
            if row["cls"] != CLS_PERSON or i not in usable or not qa or "r1" not in row:
                continue
            bt["rows"] += 1
            bt["outline_px"] += row["r0"]["outline_px"]
            bt["seg_mismatch_px"] += row["seg_mismatch_px"]
            for k in ("band_px", "band_edge_px", "hidden_px"):
                bt[k] += int(rec[f"src_{k}"][i])
            for rep in ("r0", "r1"):
                for k in ("gained_px", "lost_px", "gained_edge_px"):
                    bt[f"{rep}_{k}"] += row[rep][k]
        if (d / SKELETON_FILE).is_file():
            s = load_skeletons(d)
            sk["frames"] += 1
            sk["walkers"] += len(s["walker_id"])
            sk["failed"] += int(s["meta"].get("failed", 0))
            sk["bones"].update(s["bone_names"])
            for code in (SKEL_OUT, SKEL_HIDDEN, SKEL_SHOWN):
                sk["src_vis"][code] += int((s["src_vis"] == code).sum())
            H, W = np.load(d / "src_instance.npy").shape    # not mmap: it would lock the file on Windows
            for w, iid in enumerate(s["inst_id"]):
                i = by_id.get(int(iid)) if iid > 0 else None
                if i is None or i not in usable:
                    continue
                sk["matched"] += 1
                full = rec.full_mask(i, "src", H, W)
                u, v = s["src_uvz"][w, :, 0], s["src_uvz"][w, :, 1]
                body = np.array([is_body_bone(nm) for nm in s["bone_names"]], bool)
                for code, key in ((SKEL_SHOWN, "in_amodal_shown"), (SKEL_HIDDEN, "in_amodal_hidden")):
                    k = np.nonzero(s["src_vis"][w] == code)[0]
                    if k.size:
                        ui = np.clip(np.round(u[k]).astype(int), 0, W - 1)
                        vi = np.clip(np.round(v[k]).astype(int), 0, H - 1)
                        hit = full[vi, ui]
                        sk[key][0] += int(hit.sum())
                        sk[key][1] += int(k.size)
                        sk[key + "_body"][0] += int(hit[body[k]].sum())
                        sk[key + "_body"][1] += int(body[k].sum())

    R["frames"] = len(dirs)
    R["frames_with_band_qa"] = n_qa
    pc: Dict[str, int] = {}
    for d in dirs:
        k = frame_position(d)
        if k is not None:
            pc[k] = pc.get(k, 0) + 1
    if pc:
        srt = sorted(pc.values(), reverse=True)
        R["positions"] = dict(frames=sum(srt), positions=len(srt),
                              effective=effective_positions(pc), max_frames=srt[0],
                              max_share=_ratio(srt[0], sum(srt)),
                              top10_share=_ratio(sum(srt[:10]), sum(srt)))
    R["capture_seconds_per_frame"] = float(np.mean(frame_secs)) if frame_secs else float("nan")
    hid = np.array([p["hid"] for p in people], np.float64)
    strict = np.array([p["strict"] for p in people], np.float64)
    bins = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0 + 1e-9]
    hist = lambda x: np.histogram(x[np.isfinite(x)], bins=bins)[0].tolist()
    per_frame = _ratio(int(np.sum(strict >= 0.2)), len(dirs))
    R["people"] = dict(
        usable=len(people), bins=bins[:-1] + [1.0], hidden_hist=hist(hid),
        strict_hidden_hist=hist(strict), hid20=int(np.sum(hid >= 0.2)),
        hid20_strict=int(np.sum(strict >= 0.2)), hid50_strict=int(np.sum(strict >= 0.5)),
        hid20_strict_per_frame=per_frame,
        frames_for_1000_hid20_strict=(int(math.ceil(1000 / per_frame)) if per_frame > 0
                                      else None))
    if "selection" in R and R["selection"]["audited"]:
        # The same estimate in the benchmark's unit (2026-11-03): people
        # strictly >= 20% hidden. The first Town15 run's audit-passed frames held
        # 0.10 such people per frame against 0.85 in the frames stage 1 kept.
        s = R["selection"]
        h20 = lambda keep: int(sum(1 for p in people if p["strict"] >= 0.2 and keep(p["sample"])))
        aud_h20, kept_h20 = h20(lambda n: n in aud_saved), h20(lambda n: n not in aud_saved)
        lost_h20 = s["stage1_rejected"] * aud_h20 / s["audited"]
        s.update(audited_saved_hid20_strict=aud_h20,
                 stage1_lost_share_people=_ratio(lost_h20, lost_h20 + kept_h20))
    hpx = sum(p["hidden_px"] for p in people)
    bpx = sum(p["band_px"] for p in people)
    R["band"] = dict(person_hidden_px=hpx, person_band_px=bpx,
                     band_share=_ratio(bpx, hpx),
                     edge_share=_ratio(sum(p["band_edge_px"] for p in people), bpx))
    if bt["rows"]:
        code, why = band_verdict(bt)
        R["band"]["check"] = dict(bt, verdict=code, reading=why,
                                  band_px_per_outline_px=_ratio(bt["band_px"], bt["outline_px"]),
                                  r0_px_per_outline_px=_ratio(bt["r0_gained_px"], bt["outline_px"]),
                                  r1_px_per_outline_px=_ratio(bt["r1_gained_px"], bt["outline_px"]))
    if cue_pairs:
        tp = sum(a and b for a, b in cue_pairs)
        R["cue"] = dict(people=len(cue_pairs), precision=_ratio(tp, sum(a for a, _ in cue_pairs)),
                        recall=_ratio(tp, sum(b for _, b in cue_pairs)))
    if sk["frames"]:
        n_vis = sum(sk["src_vis"])
        R["skeletons"] = dict(
            frames=sk["frames"], walkers_per_frame=sk["walkers"] / sk["frames"],
            bone_names=len(sk["bones"]), read_failures=sk["failed"], matched_walkers=sk["matched"],
            src_out=_ratio(sk["src_vis"][SKEL_OUT], n_vis),
            src_hidden=_ratio(sk["src_vis"][SKEL_HIDDEN], n_vis),
            src_shown=_ratio(sk["src_vis"][SKEL_SHOWN], n_vis),
            shown_in_amodal=_ratio(*sk["in_amodal_shown"]),
            hidden_in_amodal=_ratio(*sk["in_amodal_hidden"]),
            # the amended sanity check (is_body_bone): hands, fingers and crl_root out
            shown_in_amodal_body=_ratio(*sk["in_amodal_shown_body"]),
            hidden_in_amodal_body=_ratio(*sk["in_amodal_hidden_body"]))

    out_path = Path(out_path) if out_path else data_dir / "capture_report.json"
    with open(out_path, "w") as f:
        json.dump(R, f, indent=2, default=float)
    _print_report(R)
    log.info(f"report -> {out_path}")
    return R


def _print_report(R: dict):
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (
        f"{x:.3f}" if isinstance(x, float) else str(x))
    log.info(f"CAPTURE REPORT {R['data_dir']}: {R['frames']} frames "
             f"({R['frames_with_band_qa']} with band QA), "
             f"{f(R['capture_seconds_per_frame'])} s amodal capture per frame")
    s = R.get("selection")
    if s:
        log.info(f"  selection: {s['placements']} placements -> {s['saved']} saved "
                 f"(acceptance {f(s['acceptance'])}); position cap rejected "
                 f"{s.get('position_capped', 0)}, pixel floor rejected "
                 f"{s.get('fg_prechecked', 0)}, stage 1 rejected {s['stage1_rejected']}, "
                 f"stage 2 rejected {s['stage2_rejected']}, other {s['other_results']}")
        if s.get("target_levels"):
            log.info(f"  camera targets: {s['target_levels']} (cluster = a walker with company)")
        log.info(f"  audit: {s['audited']} stage-1 rejects rendered, {s['audited_passing_stage2']}"
                 f" passed stage 2 -> stage 1 lost {f(s['stage1_lost_share'])} of the passing "
                 f"frames, {f(s.get('stage1_lost_share_people'))} of the people strictly >= 20% "
                 f"hidden ({s.get('audited_saved_hid20_strict', 'n/a')} such people in audited "
                 f"frames); {f(s['wall_seconds_per_saved'])} wall s per saved frame")
    q = R.get("positions")
    if q:
        log.info(f"  camera positions: {q['frames']} frames at {q['positions']} positions, "
                 f"effective {q['effective']:.1f}; the busiest holds {q['max_frames']} "
                 f"({f(q['max_share'])}), the top 10 {f(q['top10_share'])}")
    p = R["people"]
    log.info(f"  people (usable, source view): {p['usable']}; at least 20% hidden "
             f"{p['hid20']} plain, {p['hid20_strict']} strict; at least 50% strict "
             f"{p['hid50_strict']}; {f(p['hid20_strict_per_frame'])} per frame -> "
             f"{p['frames_for_1000_hid20_strict']} frames for 1,000")
    log.info(f"  hidden-fraction bins {p['bins']}: plain {p['hidden_hist']}, "
             f"strict {p['strict_hidden_hist']}")
    b = R["band"]
    log.info(f"  band: {f(b['band_share'])} of people's hidden px, {f(b['edge_share'])} of it "
             f"within {BAND_EDGE_PX} px of the visible outline")
    if "check" in b:
        c = b["check"]
        log.info(f"  BAND CHECK ({c['rows']} people): band {f(c['band_px_per_outline_px'])} px "
                 f"per outline px; repeat gained {f(c['r0_px_per_outline_px'])}, "
                 f"frozen repeat gained {f(c['r1_px_per_outline_px'])}; seg/instance "
                 f"mismatch {c['seg_mismatch_px']} px")
        log.info(f"  VERDICT {c['verdict']}: {c['reading']}")
    c = R.get("cue")
    if c:
        log.info(f"  stage-2 cue vs strictly >= 20% hidden ({c['people']} people): "
                 f"precision {f(c['precision'])}, recall {f(c['recall'])}")
    k = R.get("skeletons")
    if k:
        log.info(f"  skeletons: {f(k['walkers_per_frame'])} walkers/frame, {k['bone_names']} bone "
                 f"names, {k['read_failures']} read failures; source bones out/hidden/shown "
                 f"{f(k['src_out'])}/{f(k['src_hidden'])}/{f(k['src_shown'])}; inside the own "
                 f"amodal mask: shown {f(k['shown_in_amodal'])}, hidden {f(k['hidden_in_amodal'])}"
                 f"; body bones only (the sanity check, >= 0.90): shown "
                 f"{f(k.get('shown_in_amodal_body'))}, hidden {f(k.get('hidden_in_amodal_body'))}")


# ─────────────────────────────────────────────────────────────────────────────
#  SELFTEST (no CARLA)
# ─────────────────────────────────────────────────────────────────────────────
def selftest() -> int:
    fails = []

    def check(name, ok):
        print(("  PASS  " if ok else "  FAIL  ") + name)
        if not ok:
            fails.append(name)

    rng = np.random.default_rng(1)
    W = H = 512
    f = (W / 2.0) / math.tan(math.radians(35.0))
    cam = Camera(ue_matrix(10, -4, 3, -12, 37, 0), f, W / 2, H / 2, W, H)

    # matches carla.Transform.get_matrix when carla is importable
    try:
        import carla
        t = carla.Transform(carla.Location(1, 2, 3), carla.Rotation(pitch=10, yaw=30, roll=5))
        check("ue_matrix == carla.Transform.get_matrix",
              np.allclose(np.array(t.get_matrix()), ue_matrix(1, 2, 3, 10, 30, 5), atol=1e-5))
    except ImportError:
        print("  skip  carla not importable: get_matrix cross-check")

    C = np.stack([rng.uniform(-5, 5, 50), rng.uniform(-3, 3, 50), rng.uniform(2, 60, 50)], 1)
    P = cam.cam_to_world(C)
    check("world<->camera round trip", np.allclose(cam.world_to_cam(P), C, atol=1e-9))
    u, v, z = cam.project(P)
    Pb = cam.backproject(u, v, z)
    check("project/backproject round trip", np.allclose(Pb, P, atol=1e-6))
    # depth is along the optical axis: a point straight ahead projects to centre
    ahead = cam.cam_to_world(np.array([[0.0, 0.0, 10.0]]))
    u0, v0, z0 = cam.project(ahead)
    check("optical axis -> principal point", abs(u0[0] - W / 2) < 1e-6 and abs(v0[0] - H / 2) < 1e-6
          and abs(z0[0] - 10.0) < 1e-9)

    obb = obb_from_parts(ue_matrix(30, 5, 1, 0, 25, 0), (0, 0, 0.2), (0, 0, 0), (2.0, 1.0, 0.8))
    inside = obb.center + (rng.uniform(-0.95, 0.95, (200, 3)) * obb.extent) @ obb.R.T
    outside = obb.center + (rng.uniform(1.05, 2.0, (200, 3)) * rng.choice([-1, 1], (200, 3))
                            * obb.extent) @ obb.R.T
    check("OBB contains", obb.contains(inside).all() and not obb.contains(outside).any())
    # a ray through the box centre enters at the near face
    dirc = obb.center - cam.origin
    t = obb.ray_entry(cam.origin, dirc[None] / 1.0)
    check("ray hits box, entry before centre", np.isfinite(t[0]) and 0 < t[0] < 1.0)
    away = obb.ray_entry(cam.origin, -dirc[None])
    check("ray away from box misses", np.isinf(away[0]))
    # entry z from Camera.ray_dirs equals the camera z of the entry point
    cu, cv_, cz = cam.project(obb.center[None])
    tz = obb.ray_entry(cam.origin, cam.ray_dirs(cu, cv_))[0]
    pe = cam.origin + tz * cam.ray_dirs(cu, cv_)[0]
    check("ray_dirs parameter is camera z",
          abs(cam.world_to_cam(pe[None])[0, 2] - tz) < 1e-6 and tz < cz[0])
    check("entry point lies on the box surface",
          obb.padded(1e-6).contains(pe[None])[0] and not obb.padded(-1e-3).contains(pe[None])[0])

    # layering: no two units in a layer overlap in any view
    boxes = {}
    for k in range(30):
        x, y = rng.integers(0, 450, 2)
        boxes[k] = [(x, y, x + rng.integers(10, 80), y + rng.integers(10, 80), 1.0, 2.0),
                    (x + 20, y, x + 60, y + 50, 1.0, 2.0)]
    lay = assign_layers(list(range(30)), boxes, 4)
    clash = any(lay[a] == lay[b] and any(boxes_overlap(p, q, 4) for p, q in zip(boxes[a], boxes[b]))
                for a in range(30) for b in range(a + 1, 30))
    check("assign_layers: conflict-free", not clash and len(lay) == 30)

    # matching: a synthetic person standing in a walker box is matched to it
    depth = np.full((H, W), 80.0)
    seg = np.full((H, W), 1, np.int32)
    inst = np.zeros((H, W), np.int32)
    walker = obb_from_parts(ue_matrix(25, 0, 1.0, 0, 0, 0), (0, 0, 0), (0, 0, 0), (0.3, 0.3, 0.9))
    car = obb_from_parts(ue_matrix(40, 6, 0.8, 0, 90, 0), (0, 0, 0), (0, 0, 0), (2.2, 1.0, 0.8))
    cam0 = Camera(ue_matrix(0, 0, 2.0, 0, 0, 0), f, W / 2, H / 2, W, H)
    for oid, (o, tag, iid) in enumerate([(walker, 12, 501), (car, 14, 502)]):
        b = box2d(cam0, o)
        vv, uu = np.mgrid[b[1]:b[3], b[0]:b[2]]
        tt = o.ray_entry(cam0.origin, cam0.ray_dirs(uu.ravel().astype(float),
                                                     vv.ravel().astype(float))).reshape(vv.shape)
        hit = np.isfinite(tt)
        reg_d = depth[b[1]:b[3], b[0]:b[2]]
        closer = hit & (tt + 0.05 < reg_d)
        reg_d[closer] = tt[closer] + 0.05
        seg[b[1]:b[3], b[0]:b[2]][closer] = tag
        inst[b[1]:b[3], b[0]:b[2]][closer] = iid
    objs = [SceneObject(7, KIND_WALKER, walker), SceneObject(8, KIND_VEHICLE, car),
            SceneObject(9, KIND_WALKER, obb_from_parts(ue_matrix(25, 1.0, 1.0, 0, 0, 0),
                                                       (0, 0, 0), (0, 0, 0), (0.3, 0.3, 0.9)))]
    cands = candidate_ids(seg, inst, depth, 14)
    m = match_ids(cands, depth, cam0, objs, 0.5)
    check("candidate_ids finds both", sorted(c["inst_id"] for c in cands) == [501, 502])
    check("match_ids: person->its walker, car->vehicle", m.get(501) == 0 and m.get(502) == 1)
    # front_pixels: put a pole in front of the walker
    b = box2d(cam0, walker)
    pole_x = (b[0] + b[2]) // 2
    depth2, seg2, inst2 = depth.copy(), seg.copy(), inst.copy()
    depth2[b[1]:b[3], pole_x - 2:pole_x + 2] = 15.0
    seg2[b[1]:b[3], pole_x - 2:pole_x + 2] = 6
    inst2[b[1]:b[3], pole_x - 2:pole_x + 2] = 900
    ys, xs, hull = front_pixels(cam0, walker.padded(0.05), depth2, seg2, inst2, [501], 0.3)
    check("front_pixels finds the pole, not the walker",
          ys.size > 0 and np.all(inst2[ys, xs] == 900))
    pole = obb_from_parts(ue_matrix(15.0, 0, 1.5, 0, 0, 0), (0, 0, 0), (0, 0, 0),
                          (0.3, 0.3, 3.0))
    Pp = cam0.backproject(xs.astype(float), ys.astype(float), depth2[ys, xs].astype(float))
    so = [SceneObject(1, KIND_PARKED, pole),
          SceneObject(2, KIND_PARKED, obb_from_parts(ue_matrix(60, 30, 1, 0, 0, 0), (0, 0, 0),
                                                     (0, 0, 0), (1, 1, 1)))]
    check("objects_containing picks the pole only",
          objects_containing(Pp, so, np.arange(2), 4) == [0])

    # format round trip
    import tempfile
    members = []
    for k in range(3):
        mm = dict(inst_id=100 + k, cls=k % 2, kind=k % 3, obj_key=1000 + k, layer=k,
                  status=STATUS_OK if k < 2 else STATUS_NO_MATCH)
        for vname in VIEWS:
            if k == 2 or (vname == "tgt" and k == 1):
                mm[vname] = empty_view_record()
                continue
            h, w = 20 + k, 11 + k
            r = empty_view_record()
            r.update(box=(5, 7, 5 + w, 7 + h), rgb=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
                     mask=rng.random((h, w)) > 0.3, depth=rng.random((h, w)) * 40,
                     amodal_px=99, visible_px=50, contain=0.97, agree_psnr=31.0, residual=0.0)
            mm[vname] = r
        members.append(mm)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / AMODAL_FILE
        save_amodal(p, members, {"note": "selftest"})
        rec = load_amodal(p)
        c0 = rec.crop(0, "src")
        check("save/load: crops survive",
              c0 is not None and np.array_equal(c0[1], members[0]["src"]["rgb"])
              and np.array_equal(c0[2], members[0]["src"]["mask"]))
        check("save/load: absent view is None", rec.crop(1, "tgt") is None and rec.crop(2, "src") is None)
        check("save/load: meta + index_of", rec.meta["note"] == "selftest" and rec.index_of(101) == 1)
        from amodal_data import encoder_target, target_view_composite
        vis = np.zeros((H, W), bool)
        vis[8:20, 6:12] = True
        et = encoder_target(rec, 0, vis, 64)
        check("encoder_target shapes",
              et is not None and et["rgb"].shape == (3, 64, 64) and et["mask"].shape == (1, 64, 64)
              and et["geom"].shape == (5,))
        tgt = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        comp = target_view_composite(rec, 0, tgt, np.zeros((H, W), np.int32))
        check("target_view_composite pastes the amodal pixels",
              comp is not None and comp["amodal"].sum() == members[0]["tgt"]["mask"].sum()
              and np.array_equal(comp["image"][comp["amodal"]],
                                 members[0]["tgt"]["rgb"][members[0]["tgt"]["mask"]]))

        # the band QA fields: optional, strict fraction, gate
        from amodal_data import (BAND_QA_KEYS, band_fraction)
        members[0]["src"].update(hidden_px=49, band_px=20, band_edge_px=18)
        save_amodal(p, members, {"note": "qa"})
        rec = load_amodal(p)
        g_strict, g_loose = AmodalGate(max_band_frac=0.3), AmodalGate(max_band_frac=0.5)
        check("band QA: saved, strict fraction, band fraction, gate",
              has_band_qa(rec, "src") and int(rec["src_band_edge_px"][0]) == 18
              and abs(strict_hidden_fraction(rec, 0, "src") - 29 / 99) < 1e-9
              and abs(band_fraction(rec, 0, "src") - 20 / 49) < 1e-9
              and AmodalGate().usable(rec, 0, "src") and g_loose.usable(rec, 0, "src")
              and not g_strict.usable(rec, 0, "src"))
        old = [dict(m, **{v: {k: x for k, x in m[v].items() if k not in BAND_QA_KEYS}
                          for v in VIEWS}) for m in members]
        save_amodal(p, old, {"note": "old"})
        rec = load_amodal(p)
        check("band QA: a record without it loads, strict is nan, the gate ignores it",
              not has_band_qa(rec, "src") and np.isnan(strict_hidden_fraction(rec, 0, "src"))
              and g_strict.usable(rec, 0, "src") and "src_strict_hidden_frac_mean"
              not in summarize(rec))

    # band_qa: a person at 10 m, its re-render 1 px wider all round, rows
    # 20-30 behind a car at 6 m; one rim pixel and one car-part pixel show
    # ground nearer instead (ground is never removed, so: band)
    vis = np.zeros((40, 40), bool)
    vis[10:20, 15:25] = True
    amo = np.zeros((40, 40), bool)
    amo[9:31, 14:26] = True
    od = np.full((40, 40), 50.0, np.float32)
    osg = np.full((40, 40), 3, np.int32)
    od[vis], osg[vis] = 10.0, 12
    od[20:32, 10:30], osg[20:32, 10:30] = 6.0, 14
    od[9, 14], osg[9, 14] = 3.0, 1
    od[25, 14], osg[25, 14] = 3.0, 1
    amd = np.where(amo, 10.0, 50.0).astype(np.float32)
    check("band_qa: the rim and the ground pixels are band, the car's part is not",
          band_qa(vis, amo, od, osg, amd) == (164, 33, 32))
    v0 = np.zeros((30, 30), bool)
    v0[5:25, 10:20] = True
    v1 = np.zeros_like(v0)
    v1[5:25, 11:21] = True
    oc = outline_change(v0, v1)
    check("outline_change: a 1 px shift gains and loses one column",
          (oc["gained_px"], oc["lost_px"], oc["gained_edge_px"], oc["visible_px"],
           oc["outline_px"]) == (20, 20, 20, 200, 56))

    # stage 1: a walker whose lower part a car hides (rays to z < 0.75 m cross
    # the car: 42% of its height), one with only a car behind it, one too far
    camb = Camera(ue_matrix(0, 0, 2.0, 0, 0, 0), f, W / 2, H / 2, W, H)
    box = lambda x, y, z, e: obb_from_parts(ue_matrix(x, y, z, 0, 0, 0), (0, 0, 0), (0, 0, 0), e)
    cues = box_occlusion_cues(camb, [box(15, 0, 0.9, (0.3, 0.3, 0.9)), box(10, 0, 0.5, (2, 1, 0.5)),
                                     box(15, 5, 0.9, (0.3, 0.3, 0.9)), box(25, 5, 0.7, (2, 1, 0.7)),
                                     box(60, -3, 0.9, (0.3, 0.3, 0.9))], [0, 2, 4], 0.3)
    check("box_occlusion_cues: part hidden / nothing in front / too far",
          cues[0] is not None and 0.3 < cues[0] < 0.55 and cues[1] == 0.0 and cues[2] is None)
    # pixel floor (fg_precheck): rectangles summed, behind / off frame count 0,
    # a box straddling the image plane counts the whole frame, stop_at stops
    near, far = box(15, 0, 0.9, (0.3, 0.3, 0.9)), box(60, -3, 0.9, (0.3, 0.3, 0.9))
    r_near, r_far = box2d(camb, near), box2d(camb, far)
    a_near = (r_near[2] - r_near[0]) * (r_near[3] - r_near[1])
    a_far = (r_far[2] - r_far[0]) * (r_far[3] - r_far[1])
    check("is_body_bone: hands, fingers and crl_root out; head, spine, feet in",
          not any(map(is_body_bone, ("crl_root", "crl_hand__L", "crl_handThumb01__R",
                                     "crl_handPinkyEnd__L")))
          and all(map(is_body_bone, ("crl_Head__C", "crl_spine01__C", "crl_foot__L",
                                     "crl_arm__R", "crl_toe__L"))))
    check("fg_area_bound: sums rectangles; behind / off-frame 0; straddling = frame; stop_at",
          fg_area_bound(camb, [near, far]) == a_near + a_far
          and fg_area_bound(camb, [box(-10, 0, 0.9, (0.3, 0.3, 0.9)),
                                   box(15, 200, 0.9, (0.3, 0.3, 0.9))]) == 0
          and fg_area_bound(camb, [box(0, 0, 2.0, (1, 1, 1))]) == W * H
          and fg_area_bound(camb, [near, far], stop_at=1) == a_near
          and fg_area_bound(camb, [near.padded(0.3)]) > a_near)
    # stage 2 on the matching scene above: the pole's strip only
    cue_pole = occlusion_cue(cam0, walker.padded(0.05), depth2, seg2, inst2, [501], 0.3)
    cue_none = occlusion_cue(cam0, walker.padded(0.05), depth, seg, inst, [501], 0.3)
    check("occlusion_cue: the pole's strip, nothing without it",
          0.0 < cue_pole < 0.5 and cue_none == 0.0)

    # skeletons: walker 0 (id 501 known) head, foot behind a low wall, hips,
    # a missing bone; walker 1 (id unknown) behind the camera, off frame, at
    # the walker's surface, behind the wall
    bones = np.array([[[25, 0, 1.7], [25, 0, 0.3], [25, 0, 1.0], [np.nan] * 3],
                      [[-5, 0, 1.0], [25, 40, 1.0], [25, 0.1, 1.0], [25, 0, 0.3]]], np.float32)
    fu, fv, _fz = cam0.project(np.array([[25.0, 0.0, 0.3]]))
    fu, fv = int(round(fu[0])), int(round(fv[0]))
    depth3, inst3 = depth.copy(), inst.copy()
    depth3[fv - 1:fv + 2, fu - 1:fu + 2], inst3[fv - 1:fv + 2, fu - 1:fu + 2] = 15.0, 900
    uvz, svis = skeleton_projection(bones, cam0, depth3, inst3, np.array([501, 0]))
    hu, hv, hz = cam0.project(bones[0, :1].astype(np.float64))
    check("skeleton_projection: shown / hidden / out, own id and depth rules",
          svis.tolist() == [[SKEL_SHOWN, SKEL_HIDDEN, SKEL_SHOWN, SKEL_OUT],
                            [SKEL_OUT, SKEL_OUT, SKEL_SHOWN, SKEL_HIDDEN]]
          and np.allclose(uvz[0, 0], [hu[0], hv[0], hz[0]], atol=1e-3)
          and np.isnan(uvz[0, 3]).all())
    with tempfile.TemporaryDirectory() as td:
        names = ["crl_Head__C", "crl_foot__L", "crl_hips__C", "crl_hand__R"]
        save_skeletons(Path(td) / SKELETON_FILE, names, [7, 9], [501, 0], bones,
                       {"src": (uvz, svis), "tgt": (uvz, svis)}, {"note": "t"})
        sk = load_skeletons(td)
        check("skeletons: save/load round trip",
              sk["bone_names"] == names and sk["walker_id"].tolist() == [7, 9]
              and sk["inst_id"].tolist() == [501, 0] and np.array_equal(sk["src_vis"], svis)
              and np.allclose(sk["world"], bones, equal_nan=True) and sk["meta"]["note"] == "t")

    # camera positions (max_per_position / position_cap, 2026-11-09): frames 0,
    # 1 and 3 share a position; the log saved 3 before 1, so 1 is the third
    with tempfile.TemporaryDirectory() as td:
        for i, (x, y) in enumerate([(1.04, 2.0), (1.0, 2.0), (5.0, 5.0), (1.01, 2.03), (5.0, 5.0)]):
            d = Path(td) / f"T_{i:06d}"
            d.mkdir()
            (d / "actors.json").write_text("[]")
            (d / "camera.json").write_text(json.dumps(
                {"town": "T", "source": {"x": x, "y": y, "z": 3.0}}))
        (Path(td) / SELECTION_LOG).write_text("".join(
            json.dumps({"result": "saved", "sample": f"T_{i:06d}"}) + "\n" for i in (0, 3, 1, 2, 4)))
        plan = plan_position_cap(td, 2)
        check("position_key at 0.1 m; position_cap keeps the first N per position in LOG order",
              position_key("T", 1.04, 2.0) == "T@1.0,2.0" == position_key("T", 1.01, 2.03)
              and [o["sample"] for o in plan["over"]] == ["T_000001"]
              and plan["over"][0]["rank"] == 3 and len(plan["kept"]) == 4
              and plan["after"] == {"T@1.0,2.0": 2, "T@5.0,5.0": 2}
              and abs(effective_positions(plan["after"]) - 2.0) < 1e-12)

    # band_check's declared reading
    base = dict(outline_px=1000, band_px=1500, band_edge_px=1400,
                r0_gained_edge_px=0, r1_gained_edge_px=0)
    check("band_verdict: hiding / renderer / freeze / not reproduced / no data",
          [band_verdict(dict(base, **kw))[0] for kw in
           ({}, {"r0_gained_edge_px": 900}, {"r1_gained_edge_px": 800},
            {"band_px": 50, "band_edge_px": 50}, {"outline_px": 0})]
          == ["HIDING", "RENDERER", "FREEZE", "NOT_REPRODUCED", "NO_DATA"])

    # tag tables agree with pipeline2_carla_v2 when it is importable
    try:
        import pipeline2_carla_v2 as p2
        check("tag tables match pipeline2_carla_v2",
              tuple(p2.CARLA_PERSON_TAGS) == PERSON_TAGS and tuple(p2.CARLA_VEHICLE_TAGS) == VEHICLE_TAGS
              and all(p2.CARLA_TAG_TO_SIMPLE.get(t, 0) in (0, 3, 4, 6, 7) for t in GROUND_TAGS))
    except Exception as e:
        print(f"  skip  pipeline2_carla_v2 not importable ({type(e).__name__})")

    print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'}")
    return 0 if not fails else 1


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def collect_args(c, output_dir: str, num_samples: int):
        # Added per subcommand, not through argparse `parents`: parents share
        # their actions, so one subcommand's set_defaults changed the other's.
        c.add_argument("--carla_host", default="localhost")
        c.add_argument("--carla_port", type=int, default=2000)
        c.add_argument("--output_dir", default=output_dir)
        c.add_argument("--num_samples", type=int, default=num_samples)
        c.add_argument("--num_npc_vehicles", type=int, default=None)
        c.add_argument("--num_npc_walkers", type=int, default=None)
        c.add_argument("--town", default=None)
        c.add_argument("--weather", default="keep")
        c.add_argument("--weather_every", type=int, default=200)
        c.add_argument("--move_profile", default="standard")
        c.add_argument("--ticks_between", type=int, default=4)
        c.add_argument("--max_members", type=int, default=AmodalConfig.max_members)
        c.add_argument("--step_s", type=float, default=AmodalConfig.step_s)
        c.add_argument("--settle_ticks", type=int, default=AmodalConfig.settle_ticks)
        c.add_argument("--freeze_ticks", type=int, default=AmodalConfig.freeze_ticks)
        c.add_argument("--settle_after_move", type=int, default=AmodalConfig.settle_after_move)
        c.add_argument("--debug_settle", type=int, default=0)
        c.add_argument("--log_every", type=int, default=AmodalConfig.log_every)
        c.add_argument("--refresh_every", type=int, default=AmodalConfig.refresh_every)
        c.add_argument("--seed", type=int, default=None)
        c.add_argument("--occlusion_rich", action="store_true",
                       help="keep only frames with --min_occluded_people walkers at least "
                            "--cue_min_frac hidden (fresh_town_capture_plan.md section 3)")
        c.add_argument("--min_occluded_people", type=int,
                       default=AmodalConfig.min_occluded_people)
        c.add_argument("--cue_min_frac", type=float, default=AmodalConfig.cue_min_frac)
        c.add_argument("--precheck_min_frac", type=float, default=AmodalConfig.precheck_min_frac)
        c.add_argument("--precheck_audit", type=float, default=AmodalConfig.precheck_audit)
        c.add_argument("--placement_tries", type=int, default=AmodalConfig.placement_tries)
        c.add_argument("--target_min_neighbors", type=int,
                       default=AmodalConfig.target_min_neighbors,
                       help="occlusion_rich: aim at a walker with at least this many others "
                            "within --target_cluster_m (0 = any walker, the original choice)")
        c.add_argument("--target_cluster_m", type=float, default=AmodalConfig.target_cluster_m)
        c.add_argument("--no_fg_precheck", action="store_true",
                       help="occlusion_rich: render placements whose boxes cannot reach the "
                            "pixel floor too (the behaviour before 2026-11-03)")
        c.add_argument("--max_per_position", type=int, default=AmodalConfig.max_per_position,
                       help="at most this many frames per camera position (spawn point); a "
                            "placement at a full one is rejected before rendering. Cap the "
                            "frames already captured first (position_cap). 0 = off")
        c.add_argument("--no_skeletons", action="store_true", help="do not write skeletons.npz")

    collect_args(sub.add_parser("collect", help="collect pairs + amodal renders"),
                 "./carla_data_amodal", 1500)
    collect_args(sub.add_parser("band_check",
                                help="collect a few frames with two extra renders each, then "
                                     "report where the band comes from "
                                     "(fresh_town_capture_plan.md 4a)"),
                 "./amodal_band_check", 30)
    i = sub.add_parser("inspect", help="contact sheets + QA table (no CARLA)")
    i.add_argument("--data_dir", required=True)
    i.add_argument("--n", type=int, default=12)
    i.add_argument("--out", default="amodal_inspect")
    r = sub.add_parser("report", help="selection, hidden-people, band and skeleton numbers "
                                      "of a capture directory (no CARLA)")
    r.add_argument("--data_dir", required=True)
    r.add_argument("--out", default=None, help="default <data_dir>/capture_report.json")
    pc = sub.add_parser("position_cap",
                        help="keep the first N frames per camera position (capture order); "
                             "list the rest and, with --apply, move them into "
                             "<data_dir>/_quarantine/ (no CARLA)")
    pc.add_argument("--data_dir", required=True)
    pc.add_argument("--max_per_position", type=int, required=True)
    pc.add_argument("--apply", action="store_true",
                    help="move the frames (default: dry run, nothing changes)")
    pc.add_argument("--tsv", default=None, help="default <data_dir>_quarantine.tsv beside it")
    sub.add_parser("selftest", help="geometry + format tests (no CARLA)")
    cl = sub.add_parser("cleanup", help="destroy every vehicle/walker/controller/sensor on "
                                        "the server and set it asynchronous (after a crash)")
    cl.add_argument("--carla_host", default="localhost")
    cl.add_argument("--carla_port", type=int, default=2000)
    return ap


def main():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = build_parser().parse_args()

    if args.mode == "selftest":
        sys.exit(selftest())
    if args.mode == "inspect":
        inspect(args.data_dir, args.n, args.out, AmodalGate())
        return
    if args.mode == "report":
        report(args.data_dir, args.out)
        return
    if args.mode == "position_cap":
        apply_position_cap(args.data_dir, args.max_per_position, apply=args.apply, tsv=args.tsv)
        return
    if args.mode == "cleanup":
        sys.exit(cleanup_server(args.carla_host, args.carla_port))

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
    p2 = _collector_base()
    cfg = p2.Config()
    p2.apply_move_profile(cfg, args.move_profile)
    acfg = AmodalConfig(max_members=args.max_members, step_s=args.step_s,
                        settle_ticks=args.settle_ticks, freeze_ticks=args.freeze_ticks,
                        settle_after_move=args.settle_after_move,
                        debug_settle=args.debug_settle, log_every=args.log_every,
                        refresh_every=args.refresh_every,
                        occlusion_rich=args.occlusion_rich,
                        min_occluded_people=args.min_occluded_people,
                        cue_min_frac=args.cue_min_frac,
                        precheck_min_frac=args.precheck_min_frac,
                        precheck_audit=args.precheck_audit,
                        placement_tries=args.placement_tries,
                        target_min_neighbors=args.target_min_neighbors,
                        target_cluster_m=args.target_cluster_m,
                        fg_precheck=not args.no_fg_precheck,
                        max_per_position=args.max_per_position,
                        record_skeletons=not args.no_skeletons,
                        band_check=args.mode == "band_check")
    Collector = make_collector_class()
    col = Collector(host=args.carla_host, port=args.carla_port,
                    output_dir=args.output_dir, cfg=cfg, amodal_cfg=acfg)
    col.collect_dataset(num_samples=args.num_samples,
                        num_npc_vehicles=args.num_npc_vehicles,
                        num_npc_walkers=args.num_npc_walkers,
                        town=args.town, weather=args.weather,
                        weather_every=args.weather_every,
                        ticks_between=args.ticks_between)
    st = col._amodal_stats
    if st.get("samples"):
        n = st["samples"]
        log.info(f"[amodal] {int(n)} samples | {st['seconds'] / n:.1f}s amodal capture each | "
                 f"{st['ok'] / n:.1f} OK actors / sample | {st['layers'] / n:.1f} layers")
    if args.mode == "band_check" or (acfg.occlusion_rich and st.get("samples")):
        try:
            report(args.output_dir)
        except Exception:
            log.exception("[amodal] report failed (the samples are saved; run `report` again)")
    # Same reason as pipeline2_carla_v2's collect: the 0.9.16 client aborts in
    # interpreter shutdown even after a clean run.
    logging.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
