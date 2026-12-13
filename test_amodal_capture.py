"""
Tests for amodal_capture's collector glue against a FAKE CARLA: the occlusion-
rich selection (stage 1 before anything renders, stage 2 on the rendered
depth, the placement retries, selection_log.jsonl), the band QA, the
band_check renders and their verdicts, the skeletons, and `report` -- all
through the real CARLACollector.collect_sample and AmodalCollector code.

The fake world draws boxes (depth, semantic tag, instance id, flat colour)
with amodal_capture's own Camera / OBB geometry on a ground plane, encodes
them the way CARLA's sensors do, and honours the calls the collector makes
(walker bones and custom pose, batched transforms, map objects on/off, the
step size). Knobs make its walkers redraw WIDER -- when anything is hidden
(the band as B2 found it), on every render after the pair (a renderer that
is not repeatable), or in the frozen custom pose -- so each branch of
band_check's declared reading is exercised.

No CARLA server, no GPU. Run with the stub runner on a machine without
torchvision (pipeline2_carla_v2 imports it):

    python test_amodal_capture.py          exit 0 = all pass
"""
import fnmatch
import json
import logging
import os
import queue
import random
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

FAILS = []


def check(name, ok):
    print(("  PASS  " if ok else "  FAIL  ") + name)
    if not ok:
        FAILS.append(name)


# ─────────────────────────────────────────────────────────────────────────────
#  A FAKE carla MODULE (installed before anything imports carla)
# ─────────────────────────────────────────────────────────────────────────────
class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def distance(self, o):
        return float(np.linalg.norm([self.x - o.x, self.y - o.y, self.z - o.z]))


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = float(pitch), float(yaw), float(roll)


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location if location is not None else Location()
        self.rotation = rotation if rotation is not None else Rotation()

    def _m(self):
        import amodal_capture as ac
        l, r = self.location, self.rotation
        return ac.ue_matrix(l.x, l.y, l.z, r.pitch, r.yaw, r.roll)

    def get_matrix(self):
        return self._m().tolist()

    def get_inverse_matrix(self):
        return np.linalg.inv(self._m()).tolist()


class WalkerBoneControlIn:
    def __init__(self, bones):
        self.bone_transforms = list(bones)


def tf_at(x, y, z, yaw=0.0):
    return Transform(Location(x, y, z), Rotation(yaw=yaw))


def copy_tf(t):
    return Transform(Location(t.location.x, t.location.y, t.location.z),
                     Rotation(t.rotation.pitch, t.rotation.yaw, t.rotation.roll))


carla = types.ModuleType("carla")
carla.Location, carla.Rotation, carla.Transform = Location, Rotation, Transform
carla.WalkerBoneControlIn = WalkerBoneControlIn
carla.command = NS(SetSimulatePhysics=lambda a, on: ("physics", a, on),
                   ApplyTransform=lambda a, tf: ("transform", a, tf),
                   SetAutopilot=lambda a, on, port=None: ("autopilot", a, on),
                   DestroyActor=lambda a: ("destroy", a))
sys.modules["carla"] = carla

import amodal_capture as ac          # noqa: E402
import amodal_data as ad             # noqa: E402
import pipeline2_carla_v2 as p2      # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
#  THE FAKE WORLD
# ─────────────────────────────────────────────────────────────────────────────
class ActorList(list):
    def filter(self, pattern):
        return ActorList(a for a in self if fnmatch.fnmatch(a.type_id, pattern))


class FakeActor:
    def __init__(self, aid, type_id, tf, extent, inst, tag, color):
        self.id, self.type_id, self._tf = aid, type_id, tf
        self.inst, self.tag, self.color = inst, tag, color
        self.bounding_box = NS(location=Location(), rotation=Rotation(), extent=Location(*extent))
        self.is_alive = True

    def get_transform(self):
        return copy_tf(self._tf)

    def get_location(self):
        return copy_tf(self._tf).location

    def obb(self):
        return ac.actor_obb(self._tf, self.bounding_box)

    @property
    def hidden(self):
        return self._tf.location.z < -100.0


class FakeWalker(FakeActor):
    """Bones at fixed offsets from the actor origin (the capsule centre, as
    in CARLA); hidden while its root bone sits 500 m down."""
    BONES = (("crl_root", (0, 0, -0.9)), ("crl_hips__C", (0, 0, 0)),
             ("crl_Head__C", (0, 0, 0.75)), ("crl_hand__L", (0, -0.3, 0)),
             ("crl_hand__R", (0, 0.3, 0)), ("crl_foot__L", (0, -0.12, -0.8)),
             ("crl_foot__R", (0, 0.12, -0.8)))

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.root = Transform()
        self.custom = False

    def get_pose_from_animation(self):
        pass

    def blend_pose(self, w):
        pass

    def show_pose(self):
        self.custom = True

    def hide_pose(self):
        self.custom = False

    def set_bones(self, ctrl):
        for name, t in ctrl.bone_transforms:
            if name == "crl_root":
                self.root = copy_tf(t)

    @property
    def hidden(self):
        return self.root.location.z < -100.0

    def get_bones(self):
        l, r = self._tf.location, self._tf.rotation
        M = ac.ue_matrix(l.x, l.y, l.z, r.pitch, r.yaw, r.roll)
        out = []
        for name, off in self.BONES:
            p = M @ np.array([*off, 1.0])
            out.append(NS(name=name, world=tf_at(*p[:3]), component=Transform(),
                          relative=copy_tf(self.root) if name == "crl_root" else Transform()))
        return NS(bone_transforms=out)


def render_boxes(cam, items):
    """Depth (camera z), semantic tag, instance id and colour of the nearest
    box per pixel, over a ground plane (tag 1) and a far wall (tag 3, 60 m)."""
    H, W = cam.H, cam.W
    vv, uu = np.mgrid[0:H, 0:W]
    dirs = cam.ray_dirs(uu.ravel().astype(np.float64), vv.ravel().astype(np.float64))
    n = H * W
    depth = np.full(n, 60.0)
    tag = np.full(n, 3, np.int32)
    inst = np.zeros(n, np.int32)
    rgb = np.empty((n, 3), np.uint8)
    rgb[:] = (140, 140, 150)
    down = dirs[:, 2] < -1e-9
    tg = np.full(n, np.inf)
    tg[down] = -cam.origin[2] / dirs[down, 2]
    g = tg < depth
    depth[g], tag[g], rgb[g] = tg[g], 1, (90, 90, 90)
    for obb, iid, t, col in items:
        te = obb.ray_entry(cam.origin, dirs)
        hit = te < depth
        depth[hit], inst[hit], tag[hit], rgb[hit] = te[hit], iid, t, col
    return (depth.reshape(H, W), tag.reshape(H, W), inst.reshape(H, W), rgb.reshape(H, W, 3))


def encode(kind, r):
    """BGRA bytes, as CARLA's sensors deliver them (pipeline2_carla_v2's decoders)."""
    depth, tag, inst, rgb = r
    H, W = depth.shape
    out = np.zeros((H, W, 4), np.uint8)
    out[..., 3] = 255
    if kind == "rgb":
        out[..., 0], out[..., 1], out[..., 2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]
    elif kind == "depth":
        N = np.round(depth / 1000.0 * (256 ** 3 - 1)).astype(np.int64)
        out[..., 2], out[..., 1], out[..., 0] = N & 255, (N >> 8) & 255, (N >> 16) & 255
    elif kind == "seg":
        out[..., 2] = tag
    else:
        out[..., 2], out[..., 1], out[..., 0] = tag, (inst >> 8) & 255, inst & 255
    return out.tobytes()


class FakeImage:
    def __init__(self, frame, W, H, make):
        self.frame, self.width, self.height = frame, W, H
        self._make, self._raw = make, None

    @property
    def raw_data(self):                 # rendered only if someone reads it
        if self._raw is None:
            self._raw = self._make()
        return self._raw


class FakeSensor:
    def __init__(self, world, kind):
        self.world, self.kind, self.tf, self.cb = world, kind, Transform(), None

    def set_transform(self, tf):
        self.tf = copy_tf(tf)

    def listen(self, cb):
        self.cb = cb

    def emit(self, frame, snap):
        tf, world, kind = copy_tf(self.tf), self.world, self.kind
        self.cb(FakeImage(frame, world.W, world.H,
                          lambda: encode(kind, world.render(frame, tf, snap))))


class FakeWorld:
    def __init__(self, W, H, f, band_m=0.0):
        self.W, self.H, self.f = W, H, f
        self.actors, self.env, self.sensors, self.spawn_points = {}, {}, [], []
        self.frame = 1000
        self.settings = NS(fixed_delta_seconds=0.05, synchronous_mode=True)
        self.band_m = band_m
        self.pad_always = False       # every render drawn wider (set after the pair)
        self.pad_on_pose = False      # walkers drawn wider while in their custom pose
        self._cache = {}

    def add(self, a):
        self.actors[a.id] = a
        return a

    def get_actors(self):
        return ActorList(a for a in self.actors.values() if a.is_alive)

    def get_actor(self, aid):
        a = self.actors.get(aid)
        return a if a is not None and a.is_alive else None

    def get_map(self):
        return NS(name="TownFake", get_spawn_points=lambda: [copy_tf(t) for t in self.spawn_points])

    def get_settings(self):
        return NS(fixed_delta_seconds=self.settings.fixed_delta_seconds, synchronous_mode=True)

    def apply_settings(self, s):
        self.settings = NS(fixed_delta_seconds=s.fixed_delta_seconds, synchronous_mode=True)

    def enable_environment_objects(self, ids, enabled):
        for i in ids:
            self.env[int(i)]["enabled"] = bool(enabled)

    def tick(self):
        self.frame += 1
        snap = self._snapshot()
        self._cache = {}
        for s in self.sensors:
            s.emit(self.frame, snap)
        return self.frame

    def _snapshot(self):
        hidden_any = (any(a.hidden for a in self.actors.values())
                      or any(not e["enabled"] for e in self.env.values()))
        posed = any(getattr(a, "custom", False) for a in self.actors.values())
        pad = self.band_m if (hidden_any or self.pad_always
                              or (self.pad_on_pose and posed)) else 0.0
        items = []
        for a in self.actors.values():
            if not a.is_alive or a.hidden:
                continue
            obb = a.obb()
            if isinstance(a, FakeWalker) and pad:
                obb = obb.padded(pad)
            items.append((obb, a.inst, a.tag, a.color))
        items += [(e["obb"], e["inst"], e["tag"], e["color"])
                  for e in self.env.values() if e["enabled"]]
        return items

    def render(self, frame, tf, snap):
        l, r = tf.location, tf.rotation
        key = (frame, l.x, l.y, l.z, r.pitch, r.yaw, r.roll)
        if key not in self._cache:
            cam = ac.Camera(ac.ue_matrix(l.x, l.y, l.z, r.pitch, r.yaw, r.roll),
                            self.f, self.W / 2.0, self.H / 2.0, self.W, self.H)
            self._cache[key] = render_boxes(cam, snap)
        return self._cache[key]


class FakeClient:
    def __init__(self, world):
        self.world = world

    def apply_batch_sync(self, cmds):
        for c in cmds:
            if c[0] == "transform":
                self.world.actors[c[1]]._tf = copy_tf(c[2])
            elif c[0] == "destroy" and c[1] in self.world.actors:
                self.world.actors[c[1]].is_alive = False
        return [NS(error="") for _ in cmds]


def box(x, y, z, e):
    return ac.obb_from_parts(ac.ue_matrix(x, y, z, 0, 0, 0), (0, 0, 0), (0, 0, 0), e)


WALKERS = {"A": (11, (14.0, -1.0), 501), "B": (12, (16.0, 2.5), 502),
           "C": (14, (13.0, 6.5), 504), "D": (15, (45.0, -12.0), 505),
           "E": (16, (-10.0, 0.0), 506)}


def build(td, band_m=0.0, **acfg_kw):
    """Spawn point 0 looks down +x at: walker A behind a parked car, B behind a
    driving car, C behind a pole, D far off; spawn point 1 looks the other
    way, at walker E with nothing in front of it."""
    cfg = p2.Config()
    cfg.image_w = cfg.image_h = 320
    cfg.min_source_fg_pixels, cfg.min_target_fg_pixels = 200, 50
    cfg.move_type_weights = {"inplace": 1.0}
    cfg.pitch_down_min = cfg.pitch_down_max = 3.0
    cfg.yaw_min, cfg.yaw_max, cfg.yaw_abs_min = -4.0, 4.0, 0.0
    cfg.height_min, cfg.height_max = 0.0, 0.3
    kw = dict(refresh_every=0, log_every=1000, placement_tries=3, precheck_audit=0.0)
    kw.update(acfg_kw)
    acfg = ac.AmodalConfig(**kw)
    world = FakeWorld(cfg.image_w, cfg.image_h, cfg.focal_length, band_m)
    world.spawn_points = [tf_at(0, 0, 0, yaw=0.0), tf_at(0, 0, 0, yaw=180.0)]
    for name, (aid, (x, y), iid) in WALKERS.items():
        world.add(FakeWalker(aid, "walker.pedestrian.0001", tf_at(x, y, 0.9), (0.4, 0.4, 0.9),
                             iid, 12, (60 + 30 * (aid % 5), 200 - aid, 60)))
    world.add(FakeActor(13, "vehicle.audi.a2", tf_at(11.5, 2.5, 0.6), (2.2, 0.95, 0.6),
                        503, 14, (220, 220, 40)))
    parked = ac.SceneObject(900001, ad.KIND_PARKED, box(10.5, -1.0, 0.6, (2.0, 0.9, 0.6)))
    pole = ac.SceneObject(900002, ad.KIND_PARKED, box(9.0, 4.5, 2.0, (0.15, 0.15, 2.0)))
    world.env = {900001: dict(obb=parked.obb, inst=601, tag=14, color=(40, 220, 220), enabled=True),
                 900002: dict(obb=pole.obb, inst=602, tag=6, color=(230, 230, 230), enabled=True)}
    col = ac.make_collector_class()(host="fake", port=0, output_dir=str(td), cfg=cfg,
                                    amodal_cfg=acfg)
    col.world, col.client, col.town, col._tm = world, FakeClient(world), "TownFake", None
    col._env = dict(parked=[parked], static=[pole], static_centers=np.array([pole.obb.center]))
    col._sensors, col._queues = {}, {}
    for key, _type in p2.CARLACollector._SENSOR_SPECS:
        s, q = FakeSensor(world, key.split("_", 1)[1]), queue.Queue()
        s.listen(q.put)
        world.sensors.append(s)
        col._sensors[key], col._queues[key] = s, q
    return col, world


def log_rows(td):
    p = Path(td) / ac.SELECTION_LOG
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def person_rows(rec):
    return [i for i in range(rec.n) if int(rec["cls"][i]) == ad.CLS_PERSON and rec.ok(i)]


# ─────────────────────────────────────────────────────────────────────────────
#  TESTS
# ─────────────────────────────────────────────────────────────────────────────
def test_selection_and_capture():
    with tempfile.TemporaryDirectory() as td:
        random.seed(3)
        np.random.seed(3)
        col, world = build(td, band_m=0.08, occlusion_rich=True)

        # facing away (only walker E, nothing in front): stage 1 turns every
        # try down before a single tick, nothing is saved, the step untouched
        f0 = world.frame
        r = col.collect_sample(0, spawn_point_idx=1)
        rows = log_rows(td)
        check("stage 1: every try rejected before anything renders",
              r is None and len(rows) == 3
              and all(x["result"] == "occlusion_precheck" for x in rows)
              and [x["attempt"] for x in rows] == [0, 1, 2]
              and all(x["stage1"]["walkers"] == 1 and x["stage1"]["n_cue"] == 0 for x in rows)
              and world.frame == f0 and not list(Path(td).glob("TownFake_*"))
              and world.settings.fixed_delta_seconds == 0.05)

        # facing the scene: both stages pass, the sample is saved
        path = col.collect_sample(1, spawn_point_idx=0)
        rows = log_rows(td)
        last = rows[-1]
        sd = Path(path) if path else Path(td) / "missing"
        check("saved: amodal.npz, skeletons.npz, actors.json; step restored; logged",
              path is not None and (sd / ad.AMODAL_FILE).is_file()
              and (sd / ac.SKELETON_FILE).is_file() and (sd / "actors.json").is_file()
              and not (sd / "actors.json.pending").exists()
              and world.settings.fixed_delta_seconds == 0.05
              and last["result"] == "saved" and last["sample"] == sd.name
              and last["stage1"]["n_cue"] >= 2 and last["stage2"]["n_cue"] >= 2)
        if path is None:
            return
        rec = ad.load_amodal(sd)
        persons = person_rows(rec)
        ids = sorted(int(rec["inst_id"][i]) for i in persons)
        cue = {r["inst_ids"][0]: r["cue"] for r in rec.meta["occlusion_cue"]}
        check("stage 2: one cue per matched walker; A and B well hidden",
              ids == [501, 502, 504] and sorted(cue) == [501, 502, 504]
              and cue[501] >= 0.2 and cue[502] >= 0.2
              and last["stage2"]["walkers"] == 3)
        band = [(int(rec["src_band_px"][i]), int(rec["src_band_edge_px"][i]),
                 int(rec["src_hidden_px"][i])) for i in persons]
        strict = {int(rec["inst_id"][i]): ad.strict_hidden_fraction(rec, i, "src")
                  for i in persons}
        check("band QA: the wider redraw is band, near the outline; the car's part is not",
              all(b > 0 and e == b and h > b for b, e, h in band)
              and strict[501] >= 0.2 and strict[502] >= 0.2)

        s = ac.load_skeletons(sd)
        wid = s["walker_id"].tolist()
        a = wid.index(11)
        nm = s["bone_names"]
        check("skeletons: every in-view walker, matched ids, 7 bones",
              sorted(wid) == [11, 12, 14, 15] and len(nm) == 7
              and dict(zip(wid, s["inst_id"].tolist())) == {11: 501, 12: 502, 14: 504, 15: 0}
              and s["meta"]["failed"] == 0)
        check("skeletons: A's head shown, its feet hidden behind the parked car",
              s["src_vis"][a, nm.index("crl_Head__C")] == ac.SKEL_SHOWN
              and s["src_vis"][a, nm.index("crl_foot__L")] == ac.SKEL_HIDDEN
              and s["src_vis"][a, nm.index("crl_foot__R")] == ac.SKEL_HIDDEN)

        # stage 2 turns the frame down (stage 1 audited through): nothing saved
        col.acfg.min_occluded_people, col.acfg.precheck_audit = 4, 1.0
        r2 = col.collect_sample(2, spawn_point_idx=0)
        rows2 = log_rows(td)[len(rows):]
        check("stage 2: audited placements rejected on the cue, the step restored",
              r2 is None and len(rows2) == 3
              and all(x["result"] == "amodal_occlusion_cue" and x["stage1"].get("audit")
                      and x["stage2"]["n_cue"] == 3 and x["stage2"]["need"] == 4 for x in rows2)
              and not (Path(td) / "TownFake_000002").exists()
              and world.settings.fixed_delta_seconds == 0.05)
        col.acfg.min_occluded_people, col.acfg.precheck_audit = 2, 0.0

        R = ac.report(td)
        sel = R["selection"]
        check("report: selection counts and the audit's estimate",
              (sel["placements"], sel["saved"], sel["stage1_rejected"], sel["stage2_rejected"],
               sel["audited"], sel["audited_reaching_stage2"], sel["audited_passing_stage2"])
              == (7, 1, 3, 3, 3, 3, 0) and sel["stage1_lost_share"] == 0.0
              and sel["fg_prechecked"] == 0 and sel["audited_saved_hid20_strict"] == 0
              and sel["stage1_lost_share_people"] == 0.0)
        pe, sk = R["people"], R["skeletons"]
        check("report: hidden people, band, skeleton sanity",
              pe["usable"] == 3 and pe["hid20_strict"] >= 2 and R["band"]["band_share"] > 0
              and R["band"]["edge_share"] == 1.0 and "check" not in R["band"]
              and sk["matched_walkers"] == 3 and sk["shown_in_amodal"] >= 0.9
              and sk["hidden_in_amodal"] >= 0.9 and R["cue"]["people"] == 3
              and sk["shown_in_amodal_body"] >= 0.9 and sk["hidden_in_amodal_body"] >= 0.9
              and (Path(td) / "capture_report.json").is_file())


def test_band_check_verdicts():
    """Each declared reading from a world that makes the band that way."""
    def run(band_m, mode=None):
        with tempfile.TemporaryDirectory() as td:
            random.seed(5)
            col, world = build(td, band_m=band_m, band_check=True)
            if mode == "pad_always":            # every render after the pair is wider
                cap = col._capture_amodal

                def wrapped(sd):
                    world.pad_always = True
                    try:
                        return cap(sd)
                    finally:
                        world.pad_always = False
                col._capture_amodal = wrapped
            world.pad_on_pose = mode == "pad_on_pose"
            path = col.collect_sample(0, spawn_point_idx=0)
            if path is None:
                return None, None, None
            rec = ad.load_amodal(path)
            R = ac.report(td)
            return R["band"].get("check"), rec, Path(td, ac.SELECTION_LOG).exists()

    chk, rec, logged = run(0.08)
    check("band_check, band only where something is hidden -> HIDING",
          chk is not None and chk["verdict"] == "HIDING" and chk["rows"] == 3
          and chk["r0_gained_px"] == 0 and chk["r1_gained_px"] == 0 and chk["band_px"] > 0
          and chk["seg_mismatch_px"] == 0 and not logged)
    chk, rec, _ = run(0.0)
    check("band_check, no band at all -> NOT_REPRODUCED, zero band QA",
          chk is not None and chk["verdict"] == "NOT_REPRODUCED"
          and rec is not None and all(int(rec["src_band_px"][i]) == 0 for i in person_rows(rec)))
    chk, _, _ = run(0.08, "pad_always")
    check("band_check, an unchanged repeat already wider -> RENDERER",
          chk is not None and chk["verdict"] == "RENDERER" and chk["r0_gained_edge_px"] > 0)
    chk, _, _ = run(0.08, "pad_on_pose")
    check("band_check, wider only in the frozen pose -> FREEZE",
          chk is not None and chk["verdict"] == "FREEZE" and chk["r0_gained_px"] == 0
          and chk["r1_gained_edge_px"] > 0)


def test_placement_and_defaults():
    with tempfile.TemporaryDirectory() as td:
        random.seed(11)
        col, world = build(td, occlusion_rich=True)
        sp = world.get_map().get_spawn_points()
        walker_xy = {(round(a._tf.location.x, 3), round(a._tf.location.y, 3))
                     for a in world.actors.values() if isinstance(a, FakeWalker)}
        col.acfg.target_min_neighbors = 0                 # the original choice
        got = [col._spawn_index_near_actors(sp, 3) for _ in range(40)]
        # both spawn points sit at the origin: walker D (46 m) has none in the
        # ring, so it gets the nearest one instead
        far = [d for _i, d, t in got if np.hypot(t.x, t.y) > 25.0]
        check("occlusion_rich placement (target_min_neighbors 0): aimed at any walker, "
              "5-25 m away when possible",
              all(i in (0, 1) and (round(t.x, 3), round(t.y, 3)) in walker_xy
                  and (5.0 <= d <= 25.0 or np.hypot(t.x, t.y) > 25.0) for i, d, t in got)
              and far and all(abs(d - 46.57) < 0.01 for d in far)
              and "target" not in col._sel)

        # clustered targeting (the default): A, B and C stand 4-8 m apart, E
        # and D alone; every spawn point is at the origin (E 10 m, D 46.6 m)
        xy = lambda name: WALKERS[name][1]
        abc = {xy(n) for n in "ABC"}
        col.acfg.target_min_neighbors = ac.AmodalConfig.target_min_neighbors
        got, lv = [], []
        for _ in range(40):
            col._sel = {}
            got.append(col._spawn_index_near_actors(sp, 3))
            lv.append(col._sel.get("target"))
        check("clustered targeting: only walkers with company (A, B, C), 5-25 m away, logged",
              ac.AmodalConfig.target_min_neighbors == 1
              and all((round(t.x, 3), round(t.y, 3)) in abc and 5.0 <= d <= 25.0
                      for _i, d, t in got)
              and len({(round(t.x, 3), round(t.y, 3)) for _i, _d, t in got}) == 3
              and all(x and x["level"] == "cluster" and x["neighbors"] == 2
                      and x["eligible"] == 3 and x["walkers"] == 5 for x in lv))
        col.acfg.target_cluster_m = 1.0                    # nobody has company
        col._sel = {}
        got = [col._spawn_index_near_actors(sp, 3) for _ in range(40)]
        lone = col._sel.get("target")
        check("clustered targeting, no cluster: any walker with a ring point (D never)",
              all((round(t.x, 3), round(t.y, 3)) in abc | {xy("E")} for _i, _d, t in got)
              and lone["level"] == "ring" and lone["eligible"] == 0)
        col.acfg.target_min_m = 100.0                      # no ring point for anyone
        col._sel = {}
        i, d, t = col._spawn_index_near_actors(sp, 3)
        check("clustered targeting, no ring point: the original nearest-point fallback",
              col._sel["target"]["level"] == "nearest" and i in (0, 1)
              and abs(d - np.hypot(t.x, t.y)) < 1e-6)
        col.acfg.target_cluster_m = ac.AmodalConfig.target_cluster_m
        col.acfg.target_min_m = ac.AmodalConfig.target_min_m
        col._sel = {}
        col.acfg.occlusion_rich = False
        base = col._spawn_index_near_actors(sp, 3)
        col.acfg.occlusion_rich = True
        check("without occlusion_rich the base placement is used", base is not None
              and base[0] in (0, 1))
        path = col.collect_sample(3)                      # random placement end to end
        rows = log_rows(td)
        check("random placements: one log line per try, each with a result",
              1 <= len(rows) <= 3 and all(x.get("result") for x in rows)
              and (path is None) == (rows[-1]["result"] != "saved")
              and world.settings.fixed_delta_seconds == 0.05)
    with tempfile.TemporaryDirectory() as td:
        random.seed(1)
        col, world = build(td, record_skeletons=False)
        path = col.collect_sample(0, spawn_point_idx=0)
        check("default capture: one try, no selection log, --no_skeletons respected",
              path is not None and not (Path(path) / ac.SKELETON_FILE).exists()
              and not (Path(td) / ac.SELECTION_LOG).exists()
              and ad.has_band_qa(ad.load_amodal(path), "src"))


def test_fg_precheck_and_report():
    with tempfile.TemporaryDirectory() as td:
        random.seed(5)
        np.random.seed(5)
        col, world = build(td, occlusion_rich=True, precheck_audit=1.0)
        need = col.cfg.min_source_fg_pixels
        # a pixel floor no box set can reach: every try rejected before anything
        # renders, and never audited (precheck_audit is 1.0)
        col.cfg.min_source_fg_pixels = 10 ** 9
        f0 = world.frame
        r = col.collect_sample(0, spawn_point_idx=0)
        rows = log_rows(td)
        check("pixel floor: every try rejected before a tick, never audited, step untouched",
              r is None and len(rows) == 3 and all(x["result"] == "fg_precheck" for x in rows)
              and all(0 < x["stage1"]["fg_bound"] < 10 ** 9 and "audit" not in x["stage1"]
                      and "walkers" not in x["stage1"] for x in rows)
              and world.frame == f0 and not list(Path(td).glob("TownFake_*"))
              and world.settings.fixed_delta_seconds == 0.05)

        # the real floor: the scene passes it, stage 1 runs, the frame is saved,
        # and the full bound covers the person + vehicle pixels actually rendered
        col.cfg.min_source_fg_pixels, col.acfg.precheck_audit = need, 0.0
        path = col.collect_sample(1, spawn_point_idx=0)
        last = log_rows(td)[-1]
        src = col._placement[0]
        cam = ac.Camera(ac.ue_matrix(src.location.x, src.location.y, src.location.z,
                                     src.rotation.pitch, src.rotation.yaw, src.rotation.roll),
                        col.cfg.focal_length, col.cfg.cx, col.cfg.cy,
                        col.cfg.image_w, col.cfg.image_h)
        full = ac.fg_area_bound(cam, col._fg_boxes(cam.origin))
        fg_px = (int(np.isin(np.load(Path(path) / "src_seg.npy"),
                             list(p2.CARLA_PERSON_TAGS + p2.CARLA_VEHICLE_TAGS)).sum())
                 if path else -1)
        check("pixel floor: a passing scene goes on to stage 1; the bound covers the rendered "
              "person + vehicle pixels",
              path is not None and last["result"] == "saved"
              and last["stage1"]["fg_bound"] >= need and last["stage1"]["walkers"] >= 2
              and full >= fg_px > 0)
        R = ac.report(td)
        check("report: the pixel-floor rejects are counted on their own",
              R["selection"]["fg_prechecked"] == 3 and R["selection"]["saved"] == 1
              and "fg_precheck" not in R["selection"]["other_results"])

    # the lost-share estimate divides by ALL audited stage-1 rejects: 10 rejects,
    # 4 audited (1 passes stage 2, 1 fails it, 2 never reach it), 2 kept passes
    with tempfile.TemporaryDirectory() as td:
        s2 = lambda ok: dict(n_cue=2 if ok else 0, need=2, walkers=2)
        rows = ([dict(result="occlusion_precheck", stage1={"walkers": 1}, t=1.0)] * 10
                + [dict(result="saved", stage1={"audit": True}, stage2=s2(True), sample="A1", t=2.0),
                   dict(result="amodal_occlusion_cue", stage1={"audit": True}, stage2=s2(False), t=3.0),
                   dict(result="source_no_actors", stage1={"audit": True}, t=4.0),
                   dict(result="source_no_actors", stage1={"audit": True}, t=5.0),
                   dict(result="saved", stage1={}, stage2=s2(True), sample="K1", t=6.0),
                   dict(result="saved", stage1={}, stage2=s2(True), sample="K2", t=7.0)])
        (Path(td) / ac.SELECTION_LOG).write_text("".join(json.dumps(x) + "\n" for x in rows))
        sel = ac.report(td)["selection"]
        check("report: lost share = rejects x P(pass | audited) over ALL audited (10 x 1/4 = 2.5 "
              "of 4.5), not over those reaching stage 2 (5 of 7)",
              abs(sel["stage1_lost_share"] - 2.5 / 4.5) < 1e-9
              and (sel["audited"], sel["audited_reaching_stage2"]) == (4, 2))


def test_position_cap():
    """max_per_position and position_cap (2026-11-09). Both fake spawn points
    sit at the origin, so every placement lands on ONE camera position."""
    key = ac.position_key("TownFake", 0.0, 0.0)
    with tempfile.TemporaryDirectory() as td:
        random.seed(7)
        np.random.seed(7)
        col, world = build(td, occlusion_rich=True, max_per_position=1)
        path = col.collect_sample(0, spawn_point_idx=0)
        rows = log_rows(td)
        check("cap 1: the first frame at a position is saved, logged with its position, counted",
              path is not None and rows[-1]["result"] == "saved" and rows[-1]["position"] == key
              and col._pos_counts == {key: 1} and ac.frame_position(path) == key)
        f0, n0 = world.frame, len(rows)
        r1 = col.collect_sample(1, spawn_point_idx=0)
        r2 = col.collect_sample(2)                       # random placement, same position
        new = log_rows(td)[n0:]
        check("...then every placement there is rejected before anything moves or renders",
              r1 is None and r2 is None and len(new) == 6
              and all(x["result"] == "position_cap" and x["position"] == key for x in new)
              and world.frame == f0 and len(ac.finished_frames(td)) == 1
              and world.settings.fixed_delta_seconds == 0.05)
        R = ac.report(td)
        check("report: position-cap rejects counted on their own; the position spread",
              R["selection"]["position_capped"] == 6
              and "position_cap" not in R["selection"]["other_results"]
              and (R["positions"]["positions"], R["positions"]["max_frames"]) == (1, 1))

        col2, _w2 = build(td, occlusion_rich=True, max_per_position=2)
        p2_ = col2.collect_sample(3, spawn_point_idx=0)
        check("a new collector counts the frames already on disk: cap 2 allows one more",
              p2_ is not None and col2._pos_counts == {key: 2})
        col3, _w3 = build(td, occlusion_rich=True)
        p3 = col3.collect_sample(4, spawn_point_idx=0)
        check("cap off (the default, 0): saved as before, the position still logged",
              ac.AmodalConfig.max_per_position == 0 and p3 is not None
              and log_rows(td)[-1]["position"] == key)

        col4, _w4 = build(td, occlusion_rich=True, max_per_position=1)
        try:
            col4.collect_dataset(num_samples=10)
            refused = None
        except SystemExit as e:
            refused = str(e)
        check("collect_dataset refuses a folder over the cap before connecting, and names the fix",
              refused is not None and "2 frames" in refused and "position_cap --data_dir" in refused
              and "--apply" in refused)

        tsv = Path(td) / "q.tsv"
        before = [p.name for p in ac.finished_frames(td)]
        dry = ac.apply_position_cap(td, 1)
        check("position_cap dry run: 2 over the cap, nothing moved or written; default TSV "
              "beside the folder",
              len(dry["over"]) == 2 and [p.name for p in ac.finished_frames(td)] == before
              and not (Path(td) / ac.QUARANTINE_DIR).exists()
              and dry["tsv"] == str(Path(td).resolve().parent / f"{Path(td).resolve().name}"
                                                                 f"_quarantine.tsv"))
        ac.apply_position_cap(td, 1, apply=True, tsv=str(tsv))
        q = Path(td) / ac.QUARANTINE_DIR
        listed = [ln.split("\t") for ln in tsv.read_text().splitlines()
                  if ln and not ln.startswith("#") and not ln.startswith("sample\t")]
        taken, finished = p2.reserved_sample_ids(td, "TownFake")
        check("--apply: the first frame in capture order stays, the other two are MOVED into "
              "_quarantine/ and listed; the collector keeps their names reserved",
              [p.name for p in ac.finished_frames(td)] == ["TownFake_000000"]
              and sorted(p.name for p in q.iterdir()) == ["TownFake_000003", "TownFake_000004"]
              and sorted(r[0] for r in listed) == ["TownFake_000003", "TownFake_000004"]
              and all(r[1:] in (["position_cap", key, "2", "1"], ["position_cap", key, "3", "1"])
                      for r in listed)
              and finished == 1 and {0, 3, 4} <= taken
              and (q / "TownFake_000003" / ad.AMODAL_FILE).is_file())
        again = ac.apply_position_cap(td, 1, apply=True, tsv=str(tsv))
        check("...a second run finds nothing over the cap and adds no rows; collect would start",
              not again["over"] and len([ln for ln in tsv.read_text().splitlines()
                                         if ln.startswith("TownFake_")]) == 2
              and not ac.plan_position_cap(td, 1)["over"])


def test_cli():
    ap = ac.build_parser()
    c = ap.parse_args(["collect", "--occlusion_rich"])
    b = ap.parse_args(["band_check", "--town", "Town10HD"])
    b2 = ap.parse_args(["band_check", "--output_dir", "bc2", "--no_skeletons"])
    c2 = ap.parse_args(["collect"])
    check("CLI: each subcommand keeps its own defaults (collect never writes into the "
          "band-check folder)",
          (c.output_dir, c.num_samples, c.occlusion_rich) == ("./carla_data_amodal", 1500, True)
          and (b.output_dir, b.num_samples, b.occlusion_rich) == ("./amodal_band_check", 30, False)
          and (b2.output_dir, b2.no_skeletons) == ("bc2", True)
          and (c2.output_dir, c2.num_samples, c2.no_skeletons) == ("./carla_data_amodal", 1500, False)
          and c.placement_tries == ac.AmodalConfig.placement_tries
          and ap.parse_args(["report", "--data_dir", "x"]).out is None)
    n = ap.parse_args(["collect", "--occlusion_rich", "--target_min_neighbors", "0",
                       "--target_cluster_m", "6", "--no_fg_precheck"])
    check("CLI: clustered targeting and the pixel floor are on by default, both switchable",
          (c.target_min_neighbors, c.target_cluster_m, c.no_fg_precheck)
          == (1, ac.AmodalConfig.target_cluster_m, False)
          and (n.target_min_neighbors, n.target_cluster_m, n.no_fg_precheck) == (0, 6.0, True)
          and ac.AmodalConfig.fg_precheck)
    m = ap.parse_args(["collect", "--occlusion_rich", "--max_per_position", "30"])
    pc = ap.parse_args(["position_cap", "--data_dir", "d", "--max_per_position", "30"])
    pa = ap.parse_args(["position_cap", "--data_dir", "d", "--max_per_position", "30", "--apply"])
    check("CLI: --max_per_position off by default; position_cap is a dry run unless --apply",
          c.max_per_position == 0 and m.max_per_position == 30
          and (pc.data_dir, pc.max_per_position, pc.apply, pc.tsv) == ("d", 30, False, None)
          and pa.apply)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)      # pipeline2_carla_v2 sets INFO
    for t in (test_selection_and_capture, test_band_check_verdicts, test_placement_and_defaults,
              test_fg_precheck_and_report, test_position_cap, test_cli):
        print(t.__name__)
        t()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
