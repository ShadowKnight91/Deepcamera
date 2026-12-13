"""
Tests for the amodal FRONT-END (2026-10-21): amodal_completer.py and the way
pipeline2_carla_v2 lifts people with it.

  completer   window geometry, the `allowed` invariant, real and synthetic
              examples, a tiny overfit, save / load / hash
              (amodal_completer.selftest -- numpy + torch only)
  front-end   on the REAL renderer, a person whose legs a nearer wall hides:
                * zero move: identical render (image, holes, labels, ids)
                  with and without a completer -- even one that completes
                  everything it may
                * a sideways move that uncovers the legs: the completion
                  appears there, owned by the person, labelled "person",
                  flagged in the `completed` map; without a completer the
                  same pixels are not the person
                * a completer that adds nothing changes nothing at any move
              Config.coarse_cache_key, the coarse-cache file names and
              apply_saved_frontend's refusals (missing file, changed hash,
              two front-ends in one process).

CPU, no data, under a minute. The front-end half needs pipeline2_carla_v2's
imports (cv2, trimesh): without them it is SKIPPED locally, and FAILS when
REQUIRE_FRONTEND=1 (the sbatch sets it, so Sol never skips it).

    python test_amodal_completer.py          exit 0 = all pass
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("AMODAL_COMPLETER_DEVICE", "cpu")

import numpy as np
import torch

import amodal_completer as ac

FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def _raises(fn) -> bool:
    try:
        fn()
    except SystemExit:
        return True
    return False


def _completer_file(path: Path, bias: float) -> str:
    """A real CompleterNet whose mask logit is `bias` everywhere: +50 completes
    every pixel it is allowed to, -50 none."""
    torch.manual_seed(0)
    net = ac.CompleterNet()
    with torch.no_grad():
        net.out.weight[0].zero_()
        net.out.bias[0] = bias
    ac.save_completer(net, path)
    return str(path)


def test_training_data():
    """CompleterData on a fake pair written by amodal_data.save_amodal: the
    source view hides a walker's legs behind a box (a REAL example), the
    target view shows them whole (a synthetic occlusion, or the real view as
    a "do not add" example). The base dataset is a stand-in for CARLADataset,
    which needs cv2 and image files."""
    print("\ncompleter training data from an amodal record")
    import amodal_data as ad
    H = W = 256
    focal = 180.0
    rgb_o, depth_o, vis, whole, rgb_whole, depth_whole = ac.toy_frame(H, W, focal)
    ys, xs = np.nonzero(whole)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    x0, y0, x1, y1 = box
    # the target view: the same walker, taller and nothing in front
    big = np.zeros((H, W), bool)
    big[60:200, 110:150] = True
    d_big = np.full((H, W), 20.0, np.float32)
    d_big[big] = 3.0
    by = np.nonzero(big)
    bbox = (int(by[1].min()), int(by[0].min()), int(by[1].max()) + 1, int(by[0].max()) + 1)

    def view(b, rgb, mask, n_vis):
        bx0, by0, bx1, by1 = b
        return dict(box=b, rgb=rgb[by0:by1, bx0:bx1], mask=mask[by0:by1, bx0:bx1],
                    depth=np.full((by1 - by0, bx1 - bx0), 10.0, np.float32),
                    amodal_px=int(mask.sum()), visible_px=n_vis, contain=1.0,
                    agree_psnr=40.0, residual=0.0)

    member = dict(inst_id=7, cls=ad.CLS_PERSON, kind=ad.KIND_WALKER, obj_key=1, layer=0,
                  status=ad.STATUS_OK,
                  src=view(box, rgb_whole, whole, int(vis.sum())),
                  tgt=view(bbox, rgb_whole, big, int(big.sum())))

    def t(img):       # (H, W, 3) uint8 -> (3, H, W) [-1, 1]
        return torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)

    with tempfile.TemporaryDirectory() as td:
        sd = Path(td) / "Town01_000001"
        sd.mkdir()
        ad.save_amodal(sd / ad.AMODAL_FILE, [member], {"test": True})
        inst_s = np.where(vis, 7, 0).astype(np.int64)
        inst_t = np.where(big, 7, 0).astype(np.int64)
        sample = {"sample_name": sd.name,
                  "src_rgb": t(rgb_o), "src_depth": torch.from_numpy(depth_o)[None],
                  "src_instance": torch.from_numpy(inst_s)[None],
                  "src_seg": torch.from_numpy(np.where(vis, 1, 5))[None],
                  "tgt_rgb": t(rgb_whole), "tgt_depth": torch.from_numpy(d_big)[None],
                  "tgt_instance": torch.from_numpy(inst_t)[None],
                  "tgt_seg": torch.from_numpy(np.where(big, 1, 5))[None]}

        class Base:
            samples = [sd]

            def __getitem__(self, i):
                return sample

        def data(train):
            ds = ac.CompleterData.__new__(ac.CompleterData)
            ds.root, ds.base, ds.train = Path(td), Base(), train
            ds.synthetic, ds.real_whole, ds.max_per_sample = 1.0, 1.0, 12
            ds.gate, ds.focal = ad.AmodalGate(), focal
            return ds

        tr = data(True)[0]
        check("train: the hidden walker + the whole one give two examples", len(tr) == 2,
              f"{len(tr)}")
        if tr:
            e = tr[0]
            check("  examples are (5,R,R) input, (1,R,R) mask, (3,R,R) colour",
                  e["x"].shape == (5, ac.WIN_RES, ac.WIN_RES) and e["mask"].shape[0] == 1
                  and e["rgb"].shape[0] == 3)
            check("  the real example's target holds more of the walker than its input shows",
                  float(e["mask"].sum()) > float((e["x"][3] > 0).sum()))
        va = data(False)[0]
        check("val: only the walker that is >= 10% hidden", len(va) == 1, f"{len(va)}")
        batch = ac.collate([tr, va])
        check("collate stacks a frame's examples", batch is not None
              and batch["x"].shape[0] == len(tr) + len(va))
        met = ac.evaluate(ac.CompleterNet(), [batch], torch.device("cpu"))
        check("evaluate runs and counts the hidden pixels", met["hidden_px"] > 0, str(met))
        check("collate of frames with nobody is None", ac.collate([[], []]) is None)


def test_force():
    print("\ncomplete(force=..., free=...): a given whole-body mask in place of the prediction "
          "(oracle)")
    focal = 180.0
    rgb, depth, vis, whole, _rgb_w, _depth_w = ac.toy_frame(focal=focal)
    zc = float(np.median(depth[vis]))
    H, W = vis.shape

    def painted(c):
        out = np.zeros((H, W), bool)
        x0, y0, x1, y1 = c["box"]
        hid = c["hidden"]
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        out[cy0:cy1, cx0:cx1] = hid[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        return out

    with tempfile.TemporaryDirectory() as td:
        cpu = torch.device("cpu")
        none = ac.AmodalCompleter(_completer_file(Path(td) / "none.pt", -50.0), device=cpu)
        alln = ac.AmodalCompleter(_completer_file(Path(td) / "all.pt", 50.0), device=cpu)
        people = [(vis, zc)]
        check("without force, a completer that predicts nothing completes nothing",
              none.complete(rgb, depth, people, focal) == [None])
        got = none.complete(rgb, depth, people, focal, force=[whole])[0]
        allowed = ac.nearer_than(depth, zc, vis)
        expect = whole & ~vis & allowed
        check("force: the completed part is exactly the mask's hidden, allowed pixels",
              got is not None and np.array_equal(painted(got), expect),
              None if got is None else f"{int(painted(got).sum())} vs {int(expect.sum())} px")
        plain = alln.complete(rgb, depth, people, focal)[0]
        if got is not None and plain is not None:
            ref = np.zeros((H, W, 3), np.uint8)
            x0, y0, x1, y1 = plain["box"]
            ref[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = plain["texture"][
                max(0, y0) - y0:min(H, y1) - y0, max(0, x0) - x0:min(W, x1) - x0]
            gx0, gy0, gx1, gy1 = got["box"]
            mine = got["texture"][got["hidden"]]
            theirs = ref[gy0:gy1, gx0:gx1][got["hidden"]]
            check("...in the network's own colours (same RGB head as a completer that "
                  "completes everything)", np.array_equal(mine, theirs))
        every = none.complete(rgb, depth, people, focal, force=[np.ones_like(vis)])[0]
        check("force never adds outside `allowed` (the zero-move invariant)",
              every is not None and not (painted(every) & ~allowed).any())
        check("force=[None] is the plain call",
              _same(alln.complete(rgb, depth, people, focal, force=[None])[0], plain))
        tiny = vis.copy()
        ys, xs = np.nonzero(expect)
        tiny[ys[:4], xs[:4]] = True
        check(f"fewer than MIN_ADDED_PX ({ac.MIN_ADDED_PX}) forced pixels: no completion",
              none.complete(rgb, depth, people, focal, force=[tiny]) == [None])
        check("one force entry per person, or ValueError",
              _raises_value(lambda: none.complete(rgb, depth, people, focal, force=[])))
        # free (2026-10-30, the oracle's B2): what `allowed` costs
        wx0, wy0, wx1, wy1 = ac.person_window(ac.visible_box(vis), zc, focal, (H, W))
        in_win = np.zeros((H, W), bool)
        in_win[max(0, wy0):wy1, max(0, wx0):wx1] = True
        free = none.complete(rgb, depth, people, focal, force=[np.ones_like(vis)], free=True)[0]
        check("free: a forced mask is completed outside `allowed` too -- every pixel of the "
              "window but the visible ones",
              free is not None and np.array_equal(painted(free), in_win & ~vis),
              None if free is None else f"{int(painted(free).sum())} vs "
                                        f"{int((in_win & ~vis).sum())} px")
        check("...so it reaches the wall behind the person, which `allowed` never lets in",
              free is not None and bool((painted(free) & ~allowed).any()))
        check("free with force=[None] keeps the rule (the plain call)",
              _same(alln.complete(rgb, depth, people, focal, force=[None], free=True)[0], plain))
        check("free without force is refused (ValueError)",
              _raises_value(lambda: alln.complete(rgb, depth, people, focal, free=True)))


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (tuple(a["box"]) == tuple(b["box"]) and np.array_equal(a["hidden"], b["hidden"])
            and np.array_equal(a["texture"], b["texture"]))


def _raises_value(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def street(p, cfg, rng):
    """Wall at 25 m, ground below, sky strip; a person (id 7) at 9 m whose
    lower 40% is hidden by a low wall at 5 m (label 5, not an actor)."""
    H, W, F, CY = cfg.image_h, cfg.image_w, cfg.focal_length, cfg.cy
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    v = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    ground_z = np.where(v > CY + 0.5, 3.0 * F / np.maximum(v - CY, 1e-3), np.inf)
    depth = np.where(ground_z < 25.0, ground_z, 25.0).astype(np.float32)
    label = np.where(ground_z < 25.0, 3, 5).astype(np.int32)
    label[:40] = 7
    depth[:40] = 100.0
    person = np.zeros((H, W), bool)
    person[230:331, 240:271] = True
    wall = np.zeros((H, W), bool)
    wall[290:, 200:321] = True
    label[person] = 1
    depth[person] = 9.0
    label[wall] = 5
    depth[wall] = 5.0
    inst = np.zeros((H, W), np.int32)
    inst[person & ~wall] = 7
    parsed = {"depth_map": depth, "label_map": label, "instance_map": inst,
              "confidence": np.ones_like(depth)}
    return img, parsed, person & ~wall


def test_frontend():
    print("\nfront-end: people lifted with the completer, on the real renderer")
    try:
        import pipeline2_carla_v2 as p
    except ImportError as e:
        if os.environ.get("REQUIRE_FRONTEND") == "1":
            check(f"pipeline2_carla_v2 imports ({e})", False)
        else:
            print(f"  SKIP  front-end tests: pipeline2_carla_v2 does not import here ({e})")
        return

    def renders(cfg, img, parsed, move):
        pipe = p.Pipeline2(None, cfg)
        scene = pipe.build_scene(parsed, img)
        return scene, pipe.renderer.render(
            scene["persons"], scene["vehicles"], scene["background"], scene["graph"],
            move=move, return_instance_map=True, return_seg=True, return_completed=True)

    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as td:
        all_in = _completer_file(Path(td) / "all.pt", 50.0)
        none_in = _completer_file(Path(td) / "none.pt", -50.0)
        base = p.Config()
        base.device = "cpu"
        img, parsed, vis = street(p, base, rng)

        on = p.Config()
        on.device = "cpu"
        on.amodal_completer = all_in
        off = p.Config()
        off.device = "cpu"
        zero, side = p.CameraMove(), p.CameraMove(tx=2.5)

        scene_on, r_on = renders(on, img, parsed, zero)
        _scene_off, r_off = renders(off, img, parsed, zero)
        persons = scene_on["persons"]
        check("the completer extended the hidden person's billboard",
              len(persons) == 1 and persons[0].get("completed") is not None
              and bool(persons[0]["completed"].any()))
        names = ("image", "holes", "instance ids", "labels")
        for k, nm in enumerate(names):
            check(f"zero move: {nm} identical with and without the completer",
                  np.array_equal(r_on[k], r_off[k]))
        check("zero move: nothing flagged completed (all of it is behind the wall)",
              not r_on[4].any(), f"{int(r_on[4].sum())} px")

        _s, s_on = renders(on, img, parsed, side)
        _s, s_off = renders(off, img, parsed, side)
        comp = s_on[4] > 0
        n = int(comp.sum())
        check("sideways move: the uncovered hidden part is drawn", n > 100, f"{n} px")
        if n:
            check("  owned by the person (instance 7)", bool((s_on[2][comp] == 7).all()))
            check("  labelled person in the target view", bool((s_on[3][comp] == 1).all()))
            check("  not a hole", bool((s_on[1][comp] == 0).all()))
            check("  without a completer those pixels are not the person",
                  not bool((s_off[2][comp] == 7).any()))

        nothing = p.Config()
        nothing.device = "cpu"
        nothing.amodal_completer = none_in
        _s, n_side = renders(nothing, img, parsed, side)
        check("a completer that adds nothing changes nothing, even after a move",
              all(np.array_equal(n_side[k], s_off[k]) for k in range(4))
              and not n_side[4].any())

        # cache key and file names
        check("cache key without a completer is the renderer version",
              off.coarse_cache_key() == str(off.coarse_cache_version))
        key = on.coarse_cache_key()
        check("cache key with a completer carries its hash",
              key == f"{p.AMODAL_LIFT_CACHE_VERSION}ac{ac.file_tag(all_in)}", key)
        b = p.CoarseBatchBuilder(on, p.Pipeline2(None, on), td, cache_dir=str(Path(td) / "cc"))
        b._save_cache("s0", r_on[0], r_on[1], r_on[3])
        check("the coarse cache file is named by that key",
              (Path(td) / "cc" / f"s0_v{key}.npz").is_file() and b._load_cache("s0") is not None)
        b_off = p.CoarseBatchBuilder(off, p.Pipeline2(None, off), td, cache_dir=str(Path(td) / "cc"))
        check("a run without the completer does not read it", b_off._load_cache("s0") is None)

        # apply_saved_frontend
        c1 = p.Config()
        p.apply_saved_frontend(c1, {"amodal_completer": all_in,
                                    "amodal_completer_tag": ac.file_tag(all_in)}, "ck A")
        check("a checkpoint's completer is restored", c1.amodal_completer == all_in
              and c1.amodal_completer_tag == ac.file_tag(all_in))
        check("loading a second checkpoint with ANOTHER front-end into it is refused",
              _raises(lambda: p.apply_saved_frontend(c1, {}, "ck B")))
        p.apply_saved_frontend(c1, {"amodal_completer": all_in,
                                    "amodal_completer_tag": ac.file_tag(all_in)}, "ck C")
        check("... the same front-end again is fine", c1.amodal_completer == all_in)
        c2 = p.Config()
        p.apply_saved_frontend(c2, {"cfg_field": 1}, "old ck")
        check("a checkpoint from before the front-end renders without one",
              c2.amodal_completer is None and c2.amodal_completer_tag == "")
        check("a changed completer file is refused",
              _raises(lambda: p.apply_saved_frontend(
                  p.Config(), {"amodal_completer": all_in, "amodal_completer_tag": "0000000000"})))
        check("a missing completer file is refused",
              _raises(lambda: p.apply_saved_frontend(
                  p.Config(), {"amodal_completer": str(Path(td) / "gone.pt"),
                               "amodal_completer_tag": "x"})))


def test_grounded_box():
    """extract_actor_assets' tgt_box -- the region a grounded actor token may
    attend to -- must cover the completed body, or the legs the coarse render
    now draws sit outside the person's own tokens."""
    print("\ngrounded token region (tgt_box) with the completer")
    try:
        import pipeline2_carla_v2 as p
        import pipeline2_compositional as pc
    except ImportError as e:
        if os.environ.get("REQUIRE_FRONTEND") == "1":
            check(f"pipeline2_compositional imports ({e})", False)
        else:
            print(f"  SKIP  grounded-box tests: pipeline2_compositional does not import here ({e})")
        return
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as td:
        all_in = _completer_file(Path(td) / "all.pt", 50.0)
        none_in = _completer_file(Path(td) / "none.pt", -50.0)
        cfgs = {}
        for name, path in (("off", None), ("all", all_in), ("none", none_in)):
            c = p.Config()
            c.device = "cpu"
            c.amodal_completer = path
            cfgs[name] = c
        img, parsed, vis = street(p, cfgs["off"], rng)
        rend = p.CoarseRenderer(cfgs["off"])
        slc = pc.SLConfig()

        def box(name, move):
            a = pc.extract_actor_assets(img, parsed["label_map"], parsed["instance_map"],
                                        parsed["depth_map"], move, cfgs[name], rend, slc)
            k = int(np.nonzero(a["inst_id"] == 7)[0][0])
            return a["tgt_box"][k]

        H = cfgs["off"].image_h
        for mv_name, mv in (("zero move", p.CameraMove()), ("sideways move", p.CameraMove(tx=2.5))):
            b_off, b_all, b_none = box("off", mv), box("all", mv), box("none", mv)
            check(f"{mv_name}: the completed person's box reaches further down",
                  b_all[3] > b_off[3] + 20.0 / H, f"y1 {b_off[3]:.3f} -> {b_all[3]:.3f}")
            check(f"{mv_name}: and still holds the visible part",
                  b_all[0] <= b_off[0] + 1e-6 and b_all[1] <= b_off[1] + 1e-6)
            check(f"{mv_name}: a completer that adds nothing leaves the box alone",
                  np.allclose(b_none, b_off))
        b0 = box("all", p.CameraMove())
        check("zero move: the box covers the whole person, legs included",
              b0[3] >= 331.0 / H - 1e-6, f"y1 {b0[3] * H:.1f} px vs legs end 331")


def test_trainer_flag():
    """--amodal_completer on a TRAINING run, both backends (2026-10-25: the
    ControlNet baseline on the same completed coarse render). The flag must
    reach cfg BEFORE the trainer is built (its caches are keyed by it), the
    saved config must restore it for evaluation, and a resume may not add,
    drop or swap it."""
    print("\ntraining flag: --amodal_completer (shared helpers + ControlNet)")
    try:
        import pipeline2_carla_v2 as p
    except ImportError as e:
        if os.environ.get("REQUIRE_FRONTEND") == "1":
            check(f"pipeline2_carla_v2 imports ({e})", False)
        else:
            print(f"  SKIP  training-flag tests: pipeline2_carla_v2 does not import here ({e})")
        return
    with tempfile.TemporaryDirectory() as td:
        path = _completer_file(Path(td) / "c.pt", 50.0)
        other = _completer_file(Path(td) / "d.pt", -50.0)
        tag = ac.file_tag(path)
        on = p.Config()
        p.enable_amodal_completer(on, path)
        check("enable: absolute path and hash recorded, cache key carries the hash",
              on.amodal_completer == str(Path(path).absolute()) and on.amodal_completer_tag == tag
              and on.coarse_cache_key() == f"{p.AMODAL_LIFT_CACHE_VERSION}ac{tag}",
              on.coarse_cache_key())
        off = p.Config()
        p.enable_amodal_completer(off, None)
        check("enable(None) leaves the front-end off",
              off.amodal_completer is None and off.coarse_cache_key() == str(off.coarse_cache_version))
        check("enable refuses a missing file",
              _raises(lambda: p.enable_amodal_completer(p.Config(), str(Path(td) / "gone.pt"))))
        back = p.Config()
        p.apply_saved_frontend(back, dict(on.__dict__), "cn ck")
        check("ControlNet's saved config (cfg.__dict__) restores it for evaluation",
              back.amodal_completer_tag == tag)

        saved = {"amodal_completer": on.amodal_completer, "amodal_completer_tag": tag}
        ok = lambda c, s: not _raises(lambda: p.check_resume_frontend(c, s, "ck"))
        swap = p.Config()
        p.enable_amodal_completer(swap, other)
        check("resume: the same completer is fine", ok(on, saved))
        check("resume: an old checkpoint, no completer then or now, is fine", ok(off, {"lr": 1e-4}))
        check("resume: adding a completer is refused", not ok(on, {"lr": 1e-4}))
        check("resume: dropping it is refused", not ok(off, saved))
        check("resume: swapping it is refused", not ok(swap, saved))

        try:
            import pipeline2_controlnet as pcn
        except ImportError as e:
            if os.environ.get("REQUIRE_FRONTEND") == "1":
                check(f"pipeline2_controlnet imports ({e})", False)
            else:
                print(f"  SKIP  ControlNet flag tests: pipeline2_controlnet does not import here ({e})")
            return

        seen = {}

        class FakeTrainer:
            def __init__(self, cfg, *a, **k):
                seen["tag"], seen["key"] = cfg.amodal_completer_tag, cfg.coarse_cache_key()

            def train(self, start_epoch=1):
                seen["trained"] = True

        def run_main(*extra):
            seen.clear()
            real, real_argv = pcn.ControlNetTrainer, sys.argv
            pcn.ControlNetTrainer = FakeTrainer
            sys.argv = ["pipeline2_controlnet.py", "train", "--data_dir", td, *extra]
            try:
                pcn.main()
            finally:
                pcn.ControlNetTrainer, sys.argv = real, real_argv
            return dict(seen)

        s = run_main("--amodal_completer", path)
        check("ControlNet train --amodal_completer: in cfg before the trainer is built",
              s.get("tag") == tag and s.get("key") == on.coarse_cache_key() and s.get("trained"), str(s))
        s = run_main()
        check("ControlNet train without it: front-end off, plain cache key",
              s.get("tag") == "" and s.get("key") == str(off.coarse_cache_version), str(s))

        class Weights(Exception):
            pass

        def to_weights(_m):
            raise Weights()

        ck = Path(td) / "ck.pt"
        torch.save({"config": saved}, ck)
        fake = type("T", (), {})()
        fake.device, fake.controlnet, fake._unwrap_for_checkpoint = "cpu", None, to_weights
        fake.cfg = off
        check("ControlNet load_checkpoint: a different front-end is refused",
              _raises(lambda: pcn.ControlNetTrainer.load_checkpoint(fake, str(ck))))
        fake.cfg = on
        try:
            pcn.ControlNetTrainer.load_checkpoint(fake, str(ck))
            reached = False
        except Weights:
            reached = True
        except SystemExit:
            reached = False
        check("... the same one passes the guard (on to the weights)", reached)


def test_real_people():
    """2026-11-14 (SPRINT 2, idea 3): whole people in a photo's own maps, real
    people behind pasted occluders as examples, and the mix with the simulator."""
    print("\nreal people behind pasted occluders: whole_people, RealPeopleData, _Mixed")
    H = W = 256
    focal = 180.0
    rgb, depth, vis, whole, rgb_w, depth_w = ac.toy_frame(H, W, focal)
    labels = np.full((H, W), 5, np.int32)            # building
    labels[200:, :] = 3                              # road
    inst = np.zeros((H, W), np.int32)
    # the toy's person, whole and standing on the road (no box in front of them)
    ys, xs = np.nonzero(whole)
    labels[whole] = 1
    inst[whole] = 7
    labels[ys.max() + 1:ys.max() + 4, xs.min():xs.max() + 1] = 3
    # a person the box (nearer) cuts: not whole
    hid = np.zeros((H, W), bool)
    hid[90:150, 60:75] = True
    labels[hid] = 1
    inst[hid] = 9
    labels[150:153, 60:75] = 3
    d = depth_w.copy()
    d[hid] = 10.0
    d[120:160, 50:90] = np.where(hid[120:160, 50:90], 10.0, 4.0)   # something nearer beside
    big = np.zeros((H, W), bool)
    big[40:160, 150:170] = True                      # tall enough (>= 4 x MIN_VISIBLE_PX)
    labels[big] = 1
    inst[big] = 11
    labels[160:163, 150:170] = 3
    d[big] = 12.0
    ids = ac.whole_people(rgb_w, d, labels, inst)
    check("whole_people: a standing person with ground underfoot and nothing nearer around "
          "is whole; one with something nearer along the outline is not",
          11 in ids and 9 not in ids, str(ids))
    tmp = Path(tempfile.mkdtemp(prefix="real_people_"))
    try:
        for k in range(10):
            np.savez_compressed(tmp / f"p{k:02d}.npz", format=np.int32(ac.REAL_PREP_FORMAT),
                                rgb=rgb_w, depth=d.astype(np.float16), labels=labels.astype(np.uint8),
                                inst=inst, valid=np.ones((H, W), bool),
                                people=np.asarray([11], np.int32), focal=np.float32(focal))
        tr, va = ac.RealPeopleData(str(tmp), "train"), ac.RealPeopleData(str(tmp), "val")
        check("RealPeopleData: the last fifth of the photos (a contiguous block) is held out", len(tr) == 8 and len(va) == 2 and tr.files[-1].name < va.files[0].name)
        ex = [e for i in range(len(tr)) for e in tr[i]]
        ok = ex and all(e["x"].shape == (5, ac.WIN_RES, ac.WIN_RES) for e in ex)
        # the input sees less of the person than the target holds
        less = all(float((e["x"][3] > 0).sum()) < float((e["mask"][0] > 0.5).sum()) for e in ex)
        check("...each a person behind a pasted occluder: the input sees less of them than the "
              "target holds", bool(ok) and less, f"{len(ex)} examples")
        v1 = [e["x"].sum() for i in range(len(va)) for e in va[i]]
        v2 = [e["x"].sum() for i in range(len(va)) for e in va[i]]
        check("...and the held-out draw is fixed", np.allclose(v1, v2))
        sim = list(range(70))
        mix = ac._Mixed(sim, tr, 0.3)
        only = ac._Mixed(sim, tr, 1.0)
        check("_Mixed: real at 30% of the items; frac 1 = real only",
              mix.n_sim == 70 and mix.n_real == 30 and len(mix) == 100
              and only.n_sim == 0 and len(only) == len(tr))
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("amodal_completer.selftest")
    if ac.selftest() != 0:
        FAILS.append("amodal_completer.selftest")
    test_training_data()
    test_force()
    test_frontend()
    test_grounded_box()
    test_trainer_flag()
    test_real_people()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(0 if not FAILS else 1)
