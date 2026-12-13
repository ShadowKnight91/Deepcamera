"""
Tests for the amodal ground truth and the actor tokens that use the completer:
the capture geometry and file format (amodal_capture.selftest), the
slot<->instance join of extract_actor_assets, the whole-actor crop
(SLConfig.actor_crop = "whole") and eval_amodal's pixel classes.

(The token-route amodal supervision these tests used to cover -- the amodal
decoder, its two loss terms, the probe -- was removed on 2026-11-14.)

CPU only, no CARLA server, no data, no SD weights. diffusers / accelerate /
peft are stubbed the way run_provenance_selftest.py stubs them, so this runs
on a laptop and in the sbatch sanity block.

    python test_amodal.py          exit 0 = all pass
"""
import contextlib
import importlib
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _stub(name, attrs=()):
    mod = types.ModuleType(name)
    for a in attrs:
        setattr(mod, a, type(a, (), {"__init__": lambda self, *a, **k: None}))
    sys.modules[name] = mod
    return mod


for pkg, attrs in (("diffusers", ("AutoencoderKL", "UNet2DConditionModel", "ControlNetModel",
                                  "DDPMScheduler", "UniPCMultistepScheduler")),
                   ("accelerate", ("Accelerator",)),
                   ("peft", ("LoraConfig",))):
    try:
        importlib.import_module(pkg)
    except ImportError:
        _stub(pkg, attrs)
        if pkg == "peft":
            pu = _stub("peft.utils")
            pu.get_peft_model_state_dict = lambda *a, **k: {}
            pu.set_peft_model_state_dict = lambda *a, **k: None
            sys.modules["peft"].utils = pu

import numpy as np
import torch

import amodal_capture
import amodal_data as ad
import pipeline2_compositional as pc

FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def test_extract_assets_join():
    print("\nextract_actor_assets: inst_id join")
    cfg = pc.Config()
    H, W = cfg.image_h, cfg.image_w
    img = np.zeros((H, W, 3), np.uint8)
    seg = np.zeros((H, W), np.int32); inst = np.zeros((H, W), np.int32)
    depth = np.full((H, W), 40.0, np.float32)
    seg[200:300, 100:130] = 1; inst[200:300, 100:130] = 77; depth[200:300, 100:130] = 12.0
    seg[220:300, 300:360] = 2; inst[220:300, 300:360] = 88; depth[220:300, 300:360] = 15.0
    depth[280:320, 90:140] = 6.0; seg[280:320, 90:140] = 5   # a wall in front of 77's feet
    seg[280:300, 100:130] = 5; inst[280:300, 100:130] = 0
    renderer = pc.CoarseRenderer(cfg)
    move = pc.CameraMove(yaw_right_deg=10.0)
    off = pc.extract_actor_assets(img, seg, inst, depth, move, cfg, renderer, pc.SLConfig())
    check("inst_id joins slots to instance ids (nearest first), -1 pads",
          list(off["inst_id"][:3]) == [77, 88, -1])
    check("box crops: 3 channels, pose[6] stays 0 (every model before 2026-11-14)",
          off["crops"].shape[1] == 3 and np.all(off["pose"][:, 6] == 0))


class _FakeCompleter:
    """Stands in for AmodalCompleter: every person gets 20 rows of legs below
    the visible part, painted (10, 200, 30)."""

    def complete(self, rgb, depth, people, focal):
        out = []
        for vis, _zc in people:
            ys, xs = np.nonzero(vis)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            h, w = y1 - y0 + 20, x1 - x0
            tex = np.zeros((h, w, 3), np.uint8)
            tex[:y1 - y0] = rgb[y0:y1, x0:x1]
            tex[y1 - y0:] = (10, 200, 30)
            alpha = np.ones((h, w), np.uint8)
            alpha[:y1 - y0] = vis[y0:y1, x0:x1]
            hidden = np.zeros((h, w), bool)
            hidden[y1 - y0:] = True
            out.append({"box": (x0, y0, x1, y1 + 20), "texture": tex, "alpha": alpha,
                        "hidden": hidden})
        return out


def test_whole_crop():
    print("\nactor_crop = 'whole': the actor alone, completed, lined up with its target box")
    import amodal_completer
    cfg = pc.Config()
    H, W = cfg.image_h, cfg.image_w
    img = np.full((H, W, 3), 90, np.uint8)
    seg = np.zeros((H, W), np.int32); inst = np.zeros((H, W), np.int32)
    depth = np.full((H, W), 40.0, np.float32)
    seg[200:280, 100:130] = 1; inst[200:280, 100:130] = 77; depth[200:280, 100:130] = 12.0
    img[200:280, 100:130] = (200, 40, 40)
    seg[220:300, 300:360] = 2; inst[220:300, 300:360] = 88; depth[220:300, 300:360] = 15.0
    img[220:300, 300:360] = (40, 40, 220)
    seg[240:260, 330:360] = 5; inst[240:260, 330:360] = 0     # something else inside the car's box
    renderer = pc.CoarseRenderer(cfg)
    move = pc.CameraMove(yaw_right_deg=10.0)
    args = (img, seg, inst, depth, move, cfg, renderer)
    check("crop_channels: 3 for 'box', 4 for 'whole'",
          pc.crop_channels(pc.SLConfig()) == 3
          and pc.crop_channels(pc.SLConfig(actor_crop="whole")) == 4)
    c = pc.whole_crop(np.full((10, 6, 3), 255, np.uint8), np.array([[1] * 3 + [0] * 3] * 10))
    check("whole_crop: RGB in [-1, 1] with the outside at 0, the mask as the 4th channel",
          c.shape == (4, pc.CROP_RES, pc.CROP_RES) and c.dtype == np.float32
          and np.allclose(c[:3, :, 5], 1.0) and np.allclose(c[:3, :, -5], 0.0)
          and np.allclose(c[3, :, 5], 1.0) and np.allclose(c[3, :, -5], 0.0))

    # no completer: the visible box, everything that is not the actor masked out
    plain = pc.extract_actor_assets(*args, pc.SLConfig(actor_crop="whole"))
    car = plain["crops"][1]
    check("without a completer: masked crops, nothing completed, pose[6] = 0",
          plain["crops"].shape[1] == 4 and np.all(plain["pose"][:, 6] == 0)
          and float(car[3].min()) == 0.0 and float(car[3].max()) == 1.0
          and float(np.abs(car[:3][:, car[3] == 0]).max()) == 0.0)
    box = pc.extract_actor_assets(*args, pc.SLConfig())
    check("tgt_box, tgt_uv, rank and ids are the 'box' mode's",
          all(np.array_equal(plain[k], box[k]) for k in ("tgt_box", "tgt_uv", "rank", "inst_id")))

    # with a completer: the person's crop is the WHOLE body
    cfg2 = pc.Config()
    cfg2.amodal_completer, cfg2.amodal_completer_tag = "fake.pt", "x"
    keep = amodal_completer.get_completer
    amodal_completer.get_completer = lambda path, tag=None: _FakeCompleter()
    try:
        whole = pc.extract_actor_assets(img, seg, inst, depth, move, cfg2, renderer,
                                        pc.SLConfig(actor_crop="whole"))
        boxc = pc.extract_actor_assets(img, seg, inst, depth, move, cfg2, renderer, pc.SLConfig())
    finally:
        amodal_completer.get_completer = keep
    person = whole["crops"][0]
    top, bottom = person[:3, 10, 32], person[:3, -4, 32]
    check("the completed person: photo colours on top, the completion's below, all inside the mask",
          np.allclose(top, np.array([200, 40, 40]) / 127.5 - 1, atol=0.02)
          and np.allclose(bottom, np.array([10, 200, 30]) / 127.5 - 1, atol=0.02)
          and float(person[3].min()) == 1.0, f"{top} {bottom}")
    check("pose[6] = the share of the body that was completed (20 of 100 rows)",
          abs(float(whole["pose"][0, 6]) - 0.2) < 1e-6 and float(whole["pose"][1, 6]) == 0.0,
          str(whole["pose"][:2, 6]))
    check("its tokens are grounded on the same whole-body box in both modes",
          np.array_equal(whole["tgt_box"], boxc["tgt_box"])
          and float(whole["tgt_box"][0, 3] - whole["tgt_box"][0, 1])
          > float(plain["tgt_box"][0, 3] - plain["tgt_box"][0, 1]))
    slc = pc.SLConfig(actor_crop="whole", grounded_tokens=True, actor_tok_grid=4, n_tok_actor=16,
                      max_actors=4)
    comp_ = pc.SceneComposer(32, slc).eval()
    a4 = pc.extract_actor_assets(img, seg, inst, depth, move, cfg, renderer, slc)
    t = pc.pack_assets(a4)
    with torch.no_grad():
        seq = comp_(torch.zeros(1, 12, 64, 64), torch.zeros(1, pc.DELTA_DIM), t["crops"],
                    t["class_id"], t["pose"], t["tgt_uv"], t["tgt_iz"], t["rank"], t["n_actors"])
    check("the composer takes 4-channel crops and a 4 x 4 token grid (16 tokens per actor)",
          comp_.asset_encoder.cnn[0][0].in_channels == 4
          and tuple(seq.shape) == (1, slc.n_tok_bg + slc.n_tok_delta + 4 * 16, 32)
          and bool(torch.isfinite(seq).all()))
    saved = sys.argv
    seen = {}

    class _Built(Exception):
        pass

    class _Trainer:
        def __init__(self, cfg_, slc_, *a, **k):
            seen["slc"] = slc_
            raise _Built()
    trainer = pc.CompositionalTrainer
    try:
        with tempfile.TemporaryDirectory() as td:
            sys.argv = ["x", "train", "--data_dir", td, "--output_dir", os.path.join(td, "o"),
                        "--actor_crop", "whole", "--grounded_tokens", "--actor_tok_grid", "4"]
            pc.CompositionalTrainer = _Trainer
            try:
                pc.main()
            except _Built:
                pass
    finally:
        sys.argv, pc.CompositionalTrainer = saved, trainer
    s = seen.get("slc")
    check("CLI: --actor_crop whole --actor_tok_grid 4 reach SLConfig (n_tok_actor 16)",
          s is not None and s.actor_crop == "whole" and s.actor_tok_grid == 4
          and s.n_tok_actor == 16)
    check("a resume may not change actor_crop",
          "actor_crop" in __import__("inspect").getsource(pc.CompositionalTrainer.load_checkpoint))


def test_classify_pixels():
    print("\nclassify_actor_pixels (pipeline2_provenance.eval_amodal)")
    import pipeline2_provenance as prov
    from amodal_capture import Camera, OBB, obb_from_parts, ue_matrix
    W = H = 128
    f = (W / 2.0) / np.tan(np.radians(35.0))

    def render(cam, objs):
        vv, uu = np.mgrid[0:H, 0:W]
        us, vs = uu.ravel().astype(float), vv.ravel().astype(float)
        depth = np.full(H * W, 200.0); inst = np.zeros(H * W, np.int64)
        d = cam.ray_dirs(us, vs)
        for obb, iid in objs:
            t = obb.ray_entry(cam.origin, d)
            closer = t < depth
            depth[closer] = t[closer]; inst[closer] = iid
        return inst.reshape(H, W), depth.reshape(H, W)

    actor = obb_from_parts(ue_matrix(20, 0, 1.0, 0, 0, 0), (0, 0, 0), (0, 0, 0), (0.4, 0.4, 1.0))
    # a low wall between the source camera and the actor's lower half
    wall = obb_from_parts(ue_matrix(12, 0, 0.45, 0, 0, 0), (0, 0, 0), (0, 0, 0), (0.1, 1.5, 0.45))
    cam_s = Camera(ue_matrix(0, 0, 1.0, 0, 0, 0), f, W / 2, H / 2, W, H)
    # target: moved sideways and up and turned back toward the actor -> it
    # sees over the wall AND the actor's left face
    cam_t = Camera(ue_matrix(4, -9, 3.0, -6, 28, 0), f, W / 2, H / 2, W, H)
    s_inst, s_depth = render(cam_s, [(actor, 7), (wall, 9)])
    t_inst, t_depth = render(cam_t, [(actor, 7)])
    a_inst, a_depth = render(cam_s, [(actor, 7)])          # the amodal re-render
    m = a_inst == 7
    ys, xs = np.nonzero(m)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    crop = (box, None, m[box[1]:box[3], box[0]:box[2]], a_depth[box[1]:box[3], box[0]:box[2]])
    lab = prov.classify_actor_pixels(7, t_inst, t_depth, s_inst, s_depth, crop, cam_s, cam_t)
    n = {k: int((lab == k).sum()) for k in (1, 2, 3)}
    print(f"        observed {n[1]}  occluded {n[2]}  unseen {n[3]} px")
    check("labels cover exactly the actor's target pixels", ((lab > 0) == (t_inst == 7)).all())
    check("all three kinds present", min(n.values()) > 10)
    # occluded pixels are the LOWER part (behind the wall), observed the upper
    yo, yb = np.nonzero(lab == 1)[0], np.nonzero(lab == 2)[0]
    check("occluded = below the observed part (behind the low wall)", yb.mean() > yo.mean())
    lab0 = prov.classify_actor_pixels(7, t_inst, t_depth, s_inst, s_depth, None, cam_s, cam_t)
    check("without amodal data nothing can be called occluded",
          (lab0 == 2).sum() == 0 and (lab0 == 3).sum() == n[2] + n[3])


if __name__ == "__main__":
    print("amodal_capture.selftest (geometry + format)")
    if amodal_capture.selftest() != 0:
        FAILS.append("amodal_capture.selftest")
    test_extract_assets_join()
    test_whole_crop()
    test_classify_pixels()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(0 if not FAILS else 1)
