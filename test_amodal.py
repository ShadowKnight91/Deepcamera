"""
Tests for the amodal supervision (paper-plan option 3): the capture geometry
and file format (amodal_capture.selftest), and the training side in
pipeline2_compositional -- the occlusion cue, the slot<->instance join, the
two loss terms and the targets they are built from.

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


def check(name, ok):
    print(("  PASS  " if ok else "  FAIL  ") + name)
    if not ok:
        FAILS.append(name)


def test_occlusion_cue():
    print("\nocclusion_cue (pose[6])")
    H = W = 96
    depth = np.full((H, W), 30.0, np.float32)
    m = np.zeros((H, W), bool)
    m[30:60, 40:50] = True
    box = (30, 60, 40, 50)
    free = pc.occlusion_cue(m, depth, 20.0, box)
    check("free-standing actor -> 0", free == 0.0)
    d2 = depth.copy(); d2[55:70, 30:60] = 8.0          # something nearer covers the feet
    m2 = m & (d2 > 9.0)
    ys, xs = np.nonzero(m2)
    c2 = pc.occlusion_cue(m2, d2, 20.0, (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
    check("cut by a nearer object -> > 0.15", c2 > 0.15)
    d3 = depth.copy(); d3[55:70, 30:60] = 60.0         # the thing is BEHIND: not an occluder
    c3 = pc.occlusion_cue(m2, d3, 20.0, (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
    check("adjacent but farther -> 0", c3 == 0.0)
    me = np.zeros((H, W), bool); me[0:20, 0:8] = True  # touches two frame edges
    ce = pc.occlusion_cue(me, depth, 20.0, (0, 20, 0, 8))
    check("cut by the frame -> > 0.2", ce > 0.2)
    check("mirror-invariant (flip_aug leaves pose[6] alone)",
          abs(pc.occlusion_cue(m2[:, ::-1].copy(), d2[:, ::-1].copy(), 20.0,
                               (ys.min(), ys.max() + 1, W - xs.max() - 1, W - xs.min())) - c2) < 1e-9)


def test_rank_and_cond():
    print("\nrank_to_front / blank_actor_in_cond")
    rank = np.array([2, 0, 3, 1, 0, 0])        # 4 actors, 2 pad slots
    r = pc.rank_to_front(rank, 4, 2)
    check("moved actor -> 0", r[2] == 0)
    check("those in front of it pushed back one, others unchanged",
          list(r[:4]) == [3, 1, 0, 2])
    check("still a permutation of 0..n-1", sorted(r[:4]) == [0, 1, 2, 3])
    check("pad slots untouched", list(r[4:]) == [0, 0])
    cond = np.random.rand(12, 8, 8).astype(np.float32)
    region = np.zeros((8, 8), bool); region[2:5, 3:6] = True
    c = pc.blank_actor_in_cond(cond, region, 1)
    check("region: rgb 0, hole 1, one-hot person",
          np.all(c[0:3, region] == 0) and np.all(c[3, region] == 1)
          and np.all(c[5, region] == 1) and np.all(c[[4, 6, 7, 8, 9, 10, 11]][:, region] == 0))
    check("outside the region unchanged", np.array_equal(c[:, ~region], cond[:, ~region]))


def _record(tmp: Path, H: int, W: int, members):
    """A sample dir holding an amodal.npz for synthetic members."""
    sd = tmp / "Town01_000007"
    sd.mkdir(parents=True, exist_ok=True)
    recs = []
    for (iid, cls, sbox, tbox, hidden_src) in members:
        m = dict(inst_id=iid, cls=cls, kind=0, obj_key=iid, layer=0, status=ad.STATUS_OK)
        for v, (x0, y0, x1, y1) in (("src", sbox), ("tgt", tbox)):
            h, w = y1 - y0, x1 - x0
            r = ad.empty_view_record()
            r.update(box=(x0, y0, x1, y1),
                     rgb=np.full((h, w, 3), 200, np.uint8), mask=np.ones((h, w), bool),
                     depth=np.full((h, w), 10.0), amodal_px=h * w,
                     visible_px=int(h * w * (1 - hidden_src)), contain=1.0,
                     agree_psnr=35.0, residual=0.0)
            m[v] = r
        recs.append(m)
    ad.save_amodal(sd / ad.AMODAL_FILE, recs, {"t": 1})
    return sd


def _toy_inputs(td: Path, A: int):
    """One 64 x 64 sample for the target builders. Actor 11: person, top half
    visible in the source (bottom hidden); actor 12: vehicle, fully visible.
    Both are in the target view, whose RGB is 0 (127 as uint8)."""
    H = W = 64
    _record(td, H, W, [(11, 0, (10, 10, 20, 40), (12, 10, 22, 40), 0.5),
                       (12, 1, (35, 30, 55, 45), (33, 30, 53, 45), 0.0)])
    src_inst = np.zeros((H, W), np.int64); src_seg = np.zeros((H, W), np.int64)
    src_inst[10:25, 10:20] = 11; src_seg[10:25, 10:20] = 1    # top half only
    src_inst[30:45, 35:55] = 12; src_seg[30:45, 35:55] = 2
    tgt_inst = np.zeros((H, W), np.int64); tgt_inst[10:22, 12:22] = 11
    batch = dict(sample_name=["Town01_000007"],
                 src_instance=torch.as_tensor(src_inst)[None, None],
                 src_seg=torch.as_tensor(src_seg)[None, None],
                 tgt_rgb=torch.zeros(1, 3, H, W),
                 tgt_instance=torch.as_tensor(tgt_inst)[None, None])
    assets = dict(crops=torch.rand(1, A, 3, pc.CROP_RES, pc.CROP_RES) * 2 - 1,
                  class_id=torch.tensor([[0, 1, 2, 2]]),
                  pose=torch.rand(1, A, pc.POSE_DIM),
                  tgt_uv=torch.rand(1, A, 2), tgt_iz=torch.rand(1, A, 1),
                  rank=torch.tensor([[1, 0, 0, 0]]),
                  inst_id=torch.tensor([[11, 12, -1, -1]]),
                  n_actors=torch.tensor([2]))
    cond = torch.rand(1, 12, H, W)
    return batch, assets, cond


def _check_tgt_loss(label, slc, assets, tg, C):
    """amod_tgt on the targets `tg`: finite and differentiable, the ranks in
    `tg` reach the composer, and the gradient stays inside the actor's
    (dilated) region."""
    H, W = tg["amodal"][0].shape
    seen = {}

    class _VAE:
        config = types.SimpleNamespace(scaling_factor=1.0)

        def encode(self, x):
            lat = torch.nn.functional.avg_pool2d(x, 8).repeat(1, 2, 1, 1)[:, :4]
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda: lat))

    def _compose(cond_, d_, sub):
        seen["rank"] = sub["rank"].clone()
        return torch.zeros(1, 3, C)

    eps = torch.randn(1, 4, H // 8, W // 8)
    amask = torch.nn.functional.max_pool2d(torch.nn.functional.interpolate(
        torch.as_tensor(tg["amodal"][0])[None, None].float(), size=(H // 8, W // 8),
        mode="area"), 3, 1, 1) > 0.05
    pred_param = torch.zeros(1, 4, H // 8, W // 8, requires_grad=True)

    def _pred(lat, ehs, cond_img=None, **kw):
        mp = eps * (~amask).float() + pred_param    # exact OUTSIDE the mask, wrong inside
        return mp, None, eps, torch.tensor([500]), torch.tensor([0.5]).view(1, 1, 1, 1)

    fake3 = types.SimpleNamespace(device=torch.device("cpu"), slc=slc, vae=_VAE(),
                                  weight_dtype=torch.float32, _compose=_compose, _pred=_pred)
    lt = pc.CompositionalTrainer._amodal_tgt_loss(fake3, torch.zeros(1, 7), assets, tg)
    check(f"{label}: finite, differentiable", torch.isfinite(lt) and lt.requires_grad)
    check(f"{label}: the target's depth ranks reach the composer",
          torch.equal(seen["rank"][0], torch.as_tensor(tg["rank"][0])))
    lt.backward()
    g = pred_param.grad[0].abs().sum(0)
    check(f"{label}: gradient only inside the actor's (dilated) region",
          g[~amask[0, 0]].sum() == 0 and g[amask[0, 0]].sum() > 0)


def test_targets_and_losses():
    print("\n_amodal_targets / amod_enc / amod_tgt")
    torch.manual_seed(0); np.random.seed(0)
    A, C, ntok = 4, 32, 3
    slc = pc.SLConfig(max_actors=A, n_tok_actor=ntok, amodal_on=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        batch, assets, cond = _toy_inputs(td, A)
        fake = types.SimpleNamespace(slc=slc, amodal_gate=ad.AmodalGate(), amodal_dir=td)
        enc, tg, n_rec = pc.CompositionalTrainer._amodal_targets(fake, batch, cond, assets)
        check("record read", n_rec == 1)
        check("both actors get an encoder target", sorted(enc["a"]) == [0, 1])
        k11 = enc["a"].index(0)
        check("encoder target: hidden part = bottom half of the person",
              enc["hidden"][k11][0, :20].mean() < 0.05 and enc["hidden"][k11][0, 40:].mean() > 0.9)
        check("encoder target: geom = visible box inside the amodal box + log aspect",
              enc["geom"][k11].shape == (5,)
              and np.allclose(enc["geom"][k11][:4], [0.0, 0.0, 1.0, 0.5], atol=0.04)
              and abs(enc["geom"][k11][4] - np.log(10 / 30)) < 1e-4)
        check("target-view decoding targets for both actors (enc['tv'])",
              sorted(enc["tv"]["a"]) == [0, 1]
              and np.allclose(enc["tv"]["geom"][0][:4], [0, 0, 1, 1]))
        check("one target-view actor chosen", tg["b"] == [0])
        chosen_person = tg["amodal"][0][10:40, 12:22].all()
        k = 0 if chosen_person else 1
        check("its depth rank is moved to the front", tg["rank"][0][k] == 0)
        check("its region is a hole in the conditioning",
              np.all(tg["cond"][0][3][tg["amodal"][0]] == 1.0))
        check("composite = target with the amodal pixels pasted",
              np.all(tg["img"][0][tg["amodal"][0]] == 200)
              and np.all(tg["img"][0][~tg["amodal"][0]] == 127))     # tgt_rgb 0 in [-1,1]
        if chosen_person:
            check("target 'hidden' = amodal minus visible in the real target",
                  tg["hidden"][0][22:40, 12:22].all() and not tg["hidden"][0][10:22, 12:22].any())

        # ── amod_enc: gradient reaches the ASSET ENCODER through the head ──
        composer = types.SimpleNamespace(asset_encoder=pc.AmodalAssetEncoder(C, ntok))
        head = pc.AmodalDecoder(C, ntok)
        fake2 = types.SimpleNamespace(
            device=torch.device("cpu"), slc=slc, amodal_head=head, cfg=pc.Config(),
            _unwrap=lambda m: composer,
            accelerator=types.SimpleNamespace(autocast=contextlib.nullcontext),
            composer=composer)
        loss = pc.CompositionalTrainer._amodal_enc_loss(fake2, assets, enc)
        loss.backward()
        g_enc = sum(p.grad.abs().sum().item() for p in composer.asset_encoder.parameters()
                    if p.grad is not None)
        check("amod_enc: finite scalar", loss.dim() == 0 and torch.isfinite(loss))
        check("amod_enc: gradient reaches AmodalAssetEncoder", g_enc > 0)
        # a few steps on two fixed targets must drive it down (the head can learn)
        opt = torch.optim.Adam(list(head.parameters())
                               + list(composer.asset_encoder.parameters()), lr=3e-3)
        first = None
        for _ in range(60):
            opt.zero_grad()
            l = pc.CompositionalTrainer._amodal_enc_loss(fake2, assets, enc)
            first = first if first is not None else float(l)
            l.backward(); opt.step()
        check(f"amod_enc: fits two targets ({first:.3f} -> {float(l):.3f})", float(l) < 0.6 * first)
        # the view-consistent part: same code, target view, under the camera move
        delta = torch.as_tensor(pc.CameraMove(yaw_right_deg=30.0).encode(pc.Config()))[None]
        l_src = float(pc.CompositionalTrainer._amodal_enc_loss(fake2, assets, enc))
        for p_ in head.parameters():
            p_.grad = None
        l_both = pc.CompositionalTrainer._amodal_enc_loss(fake2, assets, enc, delta)
        l_both.backward()
        check("amod_enc view part: adds a target-view term when given the move",
              float(l_both) > l_src and head.view[0].weight.grad.abs().sum() > 0)
        slc0 = pc.SLConfig(max_actors=A, n_tok_actor=ntok, amodal_on=True, amodal_view_weight=0.0)
        fake2.slc = slc0
        check("amodal_view_weight=0 -> source view only",
              abs(float(pc.CompositionalTrainer._amodal_enc_loss(fake2, assets, enc, delta)) - l_src) < 1e-6)
        fake2.slc = slc

        # ── amod_tgt: masked to the actor, the moved rank passed through ──
        _check_tgt_loss("amod_tgt", slc, assets, tg, C)


def test_plain_control():
    print("\nextra-data control (amodal_plain): same stream and pixels, no hidden parts")
    A, C, ntok = 4, 32, 3
    arm = pc.SLConfig(max_actors=A, n_tok_actor=ntok, amodal_on=True)
    ctl = pc.SLConfig(max_actors=A, n_tok_actor=ntok, amodal_on=True, amodal_plain=True)
    check("off by default", pc.SLConfig().amodal_plain is False)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        torch.manual_seed(0)
        batch, assets, cond = _toy_inputs(td, A)
        out = {}
        for name, slc in (("arm", arm), ("ctl", ctl)):
            np.random.seed(3)                  # the same actor draw for both
            fake = types.SimpleNamespace(slc=slc, amodal_gate=ad.AmodalGate(), amodal_dir=td)
            out[name] = pc.CompositionalTrainer._amodal_targets(fake, batch, cond, assets)
        (enc_a, tg_a, _), (enc_c, tg_c, n_c) = out["arm"], out["ctl"]
        check("record read", n_c == 1)
        check("no amod_enc targets in either view (the arm has them)",
              not enc_c["b"] and not enc_c["tv"]["b"] and bool(enc_a["b"]))
        check("same sample, same actor region, same hidden weights as the arm",
              tg_c["b"] == tg_a["b"] == [0]
              and np.array_equal(tg_c["amodal"][0], tg_a["amodal"][0])
              and np.array_equal(tg_c["hidden"][0], tg_a["hidden"][0]))
        check("target = the REAL target view, nothing pasted (the arm pastes)",
              np.all(tg_c["img"][0] == 127) and np.any(tg_a["img"][0] == 200))
        check("conditioning untouched, no blanked hole (the arm blanks)",
              np.array_equal(tg_c["cond"][0], cond[0].numpy())
              and not np.array_equal(tg_a["cond"][0], cond[0].numpy()))
        check("depth ranks untouched",
              np.array_equal(tg_c["rank"][0], assets["rank"][0].numpy()))
        fake2 = types.SimpleNamespace(
            device=torch.device("cpu"), slc=ctl, amodal_head=None, cfg=pc.Config(),
            _unwrap=lambda m: m, composer=None,
            accelerator=types.SimpleNamespace(autocast=contextlib.nullcontext))
        check("amod_enc: no loss and no decoder needed",
              pc.CompositionalTrainer._amodal_enc_loss(fake2, assets, enc_c,
                                                       torch.zeros(1, 7)) is None)
        _check_tgt_loss("plain amod_tgt", ctl, assets, tg_c, C)


def test_extract_assets_join():
    print("\nextract_actor_assets: inst_id join + cue switch")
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
    on = pc.extract_actor_assets(img, seg, inst, depth, move, cfg, renderer,
                                 pc.SLConfig(amodal_cue=True))
    check("inst_id joins slots to instance ids (nearest first), -1 pads",
          list(off["inst_id"][:3]) == [77, 88, -1])
    check("cue off: pose[6] stays 0 (every earlier model)", np.all(off["pose"][:, 6] == 0))
    check("cue on: occluded person > free vehicle",
          on["pose"][0, 6] > 0.1 and on["pose"][1, 6] < on["pose"][0, 6])
    check("cue on: nothing else in the assets changes",
          all(np.array_equal(off[k], on[k]) for k in ("crops", "tgt_uv", "rank", "inst_id"))
          and np.array_equal(np.delete(off["pose"], 6, 1), np.delete(on["pose"], 6, 1)))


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


def test_context_crop():
    print("\ncontext_crop / amodal_crop (occlusion-aware encoder input)")
    H = W = 120
    rgb = np.full((H, W, 3), 100, np.uint8)
    depth = np.full((H, W), 40.0, np.float32)
    mask = np.zeros((H, W), bool)
    mask[20:60, 50:66] = True                                       # person, top part only
    depth[60:90, 30:90] = 8.0                                       # a car in front of the legs
    c = pc.context_crop(rgb, mask, depth, 15.0, (20, 60, 50, 66), 1.4, res=32)
    check("5 channels, in [-1, 1]", c.shape == (5, 32, 32) and c.min() >= -1.0 and c.max() <= 1.0)
    check("visible-mask channel covers the middle", c[3, 14:18, 14:18].min() > 0.9)
    check("occluder channel sees the car JUST BELOW the visible box",
          c[4, -3:, 12:20].mean() > 0.5 and c[4, :3, 12:20].mean() < -0.9)
    ce = pc.context_crop(rgb, mask, depth, 15.0, (0, 30, 0, 10), 1.4, res=32)
    check("outside the frame counts as occluded", ce[4, 0, 0] > 0.9 and abs(ce[0, 0, 0]) < 1e-6)
    big = np.zeros((H, W), bool)
    big[10:110, 20:100] = True                                      # window LARGER than res
    cb = pc.context_crop(rgb, big, depth, 15.0, (10, 110, 20, 100), 1.4, res=32)
    check("downsizing works too (cv2 area resize takes <= 4 channels)", cb.shape == (5, 32, 32))
    cfg = pc.Config()
    Hc, Wc = cfg.image_h, cfg.image_w
    img = np.zeros((Hc, Wc, 3), np.uint8)
    seg = np.zeros((Hc, Wc), np.int32)
    inst = np.zeros((Hc, Wc), np.int32)
    dep = np.full((Hc, Wc), 40.0, np.float32)
    seg[200:300, 100:130] = 1
    inst[200:300, 100:130] = 77
    dep[200:300, 100:130] = 12.0
    slc5 = pc.SLConfig(amodal_crop=True)
    a = pc.extract_actor_assets(img, seg, inst, dep, pc.CameraMove(), cfg,
                                pc.CoarseRenderer(cfg), slc5)
    check("extract_actor_assets: (A, 5, R, R) crops under amodal_crop",
          a["crops"].shape == (slc5.max_actors, 5, pc.CROP_RES, pc.CROP_RES))
    comp = pc.SceneComposer(32, pc.SLConfig(amodal_crop=True, max_actors=slc5.max_actors))
    B = 2
    rep_ = lambda x: torch.as_tensor(x)[None].repeat(B, *([1] * np.ndim(x)))
    seq = comp(torch.rand(B, 12, 64, 64), torch.zeros(B, pc.DELTA_DIM), rep_(a["crops"]),
               rep_(a["class_id"]), rep_(a["pose"]), rep_(a["tgt_uv"]), rep_(a["tgt_iz"]),
               rep_(a["rank"]), torch.tensor([1, 1]))
    check("SceneComposer runs on 5-channel crops", tuple(seq.shape) == (B, comp.seq_len, 32))
    check("plain config keeps 3 channels (every earlier checkpoint)",
          pc.crop_channels(pc.SLConfig()) == 3
          and pc.SceneComposer(32, pc.SLConfig()).asset_encoder.cnn[0][0].in_channels == 3)


def test_probe_width():
    """probe_amodal rebuilds the composer at the checkpoint's width. Job
    66418747 rebuilt a grounded (2x2 token grid) composer 4x too narrow."""
    print("\nprobe_amodal: composer width from a checkpoint, both token layouts")
    for name, slc in (("plain tokens", pc.SLConfig(n_tok_actor=3, max_actors=3)),
                      ("2x2 token grid", pc.SLConfig(n_tok_actor=4, actor_tok_grid=2,
                                                     max_actors=3))):
        sd = pc.SceneComposer(64, slc).state_dict()
        check(f"{name}: width 64 recovered", pc.composer_width(sd, slc) == 64)
        rebuilt = pc.SceneComposer(pc.composer_width(sd, slc), slc)
        check(f"{name}: the rebuilt composer loads the checkpoint strictly",
              not rebuilt.load_state_dict(sd, strict=True).missing_keys)
        no_type = {k: v for k, v in sd.items() if k != "type_embed.weight"}
        check(f"{name}: and without type_embed (the head-based fallback)",
              pc.composer_width(no_type, slc) == 64)


def test_probe_machinery():
    print("\nprobe_amodal machinery (EMA extraction, fit + score on synthetic codes)")
    slc = pc.SLConfig(n_tok_actor=2, max_actors=3)
    comp = pc.SceneComposer(32, slc)
    torch.manual_seed(1)
    cn = [torch.randn(5, 7), torch.randn(3)]                       # stand-in ControlNet params
    cp = [p_.detach().clone() + 1.0 for p_ in comp.parameters()]   # "EMA" composer = raw + 1
    unc = [p_.detach().clone() for p_ in pc.UncertaintyHead().parameters()]
    ck = {"ema": {"shadow": cn + cp + unc + [torch.randn(4, 4)]}}
    before = [p_.detach().clone() for p_ in comp.parameters()]
    st = pc._ema_into_composer(ck, comp)
    check(f"EMA composer block located ({st})",
          st.startswith("applied") and all(torch.allclose(p_, b_ + 1.0)
                                           for p_, b_ in zip(comp.parameters(), before)))
    st2 = pc._ema_into_composer({"ema": {"shadow": cn + unc}}, comp)
    check("refuses when the block is not there", st2.startswith("not located"))

    # synthetic actors: top half visible (grey), bottom half hidden (a random
    # colour). The "model" code carries the hidden colour, the control is empty.
    R, N = pc.CROP_RES, 240
    g = np.random.default_rng(0)
    col = g.integers(0, 255, size=(N, 3))
    s_rgb = np.full((N, 3, R, R), 128, np.uint8)
    s_rgb[:, :, R // 2:, :] = col[:, :, None, None]
    s_mask = np.ones((N, R, R), bool)
    s_hid = np.zeros((N, R, R), bool)
    s_hid[:, R // 2:, :] = True
    d = dict(cls=np.zeros(N, np.int64), pose=np.zeros((N, pc.POSE_DIM), np.float32),
             delta=np.zeros((N, pc.DELTA_DIM), np.float32), s_rgb=s_rgb, s_mask=s_mask,
             s_hid=s_hid, s_geom=np.tile(np.array([0, 0, 1, 0.5, 0], np.float32), (N, 1)),
             t_ok=np.zeros(N, bool), t_rgb=np.zeros_like(s_rgb), t_mask=np.zeros_like(s_mask),
             t_geom=np.zeros((N, 5), np.float32))
    tok_model = torch.zeros(N, 2, 32)
    tok_model[:, 0, :3] = torch.as_tensor(col / 127.5 - 1.0).float()
    tok_zero = torch.zeros(N, 2, 32)
    tr = {k: v[:160] for k, v in d.items()}
    va = {k: v[160:] for k, v in d.items()}
    ident = torch.as_tensor(pc.CameraMove().encode(pc.Config())).float()[None]
    res = {}
    for name, tok in (("model", tok_model), ("zero_code", tok_zero)):
        dec = pc._fit_probe(tr, tok[:160], 32, 2, slc, ident, steps=300, batch_size=64,
                            lr=3e-3, device=torch.device("cpu"), seed=0)
        res[name] = pc._score_probe(dec, va, tok[160:], ident, torch.device("cpu"))
    print(f"        hidden L1: code {res['model']['hidden_l1']} vs no code {res['zero_code']['hidden_l1']}")
    check("a code that carries the hidden colour reads out far better than no code",
          res["model"]["hidden_l1"] < 0.5 * res["zero_code"]["hidden_l1"])
    check("visible part is easy for both (it is constant grey)",
          res["model"]["visible_l1"] < 20 and res["zero_code"]["visible_l1"] < 20)

if __name__ == "__main__":
    print("amodal_capture.selftest (geometry + format)")
    if amodal_capture.selftest() != 0:
        FAILS.append("amodal_capture.selftest")
    test_occlusion_cue()
    test_rank_and_cond()
    test_extract_assets_join()
    test_targets_and_losses()
    test_plain_control()
    test_classify_pixels()
    test_context_crop()
    test_probe_width()
    test_probe_machinery()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(0 if not FAILS else 1)
