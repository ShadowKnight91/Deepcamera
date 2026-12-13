"""
Tests for the 2026-10-15 additions to the compositional backend:

  * the ControlNet-PARITY switches (SLConfig.cfg_null_image / w_recon /
    anchor_weight_norm, lr_schedule "cn") against pipeline2_controlnet's rules;
  * the per-term GRADIENT PROBE in train_epoch (each term's own gradient norm,
    the pre-clip total, how often the clip engaged);
  * GROUNDED ACTOR TOKENS: tgt_box from extract_actor_assets and the flip,
    ActorRegion's masks, GroundedAttnProcessor against diffusers' own
    AttnProcessor2_0, masking reaching every attention layer of a tiny REAL
    UNet + ControlNet, the composer's actor isolation, the token grid;
  * denoise_eps / _run_sample (the compositional side of eps_by_t) and
    pipeline2_provenance._eps_predictor's ControlNet branch.

The network tests need the real diffusers (Sol; locally the Python 3.13
install). Without it diffusers/accelerate/peft are stubbed, as in
test_backends_smoke, and those tests are SKIPPED (printed). trimesh is stubbed
when absent: nothing here builds a mesh. CPU, tiny models, under a minute.

Usage:  python test_parity_grounding.py     exit 0 = all pass, 1 = a failure
"""
import copy
import importlib
import importlib.util
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

STUBBED = []


def _stub(name, attrs=()):
    mod = types.ModuleType(name)
    for a in attrs:
        setattr(mod, a, type(a, (), {"__init__": lambda self, *a, **k: None}))
    sys.modules[name] = mod
    STUBBED.append(name)
    return mod


def _any_attr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return type(name, (), {})


try:
    importlib.import_module("trimesh")
except ImportError:
    for n in ("trimesh", "trimesh.creation", "trimesh.transformations"):
        m = types.ModuleType(n)
        m.__getattr__ = _any_attr
        sys.modules[n] = m
    sys.modules["trimesh"].creation = sys.modules["trimesh.creation"]
    sys.modules["trimesh"].transformations = sys.modules["trimesh.transformations"]
    STUBBED.append("trimesh")

for pkg, attrs in (("diffusers", ("AutoencoderKL", "UNet2DConditionModel", "ControlNetModel",
                                  "DDPMScheduler", "UniPCMultistepScheduler")),
                   ("accelerate", ("Accelerator",)),
                   ("peft", ("LoraConfig",))):
    try:
        importlib.import_module(pkg)
    except ImportError:
        _stub(pkg, attrs)
if "peft" in STUBBED:
    pu = _stub("peft.utils")
    pu.get_peft_model_state_dict = lambda *a, **k: {}
    pu.set_peft_model_state_dict = lambda *a, **k: None
    sys.modules["peft"].utils = pu

import torch                                  # noqa: E402
import torch.nn as nn                         # noqa: E402
import pipeline2_carla_v2 as p                # noqa: E402
import pipeline2_controlnet as cn             # noqa: E402
import pipeline2_compositional as comp        # noqa: E402
from test_geometry import synthetic_street    # noqa: E402

REAL = "diffusers" not in STUBBED
FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def skip(name):
    print(f"  SKIP  {name}  [needs the real diffusers]")


cfg = p.Config()
cfg.device = "cpu"
H, W = cfg.image_h, cfg.image_w
C = 32                                   # tiny cross-attention width


# ─────────────────────────────────────────────────────────────────────────────
def test_actor_region():
    print("\nActorRegion masks")
    boxes = torch.tensor([[[0.0, 0.0, 0.25, 0.25],        # 2x2 cells at 8x8, 1 at 4x4
                           [0.51, 0.51, 0.52, 0.52],      # inside one cell everywhere
                           [0.0, 0.0, 1.0, 1.0],          # padded (invalid)
                           [1.2, 1.2, 1.5, 1.5]]])        # out of frame
    valid = torch.tensor([[True, True, False, True]])
    r = comp.ActorRegion(boxes, valid, n_pre=3, n_tok=1, lat_hw=(8, 8), dilate=0.0)
    m8 = r.mask(64, "cpu")[0, 0]                          # (64, 3 + 4)
    m4 = r.mask(16, "cpu")[0, 0]
    cells = lambda m, a: set(np.nonzero(m[:, 3 + a].numpy())[0].tolist())
    check("bg/camera keys are visible to every cell", bool(m8[:, :3].all() and m4[:, :3].all()))
    check("a box owns the cells it overlaps (8x8)", cells(m8, 0) == {0, 1, 8, 9}, str(cells(m8, 0)))
    check("...and at 4x4", cells(m4, 0) == {0}, str(cells(m4, 0)))
    check("a box smaller than a cell still owns that cell",
          cells(m8, 1) == {4 * 8 + 4} and cells(m4, 1) == {2 * 4 + 2},
          f"{cells(m8, 1)} {cells(m4, 1)}")
    check("a padded actor is visible nowhere", not m8[:, 5].any())
    check("an out-of-frame box is visible nowhere", not m8[:, 6].any())
    check("masks are cached per resolution", r.mask(64, "cpu") is r.mask(64, "cpu"))
    r2 = r.expand(2)
    check("expand repeats the batch", r2.mask(64, "cpu").shape[0] == 2
          and torch.equal(r2.mask(64, "cpu")[1], r.mask(64, "cpu")[0]))
    # token grid grounded on the box's cells: token k <-> cell (k // g, k % g)
    rg = comp.ActorRegion(torch.tensor([[[0.0, 0.0, 0.5, 0.5]]]), torch.tensor([[True]]),
                          n_pre=3, n_tok=4, lat_hw=(8, 8), dilate=0.0, grid=2, subgrid=True)
    mg = rg.mask(64, "cpu")[0, 0]
    tl, br = set(np.nonzero(mg[:, 3].numpy())[0]), set(np.nonzero(mg[:, 6].numpy())[0])
    check("grid token 0 = top-left cell of the box, token 3 = bottom-right",
          tl == {0, 1, 8, 9} and br == {18, 19, 26, 27}, f"{sorted(tl)} {sorted(br)}")
    rd = comp.ActorRegion(torch.tensor([[[0.25, 0.25, 0.5, 0.5]]]), torch.tensor([[True]]),
                          n_pre=1, n_tok=1, lat_hw=(8, 8), dilate=0.5)
    check("dilation grows the box by that fraction of its size per side",
          set(np.nonzero(rd.mask(64, "cpu")[0, 0, :, 1].numpy())[0])
          == {r_ * 8 + c_ for r_ in range(1, 5) for c_ in range(1, 5)})
    # actor_region: off unless grounded; refuses assets without tgt_box
    a = {"tgt_box": boxes, "n_actors": torch.tensor([2])}
    check("actor_region is None when tokens are not grounded",
          comp.actor_region(comp.SLConfig(), a, (8, 8)) is None)
    slc = comp.SLConfig(grounded_tokens=True, max_actors=4, n_tok_actor=1)
    rr = comp.actor_region(slc, a, (8, 8))
    check("actor_region: slots past n_actors are padding",
          rr.valid.tolist() == [[True, True, False, False]])
    check("...zero_actors makes every slot padding",
          not comp.actor_region(slc, a, (8, 8), zero_actors=True).valid.any())
    try:
        comp.actor_region(slc, {"n_actors": torch.tensor([1])}, (8, 8))
        ok = False
    except KeyError:
        ok = True
    check("grounded tokens refuse assets packed without tgt_box", ok)
    check("region_kwargs is empty (old path) without a region",
          comp.region_kwargs(None, 3) == {})


# ─────────────────────────────────────────────────────────────────────────────
def test_target_box_and_flip():
    print("\ntgt_box: extract_actor_assets + flip")
    rng = np.random.default_rng(4)
    img, parsed, person = synthetic_street(rng)
    rend = p.CoarseRenderer(cfg)
    slc = comp.SLConfig()
    args = (img, parsed["label_map"], parsed["instance_map"], parsed["depth_map"])
    a0 = comp.extract_actor_assets(*args, p.CameraMove(), cfg, rend, slc)
    ys, xs = np.where(person)
    want = np.array([xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H])
    check("zero move: tgt_box is the actor's own pixel extent",
          np.allclose(a0["tgt_box"][0], want, atol=1e-4), f"{a0['tgt_box'][0]} vs {want}")
    check("padded slots carry an all-zero box", not a0["tgt_box"][1:].any())
    ay = comp.extract_actor_assets(*args, p.CameraMove(yaw_right_deg=10.0), cfg, rend, slc)
    bx, uv = ay["tgt_box"][0], ay["tgt_uv"][0]
    check("turning right moves the box left, and the centroid stays inside it",
          bx[0] < want[0] - 0.05 and bx[0] <= uv[0] <= bx[2] and bx[1] <= uv[1] <= bx[3],
          f"{bx} {uv}")
    af = comp.extract_actor_assets(*args, p.CameraMove(tz=4.0), cfg, rend, slc)
    check("moving forward makes the box bigger",
          (af["tgt_box"][0, 2] - af["tgt_box"][0, 0]) > (want[2] - want[0]) * 1.2)
    check("ASSET_KEYS / pack_assets carry tgt_box to every caller",
          "tgt_box" in comp.ASSET_KEYS
          and tuple(comp.pack_assets(a0)["tgt_box"].shape) == (1, slc.max_actors, 4))

    class FakeSelf:
        slc = types.SimpleNamespace(flip_aug_p=1.0)
    A = 3
    box = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.6, 0.1, 0.9, 0.5], [0.0, 0.0, 0.0, 0.0]]])
    assets = {"crops": torch.rand(1, A, 3, 4, 4), "pose": torch.rand(1, A, comp.POSE_DIM),
              "tgt_uv": torch.rand(1, A, 2), "n_actors": torch.tensor([2]),
              "tgt_iz": torch.rand(1, A, 1), "rank": torch.zeros(1, A, dtype=torch.long),
              "class_id": torch.zeros(1, A, dtype=torch.long), "tgt_box": box.clone()}
    args_ = (torch.rand(1, 12, 8, 8), torch.rand(1, 3, 8, 8), torch.randn(1, p.DELTA_DIM),
             assets, torch.rand(1, 3, 8, 8), ["a"])
    out = comp.CompositionalTrainer._flip_aug(FakeSelf(), *args_)
    fb = out[3]["tgt_box"]
    check("flip mirrors a real actor's box: [1-x1, y0, 1-x0, y1]",
          torch.allclose(fb[0, 0], torch.tensor([0.7, 0.2, 0.9, 0.4]))
          and torch.allclose(fb[0, 1], torch.tensor([0.1, 0.1, 0.4, 0.5])), str(fb[0, :2]))
    check("...leaves a padded box alone", torch.equal(fb[0, 2], box[0, 2]))
    back = comp.CompositionalTrainer._flip_aug(FakeSelf(), out[0], out[1], out[2], out[3],
                                               out[4], ["a"])
    check("flipping twice is the identity on tgt_box", torch.allclose(back[3]["tgt_box"], box))
    check("the input boxes were not modified in place", torch.equal(assets["tgt_box"], box))


# ─────────────────────────────────────────────────────────────────────────────
def test_composer_and_encoder():
    print("\nSceneComposer grounding + token grid")
    torch.manual_seed(0)
    A = 3

    def run(slc, crops):
        m = comp.SceneComposer(C, slc).eval()
        torch.manual_seed(1)
        for prm in m.parameters():          # identical weights for both calls
            nn.init.normal_(prm, std=0.05)
        B = crops.shape[0]
        with torch.no_grad():
            return m(torch.rand(B, cn.CONDITIONING_CHANNELS, 32, 32, generator=torch.Generator().manual_seed(2)),
                     torch.ones(B, p.DELTA_DIM), crops,
                     torch.zeros(B, A, dtype=torch.long), torch.ones(B, A, comp.POSE_DIM) * 0.1,
                     torch.ones(B, A, 2) * 0.5, torch.ones(B, A, 1) * 0.1,
                     torch.arange(A)[None].expand(B, -1), torch.tensor([A] * B)), m

    crops = torch.rand(1, A, 3, comp.CROP_RES, comp.CROP_RES)
    crops2 = crops.clone(); crops2[0, 1] = torch.rand(3, comp.CROP_RES, comp.CROP_RES)
    g = comp.SLConfig(grounded_tokens=True, max_actors=A)
    s1, m = run(g, crops); s2, _ = run(g, crops2)
    n_pre, nt = g.n_tok_bg + g.n_tok_delta, g.n_tok_actor
    d = (s1 - s2).abs().amax(-1)[0]
    blk = lambda a: slice(n_pre + a * nt, n_pre + (a + 1) * nt)
    check("grounded: editing actor 1 changes actor 1's tokens",
          bool(d[blk(1)].min() > 1e-6))
    check("...and nothing else (bg, camera, actors 0 and 2)",
          float(d[:n_pre].max()) < 1e-6 and float(d[blk(0)].max()) < 1e-6
          and float(d[blk(2)].max()) < 1e-6, str(d.tolist()))
    u1, _ = run(comp.SLConfig(max_actors=A), crops); u2, _ = run(comp.SLConfig(max_actors=A), crops2)
    check("(sanity) ungrounded: the same edit leaks into the other actors' tokens",
          float((u1 - u2).abs().amax(-1)[0][blk(0)].max()) > 1e-6)
    na = comp.SLConfig(max_actors=A, composer_depth=0, abl_no_depth_rank=True)
    n1, mn = run(na, crops); n2, _ = run(na, crops2)
    check("composer_depth 0 (the Neural-Assets-style baseline): no transformer, so editing "
          "actor 1 changes its tokens and no one else's",
          mn.transformer is None and n1.shape == u1.shape
          and bool((n1 - n2).abs().amax(-1)[0][blk(1)].min() > 1e-6)
          and float((n1 - n2).abs().amax(-1)[0][blk(0)].max()) < 1e-6
          and float((n1 - n2).abs().amax(-1)[0][blk(2)].max()) < 1e-6)
    check("the block mask is a non-persistent buffer (no new checkpoint keys)",
          "block_mask" not in m.state_dict())

    gr = comp.SLConfig(actor_tok_grid=2, n_tok_actor=4, max_actors=A)
    sg, mg = run(gr, crops)
    check("token grid: 4 tokens per actor", mg.seq_len == 3 + 4 * A and sg.shape[1] == mg.seq_len)
    enc = comp.AmodalAssetEncoder(C, 4, grid=2)
    out = enc(torch.rand(5, 3, comp.CROP_RES, comp.CROP_RES), torch.zeros(5, dtype=torch.long),
              torch.zeros(5, comp.POSE_DIM))
    check("grid encoder -> (N, g*g, C)", tuple(out.shape) == (5, 4, C))
    try:
        comp.AmodalAssetEncoder(C, 3, grid=2)
        ok = False
    except ValueError:
        ok = True
    check("a grid with the wrong n_tok_actor is refused", ok)
    order = []
    for n_, _p in comp.AmodalAssetEncoder(C, 3).named_parameters():
        top = n_.split(".")[0]
        if not order or order[-1] != top:
            order.append(top)
    check("default encoder registers cnn, cls_embed, pose_mlp, head in the old order "
          "(EMA shadow is positional)", order == ["cnn", "cls_embed", "pose_mlp", "head"],
          str(order))
    # the strongest form of that contract: same names + shapes as before the change
    old_path = os.path.join(HERE, "backup_pre_parity", "pipeline2_compositional.py")
    if os.path.isfile(old_path):
        spec = importlib.util.spec_from_file_location("_comp_pre_parity", old_path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        sig = lambda mod: [(n_, tuple(t.shape)) for n_, t in mod.named_parameters()]
        check("default SceneComposer: parameter names, order and shapes unchanged "
              "vs backup_pre_parity", sig(old.SceneComposer(C, old.SLConfig()))
              == sig(comp.SceneComposer(C, comp.SLConfig())))
    else:
        print("  (backup_pre_parity not present: old/new composer comparison skipped)")


# ─────────────────────────────────────────────────────────────────────────────
def test_lr_cn():
    print("\nlr_schedule 'cn' = ControlNet's schedule")
    spe = 10

    def sched(start, total, origin=None, warm=0):
        prm = nn.Parameter(torch.zeros(1))
        me = types.SimpleNamespace(
            train_loader=list(range(spe)),
            slc=comp.SLConfig(lr_schedule="cn", lr_warmup_steps=warm),
            cfg=types.SimpleNamespace(lr=1.5e-4, lr_decay=0.95, cn_lr_decay=0.995,
                                      cn_lr_min_frac=0.1),
            opt=torch.optim.SGD([prm], lr=1.5e-4))
        comp.CompositionalTrainer._build_lr_sched(me, start, total, origin=origin)
        return me.lr_sched.lr_lambdas[0]
    fn = sched(1, 1000)
    ref = types.SimpleNamespace(cfg=types.SimpleNamespace(cn_lr_decay=0.995, cn_lr_min_frac=0.1),
                                _lr_epoch_offset=0)
    ok = all(abs(fn((e - 1) * spe + k) - cn.ControlNetTrainer._lr_scale(ref, e)) < 1e-12
             for e in (1, 2, 50, 100, 461, 900) for k in (0, spe - 1))
    check("per-epoch multiplier equals ControlNetTrainer._lr_scale (epochs 1..900)", ok,
          f"e100 {fn(99 * spe):.4f} vs {cn.ControlNetTrainer._lr_scale(ref, 100):.4f}")
    res = sched(51, 100, origin=1)
    check("a resume with --lr_origin_epoch 1 continues it", abs(res(0) - fn(50 * spe)) < 1e-12)
    check("...floored at cn_lr_min_frac", abs(fn(2000 * spe) - 0.1) < 1e-12)


# ─────────────────────────────────────────────────────────────────────────────
class _FakeCache:
    def __init__(self, lat):
        self.lat, self.spaces = lat, []

    def encode(self, vae, imgs, names, space):
        self.spaces.append(space)
        return self.lat[space][: imgs.shape[0]]


def _fake_anchor_self(slc, B=4, L=5):
    torch.manual_seed(3)
    hw = (4, 4)
    rec = {}
    lat = {"tgt": torch.randn(B, 4, *hw), "coarse": torch.randn(B, 4, *hw)}
    pred = torch.randn(B, 4, *hw, requires_grad=True)
    x0 = torch.randn(B, 4, *hw, requires_grad=True)
    eps = torch.randn(B, 4, *hw)
    ac = torch.full((B, 1, 1, 1), 0.64)

    def _compose(cond, d, assets, cond_dropout=False, **k):
        rec["compose_dropout"] = cond_dropout
        return torch.ones(B, L, C)

    def _pred(latents, ehs, cond_img=None, region=None, **k):
        rec["ehs"], rec["cond_img"] = ehs.detach().clone(), cond_img.detach().clone()
        return pred, x0, eps, torch.full((B,), 300), ac

    composer = types.SimpleNamespace(null_sequence=lambda b, dev=None: torch.full((b, L, C), -1.0))
    me = types.SimpleNamespace(
        slc=slc, device=torch.device("cpu"), weight_dtype=torch.float32, vae=None,
        vae_latent_cache=_FakeCache(lat), _compose=_compose, _pred=_pred,
        _region=lambda a, zero_actors=False: None,
        accelerator=types.SimpleNamespace(unwrap_model=lambda m: m), composer=composer)
    hole = torch.zeros(B, 1, 32, 32); hole[:, :, :16] = 1.0          # top half is hole
    cond = torch.rand(B, 12, 32, 32); cond[:, 3:4] = hole
    return me, rec, cond, (pred, x0, eps, ac, lat)


def test_anchor_parity():
    print("\n_anchor_loss parity switches (vs pipeline2_controlnet._diffusion_loss)")
    B = 4
    # all rows dropped: null tokens + zero image, uniform weights, no recon
    slc = comp.SLConfig(cfg_null_image=True, w_recon=0.03, anchor_weight_norm=True,
                        min_snr_gamma=0.0, cond_dropout_p=1.0)
    me, rec, cond, (pred, x0, eps, ac, lat) = _fake_anchor_self(slc, B)
    out = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                 torch.zeros(B, 7), {}, ["n"] * B)
    check("w_recon > 0 returns (eps loss, recon loss)", isinstance(out, tuple) and len(out) == 2)
    e, r = out
    check("dropped rows: the model sees the NULL sequence and a ZERO image",
          bool((rec["ehs"] == -1).all()) and not rec["cond_img"].any())
    check("dropped rows: uniform weights (plain epsilon MSE)",
          abs(float(e) - float((pred - eps).pow(2).mean())) < 1e-6)
    check("dropped rows: no recon (they were shown no coarse render)", abs(float(r)) < 1e-6)
    check("recon reads the coarse-render latents", "coarse" in me.vae_latent_cache.spaces)

    # no dropout: hole weights renormalised to mean 1, recon on known cells
    slc0 = comp.SLConfig(cfg_null_image=True, w_recon=0.03, anchor_weight_norm=True,
                         min_snr_gamma=0.0, cond_dropout_p=0.0)
    me, rec, cond, (pred, x0, eps, ac, lat) = _fake_anchor_self(slc0, B)
    e, r = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                  torch.zeros(B, 7), {}, ["n"] * B)
    h = torch.nn.functional.interpolate(cond[:, 3:4], size=(4, 4), mode="area")
    w = (1 - h) + slc0.hole_pixel_weight * h
    w = w / w.mean()
    want_e = float((w * (pred - eps).pow(2)).mean())
    rw = (1 - h) * ac
    want_r = float((((x0 - lat["coarse"]) ** 2) * rw).sum() / (rw.sum() * 4))
    check("hole weights renormalised to mean 1 (ControlNet's rule)",
          abs(float(e) - want_e) < 1e-5, f"{float(e):.6f} vs {want_e:.6f}")
    check("recon = alpha_t-weighted x0-vs-coarse MSE on known cells",
          abs(float(r) - want_r) < 1e-5, f"{float(r):.6f} vs {want_r:.6f}")
    check("recon and eps share one graph (both differentiable)", e.requires_grad and r.requires_grad)

    # validation: no dropout under cfg_null_image even at p = 1
    me, rec, cond, _ = _fake_anchor_self(slc, B)
    comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                           torch.zeros(B, 7), {}, ["n"] * B, train=False)
    check("train=False: no conditioning dropout under cfg_null_image",
          bool((rec["ehs"] == 1).all()) and torch.equal(rec["cond_img"], cond))

    # legacy path unchanged: per-batch token dropout inside _compose, image kept
    leg = comp.SLConfig()
    me, rec, cond, (pred, _x0, eps, _ac, _lat) = _fake_anchor_self(leg, B)
    out = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                 torch.zeros(B, 7), {}, ["n"] * B)
    check("legacy: returns one tensor, dropout left to _compose, image passed through",
          torch.is_tensor(out) and rec["compose_dropout"] is True
          and torch.equal(rec["cond_img"], cond))


# ─────────────────────────────────────────────────────────────────────────────
def test_grad_probe():
    print("\ntrain_epoch gradient probe")

    def run_epoch(slc, anchor_tuple=False, dup=False):
        w = nn.Parameter(torch.ones(1))
        if anchor_tuple:
            anchor = lambda *a_, **k_: ((w * 2.0).sum(), (w * 3.0).sum())
        else:
            anchor = lambda *a_, **k_: (w * 2.0).sum()
        nll = lambda *a_, **k_: (w * 2.0).sum()
        ident = lambda *a_, **k_: (w * 1.0).sum()
        compose = lambda *a_, **k_: ((w * 1.0).sum(), (w * 1.0).sum())
        mod = types.SimpleNamespace(train=lambda: None, parameters=lambda: [w])
        empty = types.SimpleNamespace(train=lambda: None, parameters=lambda: [])

        def clip(ps, n):
            return torch.sqrt(sum(q.grad.pow(2).sum() for q in ps if q.grad is not None))
        acc = types.SimpleNamespace(backward=lambda l: l.backward(), clip_grad_norm_=clip)
        noop = types.SimpleNamespace(zero_grad=lambda: setattr(w, "grad", None),
                                     step=lambda: None, update=lambda: None)
        batches = [{"src_rgb": torch.zeros(1, 3, 4, 4)} for _ in range(4)]
        me = types.SimpleNamespace(
            slc=slc, cfg=types.SimpleNamespace(d_update_every=1), smoke_steps=0,
            train_loader=batches,
            controlnet=mod, composer=mod if dup else empty, unc_head=empty, unet=mod,
            unet_lora_params=[], unet_unfrozen_params=[],
            accelerator=acc, opt=noop, lr_sched=noop, ema=noop,
            _build_carla_batch=lambda b: (None, None, None, {}, ["n"]),
            _flip_aug=lambda c, t, d_, a_, s_, n: (c, t, d_, a_, s_, n),
            _check_latent_cache=lambda t, n, cond=None: 1.0,
            _anchor_loss=anchor, _nll_loss=nll, _encode_src=lambda x: x,
            _identity_loss=ident, _compose_loss=compose)
        return comp.CompositionalTrainer.train_epoch(me, 1)

    base = dict(heavy_every=1, grad_probe_every=1)
    out = run_epoch(comp.SLConfig(**base))
    # own gradients wrt the one scalar parameter: weight x d(term)/dw
    want = {"anchor": 2.0, "nll": 0.05 * 2.0}
    got = {k: out.get(f"gnorm_{k}") for k in want}
    check("each term's OWN gradient norm is measured (not the running sum)",
          all(got[k] is not None and abs(got[k] - v) < 1e-6 for k, v in want.items()), str(got))
    check("gradient shares sum to 1",
          abs(sum(v for k, v in out.items() if k.startswith("gshare_")) - 1.0) < 1e-6)
    check("pre-clip total norm and clip fraction logged",
          abs(out.get("grad_norm_preclip", 0) - sum(want.values())) < 1e-5
          and out.get("grad_clip_frac") == 1.0,
          f"{out.get('grad_norm_preclip')} {out.get('grad_clip_frac')}")
    off = run_epoch(comp.SLConfig(**{**base, "grad_probe_every": 0}))
    check("grad_probe_every 0: no per-term probe (pre-clip norm still logged)",
          not any(k.startswith("gnorm_") for k in off) and "grad_norm_preclip" in off)
    dd = run_epoch(comp.SLConfig(**base), dup=True)
    check("a parameter listed twice is probed once",
          abs(dd.get("gnorm_anchor", 0) - 2.0) < 1e-6, str(dd.get("gnorm_anchor")))
    tup = run_epoch(comp.SLConfig(**base, w_recon=0.03), anchor_tuple=True)
    check("w_recon: eps + recon backward together; recon logged and in the table",
          abs(tup.get("gnorm_anchor", 0) - (2.0 + 0.03 * 3.0)) < 1e-6
          and abs(tup.get("raw_recon", 0) - 3.0) < 1e-6 and "share_recon" in tup,
          f"{tup.get('gnorm_anchor')} {tup.get('raw_recon')}")


# ─────────────────────────────────────────────────────────────────────────────
def _tiny_nets(grounded: bool, seed=0):
    from diffusers import UNet2DConditionModel, ControlNetModel
    torch.manual_seed(seed)
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=C,
        attention_head_dim=8, norm_num_groups=8)
    unet.requires_grad_(False)
    controlnet = ControlNetModel.from_unet(unet, conditioning_channels=cn.CONDITIONING_CHANNELS)
    cn.add_unet_lora(unet, 4)
    # PEFT's LoRA-B starts at zero; give the adapters (and the ControlNet's
    # zero convs) weight so every path actually carries signal in the test.
    with torch.no_grad():
        for n_, prm in list(unet.named_parameters()) + list(controlnet.named_parameters()):
            if "lora_B" in n_ or "zero_conv" in n_ or "controlnet_" in n_:
                prm.normal_(0, 0.05)
    if grounded:
        comp.install_grounded_attention(unet, controlnet)
    return unet.eval(), controlnet.eval()


def _unet_out(unet, controlnet, ehs, cond, rk, t=500):
    lat = torch.randn(ehs.shape[0], 4, 8, 8, generator=torch.Generator().manual_seed(5))
    tt = torch.full((ehs.shape[0],), t)
    d, m = controlnet(lat, tt, encoder_hidden_states=ehs, controlnet_cond=cond,
                      return_dict=False, **rk)
    return unet(lat, tt, encoder_hidden_states=ehs, down_block_additional_residuals=d,
                mid_block_additional_residual=m, return_dict=False, **rk)[0]


def test_processor_and_unet():
    print("\nGroundedAttnProcessor + tiny real UNet / ControlNet")
    if not REAL:
        for n_ in ("processor == AttnProcessor2_0 without a region",
                   "processor == explicit masked attention", "masking reaches every layer"):
            skip(n_)
        return
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0
    torch.manual_seed(0)
    attn = Attention(query_dim=32, cross_attention_dim=C, heads=2, dim_head=16).eval()
    hs = torch.randn(2, 64, 32)
    ehs = torch.randn(2, 3 + 2, C)
    proc = comp.GroundedAttnProcessor()
    base = AttnProcessor2_0()
    with torch.no_grad():
        o_base = base(attn, hs, ehs)
        o_none = proc(attn, hs, ehs)
        full = comp.ActorRegion(torch.tensor([[[0., 0., 1., 1.], [0., 0., 1., 1.]]] * 2),
                                torch.ones(2, 2, dtype=torch.bool), 3, 1, (8, 8), 0.0)
        o_full = proc(attn, hs, ehs, region=full)
        reg = comp.ActorRegion(torch.tensor([[[0., 0., .5, .5], [.5, .5, 1., 1.]]] * 2),
                               torch.tensor([[True, True], [True, False]]), 3, 1, (8, 8), 0.0)
        o_reg = proc(attn, hs, ehs, region=reg)
        q = attn.to_q(hs).view(2, 64, 2, 16).transpose(1, 2)
        k = attn.to_k(ehs).view(2, 5, 2, 16).transpose(1, 2)
        v = attn.to_v(ehs).view(2, 5, 2, 16).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / 4.0
        logits = logits.masked_fill(~reg.mask(64, "cpu"), float("-inf"))
        man = (logits.softmax(-1) @ v).transpose(1, 2).reshape(2, 64, 32)
        man = attn.to_out[1](attn.to_out[0](man))
        ehs2 = ehs.clone(); ehs2[:, 3] += 3.0                # perturb actor 0's token
        o_reg2 = proc(attn, hs, ehs2, region=reg)
    check("processor == AttnProcessor2_0 without a region", torch.allclose(o_base, o_none))
    check("processor == AttnProcessor2_0 when every token may be seen everywhere",
          torch.allclose(o_base, o_full, atol=1e-6))
    check("processor == explicit masked attention", torch.allclose(o_reg, man, atol=1e-5),
          f"{(o_reg - man).abs().max():.2e}")
    changed = (o_reg2 - o_reg).abs().amax(-1)                 # (B, 64)
    inside = reg.mask(64, "cpu")[:, 0, :, 3]
    check("perturbing an actor's token changes ONLY the cells of its region",
          bool((changed[~inside] < 1e-6).all() and (changed[inside] > 1e-6).all()))

    # the whole networks: a PADDED actor's tokens must change nothing anywhere
    unet, controlnet = _tiny_nets(grounded=True)
    plain_u, plain_c = _tiny_nets(grounded=False)
    torch.manual_seed(7)
    L = 3 + 2 * 3                                            # 2 actors x 3 tokens
    ehs = torch.randn(2, L, C)
    cond = torch.rand(2, cn.CONDITIONING_CHANNELS, 64, 64)
    boxes = torch.tensor([[[.1, .1, .4, .6], [.5, .2, .9, .9]]] * 2)
    region = comp.ActorRegion(boxes, torch.tensor([[True, False]] * 2), 3, 3, (8, 8), 0.15)
    rk = comp.region_kwargs(region, 2)
    ehs_pad = ehs.clone(); ehs_pad[:, 6:9] += 5.0            # actor 1 = padding
    ehs_a0 = ehs.clone(); ehs_a0[:, 3:6] += 5.0              # actor 0 = real
    with torch.no_grad():
        o = _unet_out(unet, controlnet, ehs, cond, rk)
        o_pad = _unet_out(unet, controlnet, ehs_pad, cond, rk)
        o_a0 = _unet_out(unet, controlnet, ehs_a0, cond, rk)
        o_plain = _unet_out(plain_u, plain_c, ehs, cond, {})
        o_none = _unet_out(unet, controlnet, ehs, cond, {})
        o_plain_pad = _unet_out(plain_u, plain_c, ehs_pad, cond, {})
    check("masking reaches every layer: a padded actor's tokens change NOTHING "
          "(UNet + ControlNet)", float((o - o_pad).abs().max()) == 0.0,
          f"{(o - o_pad).abs().max():.2e}")
    check("...while a real actor's tokens do change the output",
          float((o - o_a0).abs().max()) > 1e-4)
    check("(sanity) without grounding the same padded tokens DO change it",
          float((o_plain - o_plain_pad).abs().max()) > 1e-4)
    check("installed processors without a region == the stock attention",
          torch.allclose(o_none, o_plain, atol=1e-5), f"{(o_none - o_plain).abs().max():.2e}")
    # gradient checkpointing passes the region through the recompute
    unet.train(); controlnet.train()
    unet.enable_gradient_checkpointing(); controlnet.enable_gradient_checkpointing()
    e = ehs.clone().requires_grad_(True)
    out = _unet_out(unet, controlnet, e, cond, rk)
    out.pow(2).mean().backward()
    g = e.grad
    check("backward under gradient checkpointing: finite, none into padded tokens",
          bool(torch.isfinite(g).all()) and float(g[:, 6:9].abs().max()) == 0.0
          and float(g[:, 3:6].abs().max()) > 0)


# ─────────────────────────────────────────────────────────────────────────────
def test_denoise_and_eps_predictor():
    print("\ndenoise_eps / _run_sample / provenance _eps_predictor")
    if not REAL:
        for n_ in ("denoise_eps null branch", "_run_sample end to end",
                   "provenance _eps_predictor (ControlNet)"):
            skip(n_)
        return
    from diffusers import DDPMScheduler, AutoencoderKL
    c64 = p.Config(); c64.image_h = c64.image_w = 64
    sched = DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)

    def bundle(slc):
        unet, controlnet = _tiny_nets(grounded=slc.grounded_tokens, seed=1)
        calls = []

        class Rec(nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m

            def forward(self, *a, **k):
                calls.append({"cond": k.get("controlnet_cond").detach().clone(),
                              "region": "cross_attention_kwargs" in k})
                return self.m(*a, **k)
        torch.manual_seed(2)
        vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                            block_out_channels=(8, 8, 8, 8),
                            down_block_types=("DownEncoderBlock2D",) * 4,
                            up_block_types=("UpDecoderBlock2D",) * 4,
                            layers_per_block=1, norm_num_groups=8).eval()
        b = dict(device=torch.device("cpu"), wd=torch.float32, slc=slc, cfg=c64,
                 composer=comp.SceneComposer(C, slc).eval(), controlnet=Rec(controlnet),
                 unet=unet, sched=sched, vae=vae, unc_head=comp.UncertaintyHead().eval())
        return b, calls

    A = 2
    assets = {"crops": torch.rand(1, A, 3, comp.CROP_RES, comp.CROP_RES),
              "class_id": torch.zeros(1, A, dtype=torch.long),
              "pose": torch.rand(1, A, comp.POSE_DIM), "tgt_uv": torch.rand(1, A, 2),
              "tgt_iz": torch.rand(1, A, 1), "rank": torch.zeros(1, A, dtype=torch.long),
              "n_actors": torch.tensor([1]),
              "tgt_box": torch.tensor([[[.1, .1, .5, .5], [.5, .5, .9, .9]]])}
    cond = torch.rand(1, cn.CONDITIONING_CHANNELS, 64, 64)
    dv = torch.randn(1, p.DELTA_DIM)
    lat = torch.randn(3, 4, 8, 8)
    tt = torch.tensor([10, 300, 900])

    slc = comp.SLConfig(grounded_tokens=True, cfg_null_image=True, max_actors=A)
    b, calls = bundle(slc)
    e_c = comp.denoise_eps(b, cond, dv, assets, lat, tt)
    e_u = comp.denoise_eps(b, cond, dv, assets, lat, tt, uncond=True)
    check("denoise_eps: one frame repeated over N timesteps -> (N,4,h,w)",
          tuple(e_c.shape) == (3, 4, 8, 8) and e_c.dtype == torch.float32)
    check("cfg_null_image: the null branch sees a ZERO image, the conditional one the render",
          not calls[-1]["cond"].any() and torch.allclose(calls[-2]["cond"][0], cond[0]))
    check("grounded: the region reaches the networks", calls[-1]["region"] and calls[-2]["region"])
    check("null branch differs from the conditional one", float((e_c - e_u).abs().max()) > 1e-6)
    img, logvar = comp._run_sample(b, cond, dv, assets, steps=2,
                                   generator=torch.Generator().manual_seed(0),
                                   guidance_scale=3.0)
    check("_run_sample end to end (guided, grounded, parity null image)",
          tuple(img.shape) == (1, 3, 64, 64) and bool(torch.isfinite(img).all()))
    leg, calls_l = bundle(comp.SLConfig(max_actors=A))
    comp.denoise_eps(leg, cond, dv, assets, lat, tt, uncond=True)
    check("legacy checkpoints: the null branch keeps the coarse render, no region",
          torch.allclose(calls_l[-1]["cond"][0], cond[0]) and not calls_l[-1]["region"])

    # provenance's ControlNet branch of the eps_by_t predictor
    import pipeline2_provenance as pv
    unet, controlnet = _tiny_nets(grounded=False, seed=3)
    delta_enc = cn.DeltaEncoder(C)
    with torch.no_grad():
        delta_enc.null_embed.normal_(0, 0.5)
    pb = pv.Bundle(backend="controlnet", vae=None, unet=unet, controlnet=controlnet,
                   noise_scheduler=sched, device=torch.device("cpu"),
                   weight_dtype=torch.float32, autocast_ctx=None, cfg=c64,
                   guidance_scale=3.0, known_blend=0.0, epoch=0, delta_encoder=delta_enc)
    rng = np.random.default_rng(0)
    coarse = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    hole = np.zeros((64, 64), np.uint8); hole[:20] = 1
    seg = rng.integers(0, 8, (64, 64)).astype(np.int32)
    fn = pv._eps_predictor(pb, None, coarse, hole, seg, p.CameraMove(yaw_right_deg=20.0))
    ec, eu = fn(lat, tt, False), fn(lat, tt, True)
    ref_cond = cn.build_conditioning_image(coarse, hole, seg).unsqueeze(0)
    with torch.no_grad():
        ehs = delta_enc(pv.encode_move(p.CameraMove(yaw_right_deg=20.0), c64)).expand(3, -1, -1)
        d, m = controlnet(lat, tt, encoder_hidden_states=ehs,
                          controlnet_cond=ref_cond.expand(3, -1, -1, -1), return_dict=False)
        ref = unet(lat, tt, encoder_hidden_states=ehs, down_block_additional_residuals=d,
                   mid_block_additional_residual=m, return_dict=False)[0]
    check("ControlNet predictor == a hand-built ControlNet + UNet call",
          torch.allclose(ec, ref, atol=1e-5), f"{(ec - ref).abs().max():.2e}")
    check("ControlNet predictor's null branch differs (zero image + null_embed)",
          float((ec - eu).abs().max()) > 1e-6 and tuple(eu.shape) == (3, 4, 8, 8))


def test_trainer_paths_real():
    """The trainer's OWN _anchor_loss / _pred / _compose / _region / sample on
    tiny real networks (no SD weights): parity + grounded together, forward
    and backward, as a training step runs them."""
    print("\ntrainer paths on tiny real networks (parity + grounded)")
    if not REAL:
        skip("trainer _anchor_loss / sample on real networks")
        return
    from diffusers import DDPMScheduler, AutoencoderKL
    from accelerate import Accelerator
    c64 = p.Config(); c64.image_h = c64.image_w = 64
    A, B = 2, 3
    slc = comp.SLConfig(grounded_tokens=True, cfg_null_image=True, w_recon=0.03,
                        anchor_weight_norm=True, min_snr_gamma=0.0, cond_dropout_p=0.5,
                        max_actors=A, actor_tok_grid=2, n_tok_actor=4,
                        )
    unet, controlnet = _tiny_nets(grounded=True, seed=4)
    controlnet.train(); unet.train()
    torch.manual_seed(5)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8, 8, 8),
                        down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4,
                        layers_per_block=1, norm_num_groups=8).eval()
    lat = {"tgt": torch.randn(B, 4, 8, 8), "coarse": torch.randn(B, 4, 8, 8)}
    me = types.SimpleNamespace(
        slc=slc, cfg=c64, device=torch.device("cpu"), weight_dtype=torch.float32,
        accelerator=Accelerator(cpu=True), composer=comp.SceneComposer(C, slc),
        controlnet=controlnet, unet=unet, vae=vae, unc_head=comp.UncertaintyHead(),
        noise_scheduler=DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085,
                                      beta_end=0.012),
        vae_latent_cache=_FakeCache(lat))
    for name in ("_compose", "_pred", "_region", "_decode"):
        setattr(me, name, types.MethodType(getattr(comp.CompositionalTrainer, name), me))
    assets = {"crops": torch.rand(B, A, 3, comp.CROP_RES, comp.CROP_RES),
              "class_id": torch.zeros(B, A, dtype=torch.long),
              "pose": torch.rand(B, A, comp.POSE_DIM), "tgt_uv": torch.rand(B, A, 2),
              "tgt_iz": torch.rand(B, A, 1), "rank": torch.zeros(B, A, dtype=torch.long),
              "n_actors": torch.tensor([2, 1, 0]),
              "tgt_box": torch.tensor([[[.1, .1, .5, .6], [.5, .3, .9, .9]]] * B)}
    cond = torch.rand(B, cn.CONDITIONING_CHANNELS, 64, 64)
    cond[:, 3] = (torch.rand(B, 64, 64) > 0.6).float()
    torch.manual_seed(6)
    e, r = comp.CompositionalTrainer._anchor_loss(me, cond, torch.rand(B, 3, 64, 64) * 2 - 1,
                                                  torch.randn(B, p.DELTA_DIM), assets,
                                                  ["a", "b", "c"])
    (e + 0.03 * r).backward()
    gc = sum(float(q.grad.abs().sum()) for q in controlnet.parameters() if q.grad is not None)
    gm = sum(float(q.grad.abs().sum()) for q in me.composer.parameters() if q.grad is not None)
    check("real _anchor_loss (grounded + all parity switches): finite eps and recon",
          bool(torch.isfinite(e) and torch.isfinite(r)), f"{float(e):.4f} {float(r):.4f}")
    check("...and the gradient reaches the ControlNet and the composer", gc > 0 and gm > 0,
          f"{gc:.3e} {gm:.3e}")
    me.controlnet.eval(); me.unet.eval()
    img, logvar = comp.CompositionalTrainer.sample(
        me, cond[:1], torch.randn(1, p.DELTA_DIM), {k: v[:1] for k, v in assets.items()},
        steps=2, generator=torch.Generator().manual_seed(0), guidance_scale=3.0)
    check("real sample(): guided, grounded, zero-image null branch -> finite image",
          tuple(img.shape) == (1, 3, 64, 64) and bool(torch.isfinite(img).all()))


def test_actor_training():
    print("\nactor-focused training: actor_loss_weight, actor_blank_p (method only)")
    import random as _random
    B = 2
    assets = {"tgt_box": torch.tensor([[[0.25, 0.5, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0]],
                                       [[0.0, 0.0, 0.26, 0.26], [0.75, 0.0, 1.5, 0.25]]]),
              "n_actors": torch.tensor([1, 2]),
              "class_id": torch.tensor([[0, 2], [1, 0]])}
    m = comp.actor_cell_map(assets, (4, 4))
    want = torch.zeros(B, 1, 4, 4)
    want[0, 0, 2:4, 1] = 1            # x 0.25-0.5 -> column 1; y 0.5-1 -> rows 2, 3
    want[1, 0, 0:2, 0:2] = 1          # 0-0.26 spills into the second cell
    want[1, 0, 0, 3] = 1              # the box past the right edge still owns column 3
    check("actor_cell_map: the cells each valid actor's box touches; padded slots nowhere",
          torch.equal(m, want), str(m[:, 0].tolist()))

    cond = torch.rand(B, 12, 32, 32)
    same, n0 = comp.blank_actor_regions(cond, assets, 0.0)
    check("actor_blank_p 0: the conditioning is handed back untouched", same is cond and n0 == 0)
    keep = cond.clone()
    out, n1 = comp.blank_actor_regions(cond, assets, 1.0, rng=_random.Random(0))
    r0 = out[0, :, 16:32, 8:16]
    check("p = 1: every row loses one actor's box -- RGB 0, hole 1, labels = the actor's class",
          n1 == 2 and torch.equal(cond, keep) and not r0[0:3].any() and bool((r0[3] == 1).all())
          and bool((r0[5] == 1).all()) and not r0[4].any() and not r0[6:].any())
    outside = torch.ones(32, 32, dtype=torch.bool); outside[16:32, 8:16] = False
    check("...and nothing outside the box changes",
          torch.equal(out[0][:, outside], cond[0][:, outside]))
    picks = set()
    for seed in range(20):
        o, _ = comp.blank_actor_regions(cond, assets, 1.0, rng=_random.Random(seed))
        picks.add("vehicle" if bool((o[1, 6, 0:8, 0:8] == 1).all()) else "person")
    check("a row with two actors loses either (uniform), the off-frame part of a box clipped",
          picks == {"vehicle", "person"}, str(picks))
    none = {"tgt_box": torch.zeros(1, 2, 4), "n_actors": torch.tensor([0]),
            "class_id": torch.full((1, 2), 2)}
    o, n = comp.blank_actor_regions(cond[:1], none, 1.0)
    check("a row without actors is left alone", o is cond[:1] or (n == 0 and torch.equal(o, cond[:1])))

    # the loss: actor cells weighted (1 + w), then renormalised; blanking changes
    # what the model SEES, not what the loss counts as known
    slc = comp.SLConfig(cfg_null_image=True, w_recon=0.03, anchor_weight_norm=True,
                        min_snr_gamma=0.0, cond_dropout_p=0.0, actor_loss_weight=2.0,
                        grounded_tokens=True)
    me, rec, cond, (pred, x0, eps, ac, lat) = _fake_anchor_self(slc, B)
    e, r = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                  torch.zeros(B, 7), assets, ["n"] * B)
    h = torch.nn.functional.interpolate(cond[:, 3:4], size=(4, 4), mode="area")
    w = ((1 - h) + slc.hole_pixel_weight * h) * (1 + 2.0 * want)
    w = w / w.mean()
    check("actor_loss_weight 2: actor cells count 3x, total weight still mean 1",
          abs(float(e) - float((w * (pred - eps).pow(2)).mean())) < 1e-6
          and torch.equal(rec["cond_img"], cond))
    rw = (1 - h) * ac
    check("the recon term is unchanged by it",
          abs(float(r) - float((((x0 - lat["coarse"]) ** 2) * rw).sum() / (rw.sum() * 4))) < 1e-6)
    slc_b = comp.SLConfig(cfg_null_image=True, w_recon=0.03, anchor_weight_norm=True,
                          min_snr_gamma=0.0, cond_dropout_p=0.0, actor_blank_p=1.0,
                          grounded_tokens=True)
    me, rec, cond, (pred, x0, eps, ac, lat) = _fake_anchor_self(slc_b, B)
    e_b, r_b = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                      torch.zeros(B, 7), assets, ["n"] * B)
    w0 = (1 - h) + slc_b.hole_pixel_weight * h
    w0 = w0 / w0.mean()
    check("actor_blank_p 1: the model is shown the blanked image...",
          not torch.equal(rec["cond_img"], cond) and bool((rec["cond_img"][0, 3, 16:32, 8:16] == 1).all()))
    check("...while the loss weights and the recon term keep the ORIGINAL hole map",
          abs(float(e_b) - float((w0 * (pred - eps).pow(2)).mean())) < 1e-6
          and abs(float(r_b) - float((((x0 - lat["coarse"]) ** 2) * rw).sum() / (rw.sum() * 4))) < 1e-6)
    e_v = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                 torch.zeros(B, 7), assets, ["n"] * B, train=False)
    check("validation never blanks", torch.equal(rec["cond_img"], cond) and isinstance(e_v, tuple))
    abl = comp.SLConfig(cfg_null_image=True, anchor_weight_norm=True, min_snr_gamma=0.0,
                        cond_dropout_p=0.0, actor_blank_p=1.0, actor_loss_weight=2.0,
                        abl_no_actor_tokens=True)
    me, rec, cond, (pred, x0, eps, ac, lat) = _fake_anchor_self(abl, B)
    e_a = comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                                 torch.zeros(B, 7), assets, ["n"] * B)
    check("both are inert under the no-token ablation",
          torch.equal(rec["cond_img"], cond)
          and abs(float(e_a) - float((w0 * (pred - eps).pow(2)).mean())) < 1e-6)
    src_l = __import__("inspect").getsource(comp.CompositionalTrainer.load_checkpoint)
    check("a resume may not change either", "actor_loss_weight" in src_l and "actor_blank_p" in src_l)
    saved, seen = sys.argv, {}

    class _Built(Exception):
        pass

    class _Trainer:
        def __init__(self, cfg_, slc_, *a, **k):
            seen["slc"] = slc_
            raise _Built()
    trainer = comp.CompositionalTrainer
    try:
        sys.argv = ["x", "train", "--data_dir", "d", "--output_dir", "no_such_dir_xyz",
                    "--actor_loss_weight", "2", "--actor_blank_p", "0.3"]
        comp.CompositionalTrainer = _Trainer
        try:
            comp.main()
        except _Built:
            pass
    finally:
        sys.argv, comp.CompositionalTrainer = saved, trainer
    s = seen.get("slc")
    check("CLI: --actor_loss_weight 2 --actor_blank_p 0.3 reach SLConfig",
          s is not None and s.actor_loss_weight == 2.0 and s.actor_blank_p == 0.3)


def test_init_from_and_pruned():
    print("\n--init_from's tensor rules, and checkpoints of deleted switches (2026-11-16)")
    wide = comp.adapt_tensor("composer.asset_encoder.crop_cnn.0.weight", torch.ones(16, 3, 3, 3),
                             (16, 4, 3, 3))
    check("adapt_tensor: a conv with more input channels (the whole-actor crop's mask) keeps "
          "the old ones and zeros the new",
          tuple(wide.shape) == (16, 4, 3, 3) and float(wide[:, :3].min()) == 1.0
          and float(wide[:, 3:].abs().max()) == 0.0)
    ce = comp.adapt_tensor("composer.asset_encoder.cell_embed", torch.arange(8.).view(4, 2), (16, 2))
    check("...a token grid's cell_embed is resampled 2x2 -> 4x4 (corners keep their cell)",
          tuple(ce.shape) == (16, 2) and torch.allclose(ce[0], torch.tensor([0., 1.]))
          and torch.allclose(ce[15], torch.tensor([6., 7.])))
    check("...and an unrelated mismatch has no rule",
          comp.adapt_tensor("a", torch.ones(3, 4), (4, 4)) is None)
    check("the person layers and the who-hides-whom head are gone from SLConfig and the CLI",
          not hasattr(comp.SLConfig(), "amodal_layers") and not hasattr(comp.SLConfig(), "w_visibility")
          and not hasattr(comp, "VisibilityHead") and not hasattr(comp, "cond_channels"))
    for flag in ("amodal_layers", "w_visibility"):
        try:
            comp.refuse_pruned({flag: 1}, "ck.pt")
            refused = ""
        except SystemExit as e:
            refused = str(e)
        check(f"a checkpoint trained with {flag} is refused, naming the commit that has it",
              "ab579f5" in refused and flag in refused, refused[:120])
    try:
        comp.refuse_pruned({"amodal_layers": False, "w_visibility": 0.0, "actor_crop": "whole"})
        ok = True
    except SystemExit:
        ok = False
    check("...and one with them off (every other run) passes", ok)


def test_object_adapter():
    """SLConfig.adapter_base (9 Dec 2026): the gated, box-grounded actor attention
    on a frozen baseline -- the baseline exactly at gate 0 and for zero actor
    tokens, nothing outside the boxes, the composer's sequence, the freezing,
    and loading a baseline checkpoint with its EMA shadow."""
    print("\nobject adapter (adapter_base)")
    names = ("gate 0: the processor IS AttnProcessor2_0 on the camera keys",
             "gate on: == the explicit two-softmax formula",
             "gate on: cells outside every box unchanged, inside changed",
             "zero actor tokens (unconditional branch): the baseline exactly",
             "effective weight == the LoRA-wrapped projection",
             "whole networks at gate 0 == the baseline on its camera keys",
             "freeze: only the adapter trains; gradients reach the gates",
             "composer: [baseline camera tokens | actor tokens], null = baseline's",
             "load_adapter_base: EMA shadow in, refuses a partial one")
    if not REAL:
        for n_ in names:
            skip(n_)
        return
    import tempfile
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0
    from peft.utils import get_peft_model_state_dict
    torch.manual_seed(0)
    attn = Attention(query_dim=32, cross_attention_dim=C, heads=2, dim_head=16).eval()
    proc = comp.GatedActorAttnProcessor(attn, n_pre=3)
    hs = torch.randn(2, 64, 32)
    ehs = torch.randn(2, 3 + 2, C)                    # 3 camera keys, 2 actors x 1 token
    reg = comp.ActorRegion(torch.tensor([[[0., 0., .5, .5], [.5, .5, 1., 1.]]] * 2),
                           torch.tensor([[True, True], [True, False]]), 3, 1, (8, 8), 0.0)
    base = AttnProcessor2_0()
    with torch.no_grad():
        o_ref = base(attn, hs, ehs[:, :3])
        o0 = proc(attn, hs, ehs, region=reg)
        o_noreg = proc(attn, hs, ehs)
        proc.gate.fill_(0.7)
        o1 = proc(attn, hs, ehs, region=reg)
        ehs_z = ehs.clone(); ehs_z[:, 3:] = 0.0
        o_z = proc(attn, hs, ehs_z, region=reg)
        ehs_p = ehs.clone(); ehs_p[1, 4] += 5.0          # row 1's actor 1 is padding
        o_p = proc(attn, hs, ehs_p, region=reg)
        q = attn.to_q(hs).view(2, 64, 2, 16).transpose(1, 2)
        k = attn.to_k(ehs[:, :3]).view(2, 3, 2, 16).transpose(1, 2)
        v = attn.to_v(ehs[:, :3]).view(2, 3, 2, 16).transpose(1, 2)
        b_out = ((q @ k.transpose(-1, -2) / 4.0).softmax(-1) @ v)
        ka = proc.to_k_a(ehs[:, 3:]).view(2, 2, 2, 16).transpose(1, 2)
        va = proc.to_v_a(ehs[:, 3:]).view(2, 2, 2, 16).transpose(1, 2)
        zero = torch.zeros(2, 2, 1, 16)
        ka, va = torch.cat([zero, ka], 2), torch.cat([zero, va], 2)
        m = reg.mask(64, "cpu")[..., 3:]
        m = torch.cat([torch.ones(2, 1, 64, 1, dtype=torch.bool), m], -1)
        lg = (q @ ka.transpose(-1, -2) / 4.0).masked_fill(~m, float("-inf"))
        a_out = lg.softmax(-1) @ va
        mix = (b_out + 0.7 * a_out).transpose(1, 2).reshape(2, 64, 32)
        man = attn.to_out[1](attn.to_out[0](mix))
    check(names[0], float((o0 - o_ref).abs().max()) == 0.0
          and float((o_noreg - o_ref).abs().max()) == 0.0,
          f"{(o0 - o_ref).abs().max():.2e}")
    check(names[1], torch.allclose(o1, man, atol=1e-5), f"{(o1 - man).abs().max():.2e}")
    inside = m[:, 0, :, 1:].any(-1)                       # (B, 64)
    changed = (o1 - o_ref).abs().amax(-1)
    check(names[2], bool((changed[~inside] == 0).all() and (changed[inside] > 1e-6).all())
          and float((o_p - o1).abs().max()) == 0.0)
    check(names[3], float((o_z - o_ref).abs().max()) == 0.0, f"{(o_z - o_ref).abs().max():.2e}")

    # the effective projection of a LoRA-wrapped layer
    unet_a, cn_a = _tiny_nets(grounded=False, seed=11)
    unet_b, cn_b = _tiny_nets(grounded=False, seed=11)
    lin = next(mod for mod in unet_a.modules()
               if isinstance(mod, Attention) and mod.is_cross_attention).to_k
    x = torch.randn(5, C)
    with torch.no_grad():
        we = comp.effective_linear_weight(lin)
        check(names[4], hasattr(lin, "base_layer") and torch.allclose(lin(x), x @ we.T, atol=1e-5),
              f"{(lin(x) - x @ we.T).abs().max():.2e}")

    # whole networks: the adapter at gate 0 is the baseline on its camera keys
    n_x = comp.install_actor_adapter(unet_a, cn_a, n_pre=3)
    torch.manual_seed(7)
    L = 3 + 2 * 3                                          # 2 actors x 3 tokens
    e = torch.randn(2, L, C)
    cond = torch.rand(2, cn.CONDITIONING_CHANNELS, 64, 64)
    boxes = torch.tensor([[[.1, .1, .4, .6], [.5, .2, .9, .9]]] * 2)
    region = comp.ActorRegion(boxes, torch.tensor([[True, True], [True, False]]), 3, 3, (8, 8), 0.15)
    rk = comp.region_kwargs(region, 2)
    gates = [p_ for n_, p_ in list(unet_a.named_parameters()) + list(cn_a.named_parameters())
             if n_.endswith(".processor.gate")]
    with torch.no_grad():
        o_a0 = _unet_out(unet_a, cn_a, e, cond, rk)
        o_b = _unet_out(unet_b, cn_b, e[:, :3], cond, {})
        for g_ in gates:
            g_.fill_(0.5)
        o_a1 = _unet_out(unet_a, cn_a, e, cond, rk)
        e_z = e.clone(); e_z[:, 3:] = 0.0
        o_az = _unet_out(unet_a, cn_a, e_z, cond, rk)
    check(names[5], n_x > 0 and len(gates) == n_x
          and float((o_a0 - o_b).abs().max()) == 0.0
          and float((o_az - o_b).abs().max()) == 0.0
          and float((o_a1 - o_b).abs().max()) > 1e-4,
          f"{n_x} layers, gate 0 {(o_a0 - o_b).abs().max():.2e}, zero tokens "
          f"{(o_az - o_b).abs().max():.2e}, gate on {(o_a1 - o_b).abs().max():.2e}")

    # freezing, and the first gradients (gates at zero: only the gates get one)
    n_tr = comp.freeze_for_adapter(unet_a, cn_a)
    trainable = [n_ for m_ in (unet_a, cn_a) for n_, p_ in m_.named_parameters() if p_.requires_grad]
    with torch.no_grad():
        for g_ in gates:
            g_.zero_()
    unet_a.train(); cn_a.train()
    _unet_out(unet_a, cn_a, e, cond, rk).pow(2).mean().backward()
    ka_grads = [p_.grad for m_ in (unet_a, cn_a) for n_, p_ in m_.named_parameters()
                if n_.endswith(".processor.to_k_a.weight")]
    st = comp.adapter_state(unet_a)
    check(names[6], n_tr > 0 and all(".processor." in n_ for n_ in trainable)
          and all(g_.grad is not None and float(g_.grad.abs().max()) > 0 for g_ in gates)
          and all(g_ is None or float(g_.abs().max()) == 0.0 for g_ in ka_grads)
          and len(st) > 0 and all(".processor." in k_ for k_ in st)
          and not any("lora" in k_ for k_ in st),
          f"{len(trainable)} trainable tensors")

    # the composer's sequence
    def _slc(ad):
        s = comp.SLConfig(max_actors=3, n_tok_actor=1, grounded_tokens=True,
                          adapter_base=("base.pt" if ad else ""))
        return s
    torch.manual_seed(3)
    comp_p = comp.SceneComposer(C, _slc(False)).eval()
    torch.manual_seed(3)
    comp_a = comp.SceneComposer(C, _slc(True)).eval()
    with torch.no_grad():
        comp_a.base_delta.null_embed.normal_()
    B_, A_ = 2, 3
    args_ = (torch.rand(B_, cn.CONDITIONING_CHANNELS, 64, 64), torch.randn(B_, p.DELTA_DIM),
             torch.rand(B_, A_, comp.crop_channels(_slc(True)), comp.CROP_RES, comp.CROP_RES),
             torch.zeros(B_, A_, dtype=torch.long), torch.randn(B_, A_, comp.POSE_DIM),
             torch.rand(B_, A_, 2), torch.rand(B_, A_, 1), torch.zeros(B_, A_, dtype=torch.long),
             torch.tensor([2, 1]))
    with torch.no_grad():
        s_p, s_a = comp_p(*args_), comp_a(*args_)
        cam = comp_a.base_delta(args_[1].float())
        nul = comp_a.null_sequence(B_)
    n_pc = comp_p.slc.n_tok_bg + comp_p.slc.n_tok_delta
    reg_a = comp.actor_region(_slc(True), {"n_actors": torch.tensor([2, 1]),
                                           "tgt_box": torch.rand(B_, A_, 4)}, (8, 8))
    check(names[7], comp_a.seq_len == 4 + A_ and tuple(s_a.shape) == (B_, 4 + A_, C)
          and torch.equal(s_a[:, :4], cam) and torch.equal(s_a[:, 4:], s_p[:, n_pc:])
          and torch.equal(nul[:, :4], comp_a.base_delta.null_embed.expand(B_, -1, -1))
          and float(nul[:, 4:].abs().max()) == 0.0
          and not any(q_.requires_grad for q_ in comp_a.base_delta.parameters())
          and comp.n_prefix(_slc(True)) == 4 and reg_a.n_pre == 4)

    # load_adapter_base: a baseline-format checkpoint from tiny nets
    unet_s, cn_s = _tiny_nets(grounded=False, seed=21)
    de_s = cn.DeltaEncoder(C, n_tokens=comp.ADAPTER_N_PRE)
    named = ([("controlnet." + n_, p_) for n_, p_ in cn_s.named_parameters()]
             + [("delta_encoder." + n_, p_) for n_, p_ in de_s.named_parameters()]
             + [("unet." + n_, p_) for n_, p_ in unet_s.named_parameters() if p_.requires_grad])
    torch.manual_seed(5)
    shadow = {n_: torch.randn_like(p_) for n_, p_ in named}
    ck = {"controlnet": cn_s.state_dict(), "delta_encoder": de_s.state_dict(),
          "unet_lora": get_peft_model_state_dict(unet_s), "ema": shadow,
          "config": {"unet_lora_rank": 4}, "epoch": 100}
    sl = types.SimpleNamespace(unet_lora_rank=4, unet_unfreeze_up_blocks=False)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "base.pt")
        torch.save(ck, path)
        unet_t, cn_t = _tiny_nets(grounded=False, seed=22)
        out = comp.load_adapter_base(path, cn_t, unet_t, sl)
        ok = all(torch.equal(p_, shadow["controlnet." + n_]) for n_, p_ in cn_t.named_parameters())
        ok = ok and all(torch.equal(p_, shadow["unet." + n_]) for n_, p_ in unet_t.named_parameters()
                        if p_.requires_grad)
        ok = ok and all(torch.equal(v_, shadow["delta_encoder." + k_])
                        for k_, v_ in out["delta_encoder"].items())
        bad = dict(ck, ema={k_: v_ for i_, (k_, v_) in enumerate(shadow.items()) if i_})
        path2 = os.path.join(td, "bad.pt")
        torch.save(bad, path2)
        unet_u, cn_u = _tiny_nets(grounded=False, seed=23)
        try:
            comp.load_adapter_base(path2, cn_u, unet_u, sl)
            refused = False
        except SystemExit:
            refused = True
        del out
    check(names[8], ok and refused)


def test_region_fusion():
    """Region-fused sampling (10 Dec): the mask, the two exact limits of the
    sampler (mask all 1 = the object model's own sampler, all 0 = the scene
    model's, compositional or ControlNet), and the eval's alias names."""
    print("\nregion-fused sampling (fusion_mask / run_sample_fused / run_sample_paste / "
          "__fuse__ and __paste__ aliases)")
    import torch.nn.functional as F
    import pipeline2_provenance as pv
    A = 2
    box = torch.tensor([[[0.25, 0.25, 0.375, 0.5], [0.8, 0.8, 0.9, 0.9]]])
    ba = {"tgt_box": box, "n_actors": torch.tensor([1])}        # slot 2 is padding
    m = comp.fusion_mask(ba, (32, 32))
    cells = comp.actor_cell_map(ba, (32, 32))
    check("fusion_mask: (B,1,h,w) in [0,1], every cell of a box exactly 1",
          tuple(m.shape) == (1, 1, 32, 32) and float(m.min()) >= 0 and float(m.max()) <= 1
          and bool((m[cells > 0] == 1).all()))
    ys, xs = torch.nonzero(cells[0, 0], as_tuple=True)
    r = comp.FUSE_DILATE_CELLS + comp.FUSE_FEATHER_CELLS
    near = torch.zeros(32, 32, dtype=torch.bool)
    near[max(0, int(ys.min()) - r):int(ys.max()) + r + 1,
         max(0, int(xs.min()) - r):int(xs.max()) + r + 1] = True
    check("fusion_mask: 0 beyond dilate + feather cells, and on padded slots",
          bool((m[0, 0][~near] == 0).all()))
    check("fusion_mask: a soft edge (values strictly between 0 and 1)",
          bool(((m > 0) & (m < 1)).any()))
    none = comp.fusion_mask({"tgt_box": box, "n_actors": torch.tensor([0])}, (32, 32))
    check("fusion_mask: no actor = all 0 (the scene model alone)", float(none.abs().max()) == 0.0)
    try:
        comp.fusion_mask(ba, (32, 32), dilate=1, feather=2)
        refused = False
    except ValueError:
        refused = True
    check("fusion_mask refuses feather > dilate (the boxes would not stay 1)", refused)

    # names: <object run>__fuse__<scene run>
    obj, scn = "compositional_x_est_sft", "controlnet_alift_est_sft"
    fz = f"{obj}{pv.FUSE_SEP}{scn}"
    plan = {(a_, b_) for a_, b_, _f in pv.compare_plan(fz, [fz, obj, scn])}
    check("__fuse__ alias: split, accepted, paired with both runs it is made of",
          pv.split_fuse_alias(fz) == (obj, scn, "fuse") and pv.backend_name_ok(fz)
          and (fz, scn) in plan and (fz, obj) in plan
          and pv.backend_name_ok(f"{obj}{pv.FUSE_SEP}compositional_y_oa_est_sft")
          and pv.split_fuse_alias(obj) == (obj, None, None))
    check("__fuse__ alias refused: controlnet object, same run twice, nested, actor guidance, "
          "no-actor-token ablation",
          not any(pv.backend_name_ok(n_) for n_ in (
              f"{scn}{pv.FUSE_SEP}{obj}", f"{obj}{pv.FUSE_SEP}{obj}",
              f"{fz}{pv.FUSE_SEP}controlnet", f"{obj}__ag5{pv.FUSE_SEP}{scn}",
              f"compositional_abl_no_actor_tokens{pv.FUSE_SEP}{scn}",
              f"{obj}{pv.FUSE_SEP}")))
    pz = f"{obj}{pv.PASTE_SEP}{scn}"
    plan_p = {(a_, b_) for a_, b_, _f in pv.compare_plan(pz, [pz, fz, obj, scn])}
    check("__paste__ alias: split with mode paste, accepted, paired with both runs and the "
          "__fuse__ twin",
          pv.split_fuse_alias(pz) == (obj, scn, "paste") and pv.backend_name_ok(pz)
          and (pz, scn) in plan_p and (pz, obj) in plan_p and (pz, fz) in plan_p)
    check("__paste__ alias refused: controlnet object, same run twice, mixed or nested "
          "separators",
          not any(pv.backend_name_ok(n_) for n_ in (
              f"{scn}{pv.PASTE_SEP}{obj}", f"{obj}{pv.PASTE_SEP}{obj}",
              f"{pz}{pv.FUSE_SEP}controlnet", f"{fz}{pv.PASTE_SEP}controlnet",
              f"{obj}{pv.PASTE_SEP}")))
    try:
        pv.attach_scene_expert(None, "unused.pt", mode="mean")
        refused = False
    except SystemExit:
        refused = True
    check("attach_scene_expert refuses a mode other than fuse / paste, before loading", refused)

    # the paste variant's pixel matte: fusion_mask, bilinear, snapped to 0 / 1
    alpha = comp.paste_alpha(ba, (32, 32), (256, 256))
    inner = F.max_pool2d(1.0 - cells, 3, stride=1, padding=1) == 0       # 3x3 all box cells
    outer = F.max_pool2d(m, 3, stride=1, padding=1) == 0                 # 3x3 all mask 0
    up = lambda x: F.interpolate(x.float(), size=(256, 256), mode="nearest") > 0.5
    check("paste_alpha: (B,1,H,W) in [0,1]; exactly 1 inside the boxes, exactly 0 well "
          "outside the mask, soft between",
          tuple(alpha.shape) == (1, 1, 256, 256) and float(alpha.min()) >= 0
          and float(alpha.max()) <= 1 and bool(up(inner).any()) and bool(up(outer).any())
          and bool((alpha[up(inner)] == 1).all()) and bool((alpha[up(outer)] == 0).all())
          and bool(((alpha > 0) & (alpha < 1)).any()))

    if not REAL:
        for n_ in ("run_sample_fused mask 1 = object model", "run_sample_fused mask 0 = scene model",
                   "run_sample_fused default mask", "run_sample_fused runs one model at mask 0 / 1",
                   "run_sample_paste limits", "mask 0 with ControlNet = sample_novel_view"):
            skip(n_)
        return
    from diffusers import DDPMScheduler, AutoencoderKL
    c64 = p.Config(); c64.image_h = c64.image_w = 64
    sched = DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
    torch.manual_seed(2)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8, 8, 8),
                        down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4,
                        layers_per_block=1, norm_num_groups=8).eval()
    unc = comp.UncertaintyHead().eval()

    def bundle(seed):   # one autoencoder, uncertainty head and schedule: only the model differs
        slc = comp.SLConfig(grounded_tokens=True, cfg_null_image=True, max_actors=A)
        unet, controlnet = _tiny_nets(grounded=True, seed=seed)
        torch.manual_seed(seed)
        return dict(device=torch.device("cpu"), wd=torch.float32, slc=slc, cfg=c64,
                    composer=comp.SceneComposer(C, slc).eval(), controlnet=controlnet,
                    unet=unet, sched=sched, vae=vae, unc_head=unc)
    b1, b2 = bundle(1), bundle(7)
    assets = {"crops": torch.rand(1, A, 3, comp.CROP_RES, comp.CROP_RES),
              "class_id": torch.zeros(1, A, dtype=torch.long),
              "pose": torch.rand(1, A, comp.POSE_DIM), "tgt_uv": torch.rand(1, A, 2),
              "tgt_iz": torch.rand(1, A, 1), "rank": torch.zeros(1, A, dtype=torch.long),
              "n_actors": torch.tensor([1]),
              "tgt_box": torch.tensor([[[.1, .1, .5, .5], [.5, .5, .9, .9]]])}
    cond = torch.rand(1, cn.CONDITIONING_CHANNELS, 64, 64)
    dv = torch.randn(1, p.DELTA_DIM)
    gen = lambda: torch.Generator().manual_seed(0)
    ones, zeros = torch.ones(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)
    kw = dict(steps=3, guidance_scale=3.0)
    with torch.no_grad():
        ref1, lv1 = comp._run_sample(b1, cond, dv, assets, generator=gen(), **kw)
        ref2, _lv2 = comp._run_sample(b2, cond, dv, assets, generator=gen(), **kw)
        f1, flv = comp.run_sample_fused(b1, comp.guided_eps_fn(b2, cond, dv, assets, 3.0),
                                        cond, dv, assets, generator=gen(), mask=ones, **kw)
        f0, _ = comp.run_sample_fused(b1, comp.guided_eps_fn(b2, cond, dv, assets, 3.0),
                                      cond, dv, assets, generator=gen(), mask=zeros, **kw)
        fs, _ = comp.run_sample_fused(b1, comp.guided_eps_fn(b2, cond, dv, assets, 3.0),
                                      cond, dv, assets, generator=gen(), **kw)
    check("run_sample_fused, mask all 1 = the object model's own _run_sample, to the bit",
          torch.equal(f1, ref1) and torch.equal(flv, lv1))
    check("run_sample_fused, mask all 0 = the scene model's own _run_sample, to the bit",
          torch.equal(f0, ref2))
    check("run_sample_fused, the default (box) mask: finite and neither model alone",
          not torch.equal(ref1, ref2) and not torch.equal(fs, ref1)
          and not torch.equal(fs, ref2) and bool(torch.isfinite(fs).all()),
          f"|fused - obj| {float((fs - ref1).abs().max()):.3f}, "
          f"|fused - scene| {float((fs - ref2).abs().max()):.3f}")

    # mask all 1 / all 0: only one model runs (the paste variant's scene sample)
    calls = {"scene": 0, "obj": 0}
    scene_fn = comp.guided_eps_fn(b2, cond, dv, assets, 3.0)

    def counted_scene(li, t):
        calls["scene"] += 1
        return scene_fn(li, t)
    real_guided = comp.guided_eps_fn

    def counted_guided(*a_, **k_):
        f_ = real_guided(*a_, **k_)

        def g_(li, t):
            calls["obj"] += 1
            return f_(li, t)
        return g_
    comp.guided_eps_fn = counted_guided
    try:
        with torch.no_grad():
            comp.run_sample_fused(b1, counted_scene, cond, dv, assets, generator=gen(),
                                  mask=ones, **kw)
            n_scene_at_1, n_obj_at_1 = calls["scene"], calls["obj"]
            comp.run_sample_fused(b1, counted_scene, cond, dv, assets, generator=gen(),
                                  mask=zeros, **kw)
    finally:
        comp.guided_eps_fn = real_guided
    check("run_sample_fused runs one model at mask 0 / 1: the scene model never at 1, the "
          "object model never at 0",
          n_scene_at_1 == 0 and n_obj_at_1 == kw["steps"]
          and calls["obj"] == n_obj_at_1 and calls["scene"] == kw["steps"],
          f"at 1: scene {n_scene_at_1}, obj {n_obj_at_1}; at 0: scene {calls['scene']}, "
          f"obj {calls['obj'] - n_obj_at_1}")

    # pasted sampling: each model's own image where the matte is 1 / 0, to the bit
    # (a box in one corner, so the 8x8 latent grid has cells the mask leaves at 0)
    pa = dict(assets, tgt_box=torch.tensor([[[0.0, 0.0, 0.3, 0.3], [.5, .5, .9, .9]]]))
    with torch.no_grad():
        r1p, _ = comp._run_sample(b1, cond, dv, pa, generator=gen(), **kw)
        r2p, _ = comp._run_sample(b2, cond, dv, pa, generator=gen(), **kw)
        pp, plv = comp.run_sample_paste(b1, comp.guided_eps_fn(b2, cond, dv, pa, 3.0),
                                        cond, dv, pa, generator=gen(), **kw)
    ref1, ref2 = r1p, r2p
    a64 = comp.paste_alpha(pa, (8, 8), (64, 64)).expand_as(pp)
    one, zero, mid = a64 == 1, a64 == 0, (a64 > 0) & (a64 < 1)
    check("run_sample_paste: the object model's own image where the matte is 1, the scene "
          "model's where it is 0 (to the bit), a blend between, finite uncertainty",
          bool(one.any()) and bool(zero.any()) and bool(mid.any())
          and torch.equal(pp[one], ref1[one]) and torch.equal(pp[zero], ref2[zero])
          and bool(torch.isfinite(plv).all()),
          f"matte 1 on {float(one.float().mean()) * 100:.0f}%, 0 on "
          f"{float(zero.float().mean()) * 100:.0f}% of the pixels")

    # Sol decodes every model through the provenance decoder (bf16). Equal latents
    # must then give ControlNet's own pixels on the paste's scene side: its path
    # (bf16 conditioning, sample_novel_view's 8-bit conversion) and the
    # compositional one (fp32 conditioning, _generate_compositional's) agree.
    import tempfile
    import prov_decoder as pdm
    pdec = pdm.ProvenanceDecoder(vae, in_ch=pdm.COND_CH, obj_ref=True)
    with torch.no_grad():
        for prm in pdec.parameters():
            prm.add_(0.02 * torch.randn_like(prm))
    vae_cn, vae_ob = copy.deepcopy(vae).to(torch.bfloat16), copy.deepcopy(vae).to(torch.bfloat16)
    with tempfile.TemporaryDirectory() as td:
        pth = os.path.join(td, "pd.pt")
        torch.save({"state_dict": pdec.state_dict(), "in_ch": pdm.COND_CH, "obj_ref": True,
                    "tag": "test"}, pth)
        pdm.attach(vae_cn, pth, device=torch.device("cpu"))
        pdm.attach(vae_ob, pth, device=torch.device("cpu"))
    zl = torch.randn(1, 4, 8, 8).to(torch.bfloat16)
    with torch.no_grad():
        x_cn = pdm.decode_latents(vae_cn, zl, cond.to(torch.bfloat16)).float()
        u_cn = ((x_cn / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
                * 255).astype(np.uint8)[0]
        x_ob = pdm.decode_latents(vae_ob, zl.to(torch.bfloat16), cond).float().clamp(-1, 1)
        u_ob = np.clip((x_ob[0].detach().float().cpu().permute(1, 2, 0).numpy() + 1.0)
                       / 2.0 * 255.0, 0, 255).astype(np.uint8)
    check("with a bf16 provenance decoder, ControlNet's decode + 8-bit conversion and the "
          "compositional one give the same pixels from the same latents",
          np.array_equal(u_cn, u_ob) and 0 < int(u_ob.std()),
          f"{int(np.abs(u_cn.astype(int) - u_ob.astype(int)).max())} levels max")

    # a ControlNet scene model: mask all 0 = sample_novel_view (final latents)
    unet_c, cn_c = _tiny_nets(grounded=False, seed=3)
    delta_enc = cn.DeltaEncoder(C)
    with torch.no_grad():
        delta_enc.null_embed.normal_(0, 0.5)
    pb = pv.Bundle(backend="controlnet", vae=vae, unet=unet_c, controlnet=cn_c,
                   noise_scheduler=sched, device=torch.device("cpu"),
                   weight_dtype=torch.float32, autocast_ctx=None, cfg=c64,
                   guidance_scale=3.0, known_blend=0.0, epoch=0, delta_encoder=delta_enc)
    delta = pv.encode_move(p.CameraMove(yaw_right_deg=20.0), c64)
    seen = []
    real_decode = vae.decode

    def spy(z, *a, **k):
        seen.append(z.detach().clone())
        return real_decode(z, *a, **k)
    vae.decode = spy
    try:
        with torch.no_grad():
            cn.sample_novel_view(vae, unet_c, cn_c, delta_enc, sched, torch.device("cpu"),
                                 torch.float32, 64, 64, cond_image=cond, delta=delta,
                                 num_inference_steps=3, generator=gen(), guidance_scale=3.0)
            comp.run_sample_fused(b1, pv._controlnet_eps_fn(pb, cond, delta), cond, dv, assets,
                                  generator=gen(), mask=zeros, **kw)
    finally:
        del vae.decode
    check("mask all 0 with a ControlNet scene model = sample_novel_view's final latents, "
          "to the bit", len(seen) == 2 and torch.equal(seen[0], seen[1]),
          f"{float((seen[0] - seen[1]).abs().max()):.2e}" if len(seen) == 2 else f"{len(seen)} decodes")


def test_trainer_guards():
    print("\ntrainer guards")
    import inspect
    src = inspect.getsource(comp.CompositionalTrainer.__init__)
    check("the trainer has no real-photo stream or consistency terms left to refuse",
          "real_dir" not in src and "w_identity" not in src)
    src_l = inspect.getsource(comp.CompositionalTrainer.load_checkpoint)
    check("a resume may not switch grounded/grid/cfg_null_image/max_actors/adapter_base",
          all(k in src_l for k in ("grounded_tokens", "actor_tok_grid", "cfg_null_image",
                                   "max_actors", "actor_crop", "adapter_base")))


if __name__ == "__main__":
    print(f"real diffusers: {REAL}" + (f" (stubbed: {', '.join(STUBBED)})" if STUBBED else ""))
    for fn in (test_actor_region, test_target_box_and_flip, test_composer_and_encoder,
               test_lr_cn, test_anchor_parity, test_grad_probe, test_processor_and_unet,
               test_denoise_and_eps_predictor, test_trainer_paths_real, test_actor_training,
               test_init_from_and_pruned, test_object_adapter, test_region_fusion,
               test_trainer_guards):
        fn()
    print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
