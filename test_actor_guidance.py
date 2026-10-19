"""
Tests for the 2026-10-19 method-only lever in the compositional backend:

  C1  actor-stream dropout (SLConfig.actor_dropout_p) in _anchor_loss
        * p = 0: the loss is bit-identical to the old path (same RNG stream,
          the assets passed through untouched);
        * p = 1 (CFG dropout off): the composer's actor rows are exactly 0 and
          the region masks every actor key, under pad masking AND grounded tokens;
        * abl_no_actor_tokens: inert -- loss and torch RNG state as at p = 0;
        * validate() (train=False) never drops;
        * it composes with the per-sample CFG dropout (cfg_null_image);
        * the trainer refuses it without cfg_null_image + attention masking, and
          a resume may not change it.
  C2  three-branch actor guidance in CompositionalTrainer.sample and _run_sample
        eps = e_u + g (e_noactor - e_u) + g_a (e_c - e_noactor)
        * actor_guidance None / == g / under the ablation = the two-branch
          sampler bit for bit; with CFG off (g <= 1) it is the g = 1 limit
          e_noactor + g_a (e_c - e_noactor) -- two branches, continuous at g = 1;
        * the three-branch path forced with g_a == g matches two-branch (1e-4);
        * a batch without actors gives the two-branch result for any g_a, and in
          a mixed batch only the rows with actors move;
        * the batched region masks every actor key of the middle (no-actor) third,
          rows in order (every row has its own boxes);
        * the trainer's and the bundle's samplers agree (shared helpers);
        * _sampled_eval's second score (sampled_eval_actor_guidance) leaves the
          standard score -- and so best.pt -- untouched, runs at the standard
          pass's cfg scale and steps, and is skipped (with one warning) where
          the lever is inert; the sample grid labels only what was applied.
  plus the SLConfig fields' round trip through a checkpoint's slc dict (an old
  slc without them loads with the defaults) and the CLI.

When backup_pre_adrop/pipeline2_compositional.py (the file before this change)
sits next to this test, p = 0 and actor_guidance=None are also compared against
it bit for bit; otherwise that comparison is skipped (printed).

Networks are tiny (no SD weights); they need the real diffusers (Sol; locally
the Python 3.13 install) and are SKIPPED otherwise. CPU, about a minute.

Usage:  python test_actor_guidance.py     exit 0 = all pass, 1 = a failure
"""
import importlib.util
import inspect
import logging
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# test_parity_grounding installs the same package stubs (diffusers / accelerate
# / peft / trimesh when absent) and holds the tiny-network helpers reused here.
import test_parity_grounding as tpg           # noqa: E402

import torch                                  # noqa: E402

p, cn, comp = tpg.p, tpg.cn, tpg.comp
REAL, C = tpg.REAL, tpg.C
FAILS = []
TMP = tempfile.mkdtemp(prefix="test_actor_guidance_")     # removed at exit


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def skip(name, why="needs the real diffusers"):
    print(f"  SKIP  {name}  [{why}]")


def _old_module():
    """The compositional module from before this change, if a copy is beside
    the test (backup_pre_adrop/), for the bit-for-bit comparisons."""
    path = os.path.join(HERE, "backup_pre_adrop", "pipeline2_compositional.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("_comp_pre_adrop", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OLD = None


def _assets(B, A, n_act, seed=9):
    g = torch.Generator().manual_seed(seed)
    # Row b takes the box list rolled by b: every row has its own boxes, so a
    # batched region with its rows in the wrong order cannot pass (2026-10-19
    # review: with one box set for every row, tgt_box order went untested).
    box3 = torch.tensor([[.05, .1, .45, .7], [.5, .2, .95, .9], [.3, .3, .6, .6]])
    boxes = torch.stack([box3.roll(-b, 0)[:A] for b in range(B)])
    return {"crops": torch.rand(B, A, 3, comp.CROP_RES, comp.CROP_RES, generator=g),
            "class_id": torch.zeros(B, A, dtype=torch.long),
            "pose": torch.rand(B, A, comp.POSE_DIM, generator=g),
            "tgt_uv": torch.rand(B, A, 2, generator=g), "tgt_iz": torch.rand(B, A, 1, generator=g),
            "rank": torch.arange(A)[None].expand(B, -1).clone(),
            "n_actors": torch.tensor(n_act), "tgt_box": boxes}


class _LogCap(logging.Handler):
    """Collect the compositional module's log messages (INFO and up)."""
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.msgs = []

    def emit(self, record):
        self.msgs.append((record.levelno, record.getMessage()))

    def __enter__(self):
        self._lvl = comp.log.level
        comp.log.setLevel(logging.INFO)
        comp.log.addHandler(self)
        return self

    def __exit__(self, *exc):
        comp.log.removeHandler(self)
        comp.log.setLevel(self._lvl)


# Two masked layouts the lever is meant for (RECIPE=parity, GROUNDED=0 / 1).
A = 2


def _slc(kind, **kw):
    base = dict(cfg_null_image=True, min_snr_gamma=0.0, max_actors=A,
                w_identity=0.0, w_inverse=0.0, w_compose=0.0)
    if kind == "pad_only":
        base.update(mask_pad_tokens=True, w_recon=0.03, anchor_weight_norm=True)
    else:
        base.update(grounded_tokens=True, actor_tok_grid=2, n_tok_actor=4)
    base.update(kw)
    return comp.SLConfig(**base)


def _n_pre(slc):
    return slc.n_tok_bg + slc.n_tok_delta


# ─────────────────────────────────────────────────────────────────────────────
def test_slconfig_and_cli():
    print("\nSLConfig fields, checkpoint round trip, CLI")
    d = comp.SLConfig()
    check("defaults: actor_dropout_p 0, sample_actor_guidance None, "
          "sampled_eval_actor_guidance 0 (every existing run unchanged)",
          d.actor_dropout_p == 0.0 and d.sample_actor_guidance is None
          and d.sampled_eval_actor_guidance == 0.0)
    new = comp.SLConfig(actor_dropout_p=0.1, sample_actor_guidance=5.0,
                        sampled_eval_actor_guidance=4.0, cfg_null_image=True,
                        mask_pad_tokens=True)
    path = os.path.join(TMP, "slc_ck.pt")
    torch.save({"slc": new.__dict__}, path)
    ck = torch.load(path, map_location="cpu")
    # the two filters the module uses to rebuild an SLConfig from ck["slc"]
    r1 = comp.SLConfig(**{k: v for k, v in ck["slc"].items()
                          if k in comp.SLConfig.__dataclass_fields__})
    r2 = comp.SLConfig(**{k: v for k, v in ck["slc"].items() if k in comp.SLConfig().__dict__})
    check("the new fields round-trip through a saved / loaded ck['slc']",
          r1 == new and r2 == new and r1.sample_actor_guidance == 5.0
          and r1.actor_dropout_p == 0.1 and r1.sampled_eval_actor_guidance == 4.0)
    old = {k: v for k, v in comp.SLConfig().__dict__.items()
           if k not in ("actor_dropout_p", "sample_actor_guidance", "sampled_eval_actor_guidance")}
    r3 = comp.SLConfig(**{k: v for k, v in old.items() if k in comp.SLConfig.__dataclass_fields__})
    check("an old slc without them loads with the defaults",
          r3.actor_dropout_p == 0.0 and r3.sample_actor_guidance is None
          and r3.sampled_eval_actor_guidance == 0.0 and r3 == comp.SLConfig())
    argv = sys.argv
    try:
        sys.argv = ["x", "train", "--data_dir", "d", "--actor_dropout_p", "0.1",
                    "--sample_actor_guidance", "4", "--sampled_eval_actor_guidance", "5"]
        a = comp.parse_args()
        sys.argv = ["x", "train", "--data_dir", "d"]
        a0 = comp.parse_args()
    finally:
        sys.argv = argv
    check("CLI: --actor_dropout_p / --sample_actor_guidance / --sampled_eval_actor_guidance",
          a.actor_dropout_p == 0.1 and a.sample_actor_guidance == 4.0
          and a.sampled_eval_actor_guidance == 5.0)
    check("...all default None (SLConfig's defaults stand)",
          a0.actor_dropout_p is None and a0.sample_actor_guidance is None
          and a0.sampled_eval_actor_guidance is None)
    src = inspect.getsource(comp.main)
    check("main copies all three onto slc (the setattr list)",
          all(f'"{k}"' in src for k in ("actor_dropout_p", "sample_actor_guidance",
                                         "sampled_eval_actor_guidance")))
    sig = inspect.signature
    check("_run_sample and trainer.sample take actor_guidance, default None",
          sig(comp._run_sample).parameters["actor_guidance"].default is None
          and sig(comp.CompositionalTrainer.sample).parameters["actor_guidance"].default is None)


# ─────────────────────────────────────────────────────────────────────────────
def test_guards():
    print("\nactor_dropout_p guards (trainer __init__, resume)")

    def refused(slc, needle=""):
        try:
            comp.check_actor_dropout(slc)
            return False
        except SystemExit as e:
            return needle in str(e)
    check("p = 0 always passes", not refused(comp.SLConfig()))
    check("p > 0 without cfg_null_image is refused (and says so)",
          refused(comp.SLConfig(actor_dropout_p=0.1, mask_pad_tokens=True), "--cfg_null_image"))
    check("p > 0 without attention masking is refused (and says so)",
          refused(comp.SLConfig(actor_dropout_p=0.1, cfg_null_image=True), "--mask_pad_tokens"))
    check("p > 0 with cfg_null_image + mask_pad_tokens passes",
          not refused(comp.SLConfig(actor_dropout_p=0.1, cfg_null_image=True,
                                    mask_pad_tokens=True)))
    check("p > 0 with cfg_null_image + grounded_tokens passes",
          not refused(comp.SLConfig(actor_dropout_p=0.1, cfg_null_image=True,
                                    grounded_tokens=True)))
    check("p outside [0, 1] is refused",
          refused(comp.SLConfig(actor_dropout_p=1.5, cfg_null_image=True, mask_pad_tokens=True))
          and refused(comp.SLConfig(actor_dropout_p=-0.1, cfg_null_image=True,
                                    mask_pad_tokens=True)))
    src = inspect.getsource(comp.CompositionalTrainer.__init__)
    check("the trainer runs the guard before loading SD",
          "check_actor_dropout(slc)" in src
          and src.index("check_actor_dropout(slc)") < src.index("load_frozen_sd("))

    # resume: a different actor_dropout_p is refused, an equal one passes the guard
    par = dict(cfg_null_image=True, mask_pad_tokens=True)

    def resume(ck_slc, run_slc):
        path = os.path.join(TMP, "resume_ck.pt")
        torch.save({"slc": ck_slc}, path)
        me = types.SimpleNamespace(device="cpu", slc=run_slc)
        try:
            comp.CompositionalTrainer.load_checkpoint(me, path)
        except SystemExit as e:
            return str(e)
        except (AttributeError, KeyError):
            return ""            # got past every guard (a fake has no weights to load)
        return ""
    m1 = resume(comp.SLConfig(actor_dropout_p=0.1, **par).__dict__, comp.SLConfig(**par))
    check("resume: dropping --actor_dropout_p is refused", "actor_dropout_p" in m1, m1[:90])
    m2 = resume(comp.SLConfig(**par).__dict__, comp.SLConfig(actor_dropout_p=0.2, **par))
    check("resume: adding a different --actor_dropout_p is refused", "actor_dropout_p" in m2, m2[:90])
    old = {k: v for k, v in comp.SLConfig(**par).__dict__.items() if k != "actor_dropout_p"}
    m3 = resume(old, comp.SLConfig(actor_dropout_p=0.1, **par))
    check("resume: an old checkpoint (no field = 0) + p > 0 is refused", "actor_dropout_p" in m3)
    m4 = resume(old, comp.SLConfig(**par))
    check("resume: an old checkpoint + p = 0 passes the guard", m4 == "", m4[:90])
    m5 = resume(comp.SLConfig(actor_dropout_p=0.1, **par).__dict__,
                comp.SLConfig(actor_dropout_p=0.1, **par))
    check("resume: the same p passes the guard", m5 == "", m5[:90])


# ─────────────────────────────────────────────────────────────────────────────
def _helpers():
    from diffusers import DDPMScheduler, AutoencoderKL
    from accelerate import Accelerator
    c64 = p.Config(); c64.image_h = c64.image_w = 64
    sched = DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
    torch.manual_seed(2)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8, 8, 8),
                        down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4,
                        layers_per_block=1, norm_num_groups=8).eval()
    return c64, sched, vae, Accelerator(cpu=True)


def _trainer_me(slc, mod=None, seed=4):
    """A trainer stand-in with the REAL _compose / _pred / _region / _decode
    (of `mod`, default this module) on tiny real networks."""
    mod = mod or comp
    c64, sched, vae, acc = _HELP
    unet, controlnet = tpg._tiny_nets(grounded=comp.needs_attn_processor(slc), seed=seed)
    torch.manual_seed(seed + 1)
    B = 8
    lat = {"tgt": torch.randn(B, 4, 8, 8), "coarse": torch.randn(B, 4, 8, 8)}
    me = types.SimpleNamespace(
        slc=slc, cfg=c64, device=torch.device("cpu"), weight_dtype=torch.float32,
        accelerator=acc, composer=comp.SceneComposer(C, slc).eval(),
        controlnet=controlnet, unet=unet, vae=vae, unc_head=comp.UncertaintyHead().eval(),
        noise_scheduler=sched, vae_latent_cache=tpg._FakeCache(lat), smoke_steps=0)
    for name in ("_compose", "_pred", "_region", "_decode"):
        setattr(me, name, types.MethodType(getattr(mod.CompositionalTrainer, name), me))
    return me


def _record(me):
    """Wrap me._pred / me._region to record what the networks are given."""
    rec = {"regions": []}
    pred0, region0 = me._pred, me._region

    def _pred(latents, ehs, cond_img=None, **k):
        rec["ehs"], rec["cond_img"], rec["region"] = ehs.detach().clone(), cond_img, k.get("region")
        return pred0(latents, ehs, cond_img=cond_img, **k)

    def _region(assets, zero_actors=False):
        rec["regions"].append(assets)
        return region0(assets, zero_actors=zero_actors)
    me._pred, me._region = _pred, _region
    return rec


def _loss(me, cond, tgt, dv, assets, train=True, fn=None, seed=11):
    torch.manual_seed(seed)
    fn = fn or comp.CompositionalTrainer._anchor_loss
    out = fn(me, cond, tgt, dv, assets, [f"n{i}" for i in range(cond.shape[0])], train=train)
    out = out if isinstance(out, tuple) else (out,)
    return tuple(o.detach() for o in out), torch.get_rng_state()


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


def _batch(B, n_act):
    cond = torch.rand(B, cn.CONDITIONING_CHANNELS, 64, 64, generator=torch.Generator().manual_seed(1))
    cond[:, 3] = (torch.rand(B, 64, 64, generator=torch.Generator().manual_seed(3)) > 0.6).float()
    tgt = torch.rand(B, 3, 64, 64, generator=torch.Generator().manual_seed(4)) * 2 - 1
    dv = torch.randn(B, p.DELTA_DIM, generator=torch.Generator().manual_seed(2))
    return cond, tgt, dv, _assets(B, A, n_act)


def test_actor_dropout_real():
    print("\nC1: actor-stream dropout in _anchor_loss (tiny real UNet + ControlNet)")
    if not REAL:
        skip("actor dropout on real networks")
        return
    B = 4
    cond, tgt, dv, assets = _batch(B, [2, 1, 2, 0])
    for kind in ("pad_only", "grounded"):
        slc0 = _slc(kind, cond_dropout_p=0.5)
        me = _trainer_me(slc0)
        n_pre = _n_pre(slc0)
        # (1) p = 0 is the old path
        rec = _record(me)
        l0, s0 = _loss(me, cond, tgt, dv, assets)
        check(f"{kind}: p = 0 hands the batch's assets through untouched (no copy)",
              all(r is assets for r in rec["regions"]) and me._last_actor_drop_frac is None)
        me.slc = types.SimpleNamespace(**{k: v for k, v in slc0.__dict__.items()
                                          if k != "actor_dropout_p"})
        l_old, s_old = _loss(me, cond, tgt, dv, assets)
        me.slc = slc0
        check(f"{kind}: p = 0 == an slc without the field (what every old checkpoint "
              f"restores to): loss and RNG state bit-identical",
              _same(l0, l_old) and torch.equal(s0, s_old))
        if OLD is not None:
            me_o = _trainer_me(slc0, mod=OLD)
            l_ref, s_ref = _loss(me_o, cond, tgt, dv, assets,
                                 fn=OLD.CompositionalTrainer._anchor_loss)
            check(f"{kind}: p = 0 == the pre-change _anchor_loss, bit for bit",
                  _same(l0, l_ref) and torch.equal(s0, s_ref),
                  f"{[float(x) for x in l0]} vs {[float(x) for x in l_ref]}")
        # (2) p = 1, CFG dropout off: every actor row zero and masked
        me.slc = _slc(kind, cond_dropout_p=0.0, actor_dropout_p=1.0)
        rec = _record(me)
        _loss(me, cond, tgt, dv, assets)
        e, rg = rec["ehs"], rec["region"]
        check(f"{kind}: p = 1 -> the composer's actor rows are exactly 0 "
              f"(bg / camera rows are not)",
              float(e[:, n_pre:].abs().max()) == 0.0
              and float(e[:, :n_pre].abs().amax(-1).min()) > 0)
        m64, m16 = rg.mask(64, "cpu"), rg.mask(16, "cpu")
        check(f"{kind}: p = 1 -> ActorRegion.mask(...)[..., n_pre:] all False (q = 64 and 16)",
              not m64[..., n_pre:].any() and not m16[..., n_pre:].any()
              and bool(m64[..., :n_pre].all()))
        check(f"{kind}: p = 1 -> the ControlNet image is kept (not the null rule)",
              torch.equal(rec["cond_img"], cond))
        check(f"{kind}: p = 1 -> drop fraction 1 recorded, no row counted as having seen "
              f"its conditioning (NLL reuse)",
              me._last_actor_drop_frac == 1.0 and not me._anchor_aux["keep"].any())
        check(f"{kind}: ...the caller's assets are not modified",
              assets["n_actors"].tolist() == [2, 1, 2, 0])
        me.slc = _slc(kind, cond_dropout_p=0.0)
        rec = _record(me)
        _loss(me, cond, tgt, dv, assets)
        check(f"{kind}: (sanity) p = 0: real actors' keys are visible",
              bool(rec["region"].mask(64, "cpu")[..., n_pre:].any()))
        # (3) inert under the no-token ablation: no random draw at all
        la, sa = _loss(_with(me, _slc(kind, cond_dropout_p=0.5, actor_dropout_p=0.5,
                                      abl_no_actor_tokens=True)), cond, tgt, dv, assets)
        fa = me._last_actor_drop_frac
        lb, sb = _loss(_with(me, _slc(kind, cond_dropout_p=0.5, abl_no_actor_tokens=True)),
                       cond, tgt, dv, assets)
        check(f"{kind}: abl_no_actor_tokens: p = 0.5 gives the p = 0 loss AND torch RNG state",
              _same(la, lb) and torch.equal(sa, sb) and fa is None)
        # (4) validation never drops
        lv1, sv1 = _loss(_with(me, _slc(kind, cond_dropout_p=0.5, actor_dropout_p=1.0)),
                         cond, tgt, dv, assets, train=False)
        fv = me._last_actor_drop_frac
        lv0, sv0 = _loss(_with(me, _slc(kind, cond_dropout_p=0.5)), cond, tgt, dv, assets,
                         train=False)
        check(f"{kind}: train=False: p = 1 gives the p = 0 loss and RNG state (no drop)",
              _same(lv1, lv0) and torch.equal(sv1, sv0) and fv is None)


def _with(me, slc):
    me.slc = me.composer.slc = slc         # the trainer's composer shares its slc
    return me


def test_dropout_with_cfg_and_validate():
    print("\nC1: actor dropout + per-sample CFG dropout; validate()")
    if not REAL:
        skip("actor dropout with CFG dropout / validate() on real networks")
        return
    B = 8
    for seed in range(200):           # a seed where all four (actor, CFG) cases occur
        g = torch.Generator().manual_seed(seed)
        a_, d_ = torch.rand(B, generator=g) < 0.5, torch.rand(B, generator=g) < 0.5
        if all(bool(((a_ == x) & (d_ == y)).any()) for x in (True, False) for y in (True, False)):
            break
    cond, tgt, dv, assets = _batch(B, [2, 1, 2, 2, 1, 2, 2, 1])
    for kind in ("pad_only", "grounded"):
        slc = _slc(kind, cond_dropout_p=0.5, actor_dropout_p=0.5)
        me = _trainer_me(slc, seed=6)
        rec = _record(me)
        torch.manual_seed(seed)
        out = comp.CompositionalTrainer._anchor_loss(me, cond, tgt, dv, assets,
                                                     [f"n{i}" for i in range(B)])
        n_pre = _n_pre(slc)
        torch.manual_seed(seed)
        adrop, drop = torch.rand(B) < 0.5, torch.rand(B) < 0.5        # the order _anchor_loss draws
        e, ci, mk = rec["ehs"], rec["cond_img"], rec["region"].mask(64, "cpu")
        null = me.composer.null_token.detach().reshape(-1)
        both_null = bool((e[drop] == null).all()) and not ci[drop].any()
        a_only = adrop & ~drop
        neither = ~adrop & ~drop
        check(f"{kind}: CFG-dropped rows get the null sequence + zero image (whether or not "
              f"their actors were dropped too)", both_null)
        check(f"{kind}: actor-only-dropped rows keep the image, actor rows 0, actor keys masked",
              torch.equal(ci[a_only], cond[a_only]) and float(e[a_only][:, n_pre:].abs().max()) == 0
              and not mk[a_only][..., n_pre:].any())
        check(f"{kind}: untouched rows keep image, actors and visible actor keys",
              torch.equal(ci[neither], cond[neither])
              and float(e[neither][:, n_pre:].abs().max()) > 0
              and all(bool(mk[i][..., n_pre:].any()) for i in neither.nonzero().flatten().tolist()))
        check(f"{kind}: NLL reuse counts only rows that saw ALL their conditioning",
              torch.equal(me._anchor_aux["keep"], neither))
        check(f"{kind}: drop fraction logged = the rows drawn",
              abs(me._last_actor_drop_frac - float(adrop.float().mean())) < 1e-9)
        check(f"{kind}: a finite loss",
              all(bool(torch.isfinite(o)) for o in (out if isinstance(out, tuple) else (out,))))

    # validate(): the real method, p = 1 -> nothing dropped anywhere
    slc = _slc("pad_only", cond_dropout_p=0.5, actor_dropout_p=1.0)
    me = _trainer_me(slc, seed=6)
    me._anchor_loss = types.MethodType(comp.CompositionalTrainer._anchor_loss, me)
    batch4 = _batch(4, [2, 1, 2, 0])
    me.val_loader = [None]
    me._build_carla_batch = lambda b: batch4 + (["v0", "v1", "v2", "v3"],)
    rec = _record(me)
    torch.manual_seed(5)
    v1 = comp.CompositionalTrainer.validate(me)
    s1 = torch.get_rng_state()
    seen = [r["n_actors"].tolist() for r in rec["regions"]]
    me.slc = _slc("pad_only", cond_dropout_p=0.5)
    torch.manual_seed(5)
    v0 = comp.CompositionalTrainer.validate(me)
    check("validate() with p = 1: every region / composer call sees the real n_actors",
          seen and all(s == [2, 1, 2, 0] for s in seen), str(seen))
    check("validate() with p = 1 == p = 0 (val_anchor, psnr, RNG state)",
          v1 == v0 and torch.equal(s1, torch.get_rng_state()), f"{v1} vs {v0}")


# ─────────────────────────────────────────────────────────────────────────────
def test_three_branch_regions():
    print("\nC2: three_branch_inputs -- the batched region [cond | no-actor | uncond]")
    B = 3
    assets = _assets(B, A, [2, 1, 0])
    check("the rows carry distinct boxes (so row order is tested)",
          not torch.equal(assets["tgt_box"][0], assets["tgt_box"][1])
          and not torch.equal(assets["tgt_box"][1], assets["tgt_box"][2]))
    for kind in ("pad_only", "grounded"):
        slc = _slc(kind)
        n_pre = _n_pre(slc)
        a3, rk3 = comp.three_branch_inputs(slc, assets, (8, 8), B)
        r3 = rk3["cross_attention_kwargs"]["region"]
        base = comp.actor_region(slc, assets, (8, 8))
        for q in (64, 16):
            m3, mb = r3.mask(q, "cpu"), base.mask(q, "cpu")
            ok = (m3.shape[0] == 3 * B and not m3[B:2 * B, ..., n_pre:].any()
                  and bool(m3[B:2 * B, ..., :n_pre].all())
                  and torch.equal(m3[:B], mb) and torch.equal(m3[2 * B:], mb))
            check(f"{kind}, q={q}: middle third masks EVERY actor key; cond and uncond "
                  f"thirds = the cond region (as tile(2))", ok)
        check(f"{kind}: n_actors [n | 0 | n]{', tgt_box repeated' if kind == 'grounded' else ''}",
              a3["n_actors"].tolist() == [2, 1, 0, 0, 0, 0, 2, 1, 0]
              and torch.equal(a3["tgt_box"], assets["tgt_box"].repeat(3, 1, 1)))
        check(f"{kind}: the caller's assets are not modified", assets["n_actors"].tolist() == [2, 1, 0])
        a2, rk2 = comp.three_branch_inputs(slc, assets, (8, 8), B, with_uncond=False)
        ok2 = a2["n_actors"].tolist() == [2, 1, 0, 0, 0, 0]
        for q in (64, 16):
            m2, mb = rk2["cross_attention_kwargs"]["region"].mask(q, "cpu"), base.mask(q, "cpu")
            ok2 = ok2 and (m2.shape[0] == 2 * B and torch.equal(m2[:B], mb)
                           and not m2[B:, ..., n_pre:].any())
        check(f"{kind}: with_uncond=False (CFG off): 2B rows [cond | no-actor], q = 64 and 16", ok2)
    check("no masking (old checkpoints): no region kwargs, as before",
          comp.three_branch_inputs(comp.SLConfig(max_actors=A), assets, (8, 8), B)[1] == {})
    e = [torch.full((2,), v) for v in (3.0, 2.0, 1.0)]
    check("actor_guided_eps = e_u + g (e_a0 - e_u) + g_a (e_c - e_a0)",
          torch.allclose(comp.actor_guided_eps(*e, 4.0, 6.0), torch.full((2,), 1.0 + 4 * 1 + 6 * 1)))
    lim = comp.actor_guided_eps(e[0], e[1], None, 1.0, 6.0)
    check("CFG off (e_u None): e_a0 + g_a (e_c - e_a0) = the full formula at g = 1",
          torch.allclose(lim, torch.full((2,), 2.0 + 6 * 1))
          and torch.allclose(lim, comp.actor_guided_eps(*e, 1.0, 6.0)))
    u = comp.use_actor_guidance
    s = comp.SLConfig()
    abl = comp.SLConfig(abl_no_actor_tokens=True)
    check("use_actor_guidance: g_a given, g_a != g, an actor stream; with CFG off (g <= 1) "
          "also g_a != 1 (the g = 1 limit)",
          u(s, 3.0, 5.0) and not u(s, 3.0, None) and not u(s, 3.0, 3.0)
          and u(s, 1.0, 5.0) and u(s, 1.0, 0.0) and not u(s, 1.0, 1.0) and not u(s, 1.0, None)
          and not u(s, 0.5, 1.0) and not u(s, 0.5, 0.5)
          and not u(abl, 3.0, 5.0) and not u(abl, 1.0, 5.0))


# ─────────────────────────────────────────────────────────────────────────────
def _bundle(slc, seed=5):
    c64, sched, vae, _acc = _HELP
    unet, controlnet = tpg._tiny_nets(grounded=comp.needs_attn_processor(slc), seed=seed)
    calls = []

    class Rec(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, *a, **k):
            calls.append(a[0].shape[0])
            return self.m(*a, **k)
    torch.manual_seed(seed + 1)
    b = dict(device=torch.device("cpu"), wd=torch.float32, slc=slc, cfg=c64,
             composer=comp.SceneComposer(C, slc).eval(), controlnet=Rec(controlnet), unet=unet,
             sched=sched, vae=vae, unc_head=comp.UncertaintyHead().eval())
    return b, calls


def _rs(b, cond, dv, assets, fn=None, guidance_scale=3.0, **kw):
    fn = fn or comp._run_sample
    with torch.no_grad():
        img, _ = fn(b, cond, dv, assets, steps=3, generator=torch.Generator().manual_seed(0),
                    guidance_scale=guidance_scale, **kw)
    return img


def _ts(me, cond, dv, assets, guidance_scale=3.0, **kw):
    img, _ = comp.CompositionalTrainer.sample(me, cond, dv, assets, steps=3,
                                              generator=torch.Generator().manual_seed(0),
                                              guidance_scale=guidance_scale, **kw)
    return img


def _forced(fn):
    """Run fn with the three-branch path forced on (even for g_a == g)."""
    real = comp.use_actor_guidance
    comp.use_actor_guidance = lambda *a, **k: True
    try:
        return fn()
    finally:
        comp.use_actor_guidance = real


def test_samplers_real():
    print("\nC2: three-branch actor guidance in _run_sample and trainer.sample (tiny real nets)")
    if not REAL:
        skip("three-branch samplers on real networks")
        return
    mx = lambda a, b: float((a - b).abs().max())
    for kind in ("pad_only", "grounded"):
        slc = _slc(kind)
        b, calls = _bundle(slc)
        cond, _tgt, dv, assets = _batch(2, [2, 1])
        base = _rs(b, cond, dv, assets)
        check(f"{kind}: _run_sample actor_guidance None / == g / omitted: bit-identical",
              torch.equal(base, _rs(b, cond, dv, assets, actor_guidance=None))
              and torch.equal(base, _rs(b, cond, dv, assets, actor_guidance=3.0)))
        if OLD is not None:
            check(f"{kind}: _run_sample (actor_guidance None) == the pre-change _run_sample, "
                  f"bit for bit", torch.equal(base, _rs(b, cond, dv, assets, fn=OLD._run_sample)))
            seq = _rs(b, cond, dv, assets, cfg_batch=False)
            check(f"{kind}: ...and cfg_batch=False too",
                  torch.equal(seq, _rs(b, cond, dv, assets, fn=OLD._run_sample, cfg_batch=False)))
        # CFG off (g = 1): the g = 1 limit e_a0 + g_a (e_c - e_a0), two branches
        with torch.no_grad():
            nocfg = comp._run_sample(b, cond, dv, assets, steps=3,
                                     generator=torch.Generator().manual_seed(0))[0]
        check(f"{kind}: no CFG: actor_guidance None / == g (1): bit-identical to the old call",
              torch.equal(nocfg, _rs(b, cond, dv, assets, guidance_scale=1.0))
              and torch.equal(nocfg, _rs(b, cond, dv, assets, guidance_scale=1.0,
                                         actor_guidance=None))
              and torch.equal(nocfg, _rs(b, cond, dv, assets, guidance_scale=1.0,
                                         actor_guidance=1.0)))
        del calls[:]
        a1 = _rs(b, cond, dv, assets, guidance_scale=1.0, actor_guidance=7.0)
        n_b1 = list(calls)
        del calls[:]
        a1s = _rs(b, cond, dv, assets, guidance_scale=1.0, actor_guidance=7.0, cfg_batch=False)
        n_s1 = list(calls)
        check(f"{kind}: no CFG + g_a: [cond, no-actor] only -- one call on 2B rows per step; "
              f"cfg_batch=False = two calls of B", n_b1 == [4] * 3 and n_s1 == [2] * 6,
              f"{n_b1} {n_s1}")
        check(f"{kind}: ...batched == sequential (1e-4), and g_a = 7 changes the image",
              mx(a1, a1s) < 1e-4 and mx(a1, nocfg) > 1e-5, f"{mx(a1, a1s):.2e} {mx(a1, nocfg):.2e}")
        near = _rs(b, cond, dv, assets, guidance_scale=1.0 + 1e-6, actor_guidance=7.0)
        check(f"{kind}: continuous at g = 1: g = 1 + 1e-6 (three branches) ~ g = 1 "
              f"(the limit, two branches), 1e-4", mx(near, a1) < 1e-4, f"{mx(near, a1):.2e}")
        f_b = _forced(lambda: _rs(b, cond, dv, assets, actor_guidance=3.0))
        f_s = _forced(lambda: _rs(b, cond, dv, assets, actor_guidance=3.0, cfg_batch=False))
        two_s = _rs(b, cond, dv, assets, cfg_batch=False)
        check(f"{kind}: forced three-branch with g_a == g == two-branch (batched, 1e-4)",
              mx(f_b, base) < 1e-4, f"{mx(f_b, base):.2e}")
        check(f"{kind}: ...and with cfg_batch=False (three sequential passes)",
              mx(f_s, two_s) < 1e-4, f"{mx(f_s, two_s):.2e}")
        del calls[:]
        g7 = _rs(b, cond, dv, assets, actor_guidance=7.0)
        n_b = list(calls)
        del calls[:]
        g7s = _rs(b, cond, dv, assets, actor_guidance=7.0, cfg_batch=False)
        n_s = list(calls)
        check(f"{kind}: batched three-branch = ONE call on 3B rows per step; cfg_batch=False = "
              f"three calls of B", n_b == [6] * 3 and n_s == [2] * 9, f"{n_b} {n_s}")
        check(f"{kind}: batched == sequential three-branch (1e-4)", mx(g7, g7s) < 1e-4,
              f"{mx(g7, g7s):.2e}")
        check(f"{kind}: g_a = 7 changes the image", mx(g7, base) > 1e-5, f"{mx(g7, base):.2e}")
        # no actors anywhere: the no-actor branch IS the conditional one
        cz, _t, dz, az = _batch(2, [0, 0])
        bz = _rs(b, cz, dz, az)
        check(f"{kind}: all n_actors == 0: three-branch (g_a = 7) == two-branch (1e-4)",
              mx(_rs(b, cz, dz, az, actor_guidance=7.0), bz) < 1e-4
              and torch.equal(_rs(b, cz, dz, az, actor_guidance=7.0, cfg_batch=False),
                              _rs(b, cz, dz, az, cfg_batch=False)))
        # mixed batch: only the row with actors moves
        cm, _t, dm, am = _batch(2, [0, 2])
        bm, gm = _rs(b, cm, dm, am), _rs(b, cm, dm, am, actor_guidance=7.0)
        check(f"{kind}: mixed batch: the n = 0 row equals two-branch, the n > 0 row moves",
              mx(gm[0], bm[0]) < 1e-4 and mx(gm[1], bm[1]) > 1e-5,
              f"{mx(gm[0], bm[0]):.2e} / {mx(gm[1], bm[1]):.2e}")
        # the ablation: no actor stream, nothing to guide
        sa = _slc(kind, abl_no_actor_tokens=True)
        ba, _c = _bundle(sa)
        check(f"{kind}: abl_no_actor_tokens: actor_guidance ignored, bit-identical (g = 3 and 1)",
              torch.equal(_rs(ba, cond, dv, assets), _rs(ba, cond, dv, assets, actor_guidance=7.0))
              and torch.equal(_rs(ba, cond, dv, assets, guidance_scale=1.0),
                              _rs(ba, cond, dv, assets, guidance_scale=1.0, actor_guidance=7.0)))

        # the trainer's own sample() -- same helpers, so it must agree with the bundle
        _c64, _sch, _vae, acc = _HELP
        me = types.SimpleNamespace(
            slc=slc, cfg=b["cfg"], device=torch.device("cpu"), weight_dtype=torch.float32,
            accelerator=acc, composer=b["composer"], controlnet=b["controlnet"], unet=b["unet"],
            vae=b["vae"], unc_head=b["unc_head"], noise_scheduler=b["sched"])
        for name in ("_compose", "_region", "_decode"):
            setattr(me, name, types.MethodType(getattr(comp.CompositionalTrainer, name), me))
        t_base = _ts(me, cond, dv, assets)
        check(f"{kind}: trainer.sample actor_guidance None / == g: bit-identical",
              torch.equal(t_base, _ts(me, cond, dv, assets, actor_guidance=None))
              and torch.equal(t_base, _ts(me, cond, dv, assets, actor_guidance=3.0)))
        if OLD is not None:
            me_o = types.SimpleNamespace(**vars(me))
            for name in ("_compose", "_region", "_decode"):
                setattr(me_o, name, types.MethodType(getattr(OLD.CompositionalTrainer, name), me_o))
            ref = OLD.CompositionalTrainer.sample(me_o, cond, dv, assets, steps=3,
                                                  generator=torch.Generator().manual_seed(0),
                                                  guidance_scale=3.0)[0]
            check(f"{kind}: trainer.sample (None) == the pre-change sample(), bit for bit",
                  torch.equal(t_base, ref))
        t7, t7s = (_ts(me, cond, dv, assets, actor_guidance=7.0),
                   _ts(me, cond, dv, assets, actor_guidance=7.0, cfg_batch=False))
        check(f"{kind}: trainer.sample three-branch == _run_sample three-branch (shared helpers)",
              mx(t7, g7) < 1e-5 and mx(t7s, g7s) < 1e-5, f"{mx(t7, g7):.2e} {mx(t7s, g7s):.2e}")
        tf = _forced(lambda: _ts(me, cond, dv, assets, actor_guidance=3.0))
        check(f"{kind}: trainer.sample forced three-branch with g_a == g == two-branch (1e-4)",
              mx(tf, t_base) < 1e-4, f"{mx(tf, t_base):.2e}")
        me.slc = sa
        check(f"{kind}: trainer.sample under abl_no_actor_tokens ignores actor_guidance",
              torch.equal(_ts(me, cond, dv, assets), _ts(me, cond, dv, assets, actor_guidance=7.0)))
        me.slc = slc
        check(f"{kind}: trainer.sample without CFG: actor_guidance 1 bit-identical to off",
              torch.equal(_ts(me, cond, dv, assets, guidance_scale=1.0),
                          _ts(me, cond, dv, assets, guidance_scale=1.0, actor_guidance=1.0)))
        del calls[:]                        # me.controlnet is the counting wrapper too
        t1 = _ts(me, cond, dv, assets, guidance_scale=1.0, actor_guidance=7.0)
        n_t1 = list(calls)
        del calls[:]
        t1s = _ts(me, cond, dv, assets, guidance_scale=1.0, actor_guidance=7.0, cfg_batch=False)
        n_t1s = list(calls)
        check(f"{kind}: trainer.sample without CFG + g_a = 7 == _run_sample's g = 1 limit "
              f"(batched and sequential, 1e-5), with the same calls ({n_t1} / {n_t1s})",
              mx(t1, a1) < 1e-5 and mx(t1s, a1s) < 1e-5 and n_t1 == n_b1 and n_t1s == n_s1,
              f"{mx(t1, a1):.2e} {mx(t1s, a1s):.2e}")


# ─────────────────────────────────────────────────────────────────────────────
def test_sampled_eval_second_score():
    print("\nC2: _sampled_eval's second score (sampled_eval_actor_guidance)")
    torch.manual_seed(1)
    batches = []
    for group in ("std", "large"):
        tgt = torch.rand(2, 3, 32, 32) * 2 - 1
        cond = torch.zeros(2, 12, 32, 32)
        cond[:, :3] = (tgt + 1) / 2
        batches.append((cond, tgt, torch.zeros(2, 7), {}, group))

    class Mod:
        def eval(self):
            return self

    def run(ag, g=3.0, abl=False, me_out=None):
        me = types.SimpleNamespace()
        me.slc = comp.SLConfig(abl_no_actor_tokens=abl)
        me.slc.sampled_eval_steps, me.slc.sample_guidance = 2, g
        me.slc.sampled_eval_actor_guidance = ag
        me.controlnet = me.composer = me.unc_head = me.unet = Mod()
        me.device = torch.device("cpu")
        me._sampled_eval_batch = batches
        me.percep = lambda a, b: (a - b).abs().mean()
        seen = []

        def sample(cond, delta_v, assets, steps, generator, guidance_scale, **kw):
            seen.append((kw.get("actor_guidance"), generator.initial_seed(), sorted(kw),
                         guidance_scale, steps))
            tgt = cond[:, :3] * 2 - 1
            scale = 0.05 if kw.get("actor_guidance") else 0.2
            noise = torch.randn(tgt.shape, generator=torch.Generator().manual_seed(7))
            return (tgt + scale * noise).clamp(-1, 1), None
        me.sample = sample
        if me_out is not None:
            me_out.append(me)
        return comp.CompositionalTrainer._sampled_eval(me), seen

    off, seen_off = run(0.0)
    on, seen_on = run(5.0)
    std_keys = list(off)
    check("off: one sampler call per batch, called exactly as before (no actor_guidance kwarg), "
          "no sampled_ag_* keys",
          [s[0] for s in seen_off] == [None, None] and all(s[2] == [] for s in seen_off)
          and not any(k.startswith("sampled_ag") for k in off))
    check("on: the standard score is IDENTICAL (best.pt unaffected)",
          all(on[k] == off[k] for k in std_keys), str({k: (off[k], on.get(k)) for k in std_keys}))
    check("on: a second call per batch with actor_guidance=5 and the SAME seed",
          [s[0] for s in seen_on] == [None, 5.0, None, 5.0]
          and len({s[1] for s in seen_on}) == 1 and seen_on[0][2] == [])
    check("on: ...at the standard call's guidance_scale and steps (only actor_guidance differs)",
          all(seen_on[i][3:] == seen_on[i + 1][3:] == (3.0, 2) for i in (0, 2))
          and all(s[3:] == (3.0, 2) for s in seen_off), str([s[3:] for s in seen_on]))
    want = [f"sampled_ag_{m}{s}" for m in ("psnr", "vggp", "sharp") for s in ("", "_std", "_large")]
    check("on: sampled_ag_psnr / vggp / sharp logged, with the std / large splits",
          all(k in on for k in want), str(sorted(k for k in on if k.startswith("sampled_ag"))))
    check("on: the second score is the actor-guided samples' (here closer to the target)",
          on["sampled_ag_psnr"] > on["sampled_psnr"] + 3,
          f"{on['sampled_ag_psnr']:.2f} vs {on['sampled_psnr']:.2f}")
    src = inspect.getsource(comp.CompositionalTrainer.maybe_save_best)
    check("best.pt still follows sampled_vggp / sampled_sharp only",
          "sampled_ag" not in src and '"sampled_vggp"' in src)

    # Inert settings (2026-10-19 review): no second pass, no sampled_ag_* -- it
    # would be the standard score under another name -- and one warning per run.
    for label, kw in (("abl_no_actor_tokens", dict(ag=5.0, abl=True)),
                      ("actor guidance == sample_guidance", dict(ag=3.0)),
                      ("CFG off with actor guidance 1", dict(ag=1.0, g=1.0))):
        mes = []
        with _LogCap() as cap:
            r1, s1 = run(me_out=mes, **kw)
            r2 = comp.CompositionalTrainer._sampled_eval(mes[0])
        warns = [m for lv, m in cap.msgs if lv >= logging.WARNING and "skipped" in m]
        check(f"inert ({label}): one sampler call per batch, no sampled_ag_*, the standard "
              f"score as with the lever off, warned once over two evals",
              [s[0] for s in s1] == [None] * 4            # 2 evals x 2 batches
              and not any(k.startswith("sampled_ag") for k in list(r1) + list(r2))
              and (kw.get("g", 3.0) != 3.0 or all(r1[k] == off[k] for k in std_keys))
              and len(warns) == 1, f"{[s[0] for s in s1]} {warns}")
    g1, seen_g1 = run(5.0, g=1.0)
    check("CFG off + actor guidance 5: the second pass runs (the g = 1 limit) at "
          "guidance_scale 1, and sampled_ag_* is logged",
          [s[0] for s in seen_g1] == [None, 5.0, None, 5.0]
          and all(s[3:] == (1.0, 2) for s in seen_g1) and "sampled_ag_psnr" in g1)

    # the sample grid: SLConfig.sample_actor_guidance reaches sample(), None = the old
    # call; the log names actor guidance only when it was applied
    for ag, abl, want_kw in ((None, False, []), (4.0, False, ["actor_guidance"]),
                             (4.0, True, ["actor_guidance"])):
        seen = []
        img = torch.zeros(1, 3, 16, 16)
        me = types.SimpleNamespace(
            output_dir=tempfile.mkdtemp(dir=TMP), device=torch.device("cpu"),
            slc=comp.SLConfig(sample_actor_guidance=ag, abl_no_actor_tokens=abl),
            val_loader=[{"src_rgb": torch.zeros(1, 3, 16, 16)}],
            _build_carla_batch=lambda b: (torch.zeros(1, 12, 16, 16), img, torch.zeros(1, 7),
                                          {"n_actors": torch.tensor([1])}, ["a"]))
        me.output_dir = Path(me.output_dir)

        def sample(cond, delta_v, assets, generator=None, guidance_scale=1.0, **kw):
            seen.append(kw)
            return img, torch.zeros(1, 1, 16, 16)
        me.sample = sample
        with _LogCap() as cap:
            comp.CompositionalTrainer.save_sample_images(me, 1, n=1)
        lbl = [m for _lv, m in cap.msgs if "sample grid rendered" in m]
        check(f"sample grid with sample_actor_guidance={ag}{' (ablation)' if abl else ''}: "
              f"sample() gets {want_kw or 'no extra kwarg'}",
              len(seen) == 1 and sorted(seen[0]) == want_kw
              and (ag is None or seen[0]["actor_guidance"] == ag))
        want_lbl = {None: "scale=3.0)", False: "scale=3.0, actor guidance 4)",
                    True: "scale=3.0; sample_actor_guidance 4 inert here, not applied)"}
        check(f"...and its log line says {'what' if ag is None else 'only what'} was applied",
              len(lbl) == 1 and lbl[0].endswith(want_lbl[None if ag is None else abl]), str(lbl))


# ─────────────────────────────────────────────────────────────────────────────
def test_train_epoch_logging():
    print("\ntrain_epoch: realised actor-drop fraction (only when the lever is on)")

    def run_epoch(fracs, p_a):
        w = torch.nn.Parameter(torch.ones(1))
        it = iter(fracs)
        me = types.SimpleNamespace()

        def anchor(*a_, **k_):
            me._last_actor_drop_frac = next(it)
            return (w * 2.0).sum()
        mod = types.SimpleNamespace(train=lambda: None, parameters=lambda: [w])
        empty = types.SimpleNamespace(train=lambda: None, parameters=lambda: [])
        acc = types.SimpleNamespace(backward=lambda l: l.backward(),
                                    clip_grad_norm_=lambda ps, n: torch.tensor(0.5))
        noop = types.SimpleNamespace(zero_grad=lambda: setattr(w, "grad", None),
                                     step=lambda: None, update=lambda: None)
        vars(me).update(
            slc=comp.SLConfig(w_identity=0.0, w_inverse=0.0, w_compose=0.0, w_nll=0.0,
                              grad_probe_every=0, actor_dropout_p=p_a),
            cfg=types.SimpleNamespace(d_update_every=1), smoke_steps=0,
            use_real=False, amodal_head=None,
            train_loader=[{"src_rgb": torch.zeros(1, 3, 4, 4)} for _ in fracs],
            controlnet=mod, composer=empty, unc_head=empty, unet=empty,
            unet_lora_params=[], unet_unfrozen_params=[],
            accelerator=acc, opt=noop, lr_sched=noop, ema=noop,
            _consistency_scale=lambda e: 1.0,
            _build_carla_batch=lambda b: (None, None, None, {}, ["n"]),
            _flip_aug=lambda c, t, d_, a_, s_, n: (c, t, d_, a_, s_, n),
            _check_latent_cache=lambda t, n, cond=None: 1.0, _anchor_loss=anchor)
        return comp.CompositionalTrainer.train_epoch(me, 1)
    on = run_epoch([0.25, 0.0, 0.5], 0.25)
    off = run_epoch([None, None, None], 0.0)
    check("on: train_actor_drop_frac = the mean of the steps' fractions",
          abs(on.get("train_actor_drop_frac", -1) - 0.25) < 1e-9, str(on.get("train_actor_drop_frac")))
    check("off: no new key in the epoch metrics (old training_history.json unchanged)",
          "train_actor_drop_frac" not in off)


if __name__ == "__main__":
    print(f"real diffusers: {REAL}" + (f" (stubbed: {', '.join(tpg.STUBBED)})" if tpg.STUBBED else ""))
    OLD = _old_module()
    print("pre-change copy: " + ("backup_pre_adrop/pipeline2_compositional.py (bit-for-bit "
                                 "comparisons ON)" if OLD is not None else
                                 "not present (bit-for-bit comparisons against it skipped)"))
    _HELP = _helpers() if REAL else None
    try:
        for fn in (test_slconfig_and_cli, test_guards, test_actor_dropout_real,
                   test_dropout_with_cfg_and_validate, test_three_branch_regions,
                   test_samplers_real, test_sampled_eval_second_score, test_train_epoch_logging):
            fn()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
