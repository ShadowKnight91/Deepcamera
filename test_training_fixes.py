"""
Tests for the 2026-10-15 training-path fixes to the compositional backend
(the second review, after the parity / grounded-token work):

  1. mask_pad_tokens   padded actor slots masked out of the UNet + ControlNet
                       cross-attention. A masked sequence must give EXACTLY the
                       attention over the real tokens alone (tiny real networks);
                       without the mask the zero rows change the output.
  2. clip_heads_separately   the uncertainty head no longer shrinks the
                       generator's update inside one shared clip_grad_norm.
  3. nll_reuse_anchor  the NLL term decodes the anchor's own x0 (no second
                       forward), only rows that saw their conditioning.
  4. prefetch          batch building one step ahead (_prefetched): order,
                       errors, real overlap, nothing left running, timing logged.
  5. conditioning moved to the GPU once per step (CUDA only), and the parity
                       dropout mask working with it there.
  6. validate_every    validate() every N epochs and on the last.
  7. batched guidance  one doubled-batch call == two calls (sample() and
                       _run_sample), with grounded / pad-only regions tiled in
                       torch.cat order.
  8. best.pt           weights only; a resume from it still works.
  9. EMA               the fused _foreach update == the old per-tensor loop.

Networks are tiny (no SD weights). The network tests need the real diffusers
(Sol; locally the Python 3.13 install) and are SKIPPED otherwise; the CUDA
parts are skipped without a GPU.

Usage:  python test_training_fixes.py     exit 0 = all pass, 1 = a failure
"""
import contextlib
import inspect
import logging
import math
import os
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# test_parity_grounding installs the same package stubs (diffusers / accelerate
# / peft / trimesh when absent) and holds the tiny-network helpers reused here.
import test_parity_grounding as tpg           # noqa: E402

import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
import torch.nn as nn                         # noqa: E402

p, cn, comp = tpg.p, tpg.cn, tpg.comp
REAL, C = tpg.REAL, tpg.C
CUDA = torch.cuda.is_available()
FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def skip(name, why="needs the real diffusers"):
    print(f"  SKIP  {name}  [{why}]")


def _net_out(unet, controlnet, lat, ehs, cond, rk, t=500):
    tt = torch.full((lat.shape[0],), t)
    d, m = controlnet(lat, tt, encoder_hidden_states=ehs, controlnet_cond=cond,
                      return_dict=False, **rk)
    return unet(lat, tt, encoder_hidden_states=ehs, down_block_additional_residuals=d,
                mid_block_additional_residual=m, return_dict=False, **rk)[0]


# ─────────────────────────────────────────────────────────────────────────────
def test_pad_region():
    print("\n1a. pad-only ActorRegion + actor_region")
    valid = torch.tensor([[True, False, False], [True, True, False]])
    r = comp.ActorRegion(None, valid, n_pre=3, n_tok=2, lat_hw=(8, 8), pad_only=True)
    m = r.mask(64, "cpu")                                     # (2, 1, 64, 3 + 6)
    check("pad-only mask shape (B, 1, q, n_pre + A*n_tok)", tuple(m.shape) == (2, 1, 64, 9))
    check("bg / camera keys visible to every cell", bool(m[..., :3].all()))
    check("a valid actor's tokens are visible EVERYWHERE (no box)",
          bool(m[0, 0, :, 3:5].all()) and bool(m[1, 0, :, 3:7].all()))
    check("padded slots are visible NOWHERE",
          not m[0, 0, :, 5:].any() and not m[1, 0, :, 7:].any())
    check("works at any number of query cells (no box geometry)",
          tuple(r.mask(7, "cpu").shape) == (2, 1, 7, 9))
    check("n_keys from the slot count", r.n_keys == 9)
    try:
        comp.ActorRegion(None, valid, 3, 2, (8, 8))
        ok = False
    except ValueError:
        ok = True
    check("a box region without boxes is refused", ok)
    # tile (torch.cat order) vs expand (repeat_interleave): must differ on a
    # heterogeneous batch, or the batched-guidance test below would have no power
    t2, e2 = r.tile(2).mask(64, "cpu"), r.expand(4).mask(64, "cpu")
    check("tile(2) = the whole batch twice (b0, b1, b0, b1)",
          torch.equal(t2[2], m[0]) and torch.equal(t2[3], m[1]))
    check("...expand(4) interleaves (b0, b0, b1, b1) -- a different layout",
          torch.equal(e2[1], m[0]) and not torch.equal(t2[1], e2[1]))
    boxes = torch.rand(2, 3, 4)
    rb = comp.ActorRegion(boxes, valid, 3, 2, (8, 8), 0.0)
    check("tile carries the boxes too", torch.equal(rb.tile(3).boxes, boxes.repeat(3, 1, 1)))

    assets = {"n_actors": torch.tensor([1, 2])}
    check("actor_region: None with every switch off (old attention)",
          comp.actor_region(comp.SLConfig(max_actors=3), assets, (8, 8)) is None)
    sp = comp.SLConfig(mask_pad_tokens=True, max_actors=3, n_tok_actor=2)
    rp = comp.actor_region(sp, assets, (8, 8))
    check("mask_pad_tokens: a pad-only region, no tgt_box needed",
          rp is not None and rp.pad_only and rp.valid.tolist() == valid.tolist())
    check("...zero_actors / the no-token ablation make every slot padding",
          not comp.actor_region(sp, assets, (8, 8), zero_actors=True).valid.any()
          and not comp.actor_region(comp.SLConfig(mask_pad_tokens=True, max_actors=3,
                                                  abl_no_actor_tokens=True),
                                    assets, (8, 8)).valid.any())
    g = comp.actor_region(comp.SLConfig(grounded_tokens=True, mask_pad_tokens=True,
                                        max_actors=3, n_tok_actor=2),
                          {"n_actors": torch.tensor([1, 2]), "tgt_box": boxes}, (8, 8))
    check("grounded_tokens takes precedence (box region)", not g.pad_only)
    check("needs_attn_processor: grounded or pad masking",
          comp.needs_attn_processor(sp) and not comp.needs_attn_processor(comp.SLConfig())
          and comp.needs_attn_processor(comp.SLConfig(grounded_tokens=True)))
    rk = comp.region_kwargs(rp, 2)
    check("tile_region_kwargs: {} stays {}, a region is tiled",
          comp.tile_region_kwargs({}, 2) == {}
          and comp.tile_region_kwargs(rk, 2)["cross_attention_kwargs"]["region"]
          .valid.shape[0] == 4)


# ─────────────────────────────────────────────────────────────────────────────
def test_pad_mask_networks():
    print("\n1b. pad masking on tiny REAL UNet + ControlNet")
    if not REAL:
        skip("masked sequence == attention over the real tokens alone")
        return
    masked_u, masked_c = tpg._tiny_nets(grounded=True, seed=0)    # processors installed
    plain_u, plain_c = tpg._tiny_nets(grounded=False, seed=0)     # identical weights
    torch.manual_seed(11)
    n_pre, nt, A = 3, 3, 3
    B = 2
    n_act = [1, 2]
    ehs = torch.randn(B, n_pre + A * nt, C)
    for b, n in enumerate(n_act):
        ehs[b, n_pre + n * nt:] = 0.0                         # padding = zero rows (composer)
    lat = torch.randn(B, 4, 8, 8, generator=torch.Generator().manual_seed(3))
    cond = torch.rand(B, cn.CONDITIONING_CHANNELS, 64, 64, generator=torch.Generator().manual_seed(4))
    slc = comp.SLConfig(mask_pad_tokens=True, max_actors=A, n_tok_actor=nt)
    region = comp.actor_region(slc, {"n_actors": torch.tensor(n_act)}, (8, 8))
    rk = comp.region_kwargs(region, B)
    with torch.no_grad():
        o_mask = _net_out(masked_u, masked_c, lat, ehs, cond, rk)
        o_trunc = torch.cat([_net_out(plain_u, plain_c, lat[b:b + 1],
                                      ehs[b:b + 1, :n_pre + n * nt], cond[b:b + 1], {})
                             for b, n in enumerate(n_act)])
        o_plain = _net_out(plain_u, plain_c, lat, ehs, cond, {})
        ehs_pad = ehs.clone(); ehs_pad[0, n_pre + nt:] += 4.0       # change row 0's PADDING
        o_pad = _net_out(masked_u, masked_c, lat, ehs_pad, cond, rk)
        none_valid = comp.region_kwargs(comp.actor_region(
            slc, {"n_actors": torch.tensor([0, 0])}, (8, 8)), B)
        o_none = _net_out(masked_u, masked_c, lat, ehs, cond, none_valid)
        o_pre = torch.cat([_net_out(plain_u, plain_c, lat[b:b + 1], ehs[b:b + 1, :n_pre],
                                    cond[b:b + 1], {}) for b in range(B)])
    check("masked padded sequence == the same attention over ONLY the real tokens",
          torch.allclose(o_mask, o_trunc, atol=1e-5), f"{(o_mask - o_trunc).abs().max():.2e}")
    check("(the defect) unmasked zero padding CHANGES the output vs the real tokens alone",
          float((o_plain - o_trunc).abs().max()) > 1e-4, f"{(o_plain - o_trunc).abs().max():.2e}")
    check("masked: anything in a padded slot changes nothing",
          float((o_mask - o_pad).abs().max()) == 0.0)
    check("all slots padding (no-token ablation) == bg + camera tokens alone",
          torch.allclose(o_none, o_pre, atol=1e-5), f"{(o_none - o_pre).abs().max():.2e}")


def test_pad_mask_wiring():
    print("\n1c. pad masking reaches every forward the trainer runs")
    seen = []

    def _pred(latents, ehs, cond_img=None, t=None, noise=None, t_max=None, region=None):
        seen.append(region)
        z = torch.zeros_like(latents)
        return z, z.float(), z, torch.zeros(latents.shape[0]), torch.ones(latents.shape[0], 1, 1, 1)
    slc = comp.SLConfig(mask_pad_tokens=True, max_actors=2, n_tok_actor=3)
    assets = {"n_actors": torch.tensor([1, 2]), "crops": torch.zeros(2, 2, 3, 4, 4)}
    me = types.SimpleNamespace(
        slc=slc, cfg=p.Config(), device=torch.device("cpu"), weight_dtype=torch.float32,
        _pred=_pred, _compose=lambda *a, **k: torch.zeros(2, 3 + 6, C))
    me._region = types.MethodType(comp.CompositionalTrainer._region, me)
    lat = torch.zeros(2, 4, 8, 8)
    comp.CompositionalTrainer._identity_loss(me, lat, None, assets)
    check("identity term: a pad-only region with EVERY slot padding",
          seen[-1] is not None and seen[-1].pad_only and not seen[-1].valid.any())
    n0 = len(seen)
    comp.CompositionalTrainer._compose_loss(me, lat, None, assets)
    rs = seen[n0:]
    check("composition / inverse terms: the same pad-only region in all 4 forwards",
          len(rs) == 4 and all(r is not None and r.pad_only for r in rs)
          and rs[0].valid.tolist() == [[True, False], [True, True]])
    src = inspect.getsource(comp.CompositionalTrainer.__init__)
    check("trainer installs the processor under mask_pad_tokens and skips torch.compile",
          "mask_pad_tokens" in src and "needs_attn_processor(slc)" in src)
    check("_load_bundle installs it too (evaluation scores the trained attention)",
          "needs_attn_processor(slc)" in inspect.getsource(comp._load_bundle))
    check("a resume may not switch mask_pad_tokens",
          "mask_pad_tokens" in inspect.getsource(comp.CompositionalTrainer.load_checkpoint))
    if REAL:
        cfg64 = p.Config(); cfg64.image_h = cfg64.image_w = 64
        b = dict(device=torch.device("cpu"), wd=torch.float32, slc=slc, cfg=cfg64,
                 composer=comp.SceneComposer(C, slc).eval())
        a = {"crops": torch.rand(1, 2, 3, comp.CROP_RES, comp.CROP_RES),
             "class_id": torch.zeros(1, 2, dtype=torch.long), "pose": torch.rand(1, 2, comp.POSE_DIM),
             "tgt_uv": torch.rand(1, 2, 2), "tgt_iz": torch.rand(1, 2, 1),
             "rank": torch.zeros(1, 2, dtype=torch.long), "n_actors": torch.tensor([1])}
        _e, _u, _c, _cu, rk = comp._bundle_conditioning(b, torch.rand(1, 12, 64, 64),
                                                        torch.randn(1, p.DELTA_DIM), a)
        rr = rk.get("cross_attention_kwargs", {}).get("region")
        check("evaluation path (_bundle_conditioning): pad-only region from the checkpoint's slc",
              rr is not None and rr.pad_only and rr.valid.tolist() == [[True, False]])
    else:
        skip("evaluation path (_bundle_conditioning)")


# ─────────────────────────────────────────────────────────────────────────────
def _fake_epoch(slc, anchor, nll, *, pool=None, device=None, n_batches=4, build=None,
                gen_param=None, head_param=None, pre=None):
    """CompositionalTrainer.train_epoch on fakes, with REAL gradient clipping.
    `pre(me)` runs on the fake trainer just before the epoch."""
    g = gen_param if gen_param is not None else nn.Parameter(torch.ones(1))
    h = head_param if head_param is not None else nn.Parameter(torch.ones(1))
    gen = types.SimpleNamespace(train=lambda: None, parameters=lambda: [g])
    head = types.SimpleNamespace(train=lambda: None, parameters=lambda: [h])
    empty = types.SimpleNamespace(train=lambda: None, parameters=lambda: [])
    acc = types.SimpleNamespace(backward=lambda l: l.backward(),
                                clip_grad_norm_=lambda ps, n: torch.nn.utils.clip_grad_norm_(ps, n))
    steps = []

    def step():
        steps.append((None if g.grad is None else g.grad.clone(),
                      None if h.grad is None else h.grad.clone()))

    opt = types.SimpleNamespace(zero_grad=lambda: (setattr(g, "grad", None), setattr(h, "grad", None)),
                                step=step)
    noop = types.SimpleNamespace(step=lambda: None, update=lambda: None)
    batches = [{"src_rgb": torch.zeros(1, 3, 4, 4), "i": i} for i in range(n_batches)]
    me = types.SimpleNamespace(
        slc=slc, cfg=types.SimpleNamespace(d_update_every=1), smoke_steps=0,
        use_real=False, amodal_head=None, train_loader=batches,
        controlnet=gen, composer=empty, unc_head=head, unet=empty,
        unet_lora_params=[], unet_unfrozen_params=[],
        accelerator=acc, opt=opt, lr_sched=noop, ema=noop,
        _consistency_scale=lambda e: 1.0,
        _build_carla_batch=build or (lambda b: (None, None, None, {}, [f"n{b['i']}"])),
        _flip_aug=lambda c, t, d_, a_, s_, n: (c, t, d_, a_, s_, n),
        _check_latent_cache=lambda t, n, cond=None: 1.0,
        _anchor_loss=anchor, _nll_loss=nll)
    if pool is not None:
        me._prefetch_pool = pool
    if device is not None:
        me.device = device
    if pre is not None:
        pre(me)
    out = comp.CompositionalTrainer.train_epoch(me, 1)
    return out, steps, me


def test_separate_clip():
    print("\n2. clip_heads_separately")
    base = dict(w_identity=0.0, w_inverse=0.0, w_compose=0.0, heavy_every=1, w_nll=1.0,
                grad_probe_every=0)

    def run(sep):
        g, h = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
        anchor = lambda *a_, **k_: (g * 0.5).sum()          # generator grad 0.5 (< 1)
        nll = lambda *a_, **k_: (h * 100.0).sum()            # head grad 100
        out, steps, _ = _fake_epoch(comp.SLConfig(**base, clip_heads_separately=sep),
                                    anchor, nll, gen_param=g, head_param=h, n_batches=2)
        return out, steps
    out_j, st_j = run(False)
    out_s, st_s = run(True)
    gj, hj = st_j[0]
    gs, hs = st_s[0]
    check("joint clip (old): the head's gradient SHRINKS the generator's update",
          float(gj) < 0.01, f"generator grad {float(gj):.5f} (own 0.5)")
    check("separate: the generator keeps its own gradient untouched",
          abs(float(gs) - 0.5) < 1e-6, f"{float(gs):.5f}")
    check("separate: the head is clipped to 1.0 on its own", abs(float(hs) - 1.0) < 1e-5,
          f"{float(hs):.5f}")
    check("separate: the logged pre-clip norm is the generator's",
          abs(out_s["grad_norm_preclip"] - 0.5) < 1e-6 and out_s["grad_clip_frac"] == 0.0,
          f"{out_s['grad_norm_preclip']} vs joint {out_j['grad_norm_preclip']:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
def test_nll_reuse():
    print("\n3. nll_reuse_anchor")
    B = 4
    # (a) _anchor_loss records x0 + which rows saw their conditioning
    slc = comp.SLConfig(cfg_null_image=True, min_snr_gamma=0.0, cond_dropout_p=0.5)
    me, rec, cond, (pred, x0, eps, ac, lat) = tpg._fake_anchor_self(slc, B)
    torch.manual_seed(21)
    want_drop = torch.rand(B) < 0.5                           # the draw _anchor_loss makes
    torch.manual_seed(21)
    comp.CompositionalTrainer._anchor_loss(me, cond, torch.zeros(B, 3, 32, 32),
                                           torch.zeros(B, 7), {}, ["n"] * B)
    aux = getattr(me, "_anchor_aux", None)
    check("anchor stashes its one-step x0 (detached)",
          aux is not None and torch.equal(aux["x0"], x0.detach()) and not aux["x0"].requires_grad)
    check("parity: kept rows = the rows NOT dropped", aux["keep"].tolist() == (~want_drop).tolist(),
          f"{aux['keep'].tolist()} vs {(~want_drop).tolist()}")
    me2, _r, cond2, _ = tpg._fake_anchor_self(comp.SLConfig(), B)

    def null_compose(*a, **k):
        me2._last_compose_null = True
        return torch.ones(B, 5, C)
    me2._compose = null_compose
    comp.CompositionalTrainer._anchor_loss(me2, cond2, torch.zeros(B, 3, 32, 32),
                                           torch.zeros(B, 7), {}, ["n"] * B)
    check("legacy: a whole-batch null sequence keeps no row", not me2._anchor_aux["keep"].any())
    me3, _r3, cond3, _ = tpg._fake_anchor_self(slc, B)
    comp.CompositionalTrainer._anchor_loss(me3, cond3, torch.zeros(B, 3, 32, 32),
                                           torch.zeros(B, 7), {}, ["n"] * B, train=False)
    check("validation (train=False) stashes nothing", getattr(me3, "_anchor_aux", None) is None)

    # (b) _nll_loss decodes the stashed x0 of kept rows, no second forward
    calls = {"pred": 0, "decode": []}

    def _pred(*a, **k):
        calls["pred"] += 1
        z = torch.zeros(B, 4, 4, 4)
        return z, z, z, torch.zeros(B), torch.ones(B, 1, 1, 1)

    def _decode(x):
        calls["decode"].append(x.shape[0])
        return torch.nn.functional.interpolate(torch.tanh(x[:, :3]), size=(32, 32))
    keep = torch.tensor([True, False, True, True])
    nme = types.SimpleNamespace(
        slc=comp.SLConfig(nll_reuse_anchor=True), device=torch.device("cpu"),
        weight_dtype=torch.float32, unc_head=comp.UncertaintyHead(), _pred=_pred, _decode=_decode,
        _compose=lambda *a, **k: torch.zeros(B, 5, C), _region=lambda a, zero_actors=False: None,
        vae=None, vae_latent_cache=tpg._FakeCache({"tgt": torch.zeros(B, 4, 4, 4)}),
        _anchor_aux={"x0": torch.randn(B, 4, 4, 4), "keep": keep})
    args = (torch.rand(B, 12, 32, 32), torch.rand(B, 3, 32, 32) * 2 - 1, torch.randn(B, 7), {},
            ["n"] * B)
    l = comp.CompositionalTrainer._nll_loss(nme, *args)
    check("reuse: no second UNet + ControlNet forward", calls["pred"] == 0)
    check("reuse: decodes ONLY the kept rows (3 of 4)", calls["decode"] == [3], str(calls["decode"]))
    check("reuse: a finite loss that trains the head",
          torch.isfinite(l) and l.requires_grad)
    nme._anchor_aux = {"x0": torch.randn(B, 4, 4, 4), "keep": torch.zeros(B, dtype=torch.bool)}
    check("reuse: no row kept -> None (the step skips the term)",
          comp.CompositionalTrainer._nll_loss(nme, *args) is None)
    nme.slc = comp.SLConfig(nll_reuse_anchor=False)
    calls["decode"].clear()
    comp.CompositionalTrainer._nll_loss(nme, *args)
    check("--no_nll_reuse_anchor: the old separate forward, all rows",
          calls["pred"] == 1 and calls["decode"] == [B])

    # (c) train_epoch: a None NLL is skipped and not counted; the aux is per step
    #     (this fake anchor never sets it, so a stale one must not survive)
    seen, holder = [], {}
    g = nn.Parameter(torch.ones(1))

    def nll_(*a, **k):
        seen.append(holder["me"]._anchor_aux)
        return None

    def pre(me_):
        holder["me"] = me_
        me_._anchor_aux = "stale-from-an-earlier-step"
    out, _s, _me = _fake_epoch(comp.SLConfig(w_identity=0.0, w_inverse=0.0, w_compose=0.0,
                                             heavy_every=1, grad_probe_every=0),
                               lambda *a, **k: (g * 1.0).sum(), nll_, gen_param=g,
                               n_batches=3, pre=pre)
    check("train_epoch: NLL returning None is skipped, not counted",
          out.get("raw_nll", 0.0) == 0.0 and out["steps"] == 3)
    check("train_epoch: _anchor_aux is reset every step (no stale reuse)",
          seen == [None, None, None], str(seen))


# ─────────────────────────────────────────────────────────────────────────────
def test_prefetch():
    print("\n4. prefetch (_prefetched + train_epoch)")
    items = list(range(7))

    def build(x):
        if x == 3:
            raise ValueError("bad sample")
        return x * 10
    ser = list(comp._prefetched(items, build, None))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pre = list(comp._prefetched(items, build, pool))
    strip = lambda rows: [(b, raw, type(e).__name__ if e else None) for b, raw, _w, e in rows]
    check("same results, same order, raw batch paired with its build (serial == prefetched)",
          strip(ser) == strip(pre) and [r[1] for r in pre] == items, str(strip(pre)))
    check("a build error is handed back (built None), the rest carry on",
          strip(pre)[3] == (None, 3, "ValueError") and strip(pre)[4] == (40, 4, None))

    def slow(x):
        time.sleep(0.06)
        return x
    N = 8

    def consume(pool):
        t0 = time.perf_counter()
        waited = 0.0
        for _b, _r, w, _e in comp._prefetched(range(N), slow, pool):
            waited += w
            time.sleep(0.06)                      # the "GPU step"
        return time.perf_counter() - t0, waited
    t_ser, w_ser = consume(None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t_pre, w_pre = consume(pool)
    check("building overlaps the step: wall time well under the serial sum",
          t_pre < 0.75 * t_ser, f"{t_pre:.2f}s vs serial {t_ser:.2f}s")
    check("...and the loop rarely blocks on it", w_pre < 0.5 * w_ser,
          f"blocked {w_pre:.2f}s vs {w_ser:.2f}s")
    done = []

    def tracked(x):
        time.sleep(0.05)
        done.append(x)
        return x
    with ThreadPoolExecutor(max_workers=1) as pool:
        gen = comp._prefetched(range(5), tracked, pool)
        next(gen)
        gen.close()                               # what `break` in the loop does
        started = len(done)
    check("an abandoned loop waits for the build in flight (nothing left running)",
          started == 2, f"{done}")

    # train_epoch: serial and prefetched epochs agree; timing is reported
    def run(pool):
        g = nn.Parameter(torch.ones(1))
        k = {"i": 0}

        def anchor(*a, **kw):
            k["i"] += 1
            return (g * float(k["i"])).sum()
        out, steps, _ = _fake_epoch(comp.SLConfig(w_identity=0.0, w_inverse=0.0, w_compose=0.0,
                                                  w_nll=0.0, grad_probe_every=0),
                                    anchor, None, pool=pool, gen_param=g, n_batches=5)
        return out, [float(s[0]) for s in steps]
    o1, s1 = run(None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        o2, s2 = run(pool)
    check("train_epoch: prefetched == serial (same steps, same gradients)",
          s1 == s2 and o1["steps"] == o2["steps"] == 5, f"{s1} {s2}")
    check("timing reported: epoch / step / blocked-on-build minutes, peak GPU memory",
          all(k in o2 for k in ("epoch_minutes", "gpu_step_minutes", "build_wait_minutes",
                                "peak_gpu_gb")))
    check("trainer owns a one-worker pool by default; --no_prefetch turns it off",
          "ThreadPoolExecutor(max_workers=1) if prefetch else None"
          in inspect.getsource(comp.CompositionalTrainer.__init__))


# ─────────────────────────────────────────────────────────────────────────────
def test_cond_on_gpu():
    print("\n5. conditioning moved to the GPU once (CUDA)")
    if not CUDA:
        skip("cond / tgt on the GPU before the loss terms", "no CUDA device")
        return
    seen = {}

    def anchor(cond, tgt, *a, **k):
        seen["cond"], seen["tgt"] = cond.device.type, tgt.device.type
        return (nn.Parameter(torch.ones(1)) * 1.0).sum()
    build = lambda b: (torch.rand(2, 12, 8, 8), torch.rand(2, 3, 8, 8), torch.zeros(2, 7), {},
                       ["a", "b"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        _fake_epoch(comp.SLConfig(w_identity=0.0, w_inverse=0.0, w_compose=0.0, w_nll=0.0,
                                  grad_probe_every=0),
                    anchor, None, pool=pool, device=torch.device("cuda"), build=build,
                    n_batches=2)
    check("cond and tgt reach the loss terms on the GPU", seen == {"cond": "cuda", "tgt": "cuda"},
          str(seen))
    # the parity dropout mask (drawn on the CPU) with cond already on the GPU
    slc = comp.SLConfig(cfg_null_image=True, min_snr_gamma=0.0, cond_dropout_p=1.0)
    me, rec, cond, _ = tpg._fake_anchor_self(slc, 4)
    try:
        comp.CompositionalTrainer._anchor_loss(me, cond.cuda(), torch.zeros(4, 3, 32, 32),
                                               torch.zeros(4, 7), {}, ["n"] * 4)
        ok = rec["cond_img"].device.type == "cuda" and not rec["cond_img"].any()
    except RuntimeError as e:
        ok = False
        print("   ", e)
    check("parity dropout works with cond on the GPU (zero image, no device clash)", ok)


# ─────────────────────────────────────────────────────────────────────────────
def test_validate_every():
    print("\n6. validate_every")

    def run(slc, epochs=10, smoke=0):
        calls = {"val": [], "sampled": []}
        state = {"epoch": 0}

        def train_epoch(e):
            state["epoch"] = e
            return {k: 0.0 for k in ("train_total", "train_anchor", "train_pix", "train_percep",
                                     "train_ident", "train_equiv", "train_inv", "train_adv",
                                     "train_nll")} | {"steps": 1}

        def validate():
            calls["val"].append(state["epoch"])
            return {"val_anchor": 0.05, "val_psnr_x0_lowt": 26.0}

        def sampled():
            calls["sampled"].append(state["epoch"])
            return {"sampled_psnr": 18.0, "sampled_vggp": 1.9, "sampled_sharp": 1.1}
        tmp = tempfile.mkdtemp()
        me = types.SimpleNamespace(
            slc=slc, cfg=types.SimpleNamespace(num_epochs=epochs, save_every=5),
            smoke_steps=smoke, lr_origin_epoch=None, history=[], output_dir=Path(tmp),
            opt=types.SimpleNamespace(param_groups=[{"lr": 1e-4}]),
            ema=types.SimpleNamespace(apply=contextlib.nullcontext),
            _build_lr_sched=lambda *a, **k: None, train_epoch=train_epoch,
            validate=validate, _sampled_eval=sampled,
            maybe_save_best=lambda e, m: None, save_checkpoint=lambda e, m: None,
            save_sample_images=lambda e: None)
        comp.CompositionalTrainer.train(me, 1)
        return calls, me.history
    calls, hist = run(comp.SLConfig(validate_every=5))
    check("validate every 5 epochs and on the last (5, 10), not every epoch",
          calls["val"] == [5, 10], str(calls["val"]))
    check("the sampled eval keeps its own schedule (5, 10)", calls["sampled"] == [5, 10])
    check("skipped epochs log without val_anchor (no KeyError) and history stays complete",
          len(hist) == 10 and "val_anchor" not in hist[0] and "val_anchor" in hist[4])
    c7, _ = run(comp.SLConfig(validate_every=5), epochs=7)
    check("...the last epoch always validates (7 epochs -> 5, 7)", c7["val"] == [5, 7], str(c7["val"]))
    c1, _ = run(comp.SLConfig(validate_every=1), epochs=3)
    check("validate_every 1 = the old rule (every epoch)", c1["val"] == [1, 2, 3])
    cs, _ = run(comp.SLConfig(validate_every=5), epochs=3, smoke=3)
    check("a pre-flight always validates", cs["val"] == [1], str(cs["val"]))
    check("the default is 5 (the ControlNet baseline's --validate_every)",
          comp.SLConfig().validate_every == 5)


# ─────────────────────────────────────────────────────────────────────────────
def _assets(B, A, n_act):
    g = torch.Generator().manual_seed(9)
    return {"crops": torch.rand(B, A, 3, comp.CROP_RES, comp.CROP_RES, generator=g),
            "class_id": torch.zeros(B, A, dtype=torch.long),
            "pose": torch.rand(B, A, comp.POSE_DIM, generator=g),
            "tgt_uv": torch.rand(B, A, 2, generator=g), "tgt_iz": torch.rand(B, A, 1, generator=g),
            "rank": torch.zeros(B, A, dtype=torch.long), "n_actors": torch.tensor(n_act),
            "tgt_box": torch.tensor([[[.05, .1, .45, .7], [.5, .2, .95, .9]],
                                     [[.3, .3, .6, .6], [.0, .0, .2, .4]]])[:B]}


def test_batched_cfg():
    print("\n7. batched guidance == two passes")
    if not REAL:
        skip("_run_sample / sample(): cfg_batch True == False")
        return
    from diffusers import DDPMScheduler, AutoencoderKL
    c64 = p.Config(); c64.image_h = c64.image_w = 64
    sched = DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
    torch.manual_seed(2)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8, 8, 8), down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4, layers_per_block=1,
                        norm_num_groups=8).eval()
    A, B = 2, 2
    assets = _assets(B, A, [2, 1])
    cond = torch.rand(B, cn.CONDITIONING_CHANNELS, 64, 64, generator=torch.Generator().manual_seed(1))
    dv = torch.randn(B, p.DELTA_DIM, generator=torch.Generator().manual_seed(2))
    for label, kw in (("plain", {}), ("pad masking", {"mask_pad_tokens": True}),
                      ("grounded", {"grounded_tokens": True, "cfg_null_image": True})):
        slc = comp.SLConfig(max_actors=A, **kw)
        unet, controlnet = tpg._tiny_nets(grounded=comp.needs_attn_processor(slc), seed=5)
        torch.manual_seed(6)
        b = dict(device=torch.device("cpu"), wd=torch.float32, slc=slc, cfg=c64,
                 composer=comp.SceneComposer(C, slc).eval(), controlnet=controlnet, unet=unet,
                 sched=sched, vae=vae, unc_head=comp.UncertaintyHead().eval())
        outs = []
        for batch in (True, False):
            with torch.no_grad():
                img, _lv = comp._run_sample(b, cond, dv, assets, steps=3,
                                            generator=torch.Generator().manual_seed(0),
                                            guidance_scale=3.0, cfg_batch=batch)
            outs.append(img)
        d = float((outs[0] - outs[1]).abs().max())
        check(f"_run_sample, {label}: one doubled-batch call == two calls", d < 1e-4, f"{d:.2e}")

    # the trainer's own sample()
    from accelerate import Accelerator
    slc = comp.SLConfig(max_actors=A, mask_pad_tokens=True, cfg_null_image=True)
    unet, controlnet = tpg._tiny_nets(grounded=True, seed=7)
    me = types.SimpleNamespace(
        slc=slc, cfg=c64, device=torch.device("cpu"), weight_dtype=torch.float32,
        accelerator=Accelerator(cpu=True), composer=comp.SceneComposer(C, slc).eval(),
        controlnet=controlnet, unet=unet, vae=vae, unc_head=comp.UncertaintyHead().eval(),
        noise_scheduler=sched)
    for name in ("_compose", "_region", "_decode"):
        setattr(me, name, types.MethodType(getattr(comp.CompositionalTrainer, name), me))
    outs = []
    for batch in (True, False):
        img, _ = comp.CompositionalTrainer.sample(me, cond, dv, assets, steps=3,
                                                  generator=torch.Generator().manual_seed(0),
                                                  guidance_scale=3.0, cfg_batch=batch)
        outs.append(img)
    d = float((outs[0] - outs[1]).abs().max())
    check("trainer sample() (pad masking, zero-image null branch): batched == two calls",
          d < 1e-4, f"{d:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
def test_best_weights_only():
    print("\n8. best.pt without optimizer state")
    slc = comp.SLConfig()
    composer = comp.SceneComposer(C, slc)
    cnet, unc = nn.Linear(4, 4), comp.UncertaintyHead()
    unet = nn.Linear(2, 2)
    params = list(cnet.parameters()) + list(composer.parameters()) + list(unc.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    for q in params:
        q.grad = torch.randn_like(q) * 0.01
    opt.step()                                               # non-empty AdamW state
    ema = comp.EMA(params, 0.999)
    peft_get, peft_set = comp.get_peft_model_state_dict, comp.set_peft_model_state_dict
    comp.get_peft_model_state_dict = lambda m: {"w": torch.zeros(1)}
    comp.set_peft_model_state_dict = lambda m, sd: None
    try:
        me = types.SimpleNamespace(
            slc=slc, cfg=p.Config(), history=[{"epoch": 1}], _best_val=0.1,
            pretrained_model="x", controlnet=cnet, composer=composer, unc_head=unc, unet=unet,
            opt=opt, lr_sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), ema=ema,
            use_real=False, amodal_head=None, unet_unfrozen_names=[], device=torch.device("cpu"),
            accelerator=types.SimpleNamespace(unwrap_model=lambda m: m))
        me._unwrap = types.MethodType(comp.CompositionalTrainer._unwrap, me)
        full = comp.CompositionalTrainer._ckpt(me, 7, {})
        best = comp.CompositionalTrainer._ckpt(me, 7, {}, optimizer=False)
        check("numbered checkpoints keep the optimizer + LR state",
              "opt" in full and "lr_sched" in full and "weights_only" not in full)
        check("best.pt: no optimizer / LR state, marked weights_only, EMA + weights kept",
              "opt" not in best and "lr_sched" not in best and best.get("weights_only") is True
              and all(k in best for k in ("ema", "controlnet", "composer", "unc_head", "slc")))
        tmp = tempfile.mkdtemp()
        pf, pb = os.path.join(tmp, "full.pt"), os.path.join(tmp, "best.pt")
        torch.save(full, pf); torch.save(best, pb)
        check("...a fraction of the full file", os.path.getsize(pb) < 0.8 * os.path.getsize(pf),
              f"{os.path.getsize(pb)} vs {os.path.getsize(pf)} bytes")
        msgs = []
        h = logging.Handler(); h.emit = lambda r: msgs.append(r.getMessage())
        comp.log.addHandler(h)
        try:
            se = comp.CompositionalTrainer.load_checkpoint(me, pb)
        finally:
            comp.log.removeHandler(h)
        check("a resume from best.pt works (epoch 7 -> 8) and says the optimizer is fresh",
              se == 8 and any("no optimizer state" in m for m in msgs), str(se))
    finally:
        comp.get_peft_model_state_dict, comp.set_peft_model_state_dict = peft_get, peft_set
    check("maybe_save_best writes best.pt with optimizer=False",
          "optimizer=False" in inspect.getsource(comp.CompositionalTrainer.maybe_save_best))


# ─────────────────────────────────────────────────────────────────────────────
def test_ema_foreach():
    print("\n9. fused EMA update")
    torch.manual_seed(0)
    ps = [nn.Parameter(torch.randn(5, 3)), nn.Parameter(torch.randn(7)),
          nn.Parameter(torch.randn(4, 4).to(torch.bfloat16))]
    ema = comp.EMA(ps, 0.99)
    ref = [p_.detach().clone().float() for p_ in ps]
    for _ in range(5):
        with torch.no_grad():
            for p_ in ps:
                p_.add_(torch.randn_like(p_) * 0.1)
        ema.update()
        for r_, p_ in zip(ref, ps):
            r_.mul_(0.99).add_(p_.detach().float(), alpha=0.01)
    check("fused update == the per-tensor loop (fp32 and bf16 params, 5 steps)",
          all(torch.allclose(a, b, atol=1e-6) for a, b in zip(ema.shadow, ref)))
    check("shadow stays fp32", all(s.dtype == torch.float32 for s in ema.shadow))


def test_real_epoch():
    """The REAL train_epoch / _anchor_loss / _nll_loss / _flip_aug / _pred /
    _compose / _region on tiny real networks, two steps, with every new switch
    on (pad masking, separate clipping, NLL reuse, prefetch, cond moved to the
    device once) plus the parity rules -- on the GPU when there is one."""
    print("\n10. real train_epoch, tiny networks, every switch on")
    if not REAL:
        skip("real train_epoch integration")
        return
    from diffusers import DDPMScheduler, AutoencoderKL
    from accelerate import Accelerator
    dev = torch.device("cuda" if CUDA else "cpu")
    c64 = p.Config(); c64.image_h = c64.image_w = 64
    A, B = 2, 3
    slc = comp.SLConfig(max_actors=A, mask_pad_tokens=True, clip_heads_separately=True,
                        nll_reuse_anchor=True, cfg_null_image=True, w_recon=0.03,
                        anchor_weight_norm=True, min_snr_gamma=0.0, cond_dropout_p=0.3,
                        w_identity=0.0, w_inverse=0.0, w_compose=0.0, heavy_every=1,
                        w_nll=0.05, grad_probe_every=1, flip_aug_p=0.5)
    unet, controlnet = tpg._tiny_nets(grounded=True, seed=8)
    torch.manual_seed(9)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8, 8, 8), down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4, layers_per_block=1,
                        norm_num_groups=8).eval().to(dev)
    composer, unc = comp.SceneComposer(C, slc).to(dev), comp.UncertaintyHead().to(dev)
    unet, controlnet = unet.to(dev), controlnet.to(dev)
    lora = [q for q in unet.parameters() if q.requires_grad]
    trainable = list(controlnet.parameters()) + list(composer.parameters()) + list(unc.parameters()) + lora
    opt = torch.optim.AdamW(trainable, lr=1e-4)

    class Cache:
        def encode(self, vae_, imgs, names, space):
            g = torch.Generator().manual_seed(len(space))
            return torch.randn(imgs.shape[0], 4, 8, 8, generator=g).to(imgs.device, imgs.dtype)
    assets = _assets(B, A, [2, 1, 0]) | {"inst_id": torch.zeros(B, A, dtype=torch.long)}
    assets["tgt_box"] = torch.cat([assets["tgt_box"], assets["tgt_box"][:1]])

    def build(raw):
        g = torch.Generator().manual_seed(raw["i"])
        cond = torch.rand(B, cn.CONDITIONING_CHANNELS, 64, 64, generator=g)
        cond[:, 3] = (cond[:, 3] > 0.6).float()
        return (cond, torch.rand(B, 3, 64, 64, generator=g) * 2 - 1,
                torch.randn(B, p.DELTA_DIM, generator=g), {k: v.clone() for k, v in assets.items()},
                [f"s{raw['i']}_{j}" for j in range(B)])
    ema = comp.EMA(trainable, 0.9)
    before = [s.clone() for s in ema.shadow]
    with ThreadPoolExecutor(max_workers=1) as pool:
        me = types.SimpleNamespace(
            slc=slc, cfg=c64, device=dev, weight_dtype=torch.float32, smoke_steps=0,
            accelerator=Accelerator(cpu=not CUDA), composer=composer, controlnet=controlnet,
            unet=unet, vae=vae, unc_head=unc, amodal_head=None, use_real=False,
            noise_scheduler=DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085,
                                          beta_end=0.012),
            vae_latent_cache=Cache(), unet_lora_params=lora, unet_unfrozen_params=[],
            opt=opt, lr_sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), ema=ema,
            train_loader=[{"i": i, "src_rgb": torch.rand(B, 3, 64, 64) * 2 - 1} for i in range(2)],
            _prefetch_pool=pool, _build_carla_batch=build,
            _check_latent_cache=lambda t, n, cond=None: 1.0)
        for name in ("_compose", "_pred", "_region", "_decode", "_anchor_loss", "_nll_loss",
                     "_flip_aug", "_consistency_scale"):
            setattr(me, name, types.MethodType(getattr(comp.CompositionalTrainer, name), me))
        out = comp.CompositionalTrainer.train_epoch(me, 1)
    fin = lambda k: k in out and math.isfinite(out[k])
    check(f"two real steps on {dev.type}: anchor, recon and NLL all ran, finite",
          out["steps"] == 2 and fin("raw_anchor") and fin("raw_recon") and fin("raw_nll")
          and out["raw_nll"] != 0.0, f"anchor {out.get('raw_anchor')} nll {out.get('raw_nll')}")
    check("gradient table + generator pre-clip norm logged",
          "gnorm_anchor" in out and "gnorm_nll" in out and fin("grad_norm_preclip"))
    check("timing logged", all(fin(k) for k in ("epoch_minutes", "gpu_step_minutes",
                                                 "build_wait_minutes")))
    check("the weights moved (EMA shadow updated)",
          any(not torch.equal(a, b) for a, b in zip(before, ema.shadow)))


def test_sbatch():
    print("\nsbatch")
    src = Path(HERE, "pipeline2_compositional.sbatch").read_text()
    block = src[src.index("RECIPE_ARGS=(--unet_lora_rank 128"):]
    block = block[:block.index(")")]
    check("RECIPE=parity turns on --mask_pad_tokens and --clip_heads_separately",
          "--mask_pad_tokens" in block and "--clip_heads_separately" in block)
    # The required-files list is a multi-line `for f in ... ; do`: read the
    # whole list rather than one line of it (job 66430715 failed this check
    # when two files were appended and `; do` moved to the next line).
    req = src[src.index("== required source files present"):]
    req = req[req.index("for f in"):req.index("; do")]
    check("this test file is required and runs in the pre-flight",
          ("test_training_fixes.py" in req.split()) and ("python test_training_fixes.py" in src))


if __name__ == "__main__":
    print(f"real diffusers: {REAL} | CUDA: {CUDA}")
    for fn in (test_pad_region, test_pad_mask_networks, test_pad_mask_wiring, test_separate_clip,
               test_nll_reuse, test_prefetch, test_cond_on_gpu, test_validate_every,
               test_batched_cfg, test_best_weights_only, test_ema_foreach, test_real_epoch,
               test_sbatch):
        try:
            fn()
        except Exception as e:                     # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} raised {type(e).__name__}: {e}", False)
    print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
