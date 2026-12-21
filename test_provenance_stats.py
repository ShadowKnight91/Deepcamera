"""
Tests for the 2026-10-19 additions to pipeline2_provenance.py:

  * C3 -- actor-token guidance plumbing: Bundle.actor_guidance reaches
    pcomp._run_sample (None as None), the loaders' warnings, the contract
    manifest requiring the parameter, the sweep's third axis, the CLI flags,
    the <name>__ag<value> backend alias, and a fake-Sol dry run of
    pipeline2_provenance.sbatch that resolves an alias to its checkpoint dir;
  * C4 -- seed-averaged evaluation: eval_all --seed (seed 0 == every earlier
    row, seed 1 differs only in generation-dependent fields), merge_seeds on
    synthetic and on real eval_all JSONs, its refusals, K=1 identity, compare
    on merged roots and its seed-aware intervals (2026-10-27), and the sbatch's
    EVAL_SEED / FIGURES / SWEEP switches;
  * C5 -- compare's statistics: the cluster bootstrap (wider under
    intra-frame correlation, == i.i.d. on singletons), Holm against a hand
    computation, the difference slope == slope_A - slope_B, the paired strata
    table on a case where only the large-delta tercile differs, P-LIFT_out /
    P-LIFT_in skipped on older rows, MDE80, and the unchanged legacy keys.

No GPU, no model download, no dataset: the network is stubbed exactly where
pipeline2_provenance's own selftest stubs it. diffusers / accelerate / peft /
trimesh are stubbed only when absent. Run from a directory that also holds the
tarball-only modules (amodal_data.py, ...) -- the gate's build dir.

Usage:  python test_provenance_stats.py     exit 0 = all pass, 1 = a failure
"""
import importlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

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
import pipeline2_provenance as pv             # noqa: E402
import pipeline2_compositional as pcomp       # noqa: E402
import cv2                                    # noqa: E402  (real, or the stub above)

logging.getLogger().setLevel(logging.WARNING)   # the commands log a lot at INFO

FAILS = []


def check(name, ok, detail=""):
    detail = str(detail) if detail and (not ok or len(str(detail)) <= 160) else ""
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def info(name, detail=""):
    print(f"  INFO  {name}" + (f"  [{detail}]" if detail else ""))


def raises(fn, exc=SystemExit):
    try:
        fn()
    except exc:
        return True
    return False


class _Capture(logging.Handler):
    """Collects the provenance module's warnings (or, given a level, more)
    during a block."""

    def __init__(self, level=logging.WARNING):
        super().__init__(level)
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())

    def __enter__(self):
        pv.log.addHandler(self)
        self._prop, pv.log.propagate = pv.log.propagate, False   # expected noise
        self._lvl = pv.log.level
        if self.level < pv.log.getEffectiveLevel():
            pv.log.setLevel(self.level)
        return self

    def __exit__(self, *a):
        pv.log.removeHandler(self)
        pv.log.propagate = self._prop
        pv.log.setLevel(self._lvl)


TMP = Path(tempfile.mkdtemp(prefix="prov_stats_"))

# One cheap synthetic scene, as pipeline2_provenance.selftest builds it.
CFG = pv.Config()
CFG.image_h = CFG.image_w = 256
CFG.align_iterations = 20
CFG.align_candidates = 2
H, W = CFG.image_h, CFG.image_w
_PARTS = None
_ASSETS = None


def parts_and_assets():
    global _PARTS, _ASSETS
    if _PARTS is None:
        _PARTS = pv.Pipeline2(refinement_model=None, cfg=CFG, device="cpu")
        _ASSETS = pv.scene_from_carla_batch(pv._synthetic_batch(CFG), 0, CFG, _PARTS)
    return _PARTS, _ASSETS


def stub_val_iter(_data_dir, _cfg, n, split="val"):
    parts, _ = parts_and_assets()
    for k in range(max(1, n)):
        yield pv._synthetic_batch(CFG, f"selftest{k}"), 0, parts


def controlnet_bundle(**kw):
    return pv.Bundle(backend="controlnet", ema_status="applied (stub)", vae=None, unet=None,
                     controlnet=None, delta_encoder=None, noise_scheduler=None,
                     device=torch.device("cpu"), weight_dtype=torch.float32,
                     autocast_ctx=None, cfg=CFG, guidance_scale=3.0, known_blend=0.0,
                     epoch=7, **kw)


def comp_bundle(actor_guidance=None, slc=None):
    return pv.Bundle(backend="compositional", ema_status="applied (stub)", vae=None,
                     unet=None, controlnet=None, noise_scheduler=None,
                     device=torch.device("cpu"), weight_dtype=torch.float32,
                     autocast_ctx=None, cfg=CFG, guidance_scale=3.0, known_blend=0.0,
                     epoch=7, composer=object(), unc_head=object(),
                     slc=slc or pcomp.SLConfig(),
                     comp_bundle={"renderer": pv.CoarseRenderer(CFG), "cfg": CFG},
                     actor_guidance=actor_guidance)


class RunSampleSpy:
    """Stands in for pcomp._run_sample with the REAL return contract
    ((B,3,H,W) float in [-1,1] + logvar), recording every call's kwargs.
    Its output depends on actor_guidance, so sweep cells really differ."""

    def __init__(self):
        self.calls = []

    def __call__(self, _b, cond, _d, _assets, steps=24, generator=None,
                 guidance_scale=1.0, known_blend=0.0, cfg_batch=True, actor_guidance=None):
        self.calls.append({"guidance_scale": guidance_scale, "actor_guidance": actor_guidance,
                           "steps": steps, "has_generator": generator is not None})
        B = cond.shape[0]
        level = 0.0 if actor_guidance is None else min(0.9, 0.1 * actor_guidance)
        return torch.full((B, 3, H, W), level), torch.full((B, 1, H, W), -2.0)


class swap_run_sample:
    def __init__(self, fn):
        self.fn = fn

    def __enter__(self):
        self.real = pcomp._run_sample
        pcomp._run_sample = self.fn
        return self.fn

    def __exit__(self, *a):
        pcomp._run_sample = self.real


# ─────────────────────────────────────────────────────────────────────────────
#  C3 -- actor guidance plumbing
# ─────────────────────────────────────────────────────────────────────────────
def test_contracts():
    print("\nC3: check_contracts requires _run_sample(actor_guidance=...)")
    import inspect
    entry = [e for e in pv.CONTRACT_MANIFEST
             if e[0] == "pipeline2_compositional" and e[1] == "_run_sample"]
    check("the manifest lists actor_guidance among _run_sample's params",
          len(entry) == 1 and "actor_guidance" in entry[0][3], str(entry))

    def old(b, cond, delta_v, assets, steps=24, generator=None,
            guidance_scale: float = 1.0, known_blend: float = 0.0, cfg_batch: bool = True):
        return None

    def new(b, cond, delta_v, assets, steps=24, generator=None,
            guidance_scale: float = 1.0, known_blend: float = 0.0, cfg_batch: bool = True,
            actor_guidance=None):
        return None
    real_has = "actor_guidance" in inspect.signature(pcomp._run_sample).parameters
    with swap_run_sample(old), _Capture():
        rc_old = pv.check_contracts(verbose=False)
    with swap_run_sample(new), _Capture():
        rc_new = pv.check_contracts(verbose=False)
    check("check_contracts FAILS against a _run_sample without actor_guidance", rc_old == 1)
    check("...and passes against one that has it (everything else as on disk)", rc_new == 0)
    if real_has:
        check("the real pipeline2_compositional passes check_contracts",
              pv.check_contracts(verbose=False) == 0)
    else:
        info("pipeline2_compositional._run_sample here has no actor_guidance yet -- "
             "check_contracts will refuse it until the trainer change lands")


def test_bundle_reaches_run_sample():
    print("\nC3: Bundle.actor_guidance reaches pcomp._run_sample")
    _parts, assets = parts_and_assets()
    move = pv.SELFTEST_MOVE_2
    coarse, hole, _i, _s, seg = pv.render_provenance(assets, move)
    spy = RunSampleSpy()
    with swap_run_sample(spy):
        img5, _u = pv.generate_view_full(comp_bundle(5.0), assets, coarse, hole, seg, move,
                                         num_inference_steps=2)
        imgN, _u = pv.generate_view_full(comp_bundle(None), assets, coarse, hole, seg, move,
                                         num_inference_steps=2)
    check("actor_guidance=5 reaches _run_sample as 5",
          spy.calls[0]["actor_guidance"] == 5.0, str(spy.calls[:1]))
    check("actor_guidance=None reaches it explicitly as None",
          len(spy.calls) == 2 and "actor_guidance" in spy.calls[1]
          and spy.calls[1]["actor_guidance"] is None, str(spy.calls[1:]))
    check("...beside the usual guidance_scale and a seeded generator",
          spy.calls[0]["guidance_scale"] == 3.0 and spy.calls[0]["has_generator"])
    check("output still normalised to (H,W,3) uint8",
          img5.shape == (H, W, 3) and img5.dtype == np.uint8 and imgN.shape == (H, W, 3))

    # eval_all on a compositional bundle: every sample sampled with it, and
    # both JSON headers say so.
    spy = RunSampleSpy()
    out = TMP / "c3_evalall"
    with swap_run_sample(spy), pv._patched(load_bundle=lambda *a, **k: comp_bundle(5.0),
                                           _val_iter=stub_val_iter,
                                           ActorEmbedder=pv._StubEmbedder,
                                           PerceptualScorer=pv._StubScorer):
        r = pv.eval_all("stub.pt", "stub", str(out / "prov.json"), str(out / "ident.json"),
                        n_samples=2, min_identity_box=8, num_inference_steps=2, cfg=CFG)
    ident = json.loads((out / "ident.json").read_text())
    check("eval_all: every _run_sample call carried actor_guidance=5",
          len(spy.calls) == 2 and all(c["actor_guidance"] == 5.0 for c in spy.calls))
    check("eval_all: 'actor_guidance' and 'seed' in both JSON headers",
          r.get("actor_guidance") == 5.0 and ident.get("actor_guidance") == 5.0
          and r.get("seed") == 0 and ident.get("seed") == 0)
    setup = {"split": "val", "max_step_deg": 0.0, "max_step_m": 4.0,
             "num_inference_steps": 2, "mixed_precision": "no"}
    check("eval_all: split / max_step_* / num_inference_steps / mixed_precision in both "
          "headers (what merge_seeds checks)",
          all(r.get(k) == v and ident.get(k) == v for k, v in setup.items()),
          str({k: (r.get(k), ident.get(k)) for k in setup}))


def test_loader_warnings():
    print("\nC3: loaders -- explicit only, OOD warning, ignored on controlnet")
    import torch as _t
    real_lb = pcomp._load_bundle

    def fake_lb(slc):
        def f(path, mixed_precision="no", cfg=None, use_ema=True):
            return {"slc": slc, "ema": "applied (stub)", "wd": _t.float32,
                    "device": _t.device("cpu"), "epoch": 12, "vae": None, "unet": None,
                    "controlnet": None, "sched": None, "cfg": cfg, "composer": None,
                    "unc_head": None}
        return f

    def slc(adrop):
        return types.SimpleNamespace(cond_dropout_p=0.1, max_actors=4, unet_lora_rank=4,
                                     actor_dropout_p=adrop, sample_actor_guidance=6.0)
    try:
        pcomp._load_bundle = fake_lb(slc(0.0))
        with _Capture() as cap:
            b = pv._load_compositional_bundle("x.pt", {}, "no", CFG, None, None,
                                              actor_guidance_override=5.0)
        check("compositional: Bundle.actor_guidance = the override", b.actor_guidance == 5.0)
        check("...with an OUT OF DISTRIBUTION warning when actor_dropout_p == 0",
              any("OUT OF DISTRIBUTION" in m for m in cap.msgs), str(cap.msgs))
        pcomp._load_bundle = fake_lb(slc(0.2))
        with _Capture() as cap:
            b = pv._load_compositional_bundle("x.pt", {}, "no", CFG, None, None,
                                              actor_guidance_override=4.5)
        check("...and no such warning once actor_dropout_p > 0",
              b.actor_guidance == 4.5 and not any("OUT OF" in m for m in cap.msgs))
        b = pv._load_compositional_bundle("x.pt", {}, "no", CFG, None, None)
        check("no override -> None, even when the checkpoint has sample_actor_guidance",
              b.actor_guidance is None)
        check("a negative value is refused",
              raises(lambda: pv._load_compositional_bundle("x.pt", {}, "no", CFG, None, None,
                                                           actor_guidance_override=-1.0)))
        # 2026-10-19 review: a value the sampler ignores (pcomp.use_actor_guidance
        # False) is recorded as None with an INERT warning -- including on an
        # ablation trained with actor_dropout_p > 0, which used to pass silently.
        abl = slc(0.2)
        abl.abl_no_actor_tokens = True
        pcomp._load_bundle = fake_lb(abl)
        with _Capture() as cap:
            b = pv._load_compositional_bundle("x.pt", {}, "no", CFG, None, None,
                                              actor_guidance_override=5.0)
        check("abl_no_actor_tokens (+ actor_dropout_p 0.2): actor_guidance None, INERT warning",
              b.actor_guidance is None and any("INERT" in m and "abl_no_actor_tokens" in m
                                               for m in cap.msgs)
              and not pcomp.use_actor_guidance(abl, b.guidance_scale, 5.0), str(cap.msgs))
        pcomp._load_bundle = fake_lb(slc(0.2))
        for g, ag, why in ((5.0, 5.0, "g_a == g"), (1.0, 1.0, "CFG off, g_a == 1")):
            with _Capture() as cap:
                b = pv._load_compositional_bundle("x.pt", {}, "no", CFG, g, None,
                                                  actor_guidance_override=ag)
            check(f"{why} (g={g}, g_a={ag}): actor_guidance None, INERT warning",
                  b.actor_guidance is None and b.guidance_scale == g
                  and any("INERT" in m for m in cap.msgs), str(cap.msgs))
        # Everything else follows pcomp.use_actor_guidance -- the single rule,
        # whatever it says about CFG off -- never a copy of it.
        for g, ag in ((3.0, 5.0), (1.0, 5.0), (2.0, 0.0)):
            want = ag if pcomp.use_actor_guidance(slc(0.2), g, ag) else None
            with _Capture() as cap:
                b = pv._load_compositional_bundle("x.pt", {}, "no", CFG, g, None,
                                                  actor_guidance_override=ag)
            check(f"g={g}, g_a={ag}: Bundle.actor_guidance == {want} "
                  f"(= pcomp.use_actor_guidance), INERT warning iff None",
                  b.actor_guidance == want
                  and any("INERT" in m for m in cap.msgs) == (want is None), str(cap.msgs))
        check("...and g=3, g_a=5 is an active setting", pcomp.use_actor_guidance(slc(0.2), 3.0, 5.0))
    finally:
        pcomp._load_bundle = real_lb

    # The controlnet path, with the SD stack stubbed.
    class _M:
        def load_state_dict(self, *a, **k):
            return None

        def eval(self):
            return self
    real_load = _t.load
    try:
        _t.load = lambda *a, **k: {"controlnet": {}, "delta_encoder": {}, "epoch": 3}
        with pv._patched(load_frozen_sd=lambda *a, **k: (_M(), _M(), _M()),
                         build_controlnet_and_delta_encoder=lambda *a, **k: (_M(), _M()),
                         add_unet_lora=lambda *a, **k: None,
                         unfreeze_unet_up_blocks=lambda *a, **k: None,
                         check_delta_dim=lambda *a, **k: None), _Capture() as cap:
            b = pv.load_bundle("x.pt", cfg=CFG, actor_guidance_override=5.0)
    finally:
        _t.load = real_load
    check("controlnet: --actor_guidance ignored (Bundle says None) with a warning",
          b.backend == "controlnet" and b.actor_guidance is None
          and any("ignored" in m for m in cap.msgs), str(cap.msgs))


def test_sweep_axis():
    print("\nC3: sweep -- actor guidance as a third grid axis")
    spy = RunSampleSpy()
    base = dict(guidance=[3.0], known_blends=[0.0], n_samples=2, num_inference_steps=2, cfg=CFG)
    pat = dict(_val_iter=stub_val_iter, PerceptualScorer=pv._StubScorer)
    with swap_run_sample(spy), pv._patched(load_bundle=lambda *a, **k: comp_bundle(), **pat), \
            _Capture():
        r1 = pv.sweep("stub.pt", "stub", str(TMP / "sw1.json"), **base)
        r2 = pv.sweep("stub.pt", "stub", str(TMP / "sw2.json"), actor_guidances=[4.0, 5.0],
                      **base)
        r3 = pv.sweep("stub.pt", "stub", str(TMP / "sw3.json"),
                      actor_guidances=[None, 4.0, 5.0, 5.0], **base)
    check("default grid: one row per (g, kb), actor_guidance None",
          len(r1["cells"]) == 1 and r1["cells"][0]["actor_guidance"] is None)
    check("--actor_guidances 4 5 doubles the rows, each with an actor_guidance field",
          len(r2["cells"]) == 2 * len(r1["cells"])
          and sorted(c["actor_guidance"] for c in r2["cells"]) == [4.0, 5.0])
    check("'none' keeps the baseline in the grid; duplicates collapse",
          sorted((c["actor_guidance"] is None, c["actor_guidance"] or 0)
                 for c in r3["cells"]) == [(False, 4.0), (False, 5.0), (True, 0)])
    seen = {c["actor_guidance"] for c in spy.calls}
    check("each cell sampled at its own actor guidance", seen == {None, 4.0, 5.0}, str(seen))
    # 2026-10-19 review: inert cells (g <= 1, or g_a == g) are the off cell's
    # images, so they are scored once as off instead of under their own label.
    spy = RunSampleSpy()
    gs, gas = [1.0, 3.0, 5.0], [None, 1.0, 3.0, 5.0]
    with swap_run_sample(spy), pv._patched(load_bundle=lambda *a, **k: comp_bundle(), **pat), \
            _Capture() as cap:
        r5 = pv.sweep("stub.pt", "stub", str(TMP / "sw5.json"), **{**base, "guidance": gs},
                      actor_guidances=gas)
    rule, sl = pcomp.use_actor_guidance, pcomp.SLConfig()
    want = sorted({(g, ga if ga is not None and rule(sl, g, ga) else -1)
                   for g in gs for ga in gas})
    cells5 = sorted((c["guidance_scale"], -1 if c["actor_guidance"] is None
                     else c["actor_guidance"]) for c in r5["cells"])
    check(f"g {gs} x g_a {gas}: {len(want)} cells, not 12 -- each inert pair "
          f"(pcomp.use_actor_guidance False) scored once, as off",
          cells5 == want and (3.0, 3.0) not in cells5 and (5.0, 5.0) not in cells5
          and (1.0, 1.0) not in cells5, f"{cells5} vs {want}")
    check("...with an 'inert' warning naming the collapsed pairs",
          any("inert" in m and "(3.0, 3.0)" in m and "(5.0, 5.0)" in m and "(1.0, 1.0)" in m
              for m in cap.msgs), str([m for m in cap.msgs if "inert" in m]))
    check("...and the sampler never sees an inert (g, g_a) pair",
          not any(c["actor_guidance"] is not None
                  and not rule(sl, c["guidance_scale"], c["actor_guidance"]) for c in spy.calls)
          and len(spy.calls) == len(want) * base["n_samples"], str(len(spy.calls)))
    abl = comp_bundle(slc=pcomp.SLConfig(abl_no_actor_tokens=True, actor_dropout_p=0.2))
    with swap_run_sample(RunSampleSpy()), \
            pv._patched(load_bundle=lambda *a, **k: abl, **pat), _Capture() as cap:
        r6 = pv.sweep("stub.pt", "stub", str(TMP / "sw6.json"), actor_guidances=[None, 5.0],
                      **base)
    check("abl_no_actor_tokens checkpoint: the axis collapses to off, with a warning",
          len(r6["cells"]) == 1 and r6["cells"][0]["actor_guidance"] is None
          and any("abl_no_actor_tokens" in m and "ignored" in m for m in cap.msgs))
    on_disk = json.loads((TMP / "sw2.json").read_text())
    check("sweep JSON cells carry actor_guidance",
          all("actor_guidance" in c for c in on_disk["cells"]))
    with pv._patched(load_bundle=lambda *a, **k: controlnet_bundle(),
                     sample_novel_view=lambda *a, **k: np.full((1, H, W, 3), 127, np.uint8),
                     **pat), _Capture() as cap:
        r4 = pv.sweep("stub.pt", "stub", str(TMP / "sw4.json"), actor_guidances=[3.0, 5.0],
                      **base)
    check("controlnet: the axis collapses to off, with a warning",
          len(r4["cells"]) == 1 and r4["cells"][0]["actor_guidance"] is None
          and any("ignored" in m for m in cap.msgs))


def test_cli():
    print("\nC3/C4: CLI flags")
    f = pv._actor_guidance_arg
    check("_actor_guidance_arg: 5 / 4.5 / 4p5 / none / OFF",
          f("5") == 5.0 and f("4.5") == 4.5 and f("4p5") == 4.5 and f("none") is None
          and f("OFF") is None and f("0") == 0.0)
    import argparse
    check("...refuses negative, nan, inf and junk",
          all(raises(lambda v=v: f(v), argparse.ArgumentTypeError)
              for v in ("-1", "nan", "inf", "x", "4p5p")))
    saved = sys.argv
    try:
        sys.argv = ["p", "sweep", "--checkpoint", "c", "--data_dir", "d",
                    "--actor_guidances", "none", "3", "4p5"]
        a = pv.parse_args()
        check("sweep --actor_guidances none 3 4p5", a.actor_guidances == [None, 3.0, 4.5]
              and a.actor_guidance is None)
        sys.argv = ["p", "eval_all", "--checkpoint", "c", "--data_dir", "d"]
        a = pv.parse_args()
        check("eval_all defaults: --seed 0, --actor_guidance None",
              a.seed == 0 and a.actor_guidance is None)
        sys.argv = ["p", "eval_all", "--checkpoint", "c", "--data_dir", "d", "--seed", "2",
                    "--actor_guidance", "5"]
        a = pv.parse_args()
        check("eval_all --seed 2 --actor_guidance 5", a.seed == 2 and a.actor_guidance == 5.0)
        sys.argv = ["p", "orbit", "--checkpoint", "c", "--actor_guidance", "4p5"]
        check("the figure commands share --actor_guidance", pv.parse_args().actor_guidance == 4.5)
        sys.argv = ["p", "merge_seeds", "--roots", "a", "b", "--backends", "x", "--out_root", "o"]
        a = pv.parse_args()
        check("merge_seeds parses", a.roots == ["a", "b"] and a.backends == ["x"])
        sys.argv = ["p", "actor_gallery", "--checkpoints", "a", "b", "--identity_json", "i",
                    "--data_dir", "d", "--actor_guidances", "none", "5", "--seed", "1"]
        a = pv.parse_args()
        check("actor_gallery: per-checkpoint --actor_guidances and --seed",
              a.actor_guidances == [None, 5.0] and a.seed == 1)
    finally:
        sys.argv = saved
    import inspect
    for fn in (pv.eval_provenance, pv.eval_identity, pv.eval_amodal, pv.eval_all,
               pv.export_views, pv.edit_scene, pv.orbit):
        if inspect.signature(fn).parameters.get("actor_guidance") is None:
            check(f"{fn.__name__} takes actor_guidance (main passes it via **common)", False)
            break
    else:
        check("every command main() passes **common to takes actor_guidance", True)


def test_alias_names():
    print("\nC3: backend alias <name>__ag<value>")
    ok = ["compositional__ag5", "compositional_parity_adrop__ag5",
          "compositional_parity_adrop__ag4p5", "compositional_abl_no_layout__ag10",
          "compositional_abl_source_labels_cap__ag0p75"]
    # The no-actor-token ablation has no actor stream: its alias would be a
    # full eval identical to the base, labelled with a lever that never ran.
    bad = ["controlnet__ag5", "compositional__ag", "compositional__ag4p", "compositional__agp5",
           "compositional__ag4p5p1", "compositional__ag5__ag3", "compositional__agx",
           "compositional_abl_typo__ag5", "compositional__ag-1", "compositional__ag4.5",
           "compositional_abl_no_actor_tokens__ag10",
           "compositional_abl_no_actor_tokens_cap__ag0p75"]
    check("accepted: " + ", ".join(ok), all(pv.backend_name_ok(n) for n in ok),
          str([n for n in ok if not pv.backend_name_ok(n)]))
    check("refused: controlnet / no-actor-token ablation / malformed / nested / bad base",
          not any(pv.backend_name_ok(n) for n in bad),
          str([n for n in bad if pv.backend_name_ok(n)]))
    check("...while the plain ablation name itself is still accepted",
          pv.backend_name_ok("compositional_abl_no_actor_tokens_parity"))
    check("split_backend_alias parses 'p' as the decimal point",
          pv.split_backend_alias("compositional_parity_adrop__ag4p5")
          == ("compositional_parity_adrop", 4.5)
          and pv.split_backend_alias("compositional__ag5") == ("compositional", 5.0)
          and pv.split_backend_alias("compositional_cap") == ("compositional_cap", None))
    plan = pv.compare_plan("compositional_parity_adrop__ag5",
                           ["compositional_parity_adrop__ag5", "compositional_parity_adrop",
                            "controlnet"])
    check("compare_plan with the alias as METHOD: alias - controlnet, alias - base",
          plan[0][:2] == ("compositional_parity_adrop__ag5", "controlnet")
          and ("compositional_parity_adrop__ag5", "compositional_parity_adrop") in
          [p[:2] for p in plan], str(plan))
    m_est = "compositional_parity_grounded_alift_est"
    pairs = [p[:2] for p in pv.compare_plan(
        m_est, [m_est, "controlnet_alift_est", "compositional_parity_grounded_alift",
                "controlnet_alift"])]
    check("compare_plan pairs a run retrained on estimated geometry with the run it retrains: "
          "once for the method (already planned as METHOD minus it), once for ControlNet",
          pairs.count((m_est, "compositional_parity_grounded_alift")) == 1
          and pairs.count(("controlnet_alift_est", "controlnet_alift")) == 1
          and (m_est, "controlnet_alift_est") in pairs, str(pairs))
    check("...and adds nothing when the twin is not in the job",
          ("controlnet_alift_est", "controlnet_alift") not in
          [p[:2] for p in pv.compare_plan(m_est, [m_est, "controlnet_alift_est"])])
    new = "compositional_parity_grounded_alift_g4_whole"
    pairs = [p[:2] for p in pv.compare_plan(
        "compositional_parity_grounded_alift", [new, "controlnet_alift"])]
    check("compare_plan: a method variant is paired with the reference run, with plain "
          "ControlNet AND with the ControlNet on its own front-end, each once",
          pairs.count(("compositional_parity_grounded_alift", new)) == 1
          and pairs.count((new, "controlnet")) == 1 and pairs.count((new, "controlnet_alift")) == 1
          and pairs.count(("compositional_parity_grounded_alift", "controlnet_alift")) == 1
          and len(pairs) == len(set(pairs)), str(pairs))
    check("compare_plan refuses a controlnet alias",
          raises(lambda: pv.compare_plan("compositional", ["controlnet__ag5"])))
    check("...and a no-actor-token ablation alias",
          raises(lambda: pv.compare_plan("compositional_parity_adrop",
                                         ["compositional_abl_no_actor_tokens_parity__ag5"])))


# ─────────────────────────────────────────────────────────────────────────────
#  C4 -- seed-averaged evaluation
# ─────────────────────────────────────────────────────────────────────────────
def _prov_row(i, seed, n_extra=0):
    rng = np.random.default_rng(1000 * seed + i)
    r = {"sample": f"s{i:03d}", "move_type": "orbit" if i % 2 else "inplace",
         "delta_pitch": 2.0, "delta_yaw": 10.0 + 5 * i, "delta_mag": 11.0 + 5 * i,
         "shift_m": 1.0, "hole_frac": 0.4, "sky_frac": 0.1, "disocc_frac": 0.3,
         "n_actors": 2, "outside_frac": 0.2, "inside_frac": 0.1, "gen_steps": 1,
         "coarse_psnr_all": 14.0 + 0.1 * i, "coarse_psnr_known": 15.0,
         "coarse_psnr_hole": 12.0, "coarse_psnr_disocc": 11.5,
         "coarse_lpips_all": 0.5, "coarse_lpips_disocc": 0.6, "coarse_lpips_known": 0.4,
         "coarse_lpips_outside": 0.7, "coarse_lpips_inside": 0.65}
    for f in ("psnr_all", "psnr_known", "psnr_hole", "psnr_disocc", "psnr_sky"):
        r[f] = float(16.0 + rng.normal(0, 1))
    r["ssim_all"] = float(0.6 + rng.normal(0, 0.05))
    for f in ("lpips_all", "lpips_disocc", "lpips_known", "lpips_outside", "lpips_inside"):
        r[f] = float(0.45 + rng.normal(0, 0.05))
    r["psnr_sky"] = None if i == 1 else r["psnr_sky"]      # a too-small stratum
    return r


def _ident_rec(i, j, seed):
    rng = np.random.default_rng(7000 + 1000 * seed + 10 * i + j)
    return {"sample": f"s{i:03d}", "instance_id": 11 * (j + 1),
            "category": "person" if j == 0 else "vehicle", "delta_mag": 11.0 + 5 * i,
            "move_type": "orbit" if i % 2 else "inplace", "tgt_visibility": 0.5 + 0.1 * j,
            "source_area_px": 900, "src_visibility": 0.8, "src_visibility_exact": False,
            "box_w": 30, "box_h": 60, "actor_psnr_coarse": 12.0, "actor_lpips_coarse": 0.5,
            "cos_target": 0.9, "cos_coarse": 0.7,
            "actor_psnr_model": float(13 + rng.normal(0, 1)),
            "actor_lpips_model": float(0.4 + rng.normal(0, 0.05)),
            "cos_model": float(0.8 + rng.normal(0, 0.05)),
            "cos_other": float(0.3 + rng.normal(0, 0.05))}


def _write_seed_root(root, backend, seed, n=3, actors=2, head_over=None, row_hook=None):
    rows = [_prov_row(i, seed) for i in range(n)]
    recs = [_ident_rec(i, j, seed) for i in range(n) for j in range(actors)]
    if row_hook:
        row_hook(rows, recs)
    d = Path(root) / backend
    d.mkdir(parents=True, exist_ok=True)
    head = {"checkpoint": f"/tmp/eval_ckpt.{100 + seed}.{backend}.pt", "epoch": 90,
            "guidance_scale": 3.0, "known_blend": 0.0, "actor_guidance": None, "seed": seed,
            "ema": "applied (812/812)", "backend": "compositional",
            "slurm_job_id": str(100 + seed), "written_at": "2026-10-19T10:00:00"}
    head.update(head_over or {})
    (d / "provenance_eval.json").write_text(json.dumps(
        {**head, "n_scored": len(rows), "summary": pv._summarise_provenance(rows), "rows": rows}))
    ih = {k: head[k] for k in ("checkpoint", "epoch", "ema", "backend", "guidance_scale",
                               "known_blend", "actor_guidance", "seed", "slurm_job_id",
                               "written_at") if k in head}
    (d / "identity_eval.json").write_text(json.dumps(
        {**ih, "n_actors": len(recs), "min_identity_box": 28, "skipped_small_boxes": 1,
         "summary": pv._summarise_identity(recs), "records": recs}))
    (d / "run_info.json").write_text(json.dumps({"source_checkpoint": "/ck/latest.pt",
                                                 "epoch": 90, "seed_root": seed}))
    return rows, recs


def test_merge_synthetic():
    print("\nC4: merge_seeds on synthetic JSONs (2 seeds x 3 samples x 2 actors)")
    base = TMP / "merge"
    r0, r1, out = base / "val", base / "val_seed1", base / "val_seeds2"
    rows0, recs0 = _write_seed_root(r0, "comp", 0)
    rows1, recs1 = _write_seed_root(r1, "comp", 1)
    with _Capture():
        pv.merge_seeds([str(r0), str(r1)], ["comp"], str(out))
    m = json.loads((out / "comp" / "provenance_eval.json").read_text())
    mi = json.loads((out / "comp" / "identity_eval.json").read_text())
    ok = True
    for a, b, mr in zip(rows0, rows1, m["rows"]):
        for f in pv._PROV_GEN:
            if f in a:
                want = None if a[f] is None else (a[f] + b[f]) / 2
                ok &= (mr[f] is None) if want is None else abs(mr[f] - want) < 1e-12
        for f in pv._PROV_FIXED:
            if f in a:
                ok &= mr[f] == a[f]
    check("generation-dependent fields = the hand means; fixed fields kept", ok)
    ok = True
    for a, b, mr in zip(recs0, recs1, mi["records"]):
        for f in pv._IDENT_GEN:
            if f in a:
                ok &= abs(mr[f] - (a[f] + b[f]) / 2) < 1e-12
        ok &= mr["actor_psnr_coarse"] == a["actor_psnr_coarse"] and mr["category"] == a["category"]
    check("per-actor records: hand means too, keyed by (sample, instance_id)", ok)
    check("summaries recomputed with the eval's own summarise functions",
          m["summary"] == pv._summarise_provenance(m["rows"])
          and mi["summary"] == pv._summarise_identity(mi["records"]))
    check("header: seeds, merged_from, n_scored; seed itself replaced",
          m["seeds"] == [0, 1] and len(m["merged_from"]) == 2 and m["n_scored"] == 3
          and "seed" not in m and mi["seeds"] == [0, 1] and mi["n_actors"] == 6
          and m["slurm_job_id"] == "100+101", str({k: m.get(k) for k in ("seeds", "slurm_job_id")}))
    check("the None pattern of a too-small stratum survives (psnr_sky None)",
          m["rows"][1]["psnr_sky"] is None)
    check("run_info.json copied from the first root",
          json.loads((out / "comp" / "run_info.json").read_text())["seed_root"] == 0)
    check("per-seed headline means recorded (the seed noise floor)",
          len(m["per_seed_means"]["psnr_all"]) == 2)

    # K = 1 is the identity.
    out1 = base / "k1"
    with _Capture():
        pv.merge_seeds([str(r0)], ["comp"], str(out1))
    k1 = json.loads((out1 / "comp" / "provenance_eval.json").read_text())
    k1i = json.loads((out1 / "comp" / "identity_eval.json").read_text())
    orig = json.loads((r0 / "comp" / "provenance_eval.json").read_text())
    origi = json.loads((r0 / "comp" / "identity_eval.json").read_text())
    check("K=1 merge reproduces rows, records and summaries exactly",
          k1["rows"] == orig["rows"] and k1["summary"] == orig["summary"]
          and k1i["records"] == origi["records"] and k1i["summary"] == origi["summary"])

    # Refusals.
    def merged_fails(tag, head_over=None, row_hook=None, roots=None, out_root=None, seed=1):
        rb = base / f"bad_{tag}"
        if roots is None:
            _write_seed_root(rb, "comp", seed, head_over=head_over, row_hook=row_hook)
            roots = [str(r0), str(rb)]
        with _Capture():
            return raises(lambda: pv.merge_seeds(roots, ["comp"],
                                                 out_root or str(base / f"out_{tag}")))

    def fixed_mismatch(rows, recs):
        rows[2]["coarse_psnr_all"] += 0.5

    def unknown_field(rows, recs):
        rows[0]["psnr_new_metric"] = 1.0

    def drop_sample(rows, recs):
        del rows[2]

    def drop_actor(rows, recs):
        del recs[-1]

    def none_mix(rows, recs):
        rows[0]["lpips_inside"] = None

    def actor_fixed(rows, recs):
        recs[0]["cos_target"] = 0.1
    check("a seed-independent field that differs -> refused", merged_fails("fixed", row_hook=fixed_mismatch))
    check("...per actor too (cos_target)", merged_fails("afixed", row_hook=actor_fixed))
    check("an unclassified row field -> refused, not averaged", merged_fails("unk", row_hook=unknown_field))
    check("different sample sets -> refused", merged_fails("samples", row_hook=drop_sample))
    check("different (sample, instance_id) sets -> refused", merged_fails("actors", row_hook=drop_actor))
    check("None in some seeds only -> refused", merged_fails("none", row_hook=none_mix))
    for k, v in (("epoch", 91), ("ema", "absent"), ("guidance_scale", 2.0),
                 ("actor_guidance", 5.0), ("known_blend", 1.0)):
        check(f"header {k} differs -> refused", merged_fails(f"h_{k}", head_over={k: v}))
    # 2026-10-19 review: these were in the must-match list but no eval_all
    # header carried them, so the check could never fire.
    setup0 = {"split": "val", "max_step_deg": 0.0, "max_step_m": 4.0,
              "num_inference_steps": 30, "mixed_precision": "bf16"}
    rs0, rs1 = base / "setup_s0", base / "setup_s1"
    _write_seed_root(rs0, "comp", 0, head_over=setup0)
    _write_seed_root(rs1, "comp", 1, head_over=setup0)
    with _Capture():
        pv.merge_seeds([str(rs0), str(rs1)], ["comp"], str(base / "out_setup"))
    ms = json.loads((base / "out_setup" / "comp" / "provenance_eval.json").read_text())
    check("passes with the same run setup merge, and the merge keeps it",
          all(ms.get(k) == v for k, v in setup0.items()))
    for k, v in (("num_inference_steps", 50), ("mixed_precision", "fp16"), ("split", "test"),
                 ("max_step_deg", 5.0), ("max_step_m", 2.0)):
        rb = base / f"setup_bad_{k}"
        _write_seed_root(rb, "comp", 1, head_over={**setup0, k: v})
        with _Capture():
            bad = raises(lambda: pv.merge_seeds([str(rs0), str(rb)], ["comp"],
                                                str(base / f"out_setup_{k}")))
        check(f"header {k} differs -> refused", bad)
    with _Capture():
        pv.merge_seeds([str(r0), str(rs1)], ["comp"], str(base / "out_setup_old"))
    check("...but a root that predates those keys still merges with one that has them",
          (base / "out_setup_old" / "comp" / "provenance_eval.json").exists())
    # Unstamped (local) passes: the merged job id is None, not a truthy '?+?'
    # that compare would read as a job id (and stop warning about staleness).
    ru0, ru1 = base / "unst_s0", base / "unst_s1"
    _write_seed_root(ru0, "comp", 0, head_over={"slurm_job_id": None})
    _write_seed_root(ru1, "comp", 1)
    with _Capture():
        pv.merge_seeds([str(ru0), str(ru1)], ["comp"], str(base / "out_unst"))
    mu = json.loads((base / "out_unst" / "comp" / "provenance_eval.json").read_text())
    check("one unstamped pass -> merged slurm_job_id None; per-pass ids kept in merged_from",
          mu["slurm_job_id"] is None
          and [e["slurm_job_id"] for e in mu["merged_from"]] == [None, "101"], str(mu["merged_from"]))
    shutil.copytree(base / "out_unst" / "comp", base / "out_unst" / "comp2")
    with _Capture() as cap:
        pv.compare(str(base / "out_unst"), "comp", "comp2")
    check("...so compare still warns that staleness cannot be checked",
          any("predates run stamping" in m for m in cap.msgs))
    check("duplicate seeds -> refused", merged_fails("dup", seed=0))
    check("an already-merged root -> refused", merged_fails("remerge", roots=[str(out), str(r1)]))
    check("--out_root equal to an input -> refused",
          merged_fails("self", roots=[str(r0), str(r1)], out_root=str(r1)))
    # Pre-2026-10-19 JSONs: no seed (= 0) and no actor_guidance (= off) merge fine.
    old = base / "old"
    _write_seed_root(old, "comp", 0)
    f = old / "comp" / "provenance_eval.json"
    d = json.loads(f.read_text())
    d.pop("seed"); d.pop("actor_guidance")
    f.write_text(json.dumps(d))
    f = old / "comp" / "identity_eval.json"        # old identity headers had none of these
    d = json.loads(f.read_text())
    for k in ("seed", "actor_guidance", "guidance_scale", "known_blend"):
        d.pop(k)
    f.write_text(json.dumps(d))
    with _Capture():
        pv.merge_seeds([str(old), str(r1)], ["comp"], str(base / "out_old"))
    mo = json.loads((base / "out_old" / "comp" / "provenance_eval.json").read_text())
    check("an older seed-0 root (no seed / actor_guidance keys) merges with a new seed-1 root",
          mo["seeds"] == [0, 1] and mo.get("actor_guidance") is None)
    # A region-fused pass (2026-12-10): the sbatch snapshots the scene expert
    # per job (eval_ckpt.<job>.<backend>.scene.pt), so fuse_scene's path is
    # per-run like `checkpoint`; the rest of fuse_scene must match.
    fz = {"backend": "controlnet", "epoch": 100, "ema": "applied (985/985 keys)",
          "guidance_scale": 3.0, "mode": "fuse", "dilate_cells": 2, "feather_cells": 2}
    rf0, rf1 = base / "fuse_s0", base / "fuse_s1"
    _write_seed_root(rf0, "comp", 0, head_over={"fuse_scene": {"checkpoint": "/tmp/e.11.F.scene.pt", **fz}})
    _write_seed_root(rf1, "comp", 1, head_over={"fuse_scene": {"checkpoint": "/tmp/e.12.F.scene.pt", **fz}})
    with _Capture():
        pv.merge_seeds([str(rf0), str(rf1)], ["comp"], str(base / "out_fuse"))
    mf = json.loads((base / "out_fuse" / "comp" / "provenance_eval.json").read_text())
    check("fused passes whose scene snapshots differ only in path merge; each path kept in merged_from",
          mf["fuse_scene"] == {"checkpoint": "/tmp/e.11.F.scene.pt", **fz}
          and [e.get("fuse_scene_checkpoint") for e in mf["merged_from"]]
          == ["/tmp/e.11.F.scene.pt", "/tmp/e.12.F.scene.pt"], str(mf.get("merged_from")))
    check("...and a plain merge's merged_from gains no fuse key",
          all("fuse_scene_checkpoint" not in e for e in mo["merged_from"]))
    for k, v in (("epoch", 99), ("mode", "paste"), ("backend", "compositional"),
                 ("dilate_cells", 1), ("ema", "absent")):
        rb = base / f"fuse_bad_{k}"
        _write_seed_root(rb, "comp", 1, head_over={"fuse_scene": {"checkpoint": "/tmp/x.pt", **fz, k: v}})
        with _Capture():
            bad = raises(lambda: pv.merge_seeds([str(rf0), str(rb)], ["comp"],
                                                str(base / f"out_fuse_{k}")))
        check(f"fuse_scene {k} differs -> refused", bad)
    rp = base / "fuse_plain_s1"
    _write_seed_root(rp, "comp", 1)
    for roots_fp, tag in (([rf0, rp], "fp"), ([r0, rf1], "pf")):
        with _Capture():
            bad = raises(lambda: pv.merge_seeds([str(x) for x in roots_fp], ["comp"],
                                                str(base / f"out_fuse_{tag}")))
        check(f"a fused pass and a plain pass -> refused ({tag})", bad)


def _seed_stub_sampler(*_a, generator=None, **_k):
    """sample_novel_view's REAL contract ((1,H,W,3) uint8), driven by the
    generator so a different seed gives a different image."""
    x = torch.randint(0, 256, (1, H, W, 3), generator=generator, dtype=torch.int64)
    return x.numpy().astype(np.uint8)


class _ContentScorer(pv._StubScorer):
    """Distance that depends on the pixels (so generated-image fields move
    with the seed and coarse-render fields do not)."""

    def distance(self, a, b, mask=None):
        super().distance(a, b, mask)
        if mask is not None and int(mask.sum()) < 64:
            return None
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)).mean(axis=2)
        return float(d[mask].mean() / 255.0) if mask is not None else float(d.mean() / 255.0)


class _ContentEmbedder(pv._StubEmbedder):
    def embed(self, image_uint8, box):
        base = super().embed(image_uint8, box)
        if base is None:
            return None
        x, y, w, h = [int(v) for v in box]
        c = torch.as_tensor(image_uint8[y:y + h, x:x + w].reshape(-1, 3).mean(0) / 255.0,
                            dtype=torch.float32)[None]
        return torch.nn.functional.normalize(torch.cat([base, 4 * c], 1), dim=1)


def test_eval_all_seed():
    print("\nC4: eval_all --seed (seed 0 == before; seed 1 moves only generated fields)")
    outs = {}
    for tag, kw in (("default", {}), ("s0", {"seed": 0}), ("s1", {"seed": 1})):
        d = TMP / "seedroots" / tag / "comp"
        with pv._patched(sample_novel_view=_seed_stub_sampler,
                         load_bundle=lambda *a, **k: controlnet_bundle(),
                         _val_iter=stub_val_iter, ActorEmbedder=_ContentEmbedder,
                         PerceptualScorer=_ContentScorer):
            pv.eval_all("stub.pt", "stub", str(d / "provenance_eval.json"),
                        str(d / "identity_eval.json"), n_samples=2, min_identity_box=8,
                        num_inference_steps=2, cfg=CFG, **kw)
        outs[tag] = (json.loads((d / "provenance_eval.json").read_text()),
                     json.loads((d / "identity_eval.json").read_text()))
    (p_def, i_def), (p0, i0), (p1, i1) = outs["default"], outs["s0"], outs["s1"]
    check("seed=0 rows/records are identical to the default call's",
          p_def["rows"] == p0["rows"] and i_def["records"] == i0["records"])
    check("the seed is recorded in both headers", p0["seed"] == 0 and i0["seed"] == 0
          and p1["seed"] == 1 and i1["seed"] == 1 and p1["actor_guidance"] is None)

    def changed(a_rows, b_rows):
        out = set()
        for a, b in zip(a_rows, b_rows):
            out |= {f for f in a if a[f] != b.get(f)}
        return out
    cp, ci = changed(p0["rows"], p1["rows"]), changed(i0["records"], i1["records"])
    check("seed 1: every changed provenance field is generation-dependent",
          cp <= set(pv._PROV_GEN) and "psnr_all" in cp and "lpips_disocc" in cp, str(sorted(cp)))
    check("seed 1: every changed per-actor field is generation-dependent",
          ci <= set(pv._IDENT_GEN) and "actor_psnr_model" in ci, str(sorted(ci)))
    check("every field eval_all writes is classified for merge_seeds",
          all(set(r) <= set(pv._PROV_KEY + pv._PROV_FIXED + pv._PROV_GEN) for r in p0["rows"])
          and all(set(r) <= set(pv._IDENT_KEY + pv._IDENT_FIXED + pv._IDENT_GEN)
                  for r in i0["records"]))
    out = TMP / "seedroots" / "merged"
    with _Capture():
        pv.merge_seeds([str(TMP / "seedroots" / "s0"), str(TMP / "seedroots" / "s1")],
                       ["comp"], str(out))
    m = json.loads((out / "comp" / "provenance_eval.json").read_text())
    want = (p0["rows"][0]["psnr_all"] + p1["rows"][0]["psnr_all"]) / 2
    check("merge_seeds accepts real eval_all JSONs; psnr_all = the per-sample mean",
          abs(m["rows"][0]["psnr_all"] - want) < 1e-12 and m["seeds"] == [0, 1])


def _cmp_rows(n, shift, seed, with_split=True, skip_cols=()):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        r = {"sample": f"s{i:03d}", "delta_mag": 5.0 + i * 0.5, "delta_yaw": 5.0 + i * 0.5,
             "move_type": "orbit" if i % 2 else "inplace",
             "psnr_all": 15 + shift + rng.normal(0, 0.3),
             "psnr_known": 15 + shift + rng.normal(0, 0.3),
             "psnr_disocc": 13 + shift + rng.normal(0, 0.3),
             "coarse_psnr_known": 14.0, "coarse_psnr_disocc": 13.4,
             "lpips_disocc": 1.25 - shift / 10 + rng.normal(0, 0.02),
             "coarse_lpips_disocc": 1.34,
             # no rng draw, so every other column keeps its old values
             "lpips_all": 1.0 - shift / 10 + 0.01 * ((i * 7) % 5 - 2)}
        if with_split:
            r.update(lpips_outside=1.2 - shift / 10 + rng.normal(0, 0.02),
                     coarse_lpips_outside=1.3,
                     lpips_inside=1.1 - shift / 10 + rng.normal(0, 0.02),
                     coarse_lpips_inside=1.2)
        for c in skip_cols:
            r.pop(c, None)
        rows.append(r)
    return rows


def _write_cmp(root, name, rows, recs=None, head=None):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "provenance_eval.json").write_text(json.dumps(
        {"epoch": 1, **(head or {}), "n_scored": len(rows), "summary": {}, "rows": rows}))
    if recs is not None:
        (d / "identity_eval.json").write_text(json.dumps(
            {"epoch": 1, "n_actors": len(recs), "summary": {}, "records": recs}))


def test_compare_on_merged():
    print("\nC4: compare on merged roots; identical copies give zero differences")
    base = TMP / "cmp_merged"
    for seed, root in ((0, base / "val"), (1, base / "val_seed1")):
        for b in ("compA", "compB"):
            rows, recs = [], []
            for i in range(40):
                r = _prov_row(i, seed + (0 if b == "compA" else 10))
                rows.append(r)
                recs += [_ident_rec(i, j, seed + (0 if b == "compA" else 10)) for j in range(2)]
            d = root / b
            d.mkdir(parents=True, exist_ok=True)
            head = {"epoch": 90, "guidance_scale": 3.0, "known_blend": 0.0, "seed": seed,
                    "actor_guidance": None, "ema": "applied", "backend": "compositional",
                    "slurm_job_id": str(500 + seed)}
            (d / "provenance_eval.json").write_text(json.dumps(
                {**head, "n_scored": 40, "summary": {}, "rows": rows}))
            (d / "identity_eval.json").write_text(json.dumps(
                {**head, "n_actors": len(recs), "min_identity_box": 28, "summary": {},
                 "records": recs}))
    with _Capture():
        pv.merge_seeds([str(base / "val"), str(base / "val_seed1")], ["compA", "compB"],
                       str(base / "merged"))
        r = pv.compare(str(base / "merged"), "compA", "compB", str(base / "merged" / "h.json"))
    check("compare runs on a merged root (40 paired, per-actor block present)",
          r["n_paired"] == 40 and "per_actor" in r and "actor_cluster" in r)
    check("...and logs both sides' seeds", r["sampling"]["a"]["seeds"] == [0, 1]
          and r["sampling"]["b"]["seeds"] == [0, 1])
    shutil.copytree(base / "merged" / "compA", base / "merged" / "compA2")
    with _Capture():
        z = pv.compare(str(base / "merged"), "compA", "compA2")
    zero = all(v["mean_diff"] == 0 and not v["significant"] for v in z["metrics"].values())
    zero &= all(c["mean_diff"] == 0 and not c["significant"]
                for cells in z["strata"].values() for c in cells.values())
    zero &= all(c["mean_diff"] == 0 and not c["significant"]
                for st in z["actor_cluster"].values() for c in st.values())
    zero &= all(abs(v["slope_per_10deg"]) < 1e-12 for v in z["diff_slope"].values())
    check("two identical copies: zero differences everywhere, nothing significant", zero)


def test_seed_aware():
    print("\nC4: seed-aware intervals on a merged root (one seed shifts every image)")
    from scipy import stats
    base = TMP / "seed_aware"
    # A seed is one noise latent for every image, so it moves A's whole table:
    # +0.10 dB true effect, plus a per-seed shift the image bootstrap cannot see.
    # Per-actor PSNR gets a +0.25 dB effect and no shift.
    shift = {0: 0.30, 1: -0.20, 2: 0.00}

    def hook_for(b, s):
        def hook(rows, recs):
            for r in rows:
                i = int(r["sample"][1:])
                own = np.random.default_rng(i).normal(0, 0.4)           # the image itself
                jit = np.random.default_rng(100 * s + i + (7 if b == "B" else 0)).normal(0, 0.1)
                r["psnr_all"] = 15.0 + own + jit + ((0.10 + shift[s]) if b == "A" else 0.0)
            for rec in recs:
                i = int(rec["sample"][1:])
                rng = np.random.default_rng(1000 * s + 10 * i + rec["instance_id"]
                                            + (5 if b == "B" else 0))
                rec["actor_psnr_model"] = 13.0 + (0.25 if b == "A" else 0.0) + rng.normal(0, 0.3)
        return hook

    names = ["test", "test_seed1", "test_seed2"]
    for s, nm in enumerate(names):
        for b in ("A", "B"):
            _write_seed_root(base / nm, b, s, n=60, actors=3, row_hook=hook_for(b, s))
    cwd = os.getcwd()
    try:
        os.chdir(base)                     # merged_from records the roots relative, as on Sol
        with _Capture():
            pv.merge_seeds(names, ["A", "B"], "test_seeds3")
    finally:
        os.chdir(cwd)
    merged = str(base / "test_seeds3")
    with _Capture(logging.INFO) as cap:    # run from elsewhere: roots found beside the merge
        out = pv.compare(merged, "A", "B", str(base / "h.json"))
    check("seed passes found beside the merged root and listed in the JSON",
          out.get("seed_aware", {}).get("seeds") == [0, 1, 2]
          and json.loads((base / "h.json").read_text())["seed_aware"]["seeds"] == [0, 1, 2])

    want = []
    for s, nm in enumerate(names):
        ra = {r["sample"]: r for r in json.loads((base / nm / "A" / "provenance_eval.json")
                                                 .read_text())["rows"]}
        rb = {r["sample"]: r for r in json.loads((base / nm / "B" / "provenance_eval.json")
                                                 .read_text())["rows"]}
        want.append(float(np.mean([ra[k]["psnr_all"] - rb[k]["psnr_all"] for k in ra])))
    pa = out["metrics"]["psnr_all"]
    sa = pa.get("seed_aware") or {}
    check("per-seed means are each pass's own paired mean",
          np.allclose(sa.get("per_seed", []), want, atol=1e-12), f"{sa.get('per_seed')} {want}")
    check("the merged mean is their average", abs(pa["mean_diff"] - np.mean(want)) < 1e-9)
    check("whole image: the image-level CI excludes 0 ...", pa["significant"], str(pa["ci95"]))
    check("... the seed-aware one does not, and the seed dominates its variance",
          not sa.get("significant", True) and sa["seed_share"] > 0.8, str(sa))
    k = 3
    tot = sa["image_se"] ** 2 + sa["seed_sd"] ** 2 / k
    df = tot ** 2 / ((sa["seed_sd"] ** 2 / k) ** 2 / (k - 1))
    half = stats.t.ppf(0.975, df) * math.sqrt(tot)
    check("CI = mean +- t(df) sqrt(image SE^2 + seed SD^2 / K), Satterthwaite df",
          abs(sa["df"] - df) < 1e-9 and abs(sa["ci95"][0] - (pa["mean_diff"] - half)) < 1e-9
          and abs(sa["ci95"][1] - (pa["mean_diff"] + half)) < 1e-9
          and abs(sa["seed_sd"] - float(np.std(want, ddof=1))) < 1e-12)
    ac = out["actor_cluster"]["psnr_model"]["all"]
    asa = ac.get("seed_aware") or {}
    check("per actor: no seed shift, so the win stays and the seed share is small",
          ac["verdict"] == "A wins" and asa.get("verdict") == "A wins"
          and asa["seed_share"] < 0.5, str(asa))
    check("every interpretable actor_cluster row carries seed_aware",
          all("seed_aware" in c for st in out["actor_cluster"].values() for c in st.values()
              if c["interpretable"]))
    log_text = "\n".join(cap.msgs)
    check("log: SEED-AWARE section, and the changed verdict flagged in the headline table",
          "SEED-AWARE INTERVALS" in log_text
          and any(m.startswith("psnr_all") and "<-- seed-aware: tie" in m for m in cap.msgs))

    with _Capture() as one:
        single = pv.compare(str(base / "test"), "A", "B")
    check("a single-seed root: no seed_aware, and a ONE SEED warning",
          "seed_aware" not in single and "seed_aware" not in single["metrics"]["psnr_all"]
          and any("ONE SEED" in m for m in one.msgs))

    f1 = base / "test_seed1" / "A" / "provenance_eval.json"
    orig = f1.read_text()
    f1.write_text(json.dumps({**json.loads(orig), "seed": 7}))
    with _Capture() as stale:
        o2 = pv.compare(merged, "A", "B")
    f1.write_text(orig)
    check("a pass overwritten since the merge: skipped with a warning, compare still runs",
          "seed_aware" not in o2 and o2["n_paired"] == 60
          and any("overwritten since" in m for m in stale.msgs))
    shutil.rmtree(base / "test_seed2" / "B")
    with _Capture() as gone:
        o3 = pv.compare(merged, "A", "B")
    check("a missing pass: skipped with a warning naming it",
          "seed_aware" not in o3 and any("seed 2's pass for B" in m for m in gone.msgs))


def test_seed_aware_people():
    print("\nC4: the people-kept row on a merged root (17 Dec, for the Town15 people test)")
    base = TMP / "seed_aware_people"
    # One person per sample (j == 0). The detector finds it in the target unless
    # i % 5 == 0; A keeps it in seed s when (i + s) % 3 != 0, B when (i + s) % 2 == 0.

    def hook_for(b, s):
        def hook(rows, recs):
            for rec in recs:
                if rec["category"] != "person":
                    continue
                i = int(rec["sample"][1:])
                rec["ped_tgt"] = i % 5 != 0
                rec["ped_coarse"] = i % 4 == 0
                rec["ped_model"] = ((i + s) % 3 != 0) if b == "A" else ((i + s) % 2 == 0)
        return hook

    names = ["fresh_people", "fresh_seed1_people", "fresh_seed2_people"]
    for s, nm in enumerate(names):
        for b in ("A", "B"):
            _write_seed_root(base / nm, b, s, n=60, actors=2, row_hook=hook_for(b, s))
    cwd = os.getcwd()
    try:
        os.chdir(base)                     # merged_from records the roots relative, as on Sol
        with _Capture():
            pv.merge_seeds(names, ["A", "B"], "fresh_seeds3_people")
    finally:
        os.chdir(cwd)
    with _Capture():
        out = pv.compare(str(base / "fresh_seeds3_people"), "A", "B")
    cells = out["actor_cluster"].get("ped_kept", {})
    c = cells.get("person") or {}
    want, lev_a, lev_b = [], [], []
    for s in range(3):
        ka = [(i + s) % 3 != 0 for i in range(60) if i % 5 != 0]
        kb = [(i + s) % 2 == 0 for i in range(60) if i % 5 != 0]
        lev_a.append(float(np.mean(ka)))
        lev_b.append(float(np.mean(kb)))
        want.append(lev_a[-1] - lev_b[-1])
    sa = c.get("seed_aware") or {}
    check("ped_kept on a merged root: the 48 people the target shows, persons only",
          c.get("n") == 48 and "vehicle" not in cells,
          str({k: v.get("n") for k, v in cells.items()}))
    check("...its mean is the mean of the seeds' own differences, and its levels the seeds' mean",
          abs(c.get("mean_diff", 9) - np.mean(want)) < 1e-9
          and abs(c.get("mean_a", 9) - np.mean(lev_a)) < 1e-9
          and abs(c.get("mean_b", 9) - np.mean(lev_b)) < 1e-9,
          f"{c.get('mean_diff')} vs {np.mean(want)}")
    check("...and it carries a seed-aware interval from each seed's own records",
          np.allclose(sa.get("per_seed", []), want, atol=1e-12)
          and len(sa.get("ci95") or []) == 2 and sa["ci95"][0] < c["mean_diff"] < sa["ci95"][1],
          f"{sa.get('per_seed')} vs {want}")


# ─────────────────────────────────────────────────────────────────────────────
#  C6 -- the ViewCrafter comparison on a 16:9 band (2026-10-27)
# ─────────────────────────────────────────────────────────────────────────────
def named_val_iter(_data_dir, _cfg, n, split="val", samples=None):
    """stub_val_iter, but yielding exactly the requested sample names."""
    parts, _ = parts_and_assets()
    for name in (samples or [f"selftest{k}" for k in range(max(1, n))]):
        yield pv._synthetic_batch(CFG, name), 0, parts


BAND_SIZE = (288, 512)                     # 2x a 144x256 band of the 256x256 test frame


def _tgt_and_move():
    b = pv._synthetic_batch(CFG, "x")
    return pv._to_uint8(b["tgt_rgb"][0]), pv._move_from_batch(b, 0, CFG)


def test_band_export():
    print("\nC6: export_band -- ViewCrafter's inputs on a 16:9 band")
    band = pv.default_band(CFG)
    check("default band = the centred 16:9 rows", band == (56, 200), str(band))

    class FakeDS:
        def __init__(self, *a, **k):
            self.samples = [Path(f"/d/Town05_{k:03d}") for k in (5, 1, 9, 3, 7, 2)]
    with pv._patched(CARLADataset=FakeDS):
        s1 = pv.band_subset("d", CFG, "test", 3, 2026)
        s2 = pv.band_subset("d", CFG, "test", 3, 2026)
        s_all = pv.band_subset("d", CFG, "test", 0, 2026)
    check("band_subset: seeded, sorted, n names", s1 == s2 and s1 == sorted(s1) and len(s1) == 3)
    check("band_subset: n = 0 is the whole split, sorted", s_all == sorted(p.name for p in FakeDS().samples))

    out = TMP / "band" / "inputs"
    names = ["selftest_b", "selftest_a"]
    with _Capture(), pv._patched(_val_iter=named_val_iter):
        man = pv.export_band("stub", str(out), samples=names, frames=5, size=BAND_SIZE, cfg=CFG)
    check("manifest: sorted subset, its tag, the band, frames, size",
          man["samples"] == sorted(names) and man["subset"] == pv._subset_tag(names)
          and man["band"] == [56, 200] and man["frames"] == 5 and man["size"] == [288, 512]
          and man["n_exported"] == 2 and man["amodal_completer_tag"] == "", str(man)[:200])
    _, assets = parts_and_assets()
    _tgt, move = _tgt_and_move()
    d = out / "selftest_a"
    fr = [cv2.imread(str(d / f"frame_{k:02d}.png"))[:, :, ::-1] for k in range(5)]
    check("5 frames, each 288x512 RGB", all(f is not None and f.shape == (288, 512, 3) for f in fr))
    check("frame 0 is the photo's band, resized",
          np.array_equal(fr[0], pv._band_up(assets.image, None, band, BAND_SIZE)))

    def expect(mv):
        coarse, hole = pv.render_provenance(assets, mv)[:2]
        img = coarse.copy()
        img[hole.astype(bool)] = 0
        return pv._band_up(img, hole, band, BAND_SIZE), hole
    last, hole = expect(move)
    mid, _h = expect(move.interpolate(0.5))
    check("the last frame is the coarse render at the TARGET move, holes black",
          np.array_equal(fr[4], last))
    check("frame 2 is the render halfway along the path (CameraMove.interpolate(0.5))",
          np.array_equal(fr[2], mid) and not np.array_equal(fr[2], fr[4]))
    hm = cv2.resize(hole[56:200].astype(np.uint8), (512, 288),
                    interpolation=cv2.INTER_NEAREST).astype(bool)
    check("every hole pixel is exactly black", hm.any() and not fr[4][hm].any())
    h4 = cv2.imread(str(d / "hole_04.png"), cv2.IMREAD_GRAYSCALE)
    check("hole_<k>.png: each render's holes (255), frames 1.. only (GEN3C's masks)",
          h4 is not None and np.array_equal(h4 > 0, hm) and (d / "hole_01.png").is_file()
          and not (d / "hole_00.png").exists())
    meta = json.loads((d / "meta.json").read_text())
    check("meta.json records the move and the band",
          meta["band"] == [56, 200] and meta["move_type"] == move.move_type)
    before = (d / "frame_04.png").stat().st_mtime_ns
    with _Capture(), pv._patched(_val_iter=named_val_iter):
        man2 = pv.export_band("stub", str(out), samples=names, frames=5, size=BAND_SIZE, cfg=CFG)
    check("resumable: a second run skips what is there",
          man2["n_exported"] == 2 and (d / "frame_04.png").stat().st_mtime_ns == before)
    with _Capture(), pv._patched(_val_iter=named_val_iter):
        bad = raises(lambda: pv.export_band("stub", str(out), samples=names, frames=5,
                                            size=BAND_SIZE, cfg=CFG, band=(40, 184)))
    check("a different band into the same directory is refused", bad)
    check("a band with the wrong aspect is refused",
          raises(lambda: pv.export_band("stub", str(TMP / "band" / "x"), samples=names,
                                        frames=5, size=BAND_SIZE, cfg=CFG, band=(0, 200))))


def _band_sampler(tgt):
    """sample_novel_view's contract; the target +3 inside the band, black outside."""
    def f(*_a, **_k):
        g = np.zeros_like(tgt)
        g[56:200] = tgt[56:200] + 3
        return g[None]
    return f


def _write_manifest(path, band, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"samples": sorted(names), "subset": pv._subset_tag(names),
                                "band": list(band), "frame_hw": [CFG.image_h, CFG.image_w],
                                "amodal_completer": None, "amodal_completer_tag": ""}))
    return str(path)


def test_band_eval():
    print("\nC6: eval_all --band_manifest / --external_dir, then compare")
    tgt, move = _tgt_and_move()
    _, assets = parts_and_assets()
    names = ["selftest_a", "selftest_b"]
    man = _write_manifest(TMP / "band" / "m.json", (56, 200), names)
    root = TMP / "band" / "results"
    kw = dict(n_samples=0, min_identity_box=8, num_inference_steps=2, cfg=CFG)
    with _Capture(), pv._patched(sample_novel_view=_band_sampler(tgt),
                                 load_bundle=lambda *a, **k: controlnet_bundle(),
                                 _val_iter=named_val_iter, ActorEmbedder=_ContentEmbedder,
                                 PerceptualScorer=_ContentScorer):
        p = pv.eval_all("stub.pt", "stub", str(root / "controlnet" / "provenance_eval.json"),
                        str(root / "controlnet" / "identity_eval.json"), band_manifest=man, **kw)
    r = p["rows"][0]
    want = 10 * math.log10(255.0 ** 2 / 9.0)
    check("scored on the band only: +3 everywhere in it -> 38.59 dB, the black rows ignored",
          p["n_scored"] == 2 and abs(r["psnr_all"] - want) < 1e-6, f"{r['psnr_all']:.3f}")
    coarse, hole = pv.render_provenance(assets, move)[:2]
    check("masks cut to the band too (hole_frac)",
          abs(r["hole_frac"] - round(float(hole[56:200].mean()), 4)) < 1e-9)
    check("the header records band and subset",
          p["band"] == [56, 200] and p["subset"] == pv._subset_tag(names))
    ident = json.loads((root / "controlnet" / "identity_eval.json").read_text())
    full = pv.actor_records(assets, pv.render_provenance(assets, move, with_outside=True)[2], move)
    inside = {x["instance_id"] for x in full
              if x["bbox_xywh"][1] >= 56 and x["bbox_xywh"][1] + x["bbox_xywh"][3] <= 200}
    got = {x["instance_id"] for x in ident["records"] if x["sample"] == "selftest_a"}
    check("per actor: the actors wholly inside the band", got == inside and got, f"{got} vs {inside}")
    cut = _write_manifest(TMP / "band" / "m_cut.json", (120, 248), names)
    with _Capture(), pv._patched(sample_novel_view=_band_sampler(tgt),
                                 load_bundle=lambda *a, **k: controlnet_bundle(),
                                 _val_iter=named_val_iter, ActorEmbedder=_ContentEmbedder,
                                 PerceptualScorer=_ContentScorer):
        pv.eval_all("stub.pt", "stub", str(TMP / "band" / "cut" / "p.json"),
                    str(TMP / "band" / "cut" / "i.json"), band_manifest=cut, **kw)
    keep = {x["instance_id"] for x in full
            if x["bbox_xywh"][1] >= 120 and x["bbox_xywh"][1] + x["bbox_xywh"][3] <= 248}
    cut_ids = ({x["instance_id"] for x in json.loads((TMP / "band" / "cut" / "i.json").read_text())
                ["records"] if x["sample"] == "selftest_a"}
               if (TMP / "band" / "cut" / "i.json").exists() else set())
    check("...and an actor the band cuts is dropped", cut_ids == keep and keep != inside,
          f"{cut_ids} vs {keep}")

    ext = TMP / "band" / "vc_out"
    ext.mkdir(parents=True, exist_ok=True)
    up = cv2.resize(tgt[56:200], (512, 288), interpolation=cv2.INTER_LINEAR)
    for n_ in names:
        cv2.imwrite(str(ext / f"{n_}.png"), up[:, :, ::-1])

    def no_bundle(*a, **k):
        raise AssertionError("an external run must not load a checkpoint")
    with _Capture(), pv._patched(load_bundle=no_bundle, _val_iter=named_val_iter,
                                 ActorEmbedder=_ContentEmbedder, PerceptualScorer=_ContentScorer):
        e = pv.eval_all(None, "stub", str(root / "viewcrafter" / "provenance_eval.json"),
                        str(root / "viewcrafter" / "identity_eval.json"),
                        band_manifest=man, external_dir=str(ext), **kw)
    check("external images: scored without a checkpoint, labelled as such",
          e["backend"] == "viewcrafter" and e["external"] is True and e["epoch"] is None
          and e["band"] == [56, 200] and e["n_scored"] == 2)
    check("...resized from 288x512 back to the band (near-perfect copy of the target)",
          e["rows"][0]["psnr_all"] > 40, f"{e['rows'][0]['psnr_all']:.2f}")
    with _Capture():
        no_man = raises(lambda: pv.eval_all(None, "stub", "x.json", "y.json",
                                            external_dir=str(ext), **kw))
    (ext / "selftest_b.png").rename(ext / "hidden.png")
    with _Capture(), pv._patched(_val_iter=named_val_iter):
        missing = raises(lambda: pv.eval_all(None, "stub", "x.json", "y.json",
                                             band_manifest=man, external_dir=str(ext), **kw))
    (ext / "hidden.png").rename(ext / "selftest_b.png")
    check("refused: external images without a manifest, or with images missing",
          no_man and missing)

    with _Capture(logging.INFO) as cap:
        c = pv.compare(str(root), "viewcrafter", "controlnet")
    check("compare pairs the external run with a checkpoint's band run",
          c["n_paired"] == 2 and c["metrics"]["psnr_all"]["mean_diff"] > 0)
    check("...no EMA warning, and the external side is named",
          not any("DIFFERENT WEIGHT SETS" in m for m in cap.msgs)
          and any("external images on side A" in m for m in cap.msgs))
    other = root.parent / "results_other"
    shutil.copytree(root / "viewcrafter", other / "viewcrafter")
    shutil.copytree(TMP / "band" / "cut", other / "controlnet")
    for f_, g_ in (("p.json", "provenance_eval.json"), ("i.json", "identity_eval.json")):
        (other / "controlnet" / f_).rename(other / "controlnet" / g_)
    with _Capture() as w:
        pv.compare(str(other), "viewcrafter", "controlnet")
    check("...and warns when the two were scored on different bands",
          any("DIFFERENT bands or subsets" in m for m in w.msgs))

    for s in (0, 1):
        sroot = TMP / "band" / ("vc_s0" if s == 0 else "vc_s1") / "viewcrafter"
        with _Capture(), pv._patched(load_bundle=no_bundle, _val_iter=named_val_iter,
                                     ActorEmbedder=_ContentEmbedder,
                                     PerceptualScorer=_ContentScorer):
            pv.eval_all(None, "stub", str(sroot / "provenance_eval.json"),
                        str(sroot / "identity_eval.json"), band_manifest=man,
                        external_dir=str(ext), seed=s, **kw)
    with _Capture():
        pv.merge_seeds([str(TMP / "band" / "vc_s0"), str(TMP / "band" / "vc_s1")],
                       ["viewcrafter"], str(TMP / "band" / "vc_merged"))
    mh = json.loads((TMP / "band" / "vc_merged" / "viewcrafter" / "provenance_eval.json").read_text())
    check("merge_seeds takes external runs; the merge keeps band, subset and the label",
          mh["seeds"] == [0, 1] and mh["band"] == [56, 200] and mh.get("external") is True)


def test_viewcrafter_driver():
    print("\nC6: viewcrafter_band.py against a stand-in ViewCrafter checkout")
    repo = TMP / "band" / "ViewCrafter"
    (repo / "configs").mkdir(parents=True, exist_ok=True)
    (repo / "configs" / "__init__.py").write_text("")
    (repo / "configs" / "infer_config.py").write_text(
        "import argparse\n"
        "def get_parser():\n"
        "    p = argparse.ArgumentParser()\n"
        "    for a, d, t in (('--ckpt_path', './checkpoints/model.ckpt', str),\n"
        "                    ('--config', './configs/inference_pvd_1024.yaml', str),\n"
        "                    ('--ddim_steps', 50, int), ('--ddim_eta', 1.0, float),\n"
        "                    ('--video_length', 25, int), ('--height', 576, int),\n"
        "                    ('--width', 1024, int), ('--device', 'cuda:0', str),\n"
        "                    ('--seed', 123, int), ('--out_dir', './output', str),\n"
        "                    ('--unconditional_guidance_scale', 7.5, float),\n"
        "                    ('--guidance_rescale', 0.7, float),\n"
        "                    ('--prompt', 'Rotating view of a scene', str)):\n"
        "        p.add_argument(a, default=d, type=t)\n"
        "    return p\n")
    (repo / "viewcrafter.py").write_text(
        "import torch\n"
        "CALLS = []\n"
        "class ViewCrafter:\n"
        "    def __init__(self, *a, **k):\n"
        "        raise AssertionError('the driver must not run __init__ (DUSt3R)')\n"
        "    def setup_diffusion(self):\n"
        "        self.diffusion = 'stub'\n"
        "        self.noise_shape = [1, 4, self.opts.video_length,\n"
        "                            self.opts.height // 8, self.opts.width // 8]\n"
        "    def run_diffusion(self, renderings):\n"
        "        assert renderings.dim() == 4 and renderings.shape[-1] == 3\n"
        "        assert float(renderings.min()) >= 0 and float(renderings.max()) <= 1\n"
        "        CALLS.append(tuple(renderings.shape))\n"
        "        return torch.clamp(renderings * 2.0 - 1.0, -1.0, 1.0)\n")
    sys.path.insert(0, HERE)
    import viewcrafter_band as vcb
    inputs = TMP / "band" / "inputs"                   # from test_band_export
    out = TMP / "band" / "vc_driver_out"
    cwd = os.getcwd()
    try:
        rc = vcb.main(["--viewcrafter_dir", str(repo), "--inputs", str(inputs), "--out", str(out),
                       "--seed", "0", "--device", "cpu"])
    finally:
        os.chdir(cwd)
    vmod = sys.modules["viewcrafter"]
    man = json.loads((inputs / "manifest.json").read_text())
    ok = rc == 0 and len(vmod.CALLS) == len(man["samples"])
    for name in man["samples"]:
        got = cv2.imread(str(out / f"{name}.png"))
        last = cv2.imread(str(inputs / name / f"frame_{man['frames'] - 1:02d}.png"))
        ok &= got is not None and np.array_equal(got, last)
    check("one run_diffusion per sample on (frames, 288, 512, 3); the LAST frame is kept", ok,
          str(vmod.CALLS))
    info = json.loads((out / "run_info.json").read_text())
    check("run_info.json: seed, subset, kept frame, settings",
          info["seed"] == 0 and info["subset"] == man["subset"]
          and info["kept_frame"] == man["frames"] - 1 and info["n_present"] == len(man["samples"])
          and info["ddim_steps"] == 50)
    try:
        rc2 = vcb.main(["--viewcrafter_dir", str(repo), "--inputs", str(inputs), "--out", str(out),
                        "--seed", "0", "--device", "cpu"])
    finally:
        os.chdir(cwd)
    check("resumable: a rerun generates nothing new", rc2 == 0
          and len(vmod.CALLS) == len(man["samples"]))
    try:
        clash = raises(lambda: vcb.main(["--viewcrafter_dir", str(repo), "--inputs", str(inputs),
                                         "--out", str(out), "--seed", "1", "--device", "cpu"]))
    finally:
        os.chdir(cwd)
    check("another seed into the same --out is refused", clash)

    # End to end: the stand-in returns its input, so the scored image IS the
    # exported coarse render -- on known pixels it must match the coarse score.
    root = TMP / "band" / "e2e" / "viewcrafter"
    with _Capture(), pv._patched(_val_iter=named_val_iter, ActorEmbedder=_ContentEmbedder,
                                 PerceptualScorer=_ContentScorer):
        e = pv.eval_all(None, "stub", str(root / "provenance_eval.json"),
                        str(root / "identity_eval.json"),
                        band_manifest=str(inputs / "manifest.json"), external_dir=str(out),
                        n_samples=0, min_identity_box=8, cfg=CFG)
    r = e["rows"][0]
    check("export -> driver -> score lines up pixel for pixel (known pixels = coarse render)",
          abs(r["psnr_known"] - r["coarse_psnr_known"]) < 0.5,
          f"{r['psnr_known']:.2f} vs {r['coarse_psnr_known']:.2f}")


def coarse_target_iter(_data_dir, _cfg, n, split="val", samples=None):
    """named_val_iter with every target frame replaced by the coarse render at
    its move, so target and input agree on known pixels and a planted shift,
    colour cast or frame lag is the only difference left to find."""
    parts, assets = parts_and_assets()
    for name in (samples or ["selftest0"]):
        b = pv._synthetic_batch(CFG, name)
        coarse = pv.render_provenance(assets, pv._move_from_batch(b, 0, CFG))[0]
        b["tgt_rgb"] = torch.from_numpy(
            (coarse.astype(np.float32) + 0.5) / 127.5 - 1.0).permute(2, 0, 1)[None]
        yield b, 0, parts


def test_diagnose_external():
    print("\nC6: diagnose_external finds a planted shift, colour cast and frame lag")
    inputs = TMP / "band" / "inputs"                   # from test_band_export
    man = json.loads((inputs / "manifest.json").read_text())
    y0, y1 = man["band"]
    _, assets = parts_and_assets()
    _t, move = _tgt_and_move()
    ref = pv.render_provenance(assets, move)[0][y0:y1]
    up = lambda img: cv2.resize(img, (512, 288), interpolation=cv2.INTER_LINEAR)

    planted = TMP / "band" / "vc_planted"
    planted.mkdir(parents=True, exist_ok=True)
    moved = cv2.warpAffine(ref, np.float32([[1, 0, 3], [0, 1, -2]]), (ref.shape[1], ref.shape[0]),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    cast = np.clip(0.8 * moved.astype(np.float64) + 20, 0, 255).astype(np.uint8)
    cv2.imwrite(str(planted / "selftest_a.png"), up(cast)[:, :, ::-1])         # shift + colour
    shutil.copyfile(inputs / "selftest_b" / f"frame_{man['frames'] - 2:02d}.png",
                    planted / "selftest_b.png")                                # one frame behind
    control = TMP / "band" / "vc_control"
    control.mkdir(parents=True, exist_ok=True)
    for name in man["samples"]:
        cv2.imwrite(str(control / f"{name}.png"), up(ref)[:, :, ::-1])         # as given

    kw = dict(n_grid=4, max_shift=6, cfg=CFG)
    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=coarse_target_iter):
        d = pv.diagnose_external("stub", str(inputs / "manifest.json"), str(planted),
                                 str(TMP / "band" / "diag.json"),
                                 grid=str(TMP / "band" / "diag.png"), **kw)
        c = pv.diagnose_external("stub", str(inputs / "manifest.json"), str(control),
                                 str(TMP / "band" / "diag_control.json"), **kw)
    a = {r["sample"]: r for r in d["rows"]}
    ra, rb = a["selftest_a"], a["selftest_b"]
    check("the planted 3 px right / 2 px up shift is found exactly",
          (ra["shift_dx"], ra["shift_dy"]) == (3, -2), str((ra["shift_dx"], ra["shift_dy"])))
    g, o = np.array(ra["shift_colour_gain"]), np.array(ra["shift_colour_offset"])
    check("...and the colour cast inverted (gain 1.25, offset -25 per channel)",
          np.allclose(g, 1.25, atol=0.05) and np.allclose(o, -25, atol=3), f"{g} {o}")
    check("undoing both recovers the image (+10 dB or more, above 35 dB)",
          ra["psnr_known_shift_colour"] - ra["psnr_known"] >= 10
          and ra["psnr_known_shift_colour"] > 35,
          f"{ra['psnr_known']:.1f} -> {ra['psnr_known_shift_colour']:.1f}")
    check("a frame one step behind the target is caught (offset -1)",
          rb["frame_best_offset"] == -1, str(rb["frame_ncc"]))
    cr = c["rows"]
    check("control: no shift, the target frame, and a colour fit that gains < 0.5 dB",
          all((r["shift_dx"], r["shift_dy"]) == (0, 0) and r["frame_best_offset"] == 0
              and r["psnr_known_colour"] - r["psnr_known"] < 0.5 for r in cr)
          and c["summary"]["shift"]["frac_zero"] == 1.0
          and c["summary"]["frame"]["frac_target_frame_best"] == 1.0,
          str([(r["shift_dx"], r["shift_dy"], r["frame_best_offset"]) for r in cr]))
    check("control: the output matches its own input on known pixels (> 35 dB)",
          all(r["psnr_known_vs_input"] > 35 for r in cr))
    grid = cv2.imread(str(TMP / "band" / "diag.png"))
    check("grid: one strip per sample, five half-size tiles across",
          grid is not None and grid.shape[1] == 5 * (CFG.image_w // 2)
          and grid.shape[0] == 16 + 2 * ((y1 - y0) // 2),
          None if grid is None else str(grid.shape))
    saved = json.loads((TMP / "band" / "diag.json").read_text())
    check("JSON summary carries every decomposition step",
          set(saved["summary"]["psnr_known"]) == {"coarse_input_vs_target", "output_vs_target",
                                                  "after_shift", "after_colour",
                                                  "after_shift_and_colour", "output_vs_its_input"}
          and any("DIAGNOSE EXTERNAL" in m for m in cap.msgs))


def _fakesol(tmp: Path, env_extra: dict, sbatch: str = "pipeline2_provenance.sbatch"):
    """Run an sbatch (pipeline2_provenance.sbatch by default) against a fake
    Sol: module / mamba / conda are no-ops, and `python` is a dispatcher that
    logs every call, runs plan_compares and the JSON readers for real, and
    fakes the GPU commands' outputs (FAKE_STALE=1: a pipeline2_provenance.py
    from before the amodal oracle; =free: from before mask_rgb_free). Files
    already under tmp/proj stay.
    Returns (rc, log lines, stdout+stderr, project dir)."""
    proj, fbin, tdir = tmp / "proj", tmp / "bin", tmp / "tmp"
    for d in (proj, fbin, tdir, proj / "carla_data_amodal"):
        d.mkdir(parents=True, exist_ok=True)
    src = Path(HERE, sbatch).read_text()
    job = src.replace("PROJECT_DIR=/scratch/vshonnav/deepcamera", f"PROJECT_DIR={proj}")
    assert job != src, "PROJECT_DIR line not found"
    (tmp / "job.sbatch").write_text(job)
    for f in ("pipeline2_carla_v2.py", "pipeline2_controlnet.py", "pipeline2_compositional.py",
              "pipeline2_provenance.py", "check_geometry.py", "carla_data_v4_quarantine.tsv",
              "amodal_data.py", "amodal_capture.py", "amodal_completer.py",
              "test_amodal_completer.py"):
        (proj / f).write_text("")
    for name in ("module", "mamba"):
        (fbin / name).write_text("#!/bin/bash\nexit 0\n")
        (fbin / name).chmod(0o755)
    (fbin / "activate").write_text(f"export CONDA_PREFIX={tmp}/conda\n")
    (fbin / "python").write_text(r'''#!/bin/bash
echo "PY $*" >> "$FAKE_LOG"
if [ "$1" = "-c" ]; then
    case "$2" in *json.load*) exec "$REAL_PY" "$@" ;; esac
    exit 0
fi
if [ "$1" = "-" ]; then                      # an environment check, or the run_info heredoc
    cat > /dev/null
    [ -n "${4:-}" ] && printf '{"source_checkpoint": "%s", "ag": "%s", "seed": "%s"}' "$2" "${RUN_AG:-}" "${RUN_SEED:-}" > "$4"
    exit 0
fi
script=$(basename "$1"); shift
case "$script" in
  pipeline2_provenance.py)
    case "$1" in
      plan_compares) exec "$REAL_PY" "$REAL_DIR/pipeline2_provenance.py" "$@" ;;
      eval_all)
        while [ $# -gt 0 ]; do
          case "$1" in --out_provenance) op="$2" ;; --out_identity) oi="$2" ;; esac; shift
        done
        mkdir -p "$(dirname "$op")"; echo '{}' > "$op"; echo '{}' > "$oi" ;;
      export_views)
        while [ $# -gt 0 ]; do [ "$1" = "--output_dir" ] && od="$2"; shift; done
        mkdir -p "$od"
        echo '{"images": [{"id": 0, "camera_move": {"yaw_right_deg": 20.0}}], "annotations": [{"area": 500, "instance_id": 7, "image_id": 0}]}' > "$od/annotations.json" ;;
      coarse_amodal|compare_amodal)
        case " $* " in
          *" --help "*)
            case "${FAKE_STALE:-0}" in
              1)    echo "usage: $1 --data_dir D --split S" ;;
              free) echo "usage: $1 --data_dir D --split S --oracle {mask,mask_rgb}" ;;
              *)    echo "usage: $1 --data_dir D --split S --oracle {mask,mask_rgb,mask_rgb_free}" ;;
            esac
            exit 0 ;;
        esac
        while [ $# -gt 0 ]; do [ "$1" = "--output" ] && o="$2"; shift; done
        echo '{}' > "$o" ;;
    esac ;;
  pipeline2_controlnet.py)
    while [ $# -gt 0 ]; do [ "$1" = "--output_dir" ] && od="$2"; shift; done
    mkdir -p "$od"; touch "$od/checkpoint_epoch0001.pt"; echo "$od/checkpoint_epoch0001.pt" ;;
esac
exit 0
''')
    (fbin / "python").chmod(0o755)
    logf = tmp / "calls.log"
    logf.write_text("")
    env = {"PATH": f"{fbin}:/usr/bin:/bin", "HOME": str(tmp), "TMPDIR": str(tdir),
           "SLURM_JOB_ID": "4242", "FAKE_LOG": str(logf), "REAL_PY": sys.executable,
           "REAL_DIR": HERE, **env_extra}
    p = subprocess.run(["bash", str(tmp / "job.sbatch")], env=env, capture_output=True,
                       text=True, timeout=600, cwd=str(tmp))
    return p.returncode, logf.read_text().splitlines(), p.stdout + p.stderr, proj


def test_sbatch():
    print("\nC3/C4: sbatch -- bash -n, and fake-Sol dry runs of the alias / seed logic")
    import glob
    for f in sorted(glob.glob(os.path.join(HERE, "*.sbatch"))):
        rc = subprocess.run(["bash", "-n", f], capture_output=True).returncode
        if rc:
            check(f"bash -n {os.path.basename(f)}", False)
            break
    else:
        check("bash -n on every sbatch", True)
    sweep_src = Path(HERE, "pipeline2_sweep.sbatch").read_text()
    check("pipeline2_sweep.sbatch: ACTOR_GUIDANCES -> --actor_guidances",
          'ACTOR_GUIDANCES="${ACTOR_GUIDANCES:-}"' in sweep_src
          and "--actor_guidances" in sweep_src)

    # (a) alias as METHOD, seed 2, no figures, no sweep.
    rc, calls, outp, proj = _fakesol(TMP / "sol_a", {
        "BACKENDS": "compositional_parity_adrop__ag5 controlnet",
        "METHOD": "compositional_parity_adrop__ag5", "EVAL_SEED": "2",
        "FIGURES": "0", "SWEEP": "0", "SWEEP_AG": "3 4 5 6"})
    root = proj / "paper_results_v4" / "val_seed2"
    ev = [c for c in calls if " eval_all " in c]
    ev_alias = [c for c in ev if "compositional_parity_adrop__ag5/provenance_eval.json" in c]
    ev_cn = [c for c in ev if "/controlnet/provenance_eval.json" in c]
    check("dry run (a) exits 0", rc == 0, outp[-600:] if rc else "")
    check("plan_compares accepted the alias (alias - controlnet planned)",
          "compositional_parity_adrop__ag5 controlnet head_to_head_compositional_parity_adrop__ag5"
          "_vs_controlnet.json" in outp, outp[-400:])
    check("the alias resolves to checkpoints_comp_v4_parity_adrop",
          any(f"--output_dir {proj}/checkpoints_comp_v4_parity_adrop " in c + " "
              for c in calls if "verify_checkpoints" in c), str([c for c in calls if "verify" in c]))
    check("its eval_all carries --actor_guidance 5 (AG_ARGS) and --seed 2",
          len(ev_alias) == 1 and "--actor_guidance 5" in ev_alias[0] and "--seed 2" in ev_alias[0],
          str(ev_alias))
    check("controlnet's eval_all: --seed 2, no --actor_guidance",
          len(ev_cn) == 1 and "--seed 2" in ev_cn[0] and "--actor_guidance" not in ev_cn[0])
    check("EVAL_SEED=2 writes to val_seed2", (root / "compositional_parity_adrop__ag5").is_dir()
          and str(root) in ev_alias[0] if ev_alias else False)
    ri = json.loads((root / "compositional_parity_adrop__ag5" / "run_info.json").read_text())
    check("run_info.json records the alias's actor guidance and the seed",
          ri.get("ag") == "5" and ri.get("seed") == "2", str(ri))
    check("FIGURES=0 skips export_views / orbit / edit_scene",
          not any(k in c for c in calls for k in (" export_views ", " orbit ", " edit_scene ")))
    check("SWEEP=0 skips the sweep", not any(" sweep " in c for c in calls))
    gal = [c for c in calls if " actor_gallery " in c]
    check("gallery: each column's actor guidance and the seed",
          len(gal) == 1 and "--actor_guidances 5 none" in gal[0] and "--seed 2" in gal[0],
          str(gal))

    # (b) defaults (seed 0, figures and sweep on), an alias with a decimal,
    # SWEEP_AG for the plain compositional backend only.
    rc, calls, outp, proj = _fakesol(TMP / "sol_b", {
        "BACKENDS": "compositional_parity_adrop compositional_parity_adrop__ag4p5 "
                    "compositional_abl_no_actor_tokens_parity controlnet",
        "METHOD": "compositional_parity_adrop", "SWEEP_AG": "3 5"})
    root = proj / "paper_results_v4" / "val"
    ev = [c for c in calls if " eval_all " in c]
    sw = {c.split("--output ")[1].split("/")[-2]: c for c in calls if " sweep " in c}
    check("dry run (b) exits 0", rc == 0, outp[-600:] if rc else "")
    check("defaults: results under val, no --seed, no --actor_guidance on plain backends",
          all(str(root) + "/" in c for c in ev) and not any("--seed" in c for c in ev)
          and not any("--actor_guidance" in c for c in ev if "__ag" not in c), str(ev))
    check("__ag4p5 -> --actor_guidance 4.5, same checkpoint dir as its base",
          any("__ag4p5/provenance_eval.json" in c and "--actor_guidance 4.5" in c for c in ev)
          and sum(f"--output_dir {proj}/checkpoints_comp_v4_parity_adrop " in c + " "
                  for c in calls if "verify_checkpoints" in c) == 2)
    figs = [c for c in calls if any(k in c for k in (" export_views ", " orbit ", " edit_scene "))]
    fig_alias = [c for c in figs if "__ag4p5" in c]
    check("figure commands run, and the alias's carry --actor_guidance 4.5",
          len(fig_alias) == 4 and all("--actor_guidance 4.5" in c for c in fig_alias)
          and not any("--actor_guidance" in c for c in figs if "__ag4p5" not in c),
          f"{len(figs)} figure calls, {len(fig_alias)} for the alias")
    check("SWEEP_AG reaches the plain compositional sweep only",
          "--actor_guidances 3 5" in sw.get("compositional_parity_adrop", "")
          and "--actor_guidances" not in sw.get("controlnet", "x--actor_guidances")
          and "--actor_guidance 4.5" in sw.get("compositional_parity_adrop__ag4p5", "")
          and "--actor_guidances" not in sw.get("compositional_parity_adrop__ag4p5", ""),
          str(sw))
    check("...and not to the no-actor-token ablation's sweep (nothing to guide)",
          "compositional_abl_no_actor_tokens_parity" in sw
          and "--actor_guidance" not in sw["compositional_abl_no_actor_tokens_parity"],
          str(sw.get("compositional_abl_no_actor_tokens_parity")))
    gal = [c for c in calls if " actor_gallery " in c]
    check("gallery passes per-column guidances only when an alias is present",
          len(gal) == 1 and "--actor_guidances none 4.5 none none" in gal[0]
          and "--seed" not in gal[0], str(gal))

    # (c) a controlnet alias is refused before any GPU work.
    rc, calls, outp, proj = _fakesol(TMP / "sol_c", {"BACKENDS": "controlnet__ag5 compositional"})
    check("controlnet__ag5 stops the job at plan_compares",
          rc != 0 and not any(" eval_all " in c for c in calls) and "bad backend name" in outp)
    rc, calls, outp, proj = _fakesol(TMP / "sol_c2", {
        "BACKENDS": "compositional_abl_no_actor_tokens_parity__ag5 controlnet",
        "METHOD": "compositional_parity_adrop"})
    check("...and so does a no-actor-token ablation alias",
          rc != 0 and not any(" eval_all " in c for c in calls) and "bad backend name" in outp)

    # (c3) the baseline on the amodal front-end (2026-10-25): controlnet_alift
    # reads checkpoints_cn_v4_alift and is paired with METHOD and with controlnet.
    m = "compositional_parity_grounded_alift"
    rc, calls, outp, proj = _fakesol(TMP / "sol_c3", {
        "BACKENDS": "controlnet_alift", "METHOD": m, "FIGURES": "0", "SWEEP": "0"})
    check("dry run (controlnet_alift) exits 0", rc == 0, outp[-600:] if rc else "")
    check("controlnet_alift resolves to checkpoints_cn_v4_alift",
          any(f"--output_dir {proj}/checkpoints_cn_v4_alift " in c + " "
              for c in calls if "verify_checkpoints" in c), str([c for c in calls if "verify" in c]))
    check("...its eval_all writes under controlnet_alift/, without --actor_guidance",
          any(" eval_all " in c and "/controlnet_alift/provenance_eval.json" in c
              and "--actor_guidance" not in c for c in calls))
    check("...paired with METHOD (the fair comparison) and with plain controlnet",
          f"{m} controlnet_alift head_to_head_{m}_vs_controlnet_alift.json" in outp
          and "controlnet_alift controlnet head_to_head_controlnet_alift_vs_controlnet.json" in outp,
          outp[-400:])

    # (d) bad EVAL_SEED / SWEEP_AG fail fast.
    rc, calls, outp, _ = _fakesol(TMP / "sol_d", {"EVAL_SEED": "x1"})
    check("EVAL_SEED must be an integer", rc != 0 and "EVAL_SEED" in outp)
    rc, calls, outp, _ = _fakesol(TMP / "sol_e", {"SWEEP_AG": "3 -1"})
    check("SWEEP_AG values are validated up front", rc != 0 and "SWEEP_AG" in outp)
    rc, calls, outp, proj = _fakesol(TMP / "sol_f", {"BACKENDS": "controlnet",
                                                     "EVAL_SEED": "0", "RESULTS_SUFFIX": "x1",
                                                     "FIGURES": "0", "SWEEP": "0"})
    check("RESULTS_SUFFIX appended like the seed suffix (EVAL_SEED=0 adds none)",
          rc == 0 and (proj / "paper_results_v4" / "val_x1" / "controlnet").is_dir())


# ─────────────────────────────────────────────────────────────────────────────
#  C5 -- compare statistics
# ─────────────────────────────────────────────────────────────────────────────
def test_cluster_bootstrap():
    print("\nC5: cluster bootstrap")
    rng = np.random.default_rng(0)
    diffs, groups = [], []
    for g in range(60):
        u = rng.normal(0, 1.0)
        for _ in range(8):
            diffs.append(0.2 + u + rng.normal(0, 0.3))
            groups.append(f"frame{g}")
    m_i, lo_i, hi_i = pv._bootstrap_ci(diffs)
    m_c, lo_c, hi_c = pv._cluster_bootstrap_ci(diffs, groups)
    ratio = (hi_c - lo_c) / (hi_i - lo_i)
    check("strong intra-cluster correlation: cluster CI >= 1.3x the i.i.d. width",
          ratio >= 1.3 and m_i == m_c, f"ratio {ratio:.2f}")
    x = list(rng.normal(0.1, 1.0, 300))
    single = [f"s{i}" for i in range(300)]
    a, b = pv._bootstrap_ci(x), pv._cluster_bootstrap_ci(x, single)
    c = pv._cluster_bootstrap_ci(x, single, seed=11)
    w = a[2] - a[1]
    check("singleton clusters == _bootstrap_ci (same draws, same seed)",
          max(abs(a[i] - b[i]) for i in range(3)) < 1e-9, f"{a} vs {b}")
    check("...and within Monte-Carlo error under another seed",
          abs(c[1] - a[1]) < 0.15 * w and abs(c[2] - a[2]) < 0.15 * w)
    draws = pv._boot_mean_draws(x)
    check("_boot_mean_draws reproduces _bootstrap_ci's percentiles",
          abs(float(np.percentile(draws, 2.5)) - a[1]) < 1e-12)
    check("_boot_p: all draws > 0 -> 0, symmetric -> ~1, clipped to 1",
          pv._boot_p(np.array([0.1, 0.2, 0.3])) == 0.0
          and pv._boot_p(np.array([-1.0, 1.0])) == 1.0
          and pv._boot_p(np.zeros(5)) == 1.0)
    # 2026-10-19 review: np.percentile interpolates, so its CI could exclude 0
    # beside p = 0.050. This dataset is that case: exactly 125 of 5000 draws
    # are >= 0, the linear 97.5th percentile is -0.00037.
    rs = np.random.RandomState(99)
    d = rs.randn(40) + rs.uniform(-0.5, 0.5)
    dr = pv._boot_mean_draws(list(d))
    lo, hi = pv._boot_ci95(dr)
    check("the review's boundary case: p = 0.05 and _boot_ci95 includes 0 (np.percentile "
          "did not)", pv._boot_p(dr) == 0.05 and lo < 0 <= hi
          and float(np.percentile(dr, 97.5)) < 0, f"p {pv._boot_p(dr)} ci [{lo}, {hi}]")
    rs, bad = np.random.RandomState(7), 0
    for t in range(600):
        n_boot = (5000, 1000, 999, 1001, 41)[t % 5]
        x = rs.randn(30) * 0.5 + rs.uniform(-0.4, 0.4)
        dr = pv._boot_mean_draws(list(x), n_boot=n_boot, seed=t)
        lo, hi = pv._boot_ci95(dr)
        bad += ((lo > 0 or hi < 0) != (pv._boot_p(dr) < 0.05))
    check("_boot_ci95 excludes 0 iff _boot_p < 0.05 (600 datasets, n_boot 41..5000)",
          bad == 0, f"{bad} disagreements")


def test_holm():
    print("\nC5: Holm")
    adj = pv._holm([0.01, 0.04, 0.03, 0.005])
    want = [0.03, 0.06, 0.06, 0.02]
    check("matches the hand computation [0.03, 0.06, 0.06, 0.02]",
          all(abs(a - b) < 1e-12 for a, b in zip(adj, want)), str(adj))
    check("clipped at 1 and monotone in the raw p", pv._holm([0.5, 0.6]) == [1.0, 1.0])
    check("one test: unchanged", pv._holm([0.02]) == [0.02])


def test_difference_slope():
    print("\nC5: difference slope")
    rng = np.random.default_rng(3)
    x = list(rng.uniform(0, 60, 80))
    ya = [0.01 * xi + rng.normal(0, 0.1) for xi in x]
    yb = [0.002 * xi + rng.normal(0, 0.1) for xi in x]
    sa, sb = pv._slope_ci(x, ya)[0], pv._slope_ci(x, yb)[0]
    sd = pv._slope_ci(x, [a - b for a, b in zip(ya, yb)])[0]
    check("OLS slope of the paired difference == slope_A - slope_B",
          abs(sd - (sa - sb)) < 1e-10, f"{sd} vs {sa - sb}")
    root = TMP / "slope"
    rows_a = _cmp_rows(60, 0.0, 1)
    rows_b = _cmp_rows(60, 0.0, 2)
    for i, r in enumerate(rows_a):
        r["psnr_all"] += 0.03 * r["delta_mag"]            # A's advantage grows with delta
    _write_cmp(root, "A", rows_a)
    _write_cmp(root, "B", rows_b)
    with _Capture():
        out = pv.compare(str(root), "A", "B")
    dt, ds = out["delta_trend"]["psnr_all"], out["diff_slope"]["psnr_all"]
    check("compare: diff_slope == delta_trend[A] - delta_trend[B] on a common sample set",
          abs(ds["slope_per_10deg"] - (dt["A"]["slope_per_10deg"] - dt["B"]["slope_per_10deg"]))
          < 1e-9)
    check("...and a real growing advantage is SIGNIFICANT", ds["significant"]
          and ds["slope_per_10deg"] > 0)


def test_strata_holm():
    print("\nC5: paired strata (A = B + 0.5 only above the upper delta tercile)")
    rng = np.random.default_rng(5)
    dm = np.arange(120, dtype=float)                     # terciles split at 40 and 80
    noise = rng.normal(0, 0.3, 120)
    for lo, hi in ((0, 40), (41, 80), (81, 119)):        # mean-zero within each tercile,
        sel = (dm >= lo) & (dm <= hi)                    # so the verdicts are fixed by
        noise[sel] -= noise[sel].mean()                  # construction, not by the draw
    diff = np.where(dm > 80, 0.5, 0.0) + noise
    rows_a, rows_b = [], []
    for i in range(120):
        b = 15 + rng.normal(0, 0.5)
        common = {"sample": f"s{i:03d}", "delta_mag": float(dm[i]), "delta_yaw": float(dm[i]),
                  "move_type": "orbit"}
        rows_b.append({**common, "psnr_all": b})
        rows_a.append({**common, "psnr_all": b + float(diff[i])})
    root = TMP / "strata"
    _write_cmp(root, "A", rows_a)
    _write_cmp(root, "B", rows_b)
    with _Capture():
        out = pv.compare(str(root), "A", "B", str(root / "h.json"))
    st = out["strata"]["psnr_all"]
    check("strata are the provenance table's (terciles, move types, turn bins)",
          {"small_delta", "mid_delta", "large_delta", "move_orbit", "turn_60_up"} <= set(st)
          and list(st)[:3] == ["small_delta", "mid_delta", "large_delta"], str(list(st)))
    check("large_delta: A wins after Holm", st["large_delta"]["verdict"] == "A wins"
          and st["large_delta"]["p_holm"] < 0.05)
    check("small_delta and mid_delta: ties after Holm",
          st["small_delta"]["verdict"] == "tie" and st["mid_delta"]["verdict"] == "tie",
          str({k: (st[k]["p_boot"], st[k]["p_holm"]) for k in ("small_delta", "mid_delta")}))
    check("Holm-adjusted p >= raw p for every tested stratum",
          all(c["p_holm"] >= c["p_boot"] for c in st.values() if c["interpretable"]))
    small = [k for k, c in st.items() if c["n"] < 30]
    check("n<30 strata flagged 'not interpretable' and left out of the family",
          small and all(st[k]["verdict"] == "not interpretable" and st[k]["p_holm"] is None
                        for k in small), str(small))
    check("metrics a row set lacks (D-LIFT, P-LIFT_out) get no strata rows",
          set(out["strata"]) == {"psnr_all"})
    check("strata stored in the JSON", "strata" in json.loads((root / "h.json").read_text()))


def test_compare_frontends():
    """Two runs rendered with DIFFERENT coarse views (the amodal front-end's
    completer vs none): every *-LIFT / per-actor *_lift row measures a model
    against its own render, so compare must say so and carry the absolute
    rows that stay fair."""
    print("\ncompare across front-ends (amodal completer vs none)")
    rng = np.random.default_rng(21)
    root = TMP / "frontends"
    recs = {"A": [], "B": []}
    for i in range(40):
        for j in range(2):
            common = {"sample": f"s{i:03d}", "instance_id": j,
                      "category": "person" if j == 0 else "vehicle",
                      "move_type": "orbit" if i % 2 else "inplace",
                      "tgt_visibility": 0.5, "src_visibility": 0.3 + 0.4 * j}
            # A's coarse render is better on its actors (completed), and so is
            # its final image -- but by less, so A's LIFT is the smaller one.
            recs["A"].append({**common, "actor_psnr_coarse": 14.0, "actor_lpips_coarse": 1.0,
                              "actor_psnr_model": 15.0 + rng.normal(0, 0.05),
                              "actor_lpips_model": 0.80 + rng.normal(0, 0.005)})
            recs["B"].append({**common, "actor_psnr_coarse": 12.0, "actor_lpips_coarse": 1.3,
                              "actor_psnr_model": 14.5 + rng.normal(0, 0.05),
                              "actor_lpips_model": 0.90 + rng.normal(0, 0.005)})
    _write_cmp(root, "A", _cmp_rows(40, 0.1, 31), recs["A"], head={"amodal_completer_tag": "f452519c34"})
    _write_cmp(root, "B", _cmp_rows(40, 0.0, 32), recs["B"])
    _write_cmp(root, "B2", _cmp_rows(40, 0.0, 33), recs["B"], head={"amodal_completer_tag": ""})
    with _Capture() as cap:
        out = pv.compare(str(root), "A", "B", str(root / "h.json"))
    check("different front-ends: compare warns that the LIFT rows are not A minus B",
          any("DIFFERENT FRONT-ENDS" in m for m in cap.msgs))
    check("...and records both front-ends and the note in the JSON",
          out["frontends"] == {"a": "f452519c34", "b": ""} and "frontend_note" in out)
    check("absolute whole-image row percep_disocc is scored",
          "percep_disocc" in out["metrics"] and "percep_disocc" in out["diff_slope"])
    check("absolute whole-image row percep_all is scored, and A's lower distance wins",
          "percep_all" in out["metrics"] and "percep_all" in out["diff_slope"]
          and out["metrics"]["percep_all"]["mean_diff"] > 0)
    ac = out["actor_cluster"]
    check("absolute per-actor rows: A's better final image shows as A wins",
          ac["psnr_model"]["all"]["verdict"] == "A wins"
          and ac["percep_model"]["all"]["verdict"] == "A wins")
    check("...while its LIFT, against a better coarse render, reads B wins (why the note exists)",
          ac["psnr_lift"]["all"]["verdict"] == "B wins")
    with _Capture() as cap:
        out2 = pv.compare(str(root), "B2", "B", str(root / "h2.json"))
    check("the same front-end (an old JSON without the field counts as none): no warning",
          not any("DIFFERENT FRONT-ENDS" in m for m in cap.msgs) and "frontend_note" not in out2)


def test_compare_keys_and_actor_cluster():
    print("\nC5: P-LIFT_out/in, MDE80, legacy keys, per-actor cluster block")
    rng = np.random.default_rng(9)
    root = TMP / "keys"
    rows_a, rows_b = _cmp_rows(60, 0.0, 11), _cmp_rows(60, -0.05, 12)
    recs_a, recs_b = [], []
    for i in range(60):
        frame = rng.normal(0, 0.05)                      # shared by the frame's actors
        for j in range(6):
            common = {"sample": f"s{i:03d}", "instance_id": j,
                      "category": "person" if j % 2 == 0 else "vehicle",
                      "move_type": "orbit" if i % 2 else "inplace",
                      "tgt_visibility": 0.2 + 0.1 * j, "src_visibility": 0.1 + 0.15 * j,
                      "actor_psnr_coarse": 12.0, "actor_lpips_coarse": 1.3}
            m = 1.2 + rng.normal(0, 0.01)
            recs_b.append({**common, "actor_psnr_model": 13.0 + rng.normal(0, 0.1),
                           "actor_lpips_model": m})
            recs_a.append({**common, "actor_psnr_model": 13.0 + rng.normal(0, 0.1),
                           "actor_lpips_model": m - 0.01 - frame})
    _write_cmp(root, "A", rows_a, recs_a)
    _write_cmp(root, "B", rows_b, recs_b)
    with _Capture():
        out = pv.compare(str(root), "A", "B", str(root / "h.json"))
    check("P-LIFT_out and P-LIFT_in scored when the rows carry the split",
          "P-LIFT_out" in out["metrics"] and "P-LIFT_in" in out["metrics"]
          and "P-LIFT_out" in out["strata"] and "P-LIFT_out" in out["diff_slope"])
    met = out["metrics"]["P-LIFT"]
    check("MDE80 = 2.8 SD / sqrt(n), beside MDE95",
          abs(out["mde"]["P-LIFT"]["mde80"] - 2.8 * met["sd_of_diffs"] / math.sqrt(met["n"]))
          < 1e-12 and out["mde"]["P-LIFT"]["mde95"] < out["mde"]["P-LIFT"]["mde80"])
    legacy = {"all", "person", "vehicle", "heavily_occluded", "mostly_visible",
              "src_occluded", "src_visible"}
    pa, ac = out["per_actor"]["percep_lift"], out["actor_cluster"]["percep_lift"]
    check("per_actor keeps exactly its legacy strata and keys",
          set(pa) == legacy and set(pa["all"]) == {"mean_diff", "ci95", "win_rate", "cohens_d",
                                                    "median_diff", "n", "significant",
                                                    "skew_note"}, str(sorted(pa)))
    check("actor_cluster adds move_<type>, person&move_orbit, person&src_visible",
          {"move_orbit", "move_inplace", "person&move_orbit", "person&src_visible"} <= set(ac)
          and legacy <= set(ac), str(sorted(ac)))
    a = ac["all"]
    check("cluster CI wider than i.i.d. on frame-correlated actors; deff > 1.3",
          (a["ci95_cluster"][1] - a["ci95_cluster"][0]) > (a["ci95_iid"][1] - a["ci95_iid"][0])
          and a["design_effect"] > 1.3 and a["n_frames"] == 60, str(a))
    check("the verdict follows the cluster CI",
          a["significant"] == (a["ci95_cluster"][0] > 0 or a["ci95_cluster"][1] < 0)
          and a["verdict"] in ("A wins", "B wins", "tie"))
    check("per_actor's i.i.d. numbers are the ones actor_cluster prints as ci95_iid",
          pa["all"]["ci95"] == a["ci95_iid"] and pa["all"]["significant"] == a["significant_iid"])

    check("cells with >= 30 frames are interpretable",
          a["interpretable"] and ac["move_orbit"]["interpretable"]
          and ac["move_orbit"]["n_frames"] == 30)

    # 2026-10-19 review: a stratum from ONE frame (here 12 people on the only
    # orbit) used to get a zero-width cluster CI and a 'wins' verdict on pure
    # noise. Under ACTOR_CLUSTER_MIN_FRAMES frames: no cluster CI, no verdict.
    rs = np.random.RandomState(1)
    rows1, ra1, rb1 = [], [], []
    for i in range(40):
        mt = "orbit" if i == 0 else "inplace"
        rows1.append({"sample": f"s{i:03d}", "move_type": mt, "delta_yaw": 10.0,
                      "delta_mag": 10.0 + i, "psnr_all": 20.0})
        for j in range(12 if i == 0 else 2):
            r = {"sample": f"s{i:03d}", "instance_id": j + 1, "category": "person",
                 "move_type": mt, "tgt_visibility": float(rs.uniform()),
                 "actor_psnr_coarse": 12.0, "actor_psnr_model": 15.0,
                 "actor_lpips_coarse": 0.5, "actor_lpips_model": 0.3}
            rb1.append(r)
            ra1.append(dict(r, actor_psnr_model=15.0 + rs.randn()))     # noise, mean 0
    root1 = TMP / "one_frame"
    _write_cmp(root1, "A", rows1, ra1)
    _write_cmp(root1, "B", rows1, rb1)
    lvl = pv.log.level
    try:
        pv.log.setLevel(logging.INFO)                    # the table rows are INFO
        with _Capture() as cap:                          # (and kept off stdout)
            cap.setLevel(logging.INFO)
            o1 = pv.compare(str(root1), "A", "B")
    finally:
        pv.log.setLevel(lvl)
    pl = o1["actor_cluster"]["psnr_lift"]
    one = [pl[k] for k in ("move_orbit", "person&move_orbit")]
    check("a 1-frame stratum (n=12 actors) is NOT significant: 'not interpretable', "
          "no cluster CI, no deff",
          all(c["n"] == 12 and c["n_frames"] == 1 and not c["significant"]
              and c["verdict"] == "not interpretable" and not c["interpretable"]
              and c["ci95_cluster"] == [None, None] and c["design_effect"] is None
              for c in one), str(one[0]))
    check("...the row says why, and a 40-frame stratum still gets a verdict",
          any("person&move_orbit" in m and "not interpretable" in m for m in cap.msgs)
          and pl["all"]["interpretable"] and pl["all"]["n_frames"] == 40
          and pl["all"]["verdict"] in ("A wins", "B wins", "tie"))
    check("the per_actor block (i.i.d., legacy strata) is untouched by the rule",
          "move_orbit" not in o1["per_actor"]["psnr_lift"]
          and o1["per_actor"]["psnr_lift"]["all"]["ci95"] == pl["all"]["ci95_iid"])

    # An older JSON without the outside/inside split: those metrics are skipped.
    root2 = TMP / "keys_old"
    cols = ("lpips_outside", "coarse_lpips_outside", "lpips_inside", "coarse_lpips_inside")
    _write_cmp(root2, "A", _cmp_rows(40, 0.0, 1, skip_cols=cols))
    _write_cmp(root2, "B", _cmp_rows(40, 0.0, 2, skip_cols=cols))
    with _Capture():
        o2 = pv.compare(str(root2), "A", "B")
    check("older rows without outside/inside: P-LIFT_out/in skipped, nothing crashes",
          "P-LIFT_out" not in o2["metrics"] and "P-LIFT_in" not in o2["metrics"]
          and "P-LIFT_out" not in o2["strata"] and "P-LIFT_out" not in o2["diff_slope"]
          and "P-LIFT" in o2["metrics"])
    # An alias and its base at different epochs is called out.
    root3 = TMP / "alias_epoch"
    _write_cmp(root3, "compositional_x", _cmp_rows(20, 0, 1), head={"epoch": 90})
    _write_cmp(root3, "compositional_x__ag5", _cmp_rows(20, 0, 2),
               head={"epoch": 91, "actor_guidance": 5.0})
    with _Capture() as cap:
        o3 = pv.compare(str(root3), "compositional_x__ag5", "compositional_x")
    check("alias vs base at different epochs -> warned; sampling logged",
          any("DIFFERENT EPOCHS" in m for m in cap.msgs)
          and o3["sampling"]["a"]["actor_guidance"] == 5.0
          and o3["sampling"]["b"]["actor_guidance"] is None)


def test_compare_crowd_strata():
    print("\nC5b: per-actor crowd strata (actors scored in the same frame)")
    rng = np.random.default_rng(21)
    root = TMP / "crowd"
    sizes = [2, 4, 7] * 20                          # 60 frames: 40, 80 and 140 actors
    rows_a, rows_b = _cmp_rows(60, 0.0, 31), _cmp_rows(60, 0.0, 32)
    recs_a, recs_b = [], []
    for i, n in enumerate(sizes):
        for j in range(n):
            common = {"sample": f"s{i:03d}", "instance_id": j, "category": "person",
                      "move_type": "orbit" if i % 2 else "inplace",
                      "tgt_visibility": 0.5, "actor_psnr_coarse": 12.0,
                      "actor_lpips_coarse": 1.3}
            b = 13.0 + rng.normal(0, 0.1)
            recs_b.append({**common, "actor_psnr_model": b, "actor_lpips_model": 1.2})
            # A's lead grows with the crowd: +0.1 dB per other actor in the frame
            recs_a.append({**common, "actor_psnr_model": b + 0.1 * (n - 1),
                           "actor_lpips_model": 1.2})
    _write_cmp(root, "A", rows_a, recs_a)
    _write_cmp(root, "B", rows_b, recs_b)
    with _Capture():
        out = pv.compare(str(root), "A", "B", str(root / "h.json"))
    ac = out["actor_cluster"]["psnr_model"]
    check("actor_cluster has crowd_1-2 / crowd_3-5 / crowd_6up, sized by the frame's actors",
          {c: ac[c]["n"] for c in ("crowd_1-2", "crowd_3-5", "crowd_6up")}
          == {"crowd_1-2": 40, "crowd_3-5": 80, "crowd_6up": 140},
          str({c: ac.get(c, {}).get("n") for c in ("crowd_1-2", "crowd_3-5", "crowd_6up")}))
    check("each crowd stratum's mean is the lead its frames were given",
          all(abs(ac[c]["mean_diff"] - v) < 1e-6
              for c, v in (("crowd_1-2", 0.1), ("crowd_3-5", 0.3), ("crowd_6up", 0.6))),
          str({c: ac[c]["mean_diff"] for c in ("crowd_1-2", "crowd_3-5", "crowd_6up")}))
    check("per_actor (the legacy block) gets no crowd strata",
          not any(k.startswith("crowd_") for k in out["per_actor"]["psnr_model"]))


def test_compare_amodal():
    """compare_amodal (2026-10-27): person / vehicle rows apart from the
    pooled one, a CI that resamples frames, the same answer every time."""
    print("\ncompare_amodal: per category, frame-cluster CI")
    rng = np.random.default_rng(5)

    def run(path, person_gain, frame_noise):
        recs = []
        for i in range(60):
            for j in range(4):
                cat = "person" if j < 2 else "vehicle"
                r = {"sample": f"s{i:03d}", "instance_id": j, "category": cat}
                for part in ("observed", "occluded", "unseen"):
                    db = 15.0 + frame_noise[i] + (person_gain if cat == "person" and
                                                  part == "occluded" else 0.0)
                    db += rng.normal(0, 0.05)
                    r[f"{part}_px"] = 100
                    r[f"{part}_sse_model"] = 3 * 100 * 255.0 ** 2 / 10 ** (db / 10)
                    r[f"{part}_vggp_model"] = 1.0 - db / 100
                recs.append(r)
        rng.shuffle(recs)                        # record order must not matter
        Path(path).write_text(json.dumps({"records": recs, "amodal_completer_tag": ""}))
        return path

    noise = rng.normal(0, 1.0, 60)               # shared by a frame's actors and both runs
    TMP.mkdir(parents=True, exist_ok=True)
    a = run(str(TMP / "am_a.json"), 0.0, noise)
    b = run(str(TMP / "am_b.json"), 1.0, noise + rng.normal(0, 0.5, 60))
    with _Capture():
        out = pv.compare_amodal([a, b])
        again = pv.compare_amodal([a, b])
    cat = out["by_category"][b]
    check("by_category has all / person / vehicle", sorted(cat) == ["all", "person", "vehicle"])
    check("vs_first keeps its shape and is the pooled ('all') rows",
          out["vs_first"][b] == cat["all"] and sorted(out["vs_first"][b]) ==
          ["observed", "occluded", "unseen"])
    p, v = cat["person"]["occluded"], cat["vehicle"]["occluded"]
    check("person / occluded carries the gain, its CI excludes 0",
          abs(p["psnr_diff"] - 1.0) < 0.3 and p["psnr_ci"][0] > 0, str(p))
    check("vehicle / occluded does not", abs(v["psnr_diff"]) < 0.3
          and v["psnr_ci"][0] < 0 < v["psnr_ci"][1], str(v))
    check("pooled occluded is diluted (about half the person gain)",
          abs(cat["all"]["occluded"]["psnr_diff"] - 0.5) < 0.3)
    check("frames counted per row", p["n_frames"] == 60 and p["n_psnr"] == 120)
    check("the same inputs give the same CIs", json.dumps(out, sort_keys=True)
          == json.dumps(again, sort_keys=True))


def _write_cameras(data_dir, pos_of):
    """A camera.json holding only the source pose, per sample -> (x, y)."""
    for s, (x, y) in pos_of.items():
        d = Path(data_dir) / s
        d.mkdir(parents=True, exist_ok=True)
        (d / "camera.json").write_text(json.dumps(
            {"town": "TownT", "source": {"x": x, "y": y, "z": 3.0, "yaw": 0.0}}))


def test_position_clusters():
    """2026-11-09, the fresh-town test's declared rule: compare and
    compare_amodal resample whole CAMERA POSITIONS (camera.json under
    data_dir). Frame-level intervals stay exactly what they were, and
    singleton positions reproduce them number for number."""
    print("\nC5: camera-position clusters (ci_unit)")
    n = 60
    rng = np.random.default_rng(17)
    eff = rng.normal(0, 0.6, 6)                     # one effect per position, shared by its frames
    rows_a, rows_b = _cmp_rows(n, 0.0, 41), _cmp_rows(n, 0.0, 42)
    for i, r in enumerate(rows_a):
        r["psnr_all"] += 0.1 + eff[i % 6]
    recs_a, recs_b = [], []
    for i in range(n):
        for j in range(3):
            common = {"sample": f"s{i:03d}", "instance_id": j, "category": "person",
                      "move_type": "orbit" if i % 2 else "inplace",
                      "tgt_visibility": 0.5, "src_visibility": 0.5,
                      "actor_psnr_coarse": 12.0, "actor_lpips_coarse": 1.3}
            recs_b.append({**common, "actor_psnr_model": 13.0 + rng.normal(0, 0.1),
                           "actor_lpips_model": 1.2})
            recs_a.append({**common, "actor_psnr_model": 13.1 + eff[i % 6] + rng.normal(0, 0.1),
                           "actor_lpips_model": 1.2})
    root = TMP / "positions"
    _write_cmp(root, "A", rows_a, recs_a)
    _write_cmp(root, "B", rows_b, recs_b)
    six = TMP / "positions_six"                     # 6 positions x 10 frames
    _write_cameras(six, {f"s{i:03d}": (100.0 + 10 * (i % 6), -5.04) for i in range(n)})
    single = TMP / "positions_single"               # every frame its own position
    _write_cameras(single, {f"s{i:03d}": (float(i), 0.0) for i in range(n)})
    thirty = TMP / "positions_thirty"               # 30 positions x 2 frames
    _write_cameras(thirty, {f"s{i:03d}": (float(i % 30), 7.0) for i in range(n)})

    check("camera_position_key: '<town>@x,y' at 0.1 m; None without camera.json or source",
          pv.camera_position_key(six / "s000") == "TownT@100.0,-5.0"
          and pv.camera_position_key(six / "nope") is None
          and raises(lambda: pv.position_groups(["s000"], None, "bogus")))
    with _Capture() as cap:
        o_frame = pv.compare(str(root), "A", "B", ci_unit="frame")
        o_auto0 = pv.compare(str(root), "A", "B")                 # no data_dir
    check("auto without --data_dir: frame-level, with a warning; identical to ci_unit frame",
          o_auto0["ci_unit"] == "frame"
          and any("RESAMPLE FRAMES, NOT CAMERA POSITIONS" in m for m in cap.msgs)
          and json.dumps(o_auto0, sort_keys=True) == json.dumps(o_frame, sort_keys=True))
    diffs = [a["psnr_all"] - b["psnr_all"] for a, b in zip(rows_a, rows_b)]
    _m, lo, hi = pv._bootstrap_ci(diffs)
    mf = o_frame["metrics"]["psnr_all"]
    check("frame unit: the headline CI is exactly _bootstrap_ci's, deff 1, MDE unchanged",
          mf["ci95"] == [lo, hi] and mf["design_effect"] == 1.0 and mf["n_clusters"] == n
          and abs(o_frame["mde"]["psnr_all"]["mde95"]
                  - 1.96 * mf["sd_of_diffs"] / math.sqrt(mf["n"])) < 1e-12)
    check("frame unit: per-actor clusters are the frames",
          o_frame["actor_cluster"]["psnr_lift"]["all"]["n_clusters"] == n
          and o_frame["actor_cluster"]["psnr_lift"]["all"]["cluster_unit"] == "frame")

    with _Capture():
        o_six = pv.compare(str(root), "A", "B", data_dir=str(six), ci_unit="position")
        o_six_auto = pv.compare(str(root), "A", "B", data_dir=str(six))
    m6 = o_six["metrics"]["psnr_all"]
    check("6 positions: the CI resamples positions -- wider than the frame CI, deff > 2",
          o_six["ci_unit"] == "position" and o_six["n_clusters"] == 6 and m6["n_clusters"] == 6
          and (m6["ci95"][1] - m6["ci95"][0]) > 1.5 * (mf["ci95"][1] - mf["ci95"][0])
          and m6["design_effect"] > 2.0 and m6["mean_diff"] == mf["mean_diff"], str(m6))
    check("...under 30 positions: no verdict on the headline, strata or per-actor rows",
          m6["verdict"] == "not interpretable" and not m6["significant"]
          and all(not c["interpretable"] for c in o_six["strata"]["psnr_all"].values())
          and all(not c["interpretable"] for c in o_six["actor_cluster"]["psnr_lift"].values()))
    check("...MDE grows by sqrt(deff)",
          abs(o_six["mde"]["psnr_all"]["mde95"]
              - 1.96 * m6["sd_of_diffs"] / math.sqrt(m6["n"]) * math.sqrt(m6["design_effect"]))
          < 1e-12)
    check("auto with every camera.json found == ci_unit position",
          json.dumps(o_six_auto, sort_keys=True) == json.dumps(o_six, sort_keys=True))

    with _Capture():
        o_one = pv.compare(str(root), "A", "B", data_dir=str(single), ci_unit="position")
    a1, af = o_one["actor_cluster"]["psnr_lift"]["all"], o_frame["actor_cluster"]["psnr_lift"]["all"]
    check("one position per frame reproduces the frame-level numbers exactly "
          "(headline, strata, slopes, per-actor)",
          o_one["ci_unit"] == "position"
          and o_one["metrics"]["psnr_all"]["ci95"] == mf["ci95"]
          and o_one["metrics"]["psnr_all"]["design_effect"] == 1.0
          and o_one["diff_slope"]["psnr_all"]["ci95"] == o_frame["diff_slope"]["psnr_all"]["ci95"]
          and o_frame["strata"]["psnr_all"]["move_orbit"]["interpretable"]
          and o_one["strata"]["psnr_all"]["move_orbit"]["ci95"]
          == o_frame["strata"]["psnr_all"]["move_orbit"]["ci95"]
          and a1["ci95_cluster"] == af["ci95_cluster"] and a1["design_effect"] == af["design_effect"])
    with _Capture():
        o_30 = pv.compare(str(root), "A", "B", data_dir=str(thirty), ci_unit="position")
    check("30 positions: interpretable, with a verdict",
          o_30["metrics"]["psnr_all"]["n_clusters"] == 30
          and o_30["metrics"]["psnr_all"]["verdict"] in ("A wins", "B wins", "tie")
          and o_30["actor_cluster"]["psnr_lift"]["all"]["interpretable"])

    (six / "s005" / "camera.json").unlink()
    with _Capture() as cap:
        o_gap = pv.compare(str(root), "A", "B", data_dir=str(six))
    check("a missing camera.json: position refuses, auto falls back to frames and warns",
          raises(lambda: pv.compare(str(root), "A", "B", data_dir=str(six), ci_unit="position"))
          and raises(lambda: pv.compare(str(root), "A", "B", ci_unit="position"))
          and o_gap["ci_unit"] == "frame" and any("s005" in m for m in cap.msgs))
    _write_cameras(six, {"s005": (150.0, -5.04)})

    x = list(rng.uniform(0, 60, 40))
    y = [0.01 * v + rng.normal(0, 0.1) for v in x]
    check("_slope_ci: singleton groups == no groups; shared groups widen it",
          pv._slope_ci(x, y) == pv._slope_ci(x, y, groups=list(range(40)))
          and pv._slope_ci(x, y, groups=[i % 4 for i in range(40)]) != pv._slope_ci(x, y))

    recs = []
    for i in range(n):
        for j in range(2):
            r = {"sample": f"s{i:03d}", "instance_id": j, "category": "person"}
            for part in ("observed", "occluded", "unseen"):
                r[f"{part}_px"] = 100
                r[f"{part}_sse_model"] = 3 * 100 * 255.0 ** 2 / 10 ** (1.5 + 0.01 * j)
                r[f"{part}_vggp_model"] = 0.8
            recs.append(r)
    am_a, am_b = TMP / "pos_am_a.json", TMP / "pos_am_b.json"
    am_a.write_text(json.dumps({"records": recs}))
    am_b.write_text(json.dumps({"records": [dict(r, occluded_sse_model=r["occluded_sse_model"]
                                                 * (0.7 + 0.1 * (int(r["sample"][1:]) % 6)))
                                            for r in recs]}))
    with _Capture():
        c_f = pv.compare_amodal([str(am_a), str(am_b)], ci_unit="frame")
        c_6 = pv.compare_amodal([str(am_a), str(am_b)], data_dir=str(six))
        c_1 = pv.compare_amodal([str(am_a), str(am_b)], data_dir=str(single))
    rf, r6, r1 = (c["by_category"][str(am_b)]["all"]["occluded"] for c in (c_f, c_6, c_1))
    check("compare_amodal: frame unit unchanged, 6 positions -> 6 clusters and no '*', "
          "singletons == frames",
          c_f["ci"] == "frame-cluster bootstrap" and rf["n_clusters"] == n == rf["n_frames"]
          and c_6["ci"] == "position-cluster bootstrap" and r6["n_clusters"] == 6
          and r6["n_frames"] == n and not r6["interpretable"]
          and (r6["psnr_ci"][1] - r6["psnr_ci"][0]) > (rf["psnr_ci"][1] - rf["psnr_ci"][0])
          and r1["psnr_ci"] == rf["psnr_ci"] and c_1["ci_unit"] == "position")

    saved = sys.argv
    try:
        sys.argv = ["p", "compare", "--results_root", "r", "--data_dir", "d", "--ci_unit", "position"]
        a = pv.parse_args()
        sys.argv = ["p", "compare_amodal", "x.json", "y.json"]
        b = pv.parse_args()
        check("CLI: compare --data_dir --ci_unit; compare_amodal defaults to auto, no data_dir",
              (a.data_dir, a.ci_unit) == ("d", "position") and (b.data_dir, b.ci_unit) == (None, "auto"))
    finally:
        sys.argv = saved


def _fake_estimators(depth_scale=1.25, miss_vehicle=True):
    """Stands in for Depth Anything + Mask2Former on the synthetic photo: the
    ground truth with depth 25% too far, the instances renumbered the way a
    panoptic model numbers them, and the vehicle missed (labelled road)."""
    calls = []

    def run(_parts, image_np):
        calls.append(image_np.shape)
        b = pv._synthetic_batch(CFG)           # every synthetic sample has this photo
        photo = ((b["src_rgb"][0].permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).astype(np.uint8)
        assert np.array_equal(image_np, photo), "the estimators were given something else"
        depth = b["src_depth"][0, 0].numpy().astype(np.float32) * depth_scale
        seg = b["src_seg"][0, 0].numpy().astype(np.int32)
        inst = b["src_instance"][0, 0].numpy().astype(np.int32)
        inst = np.where(inst == 11, 1, np.where(inst == 22, 2, 0)).astype(np.int32)
        if miss_vehicle:
            veh = seg == 2
            seg[veh], inst[veh], depth[veh] = 3, 0, 25.0 * depth_scale
        return {"depth_map": depth, "label_map": seg, "instance_map": inst,
                "confidence": np.ones_like(depth), "depth_scale": 1.0,
                "camera_height_est_m": None}
    return run, calls


def _fake_crossfit(root: Path, folds: dict) -> Path:
    """A finished cross-fit folder as finetune_depth.py leaves it, records only:
    {fold: training towns}; fold k's weights hash is k+1 repeated."""
    import pipeline2_carla_v2 as pc
    for k, (fold, towns) in enumerate(folds.items()):
        (root / fold).mkdir(parents=True, exist_ok=True)
        (root / fold / pc.CROSSFIT_RECORD).write_text(json.dumps({
            "fold": fold, "train_towns": list(towns), "base_model": CFG.depth_model_id,
            "weights_sha256": f"{k + 1:x}" * 64}))
    return root


def crossfit_sig(root: Path) -> dict:
    import pipeline2_carla_v2 as pc
    return pc.crossfit_signature(str(root))


def test_estimated_geometry():
    print("\nC7: eval_all --geometry estimated -- the estimators' scene, the ground truth's actors")
    import copy
    run, calls = _fake_estimators()
    pat = dict(sample_novel_view=_seed_stub_sampler,
               load_bundle=lambda *a, **k: controlnet_bundle(), _val_iter=stub_val_iter,
               ActorEmbedder=_ContentEmbedder, PerceptualScorer=_ContentScorer,
               _run_estimators=run)
    root, cache = TMP / "estgeo", TMP / "estgeo_cache"

    def ev(tag, cfg=CFG, **kw):
        d = root / tag
        with _Capture(), pv._patched(**pat):
            pv.eval_all("stub.pt", "stub", str(d / "provenance_eval.json"),
                        str(d / "identity_eval.json"), n_samples=2, min_identity_box=8,
                        num_inference_steps=2, cfg=cfg, **kw)
        return (json.loads((d / "provenance_eval.json").read_text()),
                json.loads((d / "identity_eval.json").read_text()))

    pg, ig = ev("gt")
    check("gt: the estimators are never called", not calls)
    pe, ie = ev("est", geometry="estimated", geometry_cache=str(cache))
    check("estimated: the estimators ran once per photo, on the photo", len(calls) == 2)
    key = lambda recs: {(r["sample"], r["instance_id"]) for r in recs}
    check("the scored actors are the ground truth's: the same (sample, actor) pairs",
          key(ig["records"]) == key(ie["records"]) and len(ie["records"]) >= 2,
          f"{sorted(key(ig['records']))} vs {sorted(key(ie['records']))}")
    check("...the vehicle the estimators missed is still scored, not dropped",
          22 in {r["instance_id"] for r in ie["records"]}
          and all(r["est_n_actors"] < r["n_actors"] for r in pe["rows"]),
          str([(r["n_actors"], r["est_n_actors"]) for r in pe["rows"]]))
    check("...and the model was given the estimators' scene (its coarse render changed)",
          all(a["coarse_psnr_known"] != b["coarse_psnr_known"]
              for a, b in zip(pg["rows"], pe["rows"])))
    check("headers: the estimated run records its estimators, the GT run nothing",
          "geometry" not in pg and "geometry" not in ig
          and pe["geometry"] == ie["geometry"] and pe["geometry"]["mode"] == "estimated"
          and pe["geometry"]["depth_model"] == CFG.depth_model_id
          and pe["geometry"]["camera_height_m"] is None)
    check("every field it writes is classified for merge_seeds",
          all(set(r) <= set(pv._PROV_KEY + pv._PROV_FIXED + pv._PROV_GEN) for r in pe["rows"])
          and all(set(r) <= set(pv._IDENT_KEY + pv._IDENT_FIXED + pv._IDENT_GEN)
                  for r in ie["records"]))

    pe2, _ie2 = ev("est_again", geometry="estimated", geometry_cache=str(cache))
    check("cache: a second pass reuses the maps (no estimator call) and scores identically",
          len(calls) == 2 and pe2["rows"] == pe["rows"])
    cfg_h = copy.deepcopy(CFG)
    cfg_h.real_camera_height_m = 1.6
    ph, _ih = ev("est_h", cfg=cfg_h, geometry="estimated", geometry_cache=str(cache))
    check("cache (2026-11-01): it holds the RAW maps, so another camera height reuses them "
          "(no estimator call) and calibrates on load",
          len(calls) == 2 and len([d for d in cache.iterdir() if d.is_dir()]) == 1
          and ph["geometry"]["camera_height_m"] == 1.6)
    cfg_r = copy.deepcopy(CFG)
    cfg_r.real_depth_ruler_m = 1.7
    pr, _ir = ev("est_r", cfg=cfg_r, geometry="estimated", geometry_cache=str(cache))
    check("--depth_ruler (2026-10-31): in the header and applied to the cached maps; the plain "
          "estimated header has neither calibration key (every earlier tag unchanged)",
          pr["geometry"]["depth_ruler_m"] == 1.7 and "depth_global_scale" not in pr["geometry"]
          and not {"depth_ruler_m", "depth_global_scale"} & set(pe["geometry"])
          and len(calls) == 2 and len([d for d in cache.iterdir() if d.is_dir()]) == 1
          and all(abs(r["est_depth_scale"] - 1.0) > 0.05 for r in pr["rows"])
          and all(r["est_depth_scale"] == 1.0 for r in pe["rows"]),
          str([(r["est_depth_scale"], q["est_depth_scale"]) for r, q in zip(pr["rows"], pe["rows"])]))
    check("...and refused without --geometry estimated", raises(lambda: ev("bad4", cfg=cfg_r)))
    cfg_e = copy.deepcopy(CFG)
    cfg_e.real_depth_edge_tau = 0.01
    pe3, _ie3 = ev("est_e", cfg=cfg_e, geometry="estimated", geometry_cache=str(cache))
    check("--depth_edge_tau (2026-11-01): in the header but not a cache key -- the plain maps are "
          "reused, their edges found on load -- the share left out recorded per row, more holes",
          pe3["geometry"]["depth_edge_tau"] == 0.01 and "depth_edge_tau" not in pe["geometry"]
          and len(calls) == 2 and len([d for d in cache.iterdir() if d.is_dir()]) == 1
          and all(0.0 < r["est_edge_frac"] < 0.5 for r in pe3["rows"])
          and all("est_edge_frac" not in r for r in pe["rows"])
          and all(b["hole_frac"] >= a["hole_frac"] for a, b in zip(pe["rows"], pe3["rows"]))
          and any(b["hole_frac"] > a["hole_frac"] for a, b in zip(pe["rows"], pe3["rows"])),
          str([(r.get("est_edge_frac"), r["hole_frac"]) for r in pe3["rows"]]))
    check("...every field still classified for merge_seeds; refused without --geometry estimated",
          all(set(r) <= set(pv._PROV_KEY + pv._PROV_FIXED + pv._PROV_GEN) for r in pe3["rows"])
          and raises(lambda: ev("bad5", cfg=cfg_e)))

    pr_nc, _ = ev("est_r_nocache", cfg=cfg_r, geometry="estimated")
    check("...and without a cache (the estimators run) the same calibration scores the same",
          len(calls) == 4 and pr_nc["rows"] == pr["rows"])
    check("--camera_height / --geometry_cache without --geometry estimated is refused",
          raises(lambda: ev("bad", cfg=cfg_h))
          and raises(lambda: ev("bad2", geometry_cache=str(cache)))
          and raises(lambda: ev("bad3", geometry="lidar")))

    # 2026-11-10: --depth_crossfit, the depth model fine-tuned on the training
    # towns, cross-fitted by town (finetune_depth.py's folder).
    xf = _fake_crossfit(TMP / "estgeo_xf", {"holdout_Town10HD": ["Town01"],
                                            "all": ["Town01", "Town10HD"]})
    asked = []

    def run_xf(_parts, image_np, depth_model=None):
        asked.append(depth_model)
        return run(_parts, image_np)
    cfg_x = copy.deepcopy(CFG)
    cfg_x.depth_crossfit_dir = str(xf)
    pat["_run_estimators"] = run_xf
    try:
        px, _ix = ev("est_xf", cfg=cfg_x, geometry="estimated", geometry_cache=str(cache))
        n_dirs = len([d for d in cache.iterdir() if d.is_dir()])
        px2, _ix2 = ev("est_xf2", cfg=cfg_x, geometry="estimated", geometry_cache=str(cache))
        n_asked = len(asked)
        rec = xf / "all" / "finetune.json"
        r_ = json.loads(rec.read_text())
        r_["weights_sha256"] = "f" * 64
        rec.write_text(json.dumps(r_))
        px3, _ix3 = ev("est_xf3", cfg=cfg_x, geometry="estimated", geometry_cache=str(cache))
    finally:
        pat["_run_estimators"] = run
    check("--depth_crossfit (2026-11-10): each photo's depth from the fold that never saw its "
          "town (an un-prefixed legacy name is Town10HD); the header names the folds by their "
          "weights; the maps get a cache of their own",
          n_asked == 2 and all(Path(a).name == "holdout_Town10HD" for a in asked)
          and px["geometry"]["depth_crossfit"] == {
              "base": CFG.depth_model_id,
              "folds": {"holdout_Town10HD": "1" * 12, "all": "2" * 12}}
          and "depth_crossfit" not in pe["geometry"] and n_dirs == 2, str(asked))
    check("...a second pass reuses that cache; a retrained fold (new weights) re-runs the "
          "estimators into a new one",
          px2["rows"] == px["rows"] and len(asked) == 4
          and len([d for d in cache.iterdir() if d.is_dir()]) == 3
          and px3["geometry"]["depth_crossfit"]["folds"]["all"] == "f" * 12)
    check("...refused without --geometry estimated; the run's description names the fine-tune",
          raises(lambda: ev("bad6", cfg=cfg_x))
          and "cross-fitted by town (2 folds)" in pv._geometry_desc(px))
    pick = lambda name: Path(pv._depth_model_for(cfg_x, name)).name
    check("_depth_model_for: a val / test town's frame -> all/, a legacy one -> Town10HD's fold, "
          "a training town without its fold -> refused; no folder -> the configured model",
          pick("Town02_000001") == "all" and pick("Town05_000007") == "all"
          and pick("000123") == "holdout_Town10HD"
          and raises(lambda: pv._depth_model_for(cfg_x, "Town01_000003"), ValueError)
          and pv._depth_model_for(CFG, "Town01_000003") is None)
    saved = sys.argv
    try:
        sys.argv = ["p", "eval_all", "--checkpoint", "c", "--data_dir", "d", "--geometry",
                    "estimated", "--depth_crossfit", "xf"]
        ok = pv.parse_args().depth_crossfit == "xf"
    finally:
        sys.argv = saved
    check("CLI: eval_all --depth_crossfit", ok)

    b = pv._synthetic_batch(CFG)
    for k in ("src_depth", "src_seg", "src_instance", "actors_meta_json"):
        b[k] = None                                      # reading any of them would fail
    parts, _ = parts_and_assets()
    with pv._patched(_run_estimators=run):
        a = pv.scene_from_carla_batch_estimated(b, 0, CFG, parts)
    check("the estimated scene reads only the photo (GT fields can be absent)",
          len(a.persons) == 1 and len(a.vehicles) == 0, f"{len(a.persons)} / {len(a.vehicles)}")

    with _Capture(logging.INFO) as cap:
        out = pv.compare(str(root), "gt", "est", str(root / "h.json"))
    note = next((m for m in cap.msgs if "DIFFERENT FRONT-ENDS" in m), "")
    check("compare: GT vs estimated geometry is flagged as different front-ends",
          "estimated geometry" in note and "ground-truth geometry" in note
          and out["geometry"]["a"] is None and out["geometry"]["b"]["mode"] == "estimated")
    check("...and the per-actor table pairs every actor",
          any(f"({len(ie['records'])} actors matched" in m for m in cap.msgs))

    m1, m2 = TMP / "estgeo_merge" / "gt", TMP / "estgeo_merge" / "est"
    for src, dst, seed in ((root / "gt", m1 / "comp", 0), (root / "est", m2 / "comp", 1)):
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("provenance_eval.json", "identity_eval.json"):
            js = json.loads((src / fn).read_text())
            js["seed"] = seed
            (dst / fn).write_text(json.dumps(js))
    try:
        with _Capture():
            pv.merge_seeds([str(m1), str(m2)], ["comp"], str(TMP / "estgeo_merge" / "out"))
        msg = ""
    except SystemExit as e:
        msg = str(e)
    check("merge_seeds refuses to average a GT pass with an estimated one",
          "geometry" in msg, msg[:160])

    saved = sys.argv
    try:
        sys.argv = ["p", "eval_all", "--checkpoint", "c", "--data_dir", "d",
                    "--geometry", "estimated", "--geometry_cache", "gc", "--camera_height", "1.5",
                    "--depth_edge_tau", "0.01"]
        a = pv.parse_args()
        ok = (a.geometry, a.geometry_cache, a.camera_height, a.depth_edge_tau) == (
            "estimated", "gc", 1.5, 0.01)
        sys.argv = ["p", "eval_all", "--checkpoint", "c", "--data_dir", "d", "--geometry", "x"]
        with _Capture():
            ok &= raises(pv.parse_args)
    finally:
        sys.argv = saved
    check("CLI: eval_all --geometry / --geometry_cache / --camera_height / --depth_edge_tau", ok)


def test_geometry_week1():
    print("\nC7: one model, estimated vs ground-truth geometry (compare --results_root_b); "
          "inspect_geometry")
    import copy
    run, calls = _fake_estimators()
    pat = dict(sample_novel_view=_seed_stub_sampler,
               load_bundle=lambda *a, **k: controlnet_bundle(), _val_iter=stub_val_iter,
               ActorEmbedder=_ContentEmbedder, PerceptualScorer=_ContentScorer,
               _run_estimators=run)
    gt_root, est_root, cache = TMP / "w1" / "val", TMP / "w1" / "val_estgeo", TMP / "w1" / "cache"

    def ev(root, **kw):
        d = root / "m"
        with _Capture(), pv._patched(**pat):
            pv.eval_all("stub.pt", "stub", str(d / "provenance_eval.json"),
                        str(d / "identity_eval.json"), n_samples=2, min_identity_box=8,
                        num_inference_steps=2, cfg=CFG, **kw)
    ev(gt_root)
    ev(est_root, geometry="estimated", geometry_cache=str(cache))
    with _Capture(logging.INFO) as cap:
        pv.compare(str(est_root), "m", "m", str(est_root / "geo_m.json"),
                   results_root_b=str(gt_root))
    log_ = " ".join(cap.msgs)
    check("compare --results_root_b pairs a model's estimated run with its own GT run: both "
          "roots named, the front-ends flagged as different, all actors paired",
          f"A from {est_root}, B from {gt_root}" in log_ and "DIFFERENT FRONT-ENDS" in log_
          and "2 matched samples" in log_, log_[:300])
    with _Capture(logging.INFO) as cap:
        pv.compare(str(gt_root), "m", "m")
    check("...and without it B is read from the same root as before",
          "A from" not in " ".join(cap.msgs) and "DIFFERENT FRONT-ENDS" not in " ".join(cap.msgs))

    n_calls = len(calls)
    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=stub_val_iter, _run_estimators=run):
        out = pv.inspect_geometry("unused", str(TMP / "w1" / "inspect"), cfg=copy.deepcopy(CFG),
                                  n_samples=2, geometry_cache=str(cache))
    s = out["summary"]
    check("inspect_geometry reads the cache eval_all filled (the estimators do not run again)",
          len(calls) == n_calls and s["n_samples"] == 2)
    check("depth: the estimators' 25% scale error, and much less once it is divided out (only "
          "the missed vehicle's pixels stay wrong)",
          abs(s["depth"]["scale_median"] - 1.25) < 1e-3 and s["depth"]["absrel"] >= 0.25
          and s["depth"]["absrel_scaled"] < s["depth"]["absrel"] - 0.2, str(s["depth"]))
    iou = s["label_iou"]
    check("labels: people and sky found, the missed vehicle's IoU is 0",
          iou["person"] == 1.0 and iou["sky"] == 1.0 and iou["vehicle"] == 0.0
          and 0.0 < iou["road"] < 1.0, str(iou))
    ps, vs = s["persons"], s["vehicles"]
    check("actors: both people found, placed 2.25 m (25%) too far; both vehicles missed",
          (ps["gt"], ps["matched"], ps["recall"]) == (2, 2, 1.0)
          and abs(ps["depth_err_median_m"] - 2.25) < 1e-3 and abs(ps["depth_rel_median"] - 0.25) < 1e-3
          and ps["pos_err_median_m"] >= 2.25 - 1e-3
          and (vs["gt"], vs["est"], vs["recall"], vs["precision"]) == (2, 0, 0.0, None),
          f"{ps} | {vs}")
    c = s["coarse"]
    check("coarse: both renders scored where both render",
          all(0.0 <= c[k] <= 1.0 for k in ("hole_gt", "hole_est"))
          and c["psnr_gt"] is not None and c["psnr_est"] is not None, str(c))
    img = cv2.imread(str(TMP / "w1" / "inspect" / "inspect_geometry.png"))
    check("writes the JSON, and a picture grid: a header and one row per sample, 8 tiles across",
          (TMP / "w1" / "inspect" / "inspect_geometry.json").exists() and img is not None
          and img.shape[:2] == (24 + 2 * 192, 8 * 192)
          and any("INSPECT GEOMETRY" in m for m in cap.msgs),
          None if img is None else str(img.shape))
    saved = sys.argv
    try:
        sys.argv = ["p", "inspect_geometry", "--data_dir", "d", "--geometry_cache", "gc",
                    "--camera_height", "1.6", "--n_samples", "5"]
        a = pv.parse_args()
        ok = (a.geometry_cache, a.camera_height, a.n_samples, a.n_figure) == ("gc", 1.6, 5, 6)
        sys.argv = ["p", "compare", "--results_root", "r", "--results_root_b", "g"]
        ok &= pv.parse_args().results_root_b == "g"
    finally:
        sys.argv = saved
    check("CLI: inspect_geometry; compare --results_root_b", ok)


def test_geometry_variants():
    print("\nC7: inspect_geometry's partial oracles and depth calibrations (2026-10-31)")
    import copy
    run, calls = _fake_estimators()             # depth 25% too far, the vehicle missed
    root = TMP / "w2"
    pat = dict(_val_iter=stub_val_iter, _fit_iter=stub_val_iter, _run_estimators=run)
    with _Capture(logging.INFO) as cap, pv._patched(**pat):
        out = pv.inspect_geometry("unused", str(root / "v"), cfg=copy.deepcopy(CFG), n_samples=2,
                                  geometry_cache=str(root / "cache"), fit_split="train", fit_n=2)
    fit, cal, s = out["fit"], out["calibration"], out["summary"]
    f = CFG.focal_length
    b = pv._synthetic_batch(CFG)
    pm = b["src_seg"][0, 0].numpy() == 1
    ys = np.nonzero(pm)[0]
    true_h = (ys.max() - ys.min()) * 9.0 / f                # the synthetic person, at 9 m
    check("fit (train): the model's median scale, the ruler's true-scale person height; no "
          "ground fits the synthetic flat road, so no camera height",
          fit["n_samples"] == 2 and abs(fit["global_scale"] - 1.25) < 1e-6
          and abs(fit["ruler_m"] - true_h) < 1e-4 and fit["camera_height_m"] is None
          and fit["ruler_frames"] == 2 and abs(fit["scale_err_left"]["global"]["median"]) < 1e-6
          and abs(fit["scale_err_left"]["none"]["median"] - math.log(1.25)) < 1e-6, str(fit)[:400])
    check("...and the variants take their constants from it",
          cal["global_scale"] == fit["global_scale"] and cal["ruler_m"] == fit["ruler_m"]
          and cal["camera_height"] is None
          and cal["from"] == {"global_scale": "fit on train", "ruler_m": "fit on train",
                              "camera_height": None}, str(cal))
    v = s["variants"]
    check("every variant but the fixed camera height (no constant for it); since 1 Nov the depth-"
          "shape ones and one ruler_edge per default tau too",
          list(v) == [n for n in pv._variant_names(cal) if n != "scale_height"]
          and [n for n in v if n.startswith("ruler_edge")] == ["ruler_edge0.005", "ruler_edge0.01",
                                                                "ruler_edge0.02"]
          and "remap" in v, str(list(v)))
    check("the est rows keep the model's scale (summary as before)",
          abs(s["depth"]["scale_median"] - 1.25) < 1e-3
          and abs(v["est"]["scale_err_median"] - math.log(1.25)) < 1e-6)
    check("scale_oracle / scale_global / scale_ruler put the depth at the true scale",
          all(abs(v[k]["scale_err_median"]) < 1e-5 for k in ("scale_oracle", "scale_global",
                                                              "scale_ruler")),
          str({k: v[k]["scale_err_median"] for k in v}))
    rows = [r["variants"] for r in out["rows"]]
    check("...the ruler measured the one standing person in each frame, no fallback",
          all(r["scale_ruler"]["people"] == 1 and not r["scale_ruler"]["fell_back"]
              and abs(r["scale_ruler"]["factor"] - 0.8) < 1e-5 for r in rows))
    check("scale_height_true: no ground to fit -> applied as no calibration, and counted",
          v["scale_height_true"]["fell_back"] == 2
          and abs(v["scale_height_true"]["scale_err_median"] - math.log(1.25)) < 1e-6)
    check("people: placed 25% too far by est, at their true depth once the scale or the "
          "depth comes from the ground truth",
          abs(v["est"]["persons_depth_rel_median"] - 0.25) < 1e-4
          and all(abs(v[k]["persons_depth_rel_median"]) < 1e-4
                  for k in ("scale_oracle", "labels_gt", "depth_gt", "gt")))
    check("labels_gt finds the vehicle the estimators missed; depth_gt does not",
          all(len(r["labels_gt"]["vehicles_depth_rel"]) == 1 and not r["depth_gt"]["vehicles_depth_rel"]
              and not r["est"]["vehicles_depth_rel"] for r in rows))
    check("one pixel set per frame for every variant, and the gap is est 0 -> gt 1",
          all(len({x["px_all"] for x in r.values()}) == 1 and next(iter(r.values()))["px_all"] > 0
              for r in rows)
          and v["est"]["gap_closed"] == 0.0 and abs(v["gt"]["gap_closed"] - 1.0) < 1e-9
          and v["est"]["vs_est"] == 0.0 and v["gt"]["vs_est_ci"][0] is not None, str(v["gt"]))
    img = cv2.imread(str(root / "v" / "inspect_variants.png"))
    check("inspect_variants.png: est, scale_ruler, ruler_edge0.01, scale_oracle, lowfreq_oracle, "
          "depth_gt, gt, target per frame; both tables and the fit logged",
          img is not None and img.shape[:2] == (24 + 2 * 192, 8 * 192)
          and any("VARIANTS" in m for m in cap.msgs) and any("FIT on 2 train" in m for m in cap.msgs)
          and any("DEPTH SHAPE" in m for m in cap.msgs)
          and any("depth remap, true / est" in m for m in cap.msgs),
          None if img is None else str(img.shape))

    # The depth's shape (2026-11-01). The fake estimators' depth is the truth
    # times 1.25 except the missed vehicle (a road patch at 25 m x 1.25).
    lut = fit["depth_remap"]
    check("fit: the depth remap is the model's 1 / 1.25 in every est-depth bin, and leaves no "
          "scale error", lut is not None and len(lut["log_est_m"]) >= 2
          and all(abs(r - math.log(0.8)) < 1e-6 for r in lut["log_ratio"])
          and fit["scale_err_left"]["remap"]["median"] < 1e-6
          and v["remap"]["scale_err_median"] < 1e-5 and cal["depth_remap"] == lut, str(lut))
    check("edge_oracle leaves out the pixels the model gets > 25% wrong at the true scale -- here "
          "the missed vehicle -- and lowfreq_oracle keeps the true scale",
          all(0.0 < r["edge_oracle"]["edge_frac"] < 0.1 for r in rows)
          and v["edge_oracle"]["hole"] > v["scale_oracle"]["hole"]
          and v["lowfreq_oracle"]["scale_err_median"] < 1e-5,
          str({k: (v[k]["hole"], v[k]["edge_frac"], v[k]["scale_err_median"]) for k in
               ("scale_oracle", "lowfreq_oracle", "edge_oracle")}))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dg_ = 5.0 + 20.0 * yy / H
    ok_ = np.ones((H, W), bool)
    ok_[:8] = False                                           # e.g. sky: no truth there
    smooth = dg_ * np.exp(0.3 * np.sin(xx / W * np.pi))       # a shape error at the scale of regions
    edge = dg_.copy()
    edge[:, W // 2:W // 2 + 3] *= 1.6                         # a 3 px error, as at an edge
    lf_s, lf_e = pv._lowfreq_oracle(smooth, dg_, ok_), pv._lowfreq_oracle(edge, dg_, ok_)
    err = lambda d: np.abs(d / dg_ - 1.0)[ok_]
    check("_lowfreq_oracle: a smooth shape error is taken out, a 3 px one mostly stays",
          np.median(err(lf_s)) < 0.01 < np.median(err(smooth))
          and err(lf_e).max() > 0.3 and np.median(err(lf_e)) < 0.01,
          f"{np.median(err(smooth)):.3f} -> {np.median(err(lf_s)):.4f}; edge max {err(lf_e).max():.3f}")
    re_ = [r[n] for r in rows for n in ("ruler_edge0.005", "ruler_edge0.01", "ruler_edge0.02")]
    check("ruler_edge<tau>: the ruler's depth with the person's rim left out, fewer edges as tau "
          "grows; its people stay at the true depth",
          all(r["factor"] == rows[0]["scale_ruler"]["factor"] for r in re_)
          and all(0.0 < r["edge_frac"] < 0.2 for r in re_)
          and v["ruler_edge0.005"]["edge_frac"] >= v["ruler_edge0.01"]["edge_frac"]
          >= v["ruler_edge0.02"]["edge_frac"]
          and abs(v["ruler_edge0.01"]["persons_depth_rel_median"]) < 1e-4,
          str({n: v[n]["edge_frac"] for n in v if n.startswith("ruler_edge")}))
    check("fill columns: every variant scored on the pixels the source could have seen (GT's "
          "render plus its disocclusions), vs scale_ruler paired with a CI; gt paints over none",
          all(r[n]["px_fill_all"] >= r["gt"]["px_all"] for r in rows for n in r)
          and all(len({x["px_fill_all"] for x in r.values()}) == 1 for r in rows)
          and v["scale_ruler"]["vs_ruler_fill"] == 0.0 and v["gt"]["streak"] == 0.0
          and v["est"]["vs_ruler_fill_ci"][0] is not None
          and all(0.0 <= v[n]["streak"] <= 1.0 for n in v),
          str({n: (v[n]["psnr_fill"], v[n]["streak"]) for n in v})[:400])
    with _Capture(), pv._patched(**pat):
        o0 = pv.inspect_geometry("unused", str(root / "v0"), cfg=copy.deepcopy(CFG), n_samples=2,
                                 geometry_cache=str(root / "cache"), fit_split="train", fit_n=2,
                                 edge_taus=())
    same = all(r0["variants"][n][k] == r["variants"][n][k] for r0, r in zip(o0["rows"], out["rows"])
               for n in pv.GEO_VARIANTS if n in r["variants"]
               for k in ("px_all", "sse_all", "px_person", "sse_person"))
    check("the 31 Oct variants score exactly as before on their pixel set, whatever is added; "
          "edge_taus=() renders no ruler_edge",
          same and not [n for n in o0["summary"]["variants"] if n.startswith("ruler_edge")])

    with _Capture(), pv._patched(**pat):
        o2 = pv.inspect_geometry("unused", str(root / "v2"), cfg=copy.deepcopy(CFG), n_samples=2,
                                 geometry_cache=str(root / "cache"), camera_height=2.0,
                                 ruler_m=1.0, global_scale=2.0)
    c2 = o2["calibration"]
    check("arguments win over the fit; a fixed camera height adds scale_height (it falls back "
          "here: no ground)",
          (c2["global_scale"], c2["ruler_m"], c2["camera_height"]) == (2.0, 1.0, 2.0)
          and c2["from"]["ruler_m"] == "argument" and "scale_height" in o2["summary"]["variants"]
          and o2["summary"]["variants"]["scale_height"]["fell_back"] == 2
          and o2["fit"] is None and o2["geometry"]["camera_height_m"] is None, str(c2))
    with _Capture(), pv._patched(**pat):
        o3 = pv.inspect_geometry("unused", str(root / "v3"), cfg=copy.deepcopy(CFG), n_samples=2,
                                 geometry_cache=str(root / "cache"), variants=False)
    check("variants=False: as before 31 Oct (no variants, no calibration, no second figure); "
          "the cache is reused throughout",
          "variants" not in o3["summary"] and o3["calibration"] is None
          and not (root / "v3" / "inspect_variants.png").exists() and len(calls) == 2,
          f"{len(calls)} estimator calls")
    saved = sys.argv
    try:
        sys.argv = ["p", "inspect_geometry", "--data_dir", "d", "--fit_split", "train", "--fit_n",
                    "50", "--depth_ruler", "1.7", "--depth_global_scale", "1.4", "--no_variants",
                    "--depth_model", "dm", "--seg_model", "sm"]
        a = pv.parse_args()
        ok = (a.fit_split, a.fit_n, a.depth_ruler, a.depth_global_scale, a.no_variants,
              a.depth_model, a.seg_model, a.edge_taus) == ("train", 50, 1.7, 1.4, True, "dm", "sm",
                                                           pv.GEO_EDGE_TAUS)
        for arg, want in (("0.004,0.008", (0.004, 0.008)), ("none", ())):
            sys.argv = ["p", "inspect_geometry", "--data_dir", "d", "--edge_taus", arg]
            ok &= pv.parse_args().edge_taus == want
        for bad in ("-1", "0", "x", ""):
            sys.argv = ["p", "inspect_geometry", "--data_dir", "d", "--edge_taus", bad]
            with _Capture():
                ok &= raises(pv.parse_args)
        sys.argv = ["p", "eval_all", "--checkpoint", "c", "--data_dir", "d", "--geometry",
                    "estimated", "--depth_ruler", "1.7", "--depth_global_scale", "1.4"]
        a = pv.parse_args()
        ok &= (a.depth_ruler, a.depth_global_scale) == (1.7, 1.4)
    finally:
        sys.argv = saved
    check("CLI: inspect_geometry --fit_split/--fit_n/--depth_ruler/--depth_global_scale/"
          "--no_variants/--depth_model/--seg_model/--edge_taus; eval_all --depth_ruler/"
          "--depth_global_scale", ok)

    # 2026-11-10: the edge variants on another calibration (--edge_base), and the
    # depth model fine-tuned on the training towns, cross-fitted (--depth_crossfit).
    dep = fit["scale_err_left"].get("ruler_deployed") or {}
    check("fit: ruler_deployed, the ruler as eval_all runs it, over every fit frame",
          dep.get("n") == fit["n_samples"] and dep.get("median") is not None
          and dep["median"] < 1e-5, str(dep))
    r_ = lambda n, g, r: {"scale_err_left": {"none": {"median": n}, "global": {"median": g},
                                             "ruler_deployed": {"median": r}},
                          "n_samples": 9, "split": "train"}
    check("_auto_edge_base: the least scale error left on the fit frames; a tie goes to the "
          "simpler calibration",
          pv._auto_edge_base(r_(0.05, 0.06, 0.04))[0] == "scale_ruler"
          and pv._auto_edge_base(r_(0.03, 0.06, 0.04))[0] == "est"
          and pv._auto_edge_base(r_(0.05, 0.05, 0.05))[0] == "est"
          and pv._auto_edge_base(r_(0.05, 0.02, 0.02))[0] == "scale_global"
          and pv._auto_edge_base(r_(0.05, 0.06, 0.04))[1].startswith("auto: "))
    with _Capture(logging.INFO) as cap4, pv._patched(**pat):
        o4 = pv.inspect_geometry("unused", str(root / "v4"), cfg=copy.deepcopy(CFG), n_samples=2,
                                 geometry_cache=str(root / "cache"), fit_split="train", fit_n=2,
                                 edge_taus=(0.01,), edge_base="est")
    v4, r4 = o4["summary"]["variants"], [r["variants"] for r in o4["rows"]]
    check("edge_base='est': est_edge<tau> filters the model's own depth (no ruler_edge), at its "
          "scale, paired against est (vs_base_fill)",
          "est_edge0.01" in v4 and not [n for n in v4 if n.startswith("ruler_edge")]
          and o4["calibration"]["edge_base"] == "est"
          and o4["calibration"]["edge_base_from"] == "argument"
          and all(r["est_edge0.01"]["factor"] == 1.0 and r["est_edge0.01"]["edge_frac"] > 0
                  for r in r4)
          and abs(v4["est_edge0.01"]["scale_err_median"] - math.log(1.25)) < 1e-6
          and v4["est"]["vs_base_fill"] == 0.0 and v4["est_edge0.01"]["vs_base_fill_ci"][0] is not None
          and "vs_base_fill" not in v["est"]
          and any("vs est [95% CI]" in m for m in cap4.msgs), str(list(v4)))
    with _Capture(), pv._patched(**pat):
        o5 = pv.inspect_geometry("unused", str(root / "v5"), cfg=copy.deepcopy(CFG), n_samples=2,
                                 geometry_cache=str(root / "cache"), fit_split="train", fit_n=2,
                                 edge_taus=(0.01,), edge_base="auto")
    b5 = o5["calibration"]["edge_base"]
    check("edge_base='auto': chosen on the fit frames, named in the calibration, and the edge "
          "variant is built on it",
          b5 == pv._auto_edge_base(o5["fit"])[0]
          and o5["calibration"]["edge_base_from"].startswith("auto: ")
          and pv._edge_variant(0.01, b5) in o5["summary"]["variants"], str(o5["calibration"])[:300])
    check("refused: edge_base='auto' without fit_split, an unknown edge_base, depth_crossfit "
          "together with depth_model",
          raises(lambda: pv.inspect_geometry("unused", str(root / "vx"), cfg=copy.deepcopy(CFG),
                                             edge_base="auto"), ValueError)
          and raises(lambda: pv.inspect_geometry("unused", str(root / "vx"), cfg=copy.deepcopy(CFG),
                                                 edge_base="median"), ValueError)
          and raises(lambda: pv.inspect_geometry("unused", str(root / "vx"), cfg=copy.deepcopy(CFG),
                                                 depth_crossfit=str(root), depth_model="dm"),
                     ValueError))

    xf = _fake_crossfit(root / "depth_ft", {"holdout_Town10HD": ["Town01"],
                                            "all": ["Town01", "Town10HD"]})
    asked = []

    def run_xf(_parts, image_np, depth_model=None):
        asked.append(depth_model)
        return run(_parts, image_np)
    n_calls = len(calls)
    with _Capture(logging.INFO) as cap6, pv._patched(**{**pat, "_run_estimators": run_xf}):
        o6 = pv.inspect_geometry("unused", str(root / "v6"), cfg=copy.deepcopy(CFG), n_samples=2,
                                 geometry_cache=str(root / "cache"), fit_split="train", fit_n=2,
                                 edge_taus=(0.01,), edge_base="auto", depth_crossfit=str(xf))
    check("depth_crossfit: every frame's depth from the fold that never saw its town (the "
          "synthetic frames are legacy, so Town10HD's), fit and inspected frames alike",
          len(asked) == 2 and all(Path(a).name == "holdout_Town10HD" for a in asked)
          and len(calls) == n_calls + 2, str(asked))
    check("...the header names the folds by their weights; the cache keeps their maps apart from "
          "the plain model's; the fine-tune is logged",
          o6["geometry"]["depth_crossfit"] == crossfit_sig(xf)
          and len([d for d in (root / "cache").iterdir() if d.is_dir()]) == 2
          and any("fine-tuned, cross-fitted by town" in m for m in cap6.msgs))
    saved = sys.argv
    try:
        sys.argv = ["p", "inspect_geometry", "--data_dir", "d", "--edge_base", "auto",
                    "--depth_crossfit", "xf"]
        a = pv.parse_args()
        ok = (a.edge_base, a.depth_crossfit) == ("auto", "xf")
        sys.argv = ["p", "inspect_geometry", "--data_dir", "d"]
        ok &= (pv.parse_args().edge_base, pv.parse_args().depth_crossfit) == ("ruler", None)
        sys.argv = ["p", "inspect_geometry", "--data_dir", "d", "--edge_base", "median"]
        with _Capture():
            ok &= raises(pv.parse_args)
    finally:
        sys.argv = saved
    check("CLI: inspect_geometry --edge_base (ruler by default) and --depth_crossfit", ok)


def test_amodal_suite():
    print("\nC8: the hidden-part metric suite -- the outline band, occluded_strict, "
          "low-frequency PSNR, people >= 20% hidden")
    from amodal_capture import Camera, tf_matrix
    pose = {"x": 0.0, "y": 0.0, "z": 1.5, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    cam = Camera(tf_matrix(pose), CFG.focal_length, CFG.cx, CFG.cy, W, H)
    # One camera for both views. The person (id 5, 10 m) is whole in the target;
    # in the source columns 100-111 show them, 112-115 a pole at 5 m (in front),
    # and 116-119 the wall at 30 m -- where the amodal mask still says "person".
    tgt_inst, tgt_depth = np.zeros((H, W), np.int32), np.full((H, W), 30.0, np.float32)
    tgt_inst[100:140, 100:120], tgt_depth[100:140, 100:120] = 5, 10.0
    src_inst, src_depth = np.zeros((H, W), np.int32), np.full((H, W), 30.0, np.float32)
    src_inst[100:140, 100:112], src_depth[100:140, 100:112] = 5, 10.0
    src_inst[100:140, 112:116], src_depth[100:140, 112:116] = 9, 5.0
    amodal = ((100, 100, 120, 140), np.zeros((40, 20, 3), np.uint8), np.ones((40, 20), bool),
              np.full((40, 20), 10.0, np.float16))
    lab = pv.classify_actor_pixels(5, tgt_inst, tgt_depth, src_inst, src_depth, amodal, cam, cam,
                                   split_band=True)
    old = pv.classify_actor_pixels(5, tgt_inst, tgt_depth, src_inst, src_depth, amodal, cam, cam)
    col = lambda L, c: set(np.unique(L[100:140, c]).tolist())
    check("split_band: the photo shows them -> observed; a pole in front -> occluded; the wall "
          "behind, inside the amodal mask -> band",
          all(col(lab, c) == {1} for c in range(100, 112))
          and all(col(lab, c) == {2} for c in range(112, 116))
          and all(col(lab, c) == {4} for c in range(116, 120)),
          str([sorted(col(lab, c)) for c in (100, 112, 116)]))
    check("...and without it the band is 'occluded', as every number reported so far counted it",
          np.array_equal(np.where(lab == 4, 2, lab), old))

    def sse(n, db):                      # the SSE that pools to `db` over n px
        return 3.0 * n * 255.0 ** 2 / 10.0 ** (db / 10.0)

    def rec(sample, hid, n_occ, n_band, db, lf_db, cat="person"):
        n_s = n_occ - n_band
        r = {"sample": sample, "instance_id": 1, "category": cat, "src_hidden_frac": hid,
             "occluded_band_px": n_band, "observed_px": 0, "unseen_px": 0,
             "occluded_px": n_occ, "occluded_strict_px": n_s}
        for key, n in (("occluded", n_occ), ("occluded_strict", n_s)):
            for who in ("model", "coarse"):
                r[f"{key}_sse_{who}"], r[f"{key}_lfsse_{who}"] = sse(n, db), sse(n, lf_db)
            r[f"{key}_vggp_model"] = r[f"{key}_vggp_coarse"] = 1.0
        return r

    recs = [rec("s0", 0.30, 100, 40, 20.0, 26.0), rec("s1", 0.10, 50, 0, 20.0, 26.0)]
    s = pv._summarise_amodal(recs)
    po = s["person"]
    check("summary: the band's share of the occluded px, strict and low-frequency PSNR",
          po["occluded"]["band_frac"] == round(40 / 150, 4)
          and abs(po["occluded_strict"]["psnr_model"] - 20.0) < 1e-3
          and abs(po["occluded"]["psnr_lf_model"] - 26.0) < 1e-3, str(po["occluded"]))
    check("...and the people >= 20% hidden stratum holds only the one 30% hidden",
          s["person_hid20"]["n_actors"] == 1)
    d = TMP / "suite"
    d.mkdir(parents=True, exist_ok=True)
    better = [rec("s0", 0.30, 100, 40, 21.0, 26.5), rec("s1", 0.10, 50, 0, 20.5, 26.5)]
    for name, rs in (("a", recs), ("b", better)):
        (d / f"{name}.json").write_text(json.dumps({"records": rs}))
    with _Capture():
        c = pv.compare_amodal([str(d / "a.json"), str(d / "b.json")])
    bc = c["by_category"][str(d / "b.json")]
    check("compare_amodal: occluded_strict and low-frequency rows, and the >= 20% stratum",
          set(bc) == {"all", "person", "vehicle", "person_hid20"}
          and abs(bc["person"]["occluded_strict"]["psnr_diff"] - 0.75) < 1e-6
          and abs(bc["person"]["occluded"]["lf_psnr_diff"] - 0.5) < 1e-6
          and bc["person_hid20"]["occluded"]["n_psnr"] == 1, str(bc["person"]["occluded_strict"]))
    strip_ = lambda rs: [{k: v for k, v in r.items() if "strict" not in k and "lfsse" not in k
                          and k != "occluded_band_px"} for r in rs]
    for name, rs in (("a_old", recs), ("b_old", better)):
        (d / f"{name}.json").write_text(json.dumps({"records": strip_(rs)}))
    with _Capture():
        c = pv.compare_amodal([str(d / "a_old.json"), str(d / "b_old.json")])
    bo = c["by_category"][str(d / "b_old.json")]
    check("...runs from before the suite compare as they always did",
          set(bo) == {"all", "person", "vehicle"} and "occluded_strict" not in bo["person"]
          and "lf_psnr_diff" not in bo["person"]["occluded"])


ORACLE_RED = (220, 40, 40)


def _oracle_batch(name: str, zero_move: bool = False):
    """The synthetic photo with a low wall at 5 m hiding the lower 40% of the
    person (id 11, 9 m) in the SOURCE view only; the target view shows them
    whole. Returns (batch, whole person mask, visible part, (y0, y1, x0, x1))."""
    b = pv._synthetic_batch(CFG, name)
    py0, py1, px0, px1 = int(H * 0.45), int(H * 0.75), int(W * 0.34), int(W * 0.46)
    cut = py0 + int(0.6 * (py1 - py0))
    wall = np.zeros((H, W), bool)
    wall[cut:min(H, py1 + 10), px0 - 10:px1 + 10] = True
    for k, v in (("src_seg", 5), ("src_depth", 5.0), ("src_instance", 0)):
        a = b[k][0, 0].numpy().copy()
        a[wall] = v
        b[k] = torch.from_numpy(a)[None, None]
    rgb = b["src_rgb"][0].permute(1, 2, 0).numpy().copy()
    rgb[wall] = (-0.4, 0.2, -0.4)
    b["src_rgb"] = torch.from_numpy(rgb).permute(2, 0, 1)[None]
    if zero_move:
        b["delta"] = pv.encode_move(pv.CameraMove(), CFG)        # already (1, D), as the batch's
        b["move_type"] = ["inplace"]
    whole = np.zeros((H, W), bool)
    whole[py0:py1, px0:px1] = True
    return b, whole, whole & ~wall, (py0, py1, px0, px1, cut)


def _oracle_record(path: Path, geom, inst: int = 11, hidden: bool = True, widen: int = 0):
    """amodal.npz for the person: the whole body (or, hidden=False, only its
    visible rows), photo grey where visible and ORACLE_RED where the wall hid it.
    widen: the true body reaches that many columns past the right edge the
    photo shows -- over the road behind them, so not `allowed`."""
    import amodal_data as ad
    py0, py1, px0, px1, cut = geom
    px1 += widen
    h, w = py1 - py0, px1 - px0
    rgb = np.full((h, w, 3), 204, np.uint8)
    rgb[cut - py0:] = ORACLE_RED
    mask = np.ones((h, w), bool)
    if not hidden:
        mask[cut - py0:] = False
    view = dict(box=(px0, py0, px1, py1), rgb=rgb, mask=mask,
                depth=np.full((h, w), 9.0, np.float32), amodal_px=int(mask.sum()),
                visible_px=(cut - py0) * w, contain=1.0, agree_psnr=40.0, residual=0.0)
    member = dict(inst_id=inst, cls=0, kind=0, obj_key=1, layer=0, status=0,
                  src=view, tgt=dict(view, visible_px=h * w))
    path.parent.mkdir(parents=True, exist_ok=True)
    ad.save_amodal(path, [member], {"test": "oracle"})
    return ad.load_amodal(path)


def _oracle_completer(path: Path, bias: float) -> str:
    """A real CompleterNet whose mask logit is `bias` everywhere (+50: completes all
    it may; -50: nothing). The RGB head is the same seed for both."""
    import amodal_completer as ac
    torch.manual_seed(0)
    net = ac.CompleterNet()
    with torch.no_grad():
        net.out.weight[0].zero_()
        net.out.bias[0] = bias
    ac.save_completer(net, path)
    return str(path)


def _oracle_cfg(completer=None):
    import copy
    c = copy.deepcopy(CFG)
    c._frontend_from = None
    c._carve_from = None          # a fresh cfg: no earlier load decides its renderer
    if completer:
        pv.apply_saved_frontend(c, {"amodal_completer": completer}, source="test")
    return c


def test_amodal_oracle():
    print("\nC8: coarse_amodal --oracle -- ground truth in place of the completer's output")
    os.environ.setdefault("AMODAL_COMPLETER_DEVICE", "cpu")
    import amodal_completer as ac
    import amodal_data as ad
    d = TMP / "oracle"
    none_c = _oracle_completer(d / "none.pt", -50.0)
    all_c = _oracle_completer(d / "all.pt", 50.0)
    b, whole, vis, geom = _oracle_batch("oracle0")
    rec = _oracle_record(d / "rec" / "amodal.npz", geom)
    gate = ad.AmodalGate()
    zero, side = pv.CameraMove(), pv.CameraMove(tx=2.5, move_type="lateral")

    def scene(cfg, mode=None, record=rec, stats=None):
        stats = stats if stats is not None else {k: 0 for k in pv._ORACLE_STAT_KEYS}
        hook = pv.amodal_oracle_hook(record, gate, mode, cfg, stats) if mode else None
        parts = pv.Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
        return pv.scene_from_carla_batch(b, 0, cfg, parts, person_hook=hook), stats

    def completed(a):
        p = a.persons[0]
        return p.get("completed") is not None and bool(np.asarray(p["completed"]).any())

    render = lambda a, mv: pv.render_provenance(a, mv, with_completed=True)
    c_none, c_all = _oracle_cfg(none_c), _oracle_cfg(all_c)
    a_plain, _ = scene(c_none)
    a_mask, st = scene(c_none, "mask")
    a_rgb, st_rgb = scene(c_none, "mask_rgb")
    check("a completer that predicts nothing completes nothing", not completed(a_plain))
    check("the oracle completes the person over the true mask", completed(a_mask))
    hidden = whole & ~vis
    win = ac.person_window(ac.visible_box(vis), 9.0, CFG.focal_length, (H, W))
    in_win = np.zeros((H, W), bool)
    in_win[max(0, win[1]):win[3], max(0, win[0]):win[2]] = True
    want = {"people": 1, "people_gt": 1, "people_no_gt": 0, "gt_hidden_px": int(hidden.sum()),
            "allowed_px": int(hidden.sum()), "in_window_px": int((hidden & in_win).sum()),
            "oracle_added_px": int((hidden & in_win).sum()), "completer_added_px": 0,
            "completer_hit_px": 0, "allowed_m25_px": int(hidden.sum()),
            "allowed_m10_px": int(hidden.sum()), "in_window_all_px": int((hidden & in_win).sum()),
            **{k: 0 for k in ("excl_nearer_px", "excl_level_px", "excl_behind_px",
                              "excl_edge_px", "excl_own_px", "excl_person_px",
                              "excl_vehicle_px", "oracle_outside_allowed_px")}}
    check("stats: every hidden pixel is behind the nearer wall (allowed); the window and "
          "the oracle's additions agree", st == want, f"{st} vs {want}")
    for nm, a in (("mask", a_mask), ("mask_rgb", a_rgb)):
        r0, r1 = render(a, zero), render(a_plain, zero)
        check(f"{nm}: a zero move renders exactly as without it (image, holes, ids, labels)",
              all(np.array_equal(r0[k], r1[k]) for k in (0, 1, 2, 4)) and not r0[5].any())
    rm, rr, rp = render(a_mask, side), render(a_rgb, side), render(a_plain, side)
    comp = rr[5] > 0
    check("a sideways move uncovers the oracle's legs: drawn, owned by the person",
          int(comp.sum()) > 100 and bool((rr[2][comp] == 11).all())
          and not bool((rp[2][comp] == 11).any()), f"{int(comp.sum())} px")
    check("mask and mask_rgb complete exactly the same pixels", np.array_equal(rm[5], rr[5]))
    med = np.median(rr[0][comp].reshape(-1, 3), axis=0) if comp.any() else np.zeros(3)
    check("mask_rgb paints them in the true hidden colours",
          np.abs(med - np.array(ORACLE_RED)).max() <= 3, str(med))

    a_all, st_all = scene(c_all, "mask")
    check("over an always-on completer the oracle REPLACES its completion (same render as "
          "over the do-nothing one)",
          all(np.array_equal(x, y) for x, y in zip(render(a_all, side), rm)))
    check("...and records the completer's own recall and precision of the hidden pixels",
          st_all["completer_hit_px"] == want["in_window_px"]
          and st_all["completer_added_px"] > st_all["completer_hit_px"], str(st_all))
    other = _oracle_record(d / "rec_other" / "amodal.npz", geom, inst=999)
    a_kept, st_kept = scene(c_all, "mask", record=other)
    a_ref, _ = scene(c_all)
    check("a person without ground truth keeps the completer's own completion",
          st_kept["people_no_gt"] == 1 and st_kept["people_gt"] == 0
          and all(np.array_equal(x, y) for x, y in zip(render(a_kept, side),
                                                       render(a_ref, side))))
    bare = _oracle_record(d / "rec_bare" / "amodal.npz", geom, hidden=False)
    a_bare, _ = scene(c_all, "mask", record=bare)
    check("ground truth with nothing hidden removes the completer's completion",
          completed(a_ref) and not completed(a_bare))

    # eval_amodal end to end on a two-sample amodal dataset, at a zero move (the
    # classification's cameras and the render agree; the invariant says every
    # run must score identically there).
    ds = d / "ds"
    for name in ("oracle0", "oracle1"):
        _oracle_record(ds / name / "amodal.npz", geom)
        pose = {"x": 0.0, "y": 0.0, "z": 1.5, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        (ds / name / "camera.json").write_text(json.dumps({"source": pose, "target": pose}))

    def it(_data_dir, cfg, n, split="val", samples=None):
        parts = pv.Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
        for name in ("oracle0", "oracle1"):
            yield _oracle_batch(name, zero_move=True)[0], 0, parts

    outs = {}
    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=it, PerceptualScorer=_ContentScorer):
        for tag, kw in (("completer", {}), ("mask", {"oracle": "mask"}),
                        ("mask_rgb", {"oracle": "mask_rgb"}),
                        ("mask_rgb_free", {"oracle": "mask_rgb_free"})):
            outs[tag] = pv.eval_amodal(None, str(ds), str(d / f"coarse_{tag}.json"),
                                       coarse_only=True, amodal_completer=none_c,
                                       cfg=_oracle_cfg(), **kw)
        cmp_out = pv.compare_amodal([str(d / f"coarse_{t}.json")
                                     for t in ("completer", "mask", "mask_rgb", "mask_rgb_free")])
    ec, em = outs["completer"], outs["mask"]
    check("headers: the oracle runs record the mode and their stats; the plain run neither",
          "oracle" not in ec and em["oracle"] == "mask" and outs["mask_rgb"]["oracle"] == "mask_rgb"
          and outs["mask_rgb_free"]["oracle"] == "mask_rgb_free"
          and em["oracle_stats"]["people_gt"] == 2
          and em["oracle_stats"]["oracle_added_px"] == 2 * want["oracle_added_px"])
    occ = [r.get("occluded_px", 0) for r in em["records"]]
    check("the legs the wall hid are scored as occluded",
          len(em["records"]) == 2 and all(o == int(hidden.sum()) for o in occ), str(occ))
    strip = lambda e: [{k: v for k, v in r.items()} for r in e["records"]]
    check("zero move: all four runs score identically (the oracle is hidden behind the wall; "
          "free adds nothing when every hidden pixel is allowed)",
          strip(ec) == strip(em) == strip(outs["mask_rgb"]) == strip(outs["mask_rgb_free"]))
    check("the suite's fields: a wall really hid the legs, so no band -- strict == occluded -- "
          "and low-frequency errors recorded",
          all(r["occluded_band_px"] == 0 and r["occluded_strict_px"] == r["occluded_px"]
              and "occluded_lfsse_model" in r for r in em["records"])
          and em["summary"]["person"]["occluded"]["band_frac"] == 0.0
          and em["summary"]["person"]["occluded_strict"]["psnr_lf_model"] is not None)
    check("compare_amodal pairs the oracle runs with the completer's",
          cmp_out["n_paired_actors"] == 2)
    check("the ORACLE block is logged, with what a smaller margin would let in",
          any("ORACLE 'mask'" in m for m in cap.msgs)
          and any("a smaller margin would let in" in m for m in cap.msgs))
    check("--oracle without a completer, an unknown mode, or outside coarse_only is refused",
          raises(lambda: pv.eval_amodal(None, str(ds), "x.json", coarse_only=True,
                                        oracle="mask", cfg=_oracle_cfg()))
          and raises(lambda: pv.eval_amodal(None, str(ds), "x.json", coarse_only=True,
                                            amodal_completer=none_c, oracle="perfect",
                                            cfg=_oracle_cfg()))
          and raises(lambda: pv.eval_amodal("ck.pt", str(ds), "x.json", oracle="mask",
                                            cfg=_oracle_cfg())))
    saved = sys.argv
    try:
        sys.argv = ["p", "coarse_amodal", "--data_dir", "d", "--amodal_completer", "c.pt",
                    "--oracle", "mask_rgb"]
        ok = pv.parse_args().oracle == "mask_rgb"
        sys.argv[-1] = "mask_rgb_free"
        ok &= pv.parse_args().oracle == "mask_rgb_free"
        sys.argv = ["p", "coarse_amodal", "--data_dir", "d", "--oracle", "x"]
        with _Capture():
            ok &= raises(pv.parse_args)
    finally:
        sys.argv = saved
    check("CLI: coarse_amodal --oracle", ok)


def test_amodal_oracle_free():
    print("\nC8: --oracle mask_rgb_free (B2) -- what `allowed` costs, and what it excludes")
    os.environ.setdefault("AMODAL_COMPLETER_DEVICE", "cpu")
    import amodal_completer as ac
    import amodal_data as ad
    d = TMP / "oracle_free"
    cfg = _oracle_cfg(_oracle_completer(d / "none.pt", -50.0))
    gate = ad.AmodalGate()

    # 1. The breakdown by hand, on a 64 x 64 frame. A person (id 11) at 9 m is
    # visible in rows 12-39, columns 20-29; their true body is rows 10-49,
    # columns 17-32 (360 hidden px):
    #   rows 10-11 over them      the same id at 9 m, not labelled person   20 px
    #   cols 17-19, rows 10-24    another person 0.2 m BEHIND them          45 px
    #   cols 17-19, rows 25-39    the road at 20 m                          45 px
    #   cols 30-32, rows 10-39    a vehicle 0.2 m NEARER (inside 0.5 m)     90 px
    #   rows 40-49                a wall at 5 m: allowed                   160 px
    # 2 px from the visible part: rows 10-11 and columns 18-19 and 30-31.
    depth = np.full((64, 64), 20.0, np.float32)
    labels = np.full((64, 64), 3, np.int32)
    inst = np.zeros((64, 64), np.int32)
    vis = np.zeros((64, 64), bool)
    vis[12:40, 20:30] = True
    depth[10:40, 20:30], inst[10:40, 20:30], labels[12:40, 20:30] = 9.0, 11, 1
    depth[10:25, 17:20], labels[10:25, 17:20], inst[10:25, 17:20] = 9.2, 1, 12
    depth[10:40, 30:33], labels[10:40, 30:33] = 8.8, 2
    depth[40:50, 17:33], labels[40:50, 17:33] = 5.0, 5
    rec = _oracle_record(d / "hand" / "amodal.npz", (10, 50, 17, 33, 40))
    parsed = {"depth_map": depth, "label_map": labels, "instance_map": inst}
    win = ac.person_window(ac.visible_box(vis), 9.0, cfg.focal_length, (64, 64))
    check("(the window holds the whole true body)",
          win[0] <= 17 and win[1] <= 10 and win[2] >= 33 and win[3] >= 50, str(win))
    want = {"people": 1, "people_gt": 1, "people_no_gt": 0, "gt_hidden_px": 360,
            "allowed_px": 160, "in_window_px": 160, "in_window_all_px": 360,
            "completer_added_px": 0, "completer_hit_px": 0,
            "excl_nearer_px": 90, "excl_level_px": 65, "excl_behind_px": 45, "excl_edge_px": 140,
            "excl_own_px": 20, "excl_person_px": 45, "excl_vehicle_px": 90,
            "allowed_m25_px": 160, "allowed_m10_px": 250}
    for mode, added, outside in (("mask_rgb", 160, 0), ("mask_rgb_free", 360, 200)):
        st = {k: 0 for k in pv._ORACLE_STAT_KEYS}
        persons = [{"instance_id": 11, "mask": vis, "depth_m": 9.0}]
        pv.amodal_oracle_hook(rec, gate, mode, cfg, st)(persons, parsed,
                                                       np.zeros((64, 64, 3), np.uint8))
        got = {**want, "oracle_added_px": added, "oracle_outside_allowed_px": outside}
        check(f"{mode}: every bucket of the breakdown, and {added} px painted "
              f"({outside} outside `allowed`)", st == got,
              str({k: (st[k], got[k]) for k in got if st[k] != got[k]}))
    with _Capture(logging.INFO) as cap:
        pv._log_oracle_stats("mask_rgb_free", st)
    log_ = " ".join(cap.msgs)
    check("the log reads it out: 200 excluded, 45% nearer within the margin, 70% at the "
          "visible part's edge, 69% let in by max(0.1 m, 1%), 200 px painted outside",
          all(s in log_ for s in ("the 200 hidden px OUTSIDE", "the margin 45%",
                                  "visible part 70%", "max(0.1 m, 1%) 69%",
                                  "painted 200 px outside")), log_[:400])

    # 2. On the real renderer: the true body 3 columns wider than the photo shows,
    # over the road behind. mask_rgb cannot paint that strip; mask_rgb_free does
    # -- even at a zero move, which is why only this measurement may.
    b, _whole, _vis, geom = _oracle_batch("oraclefree")
    py0, _py1, _px0, px1, cut = geom
    wide = _oracle_record(d / "wide" / "amodal.npz", geom, widen=3)
    band = np.zeros((H, W), bool)
    band[py0:cut, px1:px1 + 3] = True
    parts = pv.Pipeline2(refinement_model=None, cfg=cfg, device="cpu")

    def scene(mode):
        st = {k: 0 for k in pv._ORACLE_STAT_KEYS}
        hook = pv.amodal_oracle_hook(wide, gate, mode, cfg, st) if mode else None
        return pv.scene_from_carla_batch(b, 0, cfg, parts, person_hook=hook), st

    zero = pv.CameraMove()
    (a0, _), (a_rgb, st_rgb), (a_free, st_free) = scene(None), scene("mask_rgb"), scene("mask_rgb_free")
    r0, rr, rf = (pv.render_provenance(a, zero, with_completed=True) for a in (a0, a_rgb, a_free))
    check("mask_rgb leaves the strip alone: a zero move renders exactly as without it",
          all(np.array_equal(rr[k], r0[k]) for k in (0, 1, 2, 4)))
    own = rf[2] == 11
    newly = own & (r0[2] != 11)
    moved = (rf[0] != r0[0]).any(-1)
    # (the billboard's edge already covers ~2 px past the visible part, so part
    # of the strip was the person's before)
    check("mask_rgb_free paints it: at a zero move the person now covers >= 90% of the "
          "strip, gaining pixels only there, and the image changes nowhere else",
          newly.any() and not (newly & ~band).any() and not (moved & ~band).any()
          and int((own & band).sum()) >= 0.9 * int(band.sum()),
          f"{int((own & band).sum())} of {int(band.sum())} px; {int((newly & ~band).sum())} "
          f"gained / {int((moved & ~band).sum())} changed outside")
    check("...and its stats say so: the strip is what it painted outside `allowed`, all "
          "of it behind the person",
          st_free["oracle_outside_allowed_px"] == int(band.sum()) == st_free["excl_behind_px"]
          and st_rgb["oracle_outside_allowed_px"] == 0,
          f"{st_free['oracle_outside_allowed_px']} / {st_free['excl_behind_px']} / {int(band.sum())}")


def test_sbatch_geometry():
    print("\nC7: pipeline2_provenance.sbatch GEOMETRY=estimated (fake-Sol dry runs)")
    base = {"SPLIT": "val", "SWEEP": "0", "GALLERY": "0", "FIGURES": "0",
            "METHOD": "compositional_parity_grounded_alift",
            "BACKENDS": "compositional_parity_grounded_alift controlnet_alift"}
    evals = lambda calls: [c for c in calls if " eval_all " in c]
    rc, calls, outp, proj = _fakesol(TMP / "sol_geo", {**base, "GEOMETRY": "estimated"})
    ev = evals(calls)
    check("GEOMETRY=estimated: every eval_all gets --geometry estimated and the shared cache",
          rc == 0 and len(ev) == 2
          and all(f"--geometry estimated --geometry_cache {proj}/geometry_cache" in c for c in ev),
          outp[-600:] if rc else str(ev[:1])[:300])
    check("...into its own root, <split>_estgeo",
          all("/paper_results_v4/val_estgeo/" in c for c in ev))
    rc, calls, outp, _p = _fakesol(TMP / "sol_geo_h",
                                   {**base, "GEOMETRY": "estimated", "CAMERA_HEIGHT": "1.6"})
    check("CAMERA_HEIGHT=1.6: --camera_height 1.6 into <split>_estgeo_h1.6",
          rc == 0 and evals(calls)
          and all("--camera_height 1.6" in c and "/val_estgeo_h1.6/" in c for c in evals(calls)),
          outp[-400:] if rc else "")
    rc, _c, outp, _p = _fakesol(TMP / "sol_geo_fig", {**base, "GEOMETRY": "estimated",
                                                      "FIGURES": "1"})
    check("...with FIGURES=1 it is refused (figures lift from ground truth)",
          rc != 0 and "FIGURES=0 SWEEP=0 GALLERY=0" in outp)
    rc, _c, outp, _p = _fakesol(TMP / "sol_geo_bad", {**base, "GEOMETRY": "lidar"})
    check("GEOMETRY must be gt or estimated", rc != 0 and "GEOMETRY must be gt or estimated" in outp)
    rc, calls, _o, _p = _fakesol(TMP / "sol_geo_gt", base)
    check("default (gt): no --geometry, the plain root",
          rc == 0 and evals(calls) and all("--geometry" not in c and "/paper_results_v4/val/" in c
                                           for c in evals(calls)))
    # Week 1 (2026-10-30): each backend paired with its own GT run, then inspect_geometry
    pairs = lambda calls: [c for c in calls if " compare " in c and "--results_root_b" in c]
    inspects = lambda calls: [c for c in calls if " inspect_geometry " in c]
    check("the GT job runs neither the pairing nor inspect_geometry",
          not pairs(calls) and not inspects(calls))
    gtdir = TMP / "sol_geo_pair" / "proj" / "paper_results_v4" / "val"
    for b_ in ("compositional_parity_grounded_alift", "controlnet_alift"):
        (gtdir / b_).mkdir(parents=True, exist_ok=True)
        (gtdir / b_ / "provenance_eval.json").write_text("{}")
    rc, calls, outp, proj = _fakesol(TMP / "sol_geo_pair", {**base, "GEOMETRY": "estimated"})
    est, gt = f"{proj}/paper_results_v4/val_estgeo", f"{proj}/paper_results_v4/val"
    check("estimated: each backend against ITS OWN ground-truth run (estimated minus GT)",
          rc == 0 and pairs(calls) == [
              f"PY pipeline2_provenance.py compare --results_root {est} --backend_a {b_} "
              f"--results_root_b {gt} --backend_b {b_} --output {est}/geo_{b_}.json"
              for b_ in ("compositional_parity_grounded_alift", "controlnet_alift")],
          outp[-500:] if rc else str(pairs(calls))[:400])
    check("...then inspect_geometry on the shared estimator cache, 200 samples by default",
          inspects(calls) == [f"PY pipeline2_provenance.py inspect_geometry --data_dir "
                              f"{proj}/carla_data_v4 --split val --geometry_cache "
                              f"{proj}/geometry_cache --n_samples 200 --output_dir "
                              f"{est}/inspect_geometry"], str(inspects(calls))[:300])
    rc, calls, outp, proj = _fakesol(TMP / "sol_geo_pair_h",
                                     {**base, "GEOMETRY": "estimated", "CAMERA_HEIGHT": "1.6",
                                      "INSPECT_N": "50"})
    check("CAMERA_HEIGHT and INSPECT_N reach inspect_geometry; a missing GT run is skipped with "
          "a warning, not a failure",
          rc == 0 and not pairs(calls) and "no ground-truth run of" in outp
          and len(inspects(calls)) == 1 and "--camera_height 1.6 --n_samples 50" in inspects(calls)[0]
          and f"{proj}/paper_results_v4/val_estgeo_h1.6/inspect_geometry" in inspects(calls)[0],
          str(inspects(calls))[:300])
    rc, _c, outp, _p = _fakesol(TMP / "sol_geo_badn", {**base, "GEOMETRY": "estimated",
                                                       "INSPECT_N": "lots"})
    check("INSPECT_N must be a count", rc != 0 and "INSPECT_N must be a sample count" in outp)
    # 2026-10-31: the calibrations without a known camera height
    rc, calls, outp, proj = _fakesol(TMP / "sol_geo_rs", {**base, "GEOMETRY": "estimated",
                                                          "DEPTH_RULER": "1.7", "DEPTH_SCALE": "1.44"})
    check("DEPTH_RULER / DEPTH_SCALE: --depth_ruler / --depth_global_scale into "
          "<split>_estgeo_r1.7_s1.44, and on to inspect_geometry",
          rc == 0 and evals(calls)
          and all("--depth_ruler 1.7 --depth_global_scale 1.44" in c and "/val_estgeo_r1.7_s1.44/" in c
                  for c in evals(calls))
          and len(inspects(calls)) == 1
          and "--depth_ruler 1.7 --depth_global_scale 1.44 --n_samples 200" in inspects(calls)[0],
          outp[-400:] if rc else str(inspects(calls))[:300])
    rc, _c, outp, _p = _fakesol(TMP / "sol_geo_rbad", {**base, "GEOMETRY": "estimated",
                                                       "DEPTH_SCALE": "big"})
    check("DEPTH_SCALE must be a number", rc != 0 and "DEPTH_SCALE must be a factor" in outp)
    # 2026-11-01: the edge filter
    rc, calls, outp, proj = _fakesol(TMP / "sol_geo_e", {**base, "GEOMETRY": "estimated",
                                                         "DEPTH_RULER": "2.033", "DEPTH_SCALE": "1.327",
                                                         "DEPTH_EDGE": "0.01"})
    check("DEPTH_EDGE: --depth_edge_tau into <split>_estgeo_r.._s.._e0.01, and inspect_geometry "
          "renders that one edge variant",
          rc == 0 and evals(calls)
          and all("--depth_edge_tau 0.01" in c and "/val_estgeo_r2.033_s1.327_e0.01/" in c
                  for c in evals(calls))
          and len(inspects(calls)) == 1
          and "--depth_global_scale 1.327 --edge_taus 0.01 --n_samples 200" in inspects(calls)[0],
          outp[-400:] if rc else str(inspects(calls))[:300])
    rc, _c, outp, _p = _fakesol(TMP / "sol_geo_ebad", {**base, "GEOMETRY": "estimated",
                                                       "DEPTH_EDGE": "1e-2"})
    check("DEPTH_EDGE must be a plain number", rc != 0 and "DEPTH_EDGE must be 1/m" in outp)
    rc, calls, outp, _p = _fakesol(TMP / "sol_geo_noinsp", {**base, "GEOMETRY": "estimated",
                                                            "DEPTH_RULER": "2.033", "INSPECT": "0"})
    check("INSPECT=0: the evals run, inspect_geometry does not",
          rc == 0 and evals(calls) and not inspects(calls) and "skipped (INSPECT=0)" in outp,
          outp[-300:])

    # pipeline2_geometry_diag.sbatch: fit on train, inspect val, then each extra model
    tmp = TMP / "sol_diag"
    (tmp / "proj" / "carla_data_v4").mkdir(parents=True, exist_ok=True)
    (tmp / "proj" / "test_geometry.py").write_text("")
    rc, calls, outp, proj = _fakesol(tmp, {"DEPTH_MODELS": "org/depth-large", "SEG_MODELS": "org/seg-l",
                                           "N": "50"}, sbatch="pipeline2_geometry_diag.sbatch")
    ins = inspects(calls)
    base_cmd = (f"PY pipeline2_provenance.py inspect_geometry --data_dir {proj}/carla_data_v4 --split "
                f"val --geometry_cache {proj}/geometry_cache --n_samples 50 --fit_split train "
                f"--fit_n 300 --edge_taus 0.005,0.01,0.02 --output_dir "
                f"{proj}/paper_results_v4/geometry_diag/")
    check("pipeline2_geometry_diag.sbatch: contracts and the geometry tests first, then the "
          "default estimators and one run per extra model, each fitted on train",
          rc == 0 and "PY pipeline2_provenance.py check_contracts" in calls
          and "PY test_geometry.py" in calls
          and ins == [base_cmd + "default", base_cmd + "depth_depth-large --depth_model org/depth-large",
                      base_cmd + "seg_seg-l --seg_model org/seg-l"],
          outp[-500:] if rc else str(ins)[:500])
    rc, _c, outp, _p = _fakesol(TMP / "sol_diag_bad", {"N": "x"}, sbatch="pipeline2_geometry_diag.sbatch")
    check("...N must be a count", rc != 0 and "N and FIT_N must be frame counts" in outp)
    # 2026-11-01: EDGE_TAUS, and an earlier run's results kept
    tmp = TMP / "sol_diag2"
    (tmp / "proj" / "carla_data_v4").mkdir(parents=True, exist_ok=True)
    (tmp / "proj" / "test_geometry.py").write_text("")
    old_set = tmp / "proj" / "paper_results_v4" / "geometry_diag" / "default"
    old_set.mkdir(parents=True, exist_ok=True)
    for fn in ("inspect_geometry.json", "inspect_geometry.png", "inspect_variants.png"):
        (old_set / fn).write_text("job 3801")
    rc, calls, outp, proj = _fakesol(tmp, {"EDGE_TAUS": "none"}, sbatch="pipeline2_geometry_diag.sbatch")
    kept = list(old_set.glob("before_*/inspect_*"))
    check("EDGE_TAUS reaches inspect_geometry; an earlier run's files move to <set>/before_<time>/",
          rc == 0 and len(inspects(calls)) == 1 and "--edge_taus none --output_dir" in inspects(calls)[0]
          and len(kept) == 3 and not (old_set / "inspect_geometry.json").exists()
          and "earlier default results" in outp, outp[-400:] if rc else str(kept))
    for bad in ("0.01,", "x", "0.01,,0.02"):
        rc, _c, outp, _p = _fakesol(TMP / "sol_diag_bad2", {"EDGE_TAUS": bad},
                                    sbatch="pipeline2_geometry_diag.sbatch")
        check(f"...EDGE_TAUS={bad!r} is refused", rc != 0 and "EDGE_TAUS must be" in outp)

    # 2026-11-10: the cross-fitted fine-tune -- trained by its own array job, then
    # inspected as a set of its own and evaluated under its own root.
    tmp = TMP / "sol_diag_xf"
    (tmp / "proj" / "carla_data_v4").mkdir(parents=True, exist_ok=True)
    (tmp / "proj" / "test_geometry.py").write_text("")
    (tmp / "proj" / "depth_ft").mkdir(parents=True, exist_ok=True)
    xfd = tmp / "proj" / "depth_ft"
    rc, calls, outp, proj = _fakesol(tmp, {"DEPTH_CROSSFIT": str(xfd), "DEFAULT": "0"},
                                     sbatch="pipeline2_geometry_diag.sbatch")
    ins = inspects(calls)
    check("geometry_diag DEPTH_CROSSFIT + DEFAULT=0: the folder checked, then only the set "
          "crossfit_<name>, fitted on train, its edge variants on the auto-chosen calibration",
          rc == 0 and any("import crossfit_signature" in c for c in calls)
          and ins == [f"PY pipeline2_provenance.py inspect_geometry --data_dir {proj}/carla_data_v4 "
                      f"--split val --geometry_cache {proj}/geometry_cache --n_samples 200 "
                      f"--fit_split train --fit_n 300 --edge_taus 0.005,0.01,0.02 --output_dir "
                      f"{proj}/paper_results_v4/geometry_diag/crossfit_depth_ft --depth_crossfit "
                      f"{xfd} --edge_base auto"]
          and "the default set skipped" in outp, outp[-400:] if rc else str(ins)[:400])
    for env, msg in (({"DEPTH_CROSSFIT": str(tmp / "nowhere")}, "DEPTH_CROSSFIT: no folder"),
                     ({"DEFAULT": "0"}, "nothing to run"), ({"DEFAULT": "2"}, "DEFAULT must be")):
        rc, _c, outp, _p = _fakesol(TMP / "sol_diag_xfbad", env, sbatch="pipeline2_geometry_diag.sbatch")
        check(f"...refused: {env}", rc != 0 and msg in outp, outp[-200:])
    rc, calls, outp, proj = _fakesol(TMP / "sol_geo_xf", {**base, "GEOMETRY": "estimated",
                                                          "DEPTH_CROSSFIT": str(xfd)})
    check("pipeline2_provenance.sbatch DEPTH_CROSSFIT: --depth_crossfit into <split>_estgeo_<name>, "
          "and on to inspect_geometry",
          rc == 0 and evals(calls)
          and all(f"--depth_crossfit {xfd}" in c and "/val_estgeo_depth_ft/" in c
                  for c in evals(calls))
          and len(inspects(calls)) == 1 and f"--depth_crossfit {xfd}" in inspects(calls)[0],
          outp[-400:] if rc else str(evals(calls))[:300])
    tmp = TMP / "sol_ft"
    (tmp / "proj" / "carla_data_v4").mkdir(parents=True, exist_ok=True)
    (tmp / "proj" / "finetune_depth.py").write_text("")
    rc, calls, outp, proj = _fakesol(tmp, {"SLURM_ARRAY_TASK_ID": "3", "STEPS": "500"},
                                     sbatch="pipeline2_depth_finetune.sbatch")
    ft = [c for c in calls if "finetune_depth.py" in c]
    check("pipeline2_depth_finetune.sbatch: the selftest, the folds, then this array task's fold "
          "into depth_ft/",
          rc == 0 and ft == ["PY finetune_depth.py selftest",
                             f"PY finetune_depth.py folds --data_dir {proj}/carla_data_v4",
                             f"PY finetune_depth.py train --data_dir {proj}/carla_data_v4 "
                             f"--output_dir {proj}/depth_ft --fold_index 3 --steps 500 "
                             f"--batch_size 8 --workers 8"], outp[-400:] if rc else str(ft))
    rc, _c, outp, _p = _fakesol(TMP / "sol_ft_bad", {}, sbatch="pipeline2_depth_finetune.sbatch")
    check("...refused outside an array (no task id)", rc != 0 and "no array task id" in outp)
    src = Path(HERE, "pipeline2_depth_finetune.sbatch").read_text()
    check("...an array of 5: the 4 training towns held out in turn, and all",
          "#SBATCH --array=0-4" in src and len(CFG.train_towns) + 1 == 5)


def test_sbatch_amodal_oracle():
    print("\nC8: pipeline2_amodal_lift.sbatch ORACLE=1 (fake-Sol dry runs)")

    def sol(name, env, completer=True):
        out = TMP / name / "proj" / "amodal_completer"
        out.mkdir(parents=True, exist_ok=True)
        if completer:                                   # trained by an earlier job, as on Sol
            (out / "completer.pt").write_bytes(b"trained weights")
            (out / "completer.pt.json").write_text('{"hash": "6defd7fbcf"}')
        rc, calls, outp, proj = _fakesol(TMP / name, env, sbatch="pipeline2_amodal_lift.sbatch")
        return rc, calls, outp, out
    coarse = lambda calls: [c for c in calls if " coarse_amodal " in c and "--help" not in c]
    trains = lambda calls: [c for c in calls if c.startswith("PY amodal_completer.py")]
    kept = lambda out: (sorted(p.name for p in out.glob("completer*"))
                        == ["completer.pt", "completer.pt.json"]
                        and (out / "completer.pt").read_bytes() == b"trained weights")

    rc, calls, outp, out = sol("sol_orc", {"ORACLE": "1"})
    od, ck = out / "oracle_val", out / "completer.pt"
    data = out.parent / "carla_data_amodal"
    check("ORACLE=1 with a trained completer: runs, and says its mode first",
          rc == 0 and outp.splitlines()[0].startswith("== mode: oracle ceilings"), outp[-600:])
    extra = {"none": "", "completer": f" --amodal_completer {ck}",
             "mask": f" --amodal_completer {ck} --oracle mask",
             "mask_rgb": f" --amodal_completer {ck} --oracle mask_rgb"}
    check("...four coarse passes on val, read in place: none, completer, mask, mask_rgb",
          coarse(calls) == [f"PY pipeline2_provenance.py coarse_amodal --data_dir {data} --split val"
                            f"{a} --output {od}/coarse_val_{run}.json" for run, a in extra.items()],
          str(coarse(calls))[:600])
    pairs = (("completer", "none completer"), ("oracle", "completer mask mask_rgb"),
             ("colour", "mask mask_rgb"))
    check("...then the three pairings",
          [c for c in calls if " compare_amodal " in c]
          == [f"PY pipeline2_provenance.py compare_amodal "
              + " ".join(f"{od}/coarse_val_{r}.json" for r in runs.split())
              + f" --output {od}/compare_{name}.json" for name, runs in pairs])
    check("...trains nothing and leaves the completer where it was", not trains(calls) and kept(out))

    rc, calls, outp, _o = sol("sol_orc_stale", {"ORACLE": "1", "FAKE_STALE": "1"})
    check("a pipeline2_provenance.py without --oracle is caught before the first pass",
          rc != 0 and "STALE" in outp and not coarse(calls), outp[-400:])
    rc, calls, outp, _o = sol("sol_orc_none", {"ORACLE": "1"}, completer=False)
    check("ORACLE=1 without a completer is refused before the first pass",
          rc != 0 and "MISSING" in outp and not coarse(calls) and not trains(calls))
    rc, calls, outp, _o = sol("sol_orc_bad", {"ORACLE": "yes"})
    check("ORACLE must be 0, 1 or free, checked before anything runs",
          rc != 0 and "ORACLE must be 0, 1 or free" in outp and not calls)

    # B2: ORACLE=free -- one pass, paired with ORACLE=1's mask_rgb run
    def sol_free(name, env, earlier=True):
        od = TMP / name / "proj" / "amodal_completer" / "oracle_val"
        od.mkdir(parents=True, exist_ok=True)
        if earlier:
            (od / "coarse_val_mask_rgb.json").write_text("{}")
        return sol(name, env)
    rc, calls, outp, out = sol_free("sol_free", {"ORACLE": "free"})
    od, ck, data = out / "oracle_val", out / "completer.pt", out.parent / "carla_data_amodal"
    check("ORACLE=free: says so first, then ONE coarse pass, --oracle mask_rgb_free",
          rc == 0 and outp.splitlines()[0].startswith("== mode: oracle without the allowed rule")
          and coarse(calls) == [f"PY pipeline2_provenance.py coarse_amodal --data_dir {data} "
                                f"--split val --amodal_completer {ck} --oracle mask_rgb_free "
                                f"--output {od}/coarse_val_mask_rgb_free.json"],
          outp[-600:] if rc else str(coarse(calls))[:400])
    check("...paired with ORACLE=1's mask_rgb (compare_free); trains nothing",
          [c for c in calls if " compare_amodal " in c]
          == [f"PY pipeline2_provenance.py compare_amodal {od}/coarse_val_mask_rgb.json "
              f"{od}/coarse_val_mask_rgb_free.json --output {od}/compare_free.json"]
          and not trains(calls) and kept(out))
    rc, calls, outp, _o = sol_free("sol_free_first", {"ORACLE": "free"}, earlier=False)
    check("ORACLE=free before ORACLE=1's runs exist is refused before the pass",
          rc != 0 and "run that first" in outp and not coarse(calls))
    rc, calls, outp, _o = sol_free("sol_free_stale", {"ORACLE": "free", "FAKE_STALE": "free"})
    check("a pipeline2_provenance.py with the oracle but not mask_rgb_free is caught before "
          "the pass", rc != 0 and "STALE" in outp and "mask_rgb_free" in outp
          and not coarse(calls), outp[-300:])
    # the metric suite (2026-10-30): ORACLE_OUT keeps the earlier runs
    rc, calls, outp, out = sol("sol_orc_suite", {"ORACLE": "1", "ORACLE_OUT": "oracle_val_suite"})
    check("ORACLE_OUT=oracle_val_suite: every pass and pairing goes there, oracle_val untouched",
          rc == 0 and len(coarse(calls)) == 4
          and all(f"{out}/oracle_val_suite/" in c for c in calls
                  if " coarse_amodal " in c and "--help" not in c or " compare_amodal " in c)
          and not (out / "oracle_val").exists(), outp[-300:] if rc else "")
    rc, calls, outp, _o = sol("sol_orc_badout", {"ORACLE": "1", "ORACLE_OUT": "../elsewhere"})
    check("ORACLE_OUT must be a plain folder name",
          rc != 0 and "ORACLE_OUT must be a folder name" in outp and not calls)
    # job 66936428: the training path with a completer already there
    rc, calls, outp, out = sol("sol_train_exists", {})
    check("no ORACLE and a completer exists: says it would train, stops, points to ORACLE=1",
          rc != 0 and outp.splitlines()[0].startswith("== mode: train the completer")
          and "use ORACLE=1" in outp and "nothing was changed" in outp, outp[-400:])
    check("...and changes nothing", not trains(calls) and not coarse(calls) and kept(out))


def _photo_estimators():
    """Depth Anything + Mask2Former stand-in for test_real_photo's street photo:
    labels by position (the photo is exactly 16:9, so letterboxing only
    scales it), a person 6 m away in the middle third, a vehicle at 10 m."""
    calls = []

    def run(_parts, image_np, depth=None):
        # depth (25 Nov, real_stereo --depth_dir): another model's depth in
        # place of the stand-in's, as _run_estimators takes it.
        h, w = image_np.shape[:2]
        calls.append((h, w))
        Y = lambda v: int(round(v * h / 360))
        X = lambda v: int(round(v * w / 640))
        seg = np.full((h, w), 3, np.int32)
        seg[:h // 2] = 7
        dmap = np.full((h, w), 12.0, np.float32)
        dmap[:h // 2] = 80.0
        inst = np.zeros((h, w), np.int32)
        seg[Y(150):Y(300), X(260):X(300)], inst[Y(150):Y(300), X(260):X(300)] = 1, 1
        dmap[Y(150):Y(300), X(260):X(300)] = 6.0
        seg[Y(200):Y(280), X(380):X(520)], inst[Y(200):Y(280), X(380):X(520)] = 2, 2
        dmap[Y(200):Y(280), X(380):X(520)] = 10.0
        if depth is not None:
            dmap = np.asarray(depth, np.float32)
        return {"depth_map": dmap, "label_map": seg, "instance_map": inst,
                "confidence": np.ones_like(dmap), "depth_scale": 1.0,
                "camera_height_est_m": None}
    return run, calls


def test_real_photo():
    print("\nC7: real_photo -- one photo, letterboxed; our views and ViewCrafter's inputs")
    import copy
    import pipeline2_carla_v2 as pc
    d = TMP / "real"
    d.mkdir(parents=True, exist_ok=True)
    img = np.zeros((360, 640, 3), np.uint8)
    img[:180], img[180:] = (150, 170, 200), (70, 70, 72)
    img[150:300, 260:300], img[200:280, 380:520] = (200, 180, 160), (40, 60, 160)
    photo = d / "street.jpg"
    cv2.imwrite(str(photo), img[:, :, ::-1])
    est, calls = _photo_estimators()
    pat = dict(load_bundle=lambda *a, **k: controlnet_bundle(),
               sample_novel_view=_seed_stub_sampler, _run_estimators=est)
    inputs, out = d / "inputs_real", d / "out"

    def go(p=photo, cfg=None):
        with _Capture(), pv._patched(**pat):
            return pv.real_photo(str(p), ["ck/a.pt", "ck/b.pt"], str(inputs), str(out),
                                 names=["method", "controlnet"], size=BAND_SIZE, frames=5,
                                 num_inference_steps=2, cfg=cfg or copy.deepcopy(CFG))
    info = go()
    y0, y1 = pv.default_band(CFG, BAND_SIZE)
    canvas = cv2.imread(str(out / "canvas.png"))
    check("the photo fills the 16:9 band exactly; the rows outside stay black",
          canvas[y0:y1].mean() > 50 and canvas[:y0].max() == 0 and canvas[y1:].max() == 0)
    check("the estimators saw the photo alone, at 2x the band",
          calls == [(2 * (y1 - y0), 2 * CFG.image_w)], str(calls))
    man = pv.load_band_manifest(str(inputs / "manifest.json"))
    moves = pv.real_moves(info["pivot_m"])
    check("manifest: the declared moves, split real, estimated geometry, the photo's hash",
          man["samples"] == sorted(moves) and man["split"] == "real"
          and man["geometry"]["mode"] == "estimated" and man["image_sha1"] == info["image_sha1"]
          and man["frames"] == 5 and man["size"] == list(BAND_SIZE))
    s = sorted(moves)[0]
    fr = [cv2.imread(str(inputs / s / f"frame_{k:02d}.png"))[:, :, ::-1] for k in range(5)]
    coarse = cv2.imread(str(out / "coarse" / f"{s}.png"))[:, :, ::-1]
    hole = cv2.imread(str(out / "hole" / f"{s}.png"), cv2.IMREAD_GRAYSCALE) > 0
    last = coarse.copy()
    last[hole] = 0
    check("frame 0 is the photo; the last frame the target render, holes black",
          np.array_equal(fr[0], pv._band_up(canvas[:, :, ::-1], None, (y0, y1), BAND_SIZE))
          and np.array_equal(fr[4], pv._band_up(last, hole.astype(np.uint8), (y0, y1),
                                                BAND_SIZE))
          and all((inputs / m / "meta.json").exists() for m in moves))
    check("each checkpoint's view, per move, as a full frame",
          all(cv2.imread(str(out / n / f"{m}.png")).shape == (CFG.image_h, CFG.image_w, 3)
              for n in ("method", "controlnet") for m in moves))
    # 29 Nov: real_photo scales the depth by its people (a standing adult is
    # 1.7 m), so the person the stub puts at 6 m sits at 6 m x that scale.
    check("the orbit pivot is the central person's distance (6 m, x the people's depth scale)",
          abs(info["pivot_m"] - 6.0 * info["depth_scale"]) < 1e-3 and info["persons"] == 1
          and info["vehicles"] == 1, str((info["pivot_m"], info["depth_scale"])))
    ok = True
    for name, mv in moves.items():
        if mv.move_type == "orbit":
            p = mv.to_target(np.array([[0.0, 0.0, info["pivot_m"]]]))[0]
            ok &= abs(p[0]) < 1e-4 and abs(p[1]) < 1e-4 and abs(p[2] - info["pivot_m"]) < 1e-4
    check("orbits keep the pivot dead ahead, at the same distance", ok)

    vc = d / "vc_identity"                          # an 'external model' that returns its input
    vc.mkdir(exist_ok=True)
    for m in moves:
        cv2.imwrite(str(vc / f"{m}.png"),
                    cv2.imread(str(inputs / m / f"frame_{man['frames'] - 1:02d}.png")))
    with _Capture(logging.INFO) as cap:
        res = pv.real_photo_figure(str(inputs), str(out), str(d / "fig.png"), external_dir=str(vc))
    grid = cv2.imread(str(d / "fig.png"))
    check("figure: a row per move, photo / coarse / two models / ViewCrafter",
          grid.shape == (28 + len(moves) * (y1 - y0), 5 * CFG.image_w, 3), str(grid.shape))
    kv, km = res["kept_psnr"]["viewcrafter"], res["kept_psnr"]["method"]
    check("kept-input PSNR: the identity model keeps everything, the noise stub nothing",
          all(kv[m] > 30 > km[m] for m in moves)
          and any("REAL PHOTO" in m_ for m_ in cap.msgs), str((kv, km)))

    # 29 Nov: Flash3D's export_pairs renders the band's crop at its training
    # focal with each side rounded to 32 (224 x 384 for a 288 x 512 band):
    # taller than the band's aspect, the whole crop, resized per axis.
    th, tw = y1 - y0, CFG.image_w
    f3 = d / "f3d_export"
    f3.mkdir(exist_ok=True)
    for m in moves:                       # the identity view, as the crop at 112 x 192
        cv2.imwrite(str(f3 / f"{m}.png"), cv2.resize(
            cv2.imread(str(inputs / m / f"frame_{man['frames'] - 1:02d}.png")), (192, 112),
            interpolation=cv2.INTER_AREA))
    meta = {"kind": "pairs", "native_hw": [360, 640], "pairs_dir": str(d / "f3_pairs")}
    (f3 / "export.json").write_text(json.dumps(meta))
    with _Capture(logging.INFO):
        res = pv.real_photo_figure(str(inputs), str(out), str(d / "fig_f3.png"),
                                   external_dir=str(vc), externals={"flash3d": str(f3)})
    kf = res["kept_psnr"]["flash3d"]
    check("figure: Flash3D's 112 x 192 view of the 144 x 256 band fills the tile, resized "
          "per axis, and keeps its input",
          res["externals_whole_crop"] == {"viewcrafter": False, "flash3d": True}
          and all(kf[m] > 25 for m in moves), str(kf))
    bad = d / "f3d_other"
    bad.mkdir(exist_ok=True)
    (bad / "export.json").write_text(json.dumps({**meta, "native_hw": [480, 640]}))
    check("Flash3D: an export of another crop or another scene's pairs is refused",
          raises(lambda: pv._external_whole(bad, th, tw, {}))
          and raises(lambda: pv._external_whole(f3, th, tw, {"flash3d_pairs_dir": str(d / "x")}))
          and pv._external_whole(f3, th, tw, {"flash3d_pairs_dir": str(d / "f3_pairs")})
          and not pv._external_whole(vc, th, tw, {}))

    # 29 Nov: KEEP_SEEN for the outside models too, and Telea as the plain fill.
    with _Capture(logging.INFO):
        res = pv.real_photo_figure(str(inputs), str(out), str(d / "fig_seen.png"),
                                   external_dir=str(vc), externals={"flash3d": str(f3)},
                                   keep_seen=True, seen_externals=["viewcrafter"],
                                   seen_telea=True)
    check("figure: '+seen' after the named outside model, 'seen+telea' after ours+seen",
          res["columns"] == ["photo", "coarse input", "method", "method+seen", "seen+telea",
                             "controlnet", "viewcrafter", "viewcrafter+seen", "flash3d"],
          str(res["columns"]))
    s0 = res["samples"][0]                     # 13 Dec: the first row, the smallest move
    grid = cv2.imread(str(d / "fig_seen.png"))[:, :, ::-1]
    tile = lambda name: grid[28:28 + th, res["columns"].index(name) * tw:
                             (res["columns"].index(name) + 1) * tw]
    seen0 = cv2.imread(str(out / "seen" / f"{s0}.png"))[:, :, ::-1][y0:y1]
    keep0 = cv2.imread(str(out / "keep" / f"{s0}.png"), cv2.IMREAD_GRAYSCALE)[y0:y1] > 0
    vtile = pv._band_tile(cv2.imread(str(vc / f"{s0}.png"))[:, :, ::-1], th, tw)[0]
    tel = tile("seen+telea")
    check("viewcrafter+seen: the seen render where kept, ViewCrafter's view in the holes; "
          "seen+telea: the seen render where kept, the holes filled",
          np.array_equal(tile("viewcrafter+seen"), np.where(keep0[..., None], seen0, vtile))
          and np.array_equal(tel[keep0], seen0[keep0]) and (~keep0).any()
          and tel[~keep0].mean() > 5)
    kp = res["kept_psnr"]
    check("every +seen column keeps what the seen render keeps (the same pixels there)",
          all(abs(kp["viewcrafter+seen"][m] - kp["method+seen"][m]) < 1e-9
              and abs(kp["seen+telea"][m] - kp["method+seen"][m]) < 1e-9 for m in moves))
    fig = lambda e: pv.real_photo_figure(str(inputs), str(out), str(d / "fig_x.png"),
                                         external_dir=str(vc), externals={"flash3d": str(f3)},
                                         seen_externals=[e])
    check("+seen refused for Flash3D (its own geometry) and for a model not in the grid",
          raises(lambda: fig("flash3d")) and raises(lambda: fig("gen3c")))

    # 13 Dec: one version of each model -- exactly the columns named, in order.
    with _Capture(logging.INFO):
        res = pv.real_photo_figure(str(inputs), str(out), str(d / "fig_cols.png"),
                                   external_dir=str(vc), externals={"flash3d": str(f3)},
                                   columns=["method+seen", "seen+telea", "controlnet+seen",
                                            "viewcrafter+seen", "flash3d"])
    grid = cv2.imread(str(d / "fig_cols.png"))[:, :, ::-1]
    cn0 = cv2.imread(str(out / "controlnet" / f"{s0}.png"))[:, :, ::-1][y0:y1]
    check("figure --columns: those columns only, rows small to large; controlnet+seen = the "
          "seen render where kept, ControlNet in the holes; viewcrafter+seen alone",
          res["columns"] == ["photo", "coarse input", "method+seen", "seen+telea",
                             "controlnet+seen", "viewcrafter+seen", "flash3d"]
          and res["samples"] == list(moves) and res["samples"][0] == s0
          and grid.shape == (28 + len(moves) * th, 7 * tw, 3)
          and np.array_equal(tile("controlnet+seen"), np.where(keep0[..., None], seen0, cn0))
          and np.array_equal(tile("viewcrafter+seen"), np.where(keep0[..., None], seen0, vtile))
          and res["seen_externals"] == ["viewcrafter"] and res["columns_chosen"],
          str((res["columns"], res["samples"])))
    cols = lambda c, **k: pv.real_photo_figure(str(inputs), str(out), str(d / "fig_x.png"),
                                               external_dir=str(vc),
                                               externals={"flash3d": str(f3)}, columns=c, **k)
    check("--columns refuses flash3d+seen, an unknown name, a repeat, and --keep_seen beside it",
          raises(lambda: cols(["flash3d+seen"])) and raises(lambda: cols(["gen3c"]))
          and raises(lambda: cols(["method+seen", "method+seen"]))
          and raises(lambda: cols(["method+seen"], keep_seen=True)))
    # 13 Dec, later (the user): only ours keeps the camera's pixels; the others as they come.
    with _Capture(logging.INFO):
        res = pv.real_photo_figure(str(inputs), str(out), str(d / "fig_raw.png"),
                                   external_dir=str(vc), externals={"flash3d": str(f3)},
                                   columns=["method+seen", "controlnet", "viewcrafter", "flash3d"])
    grid = cv2.imread(str(d / "fig_raw.png"))[:, :, ::-1]
    m0 = cv2.imread(str(out / "method" / f"{s0}.png"))[:, :, ::-1][y0:y1]
    check("figure --columns, +seen for ours only: ControlNet's and ViewCrafter's own views, "
          "ours = the seen render where kept, its view in the holes",
          res["columns"] == ["photo", "coarse input", "method+seen", "controlnet", "viewcrafter",
                             "flash3d"]
          and grid.shape == (28 + len(moves) * th, 6 * tw, 3)
          and np.array_equal(tile("controlnet"), cn0) and np.array_equal(tile("viewcrafter"), vtile)
          and np.array_equal(tile("method+seen"), np.where(keep0[..., None], seen0, m0))
          and not np.array_equal(tile("controlnet"), np.where(keep0[..., None], seen0, cn0))
          and res["seen_externals"] == [] and res["columns_chosen"],
          str(res["columns"]))

    # 13 Dec: the paper's real-photo depth -- UniDepth's map of the band crop,
    # from export_depth's folder for real_photo's Flash3D pairs, as is -- and
    # a subset of the moves.
    rgb = cv2.imread(str(photo))[:, :, ::-1]
    crop, K = pv._crop_and_K(rgb, (y0, y1), CFG)

    def depth_export(name, src, meters=9.0, bump_k=0.0):
        pdir, ddir = d / f"{name}_pairs", d / f"{name}_depth"
        pv._real_photo_flash3d_pairs(src, moves, sorted(moves), (y0, y1), CFG, pdir)
        if bump_k:
            cal = json.loads((pdir / "calib.json").read_text())
            for k_ in cal["intrinsics"].values():
                k_[0][0] += bump_k
            (pdir / "calib.json").write_text(json.dumps(cal))
        ddir.mkdir(exist_ok=True)
        (ddir / "export.json").write_text(json.dumps(
            {"kind": "depth", "model": "unidepth-v1-vitl14", "pairs_dir": str(pdir.resolve())}))
        for m in moves:
            np.savez(ddir / f"{m}.npz",
                     depth=np.full(_band_crop_hw(src), meters, np.float16))
        return ddir
    _band_crop_hw = lambda src: pv._band_crop(src, y1 - y0, CFG.image_w).shape[:2]
    ud = depth_export("ud", rgb)
    calls.clear()
    with _Capture(), pv._patched(**pat):
        info_u = pv.real_photo(str(photo), ["ck/a.pt", "ck/b.pt"], str(d / "inputs_ud"),
                               str(d / "out_ud"), names=["method", "controlnet"],
                               size=BAND_SIZE, frames=5, num_inference_steps=2,
                               cfg=copy.deepcopy(CFG), depth_dir=str(ud), depth_as_is=True,
                               only_moves=["orbit_r25", "turn_r10"])
    man_u = pv.load_band_manifest(str(d / "inputs_ud" / "manifest.json"))
    check("--depth_dir --depth_as_is: the estimators get UniDepth's map at their size, unscaled "
          "(the person at 9 m is the pivot); the manifest records it",
          calls == [(2 * (y1 - y0), 2 * CFG.image_w)] and abs(info_u["pivot_m"] - 9.0) < 0.05
          and info_u["depth_scale"] == 1.0 and man_u["depth"]["as_is"]
          and man_u["depth"]["model"] == "unidepth-v1-vitl14" and info_u["depth"] == man_u["depth"],
          str((calls, info_u["pivot_m"], info_u["depth_scale"], man_u.get("depth"))))
    check("--moves: only those moves, written and rendered; the manifest's moves small to large",
          man_u["samples"] == ["orbit_r25", "turn_r10"]
          and list(man_u["moves"]) == ["turn_r10", "orbit_r25"]
          and sorted(p.name for p in (d / "inputs_ud").iterdir() if p.is_dir())
          == ["orbit_r25", "turn_r10"]
          and sorted(p.stem for p in (d / "out_ud" / "method").glob("*.png"))
          == ["orbit_r25", "turn_r10"], str(man_u["samples"]))
    ud_go = lambda dd, **k: pv.real_photo(
        str(photo), ["ck/a.pt"], str(d / "inputs_ud_x"), str(d / "out_ud_x"), names=["method"],
        size=BAND_SIZE, frames=5, num_inference_steps=2, cfg=copy.deepcopy(CFG),
        depth_dir=dd, **k)
    other_rgb = np.clip(rgb.astype(int) + 40, 0, 255).astype(np.uint8)
    with _Capture(), pv._patched(**pat):
        refused = (raises(lambda: ud_go(str(depth_export("ud_other", other_rgb))))
                   and raises(lambda: ud_go(str(depth_export("ud_k", rgb, bump_k=5.0))))
                   and raises(lambda: ud_go(None, depth_as_is=True))
                   and raises(lambda: ud_go(str(ud), only_moves=["spin"]))
                   and raises(lambda: pv.real_photo(
                       str(photo), ["ck/a.pt"], str(d / "inputs_ud"), str(d / "out_ud"),
                       names=["method"], size=BAND_SIZE, frames=5, num_inference_steps=2,
                       cfg=copy.deepcopy(CFG), pivot_m=9.0,
                       only_moves=["orbit_r25", "turn_r10"])))
    check("refused: another photo's or another K's depth, --depth_as_is alone, an unknown "
          "move, and Depth Anything's renders into UniDepth's inputs (same moves)", refused)

    go()
    check("a rerun into the same directories is allowed", True)
    other = d / "other.jpg"
    cv2.imwrite(str(other), np.clip(img.astype(int) + 9, 0, 255).astype(np.uint8)[:, :, ::-1])
    check("another photo into the same ViewCrafter inputs is refused",
          raises(lambda: go(other)))

    orig = pc.BackgroundModule.lift_mask
    pc.BackgroundModule.lift_mask = staticmethod(
        lambda parsed, lap: orig({k: v for k, v in parsed.items() if k != "valid"}, lap))
    try:
        stale = raises(lambda: go())
    finally:
        pc.BackgroundModule.lift_mask = staticmethod(orig)
    check("an older pipeline2_carla_v2 (rows outside the photo lifted) is caught", stale)

    saved = sys.argv
    try:
        sys.argv = ["p", "real_photo", "--image", "x.jpg", "--checkpoints", "a.pt", "b.pt",
                    "--names", "m", "c", "--inputs_dir", "i", "--output_dir", "o"]
        a = pv.parse_args()
        ok = (a.checkpoints, a.names, a.camera_height, a.frames) == (
            ["a.pt", "b.pt"], ["m", "c"], 1.5, pv.VC_FRAMES)
        sys.argv = ["p", "real_photo_figure", "--inputs_dir", "i", "--output_dir", "o",
                    "--output", "f.png", "--external_dir", "v"]
        ok &= pv.parse_args().external_dir == "v"
        sys.argv = ["p", "real_photo", "--image", "x.jpg", "--checkpoints", "a.pt",
                    "--inputs_dir", "i", "--output_dir", "o", "--depth_dir", "u",
                    "--depth_as_is", "--moves", "turn_r10", "orbit_r25"]
        a = pv.parse_args()
        ok &= (a.depth_dir, a.depth_as_is, a.moves) == ("u", True, ["turn_r10", "orbit_r25"])
        sys.argv = ["p", "real_photo_figure", "--inputs_dir", "i", "--output_dir", "o",
                    "--output", "f.png", "--columns", "ours+seen", "seen+telea"]
        a = pv.parse_args()
        ok &= a.columns == ["ours+seen", "seen+telea"] and a.keep_seen is False
    finally:
        sys.argv = saved
    check("CLI: real_photo and real_photo_figure", ok)


def test_precompute_geometry():
    """2026-11-11, plan Week 3 C: the retrain on estimated geometry. The
    training set reads the estimator cache precompute_geometry fills, through
    the code eval_all reads it with, so a training batch's coarse render is the
    evaluation's estimated scene's."""
    print("\nC8: training on estimated geometry -- precompute_geometry, and ONE scene for the "
          "training set and the evaluation")
    import copy
    import cv2
    import pipeline2_carla_v2 as pc
    from torch.utils.data import default_collate
    rng = np.random.default_rng(5)
    root, cache = TMP / "precomp_data", TMP / "precomp_cache"
    move = pc.CameraMove(5.0, 14.0, 1.0, -0.8, 0.4, "orbit")
    cam = {"format": 2, "move": move.as_dict(),
           "sensor_fov": {k: CFG.fov_deg for k in ("rgb", "depth", "seg", "instance")},
           "intrinsics": {"fx": CFG.focal_length, "fy": CFG.focal_length,
                          "cx": CFG.cx, "cy": CFG.cy}}
    for name in ("Town01_000000", "Town02_000000", "Town05_000000"):
        d = root / name
        d.mkdir(parents=True)
        for v in ("src", "tgt"):
            cv2.imwrite(str(d / f"{v}_rgb.png"), rng.integers(0, 256, (H, W, 3), dtype=np.uint8))
            np.save(d / f"{v}_depth.npy", np.full((H, W), 20.0, np.float16))
            np.save(d / f"{v}_seg.npy", np.full((H, W), 3, np.uint8))       # raw tag 3: building
            np.save(d / f"{v}_instance.npy", np.zeros((H, W), np.uint16))
        (d / "camera.json").write_text(json.dumps(cam))
        (d / "actors.json").write_text("[]")
    asked = []

    def run(_parts, image_np, depth_model=None):
        """The estimators on any photo: a wall and a road 1.25x too far, one
        person; the wall's depth follows the photo, so two photos' maps differ."""
        asked.append(depth_model)
        depth = np.full((H, W), 25.0 + float(image_np[0, 0, 0]) / 64.0, np.float32)
        seg = np.full((H, W), 5, np.int32)
        seg[H * 3 // 4:], depth[H * 3 // 4:] = 3, 8.0
        inst = np.zeros((H, W), np.int32)
        seg[100:170, 120:140], inst[100:170, 120:140], depth[100:170, 120:140] = 1, 1, 10.0
        return {"depth_map": (depth * 1.25).astype(np.float32), "label_map": seg,
                "instance_map": inst, "confidence": np.ones_like(depth), "depth_scale": 1.0,
                "camera_height_est_m": None}

    one = lambda cached, computed: {s: {"samples": 1, "cached": cached, "computed": computed}
                                    for s in ("train", "val", "test")}
    with _Capture(logging.INFO), pv._patched(_run_estimators=run):
        out = pv.precompute_geometry(str(root), str(cache), cfg=copy.deepcopy(CFG), workers=0)
        again = pv.precompute_geometry(str(root), str(cache), cfg=copy.deepcopy(CFG), workers=0)
        part = pv.precompute_geometry(str(root), str(cache), splits=("val",),
                                      cfg=copy.deepcopy(CFG), n_samples=1, workers=0)
    check("precompute_geometry: each split's photos through the estimators once; a second run "
          "is served by the cache",
          out["splits"] == one(0, 1) and again["splits"] == one(1, 0) and len(asked) == 3
          and part["splits"] == {"val": {"samples": 1, "cached": 1, "computed": 0}}
          and Path(out["folder"]) == pc.estimator_cache_folder(str(cache), CFG)
          and (Path(out["folder"]) / "Town02_000000.npz").is_file(), str(out["splits"]))
    est_cfg = copy.deepcopy(CFG)
    est_cfg.source_geometry, est_cfg.geometry_cache_dir = "estimated", str(cache)
    check("...and it refuses a Config whose dataset would read the maps it is there to make",
          raises(lambda: pv.precompute_geometry(str(root), str(cache), cfg=est_cfg, workers=0)))

    # Training: the dataset's batch under --geometry estimated, through CoarseBatchBuilder.
    cfg_t = copy.deepcopy(CFG)
    pc.enable_estimated_geometry(cfg_t, "estimated", str(cache), depth_global_scale=1.25,
                                 depth_edge_tau=0.01)
    parts_t = pv.Pipeline2(refinement_model=None, cfg=cfg_t, device="cpu")
    bt = default_collate([pv.CARLADataset(str(root), cfg_t, split="val")[0]])
    c1, h1, s1 = pc.CoarseBatchBuilder(cfg_t, parts_t, str(root),
                                       cache_dir=str(TMP / "precomp_cc")).render_raw(bt, 0)
    # Evaluation: eval_all --geometry estimated's scene for the same sample. Its
    # dataset is the ground truth's (it scores against it); only the photo and
    # the sample's name reach the estimated scene.
    cfg_v = copy.deepcopy(CFG)
    cfg_v.real_depth_global_scale, cfg_v.real_depth_edge_tau = 1.25, 0.01
    parts_v = pv.Pipeline2(refinement_model=None, cfg=cfg_v, device="cpu")
    bv = default_collate([pv.CARLADataset(str(root), cfg_v, split="val")[0]])
    with pv._patched(_run_estimators=run):
        scene = pv.scene_from_carla_batch_estimated(bv, 0, cfg_v, parts_v, str(cache))
    coarse, hole, _inst, _sky, seg = pv.render_provenance(scene, pv._move_from_batch(bv, 0, cfg_v))
    check("a training batch's coarse render, hole mask and target labels are the evaluation's "
          "estimated scene's, pixel for pixel (and neither ran the estimators again)",
          np.array_equal(c1, coarse) and np.array_equal(h1, hole) and np.array_equal(s1, seg)
          and len(asked) == 3 and len(scene.persons) == 1 and int(hole.sum()) > 0,
          f"{(c1 != coarse).mean():.4f} of the pixels differ")
    check("...from the estimators' maps, not the simulator's (the batches differ in every "
          "source map, and agree on the photo and the move)",
          not torch.equal(bt["src_seg"], bv["src_seg"])
          and not torch.equal(bt["src_depth"], bv["src_depth"])
          and torch.equal(bt["src_rgb"], bv["src_rgb"]) and torch.equal(bt["delta"], bv["delta"])
          and np.array_equal(bt["src_seg"][0, 0].numpy(), scene.parsed["label_map"])
          and np.allclose(bt["src_depth"][0, 0].numpy(), scene.parsed["depth_map"]))
    # The compositional backend builds its actor tokens from the same maps on
    # both sides: the trainer from the batch (_carla_assets), the evaluation
    # from scene.parsed (_compositional_inputs).
    check("...so the actor tokens' inputs agree too: labels, instances and depth",
          np.array_equal(bt["src_instance"][0, 0].numpy(), scene.parsed["instance_map"])
          and bt["src_depth"][0, 0].numpy().dtype == np.asarray(scene.parsed["depth_map"]).dtype)
    saved = sys.argv
    try:
        sys.argv = ["p", "precompute_geometry", "--data_dir", "d", "--geometry_cache", "c",
                    "--splits", "train", "val", "--depth_crossfit", "xf"]
        a = pv.parse_args()
        ok = (a.splits == ["train", "val"] and a.depth_crossfit == "xf" and a.n_samples == 0)
    finally:
        sys.argv = saved
    check("CLI: precompute_geometry --splits --depth_crossfit", ok)


def test_amodal_measures():
    print("\nC9: the fresh-town measurements -- silhouette recall, hidden limbs, hidden parts "
          "from estimated geometry, the guarded fresh split")
    os.environ.setdefault("AMODAL_COMPLETER_DEVICE", "cpu")
    import amodal_capture as acap
    d = TMP / "measures"
    none_c = _oracle_completer(d / "none.pt", -50.0)
    _b, whole, vis, geom = _oracle_batch("m0", zero_move=True)
    py0, py1, px0, px1, cut = geom
    hidden = whole & ~vis

    lab = np.zeros((H, W), np.int32)
    ins = np.zeros((H, W), np.int32)
    lab[vis], ins[vis] = 1, 3                  # one person segment: the part the photo showed
    lab[hidden], ins[hidden] = 2, 4            # the legs read as a vehicle
    check("best segment IoU: the visible part against the whole body; 0 when no segment of "
          "the class touches it",
          abs(pv._best_segment_iou(whole, lab, ins, 1) - vis.sum() / whole.sum()) < 1e-4
          and pv._best_segment_iou(whole, np.zeros_like(lab), ins, 1) == 0.0)

    # Two samples, the wall hiding the person's legs in the source only (zero
    # move, so the coarse render IS the photo: legs behind the wall). m0 has a
    # skeleton, m1 none (as every capture before the occlusion-rich ones).
    ds = d / "ds"
    pose = {"x": 0.0, "y": 0.0, "z": 1.5, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    for name in ("m0", "m1"):
        _oracle_record(ds / name / "amodal.npz", geom)
        (ds / name / "camera.json").write_text(json.dumps({"source": pose, "target": pose}))
    names = ["crl_Head__C", "crl_spine__C", "crl_foot__L", "crl_foot__R", "crl_leg__R",
             "crl_hand__L", "crl_root", "crl_leg__L", "crl_arm__R"]
    cx, up, low = (px0 + px1) // 2, py0 + 5, cut + 6
    uv = np.array([[cx, up], [cx, up + 4],                     # the photo shows them
                   [cx - 2, low], [cx + 2, low + 3], [cx, low + 6],   # behind the wall
                   [cx, low], [cx, low],                       # a hand and the root: not body bones
                   [px1 + 8, low],                             # "shown", but off the body in the target
                   [cx, low + 1]], np.float32)                 # hidden in the target too
    uvz = np.concatenate([uv, np.full((len(names), 1), 9.0, np.float32)], axis=1)[None]
    S, Hd = acap.SKEL_SHOWN, acap.SKEL_HIDDEN
    src_vis = np.array([[S, S, Hd, Hd, Hd, Hd, Hd, Hd, Hd]], np.uint8)
    tgt_vis = np.array([[S, S, S, S, S, S, S, S, Hd]], np.uint8)
    acap.save_skeletons(ds / "m0" / acap.SKELETON_FILE, names, [7], [11],
                        np.zeros((1, len(names), 3), np.float32),
                        {"src": (uvz, src_vis), "tgt": (uvz, tgt_vis)}, {"test": 1})
    seg_calls = []

    def fake_segment(img):                     # the grey person, the darker vehicle
        seg_calls.append(img.shape)
        person = img.min(axis=2) >= 190
        veh = (img.min(axis=2) >= 100) & (img.max(axis=2) < 136)
        m = np.where(person, 1, np.where(veh, 2, 0)).astype(np.int32)
        return m, m.copy()

    def it(_data_dir, cfg, n, split="val", samples=None):
        parts = pv.Pipeline2(refinement_model=None, cfg=cfg, device="cpu")
        parts.parser.segment = fake_segment
        for name in ("m0", "m1"):
            yield _oracle_batch(name, zero_move=True)[0], 0, parts

    run = lambda out, **kw: pv.eval_amodal(None, str(ds), str(d / out), coarse_only=True,
                                           amodal_completer=none_c, cfg=_oracle_cfg(), **kw)
    # What the segmenter makes of the coarse render itself: the splat draws the
    # person a little wide, so the expected counts are read off the render.
    c0 = _oracle_cfg(none_c)
    b0 = _oracle_batch("m0", zero_move=True)[0]
    coarse0 = pv.render_provenance(
        pv.scene_from_carla_batch(b0, 0, c0, pv.Pipeline2(refinement_model=None, cfg=c0,
                                                          device="cpu")),
        pv._move_from_batch(b0, 0, c0), with_completed=True)[0]
    lab_c = fake_segment(coarse0)[0]
    seg_calls.clear()
    n_hid, n_vis = int(hidden.sum()), int(vis.sum())
    exp_obs, exp_hid = int((vis & (lab_c == 1)).sum()), int((hidden & (lab_c == 1)).sum())
    exp_iou = pv._best_segment_iou(whole, lab_c, lab_c, 1)
    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=it, PerceptualScorer=_ContentScorer):
        plain = run("plain.json")
        n_plain = len(seg_calls)
        sil = run("sil.json", silhouette=True)
    r0, r1 = sil["records"]
    check("without --silhouette the segmenter never runs and nothing is recorded",
          n_plain == 0 and "silhouette" not in plain
          and not any("_sil_" in k or k.startswith(("sil_", "limb_"))
                      for r in plain["records"] for k in r)
          and plain["summary"]["person"]["occluded"]["sil_recall_model"] is None
          and "limbs" not in plain["summary"]["person"])
    check("with it: one pass per image (a coarse-only run's model IS the coarse render), and "
          "every other field is unchanged",
          len(seg_calls) == 4 and all(r[k] == v for p, r in zip(plain["records"], sil["records"])
                                      for k, v in p.items()))
    check("silhouette recall: the photo's part is a person in both; the legs only in the real "
          "target (the coarse render shows the wall there)",
          r0["observed_px"] == n_vis and r0["observed_sil_model"] == exp_obs > 0.9 * n_vis
          and r0["observed_sil_coarse"] == exp_obs
          and r0["observed_sil_target"] == n_vis and r0["occluded_strict_px"] == n_hid
          and r0["occluded_strict_sil_model"] == exp_hid == 0
          and r0["occluded_strict_sil_coarse"] == 0
          and r0["occluded_strict_sil_target"] == n_hid,
          str({k: v for k, v in r0.items() if "_sil_" in k}))
    check("segment IoU with the whole person: 1 in the real target, the visible share in the render",
          r0["sil_iou_target"] == 1.0 and r0["sil_iou_model"] == exp_iou
          and 0.4 < exp_iou < n_vis / (n_vis + n_hid) + 1e-4, str(r0["sil_iou_model"]))
    limb = {k: v for k, v in r0.items() if k.startswith("limb_")}
    check("limbs: body bones the target shows ON the walker, by what the source showed -- 3 "
          "hidden (found only in the real target), 2 shown (found in both); hands, the root, a "
          "bone off the body and one hidden in the target are left out",
          limb == {"limb_hidden_n": 3, "limb_hidden_model": 0, "limb_hidden_coarse": 0,
                   "limb_hidden_target": 3, "limb_shown_n": 2, "limb_shown_model": 2,
                   "limb_shown_coarse": 2, "limb_shown_target": 2, "limb_out_n": 0,
                   "limb_out_model": 0, "limb_out_coarse": 0, "limb_out_target": 0}, str(limb))
    check("a sample without skeletons.npz records no limbs",
          not any(k.startswith("limb_") for k in r1) and "sil_iou_model" in r1
          and sil["silhouette"] == {"seg_model": CFG.seg_model_id, "reach_px": pv.LIMB_REACH_PX,
                                    "samples_with_skeletons": 1}, str(sil.get("silhouette")))
    sp = sil["summary"]["person"]
    check("summary: pooled silhouette recall per part, mean IoU, limbs",
          sp["occluded_strict"]["sil_recall_model"] == 0.0
          and sp["occluded_strict"]["sil_recall_target"] == 1.0
          and sp["observed"]["sil_recall_model"] == round(exp_obs / n_vis, 4)
          and sp["sil_iou"]["target"] == 1.0
          and sp["limbs"]["hidden"] == {"people": 1, "bones": 3, "recall_model": 0.0,
                                        "recall_coarse": 0.0, "recall_target": 1.0}
          and sp["limbs"]["shown"]["recall_model"] == 1.0 and "out" not in sp["limbs"],
          str(sp.get("limbs")))
    check("...and the table prints them",
          any("SILHOUETTE RECALL" in m for m in cap.msgs)
          and any("person / hidden" in m for m in cap.msgs))

    # compare_amodal: a second run that draws half of each hidden part and
    # finds every hidden limb
    better = json.loads(json.dumps(sil))
    for r in better["records"]:
        for key in ("occluded", "occluded_strict"):
            r[f"{key}_sil_model"] = r[f"{key}_px"] // 2
        r["sil_iou_model"] = round(r["sil_iou_model"] + 0.1, 4)
        if "limb_hidden_n" in r:
            r["limb_hidden_model"] = r["limb_hidden_n"]
    (d / "better.json").write_text(json.dumps(better))
    with _Capture():
        c = pv.compare_amodal([str(d / "sil.json"), str(d / "better.json")])
        c_plain = pv.compare_amodal([str(d / "plain.json"), str(d / "sil.json")])
    pb = str(d / "better.json")
    row, extra = c["by_category"][pb]["person"]["occluded_strict"], c["silhouette"][pb]["person"]
    check("compare_amodal: the part's silhouette recall, paired per actor",
          row["n_sil"] == 2 and abs(row["sil_diff"] - (n_hid // 2) / n_hid) < 1e-9
          and row["sil_interpretable"] is False, str(row))
    check("...the segment IoU, and the hidden limbs found per person (the 2 shown bones are "
          f"under the {pv.LIMB_MIN_BONES}-bone minimum: no row)",
          extra["sil_iou"]["n"] == 2 and abs(extra["sil_iou"]["diff"] - 0.1) < 1e-9
          and extra["limb_hidden"]["n"] == 1 and extra["limb_hidden"]["diff"] == 1.0
          and "limb_shown" not in extra and "limb_out" not in extra, str(extra))
    check("...and none of it when a run was scored without --silhouette",
          "silhouette" not in c_plain
          and "sil_diff" not in c_plain["by_category"][str(d / "sil.json")]["person"]["occluded"])

    # Hidden parts from ESTIMATED geometry: the estimators' scene, the ground
    # truth's actors and hidden parts.
    est_calls = []

    def est(_parts, image_np, *_a):
        est_calls.append(image_np.shape)
        b = _oracle_batch("x", zero_move=True)[0]
        depth = b["src_depth"][0, 0].numpy().astype(np.float32) * 1.25
        inst = b["src_instance"][0, 0].numpy()
        return {"depth_map": depth, "label_map": b["src_seg"][0, 0].numpy().astype(np.int32),
                "instance_map": np.where(inst == 11, 1, np.where(inst == 22, 2, 0)).astype(np.int32),
                "confidence": np.ones_like(depth), "depth_scale": 1.0,
                "camera_height_est_m": None}

    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=it, PerceptualScorer=_ContentScorer,
                                                    _run_estimators=est):
        e1 = run("est.json", geometry="estimated", geometry_cache=str(d / "cache"))
        n1 = len(est_calls)
        run("est2.json", geometry="estimated", geometry_cache=str(d / "cache"))
        c_geo = pv.compare_amodal([str(d / "plain.json"), str(d / "est.json")])
    px = lambda e: [(r["sample"], r["instance_id"], r["category"], r["src_hidden_frac"])
                    + tuple(r[f"{k}_px"] for k in pv.AMODAL_PARTS) for r in e["records"]]
    check("--geometry estimated: the estimators ran once per photo, then the cache served them",
          n1 == 2 and len(est_calls) == 2, f"{n1}, {len(est_calls)}")
    check("...the header names them, and a ground-truth run names nothing",
          e1["geometry"]["seg_model"] == CFG.seg_model_id and "geometry" not in plain
          and any("ESTIMATED geometry" in m for m in cap.msgs))
    check("...and what is scored is the ground truth's: the same actors, hidden fractions and "
          "part sizes, so the two runs pair",
          px(e1) == px(plain) and c_geo["n_paired_actors"] == 2
          and [r["geometry"] for r in c_geo["runs"]] == ["gt", "estimated"])
    # The labels oracle: the estimators' depth, the simulator's labels and ids.
    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=it, PerceptualScorer=_ContentScorer,
                                                    _run_estimators=est):
        e_gt = run("est_lgt.json", geometry="estimated", geometry_cache=str(d / "cache"),
                   est_labels="gt")
        b_x = _oracle_batch("m0", zero_move=True)[0]
        c_x = _oracle_cfg(none_c)
        parts_x = pv.Pipeline2(refinement_model=None, cfg=c_x, device="cpu")
        s_est = pv.scene_from_carla_batch_estimated(b_x, 0, c_x, parts_x, str(d / "cache"))
        s_lgt = pv.scene_from_carla_batch_estimated(b_x, 0, c_x, parts_x, str(d / "cache"),
                                                    labels="gt")
    check("--est_labels gt: the estimators' depth with the simulator's instance ids (the "
          "segmenter's own ids are 1 and 2), recorded in the header and the title",
          np.array_equal(s_lgt.parsed["depth_map"], s_est.parsed["depth_map"])
          and set(np.unique(s_lgt.parsed["instance_map"]).tolist()) == {0, 11, 22}
          and set(np.unique(s_est.parsed["instance_map"]).tolist()) == {0, 1, 2}
          and e_gt.get("est_labels") == "gt" and "est_labels" not in e1
          and any("GROUND-TRUTH labels" in m for m in cap.msgs)
          and px(e_gt) == px(plain))
    check("...refused without --geometry estimated, and for an unknown value",
          raises(lambda: run("x.json", est_labels="gt"))
          and raises(lambda: run("x.json", geometry="estimated",
                                 geometry_cache=str(d / "cache"), est_labels="panoptic")))
    check("compare tells an oracle run from a plain estimated one",
          "oracle" in pv._geometry_desc({"geometry": e1["geometry"], "est_labels": "gt"})
          and "oracle" not in pv._geometry_desc({"geometry": e1["geometry"]}))
    scaled = _oracle_cfg()
    scaled.real_depth_global_scale = 0.965
    check("an oracle with estimated geometry, the estimators' settings without it, and an "
          "unknown geometry are refused",
          raises(lambda: run("x.json", oracle="mask", geometry="estimated"))
          and raises(lambda: run("x.json", geometry_cache="c"))
          and raises(lambda: pv.eval_amodal(None, str(ds), "x.json", coarse_only=True, cfg=scaled))
          and raises(lambda: run("x.json", geometry="lidar")))

    saved = sys.argv
    try:
        sys.argv = ["p", "coarse_amodal", "--data_dir", "d", "--split", "fresh", "--geometry",
                    "estimated", "--geometry_cache", "c", "--depth_global_scale", "0.965",
                    "--depth_edge_tau", "0.02", "--depth_crossfit", "xf", "--silhouette"]
        a = pv.parse_args()
        k = pv._calibration_cfg(a)
        ok = (a.split == "fresh" and a.geometry == "estimated" and a.geometry_cache == "c"
              and a.silhouette and k.real_depth_global_scale == 0.965
              and k.real_depth_edge_tau == 0.02 and k.depth_crossfit_dir == "xf")
        sys.argv = ["p", "eval_amodal", "--checkpoint", "c.pt", "--data_dir", "d"]
        a = pv.parse_args()
        ok &= a.geometry == "gt" and not a.silhouette and pv._calibration_cfg(a) is None
    finally:
        sys.argv = saved
    check("CLI: eval_amodal / coarse_amodal --geometry ... --silhouette, --split fresh", ok)

    # The vehicle-proxy cut (Config.proxy_carve): a coarse-only run asks for
    # it, a checkpoint run takes it from its checkpoint, the header records it.
    with _Capture(logging.INFO) as cap, pv._patched(_val_iter=it, PerceptualScorer=_ContentScorer):
        cut = run("cut.json", proxy_carve=True)
        c_cut = pv.compare_amodal([str(d / "plain.json"), str(d / "cut.json")])
    check("--proxy_carve: recorded in the header and the table's title; absent without it",
          cut.get("proxy_carve") is True and "proxy_carve" not in plain
          and any("vehicle proxies CUT" in m for m in cap.msgs)
          and [r["proxy_carve"] for r in c_cut["runs"]] == [False, True])
    check("...refused with a checkpoint (its renderer is the one it was trained on)",
          raises(lambda: pv.eval_amodal("ck.pt", str(ds), "x.json", proxy_carve=True,
                                        cfg=_oracle_cfg())))
    note = pv._frontend_note({"proxy_carve": True}, {})
    check("compare warns when two runs rendered vehicle proxies differently, and only then",
          note is not None and "vehicle proxies cut" in note
          and pv._frontend_note({"proxy_carve": True}, {"proxy_carve": True}) is None
          and pv._frontend_note({}, {}) is None, str(note)[:120])
    saved = sys.argv
    try:
        sys.argv = ["p", "coarse_amodal", "--data_dir", "d", "--proxy_carve"]
        ok = pv.parse_args().proxy_carve is True
        sys.argv = ["p", "coarse_amodal", "--data_dir", "d"]
        ok &= pv.parse_args().proxy_carve is False
    finally:
        sys.argv = saved
    check("CLI: coarse_amodal --proxy_carve", ok)

    # The fresh test town: a split of its own, never part of train, and closed
    # to every evaluation until its plan is declared.
    towns = d / "towns"
    for n in ("Town01_000000", "Town02_000000", "Town05_000000", "Town15_000000",
              "Town15_000001", "Town99_000000"):
        (towns / n).mkdir(parents=True)
    with _Capture():
        got = {s: [p.name for p in pv.CARLADataset(str(towns), CFG, split=s).samples]
               for s in ("train", "val", "test", "fresh")}
    check("split fresh = Config.fresh_towns; train leaves it out (and still takes a town in no list)",
          got == {"train": ["Town01_000000", "Town99_000000"], "val": ["Town02_000000"],
                  "test": ["Town05_000000"], "fresh": ["Town15_000000", "Town15_000001"]},
          str(got))
    had = os.environ.pop(pv.FRESH_ENV, None)
    try:
        closed = (raises(lambda: pv.require_fresh_declared("fresh"))
                  and raises(lambda: next(pv._val_iter(str(towns), CFG, 0, "fresh")))
                  and "fresh_declared" not in pv._run_stamp())
        pv.require_fresh_declared("val")
        os.environ[pv.FRESH_ENV] = "2027-01-08"
        pv.require_fresh_declared("fresh")
        opened = pv._run_stamp().get("fresh_declared") == "2027-01-08"
    finally:
        os.environ.pop(pv.FRESH_ENV, None)
        if had is not None:
            os.environ[pv.FRESH_ENV] = had
    check("--split fresh is refused until the declared job sets " + pv.FRESH_ENV
          + "; then every result is stamped with it", closed and opened)


def test_stereo_cityscapes():
    print("\nC7d: Cityscapes -> real_stereo's pairs; real_stereo moves each pair by its own baseline")
    import copy
    import pipeline2_carla_v2 as pc
    root = TMP / "cityscapes"
    img = np.zeros((128, 256, 3), np.uint8)
    img[:64], img[64:] = (150, 170, 200), (70, 70, 72)
    img[40:110, 100:120] = (200, 180, 160)
    ids = {"frankfurt": ["000000_000294", "000000_000576"], "lindau": ["000000_000019"]}
    base = {"frankfurt_000000_000294": 0.2094, "frankfurt_000000_000576": 0.2094,
            "lindau_000000_000019": 0.2153}
    for city, frames in ids.items():
        for side in ("leftImg8bit", "rightImg8bit"):
            (root / side / "val" / city).mkdir(parents=True, exist_ok=True)
            for f in frames:
                cv2.imwrite(str(root / side / "val" / city / f"{city}_{f}_{side}.png"), img)
        (root / "camera" / "val" / city).mkdir(parents=True, exist_ok=True)
        for f in frames:
            (root / "camera" / "val" / city / f"{city}_{f}_camera.json").write_text(json.dumps(
                {"extrinsic": {"baseline": base[f"{city}_{f}"], "z": 1.18 if city == "frankfurt" else 1.22},
                 "intrinsic": {"fx": 2262.5, "fy": 2265.3, "u0": 1097.0, "v0": 513.1}}))
    cv2.imwrite(str(root / "leftImg8bit" / "val" / "lindau" / "lindau_000000_000077_leftImg8bit.png"), img)
    out = TMP / "cs_pairs"
    with _Capture():
        cal = pv.stereo_from_cityscapes(str(root / "leftImg8bit"), str(root / "rightImg8bit"),
                                        str(out), camera_root=str(root / "camera"))
    names = sorted(p.stem for p in (out / "left").glob("*.png"))
    check("left/ and right/ hold the same <city>_<seq>_<frame>.png names; a left image "
          "without its right one is skipped and listed",
          names == sorted(base) and names == sorted(p.stem for p in (out / "right").glob("*.png"))
          and cal["skipped"] == ["lindau_000000_000077"], str(names))
    check("calib.json: each pair's baseline from its camera file, their median, the median "
          "camera height, nothing nominal",
          cal["baselines_m"] == base and abs(cal["baseline_m"] - 0.2094) < 1e-9
          and abs(cal["camera_height_m"] - 1.18) < 1e-9 and cal["nominal_pairs"] == []
          and json.loads((out / "calib.json").read_text())["baselines_m"] == base)
    with _Capture():
        cal2 = pv.stereo_from_cityscapes(str(root / "leftImg8bit"), str(root / "rightImg8bit"),
                                         str(TMP / "cs_nominal"))
    check("without the camera package every pair gets the nominal baseline, and says so",
          set(cal2["baselines_m"].values()) == {pv.CITYSCAPES_BASELINE_M}
          and len(cal2["nominal_pairs"]) == 3 and cal2["camera_height_m"] is None)
    seen = []
    orig_rp = pv.render_provenance

    def rp(assets, move, *a, **k):
        seen.append(round(float(move.tx), 6))
        return orig_rp(assets, move, *a, **k)
    est, _calls = _photo_estimators()
    pat = dict(load_bundle=lambda *a, **k: controlnet_bundle(), sample_novel_view=_seed_stub_sampler,
               _run_estimators=est, render_provenance=rp)
    orig_seg = pc.SceneParser.segment
    pc.SceneParser.segment = lambda self, im, model_id=None: (np.zeros(im.shape[:2], np.int32),
                                                              np.zeros(im.shape[:2], np.int32))
    try:
        with _Capture(logging.INFO), pv._patched(**pat):
            res = pv.real_stereo(str(out), ["ck/a.pt"], str(TMP / "cs_out"), names=["method"],
                                 num_inference_steps=2, cfg=copy.deepcopy(CFG))
    finally:
        pc.SceneParser.segment = orig_seg
    got = {v["left"].rsplit(".", 1)[0]: v["baseline_m"] for v in res["pairs"].values()
           if "baseline_m" in v}
    check("real_stereo moves each pair by its own baseline, and records it",
          got == base and set(seen) == set(base.values()) and res["per_pair_baselines"]
          and res["n_pairs"] == 3, f"{got} {sorted(set(seen))}")


def test_ped_check():
    print("\nC7f: ped_check (1 Dec, IROS): a person detector on real_stereo's saved views "
          "against the real target")
    import contextlib
    import io
    root = TMP / "ped_pairs"
    (root / "right").mkdir(parents=True, exist_ok=True)
    H, W = 360, 640
    K = np.array([[500.0, 0.0, 319.3], [0.0, 500.0, 181.7], [0.0, 0.0, 1.0]])
    stems = ["scene-a_00_d1", "scene-a_01_d3", "scene-b_00_d1"]
    for s in stems:
        cv2.imwrite(str(root / "right" / f"{s}.png"), np.zeros((H, W, 3), np.uint8))
    (root / "calib.json").write_text(json.dumps(
        {"baseline_m": 1.0, "intrinsics": {s: K.tolist() for s in stems},
         "pairs": {s: {"scene": s.split("_")[0]} for s in stems}}))
    band = pv.default_band(CFG)
    region = pv.place_photo(np.zeros((H, W, 3), np.uint8), K, CFG, band)[1]
    ys, xs = np.where(region)
    cy, x_lo, x_hi = int(ys.mean()), int(xs.min()), int(xs.max())
    out_x = next(x for x in range(CFG.image_w) if not region[cy, x])   # outside the photo

    def canvas(people):                      # white boxes (x, top, height) on black
        img = np.zeros((CFG.image_h, CFG.image_w, 3), np.uint8)
        for x, top, h in people:
            img[top:top + h, x:x + 12] = 255
        return img
    p1, p2 = (x_lo + 10, cy - 15, 30), (x_lo + 60, cy - 15, 30)

    def stand_in(rgb):                       # "detects" each white box
        n, _, st, _ = cv2.connectedComponentsWithStats((rgb[..., 0] > 128).astype(np.uint8))
        b = [(x, y, x + w, y + h) for x, y, w, h, a in st[1:] if a >= 20]
        return np.array(sorted(b, key=lambda t: -(t[2] - t[0]) * (t[3] - t[1])), float)

    def run(name, tag, views):
        d = TMP / name
        d.mkdir(parents=True, exist_ok=True)
        pairs = {}
        for s in stems:
            pairs[s] = {"left": f"{s}.png", "cluster": s.split("_")[0],
                        "scores": {w: {} for w in views if w != "coarse"},
                        "reference": {"coarse": {}} if "coarse" in views else {}}
            cv2.imwrite(str(d / f"{s}_target.png"), canvas([p1, p2]))
            for w, people in views.items():
                cv2.imwrite(str(d / f"{s}_{w}.png"), canvas(people))
        (d / "real_stereo.json").write_text(json.dumps(
            {"pairs_tag": tag, "band": list(band), "pairs_dir": str(root), "pairs": pairs}))
        return str(d)
    shifted = (p1[0] + 20, p1[1], p1[2])                             # IoU 0: a miss and a stray
    ra = run("ped_run_a", "t1", {"good": [p1, p2], "bad": [shifted, p2], "coarse": []})
    rb = run("ped_run_b", "t1", {"ext": [p1, p2, (out_x, cy - 15, 30), (x_lo + 100, cy, 8)]})
    with contextlib.redirect_stdout(io.StringIO()):
        res = pv.ped_check([ra, rb], ["good", "bad", "coarse", "ext"], str(TMP / "ped.json"),
                           detector=stand_in, cfg=CFG, n_boot=200)
    s = res["summary"]
    check("ped_check: the target's 6 people; a faithful view keeps all; a shifted person is a "
          "miss and a stray (recall and precision 0.5); an empty view keeps none",
          res["n_people"] == 6 and s["good"]["recall"] == 1.0 and s["good"]["precision"] == 1.0
          and s["bad"]["recall"] == 0.5 and s["bad"]["precision"] == 0.5
          and s["coarse"]["recall"] == 0.0 and s["coarse"]["precision"] is None,
          str({w: (s[w]["recall"], s[w]["precision"]) for w in s}))
    check("ped_check: a person outside the photo's pixels or under 16 px is not counted; a view "
          "is read from the run that scores it",
          s["ext"]["recall"] == 1.0 and s["ext"]["precision"] == 1.0
          and res["sources"]["ext"] == rb and res["sources"]["good"] == ra, str(s["ext"]))
    pb = res["paired"]["bad - good"]["recall"]
    check("ped_check: paired against the first view on the same scene draws",
          pb["diff"] == -0.5 and pb["ci"] == [-0.5, -0.5] and res["n_clusters"] == 2, str(pb))
    check("_match_people is one to one: two predictions on one person keep one",
          pv._match_people(np.array([[0, 0, 10, 30.0]]), np.array([[0, 0, 10, 30.0]] * 2)) == 1)
    rc = run("ped_run_c", "t2", {"other": [p1]})
    for runs, whos, why in (([ra, rc], ["good"], "runs of other pairs"),
                            ([ra], ["good", "nobody"], "a view no run scores")):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                pv.ped_check(runs, whos, str(TMP / "ped_x.json"), detector=stand_in, cfg=CFG)
            refused = False
        except SystemExit:
            refused = True
        check(f"ped_check refuses {why}", refused)


def test_stereo_pairs_external():
    print("\nC7e: pairs with true poses (nuscenes_pairs.py's calib.json) and an outside "
          "model's views of them (flash3d_carla.py export_pairs)")
    import copy
    from PIL import Image
    import pipeline2_carla_v2 as pc
    root = TMP / "true_pairs"
    for d in ("left", "right", "masks"):
        (root / d).mkdir(parents=True, exist_ok=True)
    H, W = 360, 640                             # the photo's own camera, not the canvas's
    K = np.array([[500.0, 0.0, 319.3], [0.0, 500.0, 181.7], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (H, W, 3)).astype(np.float32), (0, 0), 3)
    base = np.clip(128 + 4 * (base - 128), 0, 255)          # contrast, so a shift shows
    stems = ["scene-a_00_d1", "scene-a_01_d3", "scene-b_00_d1"]
    moves, intr, info, photos = {}, {}, {}, {}
    for i, s in enumerate(stems):
        left = np.clip(base + 9 * i, 0, 255).astype(np.uint8)
        right = np.roll(left, 2, axis=1)
        photos[s] = right
        cv2.imwrite(str(root / "left" / f"{s}.png"), left[:, :, ::-1])
        cv2.imwrite(str(root / "right" / f"{s}.png"), right[:, :, ::-1])
        flags = np.full((H, W), pv.PAIR_STATIC, np.uint8)
        flags[100:300, 260:300] |= pv.PAIR_STILL_PERSON
        cv2.imwrite(str(root / "masks" / f"{s}.png"), flags)
        moves[s] = pc.CameraMove(tz=1.0 + 2.0 * (i % 2), move_type="drive").as_dict()
        intr[s] = K.tolist()
        info[s] = {"scene": s.split("_")[0]}
    calib = {"baseline_m": 1.0, "moves": moves, "intrinsics": intr,
             "camera_heights_m": {s: 1.5 for s in stems}, "pairs": info}
    (root / "calib.json").write_text(json.dumps(calib))
    tag = pv._pairs_tag(calib)
    hw = (96, 176)                                # Flash3D-like: its own size, 16:9-ish

    def views(name, shift=0, tag_=tag, drop=()):
        d = TMP / f"ext_{name}"
        d.mkdir(parents=True, exist_ok=True)
        for s in stems:
            if s in drop:
                continue
            img = np.roll(photos[s], shift, axis=1)
            Image.fromarray(img).resize((hw[1], hw[0]), Image.LANCZOS).save(d / f"{s}.png")
        (d / "export.json").write_text(json.dumps({"kind": "pairs", "pairs_tag": tag_}))
        return str(d)
    oracle, shifted = views("oracle"), views("shifted", shift=3)
    band = pv.default_band(CFG)
    tgt, view = pv.place_photo(photos[stems[0]], K, CFG, band)
    small = np.asarray(Image.fromarray(photos[stems[0]]).resize((hw[1], hw[0]), Image.LANCZOS))
    good = pv.place_render(small, K, (H, W), CFG)
    Kn = K.copy()
    Kn[0] *= hw[1] / W
    Kn[1] *= hw[0] / H                            # cx * s: half a render pixel off
    naive = pv._warp_affine_area(small, pv.photo_on_canvas(Kn, CFG), (CFG.image_h, CFG.image_w),
                                 interp=cv2.INTER_LANCZOS4, border=cv2.BORDER_REPLICATE)
    p_good = pv._masked_psnr_uint8(good, tgt, view)
    p_naive = pv._masked_psnr_uint8(naive, tgt, view)
    check("place_render: the photo at another size, with its centre-aligned K, lands where "
          "place_photo puts the photo (half a pixel off is visibly worse)",
          p_good > 27.0 and p_good > p_naive + 1.5, f"{p_good:.1f} dB vs {p_naive:.1f} dB")
    est, _calls = _photo_estimators()
    orig_seg = pc.SceneParser.segment

    def seg(self, im, model_id=None):              # people: a strip inside the still box
        lab = np.zeros(im.shape[:2], np.int32)
        h, w = im.shape[:2]
        lab[int(0.40 * h):int(0.62 * h), int(0.43 * w):int(0.46 * w)] = 1
        return lab, np.zeros(im.shape[:2], np.int32)
    pc.SceneParser.segment = seg
    try:
        with _Capture(logging.INFO), pv._patched(_run_estimators=est):
            res = pv.real_stereo(str(root), [], str(TMP / "tp_out"), cfg=copy.deepcopy(CFG),
                                 externals={"oracle": oracle, "shifted": shifted})
            # 16 Dec: with KEEP_SEEN an outside view gets the copied pixels too.
            seen_res = pv.real_stereo(str(root), [], str(TMP / "tp_seen"),
                                      cfg=copy.deepcopy(CFG), externals={"oracle": oracle},
                                      keep_seen=True)
            # 1 Dec: --subset k scores the pairs export_depth --subset k exported.
            from flash3d_carla import subset_keep
            ks = [k for k in range(2, 80)
                  if 0 < sum(subset_keep(s, k) for s in stems) < len(stems)]
            sub_res = (pv.real_stereo(str(root), [], str(TMP / "tp_sub"), cfg=copy.deepcopy(CFG),
                                      subset=ks[0]) if ks else None)
            refused = []
            for why, ext in (("other pairs", {"x": views("other", tag_="0" * 12)}),
                             ("a missing view", {"x": views("partial", drop=stems[1:2])}),
                             ("a reference's name", {"coarse": oracle})):
                try:
                    pv.real_stereo(str(root), [], str(TMP / "tp_out2"), cfg=copy.deepcopy(CFG),
                                   externals=ext)
                    refused.append((why, False))
                except SystemExit:
                    refused.append((why, True))
    finally:
        pc.SceneParser.segment = orig_seg
    check("real_stereo --subset k: only the pairs subset_keep picks, recorded in the JSON",
          sub_res is not None and sorted(sub_res["pairs"]) == sorted(
              s for s in stems if subset_keep(s, ks[0])) and sub_res["subset"] == ks[0],
          str(ks[:1]))
    sm = res["summary"]
    check("pairs with true poses: each its own move, placed by its K, intervals over scenes, "
          "the static and static_people rows",
          res["per_pair_moves"] and res["per_pair_intrinsics"] and res["n_clusters"] == 2
          and res["pairs"][stems[1]]["move"]["tz"] == 3.0
          and sm["coarse"]["static_people"] is not None and res["pairs_tag"] == tag,
          f"clusters {res['n_clusters']}, static_people {sm['coarse']['static_people']}")
    check("outside views: scored beside the references and paired with them",
          set(res["externals"]) == {"oracle", "shifted"} and "oracle - coarse" in res["paired"]
          and "oracle - shifted" in res["paired"]
          and (TMP / "tp_out" / f"{stems[0]}_oracle.png").is_file())
    check("...the target photo itself at 96x176 scores high on the target's pixels, and the "
          "same 3 px off scores lower: the views line up",
          sm["oracle"]["all"] > 27.0 and sm["oracle"]["all"] > sm["shifted"]["all"] + 2.0
          and res["paired"]["oracle - shifted"]["all"]["diff"] > 0,
          f"oracle {sm['oracle']['all']:.1f}, shifted {sm['shifted']['all']:.1f} dB")
    check("refused: views of " + ", ".join(w for w, _ in refused), all(ok for _, ok in refused),
          refused)
    ss, sd = seen_res["summary"], TMP / "tp_seen"
    comp = cv2.imread(str(sd / f"{stems[0]}_oracle+seen.png"))
    ext_v = cv2.imread(str(sd / f"{stems[0]}_oracle.png"))
    seen_v = cv2.imread(str(sd / f"{stems[0]}_seen.png"))
    from_one = (comp is not None and ext_v is not None and seen_v is not None
                and bool(np.all((comp == seen_v).all(-1) | (comp == ext_v).all(-1)))
                and bool((comp == seen_v).all(-1).any()))
    check("16 Dec, KEEP_SEEN: an outside view gets the copied pixels too (<external>+seen), "
          "scored, paired and saved; every pixel is the copy's or the view's, and the "
          "disocclusions are the view's own",
          "oracle+seen" in ss and "oracle - oracle+seen" in seen_res["paired"]
          and "oracle+seen - seen_inpaint" in seen_res["paired"] and from_one
          and (ss["oracle"]["dis"] is None or ss["oracle+seen"]["dis"] == ss["oracle"]["dis"]),
          f"rows {sorted(ss)}; one source per pixel: {from_one}")


def test_real_photos():
    print("\nC7: real_photos -- a folder of photos, every model, the zero move as the one real target")
    import copy
    d = TMP / "real_batch"
    (d / "photos").mkdir(parents=True, exist_ok=True)
    img = np.zeros((360, 640, 3), np.uint8)
    img[:180], img[180:] = (150, 170, 200), (70, 70, 72)
    img[150:300, 260:300], img[200:280, 380:520] = (200, 180, 160), (40, 60, 160)
    for name in ("a street.jpg", "b_street.png", "c_generated.jpg"):
        cv2.imencode("." + name.rsplit(".", 1)[1], img[:, :, ::-1])[1].tofile(
            str(d / "photos" / name))
    (d / "photos" / "notes.txt").write_text("not a photo")
    (d / "photos" / "broken.jpg").write_bytes(b"not an image")
    est, calls = _photo_estimators()
    loads = []

    def load(*a, **k):
        loads.append(a[0])
        return controlnet_bundle()

    pat = dict(load_bundle=load, sample_novel_view=_seed_stub_sampler, _run_estimators=est)
    kw = dict(size=BAND_SIZE, frames=3, num_inference_steps=2)
    with _Capture(logging.INFO) as cap, pv._patched(**pat):
        res = pv.real_photos(str(d / "photos"), ["ck/a.pt", "ck/b.pt"], str(d / "inputs"),
                             str(d / "out"), names=["method", "controlnet"],
                             exclude=["c_generated.jpg"], cfg=copy.deepcopy(CFG), **kw)
    moves = [pv.REAL_ZERO] + list(pv.real_moves(6.0))
    ok_ids = [k for k, v in res["photos"].items() if "error" not in v]
    check("every readable photo is lifted; an excluded name, a text file and a broken file "
          "are not (the broken one is recorded)",
          res["n_photos"] == 2 and sorted(ok_ids) == ["a_street", "b_street"]
          and res["photos"]["broken"]["error"] == "unreadable"
          and not any("generated" in k for k in res["photos"]) and res["left_out"] == ["c_generated.jpg"],
          str(sorted(res["photos"])))
    check("each scene is built once and each checkpoint loaded once",
          len(calls) == 2 and loads == ["ck/a.pt", "ck/b.pt"], f"{len(calls)}, {loads}")
    check("per photo: the canvas, each move's coarse render and holes, each model's view -- "
          "the declared moves and the zero move",
          res["moves"] == moves and all(
              (d / "out" / pid / sub_ / f"{m}.png").exists()
              for pid in ok_ids for sub_ in ("coarse", "hole", "method", "controlnet")
              for m in moves) and (d / "out" / "a_street" / "canvas.png").exists())
    sc = res["photos"]["a_street"]["scores"]["method"]
    check("scores: kept (against its own coarse render) and zero (against the photo), each "
          "also on people",
          set(sc) == {"kept", "kept_people", "zero", "zero_people"}
          and all(isinstance(sc[k], float) for k in ("kept", "zero")), str(sc))
    pair = res["pairs"]["method - controlnet"]
    check("the same weights under two names tie exactly, paired over photos",
          pair["kept"]["n_photos"] == 2 and pair["kept"]["diff"] == 0.0
          and pair["zero"]["diff"] == 0.0 and res["summary"]["method"] == res["summary"]["controlnet"])
    man = json.loads((d / "inputs" / "a_street" / "manifest.json").read_text())
    check("ViewCrafter's inputs per photo: the declared moves only (no zero move)",
          man["samples"] == moves[1:] and man["split"] == "real"
          and (d / "inputs" / "a_street" / moves[1] / "frame_02.png").exists())
    check("the table is logged", any("REAL PHOTOS: 2 photos" in m for m in cap.msgs))
    loads.clear()
    with _Capture(), pv._patched(**pat):
        only = pv.real_photos(str(d / "photos"), [], None, str(d / "scenes"), limit=1,
                              cfg=copy.deepcopy(CFG), **kw)
    check("no checkpoints: scenes and renders only -- nothing loaded, no scores, --limit 1",
          loads == [] and only["n_photos"] == 1 and only["summary"] == {} and only["pairs"] == {}
          and (d / "scenes" / "a_street" / "coarse" / "zero.png").exists())
    check("names must match the checkpoints; a completer and checkpoints together are refused",
          raises(lambda: pv.real_photos(str(d / "photos"), ["ck/a.pt"], None, str(d / "x"),
                                        names=["a", "b"]))
          and raises(lambda: pv.real_photos(str(d / "photos"), ["ck/a.pt"], None, str(d / "x"),
                                            amodal_completer="c.pt")))
    saved = sys.argv
    try:
        sys.argv = ["p", "real_photos", "--image_dir", "ph", "--output_dir", "o", "--checkpoints",
                    "a.pt", "b.pt", "--names", "m", "c", "--exclude", "x.jpg", "--seed", "2"]
        a = pv.parse_args()
        ok = (a.checkpoints == ["a.pt", "b.pt"] and a.names == ["m", "c"] and a.seed == 2
              and a.exclude == ["x.jpg"] and a.camera_height == 1.5 and a.inputs_dir is None)
        sys.argv = ["p", "real_photos", "--image_dir", "ph", "--output_dir", "o"]
        ok &= pv.parse_args().checkpoints == []
    finally:
        sys.argv = saved
    check("CLI: real_photos", ok)


def _street_estimators(cam_h=3.0, bias=1.3, people=True, ground=True):
    """Depth Anything + Mask2Former stand-in for a street seen from cam_h metres
    up by a depth model that reads `bias` x too far: flat ground below the
    horizon and three standing adults, 1.7 m tall, on it. Built at the band's
    resolution and handed back at the 2x the estimators are shown."""
    def run(_parts, image_np):
        h2, w2 = image_np.shape[:2]
        bh, bw = h2 // 2, w2 // 2
        f = (bw / 2.0) / math.tan(math.radians(CFG.fov_deg / 2.0))
        cy = bh / 2.0
        seg = np.full((bh, bw), 5, np.int32)                 # a wall, far away
        depth = np.full((bh, bw), 60.0, np.float32)
        inst = np.zeros((bh, bw), np.int32)
        if ground:
            for y in range(int(cy) + 10, bh):
                seg[y], depth[y] = 3, cam_h * f / (y - cy)
        if people:
            for n, (zp, x0, wd) in enumerate(((8.0, 40, 10), (11.0, 110, 8), (15.0, 180, 6)), 1):
                yf, hp = int(round(cy + cam_h * f / zp)), int(round(1.7 * f / zp))
                seg[yf - hp:yf + 1, x0:x0 + wd] = 1
                inst[yf - hp:yf + 1, x0:x0 + wd] = n
                depth[yf - hp:yf + 1, x0:x0 + wd] = zp
        up = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)
        return {"depth_map": up(depth * bias), "label_map": up(seg), "instance_map": up(inst),
                "confidence": np.ones((h2, w2), np.float32)}
    return run


class _PoolVae:
    """An 'autoencoder' that keeps one value per 8x8 cell."""

    def __init__(self, fail=False):
        self.fail = fail

    def encode(self, x):
        if self.fail:
            raise RuntimeError("out of memory (stub)")
        return types.SimpleNamespace(
            latent_dist=types.SimpleNamespace(mean=torch.nn.functional.avg_pool2d(x, 8)))

    def decode(self, z, return_dict=False):
        return (torch.nn.functional.interpolate(z, scale_factor=8, mode="nearest"),)


def test_real_photo_scale():
    print("\nC7: a real photo's scale -- people as rulers first, then the camera height; "
          "the autoencoder's ceiling")
    import copy
    import dataclasses
    band = pv.default_band(CFG, BAND_SIZE)
    y0, y1 = band
    rgb = np.zeros((360, 640, 3), np.uint8)

    def lift(est, ruler=1.7, height=1.5, tau=None):
        c = copy.deepcopy(CFG)
        c.real_depth_ruler_m, c.real_camera_height_m, c.real_depth_edge_tau = ruler, height, tau
        c.real_depth_global_scale = None
        with _Capture(), pv._patched(_run_estimators=est):
            return pv.letterbox_photo(rgb, c, band, None, 2)[1]

    p = lift(_street_estimators())
    check("a camera 3 m up, depth read 1.3x too far: three people as rulers put the scene at "
          "its true scale, and the ground 3 m below the camera",
          p["depth_calibration"] == "ruler" and p["ruler_people"] == 3
          and abs(p["depth_scale"] - 1 / 1.3) < 0.02
          and abs(p["ground_below_camera_m"] - 3.0) < 0.15 and p["depth_predicted"] is True,
          f"{p['depth_calibration']} x{p['depth_scale']} ground {p['ground_below_camera_m']}")
    q = lift(_street_estimators(), ruler=None)
    check("the camera height alone would have made that scene half its size (1.5 m assumed)",
          q["depth_calibration"] == "height" and abs(q["depth_scale"] - 1.5 / 3.9) < 0.02
          and abs(q["camera_height_est_m"] - 3.9) < 0.15
          and abs(q["ground_below_camera_m"] - 1.5) < 0.1,
          f"{q['depth_calibration']} x{q['depth_scale']}")
    q = lift(_street_estimators(people=False))
    check("no person to measure: the camera height, from the ground plane",
          q["depth_calibration"] == "height" and q["ruler_people"] == 0
          and abs(q["depth_scale"] - 1.5 / 3.9) < 0.02, f"{q['depth_calibration']}")
    q = lift(_street_estimators(people=False, ground=False))
    check("neither: the depth model's own scale, and it says so",
          q["depth_calibration"] == "none" and q["depth_scale"] == 1.0
          and q["ground_below_camera_m"] is None and q["camera_height_est_m"] is None)
    check("the calibrated depth is what the scene is lifted from",
          abs(float(p["depth_map"][y1 - 3, 2]) / (3.0 * (CFG.focal_length) / (y1 - 3 - y0 - (y1 - y0) / 2.0))
              - 1.3 * p["depth_scale"]) < 1e-3)
    check("no edge filter unless asked for", "depth_edges" not in p)
    e = lift(_street_estimators(), tau=0.02)["depth_edges"]
    check("depth edges: found inside the band (a person's rim), none outside it, and the "
          "band's own border is not one",
          e.shape == (CFG.image_h, CFG.image_w) and e.dtype == bool and e[y0:y1].any()
          and not e[:y0].any() and not e[y1:].any() and not e[y0, :20].any())

    d = TMP / "real_scale"
    (d / "photos").mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(3)
    cv2.imwrite(str(d / "photos" / "crowd.png"), rng.randint(0, 255, (360, 640, 3), np.uint8))
    with _Capture(logging.INFO) as cap, pv._patched(_run_estimators=_street_estimators()):
        res = pv.real_photos(str(d / "photos"), [], None, str(d / "scenes"),
                             cfg=copy.deepcopy(CFG), size=BAND_SIZE, frames=3)
    row = res["photos"]["crowd"]
    check("real_photos: people first by default, and each photo's row says what it got",
          res["depth_ruler_m"] == pv.REAL_RULER_M == 1.7 and res["depth_edge_tau"] == 0.02
          and res["depth_fallback"] == pv.REAL_FALLBACK_FACTOR == 0.6
          and res["camera_height_m"] == 1.5 and res["calibration"] == {"ruler": 1}
          and row["depth_calibration"] == "ruler" and row["ruler_people"] == 3
          and abs(row["ground_below_camera_m"] - 3.0) < 0.15
          and res["geometry"]["depth_ruler_m"] == 1.7 and res["geometry"]["depth_edge_tau"] == 0.02
          and any("1 by ruler" in m for m in cap.msgs), str(row))
    check("with no checkpoint the reference rows are the coarse render itself (and, since "
          "14 Nov, the frozen autoencoder alone when it loads), against the photo at the zero "
          "move: every covered pixel, people, vehicles",
          set(res["reference"]) in ({"coarse"}, {"coarse"} | set(pv.REAL_REFERENCES))
          and set(res["reference"]["coarse"]) == set(pv.REAL_REF_ROWS)
          and isinstance(res["reference"]["coarse"]["zero"], float)
          and isinstance(row["reference"]["coarse"]["zero_people"], float)
          and row["reference"]["coarse"]["zero_vehicles"] is None
          and set(res["reference_pairs"]) <= {"vae_x2 - vae"} and res["proxy_carve"] is True
          and any("at the zero move, against the photo" in m for m in cap.msgs),
          str(res["reference"]))
    nothing = _street_estimators(people=False, ground=False)
    with _Capture() as cap, pv._patched(_run_estimators=nothing):
        res = pv.real_photos(str(d / "photos"), [], None, str(d / "scenes0"),
                             cfg=copy.deepcopy(CFG), size=BAND_SIZE, frames=3)
    check("a photo with nothing to measure gets the factor the measurable ones needed",
          res["calibration"] == {"global": 1}
          and abs(res["photos"]["crowd"]["depth_scale"] - 0.6) < 1e-3
          and abs(res["geometry"]["depth_global_scale"] - 1 / 0.6) < 1e-6
          and not any("crowd.png" in m for m in cap.msgs),
          str(res["photos"]["crowd"]["depth_scale"]))
    with _Capture() as cap, pv._patched(_run_estimators=nothing):
        res = pv.real_photos(str(d / "photos"), [], None, str(d / "scenes00"),
                             cfg=copy.deepcopy(CFG), size=BAND_SIZE, frames=3, depth_fallback=0)
    check("with the fallback off it is lifted at the model's own scale, and named in a warning",
          res["calibration"] == {"none": 1} and res["depth_fallback"] is None
          and res["photos"]["crowd"]["depth_scale"] == 1.0
          and any("crowd.png" in m for m in cap.msgs))

    # 4-pixel blocks: lost inside an 8x8 cell, kept once the image is twice as large
    img = np.kron(rng.randint(0, 255, (CFG.image_h // 4, CFG.image_w // 4, 3)),
                  np.ones((4, 4, 1), np.int64)).astype(np.uint8)
    b = dataclasses.replace(controlnet_bundle(), vae=_PoolVae())
    v1, v2 = pv.vae_reference(b, img, band, 1), pv.vae_reference(b, img, band, 2)
    err = lambda v: float(np.mean((v[y0:y1].astype(float) - img[y0:y1]) ** 2))
    check("vae_reference: the band through the autoencoder alone, the rows outside untouched; "
          "at twice the resolution it keeps more",
          v1.shape == img.shape and v1.dtype == np.uint8
          and np.array_equal(v1[:y0], img[:y0]) and np.array_equal(v1[y1:], img[y1:])
          and not np.array_equal(v1[y0:y1], img[y0:y1]) and err(v2) < 0.5 * err(v1)
          and pv.vae_reference(controlnet_bundle(), img, band) is None,
          f"mse {err(v1):.0f} -> {err(v2):.0f}")

    def run(vae, out):
        pat = dict(load_bundle=lambda *a, **k: dataclasses.replace(controlnet_bundle(), vae=vae),
                   sample_novel_view=_seed_stub_sampler, _run_estimators=_street_estimators())
        with _Capture(logging.INFO) as cap, pv._patched(**pat):
            r = pv.real_photos(str(d / "photos"), ["ck/a.pt", "ck/b.pt"], None, str(d / out),
                               names=["method", "controlnet"], cfg=copy.deepcopy(CFG),
                               size=BAND_SIZE, frames=3, num_inference_steps=2)
        return r, cap.msgs
    res, msgs = run(_PoolVae(), "out")
    ref, rp = res["reference"], res["reference_pairs"]
    check("real_photos: the autoencoder's ceiling beside the zero rows -- vae and vae_x2, each "
          "also on people, with the paired headroom and each model's gap to the ceiling",
          set(ref) == {"coarse", "vae", "vae_x2"} and ref["vae_x2"]["zero"] > ref["vae"]["zero"]
          and isinstance(ref["vae"]["zero_people"], float)
          and set(rp) == {"vae_x2 - vae", "method - vae", "controlnet - vae"}
          and rp["vae_x2 - vae"]["zero"]["diff"] > 0 and rp["vae_x2 - vae"]["zero"]["n_photos"] == 1
          and rp["method - vae"]["zero"]["diff"] < 0 and res["reference_failed"] is None
          and (d / "out" / "crowd" / "vae.png").exists()
          and (d / "out" / "crowd" / "vae_x2.png").exists()
          and any("the autoencoder alone" in m for m in msgs), str(ref))
    res, msgs = run(_PoolVae(fail=True), "out_fail")
    check("an autoencoder that fails costs its own rows, not the run",
          set(res["reference"]) == {"coarse"} and res["reference_pairs"] == {}
          and "out of memory" in res["reference_failed"]
          and isinstance(res["photos"]["crowd"]["scores"]["method"]["zero"], float)
          and set(res["photos"]["crowd"]["reference"]) == {"coarse"})

    # The vehicle-proxy cut on a photo: whatever the checkpoints were trained
    # with, and re-asserted after each load.
    seen = []

    def load(*a, **k):
        b = dataclasses.replace(controlnet_bundle(), vae=None)
        k_cfg = a[3] if len(a) > 3 else k.get("cfg")
        seen.append(bool(getattr(k_cfg, "proxy_carve", False)))
        k_cfg.proxy_carve = False                     # what a checkpoint trained without it restores
        return b
    pat = dict(load_bundle=load, sample_novel_view=_seed_stub_sampler,
               _run_estimators=_street_estimators())
    c = copy.deepcopy(CFG)
    with _Capture(logging.INFO) as cap, pv._patched(**pat):
        res = pv.real_photos(str(d / "photos"), ["ck/a.pt", "ck/b.pt"], None, str(d / "out_cut"),
                             names=["method", "controlnet"], cfg=c, size=BAND_SIZE, frames=3,
                             num_inference_steps=2)
    check("the photos' scenes are built with the proxy cut by default, it is put back after "
          "each checkpoint load, and the result says so",
          res["proxy_carve"] is True and c.proxy_carve is True and seen == [False, True]
          and any("vehicle proxies CUT for the photos" in m for m in cap.msgs)
          and any("vehicle proxies cut" in m for m in cap.msgs), f"{seen}")
    seen.clear()
    c = copy.deepcopy(CFG)
    with _Capture(logging.INFO) as cap, pv._patched(**pat):
        res = pv.real_photos(str(d / "photos"), ["ck/a.pt"], None, str(d / "out_whole"),
                             names=["method"], cfg=c, size=BAND_SIZE, frames=3,
                             num_inference_steps=2, proxy_carve=False)
    check("proxy_carve=False leaves the proxies whole",
          res["proxy_carve"] is False and c.proxy_carve is False
          and any("vehicle proxies whole" in m for m in cap.msgs))

    lst = d / "leave_out.txt"
    lst.write_text("# not photographs\nScreenshot 2026-11-13 091959.png\n\n  dup (1).jpg  \n")
    saved = sys.argv
    try:
        sys.argv = ["p", "real_photos", "--image_dir", "ph", "--output_dir", "o"]
        a = pv.parse_args()
        ok = (a.depth_ruler, a.depth_edge_tau, a.camera_height, a.exclude_file) == (1.7, 0.02, 1.5, None)
        ok &= a.depth_fallback == 0.6 and a.no_proxy_carve is False
        sys.argv += ["--depth_ruler", "0", "--depth_edge_tau", "0", "--exclude_file", str(lst)]
        a = pv.parse_args()
        ok &= (a.depth_ruler, a.depth_edge_tau) == (0.0, 0.0)
        ok &= pv.read_name_list(a.exclude_file) == ["Screenshot 2026-11-13 091959.png",
                                                    "dup (1).jpg"]
        ok &= pv.read_name_list(None) == []
    finally:
        sys.argv = saved
    check("CLI: --depth_ruler / --depth_edge_tau (0 = off) and --exclude_file (names with "
          "spaces, comments)", ok)


def test_selftest():
    print("\nC3: pipeline2_provenance selftest (stubbed network)")
    with _Capture():
        rc = pv.selftest(str(TMP / "selftest"))
    check("selftest passes", rc == 0)


def test_sprint2_helpers():
    """2026-11-14: the reveal summary (eval_amodal --reveal). The actor pass
    that was tested here too lost its declared reading and was deleted on
    2026-11-15; the last check makes sure no copy of it is left behind."""
    print("\nSPRINT 2 helpers: _summarise_reveal; the actor pass is gone")
    rows = [{"sample": "s1", "reveal_px": 100, "reveal_covered_px": 50, "lifted": True,
             "reveal_sse_model": 3 * 100 * 25.0, "reveal_sse_coarse": 3 * 100 * 100.0,
             "reveal_sse_before": 3 * 100 * 400.0, "reveal_lfsse_model": 3 * 100 * 25.0,
             "reveal_lfsse_coarse": 3 * 100 * 100.0, "reveal_lfsse_before": 3 * 100 * 400.0,
             "rest_mad": 1.0, "reveal_sil_model": 60},
            {"sample": "s2", "reveal_px": 100, "reveal_covered_px": 0, "lifted": False,
             "reveal_sse_model": 3 * 100 * 25.0, "reveal_sse_coarse": 3 * 100 * 100.0,
             "reveal_sse_before": 3 * 100 * 400.0, "reveal_lfsse_model": 3 * 100 * 25.0,
             "reveal_lfsse_coarse": 3 * 100 * 100.0, "reveal_lfsse_before": 3 * 100 * 400.0,
             "rest_mad": 3.0, "reveal_sil_model": 20}]
    s = pv._summarise_reveal(rows)
    want = lambda mse: round(10 * math.log10(255 ** 2 / mse), 3)
    check("_summarise_reveal: pooled PSNR per view, covered share, silhouette recall, the "
          "lifted people apart",
          s["people"] == 2 and s["psnr_model"] == want(25.0) and s["psnr_before"] == want(400.0)
          and abs(s["covered_frac"] - 0.25) < 1e-9 and abs(s["sil_recall_model"] - 0.4) < 1e-9
          and s["rest_mad"] == 2.0 and s["lifted"]["people"] == 1)
    import inspect
    import pipeline2_controlnet as pcn
    cfg = pv.Config()
    check("the actor pass is deleted (2026-11-15): no Config field, no helper, no "
          "image-to-image start in the samplers",
          not hasattr(cfg, "actor_pass_scale") and not hasattr(pv, "actor_pass")
          and not hasattr(pv, "crop_cond") and not hasattr(pcn, "img2img_start")
          and "init_image" not in inspect.signature(pcn.sample_novel_view).parameters)


if __name__ == "__main__":
    print("(stubbed, not installed here: " + ", ".join(STUBBED) + ")" if STUBBED else
          "real diffusers / accelerate / peft")
    tests = (test_contracts, test_bundle_reaches_run_sample, test_loader_warnings,
             test_sweep_axis, test_cli, test_alias_names, test_merge_synthetic,
             test_eval_all_seed, test_compare_on_merged, test_seed_aware,
             test_seed_aware_people, test_sbatch,
             test_cluster_bootstrap, test_holm, test_difference_slope, test_strata_holm,
             test_compare_keys_and_actor_cluster, test_compare_crowd_strata,
             test_compare_frontends,
             test_compare_amodal, test_position_clusters, test_band_export, test_band_eval,
             test_viewcrafter_driver,
             test_diagnose_external, test_estimated_geometry, test_precompute_geometry,
             test_real_photo, test_real_photos, test_stereo_cityscapes,
             test_stereo_pairs_external, test_ped_check, test_real_photo_scale,
             test_sbatch_geometry, test_geometry_week1, test_geometry_variants, test_amodal_oracle,
             test_amodal_oracle_free, test_amodal_suite, test_amodal_measures,
             test_sbatch_amodal_oracle, test_sprint2_helpers, test_selftest)
    for fn in tests:
        try:
            fn()
        except Exception as e:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} raised {type(e).__name__}: {e}", False)
    shutil.rmtree(TMP, ignore_errors=True)
    print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
