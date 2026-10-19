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
    on merged roots, and the sbatch's EVAL_SEED / FIGURES / SWEEP switches;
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
    """Collects the provenance module's warnings during a block."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())

    def __enter__(self):
        pv.log.addHandler(self)
        self._prop, pv.log.propagate = pv.log.propagate, False   # expected noise
        return self

    def __exit__(self, *a):
        pv.log.removeHandler(self)
        pv.log.propagate = self._prop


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
             "coarse_lpips_disocc": 1.34}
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


def _fakesol(tmp: Path, env_extra: dict):
    """Run pipeline2_provenance.sbatch against a fake Sol: module / mamba /
    conda are no-ops, and `python` is a dispatcher that logs every call,
    runs plan_compares and the JSON readers for real, and fakes the GPU
    commands' outputs. Returns (rc, log lines, stdout+stderr, project dir)."""
    proj, fbin, tdir = tmp / "proj", tmp / "bin", tmp / "tmp"
    for d in (proj, fbin, tdir):
        d.mkdir(parents=True, exist_ok=True)
    src = Path(HERE, "pipeline2_provenance.sbatch").read_text()
    job = src.replace("PROJECT_DIR=/scratch/vshonnav/deepcamera", f"PROJECT_DIR={proj}")
    assert job != src, "PROJECT_DIR line not found"
    (tmp / "job.sbatch").write_text(job)
    for f in ("pipeline2_carla_v2.py", "pipeline2_controlnet.py", "pipeline2_compositional.py",
              "pipeline2_provenance.py", "check_geometry.py", "carla_data_v4_quarantine.tsv",
              "amodal_data.py"):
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
if [ "$1" = "-" ]; then                      # the run_info heredoc
    cat > /dev/null
    printf '{"source_checkpoint": "%s", "ag": "%s", "seed": "%s"}' "$2" "${RUN_AG:-}" "${RUN_SEED:-}" > "$4"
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


def test_selftest():
    print("\nC3: pipeline2_provenance selftest (stubbed network)")
    with _Capture():
        rc = pv.selftest(str(TMP / "selftest"))
    check("selftest passes", rc == 0)


if __name__ == "__main__":
    print("(stubbed, not installed here: " + ", ".join(STUBBED) + ")" if STUBBED else
          "real diffusers / accelerate / peft")
    tests = (test_contracts, test_bundle_reaches_run_sample, test_loader_warnings,
             test_sweep_axis, test_cli, test_alias_names, test_merge_synthetic,
             test_eval_all_seed, test_compare_on_merged, test_sbatch,
             test_cluster_bootstrap, test_holm, test_difference_slope, test_strata_holm,
             test_compare_keys_and_actor_cluster, test_selftest)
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
