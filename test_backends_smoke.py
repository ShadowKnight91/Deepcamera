"""
Smoke tests for the camera-move / label plumbing of the two diffusion
backends (pipeline2_controlnet.py, pipeline2_compositional.py).

The model-independent parts -- DeltaEncoder, SceneComposer, UncertaintyHead,
build_conditioning_image, extract_actor_assets, the real-stream coarse
render, the flip augmentation -- are exercised for real on CPU. diffusers /
peft / accelerate are STUBBED when they are not installed (a laptop), so the
modules can be imported; nothing here touches Stable Diffusion itself. On
Sol, where they are installed, the real packages are used.

Usage:  python test_backends_smoke.py        exit 0 = all pass, 1 = regression
"""
import importlib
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
import pipeline2_carla_v2 as p                # noqa: E402
import pipeline2_controlnet as cn             # noqa: E402
import pipeline2_compositional as comp        # noqa: E402
from test_geometry import synthetic_street    # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


cfg = p.Config()
cfg.device = "cpu"
H, W = cfg.image_h, cfg.image_w


def test_controlnet():
    print("pipeline2_controlnet")
    enc = cn.DeltaEncoder(768)
    out = enc(torch.randn(2, p.DELTA_DIM))
    check("DeltaEncoder takes DELTA_DIM values", enc.net[0].in_features == p.DELTA_DIM
          and tuple(out.shape) == (2, 4, 768))
    seg = np.random.default_rng(0).integers(0, 8, (H, W))
    cond = cn.build_conditioning_image(np.zeros((H, W, 3), np.uint8),
                                       np.zeros((H, W), np.uint8), seg)
    check("conditioning image has CONDITIONING_CHANNELS channels",
          tuple(cond.shape) == (cn.CONDITIONING_CHANNELS, H, W))
    m = p.CameraMove(5.0, 12.0, 1.0, -0.5, 2.0, "orbit")
    d = cn._delta_degrees(m.encode(cfg))
    check("_delta_degrees reads pitch/yaw off the 7-value encoding",
          abs(d[0] - 5.0) < 1e-3 and abs(d[1] - 12.0) < 1e-3)


def test_compositional():
    print("pipeline2_compositional")
    slc = comp.SLConfig()
    composer = comp.SceneComposer(768, slc)
    check("SceneComposer.delta_mlp takes DELTA_DIM values",
          composer.delta_mlp[0].in_features == p.DELTA_DIM)
    B, A = 2, slc.max_actors
    seq = composer(torch.rand(2, cn.CONDITIONING_CHANNELS, 64, 64),
                   torch.randn(B, p.DELTA_DIM),
                   torch.rand(B, A, 3, comp.CROP_RES, comp.CROP_RES),
                   torch.zeros(B, A, dtype=torch.long), torch.zeros(B, A, comp.POSE_DIM),
                   torch.zeros(B, A, 2), torch.zeros(B, A, 1),
                   torch.zeros(B, A, dtype=torch.long), torch.tensor([2, 0]))
    check("SceneComposer forward", tuple(seq.shape) == (B, composer.seq_len, 768))
    unc = comp.UncertaintyHead()
    lv = unc(torch.rand(B, 3, 32, 32), torch.rand(B, 1, 32, 32), torch.randn(B, p.DELTA_DIM))
    check("UncertaintyHead takes a DELTA_DIM delta", tuple(lv.shape) == (B, 1, 32, 32))

    # Actor assets: the person's target-view layout must follow the move.
    rng = np.random.default_rng(4)
    img, parsed, person = synthetic_street(rng)
    rend = p.CoarseRenderer(cfg)
    args = (img, parsed["label_map"], parsed["instance_map"], parsed["depth_map"])
    a0 = comp.extract_actor_assets(*args, p.CameraMove(), cfg, rend, slc)
    ys, xs = np.where(person)
    uc = (xs.min() + xs.max() + 1) / 2 / W
    check("one actor, placed at its source box centre for a zero move",
          a0["n_actors"] == 1 and abs(a0["tgt_uv"][0, 0] - uc) < 1e-3, f"{a0['tgt_uv'][0]}")
    a_yaw = comp.extract_actor_assets(*args, p.CameraMove(yaw_right_deg=10.0), cfg, rend, slc)
    check("turning RIGHT moves the actor LEFT in the target view",
          a_yaw["tgt_uv"][0, 0] < a0["tgt_uv"][0, 0] - 0.05)
    a_down = comp.extract_actor_assets(*args, p.CameraMove(pitch_down_deg=10.0), cfg, rend, slc)
    check("tilting DOWN moves the actor UP in the target view",
          a_down["tgt_uv"][0, 1] < a0["tgt_uv"][0, 1] - 0.05)
    a_fwd = comp.extract_actor_assets(*args, p.CameraMove(tz=4.0), cfg, rend, slc)
    check("moving FORWARD brings the actor closer (1/z up)",
          a_fwd["tgt_iz"][0, 0] > a0["tgt_iz"][0, 0])

    mv = comp.syn_move((10.0, 20.0, 1.0))
    check("synthetic moves encode to DELTA_DIM", mv.encode(cfg).numel() == p.DELTA_DIM)

    # Flip augmentation with real torch tensors.
    class FakeSelf:
        slc = types.SimpleNamespace(flip_aug_p=1.0)
    d = torch.randn(3, p.DELTA_DIM)
    assets = {"crops": torch.rand(3, A, 3, 4, 4), "pose": torch.rand(3, A, comp.POSE_DIM),
              "tgt_uv": torch.rand(3, A, 2), "n_actors": torch.tensor([1, 2, 0]),
              "tgt_iz": torch.rand(3, A, 1), "rank": torch.zeros(3, A, dtype=torch.long),
              "class_id": torch.zeros(3, A, dtype=torch.long)}
    out = comp.CompositionalTrainer._flip_aug(FakeSelf(), torch.rand(3, 12, 8, 8),
                                              torch.rand(3, 3, 8, 8), d, assets,
                                              torch.rand(3, 3, 8, 8), ["a", "b", "c"])
    d1 = out[2]
    check("flip negates sin(yaw) and tx only",
          torch.allclose(d1[:, [2, 4]], -d[:, [2, 4]])
          and torch.allclose(d1[:, [0, 1, 3, 5, 6]], d[:, [0, 1, 3, 5, 6]]))


def test_flip_latent_cache():
    """Job 63750583: flip mirrored `tgt`, but the name-keyed VAE-latent cache
    kept serving the UNmirrored latent, so half of every batch trained toward
    the wrong target and 150 epochs of samples went soft.

    Uses the REAL VAELatentCache (on disk, in a temp dir) and the REAL
    _flip_aug / _check_latent_cache. Only the VAE is faked, as an 8x average
    pool: spatial, like SD's, so a mirrored image has a mirrored latent. The
    test first REPRODUCES the bug -- if it cannot, it proves nothing -- and
    then shows the fix removes it."""
    print("flip augmentation vs the VAE-latent cache (job 63750583)")
    import shutil
    import tempfile
    import torch.nn.functional as TF

    class FakeVAE:
        config = types.SimpleNamespace(scaling_factor=0.18215)

        def encode(self, x):
            lat = TF.avg_pool2d(x.float(), 8)
            lat = torch.cat([lat, lat[:, :1] - lat[:, 2:3]], 1)       # 4 channels
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(
                mean=lat, std=torch.full_like(lat, 1e-4)))

    tmp = tempfile.mkdtemp(prefix="latcache_")
    try:
        cache = cn.VAELatentCache(tmp, coarse_cache_version=5,
                                  pretrained_model="fake/model", use_cache=True)
        vae = FakeVAE()
        B, S = 4, 64
        A = comp.SLConfig().max_actors
        g = torch.Generator().manual_seed(0)
        # Left-to-right ramp plus texture: an image and its mirror differ, as
        # every real street photo does.
        ramp = torch.linspace(-1, 1, S).view(1, 1, 1, S).expand(B, 3, S, S)
        tgt = (0.7 * ramp + 0.6 * torch.rand(B, 3, S, S, generator=g) - 0.3).clamp(-1, 1)
        names = [f"Town01_{i:06d}" for i in range(B)]
        cache.encode(vae, tgt, names, "tgt")       # warm, as every earlier run left it

        slc = comp.SLConfig()
        slc.flip_aug_p = 1.0
        fake = types.SimpleNamespace(slc=slc, vae=vae, vae_latent_cache=cache,
                                     device=torch.device("cpu"),
                                     weight_dtype=torch.float32)
        d = torch.zeros(B, p.DELTA_DIM)
        d[:, 1] = 1.0
        d[:, 3] = 1.0
        assets = {"crops": torch.rand(B, A, 3, 4, 4),
                  "pose": torch.rand(B, A, comp.POSE_DIM),
                  "tgt_uv": torch.rand(B, A, 2), "n_actors": torch.tensor([1, 2, 0, 3]),
                  "tgt_iz": torch.rand(B, A, 1), "rank": torch.zeros(B, A, dtype=torch.long),
                  "class_id": torch.zeros(B, A, dtype=torch.long)}
        out = comp.CompositionalTrainer._flip_aug(
            fake, torch.rand(B, 12, S, S), tgt, d, assets, torch.rand(B, 3, S, S), names)
        t_flip, names_flip = out[1], out[5]
        check("_flip_aug returns names as its 6th value", len(out) == 6)
        check("every mirrored row is re-keyed",
              all(n == o + comp.FLIP_KEY_SUFFIX for n, o in zip(names_flip, names)))
        check("the caller's list is not mutated", names[0] == "Town01_000000")

        scale = vae.config.scaling_factor
        truth_flip = vae.encode(t_flip).latent_dist.mean
        truth_orig = vae.encode(tgt).latent_dist.mean

        # 1. REPRODUCE: mirrored images served under their ORIGINAL names --
        #    exactly what the 401-550 run did.
        stale = cache.encode(vae, t_flip, names, "tgt") / scale
        check("[repro] old keys serve the UNmirrored latent (the bug, measured)",
              torch.allclose(stale, truth_orig, atol=1e-2)
              and not torch.allclose(stale, truth_flip, atol=1e-2))
        try:
            comp.CompositionalTrainer._check_latent_cache(fake, t_flip, names)
            caught = False
        except RuntimeError:
            caught = True
        check("[guard] _check_latent_cache raises on the 63750583 state", caught)

        # 2. THE FIX: re-keyed names miss once, encode the mirrored image
        #    actually given, and serve that from then on.
        served = cache.encode(vae, t_flip, names_flip, "tgt") / scale
        check("[fix] re-keyed rows serve the MIRRORED latent",
              torch.allclose(served, truth_flip, atol=1e-2))
        corr = comp.CompositionalTrainer._check_latent_cache(fake, t_flip, names_flip)
        check("[fix] guard passes, correlation ~1", corr > 0.99, f"{corr:.4f}")
        again = cache.encode(vae, t_flip, names_flip, "tgt") / scale
        check("[fix] second read comes from disk and still matches",
              torch.allclose(again, truth_flip, atol=1e-2))
        orig_again = cache.encode(vae, tgt, names, "tgt") / scale
        check("[fix] the unmirrored entries are untouched",
              torch.allclose(orig_again, truth_orig, atol=1e-2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_blur_aware_selection():
    """sampled_vggp preferred the blurrier model in job 63750583. The
    sharpness ratio has to separate sharp from blurred, and the selection
    score has to stop rewarding blur without touching sharp models."""
    print("blur-aware best.pt selection")
    import torch.nn.functional as TF
    g = torch.Generator().manual_seed(1)
    img = torch.rand(2, 3, 64, 64, generator=g) * 2 - 1
    blurred = TF.avg_pool2d(img, 5, stride=1, padding=2)
    r_same = comp.sharpness_ratio(img, img)
    r_blur = comp.sharpness_ratio(blurred, img)
    check("identical image -> ratio 1.0", torch.allclose(r_same, torch.ones(2)))
    check("blurred image -> ratio well below 1", bool((r_blur < 0.3).all()),
          ", ".join(f"{float(x):.3f}" for x in r_blur))
    check("noise cannot exceed the 2.0 clip",
          float(comp.sharpness_ratio(img * 10, img).max()) <= 2.0)
    s = comp.selection_score
    check("sharp model (ratio >= floor): score == vggp", s(2.5, 0.95, 0.8) == 2.5)
    check("blurred model is penalised", s(2.5, 0.4, 0.8) == 5.0)
    # The 63750583 ordering, with plausible ratios: a sharp 3.34 must now beat
    # a blurry 2.55 once the blur is bad enough.
    check("sharp-but-worse-vggp beats blurry-but-better-vggp",
          s(3.34, 0.95, 0.8) < s(2.55, 0.25, 0.8))
    check("missing sharpness (old history) falls back to vggp", s(2.5, None, 0.8) == 2.5)


def test_sampled_eval_large():
    """The fixed sampled-eval subset must contain the LARGEST-turn val samples
    (not just the first N, which are small moves), and report them apart."""
    print("sampled eval: fixed subset includes the largest turns")
    import json as _json
    import shutil
    import tempfile
    from test_geometry import write_sample, ray_pattern

    rng = np.random.default_rng(4)
    root = tempfile.mkdtemp(prefix="evalset_")
    try:
        intr = {"fx": cfg.focal_length, "fy": cfg.focal_length,
                "cx": cfg.cx, "cy": cfg.cy}
        depth = np.full((H, W), 12.0, np.float32)
        yaws = [3.0, -5.0, 8.0, 2.0, 55.0, -58.0, 12.0, 47.0, -9.0, 60.0]
        for k, y in enumerate(yaws):
            mv = p.CameraMove(5.0, y, 0.0, -1.0, 0.0, "inplace")
            cam = {"format": 2, "move": mv.as_dict(),
                   "sensor_fov": {"rgb": 70.0, "depth": 70.0, "seg": 70.0,
                                  "instance": 70.0}, "intrinsics": intr}
            write_sample(os.path.join(root, f"Town02_{k:06d}"), cam,
                         ray_pattern(70.0), depth, rng)
        val = p.CARLADataset(root, cfg, split="val")

        slc = comp.SLConfig()
        slc.sampled_eval_images = 6
        slc.sampled_eval_large_frac = 0.5

        class FakeSelf:
            pass
        me = FakeSelf()
        me.slc, me.cfg = slc, types.SimpleNamespace(batch_size=2)
        me.val_loader = types.SimpleNamespace(dataset=val)
        seen = []

        def build(batch):
            seen.extend(batch["sample_name"])
            b = batch["tgt_rgb"].shape[0]
            return (torch.zeros(b, 12, 8, 8), batch["tgt_rgb"], batch["delta"],
                    {}, batch["sample_name"])
        me._build_carla_batch = build
        sets = comp.CompositionalTrainer._build_sampled_eval_set(me)
        groups = {}
        for _c, _t, dv, _a, g in sets:
            groups.setdefault(g, []).extend(
                abs(p.CameraMove.decode(v, cfg).yaw_right_deg) for v in dv)
        check("3 fixed (first-N) + 3 largest-turn samples",
              len(groups.get("std", [])) == 3 and len(groups.get("large", [])) == 3,
              str({k: len(v) for k, v in groups.items()}))
        check("the fixed part is still the first N (comparable with old runs)",
              seen[:3] == ["Town02_000000", "Town02_000001", "Town02_000002"])
        check("the large part is the three biggest turns",
              sorted(round(y) for y in groups.get("large", [])) == [55, 58, 60])

        # Per-group aggregation through the real _sampled_eval.
        class Mod:
            def eval(self):
                return self
        me.controlnet = me.composer = me.unc_head = me.unet = Mod()
        me.device = torch.device("cpu")
        me._sampled_eval_batch = sets
        me.slc.sampled_eval_steps, me.slc.sample_guidance = 2, 1.0

        def fake_sample(cond, delta_v, assets, steps, generator, guidance_scale):
            # exact output for small turns, a blurred one for large turns
            import torch.nn.functional as TF
            big = torch.tensor([abs(p.CameraMove.decode(v, cfg).yaw_right_deg) > 30
                                for v in delta_v])
            tg = me._cur_tgt
            out = torch.where(big.view(-1, 1, 1, 1),
                              TF.avg_pool2d(tg, 9, stride=1, padding=4), tg)
            return out, None
        me.percep = lambda a, b: (a - b).abs().mean()
        orig = [t for _c, t, _d, _a, _g in sets]
        it = iter(orig)

        def sample(*a, **k):
            me._cur_tgt = next(it).float()
            return fake_sample(*a, **k)
        me.sample = sample
        res = comp.CompositionalTrainer._sampled_eval(me)
        check("per-group keys reported",
              all(k in res for k in ("sampled_vggp_std", "sampled_vggp_large",
                                     "sampled_sharp_std", "sampled_sharp_large")))
        check("small turns exact, large turns blurred -> the split shows it",
              res["sampled_sharp_std"] > 0.99 and res["sampled_sharp_large"] < 0.5
              and res["sampled_vggp_large"] > res["sampled_vggp_std"],
              f"sharp std {res['sampled_sharp_std']:.3f} large {res['sampled_sharp_large']:.3f}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_controlnet_train_range():
    """ControlNetTrainer.train()'s epoch range, run for real (the method is
    called with a stub self; the loop body is cut short on entry). Pins the
    silent no-op that Sol's ControlNet pre-flight had on every resume."""
    print("ControlNet train(): the pre-flight actually runs")

    class Entered(Exception):
        def __init__(self, epoch):
            self.epoch = epoch

    class Fake:
        MIN_SANE_LR = 1e-7

        def __init__(self, num_epochs, smoke):
            self.cfg = types.SimpleNamespace(num_epochs=num_epochs, validate_every=5,
                                             save_every=4)
            self.smoke_steps = smoke
            self.output_dir = "unused"

        def _set_lr_for_epoch(self, epoch):
            return [1e-4]

        def _hole_weight_for_epoch(self, epoch):
            return 0.3

        def train_epoch(self, epoch):
            raise Entered(epoch)

    def run(start, num_epochs, smoke):
        try:
            cn.ControlNetTrainer.train(Fake(num_epochs, smoke), start_epoch=start)
            return "RETURNED WITHOUT RUNNING"
        except Entered as e:
            return f"ran-{e.epoch}"
        except SystemExit:
            return "SystemExit"

    check("Sol's exact pre-flight (resume 901, --num_epochs 1, smoke) runs epoch 901",
          run(901, 1, 3) == "ran-901", run(901, 1, 3))
    check("the same range without smoke exits NON-ZERO", run(901, 1, None) == "SystemExit")
    check("normal resume 901 -> 1400 runs", run(901, 1400, None) == "ran-901")
    check("fresh run 1 -> 300 runs", run(1, 300, None) == "ran-1")


def test_controlnet_matched_baseline():
    """The ControlNet baseline is trained and selected like the compositional
    method (2026-09-28): the same flip augmentation (with the latent cache
    re-keyed), the same latent-cache guard, and best.pt chosen by the SAME
    rule on the SAME fixed val images."""
    print("ControlNet baseline matched to the compositional run")
    import shutil
    import tempfile
    from pathlib import Path
    import torch.nn.functional as TF
    from test_geometry import write_sample, ray_pattern

    # 1. One definition of everything the two selections share.
    slc = comp.SLConfig()
    check("both backends share the flip key and the selection code",
          comp.FLIP_KEY_SUFFIX is cn.FLIP_KEY_SUFFIX
          and comp.sharpness_ratio is cn.sharpness_ratio
          and comp.selection_score is cn.selection_score and comp.psnr is cn.psnr)
    check("the matched-rule constants equal the compositional defaults",
          (cn.SAMPLED_EVAL_IMAGES, cn.SAMPLED_EVAL_LARGE_FRAC, cn.SAMPLED_EVAL_STEPS,
           cn.BEST_SHARPNESS_FLOOR, cn.LATENT_CACHE_MIN_CORR)
          == (slc.sampled_eval_images, slc.sampled_eval_large_frac,
              slc.sampled_eval_steps, slc.best_sharpness_floor, slc.latent_cache_min_corr))

    # 2. The mirror is exact: a flipped row's camera encoding is the encoding
    #    of the mirrored move (yaw and sideways translation negated).
    moves = [p.CameraMove(12.0, 35.0, 2.5, -1.0, 0.8, "orbit"),
             p.CameraMove(-4.0, -50.0, -1.5, 0.5, -0.3, "orbit"),
             p.CameraMove(8.0, 10.0, 0.0, -2.0, 0.0, "inplace")]
    delta = torch.stack([m.encode(cfg) for m in moves])
    g = torch.Generator().manual_seed(3)
    cond = torch.rand(3, 12, 16, 16, generator=g)
    tgt = torch.rand(3, 3, 16, 16, generator=g) * 2 - 1
    names = ["Town01_000000", "Town01_000001", "Town01_000002"]
    snap = (cond.clone(), tgt.clone(), delta.clone())
    idx = torch.tensor([0, 2])
    c2, t2, d2, n2 = cn.hflip_conditioning_rows(cond, tgt, delta, names, idx)
    mirrored = torch.stack([p.CameraMove(m.pitch_down_deg, -m.yaw_right_deg, -m.tx,
                                         m.ty, m.tz, m.move_type).encode(cfg) for m in moves])
    check("a flipped row encodes the mirrored move exactly",
          torch.allclose(d2[idx], mirrored[idx], atol=1e-6))
    check("unflipped rows untouched; flipped rows mirrored",
          torch.equal(d2[1], delta[1]) and torch.equal(c2[1], cond[1])
          and torch.equal(c2[0], cond[0].flip(-1)) and torch.equal(t2[2], tgt[2].flip(-1)))
    check("only flipped rows are re-keyed; the inputs are not mutated",
          n2 == [names[0] + cn.FLIP_KEY_SUFFIX, names[1], names[2] + cn.FLIP_KEY_SUFFIX]
          and names[0] == "Town01_000000"
          and all(torch.equal(a, b) for a, b in zip(snap, (cond, tgt, delta))))
    c3, t3, d3, _ = cn.hflip_conditioning_rows(c2, t2, d2, n2, idx)
    check("flipping twice is the identity",
          torch.equal(c3, cond) and torch.equal(t3, tgt) and torch.allclose(d3, delta))

    # 3. The guard, on BOTH cached latents (tgt and the coarse render), with
    #    the real VAELatentCache and an 8x-pool fake VAE.
    class FakeVAE:
        config = types.SimpleNamespace(scaling_factor=0.18215)

        def encode(self, x):
            lat = TF.avg_pool2d(x.float(), 8)
            lat = torch.cat([lat, lat[:, :1] - lat[:, 2:3]], 1)
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(
                mean=lat, std=torch.full_like(lat, 1e-4)))

    tmp = tempfile.mkdtemp(prefix="cnlat_")
    try:
        cache = cn.VAELatentCache(tmp, coarse_cache_version=6,
                                  pretrained_model="fake/model", use_cache=True)
        vae = FakeVAE()
        B, S = 4, 64
        ramp = torch.linspace(0, 1, S).view(1, 1, 1, S).expand(B, 12, S, S)
        cond = (0.6 * ramp + 0.4 * torch.rand(B, 12, S, S, generator=g)).clamp(0, 1)
        tgt = cond[:, :3] * 2 - 1
        names = [f"Town02_{i:06d}" for i in range(B)]
        fake = types.SimpleNamespace(vae=vae, vae_latent_cache=cache,
                                     device=torch.device("cpu"), weight_dtype=torch.float32)
        check_cache = cn.ControlNetTrainer._check_latent_cache
        check("guard passes on consistent latents", check_cache(fake, cond, tgt, names) > 0.99)
        cf, tf_, _, nf = cn.hflip_conditioning_rows(cond, tgt, torch.zeros(B, 7), names,
                                                    torch.arange(B))
        try:
            check_cache(fake, cf, tf_, names)          # mirrored, OLD keys: the bug
            caught = False
        except RuntimeError:
            caught = True
        check("[repro] mirrored rows under their old keys -> the guard stops training", caught)
        check("[fix] re-keyed mirrored rows pass the guard",
              check_cache(fake, cf, tf_, nf) > 0.99)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 4. Both backends pick the SAME fixed val images, then ControlNet's
    #    _sampled_eval reports the compositional keys.
    rng = np.random.default_rng(5)
    root = tempfile.mkdtemp(prefix="cnset_")
    try:
        intr = {"fx": cfg.focal_length, "fy": cfg.focal_length, "cx": cfg.cx, "cy": cfg.cy}
        depth = np.full((H, W), 12.0, np.float32)
        for k, y in enumerate([3.0, -5.0, 8.0, 2.0, 55.0, -58.0, 12.0, 47.0, -9.0, 60.0]):
            mv = p.CameraMove(5.0, y, 0.0, -1.0, 0.0, "inplace")
            cam = {"format": 2, "move": mv.as_dict(),
                   "sensor_fov": {"rgb": 70.0, "depth": 70.0, "seg": 70.0, "instance": 70.0},
                   "intrinsics": intr}
            write_sample(os.path.join(root, f"Town02_{k:06d}"), cam,
                         ray_pattern(70.0), depth, rng)
        val = p.CARLADataset(root, cfg, split="val")
        picked = {}

        def fake_backend(tag, n_out):
            me = types.SimpleNamespace(cfg=types.SimpleNamespace(batch_size=2),
                                       val_loader=types.SimpleNamespace(dataset=val))
            picked[tag] = []

            def build(batch):
                picked[tag].extend(batch["sample_name"])
                b = batch["tgt_rgb"].shape[0]
                out = (torch.zeros(b, 12, 8, 8), batch["tgt_rgb"], batch["delta"])
                return out + (({}, batch["sample_name"]) if n_out == 5 else (batch["sample_name"],))
            return me, build

        cs = comp.SLConfig()
        cs.sampled_eval_images, cs.sampled_eval_large_frac = 6, 0.5
        me_c, build_c = fake_backend("comp", 5)
        me_c.slc, me_c._build_carla_batch = cs, build_c
        comp.CompositionalTrainer._build_sampled_eval_set(me_c)
        me_n, build_n = fake_backend("cn", 4)
        me_n._build_batch = build_n
        sets = cn.ControlNetTrainer._build_sampled_eval_set(me_n, 6)
        check("ControlNet scores the same val images as compositional, in the same groups",
              picked["cn"] == picked["comp"] and len(picked["cn"]) == 6
              and [g_ for *_x, g_ in sets] == ["std", "std", "large", "large"],
              f"{picked['cn']} vs {picked['comp']}")

        def generate(cond_, delta_, num_inference_steps, generator):
            # exact for small turns, blurred for large ones, as uint8 (n,H,W,3)
            big = torch.tensor([abs(p.CameraMove.decode(v, cfg).yaw_right_deg) > 30
                                for v in delta_])
            t = me_n._cur
            out = torch.where(big.view(-1, 1, 1, 1),
                              TF.avg_pool2d(t, 9, stride=1, padding=4), t)
            return ((out.permute(0, 2, 3, 1) + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        tgts = iter([t for _c, t, _d, _g in sets])

        def gen_wrap(*a, **k):
            me_n._cur = next(tgts).float()
            return generate(*a, **k)
        me_n.generate = gen_wrap
        me_n._sampled_eval_batches, me_n.sharpness_floor = sets, 0.8
        me_n.percep, me_n.device = (lambda a, b: (a - b).abs().mean()), torch.device("cpu")
        res = cn.ControlNetTrainer._sampled_eval(me_n)
        check("same metric keys as the compositional history",
              all(k in res for k in ("sampled_vggp", "sampled_sharp", "sampled_psnr",
                                     "sampled_vggp_std", "sampled_vggp_large",
                                     "sampled_sharp_std", "sampled_sharp_large")))
        check("large turns blurred -> their sharpness drops, the split shows it",
              res["sampled_sharp_std"] > 0.99 and res["sampled_sharp_large"] < 0.5,
              f"std {res['sampled_sharp_std']:.3f} large {res['sampled_sharp_large']:.3f}")
        check("selection score = the compositional formula",
              abs(res["sampled_selection"] - cn.selection_score(
                  res["sampled_vggp"], res["sampled_sharp"], 0.8)) < 1e-12)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    # 5. train() with --best_metric vggp_sharp: best.pt follows the rule
    #    (the sharp epoch beats the blurry one with the better vggp), and the
    #    patience counter runs on it.
    script = {5: (3.0, 0.90), 10: (2.5, 0.40), 15: (2.8, 0.85), 20: (2.9, 0.90),
              25: (2.95, 0.9), 30: (2.9, 0.9)}
    saved, tmp = [], tempfile.mkdtemp(prefix="cnbest_")
    try:
        class Fake:
            MIN_SANE_LR = 1e-7
            _selection_score = cn.ControlNetTrainer._selection_score
            maybe_save_best = cn.ControlNetTrainer.maybe_save_best

            def __init__(self):
                self.cfg = types.SimpleNamespace(num_epochs=40, validate_every=5, save_every=5)
                self.smoke_steps, self.output_dir = None, Path(tmp)
                self.best_metric, self.sharpness_floor = "vggp_sharp", 0.8
                self._best_psnr, self._scored_since_gain = float("-inf"), 0
                self.psnr_patience, self.history = 3, []

            def _set_lr_for_epoch(self, epoch):
                return [1e-4]

            def _hole_weight_for_epoch(self, epoch):
                return 0.3

            def train_epoch(self, epoch):
                return {"train_total_loss": 0.1, "train_noise_mse": 0.1, "train_recon_mse": 0.1}

            def validate(self):
                return {}

            def save_sample_images(self, epoch, n_samples=None):
                return {"sample_psnr": 20.0}

            def _sampled_eval(self, n):
                v, s_ = script[self._epoch_now]
                return {"sampled_vggp": v, "sampled_sharp": s_}

            def _checkpoint_dict(self, epoch, metrics, include_optimizer=True):
                return {"epoch": epoch}

            def _atomic_torch_save(self, d, path):
                saved.append(d["epoch"])

            def save_checkpoint(self, epoch, metrics):
                pass

        f = Fake()
        orig_train_epoch = f.train_epoch

        def te(epoch):
            f._epoch_now = epoch
            return orig_train_epoch(epoch)
        f.train_epoch = te
        cn.ControlNetTrainer.train(f, start_epoch=1)
        check("best.pt: epoch 5, then the SHARP epoch 15 -- never the blurry epoch 10",
              saved == [5, 15], str(saved))
        check("patience counts on the selection score (stops 3 scored epochs after 15)",
              f.history[-1]["epoch"] == 30, str(f.history[-1]["epoch"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_matched_ablations():
    """Week 4: each matched ablation removes exactly ONE piece of the method's
    conditioning, is restored from a checkpoint for evaluation, and cannot be
    switched on a resume. Plus the best.pt rule fix (job 64114659)."""
    print("matched ablations + best.pt rule")
    from pathlib import Path
    torch.manual_seed(0)
    B, A = 2, comp.SLConfig().max_actors

    def inputs(uv_shift=0.0, rank_shift=0, crop_seed=0):
        g = torch.Generator().manual_seed(crop_seed)
        return (torch.rand(B, cn.CONDITIONING_CHANNELS, 64, 64, generator=torch.Generator().manual_seed(1)),
                torch.randn(B, p.DELTA_DIM, generator=torch.Generator().manual_seed(2)),
                torch.rand(B, A, 3, comp.CROP_RES, comp.CROP_RES, generator=g),
                torch.zeros(B, A, dtype=torch.long), torch.zeros(B, A, comp.POSE_DIM),
                torch.full((B, A, 2), 0.3 + uv_shift), torch.full((B, A, 1), 0.2),
                (torch.arange(A).repeat(B, 1) + rank_shift) % A, torch.tensor([3, 2]))

    def composer(**abl):
        slc = comp.SLConfig(**abl)
        torch.manual_seed(0)
        m = comp.SceneComposer(64, slc).eval()
        return m, slc

    with torch.no_grad():
        full, _ = composer()
        base = full(*inputs())
        check("baseline: layout, depth order and crops all change the output",
              not torch.allclose(full(*inputs(uv_shift=0.4)), base, atol=1e-5)
              and not torch.allclose(full(*inputs(rank_shift=1)), base, atol=1e-5)
              and not torch.allclose(full(*inputs(crop_seed=7)), base, atol=1e-5))
        m, _ = composer(abl_no_layout=True)
        b = m(*inputs())
        check("no_layout: moving the actors' target positions changes nothing",
              torch.allclose(m(*inputs(uv_shift=0.4)), b, atol=1e-6)
              and not torch.allclose(m(*inputs(rank_shift=1)), b, atol=1e-5))
        m, _ = composer(abl_no_depth_rank=True)
        b = m(*inputs())
        check("no_depth_rank: reordering the actors front-to-back changes nothing",
              torch.allclose(m(*inputs(rank_shift=1)), b, atol=1e-6)
              and not torch.allclose(m(*inputs(uv_shift=0.4)), b, atol=1e-5))
        m, slc = composer(abl_no_actor_tokens=True)
        b = m(*inputs())
        n_fixed = slc.n_tok_bg + slc.n_tok_delta
        check("no_actor_tokens: actors (crops, layout, order) change nothing; their rows are zero",
              torch.allclose(m(*inputs(crop_seed=7, uv_shift=0.4, rank_shift=1)), b, atol=1e-6)
              and float(b[:, n_fixed:].abs().max()) == 0.0)

    # source_labels: the conditioning carries the SOURCE labels, everywhere.
    H_, W_ = 16, 16
    coarse = np.random.default_rng(0).integers(0, 255, (H_, W_, 3)).astype(np.uint8)
    hole = np.zeros((H_, W_), np.uint8)
    seg_t, seg_s = np.full((H_, W_), 3), np.full((H_, W_), 5)
    plain, abl = comp.SLConfig(), comp.SLConfig(abl_source_labels=True)
    c_t = comp.conditioning_image(plain, coarse, hole, seg_t, seg_s)
    c_s = comp.conditioning_image(abl, coarse, hole, seg_t, seg_s)
    check("source_labels: label channels come from the source view, the rest unchanged",
          torch.equal(c_t, cn.build_conditioning_image(coarse, hole, seg_t))
          and torch.equal(c_s, cn.build_conditioning_image(coarse, hole, seg_s)))
    check("with_source_labels() on a target-label tensor == building it with source labels",
          torch.equal(comp.with_source_labels(c_t[None], seg_s)[0], c_s))

    # Bookkeeping: one at a time; restored from the checkpoint's slc; resume guard.
    check("ablation_of names the one switch, 'none' when off",
          comp.ablation_of(plain) == "none" and comp.ablation_of(abl) == "source_labels")
    try:
        comp.ablation_of(comp.SLConfig(abl_no_layout=True, abl_no_depth_rank=True))
        two = False
    except ValueError:
        two = True
    check("two ablations at once are refused (a matched ablation removes ONE piece)", two)
    ck_slc = comp.SLConfig(abl_no_actor_tokens=True).__dict__
    restored = comp.SLConfig(**{k: v for k, v in ck_slc.items()
                                if k in comp.SLConfig.__dataclass_fields__})
    check("a checkpoint's slc restores its ablation for evaluation",
          comp.ablation_of(restored) == "no_actor_tokens")
    import tempfile
    tmp = tempfile.mkdtemp(prefix="ablck_")
    try:
        ckp = os.path.join(tmp, "ck.pt")
        torch.save({"slc": ck_slc}, ckp)
        me = types.SimpleNamespace(device="cpu", slc=comp.SLConfig())
        try:
            comp.CompositionalTrainer.load_checkpoint(me, ckp)
            refused = False
        except SystemExit as e:
            refused = "no_actor_tokens" in str(e)
        check("resuming an ablation checkpoint under another setting is refused", refused)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    # best.pt: only the shared sampled rule writes it (job 64114659).
    saved, opts = [], []
    me = types.SimpleNamespace(slc=comp.SLConfig(), _best_val=float("inf"),
                               output_dir=Path("."),
                               _ckpt=lambda e, m, optimizer=True: {"epoch": e, "opt": optimizer},
                               _atomic_save=lambda d, path: (saved.append(d["epoch"]),
                                                             opts.append(d["opt"])))
    save = comp.CompositionalTrainer.maybe_save_best
    save(me, 5, {"sampled_vggp": 1.9, "sampled_sharp": 0.9, "val_anchor": 0.06})
    save(me, 6, {"val_anchor": 0.04})                      # better val_anchor, no sample
    save(me, 10, {"sampled_vggp": 1.8, "sampled_sharp": 0.3, "val_anchor": 0.05})  # blurry
    save(me, 15, {"sampled_vggp": 1.85, "sampled_sharp": 0.95})
    check("best.pt is written only by the sampled rule, never by val_anchor",
          saved == [5, 15], str(saved))
    check("best.pt is saved WITHOUT the optimizer state (weights only)",
          opts == [False, False], str(opts))


def test_method_recipe_and_fresh_run_guard():
    """The no-pixel-loss recipe is the default (64325460 vs 64114659), and a
    fresh run refuses a directory that already holds another run's
    checkpoints: _prune keeps the 3 highest-numbered, so the new run's own
    checkpoints would be the ones deleted."""
    print("method recipe + fresh-run guard")
    import shutil
    import tempfile
    from pathlib import Path
    s = comp.SLConfig()
    check("the terms outside the recipe are gone from SLConfig (2026-11-14 cleanup)",
          not any(hasattr(s, k) for k in ("w_pixel", "w_percep", "w_identity", "w_inverse",
                                          "w_compose", "w_adv", "real_frac", "amodal_on")))

    class Built(Exception):
        pass

    class FakeTrainer:
        def __init__(self, *a, **k):
            raise Built()

    def run(out_dir, *extra):
        argv, trainer = sys.argv, comp.CompositionalTrainer
        sys.argv = ["pipeline2_compositional.py", "train", "--data_dir", out_dir,
                    "--output_dir", out_dir, *extra]
        comp.CompositionalTrainer = FakeTrainer
        try:
            comp.main()
            return "returned"
        except Built:
            return "built"
        except SystemExit as e:
            return f"refused: {e}"
        finally:
            sys.argv, comp.CompositionalTrainer = argv, trainer

    tmp = tempfile.mkdtemp(prefix="freshrun_")
    try:
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        old = os.path.join(tmp, "old_run")
        os.makedirs(old)
        for n in ("checkpoint_epoch0090.pt", "checkpoint_epoch0100.pt", "best.pt"):
            Path(old, n).write_bytes(b"x")
        check("stale_run_files lists another run's checkpoints",
              comp.stale_run_files(old) == ["best.pt", "checkpoint_epoch0090.pt",
                                            "checkpoint_epoch0100.pt"],
              str(comp.stale_run_files(old)))
        check("...and nothing for an empty or missing directory",
              comp.stale_run_files(empty) == []
              and comp.stale_run_files(os.path.join(tmp, "nope")) == [])
        r = run(old)
        check("a fresh run into an old run's directory is refused before any model load",
              r.startswith("refused") and "checkpoint_epoch0100.pt" in r, r[:120])
        check("a fresh run into an empty directory goes ahead", run(empty) == "built")
        check("a pre-flight (smoke, writes no checkpoint) is not blocked",
              run(old, "--smoke_steps", "3") == "built")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_backbone_switches():
    """The 2026-10-07 backbone runs: --unfreeze_up_blocks (the ControlNet
    baseline's capacity) and the consistency terms switched off. Checks the
    options reach SLConfig, the up_blocks weights round-trip through a
    checkpoint (and a mismatched resume is refused), consistency terms are
    skipped -- not computed and zeroed -- at weight 0, and the probe's region
    split."""
    print("backbone switches: unfrozen up_blocks, consistency off, probe regions")
    import tempfile
    import torch.nn as nn
    from pathlib import Path

    # 1. CLI -> SLConfig (main() with a trainer that only records its slc)
    seen = {}

    class Built(Exception):
        pass

    class FakeTrainer:
        def __init__(self, cfg, slc, *a, **k):
            seen["slc"] = slc
            raise Built()

    tmp = tempfile.mkdtemp(prefix="backbone_")
    argv, trainer = sys.argv, comp.CompositionalTrainer
    try:
        sys.argv = ["pipeline2_compositional.py", "train", "--data_dir", tmp,
                    "--output_dir", os.path.join(tmp, "out"), "--unet_lora_rank", "128",
                    "--unfreeze_up_blocks"]
        comp.CompositionalTrainer = FakeTrainer
        try:
            comp.main()
        except Built:
            pass
    finally:
        sys.argv, comp.CompositionalTrainer = argv, trainer
    s = seen.get("slc")
    check("--unfreeze_up_blocks / --unet_lora_rank reach SLConfig",
          s is not None and s.unet_unfreeze_up_blocks and s.unet_lora_rank == 128,
          "" if s is None else f"{s.unet_unfreeze_up_blocks} {s.unet_lora_rank}")
    d = comp.SLConfig()
    check("defaults unchanged: up_blocks frozen, LoRA rank 16",
          not d.unet_unfreeze_up_blocks and d.unet_lora_rank == 16)

    # 2. up_blocks weights through a checkpoint, with the real unfreeze function
    class ToyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_blocks = nn.ModuleList([nn.Linear(3, 3)])
            self.up_blocks = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])
    a, b_ = ToyUNet(), ToyUNet()
    for m in (a, b_):
        for prm in m.parameters():
            prm.requires_grad_(False)
    names = cn.unfreeze_unet_up_blocks(a)
    cn.unfreeze_unet_up_blocks(b_)
    sd = a.state_dict()
    ck = {"unet_unfrozen": {n: sd[n] for n in names}}
    comp._load_unfrozen(b_, ck, "toy.pt")
    check("unfrozen up_blocks restored exactly; down_blocks untouched",
          all(torch.equal(a.state_dict()[n], b_.state_dict()[n]) for n in names)
          and not torch.equal(a.down_blocks[0].weight, b_.down_blocks[0].weight)
          and names == ["up_blocks.0.weight", "up_blocks.0.bias",
                        "up_blocks.1.weight", "up_blocks.1.bias"], str(names))
    try:
        comp._load_unfrozen(b_, {}, "toy.pt")
        refused = False
    except SystemExit:
        refused = True
    check("a checkpoint that should hold up_blocks but does not is refused", refused)
    nat = [prm for prm in a.parameters() if prm.requires_grad]
    check("trainable UNet tensors in natural order = the order _apply_ema_shadow rebuilds",
          [id(x) for x in nat] == [id(prm) for n, prm in a.named_parameters() if n in names])

    ckp = os.path.join(tmp, "unfrozen_ck.pt")
    torch.save({"slc": comp.SLConfig(unet_unfreeze_up_blocks=True).__dict__}, ckp)
    me = types.SimpleNamespace(device="cpu", slc=comp.SLConfig())
    try:
        comp.CompositionalTrainer.load_checkpoint(me, ckp)
        msg = ""
    except SystemExit as e:
        msg = str(e)
    check("resuming an unfrozen-up_blocks checkpoint without the option is refused",
          "--unfreeze_up_blocks" in msg, msg[:100])

    # 3. _ckpt stores just the unfrozen subset (peft swapped out: toy module)
    peft_fn = comp.get_peft_model_state_dict
    comp.get_peft_model_state_dict = lambda m: {}
    try:
        st = types.SimpleNamespace(state_dict=lambda: {})
        me = types.SimpleNamespace(
            history=[], _best_val=1.0, pretrained_model="x", cfg=types.SimpleNamespace(),
            slc=comp.SLConfig(), controlnet=st, composer=st, unc_head=st, unet=a,
            opt=st, lr_sched=st, ema=st, unet_unfrozen_names=names, _unwrap=lambda m: m)
        d_ck = comp.CompositionalTrainer._ckpt(me, 3, {})
    finally:
        comp.get_peft_model_state_dict = peft_fn
    check("checkpoint holds the unfrozen up_blocks and nothing else of the UNet",
          sorted(d_ck.get("unet_unfrozen", {})) == sorted(names), str(sorted(d_ck)))

    # 4. train_epoch: consistency terms skipped at weight 0, run otherwise;
    #    the unfrozen params are clipped with the rest
    def run_epoch(slc):
        calls = {"id": 0, "comp": 0, "enc": 0}
        w = nn.Parameter(torch.ones(1))
        up = nn.Parameter(torch.ones(1))
        clipped = []
        loss = lambda *a_, **k_: (w * 2.0).sum()

        def ident(*a_, **k_):
            calls["id"] += 1
            return (w * 1.0).sum()

        def compose(*a_, **k_):
            calls["comp"] += 1
            return (w * 1.0).sum(), (w * 1.0).sum()

        def enc(x):
            calls["enc"] += 1
            return x
        mod = types.SimpleNamespace(train=lambda: None, parameters=lambda: [w])
        acc = types.SimpleNamespace(backward=lambda l: l.backward(),
                                    clip_grad_norm_=lambda ps, n: clipped.extend(ps))
        noop = types.SimpleNamespace(zero_grad=lambda: None, step=lambda: None,
                                     update=lambda: None)
        batches = [{"src_rgb": torch.zeros(1, 3, 4, 4)} for _ in range(4)]
        me = types.SimpleNamespace(
            slc=slc, cfg=types.SimpleNamespace(d_update_every=1), smoke_steps=0,
            train_loader=batches,
            controlnet=mod, composer=mod, unc_head=mod, unet=mod,
            unet_lora_params=[], unet_unfrozen_params=[up],
            accelerator=acc, opt=noop, lr_sched=noop, ema=noop,
            _build_carla_batch=lambda b: (None, None, None, {}, ["n"]),
            _flip_aug=lambda c, t, d_, a_, s_, n: (c, t, d_, a_, s_, n),
            _check_latent_cache=lambda t, n: 1.0,
            _anchor_loss=loss, _nll_loss=loss, _encode_src=enc,
            _identity_loss=ident, _compose_loss=compose)
        out = comp.CompositionalTrainer.train_epoch(me, 1)
        return calls, out, any(x is up for x in clipped)

    _calls, out_on, clip_on = run_epoch(comp.SLConfig())
    check("an epoch logs the anchor and NLL terms only (the others are gone)",
          {k for k in out_on if k.startswith("train_")} == {"train_total", "train_anchor",
                                                           "train_nll", "train_recon"},
          str(sorted(k for k in out_on if k.startswith("train_"))))
    check("unfrozen up_blocks are gradient-clipped with the other trainable params", clip_on)

    # 4b. --lr_origin_epoch: a resume continues the uninterrupted cosine
    def sched(start, total, origin=None):
        prm = nn.Parameter(torch.zeros(1))
        me = types.SimpleNamespace(train_loader=list(range(10)), slc=comp.SLConfig(),
                                   cfg=types.SimpleNamespace(lr=1e-4, lr_decay=0.95),
                                   opt=torch.optim.SGD([prm], lr=1e-4))
        comp.CompositionalTrainer._build_lr_sched(me, start, total, origin=origin)
        return me.lr_sched.lr_lambdas[0]
    full = sched(1, 100)
    resumed = sched(51, 100, origin=1)
    restarted = sched(51, 100)
    check("--lr_origin_epoch 1: a resume at epoch 51 continues the uninterrupted cosine",
          all(abs(resumed(k) - full(500 + k)) < 1e-12 for k in (0, 1, 123, 499)),
          f"{resumed(0):.4f} vs {full(500):.4f}")
    check("...while a plain resume restarts it (the old behaviour, still the default)",
          abs(restarted(0) - full(500)) > 0.05, f"{restarted(0):.4f} vs {full(500):.4f}")



def test_cache_tmp_names():
    """Shared-cache writes (coarse + VAE-latent caches on /scratch, written by
    concurrent jobs) go through a temp file named by host AND pid: a pid alone
    repeats across the nodes of a cluster."""
    print("shared-cache temp file names")
    import shutil
    import socket
    import tempfile
    from pathlib import Path
    s = p.unique_tmp_suffix(".npz")
    check("temp name carries the pid and keeps the extension",
          s.startswith(".tmp") and str(os.getpid()) in s and s.endswith(".npz"), s)
    orig = socket.gethostname
    try:
        socket.gethostname = lambda: "sg042.sol.rc.asu.edu"
        a = p.unique_tmp_suffix(".npz")
        socket.gethostname = lambda: "sg043.sol.rc.asu.edu"
        b = p.unique_tmp_suffix(".npz")
    finally:
        socket.gethostname = orig
    check("same pid on two nodes -> two different temp files", a != b and "sg042" in a, f"{a} {b}")
    tmp = tempfile.mkdtemp(prefix="tmpname_")
    try:
        cache = cn.VAELatentCache(tmp, coarse_cache_version=6,
                                  pretrained_model="fake/model", use_cache=True)
        cache._save("tgt", "Town01_000001", np.zeros((4, 8, 8), np.float32),
                    np.ones((4, 8, 8), np.float32))
        left = [q.name for q in Path(tmp).rglob("*") if ".tmp" in q.name]
        saved = [q.name for q in Path(tmp).rglob("*.npz")]
        check("a cache write leaves one entry and no temp file",
              not left and len(saved) == 1, f"left {left}, saved {saved}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_sbatch_file_lists():
    """Every `for f in <files>; do` list in the job scripts names files that
    exist here, read the way BASH reads the list. Job 64110183 died on a
    literal backslash-n inside such a list: valid bash (bash -n passed), and
    bash reads an unquoted backslash-n as the word "n" -> "MISSING: .../n"."""
    print("sbatch required-file lists")
    import glob
    import re
    n_loops = 0
    for path in sorted(glob.glob(os.path.join(HERE, "*.sbatch"))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for m in re.finditer(r"^[ \t]*for f in (.+?); do", text, re.M | re.S):
            words = m.group(1)
            if any(c in words for c in "$\"'*?"):
                continue                       # not a plain file list
            words = words.replace("\\\n", " ")          # line continuation
            words = re.sub(r"\\(.)", r"\1", words)     # unquoted \x -> x, as bash
            files = words.split()
            missing = [w for w in files if not os.path.exists(os.path.join(HERE, w))]
            n_loops += 1
            check(f"{os.path.basename(path)}: all {len(files)} required files exist",
                  not missing, f"missing {missing}")
    check("found the required-file loops", n_loops >= 2, str(n_loops))


def test_controlnet_actor_terms():
    """The C1 attribution control (2026-12-20): ControlNet trained with the
    method's actor terms (--actor_loss_weight / --actor_blank_p) gets the
    method's own boxes, blanking, cell weights and box mirroring, bit for bit,
    and nothing changes when they are off."""
    print("ControlNet + the method's actor terms (A2aw)")
    import contextlib
    import random
    import tempfile
    import torch.nn.functional as TF

    # 1. The boxes: extract_actor_assets through the method's own
    #    _carla_assets, on a frame with two people and a car, for two moves.
    rng = np.random.default_rng(11)
    img, parsed, person = synthetic_street(rng)
    seg, inst = parsed["label_map"].copy(), parsed["instance_map"].copy()
    depth = parsed["depth_map"].copy()
    seg[250:300, 400:520], inst[250:300, 400:520], depth[250:300, 400:520] = 2, 9, 15.0
    seg[240:300, 120:140], inst[240:300, 120:140], depth[240:300, 120:140] = 1, 11, 12.0
    moves = [p.CameraMove(4.0, 12.0, 0.5, -0.5, 1.0, "orbit"),
             p.CameraMove(-3.0, -20.0, -1.0, 0.0, 0.5, "orbit")]
    B = 3
    src = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0
    empty = np.zeros_like(seg)                      # row 2: no actor at all
    batch = {"src_rgb": src[None].repeat(B, 1, 1, 1),
             "src_seg": torch.from_numpy(np.stack([seg, seg, empty]))[:, None].long(),
             "src_instance": torch.from_numpy(np.stack([inst, inst, empty]))[:, None].long(),
             "src_depth": torch.from_numpy(np.stack([depth] * B))[:, None].float(),
             "delta": torch.stack([moves[0].encode(cfg), moves[1].encode(cfg),
                                   moves[0].encode(cfg)]),
             "sample_name": ["Town01_000001", "Town01_000002", "Town01_000003"],
             "src_maps_loaded": torch.tensor([True] * B)}
    rend = p.CoarseRenderer(cfg)
    slc = cn.actor_focus_slc()
    check("the boxes use the method's recipe: 24 actors, whole-actor crops",
          slc.max_actors == 24 and slc.actor_crop == "whole")
    cache = {}
    mine = cn.actor_boxes_for_batch(batch, cfg, rend, slc, cache=cache)
    me_c = types.SimpleNamespace(cfg=cfg, renderer=rend, slc=slc)
    same = True
    for i in range(B):
        ref = comp.CompositionalTrainer._carla_assets(
            me_c, batch, i, p.CameraMove.decode(batch["delta"][i], cfg))
        same &= (np.array_equal(mine["tgt_box"][i].numpy(), ref["tgt_box"])
                 and np.array_equal(mine["class_id"][i].numpy(), ref["class_id"])
                 and int(mine["n_actors"][i]) == ref["n_actors"])
    check("boxes, classes and counts equal the method's _carla_assets, bit for bit", same)
    check("three actors on rows 0-1 (2 people, 1 car), none on row 2",
          mine["n_actors"].tolist() == [3, 3, 0]
          and sorted(mine["class_id"][0, :3].tolist()) == [0, 0, 1],
          str(mine["n_actors"].tolist()))
    real_extract = comp.extract_actor_assets
    try:
        def boom(*a, **k):
            raise AssertionError("extract_actor_assets called for a cached sample")
        comp.extract_actor_assets = boom
        again = cn.actor_boxes_for_batch(batch, cfg, rend, slc, cache=cache)
        check("a cached sample's boxes come back without the extractor, unchanged",
              all(torch.equal(again[k], mine[k]) for k in mine))
    finally:
        comp.extract_actor_assets = real_extract
    lean = dict(batch, src_maps_loaded=torch.tensor([False] * B))
    try:
        cn.actor_boxes_for_batch(lean, cfg, rend, slc, cache={})
        refused = False
    except cn.ActorFocusError:
        refused = True
    check("zero placeholder maps (lean='cache') are refused, not read as 'no actors'", refused)

    # 2. The mirror: the method's _flip_aug on every row vs mirror_actor_boxes.
    A = slc.max_actors
    fake_assets = {"crops": torch.zeros(B, A, 4, 4, 4), "pose": torch.zeros(B, A, comp.POSE_DIM),
                   "tgt_uv": torch.zeros(B, A, 2), "tgt_iz": torch.zeros(B, A, 1),
                   "rank": torch.zeros(B, A, dtype=torch.long),
                   "class_id": mine["class_id"].clone(), "n_actors": mine["n_actors"].clone(),
                   "tgt_box": mine["tgt_box"].clone()}
    flip_self = types.SimpleNamespace(slc=types.SimpleNamespace(flip_aug_p=1.0))
    ref_flip = comp.CompositionalTrainer._flip_aug(
        flip_self, torch.rand(B, 12, 8, 8), torch.rand(B, 3, 8, 8), torch.zeros(B, 7),
        fake_assets, torch.rand(B, 3, 8, 8), batch["sample_name"])[3]
    mir = cn.mirror_actor_boxes(mine, torch.arange(B))
    check("mirrored boxes equal the method's flip, padding untouched",
          torch.equal(mir["tgt_box"], ref_flip["tgt_box"])
          and torch.equal(mir["tgt_box"][:, 3:], mine["tgt_box"][:, 3:]))
    check("mirroring twice is the identity (to float rounding); the input is not mutated",
          torch.allclose(cn.mirror_actor_boxes(mir, torch.arange(B))["tgt_box"],
                         mine["tgt_box"], atol=1e-6)
          and not torch.equal(mir["tgt_box"], mine["tgt_box"]))
    one = cn.mirror_actor_boxes(mine, torch.tensor([1]))
    check("only the flipped rows move",
          torch.equal(one["tgt_box"][0], mine["tgt_box"][0])
          and torch.equal(one["tgt_box"][1], mir["tgt_box"][1]))

    # 3. The loss, through the real _diffusion_loss with stand-in models.
    S = 64                                            # latent 8 x 8
    g = torch.Generator().manual_seed(2)
    cond = torch.rand(B, 12, S, S, generator=g)
    cond[:, 3] = (torch.rand(B, S, S, generator=g) > 0.7).float()
    tgt = torch.rand(B, 3, S, S, generator=g) * 2 - 1

    def make(w, pb):
        rec = {}

        class Cache:
            def encode(self, vae, x, names, kind):
                rec[kind] = x.clone()
                lat = TF.avg_pool2d(x.float(), 8)
                return torch.cat([lat, lat[:, :1]], 1)

        class Sched:
            config = types.SimpleNamespace(num_train_timesteps=1000, prediction_type="epsilon")
            alphas_cumprod = torch.linspace(0.999, 0.01, 1000)

            def add_noise(self, lat, noise, t):
                rec["noise"] = noise.clone()
                return lat + noise

        def controlnet(x, t, encoder_hidden_states=None, controlnet_cond=None,
                       return_dict=False):
            rec["cond_in"] = controlnet_cond.clone()
            return [torch.zeros_like(x)], torch.zeros_like(x)

        def unet(x, t, encoder_hidden_states=None, down_block_additional_residuals=None,
                 mid_block_additional_residual=None, return_dict=False):
            rec["pred"] = 0.5 * x
            return (rec["pred"],)

        me = types.SimpleNamespace(
            device=torch.device("cpu"), weight_dtype=torch.float32, vae=None,
            vae_latent_cache=Cache(), noise_scheduler=Sched(),
            accelerator=types.SimpleNamespace(autocast=contextlib.nullcontext),
            delta_encoder=lambda d: torch.zeros(d.shape[0], 4, 8),
            controlnet=controlnet, unet=unet, _cur_hole_w=0.3,
            cfg=types.SimpleNamespace(cond_dropout_prob=0.0, lambda_recon=0.1),
            actor_loss_weight=float(w), actor_blank_p=float(pb), _actor_rows=[0, 0])
        return me, rec

    def run(w, pb, actors, seed=5):
        me, rec = make(w, pb)
        random.seed(seed)
        torch.manual_seed(seed)
        out = cn.ControlNetTrainer._diffusion_loss(
            me, cond, tgt, torch.zeros(B, 7), batch["sample_name"], actors=actors)
        return out, rec, me

    def expected(rec, cell_w):
        hl = TF.interpolate(cond[:, 3:4].float(), size=(8, 8), mode="area")
        wt = (1 - hl) + 0.3 * hl
        if cell_w:
            wt = wt * (1.0 + cell_w * comp.actor_cell_map(mine, (8, 8)))
        wt = wt / wt.mean().clamp(min=1e-6)
        return float((wt * (rec["pred"] - rec["noise"]) ** 2).mean())

    (l0, n0, r0), rec0, _ = run(0, 0, None)
    check("off (no boxes): the noise loss is A2's own formula",
          abs(float(n0) - expected(rec0, 0)) < 1e-6 and torch.equal(rec0["cond_in"], cond))
    (l1, n1, r1), rec1, _ = run(0, 0, mine)
    check("boxes given with both terms at 0: the same step exactly",
          float(l1) == float(l0) and torch.equal(rec1["cond_in"], cond))
    (l2, n2, r2), rec2, me2 = run(2, 0, mine)
    check("--actor_loss_weight 2: weights x3 on actor cells before the mean-1 renormalisation",
          abs(float(n2) - expected(rec2, 2.0)) < 1e-6 and abs(float(n2) - float(n0)) > 1e-6,
          f"{float(n2):.6f} vs {expected(rec2, 2.0):.6f}")
    check("...and the model's input is untouched without --actor_blank_p",
          torch.equal(rec2["cond_in"], cond) and me2._actor_rows == [B, 0])
    (l3, n3, r3), rec3, me3 = run(2, 1.0, mine, seed=9)
    random.seed(9)
    ref_blank, n_ref = comp.blank_actor_regions(cond, mine, 1.0)
    check("--actor_blank_p: the model sees the method's blank_actor_regions (same draws)",
          torch.equal(rec3["cond_in"], ref_blank) and n_ref == 2
          and not torch.equal(rec3["cond_in"], cond))
    check("...while the loss weights, the recon term and the latent cache use the original",
          abs(float(n3) - expected(rec3, 2.0)) < 1e-6
          and torch.equal(rec3["coarse"], cond[:, 0:3] * 2.0 - 1.0)
          and me3._actor_rows == [B, 2])

    # 4. The record: saved, and a resume that changes it is refused before any weight loads.
    class Reached(Exception):
        pass

    def guard(saved, w, pb):
        me = types.SimpleNamespace(cfg=cfg, device=torch.device("cpu"), actor_loss_weight=w,
                                   actor_blank_p=pb, actor_focus=bool(w or pb))
        me._actor_focus_record = lambda: cn.ControlNetTrainer._actor_focus_record(me)

        def unwrap(m):
            raise Reached()
        me._unwrap_for_checkpoint = unwrap
        me.controlnet = None
        tmp = tempfile.mkdtemp(prefix="cnaf_")
        f = os.path.join(tmp, "checkpoint_epoch0005.pt")
        ck = {"config": dict(cfg.__dict__), "controlnet": {}}
        if saved is not None:
            ck["actor_focus"] = saved
        torch.save(ck, f)
        try:
            cn.ControlNetTrainer.load_checkpoint(me, f)
            return "loaded"
        except Reached:
            return "passed"
        except SystemExit as e:
            return f"refused: {e}"

    rec_on = cn.ControlNetTrainer._actor_focus_record(types.SimpleNamespace(
        actor_loss_weight=2.0, actor_blank_p=0.3, actor_focus=True))
    check("the checkpoint records the terms and the 24 boxes",
          rec_on == {"actor_loss_weight": 2.0, "actor_blank_p": 0.3, "max_actors": 24})
    check("resume with the same terms goes on to the weights", guard(rec_on, 2.0, 0.3) == "passed")
    check("an old checkpoint (no record) resumes with the terms off",
          guard(None, 0.0, 0.0) == "passed")
    check("turning the terms on in a resume is refused", guard(None, 2.0, 0.3).startswith("refused"))
    check("changing them is refused", guard(rec_on, 2.0, 0.5).startswith("refused"))

    # 5. The job script: the method's names and values, the run folder, both runs.
    with open(os.path.join(HERE, "pipeline2_controlnet.sbatch"), encoding="utf-8") as fh:
        sb = fh.read()
    check("pipeline2_controlnet.sbatch: ACTOR_WEIGHT / ACTOR_BLANK -> _aw<w>_ab<p>, before _est",
          'OUT_DIR=${OUT_DIR}_aw$ACTOR_WEIGHT' in sb and 'OUT_DIR=${OUT_DIR}_ab$ACTOR_BLANK' in sb
          and sb.index('_ab$ACTOR_BLANK') < sb.index('OUT_DIR=${OUT_DIR}_est'))
    check("...and the pre-flight and the run both get the actor args",
          sb.count('${ACTOR_ARGS[@]+"${ACTOR_ARGS[@]}"}') == 2)


def test_known_blend():
    """Known-region compositing for the compositional sampler (2026-10-11):
    the paste rule itself, and the sampled eval's SECOND score, which must
    leave the standard score (and so best.pt) exactly as it was."""
    print("known-region blend (compositional sampler + second sampled score)")
    import inspect
    calls = []

    class Sched:
        def add_noise(self, x, n, t):
            calls.append(int(t))
            return 0.5 * x + 0.5 * n

    lat = torch.randn(1, 4, 4, 4)
    known = torch.full((1, 4, 4, 4), 3.0)
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., :2] = 1.0                                   # left half known
    g = torch.Generator().manual_seed(0)
    state = g.get_state().clone()
    out = comp.blend_known(lat, known, mask, 0.0, Sched(), torch.tensor(500), g)
    check("blend 0: the latents themselves, no random numbers drawn",
          out is lat and torch.equal(g.get_state(), state) and not calls)
    out = comp.blend_known(lat, known, mask, 1.0, Sched(), None, g)
    check("last step, blend 1: known cells = the coarse latents exactly",
          torch.equal(out[..., :2], known[..., :2]))
    check("...hole cells left to the sampler", torch.equal(out[..., 2:], lat[..., 2:]))
    half = comp.blend_known(lat, known, mask * 0.5, 1.0, Sched(), None, g)
    check("soft mask 0.5 -> halfway (feathered seam)",
          torch.allclose(half[..., :2], 0.5 * lat[..., :2] + 0.5 * known[..., :2]))
    mid = comp.blend_known(lat, known, mask, 1.0, Sched(), torch.tensor(321), g)
    check("intermediate step: anchor re-noised to the NEXT timestep",
          calls == [321] and not torch.equal(mid[..., :2], known[..., :2])
          and torch.equal(mid[..., 2:], lat[..., 2:]))
    check("_run_sample and trainer.sample take known_blend, default 0",
          inspect.signature(comp._run_sample).parameters["known_blend"].default == 0.0
          and inspect.signature(comp.CompositionalTrainer.sample)
          .parameters["known_blend"].default == 0.0)
    check("sampled_eval_known_blend is off by default",
          comp.SLConfig().sampled_eval_known_blend == 0.0)

    # The second score through the real _sampled_eval, with a fake sampler:
    # plain sampling = target + noise, blended = the target itself.
    torch.manual_seed(1)
    batches = []
    for group in ("std", "large"):
        tgt = torch.rand(2, 3, 32, 32) * 2 - 1
        cond = torch.zeros(2, 12, 32, 32)
        cond[:, :3] = (tgt + 1) / 2                       # coarse = target (exact)
        batches.append((cond, tgt, torch.zeros(2, 7), {}, group))

    class Mod:
        def eval(self):
            return self

    def run(kb):
        me = types.SimpleNamespace()
        me.slc = comp.SLConfig()
        me.slc.sampled_eval_steps, me.slc.sample_guidance = 2, 1.0
        me.slc.sampled_eval_known_blend = kb
        me.controlnet = me.composer = me.unc_head = me.unet = Mod()
        me.device = torch.device("cpu")
        me._sampled_eval_batch = batches
        me.percep = lambda a, b: (a - b).abs().mean()
        seen = []

        def sample(cond, delta_v, assets, steps, generator, guidance_scale, known_blend=0.0):
            seen.append(known_blend)
            tgt = cond[:, :3] * 2 - 1
            if known_blend > 0:
                return tgt.clone(), None
            noise = torch.randn(tgt.shape, generator=torch.Generator().manual_seed(7))
            return (tgt + 0.2 * noise).clamp(-1, 1), None
        me.sample = sample
        return comp.CompositionalTrainer._sampled_eval(me), seen

    off, seen_off = run(0.0)
    on, seen_on = run(1.0)
    std_keys = [k for k in off]
    check("off: one sampler call per batch, no _kb keys",
          seen_off == [0.0, 0.0] and not any(k.endswith("_kb") or "coarse" in k for k in off))
    check("on: the standard score is IDENTICAL (best.pt unaffected)",
          all(on[k] == off[k] for k in std_keys), str({k: (off[k], on.get(k)) for k in std_keys}))
    check("on: a second, blended call per batch",
          seen_on == [0.0, 1.0, 0.0, 1.0])
    check("on: _kb scores and the coarse render's PSNR are logged",
          all(k in on for k in ("sampled_psnr_kb", "sampled_vggp_kb", "sampled_sharp_kb",
                                 "sampled_psnr_coarse", "sampled_psnr_kb_std",
                                 "sampled_psnr_kb_large")))
    check("on: blended PSNR beats plain where the coarse render is right",
          on["sampled_psnr_kb"] > on["sampled_psnr"] + 5,
          f"{on['sampled_psnr_kb']:.2f} vs {on['sampled_psnr']:.2f}")


if __name__ == "__main__":
    if STUBBED:
        print(f"(stubbed, not installed here: {', '.join(STUBBED)})")
    for fn in (test_controlnet, test_compositional, test_flip_latent_cache,
               test_blur_aware_selection, test_sampled_eval_large,
               test_controlnet_train_range, test_controlnet_matched_baseline,
               test_matched_ablations, test_method_recipe_and_fresh_run_guard,
               test_backbone_switches, test_cache_tmp_names, test_known_blend,
               test_sbatch_file_lists, test_controlnet_actor_terms):
        try:
            fn()
        except Exception as e:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} raised {type(e).__name__}: {e}", False)
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for n in FAILS:
            print("  - " + n)
        sys.exit(1)
    print("all backend smoke tests passed")
