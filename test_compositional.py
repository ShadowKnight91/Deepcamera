"""
Fast, dependency-light tests for pipeline2_compositional.py.

Runs in ~2 s with nothing but numpy -- no torch, no diffusers, no GPU, no
CARLA data, no checkpoint -- so it belongs in the sbatch sanity block ahead
of the expensive steps, next to selfcall_check.py.

Every function under test is pulled out of the target file BY AST and then
executed, so this exercises the shipped text rather than a retyped copy of
it. The handful of tensor operations _flip_aug needs are provided by a small
numpy shim (class T below); that covers indexing, flipping and masking,
which is where bugs of this kind actually live.

WHAT IT GUARDS, and why each one is here:

  _flip_aug        Job 63539936 crashed because this method was called and
                   never defined. Beyond existing, it has to be RIGHT: a
                   horizontal flip is only a valid augmentation if every
                   view-dependent field mirrors consistently. Getting one
                   index wrong feeds the model a target that contradicts its
                   own conditioning -- which trains in a real error while
                   looking, in every log line, like free extra data.

  compose_delta_deg / sample_syn_delta_pair
                   The equivariance loss pushes G(G(A,d1),d2) toward
                   G(A, d1 o d2). If the composition is clamped, the
                   one-shot target is a DIFFERENT camera than the sequential
                   path reached, and the loss trains toward an inconsistency.
                   The old independent-sample-then-clamp scheme did that on
                   68% of samples. This pins the property that replaced it.

  train()          The sbatch's pre-flight block was a silent no-op on every
                   resume: range(start_epoch, num_epochs + 1) was empty, so
                   it logged "Training complete." and exited 0 without
                   running a step. These cases pin the epoch range.

  resolve_resume   Job 66194390 died passing the literal placeholder
                   checkpoint_epochNNNN.pt from the sbatch notes. --resume
                   now takes the run directory (its newest checkpoint, never
                   best.pt), and a missing file names the ones that exist.

Usage:  python test_compositional.py [path/to/pipeline2_compositional.py]
        exit 0 = all pass, 1 = something regressed
"""
import ast
import io
import math
import os
import random
import sys
import types

import numpy as np

TARGET = (sys.argv[1] if len(sys.argv) > 1 else
          os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "pipeline2_compositional.py"))
SRC = ast.parse(io.open(TARGET, encoding="utf-8").read())

FAILS = []


def check(name, ok):
    print(("  PASS  " if ok else "  FAIL  ") + name)
    if not ok:
        FAILS.append(name)


def top_level(*names):
    """Exec the named module-level functions out of the target file."""
    fns = [n for n in SRC.body
           if isinstance(n, ast.FunctionDef) and n.name in set(names)]
    missing = set(names) - {f.name for f in fns}
    assert not missing, "not found in %s: %s" % (TARGET, sorted(missing))
    ns = {"random": random, "math": math, "Tuple": tuple, "SLConfig": object}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "<t>", "exec"), ns)
    return [ns[n] for n in names]


def method_of(cls_name, fn_name, ns):
    """Exec one method out of one class of the target file."""
    cls = next(n for n in SRC.body
               if isinstance(n, ast.ClassDef) and n.name == cls_name)
    fn = next(n for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<m>", "exec"), ns)
    return ns[fn_name]


# ---------------------------------------------------------------------------
#  numpy stand-in for the torch operations _flip_aug uses
# ---------------------------------------------------------------------------
def unwrap(k):
    if isinstance(k, T):
        return k.a
    if isinstance(k, tuple):
        return tuple(unwrap(x) for x in k)
    return k


class T:
    def __init__(self, a):
        self.a = np.asarray(a)

    @property
    def shape(self):
        return self.a.shape

    @property
    def device(self):
        return "cpu"

    def clone(self):
        return T(self.a.copy())

    def flip(self, d):
        return T(np.flip(self.a, axis=d).copy())

    def any(self):
        return bool(self.a.any())

    def nonzero(self, as_tuple=False):
        idx = np.nonzero(self.a)
        return tuple(T(i) for i in idx) if as_tuple else T(np.stack(idx, -1))

    def __getitem__(self, k):
        return T(self.a[unwrap(k)])

    def __setitem__(self, k, v):
        self.a[unwrap(k)] = unwrap(v)

    def __neg__(self):
        return T(-self.a)

    def __lt__(self, o):
        return T(self.a < unwrap(o))

    def __rsub__(self, o):
        return T(o - self.a)

    def __bool__(self):
        return bool(self.a)

    def tolist(self):
        return self.a.tolist()


TORCH_SHIM = types.SimpleNamespace(
    rand=lambda n: T(np.random.rand(n)),
    arange=lambda n, device=None: T(np.arange(n)),
    where=lambda c, a, b: T(np.where(unwrap(c), unwrap(a), unwrap(b))),
)


# ---------------------------------------------------------------------------
#  1. _flip_aug
# ---------------------------------------------------------------------------
def test_flip_aug():
    print("_flip_aug (horizontal-flip augmentation)")
    # FLIP_KEY_SUFFIX is read out of the source that defines it, not restated
    # here, so this test cannot drift from the constant the trainer actually
    # uses. Since 2026-09-28 that is pipeline2_controlnet.py (shared by both
    # backends, which share the latent cache); the target imports it.
    cn_src = ast.parse(io.open(os.path.join(os.path.dirname(TARGET), "pipeline2_controlnet.py"),
                               encoding="utf-8").read())
    imported = any(isinstance(n, ast.ImportFrom) and n.module == "pipeline2_controlnet"
                   and any(a.name == "FLIP_KEY_SUFFIX" for a in n.names) for n in SRC.body)
    check("the target imports FLIP_KEY_SUFFIX from pipeline2_controlnet", imported)
    suffix = next(n.value.value for n in cn_src.body
                  if isinstance(n, ast.Assign)
                  and any(getattr(t, "id", None) == "FLIP_KEY_SUFFIX" for t in n.targets))
    flip = method_of("CompositionalTrainer", "_flip_aug",
                     {"torch": TORCH_SHIM, "FLIP_KEY_SUFFIX": suffix})

    class FakeSelf:
        def __init__(self, p):
            self.slc = types.SimpleNamespace(flip_aug_p=p)

    rng = np.random.default_rng(0)
    B, A, H, W, CR = 4, 10, 8, 8, 4

    def make():
        n_actors = np.array([3, 0, 10, 1])      # incl. an empty and a full frame
        tgt_uv = np.zeros((B, A, 2), np.float32)
        for b in range(B):
            for i in range(n_actors[b]):
                tgt_uv[b, i] = [0.1 + 0.05 * i, 0.4 + 0.01 * i]
        return dict(
            cond=T(rng.random((B, 12, H, W)).astype(np.float32)),
            tgt=T(rng.random((B, 3, H, W)).astype(np.float32)),
            src=T(rng.random((B, 3, H, W)).astype(np.float32)),
            dv=T(rng.random((B, 7)).astype(np.float32)),   # CameraMove.encode
            assets=dict(
                crops=T(rng.random((B, A, 3, CR, CR)).astype(np.float32)),
                class_id=T(rng.integers(0, 3, (B, A))),
                pose=T(rng.random((B, A, 8)).astype(np.float32)),
                tgt_uv=T(tgt_uv),
                tgt_iz=T(rng.random((B, A, 1)).astype(np.float32)),
                rank=T(rng.integers(0, A, (B, A))),
                n_actors=T(n_actors),
            ))

    def eq(x, y):
        return np.array_equal(unwrap(x), unwrap(y))

    NAMES = ["Town01_%06d" % i for i in range(B)]

    # -- involution: a mirror is its own inverse, so flipping twice under the
    #    same mask must be a bit-exact identity on every field.
    o = make()
    s = FakeSelf(1.0)
    c1, t1, d1, a1, r1, n1 = flip(s, o["cond"], o["tgt"], o["dv"], o["assets"], o["src"], NAMES)
    c2, t2, d2, a2, r2, n2 = flip(s, c1, t1, d1, a1, r1, n1)
    check("involution: cond", eq(c2, o["cond"]))
    check("involution: tgt", eq(t2, o["tgt"]))
    check("involution: src_rgb", eq(r2, o["src"]))
    check("involution: delta", np.allclose(unwrap(d2), unwrap(o["dv"])))
    for k in o["assets"]:
        check("involution: assets[%s]" % k,
              np.allclose(unwrap(a2[k]).astype(float),
                          unwrap(o["assets"][k]).astype(float)))

    # -- field-by-field geometry
    o = make()
    c1, t1, d1, a1, r1, n1 = flip(FakeSelf(1.0), o["cond"], o["tgt"], o["dv"],
                              o["assets"], o["src"], NAMES)
    check("cond mirrored on W", eq(c1, o["cond"].flip(-1)))
    check("tgt mirrored on W", eq(t1, o["tgt"].flip(-1)))
    check("src_rgb mirrored on W", eq(r1, o["src"].flip(-1)))
    check("actor crops mirrored on W", eq(a1["crops"], o["assets"]["crops"].flip(-1)))

    D0, D1 = unwrap(o["dv"]), unwrap(d1)
    check("delta[2] sin(yaw) NEGATED", np.allclose(D1[:, 2], -D0[:, 2]))
    check("delta[3] cos(yaw) unchanged", np.allclose(D1[:, 3], D0[:, 3]))
    check("delta[0:2] pitch unchanged", np.allclose(D1[:, :2], D0[:, :2]))
    check("delta[4] tx (sideways) NEGATED", np.allclose(D1[:, 4], -D0[:, 4]))
    check("delta[5:7] ty (height), tz (forward) unchanged",
          np.allclose(D1[:, 5:], D0[:, 5:]))

    P0, P1 = unwrap(o["assets"]["pose"]), unwrap(a1["pose"])
    check("pose[...,0] camera-space X NEGATED", np.allclose(P1[..., 0], -P0[..., 0]))
    check("pose[...,1:] unchanged", np.allclose(P1[..., 1:], P0[..., 1:]))

    U0, U1 = unwrap(o["assets"]["tgt_uv"]), unwrap(a1["tgt_uv"])
    n = unwrap(o["assets"]["n_actors"])
    ok_valid = ok_pad = True
    for b in range(B):
        for i in range(A):
            if i < n[b]:
                ok_valid &= bool(np.isclose(U1[b, i, 0], 1.0 - U0[b, i, 0]))
            else:
                ok_pad &= bool(np.isclose(U1[b, i, 0], U0[b, i, 0]))
    check("tgt_uv u -> 1-u for real actors", ok_valid)
    check("tgt_uv padded slots left at 0", ok_pad)
    check("tgt_uv v unchanged", np.allclose(U1[..., 1], U0[..., 1]))
    for k in ("tgt_iz", "rank", "class_id", "n_actors"):
        check("assets[%s] unchanged (mirror-invariant)" % k, eq(a1[k], o["assets"][k]))

    # -- names: every mirrored row gets a distinct cache key (job 63750583:
    #    the VAE-latent cache is keyed by name, so an unchanged name served
    #    the UNmirrored target latent for a mirrored target image).
    o = make()
    c1, t1, d1, a1, r1, n1 = flip(FakeSelf(1.0), o["cond"], o["tgt"], o["dv"],
                                  o["assets"], o["src"], NAMES)
    check("mirrored rows re-keyed with the flip suffix",
          all(a == b + suffix for a, b in zip(n1, NAMES)))
    check("caller's names list not mutated", NAMES[0] == "Town01_000000")
    np.random.seed(7)
    o = make()
    c1, t1, d1, a1, r1, n1 = flip(FakeSelf(0.5), o["cond"], o["tgt"], o["dv"],
                                  o["assets"], o["src"], NAMES)
    C0, C1 = unwrap(o["cond"]), unwrap(c1)
    ok = all((n.endswith(suffix)) == (not np.array_equal(C0[b], C1[b]))
             for b, n in enumerate(n1))
    check("p=0.5: a row is re-keyed IFF it was mirrored", ok)

    # -- p = 0 must be a true no-op, not a copy
    o = make()
    c1, t1, d1, a1, r1, n1 = flip(FakeSelf(0.0), o["cond"], o["tgt"], o["dv"],
                              o["assets"], o["src"], NAMES)
    check("flip_aug_p=0 returns the inputs themselves",
          c1 is o["cond"] and t1 is o["tgt"] and a1 is o["assets"])
    check("flip_aug_p=0 leaves every name alone", list(n1) == NAMES)

    # -- no aliasing. tgt/delta_v/src_rgb are the DataLoader's own tensors, and
    #    with pin_memory + workers those buffers get reused; flipping them in
    #    place would corrupt a batch that is already queued.
    o = make()
    keep_tgt = unwrap(o["tgt"]).copy()
    keep_dv = unwrap(o["dv"]).copy()
    keep_uv = unwrap(o["assets"]["tgt_uv"]).copy()
    c1, t1, d1, a1, r1, n1 = flip(FakeSelf(1.0), o["cond"], o["tgt"], o["dv"],
                              o["assets"], o["src"], NAMES)
    unwrap(t1)[:] = 999
    unwrap(d1)[:] = 999
    unwrap(a1["tgt_uv"])[:] = 999
    check("output does not alias input tgt",
          np.array_equal(unwrap(o["tgt"]), keep_tgt))
    check("output does not alias input delta",
          np.array_equal(unwrap(o["dv"]), keep_dv))
    check("output does not alias input assets",
          np.array_equal(unwrap(o["assets"]["tgt_uv"]), keep_uv))

    # -- partial mask: rows not selected must come back bit-identical
    o = make()
    np.random.seed(7)
    c1, t1, d1, a1, r1, n1 = flip(FakeSelf(0.5), o["cond"], o["tgt"], o["dv"],
                              o["assets"], o["src"], NAMES)
    C0, C1 = unwrap(o["cond"]), unwrap(c1)
    flipped = [b for b in range(B) if not np.array_equal(C0[b], C1[b])]
    kept = [b for b in range(B) if b not in flipped]
    check("p=0.5 flips a strict subset", 0 < len(flipped) < B)
    check("unflipped rows bit-identical (cond)",
          all(np.array_equal(C0[b], C1[b]) for b in kept))
    check("unflipped rows bit-identical (delta)",
          all(np.array_equal(unwrap(o["dv"])[b], unwrap(d1)[b]) for b in kept))
    check("flipped rows are exactly the mirror (cond)",
          all(np.array_equal(C1[b], C0[b][:, :, ::-1]) for b in flipped))


# ---------------------------------------------------------------------------
#  2. compose_delta_deg + sample_syn_delta_pair
# ---------------------------------------------------------------------------
def test_compose(n=50000):
    print("compose_delta_deg / sample_syn_delta_pair (the equivariance target)")
    compose, one, pair = top_level(
        "compose_delta_deg", "sample_syn_delta", "sample_syn_delta_pair")
    slc = types.SimpleNamespace(syn_pitch_max=35.0, syn_yaw_max=55.0,
                                syn_height_max=4.0)
    P, Y, Hm = slc.syn_pitch_max, slc.syn_yaw_max, slc.syn_height_max
    random.seed(0)

    # How bad the OLD scheme was -- measured, not asserted.
    clamped = 0
    for _ in range(n):
        a, b = one(slc), one(slc)
        if abs(a[0] + b[0]) > P or abs(a[1] + b[1]) > Y or a[2] + b[2] > Hm:
            clamped += 1
    print("    (the old independent-sample-then-clamp scheme would have "
          "clamped %.1f%% of compositions)" % (100.0 * clamped / n))

    worst_p = worst_y = worst_h = 0.0
    lo_h = 1e9
    exact = True
    legs_ok = True
    d2mag = []
    for _ in range(n):
        d1, d2 = pair(slc)
        cp, cy, ch = compose(d1, d2, slc)
        exact &= (abs(cp - (d1[0] + d2[0])) < 1e-9
                  and abs(cy - (d1[1] + d2[1])) < 1e-9
                  and abs(ch - (d1[2] + d2[2])) < 1e-9)
        worst_p = max(worst_p, abs(cp))
        worst_y = max(worst_y, abs(cy))
        worst_h = max(worst_h, ch)
        lo_h = min(lo_h, ch)
        for d in (d1, d2):
            legs_ok &= (abs(d[0]) <= P + 1e-9 and abs(d[1]) <= Y + 1e-9
                        and -1e-9 <= d[2] <= Hm + 1e-9)
        d2mag.append(abs(d2[0]) + abs(d2[1]) + d2[2])

    check("composition is an exact sum (no clamp)", exact)
    check("composed pitch in [-%g, %g] (worst %.2f)" % (P, P, worst_p),
          worst_p <= P + 1e-9)
    check("composed yaw in [-%g, %g] (worst %.2f)" % (Y, Y, worst_y),
          worst_y <= Y + 1e-9)
    check("composed height in [0, %g] (%.2f..%.2f)" % (Hm, lo_h, worst_h),
          lo_h >= -1e-9 and worst_h <= Hm + 1e-9)
    check("both legs individually inside the sampled range", legs_ok)
    # A d2 collapsing toward zero would quietly turn the equivariance term
    # into the identity term wearing a different name.
    med = float(np.median(d2mag))
    check("d2 is a substantive second move (median |d2| = %.1f)" % med, med > 10.0)


# ---------------------------------------------------------------------------
#  3. train() epoch range
# ---------------------------------------------------------------------------
def test_train_range():
    print("train() epoch range (the pre-flight that was a silent no-op)")

    class Log:
        def info(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

    train = method_of("CompositionalTrainer", "train", {"log": Log()})

    class Entered(Exception):
        def __init__(self, epoch):
            self.epoch = epoch

    class Fake:
        def __init__(self, num_epochs, smoke):
            self.cfg = types.SimpleNamespace(num_epochs=num_epochs, save_every=5)
            self.slc = types.SimpleNamespace(sampled_eval_every=5)
            self.smoke_steps = smoke
            self.span = None

        def _build_lr_sched(self, a, b):
            self.span = (a, b)

        def train_epoch(self, epoch):
            raise Entered(epoch)

    def run(start, num_epochs, smoke):
        f = Fake(num_epochs, smoke)
        try:
            train(f, start_epoch=start)
            return ("RETURNED WITHOUT RUNNING ANYTHING", f.span)
        except Entered as e:
            return ("ran-epoch-%d" % e.epoch, f.span)
        except SystemExit:
            return ("SystemExit", None)

    # job 63539936's exact pre-flight invocation
    check("smoke + resume-at-401 + --num_epochs 1 runs epoch 401",
          run(401, 1, 3) == ("ran-epoch-401", (401, 401)))
    check("the same range without smoke exits NON-ZERO",
          run(401, 1, 0)[0] == "SystemExit")
    check("normal resume 401->550, LR schedule spans 401-550",
          run(401, 550, 0) == ("ran-epoch-401", (401, 550)))
    check("cold start 1->50", run(1, 50, 0) == ("ran-epoch-1", (1, 50)))
    check("smoke on a cold start runs exactly one epoch",
          run(1, 50, 3) == ("ran-epoch-1", (1, 1)))


# ---------------------------------------------------------------------------
#  4. --resume path resolution
# ---------------------------------------------------------------------------
def test_resolve_resume():
    print("--resume: a run directory, a file, or a clear refusal")
    import tempfile
    from pathlib import Path

    class Log:
        def info(self, *a, **k):
            pass

    (resolve_resume,) = top_level("resolve_resume")
    resolve_resume.__globals__.update(Path=Path, log=Log())

    def refusal(path):
        try:
            resolve_resume(path)
            return None
        except SystemExit as e:
            return str(e)

    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "checkpoints_comp_v4_amodal_cap"
        run.mkdir()
        for n in ("checkpoint_epoch0040.pt", "checkpoint_epoch0050.pt",
                  "checkpoint_epoch0045.pt", "best.pt"):
            (run / n).write_bytes(b"")
        check("a run directory resolves to its newest checkpoint_epoch*.pt",
              resolve_resume(str(run)) == str(run / "checkpoint_epoch0050.pt"))
        check("an existing checkpoint file is used as given",
              resolve_resume(str(run / "checkpoint_epoch0040.pt"))
              == str(run / "checkpoint_epoch0040.pt"))
        msg = refusal(str(run / "checkpoint_epochNNNN.pt"))     # job 66194390
        check("the NNNN placeholder is refused, naming the checkpoints that exist",
              msg is not None and "checkpoint_epoch0050.pt" in msg)
        only_best = Path(tmp) / "only_best"
        only_best.mkdir()
        (only_best / "best.pt").write_bytes(b"")
        check("a directory holding only best.pt is refused (no optimizer state)",
              refusal(str(only_best)) is not None)
        check("a path under a missing directory is refused",
              refusal(str(Path(tmp) / "nope" / "checkpoint_epoch0001.pt")) is not None)


if __name__ == "__main__":
    print("target: %s" % TARGET)
    print()
    test_flip_aug()
    print()
    test_compose()
    print()
    test_train_range()
    print()
    test_resolve_resume()
    print()
    if FAILS:
        print("%d FAILURE(S): %s" % (len(FAILS), FAILS))
        sys.exit(1)
    print("ALL PASS")
