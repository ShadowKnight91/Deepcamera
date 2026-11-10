"""
Run `pipeline2_provenance.py selftest` on a machine WITHOUT the diffusion
stack (a laptop): diffusers / accelerate / peft are stubbed exactly the way
test_backends_smoke.py stubs them, then the real selftest runs. The selftest
already stubs the sampler itself, so nothing here touches Stable Diffusion.

On Sol, where the packages are installed, just run
    python pipeline2_provenance.py selftest
directly; this wrapper is only for machines that cannot import the module.

Usage:  python run_provenance_selftest.py [--output_dir DIR]
        exit 0 = all pass
"""
import importlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _stub(name, attrs=()):
    mod = types.ModuleType(name)
    for a in attrs:
        setattr(mod, a, type(a, (), {"__init__": lambda self, *a, **k: None}))
    sys.modules[name] = mod
    return mod


stubbed = []
for pkg, attrs in (("diffusers", ("AutoencoderKL", "UNet2DConditionModel", "ControlNetModel",
                                  "DDPMScheduler", "UniPCMultistepScheduler")),
                   ("accelerate", ("Accelerator",)),
                   ("peft", ("LoraConfig",))):
    try:
        importlib.import_module(pkg)
    except ImportError:
        _stub(pkg, attrs)
        stubbed.append(pkg)
if "peft" in stubbed:
    pu = _stub("peft.utils")
    pu.get_peft_model_state_dict = lambda *a, **k: {}
    pu.set_peft_model_state_dict = lambda *a, **k: None
    sys.modules["peft"].utils = pu

if __name__ == "__main__":
    if stubbed:
        print(f"(stubbed, not installed here: {', '.join(stubbed)})")
    import pipeline2_provenance as prov
    out = None
    if "--output_dir" in sys.argv:
        out = sys.argv[sys.argv.index("--output_dir") + 1]
    sys.exit(prov.selftest(out))
