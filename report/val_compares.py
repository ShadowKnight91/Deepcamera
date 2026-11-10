"""Paired hidden-part comparisons for the val 2x2 (compare_amodal, frame-cluster CIs).
    python report/val_compares.py report/data"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pipeline2_provenance as pp
dl, out = f"{HERE / 'inputs'}/", sys.argv[1]
f = lambda split, n: dl + f"eval_{split}_checkpoints_{n}.json"
pairs = {  # name: (B, A)  -> A minus B
    "val_method_no_completer": (f("val", "cn_v4"), f("val", "comp_v4_parity_grounded")),
    "val_method_with_completer": (f("val", "cn_v4_alift"), f("val", "comp_v4_parity_grounded_alift")),
    "val_completer_on_cn": (f("val", "cn_v4"), f("val", "cn_v4_alift")),
    "val_completer_on_method": (f("val", "comp_v4_parity_grounded"), f("val", "comp_v4_parity_grounded_alift")),
    "val_final_vs_original": (f("val", "cn_v4"), f("val", "comp_v4_parity_grounded_alift")),
    "test_method_no_completer": (f("test", "cn_v4"), f("test", "comp_v4_parity_grounded")),
    "test_method_with_completer": (f("test", "cn_v4_alift"), f("test", "comp_v4_parity_grounded_alift")),
    "test_completer_on_cn": (f("test", "cn_v4"), f("test", "cn_v4_alift")),
    "test_completer_on_method": (f("test", "comp_v4_parity_grounded"), f("test", "comp_v4_parity_grounded_alift")),
    "test_final_vs_original": (f("test", "cn_v4"), f("test", "comp_v4_parity_grounded_alift")),
}
for name, (b, a) in pairs.items():
    r = pp.compare_amodal([b, a], f"{out}/{name}.json")
    o = r["by_category"][a]["person"]["occluded"]
    print(f"{name:<28} person/occluded {o['psnr_diff']:+.3f} [{o['psnr_ci'][0]:+.3f}, {o['psnr_ci'][1]:+.3f}] n={o['n_psnr']} frames={o['n_frames']}")
