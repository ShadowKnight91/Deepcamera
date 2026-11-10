"""Build results.pdf: every SceneLift result collected through 2026-10-28.

Numbers come from the files, not retyped:
  * Town05 provenance (3 seeds, seed-aware): the five compare logs from Sol
  * hidden-part (eval_amodal) differences: compare_amodal outputs in data/
  * absolute hidden-part PSNR: the eight eval_<split>_*.json files
  * ViewCrafter on the Town05 band (3 seeds): the two *_vs_viewcrafter compare logs,
    the seed-0 diagnose_external JSON and grid, and the local registration check
    (data/vc_regcheck_*.json)
Validation-town history is transcribed from the RESULT notes in the sbatch files
(job IDs given), since those runs' JSONs are on Sol.

inputs/ holds the Sol logs and JSONs as downloaded; data/ holds what was derived from
them (val_compares.py writes the compare_amodal outputs) or made locally. Run from the
project folder, with reportlab installed (pip install reportlab; fonts are macOS's Arial):
    python report/build_results_pdf.py results.pdf
"""
import json
import math
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
DL = HERE / "inputs"
DATA = HERE / "data"
OUT = Path(sys.argv[1])

# ── fonts ──────────────────────────────────────────────────────────────────
FD = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("Body", str(FD / "Arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FD / "Arial Bold.ttf")))
ital = FD / "Arial Italic.ttf"
pdfmetrics.registerFont(TTFont("Body-Italic", str(ital if ital.exists() else FD / "Arial.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-Bold")

INK = colors.HexColor("#1d2330")
MUTED = colors.HexColor("#5b6472")
RULE = colors.HexColor("#c9ced6")
HEAD = colors.HexColor("#eef1f5")
ACCENT = colors.HexColor("#1f4e8c")

ST = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=22, leading=27, textColor=INK,
                            spaceAfter=6),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=11.5, leading=15,
                               textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=15, leading=19, textColor=ACCENT,
                         spaceBefore=14, spaceAfter=6, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=11.5, leading=15, textColor=INK,
                         spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Body", fontSize=9.6, leading=13.2, textColor=INK,
                           spaceAfter=5, alignment=TA_LEFT),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=9.6, leading=13.2, textColor=INK,
                             leftIndent=13, bulletIndent=3, spaceAfter=3),
    "small": ParagraphStyle("small", fontName="Body", fontSize=8.2, leading=10.8, textColor=MUTED,
                            spaceAfter=4),
    "cap": ParagraphStyle("cap", fontName="Body-Bold", fontSize=9.2, leading=12, textColor=INK,
                          spaceBefore=6, spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.1, leading=10.2, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Body-Bold", fontSize=8.1, leading=10.2,
                            textColor=INK),
    "mono": ParagraphStyle("mono", fontName="Courier", fontSize=7.6, leading=9.6, textColor=INK,
                           leftIndent=6, spaceAfter=4),
}
MINUS = "−"


def f(v, nd=2, sign=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", MINUS)


def ci(lo, hi, nd=2):
    return f"[{f(lo, nd)}, {f(hi, nd)}]"


def est(m, lo, hi, nd=2):
    """'+0.18 [+0.15, +0.22]', bold when the interval excludes zero."""
    txt = f"{f(m, nd)} {ci(lo, hi, nd)}"
    sig = lo is not None and hi is not None and (lo > 0 or hi < 0)
    return f"<b>{txt}</b>" if sig else txt


def P(text, style="body"):
    return Paragraph(text, ST[style])


def bullets(items):
    return [Paragraph(t, ST["bullet"], bulletText="•") for t in items]


def table(rows, widths, header_rows=1, zebra=False, first_col_bold=False):
    data = []
    for r_i, row in enumerate(rows):
        cells = []
        for c_i, c in enumerate(row):
            sty = "cellh" if r_i < header_rows or (first_col_bold and c_i == 0) else "cell"
            cells.append(c if not isinstance(c, str) else Paragraph(c, ST[sty]))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=header_rows, hAlign="LEFT")
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), HEAD),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for r in range(header_rows, len(rows)):
        cmds.append(("LINEBELOW", (0, r), (-1, r), 0.25, RULE))
    t.setStyle(TableStyle(cmds))
    return t


def captioned(caption, tbl, note=None, head=None):
    parts = ([head] if head is not None else []) + [P(caption, "cap"), tbl]
    if note:
        parts.append(Spacer(1, 2))
        parts.append(P(note, "small"))
    return KeepTogether(parts)


# ── Town05 provenance: parse the five seed-aware compare logs ──────────────
COMPS = [  # key, label, log file
    ("a_ca", "Method − ControlNet, both with completer",
     "head_to_head_compositional_parity_grounded_alift_vs_controlnet_alift (1).log"),
    ("g_c", "Method − ControlNet, no completer",
     "head_to_head_compositional_parity_grounded_vs_controlnet (1).log"),
    ("a_c", "Final model − original ControlNet",
     "head_to_head_compositional_parity_grounded_alift_vs_controlnet (1).log"),
    ("ca_c", "Completer added to ControlNet",
     "head_to_head_controlnet_alift_vs_controlnet (1).log"),
    ("a_g", "Completer added to the method",
     "head_to_head_compositional_parity_grounded_alift_vs_compositional_parity_grounded (1).log"),
]
NUM = r"[+-]\d+\.\d+"
RE_HEAD = re.compile(rf"^\[INFO\] (\S+)\s+({NUM})\s+\[({NUM}), ({NUM})\]\s+([\d.]+)%\s+({NUM})"
                     rf"\s+({NUM})\s+(A wins|B wins|tie)")
RE_ACT = re.compile(rf"^\[INFO\] (psnr_lift|percep_lift|psnr_model|percep_model)\s*([a-z_&]+)\s+"
                    rf"(\d+)\s+(\d+)\s+({NUM})\s+\[({NUM}), ({NUM})\]\s+\[({NUM}), ({NUM})\]\s+"
                    rf"([\d.]+)\s+(\d+)%\s+({NUM})\s+({NUM})\s+(A wins|B wins|tie)")
RE_SEED = re.compile(rf"^\[INFO\] (.+?)\s+({NUM})\s+({NUM}) ({NUM}) ({NUM})\s+(\d+\.\d+)\s+"
                     rf"(\d+\.\d+)\s+(\d+)%\s*([\d.]+|inf)\s+\[({NUM}), ({NUM})\]\s+"
                     rf"(A wins|B wins|tie)\s*$")
RE_SLOPE = re.compile(rf"^\[INFO\] (\S+)\s+difference\s+({NUM})\s+\[({NUM}), ({NUM})\]\s+"
                      rf"(SIGNIFICANT|n\.s\.)")


def parse_log(path, n_act=48):
    head, act, seed, slope = {}, {}, {}, {}
    in_head = in_seed = False
    for line in path.read_text().splitlines():
        if "metric        mean diff" in line:
            in_head = True
            continue
        if "SEED-AWARE INTERVALS" in line:
            in_seed = True
            continue
        if in_head:
            m = RE_HEAD.match(line)
            if m:
                head[m[1]] = dict(mean=float(m[2]), lo=float(m[3]), hi=float(m[4]),
                                  win=float(m[5]), d=float(m[6]), median=float(m[7]),
                                  verdict=m[8])
            elif head and "-----" in line:
                in_head = False
        m = RE_ACT.match(line)
        if m:
            act[(m[1], m[2])] = dict(n=int(m[3]), frames=int(m[4]), mean=float(m[5]),
                                     lo=float(m[6]), hi=float(m[7]), win=int(m[11]),
                                     d=float(m[12]), verdict=m[14])
        m = RE_SLOPE.match(line)
        if m:
            slope[m[1]] = dict(slope=float(m[2]), lo=float(m[3]), hi=float(m[4]),
                               sig=m[5] == "SIGNIFICANT")
        if in_seed:
            m = RE_SEED.match(line)
            if m:
                seed[m[1].strip()] = dict(mean=float(m[2]),
                                          per_seed=[float(m[3]), float(m[4]), float(m[5])],
                                          sd=float(m[6]), se=float(m[7]), share=int(m[8]),
                                          df=m[9], lo=float(m[10]), hi=float(m[11]),
                                          verdict=m[12])
    assert len(head) == 8, (path.name, sorted(head))
    # Strata under 30 frames print no cluster CI, so a smaller subset has fewer rows.
    assert n_act is None or len(act) == n_act, (path.name, len(act))
    assert len(seed) == 22, (path.name, sorted(seed))
    assert len(slope) == 8, (path.name, sorted(slope))
    return dict(head=head, act=act, seed=seed, slope=slope)


LOGS = {k: parse_log(DL / fn) for k, _lab, fn in COMPS}
LABEL = {k: lab for k, lab, _fn in COMPS}

# ── ViewCrafter on the Town05 band: two compare logs and the diagnostic ────
VC_COMPS = [("m_v", "Method − ViewCrafter",
             "head_to_head_compositional_parity_grounded_alift_vs_viewcrafter.log"),
            ("c_v", "ControlNet + completer − ViewCrafter",
             "head_to_head_controlnet_alift_vs_viewcrafter.log")]
VC = {k: parse_log(DL / fn, n_act=None) for k, _lab, fn in VC_COMPS}
RE_STRAT = re.compile(rf"^\[INFO\] (\S+)\s+(small_delta|mid_delta|large_delta)\s+(\d+)\s+({NUM})\s+"
                      rf"\[({NUM}), ({NUM})\]\s+({NUM})\s+([\d.]+)\s+([\d.]+)\s+(A wins|B wins|tie)")


def parse_strata(path):
    out = {}
    for line in path.read_text().splitlines():
        m = RE_STRAT.match(line)
        if m:
            out[(m[1], m[2])] = dict(n=int(m[3]), mean=float(m[4]), lo=float(m[5]),
                                     hi=float(m[6]), holm=float(m[9]), verdict=m[10])
    return out


VC_STRATA = parse_strata(DL / VC_COMPS[0][2])
assert len(VC_STRATA) == 15, sorted(VC_STRATA)     # 5 metrics x 3 terciles of the move
DIAG = json.loads((DL / "diagnose_alift_seed0.json").read_text())
REG = {k: json.loads((DATA / f"vc_regcheck_{k}.json").read_text())["rows"]
       for k in ("identity", "ramp")}


def diag_stats():
    """The seed-0 decomposition, plus what the summary block does not hold."""
    R, s = DIAG["rows"], DIAG["summary"]
    n = len(R)
    col = lambda k: [r[k] for r in R]
    mean = lambda xs: sum(xs) / len(xs)
    dx, dy, yaw, mag = col("shift_dx"), col("shift_dy"), col("delta_yaw"), col("delta_mag")
    pk, ck, both = col("psnr_known"), col("coarse_psnr_known"), col("psnr_known_shift_colour")
    # Searches that hit the +-max_shift edge found no real optimum; keep them out of the
    # offset's size and direction (they stay in every PSNR above).
    inner = [i for i in range(n) if max(abs(dx[i]), abs(dy[i])) < s["max_shift"]]
    turned = [i for i in inner if abs(yaw[i]) >= 10 and dx[i] != 0]
    order = sorted(range(n), key=lambda i: mag[i])
    thirds = [order[:n // 3], order[n // 3:2 * n // 3], order[2 * n // 3:]]
    nccs = col("shift_ncc")
    pkn = s["psnr_known"]
    # The coarse render is common to both sides, so the method's known-pixel PSNR is
    # ViewCrafter's plus the seed-0 paired KEPT difference; likewise the whole band.
    m_known = pkn["output_vs_target"] + VC["m_v"]["seed"]["KEPT"]["per_seed"][0]
    m_all = s["psnr_all"]["output"] + VC["m_v"]["seed"]["psnr_all"]["per_seed"][0]
    return dict(
        n=n, s=s, coarse=pkn["coarse_input_vs_target"], vc=pkn["output_vs_target"],
        m_known=m_known, m_all=m_all,
        dy_pos=mean([d > 0 for d in dy]), dy_mean=mean([dy[i] for i in inner]),
        inner=len(inner) / n, yaw_agree=mean([(dx[i] > 0) == (yaw[i] > 0) for i in turned]),
        shift_thirds=[mean([math.hypot(dx[i], dy[i]) for i in t]) for t in thirds],
        below=mean([a < b for a, b in zip(pk, ck)]),
        below_both=mean([a < b for a, b in zip(both, ck)]),
        gap_both=mean([a - b for a, b in zip(both, ck)]),
        # What least squares alone gains, per image, at equal contrast and correlation r.
        ncc=mean(nccs), shrink=mean([10 * math.log10(2 / (1 + r)) for r in nccs]),
    )


DS = diag_stats()


def sa(k, row):
    r = LOGS[k]["seed"][row]
    return r


# ── hidden parts: compare_amodal outputs and absolute PSNR from eval files ─
def amodal(name):
    d = json.loads((DATA / f"{name}.json").read_text())
    return list(d["by_category"].values())[0]


EVAL = {split: {m: DL / f"eval_{split}_checkpoints_{n}.json" for m, n in
                (("cn", "cn_v4"), ("cn_alift", "cn_v4_alift"),
                 ("grounded", "comp_v4_parity_grounded"),
                 ("alift", "comp_v4_parity_grounded_alift"))}
        for split in ("val", "test")}


def psnr1(r, key):
    n, sse = r.get(f"{key}_px", 0), r.get(f"{key}_sse_model")
    if not n or sse is None or sse <= 0:
        return None
    return 10.0 * math.log10(255.0 ** 2 / (sse / (3.0 * n)))


def absolutes(split):
    runs = {m: {(r["sample"], r["instance_id"]): r for r in json.loads(p.read_text())["records"]}
            for m, p in EVAL[split].items()}
    keys = sorted(set.intersection(*(set(v) for v in runs.values())))
    first = runs["cn"]
    out = {}
    for cat in ("all", "person", "vehicle"):
        for part in ("observed", "occluded", "unseen"):
            ks = [k for k in keys if (cat == "all" or first[k].get("category") == cat)
                  and all(psnr1(r[k], part) is not None for r in runs.values())]
            row = {"n": len(ks)}
            for m, r in runs.items():
                mean = sum(psnr1(r[k], part) for k in ks) / max(len(ks), 1)
                sse = sum(r[k][f"{part}_sse_model"] for k in ks)
                px = sum(r[k][f"{part}_px"] for k in ks)
                pooled = 10 * math.log10(255.0 ** 2 / (sse / (3.0 * px))) if px else float("nan")
                row[m] = (mean, pooled)
            out[(cat, part)] = row
    return out, len(keys)


ABS = {s: absolutes(s) for s in ("val", "test")}

# ── document ───────────────────────────────────────────────────────────────
story = []
W = letter[0] - 1.5 * inch

story += [
    P("SceneLift — Results Record", "title"),
    P("Every result collected through 28 October 2026, for thesis writing. "
      "Single-image novel view synthesis of crowded CARLA street scenes: the compositional "
      "(object-centric) refiner against a ControlNet baseline, each with and without the "
      "amodal person completer, and against ViewCrafter run zero-shot.", "subtitle"),
]

story.append(P("How to read this record", "h2"))
story += bullets([
    "Every difference is <b>A minus B</b>, paired on the same images (and, per actor, on the same "
    "actor). PSNR differences are in dB. Positive means A is better for every row, including "
    "the perceptual ones, which are negated VGG-feature distances.",
    "Brackets are 95% confidence intervals. <b>Bold</b> marks an interval that excludes zero.",
    "Per-actor intervals resample whole frames: actors in one image share its camera move and "
    "noise draw.",
    "Town05 (test) provenance intervals are <b>seed-aware</b>: they include the variation "
    "between the three sampler seeds as well as between images (Section 6).",
    "“Method” is the compositional refiner with grounded actor tokens "
    "(compositional_parity_grounded). “Completer” is the amodal person completer "
    "f452519c34 applied before lifting.",
])

# ── 1. summary ─────────────────────────────────────────────────────────────
story.append(P("1. Summary of findings", "h1"))
g, a = LOGS["g_c"]["seed"], LOGS["a_ca"]["seed"]
story += bullets([
    "<b>Main claim, held out:</b> on the unseen test town (Town05), the method beats ControlNet "
    f"per actor in both arms of the 2×2: {f(g['actor psnr_model all']['mean'])} dB without the "
    f"completer and {f(a['actor psnr_model all']['mean'])} dB with it. On people the gains are "
    f"{f(g['actor psnr_model person']['mean'])} / {f(a['actor psnr_model person']['mean'])}; on "
    f"heavily occluded actors {f(g['actor psnr_model heavily_occluded']['mean'])} / "
    f"{f(a['actor psnr_model heavily_occluded']['mean'])}. It is also better perceptually. All "
    "of these intervals exclude zero after counting seed variation. They repeat the val result "
    "(+0.23 / +0.22 per actor).",
    "<b>Whole image:</b> only the with-completer comparison wins "
    f"({est(a['psnr_all']['mean'], a['psnr_all']['lo'], a['psnr_all']['hi'])} dB). Without the "
    f"completer the estimate is {f(g['psnr_all']['mean'])} dB but the seed-aware interval "
    f"{ci(g['psnr_all']['lo'], g['psnr_all']['hi'])} includes zero. The perceptual score on "
    "uncovered regions ties everywhere.",
    "<b>Completer:</b> strong on val (+0.77 / +0.79 dB per hidden person part on ControlNet / "
    "the method). On test the declared hidden-person row is +0.35 dB for both refiners and not "
    "significant (133 parts vs 256 on val). Pooled over hidden person pixels, it still adds "
    "+1.86 dB to both, as on val. It has no whole-image or per-actor effect, except costing "
    "ControlNet 0.08 dB per person (stable across seeds).",
    "<b>Method on hidden parts:</b> +0.31 dB on hidden person parts on test (not significant), "
    "against +0.36 / +0.38 on val (significant). Pooled over people and vehicles, it is "
    "+0.36 / +0.37 dB on test, and significant.",
    "<b>External baseline:</b> ViewCrafter, run zero-shot on our own coarse renders "
    f"({DS['n']} Town05 images, {VC['m_v']['act'][('psnr_model', 'all')]['n']} actors on a 16:9 "
    "band, three seeds), trails the method by "
    f"{f(VC['m_v']['seed']['actor psnr_model all']['mean'], 2, False)} dB per actor and "
    f"{f(VC['m_v']['seed']['psnr_all']['mean'], 2, False)} dB on the whole image, and ControlNet "
    "by almost as much. A diagnostic shows the comparison is aligned and the gap is mostly not colour or "
    f"misalignment: on the pixels it was given, ViewCrafter scores {f(DS['vc'] - DS['coarse'])} dB "
    f"against a copy of its own input, while the method scores {f(DS['m_known'] - DS['coarse'])} dB. "
    "It is not trained on CARLA, so part of the gap is the domain (Section 5).",
    "<b>Methodology finding:</b> every image in an evaluation pass starts from the same noise "
    "latent, so a seed shifts a whole run at once. Whole-image differences moved by up to "
    "0.23 dB between seeds; per-actor differences moved by under 0.04 dB. Single-seed "
    "whole-image intervals are therefore too narrow. This applies to all val whole-image "
    "numbers, which are single-seed.",
    "A val-only limitation (the method's perceptual edge on uncovered regions shrinking with "
    "the turn angle) did not repeat on test.",
])

# ── 2. setup ───────────────────────────────────────────────────────────────
story.append(P("2. Setup", "h1"))
story.append(P("2.1 Pipeline", "h2"))
story.append(P(
    "A geometry front-end lifts the source photo into 3D. It uses depth and segmentation, "
    "person billboards and vehicle box meshes, then z-buffer splats them into the target "
    "camera. This gives a <i>coarse render</i> and a hole mask. A refiner on frozen Stable "
    "Diffusion 1.5 turns the coarse render into the final view. The baseline refiner is a "
    "ControlNet. The method is the compositional refiner: per-actor tokens through a "
    "SceneComposer, grounded to each actor's target-view region. The amodal completer "
    "optionally completes each person's hidden body before lifting, so a camera move that "
    "uncovers it renders a person rather than a hole."))

story.append(P("2.2 Data", "h2"))
story.append(table([
    ["Dataset", "Size", "Train", "Val", "Test"],
    ["carla_data_v4 (provenance eval)", "15,045 pairs", "Town01, 03, 04, 10HD",
     "Town02: 792 images, 2,962 actors", "Town05: 1,280 images, ~3,200 actors in 1,253 frames"],
    ["carla_data_amodal (hidden-part eval)", "8,300 pairs", "completer training",
     "Town02: 3,781 actors in 778 frames", "Town05: 3,847 actors in 1,066 frames"],
], [1.55 * inch, 0.8 * inch, 1.1 * inch, 1.45 * inch, 2.1 * inch]))
story.append(P("Town05 was used for nothing before the test runs: no training, no model "
               "selection and no completer training. Images are 512×512, horizontal FOV 70°.",
               "small"))

story.append(P("2.3 The four final models", "h2"))
story.append(table([
    ["Name in results", "Refiner", "Completer", "Checkpoint dir (epoch 100, EMA)", "Training"],
    ["controlnet", "ControlNet", "–", "checkpoints_cn_v4", "–"],
    ["controlnet_alift", "ControlNet", "f452519c34", "checkpoints_cn_v4_alift",
     "66600678: 100 epochs, 10.5 min/epoch"],
    ["compositional_parity_grounded", "Method", "–", "checkpoints_comp_v4_parity_grounded",
     "RECIPE=parity, GROUNDED=1"],
    ["compositional_parity_grounded_alift", "Method", "f452519c34",
     "checkpoints_comp_v4_parity_grounded_alift", "66434703: 100 epochs, 27.7 h"],
], [1.95 * inch, 0.75 * inch, 0.75 * inch, 2.45 * inch, 1.1 * inch]))
story.append(P(
    "Method recipe (parity + grounded): LoRA rank 128 with the U-Net up-blocks unfrozen, EMA "
    "0.9995, batch 12, learning rate 1.5e-4, CFG null image, padded actor slots masked, grounded "
    "actor tokens (2×2 grid, up to 24 actors). Sampling for every result: guidance 3.0, 30 steps, "
    "known-region blend off, EMA weights. The completer was checked in job 66418717: hidden-part "
    "IoU 0.69 on val.", "small"))

# ── 3. protocol ────────────────────────────────────────────────────────────
story.append(P("3. Evaluation protocol", "h1"))
story.append(P("3.1 Metrics", "h2"))
story.append(table([
    ["Metric", "What it measures"],
    ["psnr_all", "Whole-image PSNR against the real target view."],
    ["psnr_disocc / D-LIFT", "PSNR on uncovered (disoccluded) pixels; D-LIFT is that minus the "
     "coarse render's."],
    ["percep_disocc / P-LIFT", "Perceptual score (negated VGG-feature distance) on uncovered pixels; "
     "P-LIFT is the gain over the coarse render. Split into P-LIFT_out (beyond the source frame) "
     "and P-LIFT_in (hidden inside it)."],
    ["KEPT", "PSNR on pixels the coarse render already had, minus the coarse render's: does the "
     "model keep what it was given?"],
    ["per-actor psnr_model / percep_model", "Each actor's own PSNR / perceptual score in the "
     "target view, paired by (image, instance id). Strata: all, person, vehicle, heavily occluded "
     "(target visibility ≤ median), mostly visible, source-occluded / source-visible, move type."],
    ["hidden parts (eval_amodal)", "Each actor's target pixels split using amodal ground truth: "
     "<i>observed</i> (visible in the source), <i>occluded</i> (in the source but behind another "
     "object), <i>unseen</i> (never visible, e.g. the far side). Scored per actor part (paired) "
     "and pooled over pixels."],
], [1.9 * inch, 5.1 * inch]))
story.append(P(
    "Rows that compare a model with its <i>own</i> coarse render (the *-LIFT rows, KEPT, "
    "per-actor *_lift) are not A-minus-B when the two models have different front-ends, "
    "i.e. with vs without the completer. For those comparisons use psnr_all, percep_disocc "
    "and per-actor psnr_model / percep_model. percep_disocc is also not exactly like for like "
    "there, because the completer shrinks the hole mask.", "small"))

story.append(P("3.2 Statistics", "h2"))
story += bullets([
    "Paired bootstrap (5,000 draws) on per-image differences. Per-actor rows use a frame-cluster "
    "bootstrap (design effects 1.0–1.5). Strata verdicts are Holm-corrected within each metric.",
    "Seed-aware intervals for merged roots: var(mean) = image SE² + seed SD² / K, with a t "
    "quantile at the Welch–Satterthwaite df (Section 6).",
    "Every compare reports Cohen's d, win rate, median and the minimum detectable effect. "
    "Turn-angle trends use the slope of the paired difference.",
])
story.append(P("3.3 Test plan, declared before any test result (27 Oct 2026)", "h2"))
story.append(P(
    "Recorded in the pipeline2_provenance.sbatch comments. Four models at epoch 100 (latest, no "
    "selection on test). Three seeds (EVAL_SEED 0/1/2), one job each scoring all four, merged "
    "into test_seeds3. <b>Headline rows:</b> per-actor psnr_model and percep_model (all, person, "
    "heavily occluded); whole-image psnr_all and percep_disocc; hidden person parts "
    "(person/occluded) from one eval_amodal run. Everything else secondary; nothing tuned on "
    "test. <b>Added after the results:</b> the seed-aware intervals. Same rows and data; only the "
    "intervals widen. The final-vs-original hidden-part comparison was also run after seeing "
    "the others."))

# ── 4. test results ────────────────────────────────────────────────────────
story.append(P("4. Test town (Town05): final results", "h1"))
story.append(P(
    "Seed jobs 66669833, 66669873 and 66669875, merged over seeds 0, 1 and 2. 1,280 images; "
    "3,196 actors in 1,253 frames (3,201 when both models use the completer); 1,071 people; "
    "1,599 heavily occluded actors. Intervals below are seed-aware."))

ORDER = ["a_ca", "g_c", "a_c", "ca_c", "a_g"]
rows = [["Comparison (A − B)", "All actors", "People", "Heavily occluded", "Win / d (all)"]]
for k in ORDER:
    s = LOGS[k]["seed"]
    act = LOGS[k]["act"][("psnr_model", "all")]
    rows.append([LABEL[k]] + [est(s[f"actor psnr_model {st}"]["mean"], s[f"actor psnr_model {st}"]["lo"],
                                  s[f"actor psnr_model {st}"]["hi"])
                              for st in ("all", "person", "heavily_occluded")]
                + [f"{act['win']}% / {f(act['d'])}"])
story.append(captioned("Table 1. Per-actor PSNR (dB), seed-aware 95% CI", table(
    rows, [2.2 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.05 * inch])))

rows = [["Comparison (A − B)", "All actors", "People", "Heavily occluded"]]
for k in ORDER:
    s = LOGS[k]["seed"]
    rows.append([LABEL[k]] + [est(s[f"actor percep_model {st}"]["mean"],
                                  s[f"actor percep_model {st}"]["lo"],
                                  s[f"actor percep_model {st}"]["hi"], 4)
                              for st in ("all", "person", "heavily_occluded")])
story.append(captioned("Table 2. Per-actor perceptual score (negated VGG distance; higher is "
                       "better), seed-aware 95% CI", table(
                           rows, [2.2 * inch, 1.6 * inch, 1.6 * inch, 1.6 * inch])))

rows = [["Comparison (A − B)", "Whole-image PSNR (dB)", "Image-only CI (too narrow)",
         "Perceptual, uncovered regions"]]
for k in ORDER:
    s, h = LOGS[k]["seed"], LOGS[k]["head"]
    rows.append([LABEL[k], est(s["psnr_all"]["mean"], s["psnr_all"]["lo"], s["psnr_all"]["hi"]),
                 ci(h["psnr_all"]["lo"], h["psnr_all"]["hi"]),
                 est(s["percep_disocc"]["mean"], s["percep_disocc"]["lo"],
                     s["percep_disocc"]["hi"], 4)])
story.append(captioned("Table 3. Whole image, seed-aware 95% CI", table(
    rows, [2.2 * inch, 1.6 * inch, 1.5 * inch, 1.7 * inch]),
    "The image-only column is the interval from resampling images with the seed held fixed. "
    "It excludes zero for four of the five comparisons; once seed variation is counted, only "
    "the with-completer method comparison does. For the two completer rows the perceptual "
    "score covers slightly different pixels per model (the completer shrinks the hole mask)."))

story.append(P("4.1 Secondary rows", "h2"))
g_s, a_s = LOGS["g_c"]["seed"], LOGS["a_ca"]["seed"]
sl_g, sl_a = LOGS["g_c"]["slope"], LOGS["a_ca"]["slope"]
story += bullets([
    "<b>KEPT</b> (same front-end only): the method keeps the visible scene closer to the photo "
    f"than ControlNet. Without the completer {est(g_s['KEPT']['mean'], g_s['KEPT']['lo'], g_s['KEPT']['hi'])} "
    f"dB; with it {est(a_s['KEPT']['mean'], a_s['KEPT']['lo'], a_s['KEPT']['hi'])} dB.",
    "<b>P-LIFT_in</b> (hidden inside the frame), without the completer: "
    f"{est(g_s['P-LIFT_in']['mean'], g_s['P-LIFT_in']['lo'], g_s['P-LIFT_in']['hi'], 4)}. With "
    f"the completer: {est(a_s['P-LIFT_in']['mean'], a_s['P-LIFT_in']['lo'], a_s['P-LIFT_in']['hi'], 4)}.",
    "<b>Turn-angle trends</b> (image-level only, per 10°). Without the completer the method's "
    f"whole-image advantage grows with the turn: {est(sl_g['psnr_all']['slope'], sl_g['psnr_all']['lo'], sl_g['psnr_all']['hi'], 3)}; "
    f"so does KEPT: {est(sl_g['KEPT']['slope'], sl_g['KEPT']['lo'], sl_g['KEPT']['hi'], 3)}. "
    "With the completer, no trend is significant. The val trend in P-LIFT (−0.003 per 10°) "
    f"did not repeat: {est(sl_a['P-LIFT']['slope'], sl_a['P-LIFT']['lo'], sl_a['P-LIFT']['hi'], 4)}.",
    "<b>Completer on ControlNet</b> costs people "
    f"{est(LOGS['ca_c']['seed']['actor psnr_model person']['mean'], LOGS['ca_c']['seed']['actor psnr_model person']['lo'], LOGS['ca_c']['seed']['actor psnr_model person']['hi'])} dB "
    "per actor, almost identically in each seed "
    f"({', '.join(f(x, 3) for x in LOGS['ca_c']['seed']['actor psnr_model person']['per_seed'])}). "
    "Mostly these are people already visible in the source "
    f"({est(LOGS['ca_c']['seed']['actor psnr_model src_visible']['mean'], LOGS['ca_c']['seed']['actor psnr_model src_visible']['lo'], LOGS['ca_c']['seed']['actor psnr_model src_visible']['hi'])} on source-visible actors).",
])

# hidden parts
HP = [("method_with_completer", "Method − ControlNet, both with completer"),
      ("method_no_completer", "Method − ControlNet, no completer"),
      ("final_vs_original", "Final model − original ControlNet †"),
      ("completer_on_cn", "Completer added to ControlNet"),
      ("completer_on_method", "Completer added to the method")]
rows = [["Comparison (A − B)", "Town05 person / occluded", "Val person / occluded",
         "Town05 all actors / occluded"]]
for key, lab in HP:
    t, v = amodal(f"test_{key}"), amodal(f"val_{key}")
    tp, vp, ta = t["person"]["occluded"], v["person"]["occluded"], t["all"]["occluded"]
    rows.append([lab, est(tp["psnr_diff"], *tp["psnr_ci"]), est(vp["psnr_diff"], *vp["psnr_ci"]),
                 est(ta["psnr_diff"], *ta["psnr_ci"])])
tp0 = amodal("test_method_with_completer")["person"]["occluded"]
vp0 = amodal("val_method_with_completer")["person"]["occluded"]
ta0 = amodal("test_method_with_completer")["all"]["occluded"]
story.append(captioned("Table 4. Hidden parts, paired per actor part (dB), frame-cluster 95% CI",
                       table(rows, [2.2 * inch, 1.6 * inch, 1.6 * inch, 1.6 * inch]),
                       f"Town05 person/occluded: {tp0['n_psnr']} parts in {tp0['n_frames']} images; "
                       f"val: {vp0['n_psnr']} in {vp0['n_frames']}; Town05 all/occluded: "
                       f"{ta0['n_psnr']} in {ta0['n_frames']}. The person/occluded row was declared "
                       "in advance; the all-actor row is secondary. † Run after seeing the others. "
                       "This eval used one seed and has no seed option, so its intervals exclude "
                       "seed variation.",
                       head=P("4.2 Hidden parts (eval_amodal, one seed)", "h2")))

pooled_rows = [["Hidden person parts, pooled PSNR (dB)", "No completer", "With completer",
                "Completer adds"]]
for split, lab in (("val", "Val (Town02)"), ("test", "Town05")):
    ab, _n = ABS[split]
    r = ab[("person", "occluded")]
    for m0, m1, name in (("cn", "cn_alift", "ControlNet"), ("grounded", "alift", "Method")):
        pooled_rows.append([f"{lab}: {name}", f(r[m0][1], 2, False), f(r[m1][1], 2, False),
                            f(r[m1][1] - r[m0][1])])
story.append(captioned("Table 5. The 2×2 on hidden person parts, pooled over pixels",
                       table(pooled_rows, [2.6 * inch, 1.4 * inch, 1.4 * inch, 1.6 * inch]),
                       "Descriptive (pixel-weighted, no interval). On val the coarse render was "
                       "12.67 dB without the completer and 15.19 with it (check job 66418717). "
                       "The completer's pooled gain repeats on Town05; its per-person mean "
                       "(Table 4) halves, so the gain is concentrated in people with large hidden "
                       "areas."))

for split, lab in (("test", "Town05"), ("val", "val (Town02)")):
    ab, n_act = ABS[split]
    rows = [["Category / part", "n parts", "ControlNet", "ControlNet + completer", "Method",
             "Method + completer"]]
    for cat in ("person", "vehicle", "all"):
        for part in ("observed", "occluded", "unseen"):
            r = ab[(cat, part)]
            rows.append([f"{cat} / {part}", f"{r['n']:,}"]
                        + [f"{f(r[m][0], 2, False)} / {f(r[m][1], 2, False)}"
                           for m in ("cn", "cn_alift", "grounded", "alift")])
    story.append(captioned(
        f"Table {6 if split == 'test' else 7}. Absolute hidden-part PSNR, {lab}: "
        "mean of per-actor PSNR / pooled PSNR (dB)",
        table(rows, [1.35 * inch, 0.65 * inch, 1.2 * inch, 1.35 * inch, 1.2 * inch, 1.25 * inch]),
        f"{n_act:,} actors present in all four runs. Mean-of-actors is what the paired "
        "differences in Table 4 average; pooled weights large actors more."))

story.append(P("4.3 Scorecard against the declared headline rows", "h2"))
sc = [["Declared row", "Method − CN, with completer", "Method − CN, no completer",
       "Final − original CN"]]


def mark(k, row):
    r = LOGS[k]["seed"][row]
    if r["lo"] > 0:
        return "<b>win</b>"
    if r["hi"] < 0:
        return "loss"
    return "tie"


for row, lab in (("actor psnr_model all", "Per-actor PSNR, all"),
                 ("actor psnr_model person", "Per-actor PSNR, people"),
                 ("actor psnr_model heavily_occluded", "Per-actor PSNR, heavily occluded"),
                 ("actor percep_model all", "Per-actor perceptual, all"),
                 ("actor percep_model person", "Per-actor perceptual, people"),
                 ("actor percep_model heavily_occluded", "Per-actor perceptual, heavily occluded"),
                 ("psnr_all", "Whole-image PSNR"),
                 ("percep_disocc", "Perceptual, uncovered regions")):
    sc.append([lab, mark("a_ca", row), mark("g_c", row), mark("a_c", row)])


def hmark(key):
    o = amodal(f"test_{key}")["person"]["occluded"]
    return "<b>win</b>" if o["psnr_ci"][0] > 0 else "n.s."


sc.append(["Hidden person parts", hmark("method_with_completer"), hmark("method_no_completer"),
           hmark("final_vs_original") + " †"])
wins = [sum("win" in r[c] for r in sc[1:]) for c in (1, 2, 3)]
sc.append(["Wins out of 9", f"<b>{wins[0]}</b>", f"<b>{wins[1]}</b>", f"<b>{wins[2]}</b>"])
story.append(captioned("Table 8. Declared rows, Town05", table(
    sc, [2.4 * inch, 1.6 * inch, 1.6 * inch, 1.4 * inch]),
    "† The final-vs-original hidden-part comparison was not in the declared plan."))

# ── 5. ViewCrafter ─────────────────────────────────────────────────────────
mv, cv = VC["m_v"]["seed"], VC["c_v"]["seed"]
n_of = lambda st: VC["m_v"]["act"][("psnr_model", st)]["n"]
story.append(P("5. External baseline: ViewCrafter, zero-shot", "h1"))
story.append(P(
    "ViewCrafter (ViewCrafter_25, 576×1024) is a video-diffusion novel-view model. It was run as a "
    "refiner on <i>our</i> coarse renders: the 25-frame camera path from the photo to the target, "
    "rendered by our front-end with the completer, holes black. That skips its own DUSt3R "
    "point-cloud stage, so it receives exactly the geometry our refiners receive. Because it "
    "generates 16:9, every model is scored on the centred 16:9 band of the 512×512 frame (rows "
    "112–400): ViewCrafter gets that band upscaled 2×, and its last frame is area-downscaled back. "
    f"{DS['n']} Town05 images (select_seed 2026), {n_of('all')} actors wholly inside the band, "
    "seeds 0/1/2 for every model, merged into test_band_alift_seeds3; intervals are seed-aware. "
    "Score jobs 66804631, 66804633 and 66804635. ViewCrafter is not trained on CARLA: say so next "
    "to every number."))
story.append(P(
    "<b>Plan, declared 27 Oct 2026 before any ViewCrafter output</b> (pipeline2_viewcrafter.sbatch): "
    "this subset and band; ViewCrafter at its own defaults (50 DDIM steps, CFG 7.5, guidance "
    "rescale 0.7, eta 1.0); headline rows as in the test plan; primary comparison method − "
    "ViewCrafter, both with the completer front-end. <b>Added after the results:</b> the alignment "
    "and colour diagnostic (5.2). <b>Not run:</b> the same comparison with the plain front-end.",
    "small"))

story.append(P("5.1 Results", "h2"))
VC_ROWS = [("actor psnr_model all", f"Per-actor PSNR, all ({n_of('all')})", 2),
           ("actor psnr_model person", f"Per-actor PSNR, people ({n_of('person')})", 2),
           ("actor psnr_model heavily_occluded",
            f"Per-actor PSNR, heavily occluded ({n_of('heavily_occluded')})", 2),
           ("actor percep_model all", "Per-actor perceptual, all", 4),
           ("actor percep_model person", "Per-actor perceptual, people", 4),
           ("actor percep_model heavily_occluded", "Per-actor perceptual, heavily occluded", 4),
           ("psnr_all", "Whole-image PSNR", 2),
           ("percep_disocc", "Perceptual, uncovered regions", 4),
           ("D-LIFT", "PSNR gain on uncovered regions (D-LIFT) ‡", 2),
           ("KEPT", "KEPT: pixels the coarse render had ‡", 2)]
rows = [["Row (A − B)", "Method − ViewCrafter", "ControlNet + completer − ViewCrafter",
         "Method − ControlNet + completer, this subset"]]
for key, lab, nd in VC_ROWS:
    a, b = mv[key], cv[key]
    rows.append([lab, est(a["mean"], a["lo"], a["hi"], nd), est(b["mean"], b["lo"], b["hi"], nd),
                 f(a["mean"] - b["mean"], nd)])
act_all = VC["m_v"]["act"][("psnr_model", "all")]
story.append(captioned(
    "Table 9. ViewCrafter on the Town05 band, seed-aware 95% CI", table(
        rows, [2.35 * inch, 1.55 * inch, 1.55 * inch, 1.55 * inch]),
    "The first eight rows are the declared headline rows. ‡ Secondary; valid here because all "
    "three models share the completer front-end. The last column is the difference of the first "
    "two means (same images and actors), so it has no interval; on the full test the same "
    f"comparison is {f(LOGS['a_ca']['seed']['actor psnr_model all']['mean'])} per actor and "
    f"{f(LOGS['a_ca']['seed']['psnr_all']['mean'])} whole image. The method beats ViewCrafter on "
    f"{act_all['win']}% of actors and, on KEPT, in {VC['m_v']['head']['KEPT']['win']:.0f}% of "
    "images."))

TERC = (("Small", "small_delta"), ("Mid", "mid_delta"), ("Large", "large_delta"))
rows = [["Method − ViewCrafter"]
        + [f"{lab} move (n = {VC_STRATA[('psnr_all', st)]['n']})" for lab, st in TERC]
        + ["Slope per 10° of move"]]
for met, lab, nd in (("psnr_all", "Whole-image PSNR", 2), ("D-LIFT", "PSNR on uncovered regions", 2),
                     ("P-LIFT", "Perceptual on uncovered regions", 3), ("KEPT", "KEPT", 2)):
    sl = VC["m_v"]["slope"][met]
    rows.append([lab] + [est(VC_STRATA[(met, st)]["mean"], VC_STRATA[(met, st)]["lo"],
                             VC_STRATA[(met, st)]["hi"], nd) for _lab, st in TERC]
                + [est(sl["slope"], sl["lo"], sl["hi"], 3)])
n_sig = sum(VC_STRATA[(met, st)]["verdict"] == "A wins"
            for met in ("psnr_all", "D-LIFT", "P-LIFT", "KEPT") for _lab, st in TERC)
story.append(captioned(
    "Table 10. Method − ViewCrafter by size of camera move, image-level 95% CI", table(
        rows, [1.9 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.35 * inch]),
    "Terciles of the camera move. Image bootstrap with the seed held fixed, Holm-corrected within "
    f"each metric: {n_sig} of the 12 cells stay significant. Slope: the paired difference "
    "regressed on the size of the move."))
sl = VC["m_v"]["slope"]
lg = lambda met: VC_STRATA[(met, "large_delta")]["mean"]
assert all(mv[key]["lo"] > 0 for key, _lab, _nd in VC_ROWS[:8])    # the sentence below
story += bullets([
    "<b>Every declared row is a clear win</b> for the method. ControlNet with the completer is "
    "almost as far ahead, so the method − ControlNet gap on this subset matches the full test.",
    f"<b>The lead shrinks as the move grows</b> on the whole image ({f(sl['psnr_all']['slope'])} dB "
    f"per 10°) and on uncovered regions ({f(sl['D-LIFT']['slope'])}), while the KEPT lead grows "
    f"({f(sl['KEPT']['slope'])}). ViewCrafter's video prior fills uncovered regions relatively "
    "better at large moves, though the method still leads on the largest third "
    f"({f(lg('psnr_all'))} dB whole image, {f(lg('D-LIFT'))} uncovered).",
])

story.append(P("5.2 Is the gap real? Alignment and colour diagnostic", "h2"))
story.append(P(
    f"ViewCrafter lost KEPT, the pixels its own input already had, by {f(mv['KEPT']['mean'])} dB, "
    f"in {VC['m_v']['head']['KEPT']['win']:.0f}% of images. A gap that uniform could come from a "
    "misaligned comparison rather than the model, so diagnose_external (job 66875308, seed 0) "
    "splits ViewCrafter's deficit on the band's known pixels into spatial shift (the best integer "
    "shift within ±8 px, by NCC), frame lag (which input frame the output matches best), colour (a "
    "per-channel gain and offset fitted to the target) and the rest."))
s_d = DS["s"]
pkn = s_d["psnr_known"]
ind = "&nbsp;&nbsp;&nbsp;… "
rows = [["Scored on the band's known pixels, seed 0", "PSNR vs target (dB)", "Difference (dB)"],
        ["Our coarse render: ViewCrafter's input, and the method's", f(DS["coarse"], 2, False),
         "what copying the input scores"],
        ["ViewCrafter output", f(DS["vc"], 2, False), f"{f(DS['vc'] - DS['coarse'])} vs its input"],
        [ind + "best shift undone", f(pkn["after_shift"], 2, False),
         f(pkn["after_shift"] - DS["vc"])],
        [ind + "per-image colour fit (upper bound)", f(pkn["after_colour"], 2, False),
         f(pkn["after_colour"] - DS["vc"])],
        [ind + "both", f(pkn["after_shift_and_colour"], 2, False),
         f"{f(pkn['after_shift_and_colour'] - DS['vc'])}; still {f(DS['gap_both'])} vs its input"],
        ["Method (compositional_parity_grounded_alift) †", f(DS["m_known"], 2, False),
         f"{f(DS['m_known'] - DS['coarse'])} vs its input"]]
story.append(captioned(
    "Table 11. Where ViewCrafter's KEPT deficit comes from", table(
        rows, [3.2 * inch, 1.3 * inch, 2.5 * inch]),
    "† ViewCrafter's value plus the seed-0 paired KEPT difference "
    f"({f(mv['KEPT']['per_seed'][0])}); the coarse render is common to both, so it cancels. Whole "
    f"band, all pixels: ViewCrafter {f(s_d['psnr_all']['output'], 2, False)}, colour-fitted "
    f"{f(s_d['psnr_all']['after_colour'], 2, False)}, method {f(DS['m_all'], 2, False)}."))
ri, rr = REG["identity"], REG["ramp"]
assert all((r["shift_dx"], r["shift_dy"]) == (0, 0) for r in ri + rr)
fr = s_d["frame"]
gains = " / ".join(f"{g:.2f}" for g in s_d["colour"]["mean_gain_rgb"])
offs = " / ".join(f(o, 0) for o in s_d["colour"]["mean_offset_rgb"])
story += bullets([
    "<b>The comparison is aligned.</b> An “external model” that returns its own last input frame, "
    "run through the same export and scoring code (a local test on the synthetic scene), comes back "
    f"with zero shift and {min(r['psnr_known_vs_input'] for r in ri):.0f} dB against its input. A "
    "haze-like vertical brightness ramp added to that frame does not move the shift search either.",
    "<b>ViewCrafter's own outputs are slightly displaced.</b> The best shift is zero in "
    f"{s_d['shift']['frac_zero']:.0%} of images and within 1 px in "
    f"{s_d['shift']['frac_within_1px']:.0%}. Outputs sit low on {DS['dy_pos']:.0%} of images, by "
    f"about {DS['dy_mean']:.1f} band px (mean over the {DS['inner']:.0%} of searches inside the "
    "±8 px limit), about the same at every pitch (every test move pitches down), and lag in the "
    f"turn direction: the shift's sign follows the yaw in {DS['yaw_agree']:.0%} of "
    f"non-zero shifts, and the mean shift grows from {DS['shift_thirds'][0]:.1f} to "
    f"{DS['shift_thirds'][2]:.1f} px from the smallest to the largest third of moves. Undoing it "
    f"gains {f(pkn['after_shift'] - DS['vc'])} dB. The frame check (the target frame matches best "
    f"in {fr['frac_target_frame_best']:.0%}, one frame earlier in "
    f"{fr['best_offset_counts'].get('-1', 0) / DS['n']:.0%}) reflects the same offset; an "
    "off-by-one would hit nearly every image.",
    f"<b>Colour is worth at most {f(pkn['after_colour'] - DS['vc'])} dB</b> "
    f"({f(s_d['psnr_all']['after_colour'] - s_d['psnr_all']['output'])} on the whole band). The "
    "fit is in-sample, and least squares shrinks any imperfect image toward its mean: at the "
    f"observed correlation (NCC {DS['ncc']:.2f}) that alone is worth about {DS['shrink']:.1f} dB, so "
    f"a real colour or contrast mismatch accounts for less. Mean gains r/g/b {gains}, offsets "
    f"{offs}. Some outputs are visibly hazier (Figure 1).",
    "<b>ViewCrafter redraws what it was given.</b> It scores below a copy of its own input on "
    f"{DS['below']:.0%} of images ({f(DS['vc'] - DS['coarse'])} dB on average), and is still below "
    f"on {DS['below_both']:.0%} after both corrections ({f(DS['gap_both'])} dB).",
    "<b>The other half of the gap is our refiner.</b> The method scores "
    f"{f(DS['m_known'] - DS['coarse'])} dB against its input on the same pixels: trained on CARLA, "
    "it corrects the coarse render's errors on visible pixels, which a zero-shot model cannot. So "
    f"about half of the {f(mv['KEPT']['mean'], 1, False)} dB KEPT gap is that in-domain advantage "
    "and half is ViewCrafter falling below its input.",
    "<b>Even granting ViewCrafter the best shift and an oracle colour fit,</b> the method leads by "
    f"{f(DS['m_known'] - pkn['after_shift_and_colour'], 1, False)} dB on known pixels and by "
    f"{f(DS['m_all'] - s_d['psnr_all']['after_colour'], 1, False)} dB on the whole band (seed 0; "
    "the whole-band figure grants the colour fit only).",
    "Seeds 1 and 2 were not diagnosed: the KEPT gap is "
    f"{' / '.join(f(x) for x in mv['KEPT']['per_seed'])} dB across seeds 0 / 1 / 2.",
])
quote = Table([[P(
    "ViewCrafter is applied zero-shot. A diagnostic on its seed-0 outputs shows the comparison is "
    "correctly aligned and that its deficit on visible pixels is not misalignment: undoing its "
    f"best shift recovers {f(pkn['after_shift'] - DS['vc'], 1, False)} dB and a per-image colour "
    f"fit at most {f(pkn['after_colour'] - DS['vc'], 1, False)} dB. On those pixels ViewCrafter "
    f"scores {f(DS['coarse'] - DS['vc'], 1, False)} dB below a copy of its own input, while our "
    f"refiner scores {f(DS['m_known'] - DS['coarse'], 1, False)} dB above it.")]], colWidths=[W])
quote.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), HEAD),
                           ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
story.append(KeepTogether([P("Wording for the thesis", "cap"), quote]))
grid = DATA / "vc_diag_grid.jpg"
gw, gh = ImageReader(str(grid)).getSize()
story.append(KeepTogether([
    Spacer(1, 8), Image(str(grid), width=W, height=W * gh / gw), Spacer(1, 3),
    P("Figure 1. The diagnostic grid, seed 0: six of the 100 images, from the smallest to the "
      "largest camera move. Columns: source photo; coarse input (holes black); ViewCrafter's output, "
      "area-downscaled to the band; target; |output − target| ×4.", "small")]))

# ── 6. seed variation ──────────────────────────────────────────────────────
story.append(P("6. Seed variation: a methodological finding", "h1"))
story.append(P(
    "generate_view_full seeds a fresh noise generator with the run's seed for every image, so "
    "every image in one evaluation pass starts from the same initial latent. A seed is therefore "
    "one draw that shifts the whole run. The image bootstrap, which resamples images with that "
    "draw held fixed, cannot see it. Re-reading each seed's own pass shows how large it is: "
    "whole-image differences are dominated by it, per-actor differences hardly at all. eval_amodal "
    "uses seed 0 for every image too, so its seed component is unmeasured."))
rows = [["Comparison (A − B)", "Whole-image PSNR: seeds 0 / 1 / 2", "SD", "Seed share",
         "Per-actor PSNR: seeds 0 / 1 / 2", "SD", "Seed share"]]
for k in ORDER:
    w, ac = LOGS[k]["seed"]["psnr_all"], LOGS[k]["seed"]["actor psnr_model all"]
    rows.append([LABEL[k], " / ".join(f(x, 3) for x in w["per_seed"]), f(w["sd"], 3, False),
                 f"{w['share']}%", " / ".join(f(x, 3) for x in ac["per_seed"]),
                 f(ac["sd"], 3, False), f"{ac['share']}%"])
story.append(captioned("Table 12. Per-seed means and the seed share of the variance", table(
    rows, [1.85 * inch, 1.45 * inch, 0.45 * inch, 0.55 * inch, 1.45 * inch, 0.5 * inch, 0.55 * inch]),
    "Seed share = (seed SD² / K) / (image SE² + seed SD² / K). With K = 3 the seed SD is itself "
    "rough, so rows with a large seed share get wide intervals."))
story += bullets([
    "Seed 0 favoured the method over plain ControlNet on the whole image by roughly 0.15–0.2 dB "
    "more than seeds 1 and 2 did, so every comparison against plain ControlNet has a large seed "
    "share.",
    "Implication for the thesis: report whole-image results with seed-aware intervals or as "
    "multi-seed means. Do not quote single-seed whole-image differences, including all val "
    "ones, as significant. Per-actor results are robust.",
    "The compare tool now prints these intervals for any merged root (SEED-AWARE INTERVALS; JSON "
    "key seed_aware) and warns on single-seed roots.",
])

# ── 7. validation history ──────────────────────────────────────────────────
story.append(P("7. Validation town (Town02): development record", "h1"))
story.append(P(
    "All single-seed. Whole-image numbers carry the seed caveat of Section 6. Per-actor and "
    "hidden-part numbers use frame-cluster intervals. Transcribed from the RESULT notes in the "
    "sbatch files."))
story.append(captioned("Table 13. Recipe comparison against ControlNet (job 66304876; 792 images, "
                       "2,962 actors)", table([
                           ["Variant", "Whole PSNR", "D-LIFT", "Per actor", "People",
                            "Occluded actors"],
                           ["parity", "<b>+0.13</b>", "<b>+0.15</b>", "<b>+0.05</b>", "tie", "tie"],
                           ["parity_adrop", "<b>+0.16</b>", "<b>+0.17</b>", "<b>+0.05</b>", "tie",
                            "<b>+0.05</b>"],
                           ["parity_grounded (chosen)", "<b>+0.10</b>", "tie", "<b>+0.23</b>",
                            "<b>+0.20</b>", "<b>+0.21</b>"],
                           ["adrop_grounded", "tie", "tie", "<b>+0.20</b>", "<b>+0.20</b>",
                            "<b>+0.21</b>"],
                           ["no-token ablation", "tie", "tie", "tie", "<b>" + MINUS + "0.05</b>",
                            "tie"],
                       ], [1.9 * inch, 0.95 * inch, 0.85 * inch, 0.95 * inch, 0.85 * inch,
                           1.1 * inch]),
                       "Grounded tokens were the first variant to win on people, and beat plain "
                       "parity by +0.18 per actor. Actor tokens beat their no-token ablation by "
                       "+0.14 whole image and +0.08 per actor. Actor dropout added nothing. The "
                       "16-image in-training check ranked these variants the other way, so "
                       "decisions use full-val evaluations only."))

VAL = {k: (lambda o: f"{f(o['psnr_diff'])} {ci(*o['psnr_ci'])}")(
    amodal(f"val_{k}")["person"]["occluded"]) for k, _l in HP}
story.append(P("7.1 Amodal completer and the 2×2 on val", "h2"))
story += bullets([
    "<b>Completer check (66418717):</b> coarse render on hidden person parts 12.67 → 15.19 dB "
    "pooled, +1.15 dB per person [+0.89, +1.43] (100 better, 14 worse of 256). Where it paints, "
    "+1.1 to +4.7 dB. The 142 people it leaves alone are ~1% hidden (boundary slivers). Observed "
    "parts and all vehicle rows are unchanged.",
    "<b>Method + completer (run 66434703; evals 66548940 / 66548933):</b> hidden person parts "
    "13.98 → 15.74 dB pooled. Per person: " + VAL["completer_on_method"] + " over the method without the "
    "completer, " + VAL["final_vs_original"] + " over ControlNet. Where the completer painted (114 people): "
    "+1.93 [+1.39, +2.46], win 80%; where it didn't (142): −0.12, tie. Per actor vs ControlNet "
    "+0.24; whole image +0.04 (tie).",
    "<b>ControlNet + completer (train 66600678; eval 66639482):</b> 13.18 → 15.08 dB pooled. The "
    "completer adds " + VAL["completer_on_cn"] + " per person to ControlNet (+1.77 where it "
    "painted). The method adds " + VAL["method_with_completer"] + " over ControlNet with the "
    "completer on both (" + VAL["method_no_completer"] + " without). The two effects add. With the completer on both, the method also "
    "wins person observed +0.35, person unseen +0.34, vehicle observed +0.24, vehicle occluded "
    "+0.30.",
    "<b>Provenance with the completer on both (66659655):</b> method − ControlNet per actor "
    "+0.22 [+0.18, +0.27], people +0.24, heavily occluded +0.24, perceptual better in every "
    "stratum; whole image +0.05 (tie). Completer on ControlNet: per actor and whole image tie; "
    "percep_disocc −0.0045 (d −0.09) over a hole mask the completer shrinks. P-LIFT difference "
    "slope −0.003 per 10° (significant on val; not on test).",
])

story.append(P("7.2 What did not work", "h2"))
story += bullets([
    "<b>Amodal token stream</b> (66229640, AMODAL=1): the 16-image check fell to 16.41 dB, level "
    "with the coarse render, with the amodal target taking ~72% of the gradient. The amodal "
    "eval (66304865) against the cap backbone: observed −1.67, occluded −1.27, unseen −1.28 dB. "
    "A probe showed the hidden appearance did reach the actor code (hidden L1 22.8 vs 26.0 for "
    "a random encoder), but the image model did not render it. Replaced by the completer "
    "front-end.",
    "<b>amodal_cap</b> lost on every hidden-part row, including occluded.",
    "<b>Actor-stream dropout with actor guidance:</b> no gain on either base recipe.",
    "<b>Known-region blending</b> (sweeps 65616510 / 65616511, 64 val images): it rescued only a "
    "weak control model. It hurt ControlNet (PSNR 19.79 → 19.15) and the cap backbone "
    "(19.23 → 18.68), so it stays off.",
    "<b>Earlier backbone:</b> the cap backbone (LoRA 128 + up-blocks) only tied ControlNet; the "
    "parity recipe was the first to lead it.",
])

# ── 8. limitations, 9. next ────────────────────────────────────────────────
story.append(P("8. Limitations", "h1"))
story += bullets([
    "Synthetic data only (CARLA); no real-image evaluation.",
    "Baselines: ControlNet, trained in-house on the same SD1.5 backbone, and ViewCrafter, run "
    "zero-shot on a 100-image Town05 band subset. ViewCrafter is not trained on CARLA, so about "
    "half of its deficit on visible pixels is our refiner's in-domain advantage (Section 5.2). No "
    "external method fine-tuned on CARLA was compared.",
    "The perceptual score is an uncalibrated VGG distance, not LPIPS; no FID/KID.",
    "Effects against ControlNet are small: per-actor d is 0.2–0.4 and win rates are 59–67%.",
    "The hidden-part eval is one seed with only 133 hidden person parts on Town05.",
    "The seed-aware intervals, the final-vs-original hidden-part comparison and the ViewCrafter "
    "diagnostic were added after the results they concern; the declared rows and data are "
    "unchanged.",
    "Per-actor strata overlap and are not multiplicity-corrected across strata.",
    "Town05 has now been used, so further method changes need a fresh test town.",
])
story.append(P("9. Open items", "h1"))
story += bullets([
    "ViewCrafter with the plain front-end (FRONTEND=plain): declared, optional, not run. An "
    "external baseline fine-tuned on CARLA would remove the domain caveat, at much higher cost.",
    "Any method improvement: develop on val, then use a fresh, larger held-out town with rows "
    "declared in advance, including the pooled hidden-part metric.",
    "Venue: the evaluation protocol and the seed finding suit a benchmark-track paper; a method "
    "paper would need fine-tuned external baselines, real data and a modern backbone.",
])

# ── appendix ───────────────────────────────────────────────────────────────
story.append(PageBreak())
story.append(P("Appendix A. Where the numbers live", "h1"))
story.append(table([
    ["What", "Location (Sol, /scratch/vshonnav/deepcamera)"],
    ["Per-seed provenance results", "paper_results_v4/test, test_seed1, test_seed2"],
    ["Merged results and the five comparisons", "paper_results_v4/test_seeds3 "
     "(head_to_head_*.json / .log)"],
    ["Hidden-part evals and comparisons", "amodal_results/eval_test_*.json, compare_test*.json"],
    ["Val provenance / hidden-part results", "paper_results_v4/val*, amodal_results/eval_val_*.json"],
    ["Checkpoints", "checkpoints_cn_v4[_alift], checkpoints_comp_v4_parity_grounded[_alift]"],
    ["Completer", "amodal_completer/completer.pt (hash f452519c34)"],
    ["ViewCrafter inputs, outputs, diagnostic", "viewcrafter_band/inputs_alift, vc_alift_seed0 / 1 / 2, "
     "diagnose_alift_seed0.json / .png"],
    ["ViewCrafter band scores", "paper_results_v4/test_band_alift, _seed1, _seed2; merged "
     "test_band_alift_seeds3 (head_to_head_*_vs_viewcrafter.json / .log)"],
], [2.4 * inch, 4.6 * inch]))
story.append(P("Job IDs", "h2"))
story.append(table([
    ["Job", "What"],
    ["66875308", "ViewCrafter alignment and colour diagnostic, seed 0 (Table 11)"],
    ["66804631, 66804633, 66804635", "ViewCrafter band scoring, seeds 0 / 1 / 2 (three models)"],
    ["66799799", "ViewCrafter pipeline check on val (3 samples)"],
    ["66669833, 66669873, 66669875", "Town05 provenance, seeds 0 / 1 / 2 (all four models)"],
    ["66659655", "Val provenance, method + completer vs ControlNet + completer"],
    ["66639482", "Val hidden-part eval, ControlNet + completer"],
    ["66600678", "Training, ControlNet + completer"],
    ["66548940 / 66548933", "Val hidden-part eval / provenance, method + completer"],
    ["66434703", "Training, method + completer"],
    ["66430716", "Val hidden-part eval, refiner baselines"],
    ["66418717", "Completer check (coarse render only)"],
    ["66304876", "Val recipe comparison (Table 13)"],
    ["66304865", "Hidden-part eval of the amodal token stream"],
    ["66229640", "Training, amodal token stream (superseded)"],
    ["65616510 / 65616511", "Known-region blend sweeps"],
], [2.4 * inch, 4.6 * inch]))
story.append(P("Appendix B. Reproducing the Town05 tables", "h1"))
for cmd in (
    "python pipeline2_provenance.py merge_seeds --backends compositional_parity_grounded_alift "
    "compositional_parity_grounded controlnet_alift controlnet --roots paper_results_v4/test "
    "paper_results_v4/test_seed1 paper_results_v4/test_seed2 --out_root paper_results_v4/test_seeds3",
    "python pipeline2_provenance.py compare --results_root paper_results_v4/test_seeds3 "
    "--backend_a compositional_parity_grounded_alift --backend_b controlnet_alift "
    "--output paper_results_v4/test_seeds3/head_to_head_compositional_parity_grounded_alift_vs_controlnet_alift.json",
    "python pipeline2_provenance.py compare_amodal amodal_results/eval_test_checkpoints_cn_v4_alift.json "
    "amodal_results/eval_test_checkpoints_comp_v4_parity_grounded_alift.json --output compare.json",
    "sbatch --export=ALL,STAGE=score,FRONTEND=alift,SEED=0 pipeline2_viewcrafter.sbatch "
    "(then SEED=1 and 2; STAGE=diagnose,SEED=0 gives Table 11)",
    "python pipeline2_provenance.py merge_seeds --backends compositional_parity_grounded_alift "
    "controlnet_alift viewcrafter --roots paper_results_v4/test_band_alift "
    "paper_results_v4/test_band_alift_seed1 paper_results_v4/test_band_alift_seed2 "
    "--out_root paper_results_v4/test_band_alift_seeds3   (then compare as above, --backend_b viewcrafter)",
):
    story.append(Paragraph(cmd.replace("&", "&amp;"), ST["mono"]))


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.75 * inch, 0.5 * inch, "SceneLift results record · 28 October 2026")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch,
                        rightMargin=0.75 * inch, topMargin=0.7 * inch, bottomMargin=0.75 * inch,
                        title="SceneLift — Results Record", author="SceneLift project",
                        subject="Results collected through 2026-10-28")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
