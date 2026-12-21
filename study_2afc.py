#!/usr/bin/env python3
"""The blind two-image preference study: "Which view looks real?"

The design was declared on 1 Dec 2026 in docs/irb_2afc_package.md section 4,
before any data. The details below were fixed on 13 Dec 2026, also before any
data (new_weekly_plan.txt, "HUMAN STUDY"). On 13 Dec the advisor ruled that
the study needs no IRB submission, so it runs with the package's protections
(information sheet, consent by clicking Start, 18+, anonymous, stop at any
time) but without the IRB contact line.

Subcommands
  fetch     ON SOL, in /scratch/vshonnav/deepcamera; standard library only.
            Ranks the nuScenes test pairs by their disoccluded share in the
            WB2 run (most first), keeps one pair per nuScenes scene, and
            packs the top 60 with both runs' JSONs into study_2afc_src.tar.
            The 60 are 40 test scenes, 6 attention-check scenes and 14
            spares.
  build     Here. From that tar it makes the 192 x 192 crops, an opaque key
            and two self-contained pages with the same images and trials:
            street_study.html (in person, offline) and
            street_study_online.html (served by serve). Nothing in either
            page names a method.
  serve     Here. Serves the online page from this PC and saves each finished
            session in results/ (pilots in pilots/). With --tunnel it also
            opens a temporary Cloudflare link (cloudflared, no account) and
            prints the link to send once it answers from the internet; a
            tunnel whose link never answers, or stops answering, is
            replaced by a new one (a new link). It stops serving new sessions at the
            close (the end of 21 Dec 2026, this PC's time) or at 40 included
            sessions. It keeps taking answers from sessions under way for
            24 h after that.
  import-code  Here. If a session's upload failed, the participant sees a
            code (WVLR1.xxxx) to send by message; this turns codes into
            result files.
  analyse   Here. Without --final it only checks the result files and counts
            sessions, pilots and exclusions (safe while collection is open).
            With --final, once collection has closed (the stopping rule in
            the plan), it runs the declared analysis.
  selftest  Here. The whole chain on a fake Sol tree, placeholder images and
            simulated participants, the server included.

Each page is a single HTML file with every image inside it, and loads
nothing from the web.
- street_study.html, in person: one computer, Chrome or Edge, full screen.
  Each finished session downloads street_study_<code>.json and also keeps a
  copy in the browser. The link at the bottom of the first screen saves
  every finished session on that computer as one file. The end screen has a
  link that starts the next participant.
- street_study_online.html, remote: the page sends the finished session back
  to the server it came from. If that fails, it shows a code to copy and
  send instead.
Opened with #pilot at the end of its address, either page runs a try-out. It
is marked PILOT and never counted: its file is street_study_PILOT_<code>.json
(online: saved in pilots/).

nuScenes images (CC BY-NC-SA 4.0, non-commercial; the end screen credits
them) show real people with blurred faces. They are for research use only.
The crops reach remote volunteers only through serve, from this PC. Its link
dies when serve stops. The pages, crops and results stay out of git and off
any hosting site or upload.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path

# ── the declared design (docs/irb_2afc_package.md section 4) ─────────────────
SOL_RUNS = {"wb25": "real_results/stereo_nuscenes_tv3_wb25",       # WB2, KEEP_SEEN
            "ud_seen": "real_results/stereo_nuscenes_tv3_ud_seen"}  # both Flash3Ds
N_PAIRS = 465            # the nuScenes test pairs
N_TEST = 40              # test scenes: the 40 largest disoccluded shares, one per scene
N_CHECK = 6              # attention-check scenes: the next 6 (fixed 13 Dec)
N_FETCH = 60             # what fetch packs: the 46 plus 14 spares
WIN = 192                # crop side, canvas pixels; shown at 2x
SHOW = 2 * WIN           # CSS pixels on screen
# Methods, by their names in the key. The page carries opaque codes only.
METHODS = ("ours", "telea", "flash3d", "flash3d_re10k")
COMPARISONS = ("telea", "flash3d", "flash3d_re10k")      # each against "ours"
METHOD_NOTES = {
    "ours": "WB2 with the camera's pixels kept (<WB2>+seen, stereo_nuscenes_tv3_wb25)",
    "telea": "seen_inpaint: the same kept pixels, disocclusions by cv2 Telea r=5 (wb25)",
    "flash3d": "Flash3D trained on CARLA, run1 (stereo_nuscenes_tv3_ud_seen)",
    "flash3d_re10k": "Flash3D's RealEstate10K checkpoint (stereo_nuscenes_tv3_ud_seen)"}
KINDS = ("target", "seen", "telea", "ours", "flash3d", "flash3d_re10k")
BREAK_EVERY = 40         # a break screen after trials 40 and 80
BLANK_MS = 250           # a blank between pairs
MAX_CHECK_FAILS = 1      # more than one failed attention check -> excluded
N_BOOT = 4000            # two-way bootstrap draws (participants x scenes)
BOOT_SEED = 0
ALPHA = 0.05             # Holm across the three comparisons
BUILD_SEED = 20261213    # codes and the canonical trial list (deterministic builds)
STUDY = "which-view-looks-real"
VERSION = 1
# The stopping rule (plan, 13 Dec): collection closes at the end of Monday
# 21 Dec 2026 or at 40 included sessions, whichever comes first.
CLOSE = "2026-12-21 23:59:59"     # this PC's local time
MAX_INCLUDED = 40
GRACE_H = 24             # answers of sessions under way at the close are still taken
MAX_BODY = 256 * 1024    # a finished session is about 12 KB
MAX_FILES = 500
CODE_RE = r"[A-HJ-NP-Z2-9]{8}"    # the page's participant codes (newCode)
CODE_PREFIX = "WVLR1."   # the fallback code a participant sends by message


def _die(msg):
    raise SystemExit("study_2afc: " + msg)


def _sha1(b):
    return hashlib.sha1(b).hexdigest()


# ── fetch (Sol; standard library only) ───────────────────────────────────────
def rank_pairs(stereo):
    """The declared order. Pairs go largest disoccluded share first
    (pairs[pid]["shares"]["dis"] in the WB2 run), ties by pair id. A pair
    whose nuScenes scene (its cluster) is already taken is passed over."""
    rows = []
    for pid, r in stereo["pairs"].items():
        if not isinstance(r, dict) or "shares" not in r:
            continue
        rows.append((-float(r["shares"]["dis"]), pid, str(r.get("cluster", pid))))
    rows.sort()
    out, taken = [], set()
    for negdis, pid, scene in rows:
        if scene in taken:
            continue
        taken.add(scene)
        out.append({"rank": len(out), "pid": pid, "scene": scene, "dis": -negdis})
    return out


def _run_meta(stereo, name):
    return {"n_pairs": stereo.get("n_pairs"), "n_clusters": stereo.get("n_clusters"),
            "pairs_tag": stereo.get("pairs_tag"), "keep_seen": bool(stereo.get("keep_seen")),
            "seed": stereo.get("seed"), "depth_model": stereo.get("depth_model"),
            "externals": sorted((stereo.get("externals") or {}).keys()),
            "plus_seen": sorted(k for k in stereo.get("summary", {}) if k.endswith("+seen")),
            "run": name}


def fetch(root, out_tar, n_fetch=N_FETCH):
    root = Path(root)
    runs = {k: root / v for k, v in SOL_RUNS.items()}
    st = {}
    for k, d in runs.items():
        p = d / "real_stereo.json"
        if not p.is_file():
            _die("no %s (run fetch in /scratch/vshonnav/deepcamera)" % p)
        with open(str(p)) as f:
            st[k] = json.load(f)
    meta = {k: _run_meta(st[k], SOL_RUNS[k]) for k in st}
    for k in st:
        if meta[k]["n_pairs"] != N_PAIRS or not meta[k]["keep_seen"]:
            _die("%s: n_pairs %s, keep_seen %s; expected %d pairs scored with KEEP_SEEN=1"
                 % (SOL_RUNS[k], meta[k]["n_pairs"], meta[k]["keep_seen"], N_PAIRS))
    if meta["wb25"]["pairs_tag"] != meta["ud_seen"]["pairs_tag"]:
        _die("the two runs scored different pairs (pairs_tag %s vs %s)"
             % (meta["wb25"]["pairs_tag"], meta["ud_seen"]["pairs_tag"]))
    if len(meta["wb25"]["plus_seen"]) != 1:
        _die("the WB2 run should hold exactly one '<model>+seen' row, found %s"
             % meta["wb25"]["plus_seen"])
    wb2 = meta["wb25"]["plus_seen"][0]
    for e in ("flash3d", "flash3d_re10k"):
        if e not in meta["ud_seen"]["externals"]:
            _die("the 27 Nov run has no external view '%s' (it has %s)"
                 % (e, meta["ud_seen"]["externals"]))
    ranked = rank_pairs(st["wb25"])
    if len(ranked) < N_TEST + N_CHECK:
        _die("only %d distinct scenes" % len(ranked))
    take = ranked[:n_fetch]
    src = {"target": ("wb25", "target"), "seen": ("wb25", "seen"),
           "telea": ("wb25", "seen_inpaint"), "ours": ("wb25", wb2),
           "flash3d": ("ud_seen", "flash3d"), "flash3d_re10k": ("ud_seen", "flash3d_re10k")}
    files, same_seen, payload = {}, {}, []
    for r in take:
        pid = r["pid"]
        files[pid] = {}
        for kind in KINDS:
            run, nm = src[kind]
            p = runs[run] / ("%s_%s.png" % (pid, nm))
            if not p.is_file():
                _die("missing %s" % p)
            b = p.read_bytes()
            files[pid][kind] = _sha1(b)
            payload.append(("study_2afc_src/img/%s/%s.png" % (pid, kind), b))
        # the two runs share the front-end: their kept pixels should be one file
        same_seen[pid] = all(
            (runs["ud_seen"] / ("%s_%s.png" % (pid, nm))).is_file()
            and _sha1((runs["ud_seen"] / ("%s_%s.png" % (pid, nm))).read_bytes())
            == _sha1((runs["wb25"] / ("%s_%s.png" % (pid, nm))).read_bytes())
            for nm in ("seen", "seen_inpaint"))
    manifest = {"study": STUDY, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
                "root": str(root.resolve()), "runs": meta, "wb2_name": wb2,
                "ranked": ranked, "fetched": [r["pid"] for r in take],
                "seen_identical_across_runs": same_seen, "files": files}
    payload.append(("study_2afc_src/manifest.json",
                     json.dumps(manifest, indent=1).encode("utf-8")))
    for k in runs:
        payload.append(("study_2afc_src/%s_real_stereo.json" % k,
                        (runs[k] / "real_stereo.json").read_bytes()))
    tmp = str(out_tar) + ".part"
    with tarfile.open(tmp, "w") as tf:
        for name, b in payload:
            ti = tarfile.TarInfo(name)
            ti.size = len(b)
            ti.mtime = int(time.time())
            tf.addfile(ti, io.BytesIO(b))
    os.replace(tmp, str(out_tar))
    n_same = sum(1 for v in same_seen.values() if v)
    print("study_2afc fetch: %d pairs ranked by disoccluded share, %d distinct scenes; "
          "packed the top %d" % (meta["wb25"]["n_pairs"], len(ranked), len(take)))
    print("  WB2 view: %s" % wb2)
    print("  disoccluded share: #1 %.3f, #40 %.3f, #46 %.3f"
          % (ranked[0]["dis"], ranked[N_TEST - 1]["dis"], ranked[N_TEST + N_CHECK - 1]["dis"]))
    print("  kept pixels identical across the two runs: %d of %d pairs" % (n_same, len(take)))
    print("  wrote %s (%.1f MB)" % (out_tar, os.path.getsize(str(out_tar)) / 1e6))


# ── build (here) ─────────────────────────────────────────────────────────────
def _extract(tar_path, dest):
    """Unpack only what fetch writes: regular files under study_2afc_src/,
    no absolute paths, no '..'."""
    dest = Path(dest)
    with tarfile.open(str(tar_path), "r") as tf:
        for m in tf.getmembers():
            parts = Path(m.name).parts
            if (not m.isfile() or m.name.startswith(("/", "\\")) or ".." in parts
                    or not parts or parts[0] != "study_2afc_src"):
                _die("unexpected member in %s: %r" % (tar_path, m.name))
            out = dest.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tf.extractfile(m).read())
    return dest / "study_2afc_src"


def _read(path):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)        # BGR, as written
    if img is None:
        _die("unreadable %s" % path)
    return img


def scored_rect(target):
    """The scored region (band x view) of a pair: the box of the target's
    non-black pixels. place_photo zeroes everything outside it, and the view
    is an axis-aligned rectangle (photo_on_canvas scales and shifts), so the
    box is the region. An all-black edge row of a dark photo only shrinks it
    (the safe side)."""
    import numpy as np
    nz = target.any(axis=2)
    rows, cols = np.flatnonzero(nz.any(axis=1)), np.flatnonzero(nz.any(axis=0))
    if rows.size == 0:
        _die("an all-black target")
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def crop_window(dis, rect, win=WIN):
    """The declared window: win x win around the largest connected
    disocclusion inside the scored region, kept inside that region.
    'Around' = centred on the component's centroid (8-connected; ties go to
    the first in raster order), then shifted the least to fit. Returns
    ((y, x), info), or (None, why) when no window fits."""
    import cv2
    import numpy as np
    r0, r1, c0, c1 = rect
    if r1 - r0 < win or c1 - c0 < win:
        return None, "the scored region (%dx%d) is smaller than the window" % (r1 - r0, c1 - c0)
    m = np.zeros(dis.shape, np.uint8)
    m[r0:r1, c0:c1] = dis[r0:r1, c0:c1]
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None, "no disocclusion inside the scored region"
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = 1 + int(np.argmax(areas))
    cx, cy = float(cent[k][0]), float(cent[k][1])
    y = min(max(int(round(cy - win / 2.0)), r0), r1 - win)
    x = min(max(int(round(cx - win / 2.0)), c0), c1 - win)
    return (y, x), {"component_px": int(areas[k - 1]), "centroid_yx": [cy, cx],
                    "n_components": int(n - 1)}


def corrupt(crop, k):
    """An attention check's broken copy: strong noise (sigma 64 of 255).
    13 Dec, before any data: the package allows "strong noise or a flipped
    half". A turned-over half was built first, but on low-detail crops it
    changed the image less than two methods differ (mean |diff| 10.9 and
    17.3 against a median of 14.6 between methods), so all six use noise."""
    import numpy as np
    rng = np.random.default_rng(7000 + k)
    return np.clip(crop.astype(np.float32) + rng.normal(0.0, 64.0, crop.shape),
                   0, 255).astype(np.uint8)


def _png(img):
    import cv2
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        _die("PNG encoding failed")
    return buf.tobytes()


def build(tar_path, out_dir, team=None, contact=None, payment=None, force=False):
    import numpy as np
    out_dir = Path(out_dir)
    sessions = sorted((out_dir / "results").glob("*.json")) if (out_dir / "results").is_dir() else []
    if sessions and not force:
        _die("%s already holds %d result files. A new build would change the page under "
             "running sessions; refusing (--force only if they are pilots or tests)"
             % (out_dir / "results", len(sessions)))
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_sha1 = _sha1(Path(tar_path).read_bytes())
    src = _extract(tar_path, out_dir / "src")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    wb25 = json.loads((src / "wb25_real_stereo.json").read_text(encoding="utf-8"))
    ranked = rank_pairs(wb25)
    if ranked != man["ranked"]:
        _die("the selection in the tar does not match the declared ranking of its own JSON")
    fetched = set(man["fetched"])
    scenes, skipped = [], []
    for r in ranked:
        if len(scenes) == N_TEST + N_CHECK:
            break
        if r["pid"] not in fetched:
            _die("ran out of fetched pairs at rank %d (%d skipped): fetch more"
                 % (r["rank"], len(skipped)))
        d = src / "img" / r["pid"]
        for kind in KINDS:
            if _sha1((d / ("%s.png" % kind)).read_bytes()) != man["files"][r["pid"]][kind]:
                _die("%s/%s.png does not match the manifest" % (r["pid"], kind))
        target, seen, telea = (_read(d / "target.png"), _read(d / "seen.png"),
                               _read(d / "telea.png"))
        dis = (seen != telea).any(axis=2)
        rect = scored_rect(target)
        pos, info = crop_window(dis, rect)
        if pos is None:
            skipped.append({"rank": r["rank"], "pid": r["pid"], "why": info})
            continue
        role = "test" if len(scenes) < N_TEST else "check"
        y, x = pos
        crops = {m: _read(d / ("%s.png" % m))[y:y + WIN, x:x + WIN] for m in METHODS}
        for m, c in crops.items():
            if c.shape != (WIN, WIN, 3):
                _die("crop %s/%s has shape %s" % (r["pid"], m, c.shape))
        win_dis = float(dis[y:y + WIN, x:x + WIN].mean())
        scenes.append({"index": len(scenes), "role": role, "rank": r["rank"], "pid": r["pid"],
                       "scene": r["scene"], "dis_share": r["dis"], "rect": list(rect),
                       "window_yx": [y, x], "window_dis_share": win_dis, "component": info,
                       "_crops": crops})
    if len(scenes) < N_TEST + N_CHECK:
        _die("only %d usable scenes" % len(scenes))

    rng = random.Random(BUILD_SEED)
    used = set()

    def code():
        while True:
            c = "%08x" % rng.getrandbits(32)
            if c not in used:
                used.add(c)
                return c

    images, pngs, trials, attention = {}, {}, [], []
    for s in scenes:
        crops = s.pop("_crops")
        if s["role"] == "test":
            cs = {}
            for m in METHODS:
                c = code()
                pngs[c] = _png(crops[m])
                images[c] = {"scene": s["index"], "method": m, "corrupt": None}
                cs[m] = c
            for cmp in COMPARISONS:
                trials.append([cs["ours"], cs[cmp]])
        else:
            k = s["index"] - N_TEST
            m = METHODS[k % len(METHODS)]
            kind = "noise"
            ci, cc = code(), code()
            pngs[ci], pngs[cc] = _png(crops[m]), _png(corrupt(crops[m], k))
            images[ci] = {"scene": s["index"], "method": m, "corrupt": None}
            images[cc] = {"scene": s["index"], "method": m, "corrupt": kind}
            trials.append([ci, cc])
            attention.append({"scene": s["index"], "intact": ci, "corrupted": cc,
                              "method": m, "kind": kind})
    # the canonical list in a seeded order, each pair in a seeded order, so the
    # page's source does not put one method first (the page reshuffles both)
    rng.shuffle(trials)
    trials = [t if rng.random() < 0.5 else [t[1], t[0]] for t in trials]
    for c in images:
        images[c]["sha1"] = _sha1(pngs[c])
    build_id = _sha1(json.dumps({"trials": trials, "png": {c: images[c]["sha1"] for c in images}},
                                sort_keys=True).encode("utf-8"))[:12]
    data = {"build": build_id, "trials": trials, "breakEvery": BREAK_EVERY, "blankMs": BLANK_MS,
            "images": {c: "data:image/png;base64," + base64.b64encode(pngs[c]).decode("ascii")
                       for c in sorted(pngs)}}
    pages = {}
    for mode, name in (("local", "street_study.html"), ("online", "street_study_online.html")):
        raw = page_html(data, mode, team=team, contact=contact, payment=payment).encode("utf-8")
        (out_dir / name).write_bytes(raw)        # bytes: the file is what the key's sha1 names
        pages[mode] = {"file": name, "sha1": _sha1(raw)}
    stim = out_dir / "stimuli"
    stim.mkdir(exist_ok=True)
    for p in stim.glob("*.png"):                 # this build's own earlier output only
        p.unlink()
    for c, b in pngs.items():
        im = images[c]
        (stim / ("s%02d_%s%s_%s.png" % (im["scene"], im["method"],
                                         "_" + im["corrupt"] if im["corrupt"] else "", c))
         ).write_bytes(b)
    key = {"study": STUDY, "version": VERSION, "build": build_id,
           "made": time.strftime("%Y-%m-%d %H:%M:%S"),
           "declared": "docs/irb_2afc_package.md section 4 (1 Dec 2026); details fixed "
                       "13 Dec 2026 (new_weekly_plan.txt, HUMAN STUDY)",
           "methods": METHOD_NOTES, "wb2_name": man["wb2_name"], "comparisons": list(COMPARISONS),
           "scenes": scenes, "skipped": skipped, "images": images, "trials": trials,
           "attention": attention,
           "display": {"crop_px": WIN, "shown_css_px": SHOW, "scaling": "the browser's own "
                       "smooth scaling (CSS image-rendering: auto), the same for every image",
                       "break_every": BREAK_EVERY, "blank_ms": BLANK_MS},
           "analysis": {"max_check_fails": MAX_CHECK_FAILS, "n_boot": N_BOOT,
                        "boot_seed": BOOT_SEED, "alpha": ALPHA, "correction": "Holm"},
           "source": {"tar_sha1": tar_sha1, "made_on_sol": man["made"], "runs": man["runs"],
                      "seen_identical_across_runs": sum(
                          1 for s in scenes if man["seen_identical_across_runs"].get(s["pid"]))},
           "pages": pages}
    (out_dir / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    (out_dir / "results").mkdir(exist_ok=True)
    tests = [s for s in scenes if s["role"] == "test"]
    print("study_2afc build %s: %d test scenes (ranks %d-%d), %d attention checks, "
          "%d trials, %d skipped" % (build_id, len(tests), tests[0]["rank"], tests[-1]["rank"],
                                     len(attention), len(trials), len(skipped)))
    print("  disoccluded share in the windows: median %.3f (min %.3f)" % (
        float(np.median([s["window_dis_share"] for s in tests])),
        min(s["window_dis_share"] for s in tests)))
    for mode, pg in pages.items():
        p = out_dir / pg["file"]
        print("  %s page %s (%.1f MB, sha1 %s)" % (mode, p, p.stat().st_size / 1e6, pg["sha1"][:12]))
    print("  key %s" % (out_dir / "key.json"))
    return key


# ── the page ─────────────────────────────────────────────────────────────────
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which view looks real?</title>
<style>
  html, body { margin: 0; background: #2a2a2a; color: #e6e6e6;
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; }
  .screen { display: none; max-width: 720px; margin: 40px auto; padding: 0 24px;
    line-height: 1.5; font-size: 17px; }
  .screen.on { display: block; }
  h1 { font-size: 26px; font-weight: 600; margin-bottom: 12px; }
  button { font-size: 17px; padding: 10px 26px; border-radius: 6px; border: 0;
    background: #3c6fb0; color: #fff; cursor: pointer; }
  button:disabled { background: #555; color: #999; cursor: default; }
  label { cursor: pointer; margin-right: 18px; }
  #trial { display: none; text-align: center; margin-top: 26px; user-select: none; }
  #trial.on { display: block; }
  #question { font-size: 22px; margin-bottom: 20px; }
  .pair { display: flex; justify-content: center; gap: 44px; }
  .pair img { width: __SHOW__px; height: __SHOW__px; display: block; cursor: pointer;
    image-rendering: auto; }
  .pair.blank img { visibility: hidden; }
  #progress { margin-top: 18px; font-size: 14px; color: #999; }
  #narrow { display: none; position: fixed; inset: 0; background: #2a2a2a; z-index: 9;
    padding: 80px 40px; font-size: 20px; text-align: center; }
  .small, .small a { font-size: 13px; color: #8a8a8a; }
  #pilot { display: none; position: fixed; top: 8px; left: 8px; z-index: 10; font-size: 13px;
    background: #8a2a2a; color: #fff; padding: 3px 8px; border-radius: 4px; }
  [hidden] { display: none !important; }
  body.online .local-only, body:not(.online) .online-only { display: none !important; }
  #code { width: 100%; box-sizing: border-box; font: 13px/1.4 Consolas, monospace;
    background: #1e1e1e; color: #e6e6e6; border: 1px solid #555; border-radius: 4px;
    padding: 8px; word-break: break-all; }
</style>
</head>
<body>
<div id="narrow">Please make this window larger, or switch to full screen (F11 on Windows,
  Control+Command+F on a Mac). A phone screen is too small for this study.</div>
<div id="pilot">PILOT: this session is not saved with the others and is not counted</div>

<div class="screen on" id="s-info">
  <h1>Which view looks real?</h1>
  <p>You are invited to a short study run by __TEAM__.</p>
  <p><b>What you will do.</b> You will see __N__ pairs of street images. For each pair you
    pick the one that looks more like a real photograph. It takes about 15 to 20 minutes,
    with short breaks.</p>
  <p><b>Who can take part.</b> Adults aged 18 or older with normal or corrected-to-normal
    vision.</p>
  <p class="online-only"><b>Before you start.</b> Please use a laptop or desktop computer,
    not a phone, in a quiet place. Take part only once, and please do not pass this link
    on.</p>
  <p><b>Voluntary.</b> Taking part is up to you. You may stop at any time by closing this
    page, with no penalty. __PAYMENT__</p>
  <p><b>Risks and benefits.</b> There are no known risks beyond those of using a computer.
    You will not benefit directly. The study helps researchers judge computer-made street
    views that are used to test self-driving systems. Some images show pedestrians whose
    faces are blurred.</p>
  <p><b>Your privacy.</b> We do not record your name, email, student ID or IP address. Your
    answers are stored under a random code. Because nothing links them to you, they cannot
    be removed once you finish. Results are reported only for the group.</p>
  <p><b>Questions.</b> __CONTACT__</p>
  <p>By clicking <b>Start</b> you agree to take part.</p>
  <p><button id="b-start">Start</button></p>
  <p class="small local-only"><a href="#" id="b-export">Researcher: save every finished
    session on this computer (<span id="n-saved">0</span>)</a></p>
</div>

<div class="screen" id="s-elig">
  <h1>Two questions</h1>
  <p>Are you 18 or older?</p>
  <p><label><input type="radio" name="adult" value="yes"> Yes</label>
     <label><input type="radio" name="adult" value="no"> No</label></p>
  <p>Do you have normal or corrected-to-normal vision? Glasses or contact lenses are
    fine.</p>
  <p><label><input type="radio" name="vision" value="yes"> Yes</label>
     <label><input type="radio" name="vision" value="no"> No</label></p>
  <p><button id="b-elig" disabled>Continue</button></p>
</div>

<div class="screen" id="s-instr">
  <h1>How it works</h1>
  <p>You will see __N__ pairs of images. In each pair, both images show the same street
    from the same viewpoint. Different computer methods made them.</p>
  <p>For each pair, <b>click the image that looks more like a real photograph.</b></p>
  <p>Go with your impression. There is no time limit. When two images look very alike,
    just pick one.</p>
  <p>A break screen appears every __BREAK__ pairs.</p>
  <p><button id="b-go">Begin</button></p>
</div>

<div id="trial">
  <div id="question">Which image looks more like a real photograph?</div>
  <div class="pair blank" id="pair"><img id="im-l" draggable="false" alt="left image"><img
    id="im-r" draggable="false" alt="right image"></div>
  <div id="progress"></div>
</div>

<div class="screen" id="s-break">
  <h1>Time for a short break</h1>
  <p>You have finished <span id="n-done"></span> of __N__ pairs. Rest your eyes, then
    continue when you are ready.</p>
  <p><button id="b-cont">Continue</button></p>
</div>

<div class="screen" id="s-end">
  <h1>Thank you!</h1>
  <div class="local-only">
    <p>Your answers are saved. Please tell the researcher that you have finished.</p>
    <p class="small">If no file was saved, <a href="#" id="b-again">click here to save it
      again</a>.</p>
  </div>
  <div class="online-only">
    <p id="sent-wait">Sending your answers...</p>
    <p id="sent-ok" hidden>Your answers have been received. You can close this page now.</p>
    <div id="sent-fail" hidden>
      <p>Your answers could not be sent just now. Please check your internet connection and
        try again.</p>
      <p><button id="b-retry">Try again</button></p>
      <p>If it still does not work, copy this code and send it in a message to the person who
        gave you the link:</p>
      <textarea id="code" rows="8" readonly></textarea>
      <p><button id="b-copy">Copy the code</button></p>
      <p>Please keep this page open until you have sent it.</p>
    </div>
  </div>
  <p class="small" id="credit" style="margin-top: 48px">The street images are adapted from
    the nuScenes dataset (nuscenes.org), shared under CC BY-NC-SA 4.0.</p>
  <p class="small local-only" style="margin-top: 24px"><a href="#" id="b-next">Researcher:
    start the next participant</a></p>
</div>

<div class="screen" id="s-inelig">
  <h1>Thank you</h1>
  <p>This study is for adults with normal or corrected-to-normal vision, so it ends here.
    Nothing you entered has been recorded.</p>
</div>

<script>
"use strict";
const D = __DATA__;
const STORE = "which_view_looks_real_v1";
const UNSENT = STORE + "_unsent";           // online: finished sessions not yet received
const ONLINE = "__MODE__" === "online";     // served by study_2afc.py serve
const PILOT = location.hash === "#pilot";   // ...#pilot: a try-out
const $ = (id) => document.getElementById(id);
if (ONLINE) document.body.classList.add("online");
if (PILOT) { $("pilot").style.display = "block"; document.title = "PILOT " + document.title; }

function rand(n) {                       // a uniform integer in [0, n)
  const buf = new Uint32Array(1), lim = Math.floor(4294967296 / n) * n;
  for (;;) { crypto.getRandomValues(buf); if (buf[0] < lim) return buf[0] % n; }
}
function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) { const j = rand(i + 1); const t = a[i]; a[i] = a[j]; a[j] = t; }
  return a;
}
function newCode() {
  const al = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"; let s = "";
  for (let i = 0; i < 8; i++) s += al[rand(al.length)];
  return s;
}
function show(id) {
  for (const el of document.querySelectorAll(".screen")) el.classList.remove("on");
  $("trial").classList.remove("on");
  if (id) $(id).classList.add("on");
}
function saved() { try { return JSON.parse(localStorage.getItem(STORE) || "[]"); } catch (e) { return []; } }
function keep(res) {
  try { const all = saved(); all.push(res); localStorage.setItem(STORE, JSON.stringify(all)); return true; }
  catch (e) { return false; }
}
function download(obj, name) {
  const blob = new Blob([JSON.stringify(obj)], {type: "application/json"});
  const url = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

const S = {code: newCode(), elig: null, order: null, i: 0, rows: [], t0: 0, armed: false,
           running: false, result: null, cur: null, sent: false, sending: false,
           view: {min_w: 0, min_h: 0, dpr: 0, full_trials: 0}};
const L = $("im-l"), R = $("im-r"), PAIR = $("pair");

$("n-saved").textContent = saved().length;
$("b-export").onclick = (e) => {
  e.preventDefault();
  const all = saved();
  if (!all.length) { alert("No finished sessions are saved in this browser."); return; }
  download(all, "street_study_all_" + all.length + "_sessions.json");
};
$("b-start").onclick = () => show("s-elig");
for (const r of document.querySelectorAll("input[type=radio]")) {
  r.onchange = () => {
    $("b-elig").disabled = !(document.querySelector("input[name=adult]:checked")
                             && document.querySelector("input[name=vision]:checked"));
  };
}
$("b-elig").onclick = () => {
  const a = document.querySelector("input[name=adult]:checked").value;
  const v = document.querySelector("input[name=vision]:checked").value;
  if (a !== "yes" || v !== "yes") { show("s-inelig"); return; }
  S.elig = {adult: a, vision: v};
  show("s-instr");
};
function fullScreen() {                 // asked for at Begin; a refusal changes nothing
  try {
    const el = document.documentElement, f = el.requestFullscreen || el.webkitRequestFullscreen;
    if (f && !(document.fullscreenElement || document.webkitFullscreenElement)) {
      const p = f.call(el); if (p && p.catch) p.catch(() => {});
    }
  } catch (e) {}
}
$("b-go").onclick = () => {
  if (S.running || S.result) return;
  fullScreen();
  S.order = shuffle(D.trials.map((t, k) => k));
  S.i = 0; S.rows = []; S.running = true;
  window.addEventListener("beforeunload", (e) => {
    if (S.running || (ONLINE && S.result && !S.sent && !PILOT)) { e.preventDefault(); e.returnValue = ""; }
  });
  next();
};
$("b-cont").onclick = () => { if ($("s-break").classList.contains("on")) next(); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function next() {
  if (S.i >= D.trials.length) { finish(); return; }
  show(null); $("trial").classList.add("on"); PAIR.classList.add("blank"); S.armed = false;
  const token = S.i, t = D.trials[S.order[S.i]], swap = rand(2) === 1;
  S.cur = {left: swap ? t[1] : t[0], right: swap ? t[0] : t[1]};
  L.src = D.images[S.cur.left]; R.src = D.images[S.cur.right];
  try { await Promise.race([Promise.all([L.decode(), R.decode()]), wait(1500)]); } catch (e) {}
  await wait(D.blankMs);
  if (S.i !== token) return;
  $("progress").textContent = (S.i + 1) + " / " + D.trials.length;
  PAIR.classList.remove("blank");
  let armed = false;                     // the clock starts once the pair is painted
  const arm = () => {
    if (armed || S.i !== token) return;
    armed = true; S.t0 = performance.now(); S.armed = true;
    const v = S.view, w = window.innerWidth, h = window.innerHeight;   // viewing conditions
    v.min_w = v.min_w ? Math.min(v.min_w, w) : w; v.min_h = v.min_h ? Math.min(v.min_h, h) : h;
    v.dpr = v.dpr || window.devicePixelRatio || 1;
    if (document.fullscreenElement || document.webkitFullscreenElement) v.full_trials += 1;
  };
  requestAnimationFrame(() => requestAnimationFrame(arm));
  setTimeout(arm, 200);                  // if the browser holds back repaints, arm anyway
}
function choose(side) {
  if (!S.armed) return;
  S.armed = false;
  const rt = Math.round(performance.now() - S.t0);
  S.rows.push({n: S.i + 1, left: S.cur.left, right: S.cur.right, choice: side,
               chosen: side === "left" ? S.cur.left : S.cur.right, rt_ms: rt});
  S.i += 1;
  if (S.i < D.trials.length && S.i % D.breakEvery === 0) {
    PAIR.classList.add("blank"); $("n-done").textContent = S.i; show("s-break"); return;
  }
  next();
}
L.onclick = () => choose("left");
R.onclick = () => choose("right");

function finish() {
  S.running = false;
  S.result = {study: "__STUDY__", version: __VERSION__, build: D.build, participant: S.code,
              pilot: PILOT, eligible: S.elig, complete: true, mode: ONLINE ? "online" : "local",
              screen: S.view, n_trials: S.rows.length, trials: S.rows};
  show("s-end");
  if (ONLINE) { if (!PILOT) unsent(S.result, true); send(); return; }
  if (!PILOT) keep(S.result);
  download(S.result, fileName());
}
const fileName = () => "street_study_" + (PILOT ? "PILOT_" : "") + S.code + ".json";

// online: the finished session goes back to the server the page came from;
// if that fails, the participant can try again or send a code by message
function unsentList() { try { return JSON.parse(localStorage.getItem(UNSENT) || "[]"); } catch (e) { return []; } }
function unsent(r, add) {
  try {
    const l = unsentList().filter((x) => x.participant !== r.participant);
    if (add) l.push(r);
    localStorage.setItem(UNSENT, JSON.stringify(l));
  } catch (e) {}
}
async function post(r) {
  try {
    const res = await fetch("result", {method: "POST", cache: "no-store",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify(r)});
    const j = await res.json();
    return res.ok && !!j && j.ok === true;
  } catch (e) { return false; }
}
async function send() {
  if (S.sending || S.sent) return;
  S.sending = true; $("b-retry").disabled = true;
  $("sent-wait").hidden = false; $("sent-ok").hidden = true; $("sent-fail").hidden = true;
  const ok = await post(S.result);
  S.sending = false; $("b-retry").disabled = false; $("sent-wait").hidden = true;
  if (ok) { S.sent = true; unsent(S.result, false); $("sent-ok").hidden = false; return; }
  $("code").value = encode(S.result); $("sent-fail").hidden = false;
}
$("b-retry").onclick = () => send();
$("b-copy").onclick = () => {
  const ta = $("code"), done = () => { $("b-copy").textContent = "Copied"; };
  ta.focus(); ta.select();
  const old = () => { try { if (document.execCommand("copy")) done(); } catch (e) {} };
  try { navigator.clipboard.writeText(ta.value).then(done, old); } catch (e) { old(); }
};
// the code: version, build, participant, flags, viewing conditions, then per
// shown pair its index in D.trials, side and choice bits and the time (ms,
// at most 65535), then a CRC-32 of all that; base64url after "WVLR1."
const PIDX = new Map(D.trials.map((t, k) => [t.slice().sort().join("|"), k]));
const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(b) { let c = 0xFFFFFFFF; for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
function encode(r) {
  const n = r.trials.length, b = new Uint8Array(28 + 4 * n), dv = new DataView(b.buffer);
  const v = r.screen || {}, cap = (x) => Math.max(0, Math.min(65535, Math.round(x || 0)));
  b[0] = 1;
  for (let i = 0; i < 6; i++) b[1 + i] = parseInt(r.build.substr(2 * i, 2), 16);
  for (let i = 0; i < 8; i++) b[7 + i] = r.participant.charCodeAt(i);
  b[15] = (r.pilot ? 1 : 0) | (r.eligible && r.eligible.adult === "yes" ? 2 : 0)
        | (r.eligible && r.eligible.vision === "yes" ? 4 : 0) | (r.mode === "online" ? 8 : 0);
  dv.setUint16(16, cap(v.min_w)); dv.setUint16(18, cap(v.min_h)); dv.setUint16(20, cap(100 * v.dpr));
  b[22] = Math.min(255, v.full_trials || 0); b[23] = n;
  r.trials.forEach((t, k) => {
    const idx = PIDX.get([t.left, t.right].sort().join("|")), o = 24 + 4 * k;
    b[o] = idx; b[o + 1] = (t.left === D.trials[idx][1] ? 1 : 0) | (t.choice === "right" ? 2 : 0);
    dv.setUint16(o + 2, cap(t.rt_ms));
  });
  dv.setUint32(24 + 4 * n, crc32(b.subarray(0, 24 + 4 * n)));
  let s = ""; for (const x of b) s += String.fromCharCode(x);
  return "__PREFIX__" + btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
if (ONLINE) for (const r of unsentList()) post(r).then((ok) => { if (ok) unsent(r, false); });
$("b-again").onclick = (e) => {
  e.preventDefault();
  if (S.result) download(S.result, fileName());
};
$("b-next").onclick = (e) => { e.preventDefault(); location.reload(); };
function fits() {
  $("narrow").style.display = (window.innerWidth < 2 * __SHOW__ + 100 || window.innerHeight < __SHOW__ + 140) ? "block" : "none";
}
window.addEventListener("resize", fits);
fits();
</script>
</body>
</html>
"""


def page_html(data, mode="local", team=None, contact=None, payment=None):
    """mode "local": the in-person offline page; "online": the page serve sends."""
    import html as _h
    if mode not in ("local", "online"):
        _die("page mode %r" % mode)
    team = _h.escape(team) if team else "a research team at Arizona State University"
    contact = ("Contact %s." % _h.escape(contact)) if contact else (
        "Ask the researcher running this session." if mode == "local"
        else "Ask the person who sent you this link.")
    payment = _h.escape(payment) if payment else "There is no payment for taking part."
    out = PAGE
    for k, v in (("__TEAM__", team), ("__CONTACT__", contact), ("__PAYMENT__", payment),
                 ("__N__", str(len(data["trials"]))), ("__BREAK__", str(data["breakEvery"])),
                 ("__SHOW__", str(SHOW)), ("__STUDY__", STUDY), ("__VERSION__", str(VERSION)),
                 ("__MODE__", mode), ("__PREFIX__", CODE_PREFIX)):
        out = out.replace(k, v)
    import re
    left = re.findall(r"__[A-Z]+__", out.replace("__DATA__", ""))
    if left:
        _die("unfilled page fields %s" % sorted(set(left)))
    blob = json.dumps(data, separators=(",", ":"))
    if "</" in blob:
        _die("the page data holds '</'")
    return out.replace("__DATA__", blob)


# ── analyse (here) ───────────────────────────────────────────────────────────
def _result_records(paths):
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        for r in (data if isinstance(data, list) else [data]):
            yield f, r


def check_session(key, r):
    """None if r is a finished session of this build (all 126 pairs exactly
    once, each answer one of its pair's two images), else why not."""
    if not isinstance(r, dict) or r.get("study") != STUDY:
        return "not a result of this study"
    if r.get("build") != key["build"]:
        return "build %s, but the key is build %s" % (r.get("build"), key["build"])
    code, trials = r.get("participant"), r.get("trials")
    want = sorted(tuple(sorted(t)) for t in key["trials"])
    if not r.get("complete") or not isinstance(trials, list) or len(trials) != len(want):
        return "participant %s has %d of %d answers" % (
            code, len(trials) if isinstance(trials, list) else 0, len(want))
    try:
        got = sorted(tuple(sorted((t["left"], t["right"]))) for t in trials)
    except (TypeError, KeyError):
        return "participant %s has a malformed answer" % code
    if got != want:
        return "participant %s's pairs are not the key's pairs" % code
    imgs = key["images"]
    for t in trials:
        rt = t.get("rt_ms")
        if t.get("choice") not in ("left", "right") or t.get("chosen") != t[t["choice"]] \
                or t["chosen"] not in imgs or isinstance(rt, bool) \
                or not isinstance(rt, (int, float)) or not rt >= 0:
            return "participant %s has a malformed answer %s" % (code, str(t)[:200])
    return None


def load_results(key, paths):
    """Every finished session once, checked against the key (check_session).
    A session saved twice (its own file and the researcher's export) counts
    once."""
    people, pilots = {}, set()
    for f, r in _result_records(paths):
        if not isinstance(r, dict) or r.get("study") != STUDY:
            _die("%s: not a result of this study" % f)
        if r.get("build") != key["build"]:
            _die("%s: build %s, but the key is build %s" % (f, r.get("build"), key["build"]))
        code, trials = r.get("participant"), r.get("trials")
        if r.get("pilot"):                      # ...#pilot: never counted
            pilots.add(code)
            continue
        why = check_session(key, r)
        if why:
            _die("%s: %s" % (f, why))
        if code in people:
            if people[code]["trials"] != trials:
                _die("participant %s appears twice with different answers" % code)
            continue
        people[code] = r
    return people, len(pilots)


def _boot_p(d):
    """Two-sided bootstrap p for 'share = 0.5' on the draws d = share* - 0.5
    (pipeline2_provenance._boot_p)."""
    import numpy as np
    d = np.asarray(d)
    return float(min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))))


def holm_intervals(draws, share, alpha=ALPHA):
    """Holm across the comparisons on the two-way bootstrap draws. Each
    comparison's interval is the percentile interval at its Holm step's level
    1 - alpha/(m - step) (step = its rank by p, or the rank of the first
    comparison Holm keeps, if that comes earlier), at the outer order
    statistics, as pipeline2_provenance._boot_ci95 does at 95%. Then the
    interval lies wholly above or below 0.5 exactly when Holm rejects 'share
    = 0.5', so the declared reading (interval above 0.5: preferred; below:
    not preferred; otherwise a tie) is Holm's verdict."""
    import numpy as np
    draws = np.asarray(draws, np.float64)
    n, m = draws.shape
    p = [_boot_p(draws[:, j] - 0.5) for j in range(m)]
    order = sorted(range(m), key=lambda j: (p[j], j))
    stop = m
    for rank, j in enumerate(order):
        if not p[j] < alpha / (m - rank):
            stop = rank
            break
    adj, run = [0.0] * m, 0.0
    for rank, j in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[j]))
        adj[j] = run
    out = [None] * m
    for rank, j in enumerate(order):
        step = min(rank, stop)
        dd = 2.0 * (m - step) / alpha
        D = int(round(dd))
        if abs(D - dd) > 1e-9:
            _die("alpha %g does not give whole-number order statistics" % alpha)
        k = (n - 1) // D
        srt = np.sort(draws[:, j])
        lo, hi = float(srt[k]), float(srt[n - 1 - k])
        reading = ("ours preferred" if lo > 0.5 else
                   "ours not preferred" if hi < 0.5 else "tie")
        if (reading != "tie") != (adj[j] < alpha):
            _die("interval and Holm disagree (comparison %d): a bug" % j)
        out[j] = {"share": float(share[j]), "ci": [lo, hi], "level": 1.0 - alpha / (m - step),
                  "p": p[j], "p_holm": adj[j], "holm_rank": rank, "reading": reading}
    return out


def analyse(key_path, result_paths, out_path=None, n_boot=N_BOOT, seed=BOOT_SEED, quiet=False,
            final=False):
    """Without final: check the files and count sessions, pilots and
    exclusions, and show no preference (safe while collection is open).
    With final (collection closed): the declared analysis, run once."""
    import numpy as np
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    imgs = key["images"]
    people, n_pilot = load_results(key, result_paths)
    if not people:
        _die("no results (%d pilot sessions skipped)" % n_pilot)
    codes = sorted(people)
    fails = {c: sum(1 for t in people[c]["trials"] if imgs[t["chosen"]]["corrupt"]) for c in codes}
    incl = [c for c in codes if fails[c] <= MAX_CHECK_FAILS]
    excl = [c for c in codes if fails[c] > MAX_CHECK_FAILS]
    if not final:
        if not quiet:
            print("study_2afc check: %d finished sessions, %d pilot sessions skipped, %d excluded "
                  "(more than %d of %d attention checks failed), %d included. Every file is "
                  "valid. No preference is shown until collection closes: then run analyse "
                  "--final once." % (len(codes), n_pilot, len(excl), MAX_CHECK_FAILS,
                                     len(key["attention"]), len(incl)))
        return {"n_sessions": len(codes), "n_pilot_skipped": n_pilot, "n_excluded": len(excl),
                "n_included": len(incl)}
    if len(incl) < 2:
        _die("%d participants left after exclusion; the bootstrap needs at least 2" % len(incl))
    tests = [s["index"] for s in key["scenes"] if s["role"] == "test"]
    col = {s: j for j, s in enumerate(tests)}
    X = np.full((len(COMPARISONS), len(incl), len(tests)), np.nan)
    rts = {c: [] for c in COMPARISONS}
    per = []
    for i, c in enumerate(incl):
        for t in people[c]["trials"]:
            a, b = imgs[t["left"]], imgs[t["right"]]
            if a["corrupt"] or b["corrupt"]:
                continue                                   # an attention check
            ms = {a["method"], b["method"]}
            if "ours" not in ms or len(ms) != 2 or a["scene"] != b["scene"]:
                _die("a test pair without exactly one 'ours' image: a key bug")
            cmp = (ms - {"ours"}).pop()
            j = COMPARISONS.index(cmp)
            X[j, i, col[a["scene"]]] = 1.0 if imgs[t["chosen"]]["method"] == "ours" else 0.0
            rts[cmp].append(float(t["rt_ms"]))
    if np.isnan(X).any():
        _die("a participant lacks a test pair: a key bug")
    share = X.mean(axis=(1, 2))
    rng = np.random.default_rng(seed)
    P, Sn = len(incl), len(tests)
    pi = rng.integers(0, P, size=(n_boot, P))
    si = rng.integers(0, Sn, size=(n_boot, Sn))
    draws = np.empty((n_boot, len(COMPARISONS)))
    for j in range(len(COMPARISONS)):
        Xj = X[j]
        draws[:, j] = Xj[pi[:, :, None], si[:, None, :]].mean(axis=(1, 2))
    rows = holm_intervals(draws, share)
    res = {"study": STUDY, "build": key["build"], "n_sessions": len(codes),
           "n_pilot_skipped": n_pilot, "n_excluded": len(excl), "n_included": P, "n_scenes": Sn,
           "exclusion": "more than %d of %d attention checks failed" % (
               MAX_CHECK_FAILS, len(key["attention"])),
           "n_boot": n_boot, "boot_seed": seed, "alpha": ALPHA, "comparisons": {}}
    for j, cmp in enumerate(COMPARISONS):
        r = rows[j]
        r["median_rt_s"] = float(np.median(rts[cmp])) / 1000.0
        r["n_answers"] = int(P * Sn)
        res["comparisons"]["ours vs " + cmp] = r
    for i, c in enumerate(incl):
        per.append({"participant": c, "check_fails": fails[c],
                    "share_ours": {cmp: float(X[j, i].mean()) for j, cmp in enumerate(COMPARISONS)},
                    "median_rt_s": float(np.median([t["rt_ms"] for t in people[c]["trials"]])) / 1000})
    res["participants"] = per
    res["excluded"] = [{"participant": c, "check_fails": fails[c]} for c in excl]
    allrt = [t["rt_ms"] for c in incl for t in people[c]["trials"]]
    res["median_rt_s"] = float(np.median(allrt)) / 1000.0
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if not quiet:
        print("Which view looks real? %d sessions, %d excluded (%s), %d included; %d scenes"
              % (len(codes), len(excl), res["exclusion"], P, Sn))
        print("  %-26s %7s  %-24s %8s %8s  %-19s %7s" % (
            "comparison", "share", "Holm interval (level)", "p", "p Holm", "reading", "RT (s)"))
        for name, r in res["comparisons"].items():
            print("  %-26s %7.3f  [%.3f, %.3f] (%4.1f%%)  %8.4f %8.4f  %-19s %7.2f" % (
                name, r["share"], r["ci"][0], r["ci"][1], 100 * r["level"], r["p"],
                r["p_holm"], r["reading"], r["median_rt_s"]))
        print("  share = how often ours was chosen; intervals: participants and scenes resampled"
              " independently, %d draws" % n_boot)
        if out_path:
            print("  wrote %s" % out_path)
    return res


def _counts(key, paths):
    """(finished sessions, included sessions) without any preference."""
    people, _ = load_results(key, paths)
    imgs = key["images"]
    fails = [sum(1 for t in r["trials"] if imgs[t["chosen"]]["corrupt"]) for r in people.values()]
    return len(people), sum(1 for f in fails if f <= MAX_CHECK_FAILS)


# ── the fallback code (the online page's encode(), read back here) ───────────
def _b64u(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def decode_code(key, text):
    """A participant's WVLR1. code -> the session the page would have sent.
    Raises ValueError if the code was cut, changed or is for another build."""
    import re
    import struct
    import zlib
    s = re.sub(r"\s+", "", text)
    if s.startswith(CODE_PREFIX):
        s = s[len(CODE_PREFIX):]
    try:
        head = _b64u(s[:32])
    except (ValueError, TypeError):
        raise ValueError("not a code")
    if len(head) < 24:
        raise ValueError("the code is too short")
    n = head[23]
    total = 28 + 4 * n
    try:
        raw = _b64u(s[:(4 * total + 2) // 3])
    except (ValueError, TypeError):
        raise ValueError("not a code")
    if len(raw) != total:
        raise ValueError("the code is cut short")
    if zlib.crc32(raw[:-4]) & 0xFFFFFFFF != struct.unpack(">I", raw[-4:])[0]:
        raise ValueError("the checksum does not match: a character was changed or lost")
    if raw[0] != 1:
        raise ValueError("code format %d" % raw[0])
    build = raw[1:7].hex()
    if build != key["build"]:
        raise ValueError("the code is for build %s, the key is build %s" % (build, key["build"]))
    flags = raw[15]
    min_w, min_h, dpr100 = struct.unpack(">HHH", raw[16:22])
    rows = []
    for k in range(n):
        o = 24 + 4 * k
        idx, fl, rt = raw[o], raw[o + 1], struct.unpack(">H", raw[o + 2:o + 4])[0]
        if idx >= len(key["trials"]):
            raise ValueError("pair index %d" % idx)
        a, b = key["trials"][idx]
        left, right = (b, a) if fl & 1 else (a, b)
        choice = "right" if fl & 2 else "left"
        rows.append({"n": k + 1, "left": left, "right": right, "choice": choice,
                     "chosen": right if fl & 2 else left, "rt_ms": rt})
    return {"study": STUDY, "version": VERSION, "build": build,
            "participant": raw[7:15].decode("ascii", "replace"), "pilot": bool(flags & 1),
            "eligible": {"adult": "yes" if flags & 2 else "no",
                         "vision": "yes" if flags & 4 else "no"},
            "complete": True, "mode": "online" if flags & 8 else "local",
            "screen": {"min_w": min_w, "min_h": min_h, "dpr": dpr100 / 100.0,
                       "full_trials": raw[22]},
            "n_trials": n, "trials": rows, "via": "code"}


def _encode_code(key, r):
    """The page's encode() in Python, for the selftest."""
    import struct
    import zlib
    pidx = {tuple(sorted(t)): k for k, t in enumerate(key["trials"])}
    v = r.get("screen") or {}
    cap = lambda x: max(0, min(65535, int(round(x or 0))))
    b = bytearray([1]) + bytes.fromhex(r["build"]) + r["participant"].encode("ascii")
    b.append((1 if r.get("pilot") else 0) | (2 if r["eligible"]["adult"] == "yes" else 0)
             | (4 if r["eligible"]["vision"] == "yes" else 0) | (8 if r.get("mode") == "online" else 0))
    b += struct.pack(">HHH", cap(v.get("min_w")), cap(v.get("min_h")), cap(100 * (v.get("dpr") or 0)))
    b += bytes([min(255, v.get("full_trials") or 0), len(r["trials"])])
    for t in r["trials"]:
        idx = pidx[tuple(sorted((t["left"], t["right"])))]
        b += bytes([idx, (1 if t["left"] == key["trials"][idx][1] else 0)
                    | (2 if t["choice"] == "right" else 0)]) + struct.pack(">H", cap(t["rt_ms"]))
    b += struct.pack(">I", zlib.crc32(bytes(b)) & 0xFFFFFFFF)
    return CODE_PREFIX + base64.urlsafe_b64encode(bytes(b)).decode("ascii").rstrip("=")


def _same_answers(a, b):
    """The same session twice: the same pairs, sides and choices, and the same
    times up to the code's 65535 ms cap."""
    ta, tb = a.get("trials") or [], b.get("trials") or []
    return len(ta) == len(tb) and all(
        (x["left"], x["right"], x["choice"]) == (y["left"], y["right"], y["choice"])
        and min(x["rt_ms"], 65535) == min(y["rt_ms"], 65535) for x, y in zip(ta, tb))


def _save_session(out_dir, key, r):
    """Write a checked session to results/ (pilots to pilots/). Returns
    "saved", "again" (the same session was already there) or "conflict"."""
    pilot = bool(r.get("pilot"))
    d = Path(out_dir) / ("pilots" if pilot else "results")
    d.mkdir(parents=True, exist_ok=True)
    dest = d / ("street_study_%s%s.json" % ("PILOT_" if pilot else "", r["participant"]))
    if dest.exists():
        old = json.loads(dest.read_text(encoding="utf-8"))
        return "again" if _same_answers(old, r) else "conflict"
    if not pilot and len(list(d.glob("*.json"))) >= MAX_FILES:
        return "full"
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(r), encoding="utf-8")
    os.replace(str(tmp), str(dest))
    return "saved"


def import_code(out_dir, sources):
    """Codes pasted from participants' messages (text or files) -> result files."""
    import re
    out_dir = Path(out_dir)
    key = json.loads((out_dir / "key.json").read_text(encoding="utf-8"))
    texts = []
    for s in sources:
        p = Path(s)
        texts.append(p.read_text(encoding="utf-8", errors="replace") if p.is_file() else s)
    found = [m.group(0) for t in texts
             for m in re.finditer(re.escape(CODE_PREFIX) + r"[A-Za-z0-9_\-\s]+", t)]
    if not found:
        _die("no code found (codes start with %s)" % CODE_PREFIX)
    n_new = 0
    for c in found:
        try:
            r = decode_code(key, c)
        except ValueError as e:
            print("  NOT IMPORTED (%s): %s..." % (e, c[:24]))
            continue
        why = check_session(key, r)
        if not why and not re.fullmatch(CODE_RE, r["participant"]):
            why = "participant code %r" % r["participant"]
        if why:
            print("  NOT IMPORTED (%s)" % why)
            continue
        got = _save_session(out_dir, key, r)
        n_new += got == "saved"
        print("  %s%s: %s" % ("pilot " if r["pilot"] else "", r["participant"], {
            "saved": "saved", "again": "already there (same answers)",
            "conflict": "NOT IMPORTED: this code already holds other answers",
            "full": "NOT IMPORTED: results/ is full"}[got]))
    print("import-code: %d new session file(s)" % n_new)
    return n_new


# ── serve (here): the online page from this PC ───────────────────────────────
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")
CLOSED_PAGE = (b'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
               b'content="width=device-width, initial-scale=1"><title>Which view looks real?</title>'
               b'<style>body{margin:0;background:#2a2a2a;color:#e6e6e6;font:17px/1.5 "Segoe UI",'
               b'system-ui,-apple-system,Roboto,sans-serif}main{max-width:720px;margin:40px auto;'
               b'padding:0 24px}</style></head><body><main><h1>This study has closed</h1><p>Thank '
               b'you for your interest. No more answers are being collected.</p></main></body>'
               b'</html>')


def _parse_close(s):
    import datetime
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.datetime.strptime(s, fmt).astimezone()
        except ValueError:
            pass
    _die("--close %r: use YYYY-MM-DD HH:MM:SS (this PC's time)" % s)


def make_server(out_dir, port=8765, close=None, max_included=MAX_INCLUDED, grace_h=GRACE_H,
                log=print):
    """The online page at http://127.0.0.1:<port>/<token>/ and its answers at
    .../result, nothing else. Returns (server, info); call serve_forever."""
    import datetime
    import re
    import secrets
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    out_dir = Path(out_dir)
    key = json.loads((out_dir / "key.json").read_text(encoding="utf-8"))
    pg = (key.get("pages") or {}).get("online")
    if not pg:
        _die("%s has no online page: rebuild it with this study_2afc.py" % (out_dir / "key.json"))
    page = (out_dir / pg["file"]).read_bytes()
    if _sha1(page) != pg["sha1"]:
        _die("%s is not the page key.json names (its sha1 differs)" % pg["file"])
    tok_file = out_dir / "serve_token.txt"
    if not tok_file.exists():
        tok_file.write_text(secrets.token_urlsafe(9), encoding="ascii")
    token = tok_file.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", token):
        _die("%s is malformed" % tok_file)
    res_dir = out_dir / "results"
    res_dir.mkdir(exist_ok=True)
    (out_dir / "pilots").mkdir(exist_ok=True)
    close_dt = close if close is not None else _parse_close(CLOSE)
    posts_until = close_dt + datetime.timedelta(hours=grace_h)
    lock = threading.Lock()
    state = {"sessions": 0, "included": 0}

    def recount():
        try:
            state["sessions"], state["included"] = (
                _counts(key, [res_dir]) if any(res_dir.glob("*.json")) else (0, 0))
        except SystemExit as e:
            log("WARNING: %s" % e)
    recount()
    now = lambda: datetime.datetime.now().astimezone()
    is_open = lambda: now() <= close_dt and state["included"] < max_included
    base = "/" + token

    class Handler(BaseHTTPRequestHandler):
        server_version = "study"
        sys_version = ""

        def log_message(self, *args):           # no addresses, no paths
            pass

        def _reply(self, code, body, ctype="text/plain; charset=utf-8", headers=()):
            self.send_response(code)
            for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))),
                         ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                         ("Referrer-Policy", "no-referrer"), ("X-Robots-Tag", "noindex, nofollow"),
                         ("X-Frame-Options", "DENY")) + tuple(headers):
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code, obj):
            self._reply(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):
            p = self.path.split("?", 1)[0]
            if p == base:
                self._reply(301, b"", headers=(("Location", base + "/"),))
            elif p == base + "/":
                self._reply(200, page if is_open() else CLOSED_PAGE, "text/html; charset=utf-8",
                            headers=(("Content-Security-Policy", CSP),))
            elif p == base + "/ping":
                self._reply(200, b"ok")
            else:
                self._reply(404, b"Not found")

        do_HEAD = do_GET

        def do_POST(self):
            if self.path.split("?", 1)[0] != base + "/result":
                self._reply(404, b"Not found")
                return
            if now() > posts_until:
                self._json(403, {"ok": False, "why": "the study has closed"})
                return
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._json(411, {"ok": False, "why": "no length"})
                return
            if n <= 0 or n > MAX_BODY:
                self.close_connection = True
                self._json(413, {"ok": False, "why": "too large"})
                return
            try:
                r = json.loads(self.rfile.read(n).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"ok": False, "why": "not JSON"})
                return
            why = check_session(key, r)
            if not why and not re.fullmatch(CODE_RE, str(r.get("participant"))):
                why = "participant code"
            if why:
                log("%s  REFUSED a session: %s" % (now().strftime("%Y-%m-%d %H:%M:%S"), why))
                self._json(400, {"ok": False, "why": why})
                return
            with lock:
                got = _save_session(out_dir, key, r)
                if got == "saved" and not r.get("pilot"):
                    recount()
            stamp = now().strftime("%Y-%m-%d %H:%M:%S")
            if got in ("saved", "again"):
                if got == "saved":
                    log("%s  %s %s saved  (%d finished, %d included)" % (
                        stamp, "pilot" if r.get("pilot") else "session", r["participant"],
                        state["sessions"], state["included"]))
                self._json(200, {"ok": True})
            else:
                log("%s  REFUSED %s: %s" % (stamp, r["participant"], got))
                self._json(409 if got == "conflict" else 503, {"ok": False, "why": got})

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    info = {"token": token, "port": httpd.server_address[1], "close": close_dt,
            "posts_until": posts_until, "state": state, "build": key["build"],
            "page_sha1": pg["sha1"], "is_open": is_open}
    return httpd, info


def _find_cloudflared(given=None):
    import shutil
    cands = [given] if given else []
    cands.append(shutil.which("cloudflared"))
    for env, sub in (("ProgramFiles(x86)", "cloudflared"), ("ProgramFiles", "cloudflared"),
                     ("LOCALAPPDATA", os.path.join("Microsoft", "WinGet", "Links"))):
        if os.environ.get(env):
            cands.append(os.path.join(os.environ[env], sub, "cloudflared.exe"))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


class _Tunnel:
    """cloudflared's quick tunnel (no account) to the local server. Each start
    gives a new address, and Cloudflare can take minutes to publish one, or
    never publish it (16 Dec: one address was never published, the next
    answered after 3.5 minutes). So a new address becomes the link to send
    only once it answers from the internet; one that does not answer within
    WAIT_S is dropped for a new tunnel, and so is a working link that misses
    FAILS checks in a row. The working link is printed and written to
    link.txt each time; while there is none, link.txt says so."""

    WAIT_S, POLL_S = 480.0, 5.0     # a new address must answer within 8 minutes
    CHECK_S, FAILS = 120.0, 5       # then it is checked every 2 minutes
    RESTART_S = 15.0

    def __init__(self, exe, port, token, out_dir, log=print, probe=None, timing=None):
        import threading
        self.exe, self.port, self.token, self.out_dir, self.log = exe, port, token, out_dir, log
        self.probe = probe or self._ping
        for k, v in (timing or {}).items():
            setattr(self, k, v)
        self.proc, self.stopping, self.link, self.announced = None, False, None, False
        self.gen, self.replacing = 0, False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def _ping(link):
        import urllib.request
        try:
            with urllib.request.urlopen(link + "ping", timeout=10) as r:
                return r.read() == b"ok"
        except Exception:
            return False

    @staticmethod
    def _span(s):
        return "%d minutes" % round(s / 60) if s >= 60 else "%g s" % s

    def _write_link(self, text):
        (Path(self.out_dir) / "link.txt").write_text(text + "\n", encoding="ascii")

    def _run(self):
        import re
        import subprocess
        import threading
        pat = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com")
        cmd = list(self.exe) if isinstance(self.exe, (list, tuple)) else [self.exe]
        while not self.stopping:
            self._write_link("(no working link yet: a tunnel is starting; see the server window)")
            self.gen += 1
            self.replacing = False
            self.proc = subprocess.Popen(
                cmd + ["tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:%d" % self.port],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace")
            got, head = None, []
            for line in self.proc.stdout:
                if got is None:
                    head.append(line.rstrip())
                    m = pat.search(line)
                    if m:
                        got = m.group(0) + "/" + self.token + "/"
                        self.log("\nNew tunnel address: %s\n  waiting until it answers from the "
                                 "internet before it is the link to send (Cloudflare can take a "
                                 "few minutes) ..." % got)
                        threading.Thread(target=self._watch, args=(self.gen, self.proc, got),
                                         daemon=True).start()
            rc = self.proc.wait()
            if self.stopping:
                break
            had = self.link is not None
            self.link = None
            if not self.replacing:
                self.log("\nThe tunnel stopped (cloudflared exit %s). A new one starts in %s%s"
                         % (rc, self._span(self.RESTART_S),
                            ", and THE LINK WILL CHANGE: send the new one to people who have "
                            "not finished." if had else "."))
                if got is None:
                    self.log("cloudflared said:\n  " + "\n  ".join(head[-12:]))
            time.sleep(self.RESTART_S)

    def _watch(self, gen, proc, link):
        live = lambda: gen == self.gen and not self.stopping and proc.poll() is None
        t_end = time.monotonic() + self.WAIT_S
        while live() and not self.probe(link):
            if time.monotonic() >= t_end:
                if live():
                    self.log("  it did not answer within %s (Cloudflare did not publish it): "
                             "starting a new tunnel." % self._span(self.WAIT_S))
                    self.replacing = True
                    proc.terminate()
                return
            time.sleep(self.POLL_S)
        if not live():
            return
        self._announce(link)
        fails = 0
        while True:
            time.sleep(self.CHECK_S)
            if not live():
                return
            fails = 0 if self.probe(link) else fails + 1
            if fails >= self.FAILS:
                if live():
                    self.log("\nThe link stopped answering (%d checks in a row): starting a new "
                             "tunnel. THE LINK WILL CHANGE: send the new one to people who have "
                             "not finished." % fails)
                    self.replacing = True
                    proc.terminate()
                return

    def _announce(self, link):
        again = self.announced
        self.link, self.announced = link, True
        self._write_link(link)
        self.log("\n" + "=" * 78 + "\n  SEND THIS LINK:  %s\n  checked: it works from the "
                 "internet.%s\n  Try it yourself first with #pilot at the end (a pilot is never "
                 "counted).\n  Also saved in %s\n" % (
                     link, "\n  It REPLACES the earlier link: send it to people who have not "
                     "finished." if again else "", Path(self.out_dir) / "link.txt") + "=" * 78)

    def stop(self):
        self.stopping = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def serve(out_dir, port=8765, close=CLOSE, max_included=MAX_INCLUDED, tunnel=False,
          cloudflared=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)   # each save shows at once, even in a log
    except (AttributeError, ValueError):
        pass
    exe = None
    if tunnel:
        exe = _find_cloudflared(cloudflared)
        if not exe:
            _die("cloudflared was not found. Install it once (in PowerShell):\n"
                 "    winget install --id Cloudflare.cloudflared -e\n"
                 "then open a NEW PowerShell window and run this again "
                 "(or pass --cloudflared <path to cloudflared.exe>).")
    httpd, info = make_server(out_dir, port, _parse_close(close), max_included)
    st = info["state"]
    print("study_2afc serve: build %s, online page sha1 %s" % (info["build"], info["page_sha1"][:12]))
    print("  answers go to %s (pilots to %s)" % (Path(out_dir) / "results", Path(out_dir) / "pilots"))
    print("  open for new sessions until %s or %d included sessions; answers of sessions under "
          "way are taken until %s" % (info["close"].strftime("%Y-%m-%d %H:%M %Z"), max_included,
                                       info["posts_until"].strftime("%Y-%m-%d %H:%M %Z")))
    print("  so far: %d finished, %d included%s" % (st["sessions"], st["included"],
                                                    "" if info["is_open"]() else "  -> CLOSED"))
    print("  on this PC: http://127.0.0.1:%d/%s/  (add #pilot for a try-out)" % (
        info["port"], info["token"]))
    if os.name == "nt":
        try:                                    # no sleep while serving (the screen may turn off)
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            print("  this PC will not go to sleep while this runs; keep it plugged in and online")
        except Exception:
            pass
    tun = _Tunnel(exe, info["port"], info["token"], out_dir) if exe else None
    if not tun:
        print("  (no --tunnel: only this PC can open the page)")
    print("  Ctrl+C stops it; the link then stops working.")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        if tun:
            tun.stop()
        httpd.server_close()


# ── selftest (here): a fake Sol tree, placeholder images, simulated people ───
def _fake_sol(root, rng):
    """A Sol-shaped tree: both runs' real_stereo.json and per-pair images on a
    512 x 512 canvas with a nuScenes-sized view (260 x 462). Every image is
    labelled with its method, so the placeholder page shows what is where."""
    import cv2
    import numpy as np
    root = Path(root)
    wb2 = "compositional_parity_wb25_fake_est_sft"
    runs = {k: root / v for k, v in SOL_RUNS.items()}
    for d in runs.values():
        d.mkdir(parents=True, exist_ok=True)
    pairs, pairs2 = {}, {}
    r0, r1, c0, c1 = 126, 386, 25, 487
    colours = {"target": (90, 90, 90), "ours": (60, 140, 60), "telea": (140, 60, 60),
               "flash3d": (60, 60, 160), "flash3d_re10k": (150, 120, 40)}
    for i in range(N_PAIRS):
        pid = "n%03d__CAM_FRONT__%d" % (i, 1000 + i)
        scene = "scene-%04d" % rng.integers(0, 145)
        dis = float(rng.uniform(0.0, 0.3))
        row = {"cluster": scene, "shares": {"covered": 1 - dis, "sky": 0.0, "dis": dis}}
        pairs[pid], pairs2[pid] = row, dict(row)
    tag = "abc123def456"
    summ = {wb2: {}, wb2 + "+seen": {}, "coarse": {}, "left": {}, "seen": {}, "seen_inpaint": {}}
    st_wb = {"n_pairs": N_PAIRS, "n_clusters": 145, "pairs_tag": tag, "keep_seen": True,
             "seed": 0, "externals": {}, "summary": summ, "pairs": pairs}
    summ2 = {"cn+seen": {}, "est+seen": {}, "flash3d": {}, "flash3d_re10k": {}}
    st_ud = {"n_pairs": N_PAIRS, "n_clusters": 145, "pairs_tag": tag, "keep_seen": True,
             "seed": 0, "externals": {"flash3d": "x", "flash3d_re10k": "y"},
             "summary": summ2, "pairs": pairs2}
    (runs["wb25"] / "real_stereo.json").write_text(json.dumps(st_wb))
    (runs["ud_seen"] / "real_stereo.json").write_text(json.dumps(st_ud))
    ranked = rank_pairs(st_wb)
    for r in ranked[:N_FETCH]:
        pid = r["pid"]
        base = np.zeros((512, 512, 3), np.uint8)
        tex = cv2.GaussianBlur(rng.integers(0, 255, (512, 512, 3)).astype(np.uint8), (0, 0), 6)
        base[r0:r1, c0:c1] = tex[r0:r1, c0:c1]
        holes = np.zeros((512, 512), np.uint8)
        for _ in range(3):
            y, x = int(rng.integers(r0, r1)), int(rng.integers(c0, c1))
            cv2.circle(holes, (x, y), int(rng.integers(8, 50)), 1, -1)
        holes[:r0] = holes[r1:] = 0
        holes[:, :c0] = holes[:, c1:] = 0
        seen = base.copy()
        seen[holes > 0] = 127
        imgs = {"target": base}
        for m in ("telea", "ours", "flash3d", "flash3d_re10k"):
            im = base.copy() if m in ("telea", "ours") else cv2.GaussianBlur(base, (0, 0), 2)
            fill = np.zeros_like(im)
            fill[:] = colours[m]
            if m in ("telea", "ours"):
                im[holes > 0] = fill[holes > 0]
            else:
                im = cv2.addWeighted(im, 0.6, fill, 0.4, 0)
            for yy in range(r0 + 30, r1, 70):
                for xx in range(c0 + 5, c1 - 60, 150):
                    cv2.putText(im, m.upper(), (xx, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2)
            cv2.putText(im, "scene %s" % r["scene"][-3:], (c0 + 10, r0 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            imgs[m] = im
        out = {"target": imgs["target"], "seen": seen, "seen_inpaint": imgs["telea"],
               wb2 + "+seen": imgs["ours"]}
        for nm, im in out.items():
            cv2.imwrite(str(runs["wb25"] / ("%s_%s.png" % (pid, nm))), im)
        for nm, im in (("flash3d", imgs["flash3d"]), ("flash3d_re10k", imgs["flash3d_re10k"]),
                       ("seen", seen), ("seen_inpaint", imgs["telea"])):
            cv2.imwrite(str(runs["ud_seen"] / ("%s_%s.png" % (pid, nm))), im)
    return root


def simulate(key, out_dir, n, rates, rng, check_fails=None, sd_person=0.3, sd_scene=0.3,
             tag="sim"):
    """n simulated sessions: P(choose ours) = logistic(logit(rate) + person
    and scene effects) per comparison; check_fails[i] attention checks
    failed by person i."""
    import numpy as np
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = key["images"]
    logit = lambda q: np.log(q / (1 - q))
    scene_fx = {s["index"]: rng.normal(0, sd_scene) for s in key["scenes"]}
    for i in range(n):
        code = "%s%05d" % (tag.upper()[:3], i)
        pfx = rng.normal(0, sd_person)
        nfail = (check_fails or [0] * n)[i]
        order = rng.permutation(len(key["trials"]))
        att_seen, rows = 0, []
        for k, ti in enumerate(order):
            a, b = key["trials"][ti]
            left, right = (a, b) if rng.random() < 0.5 else (b, a)
            A, B = imgs[left], imgs[right]
            if A["corrupt"] or B["corrupt"]:
                bad = left if A["corrupt"] else right
                good = right if bad == left else left
                chosen = bad if att_seen < nfail else good
                att_seen += 1
            else:
                ours, other = (left, right) if A["method"] == "ours" else (right, left)
                q = rates[imgs[other]["method"]]
                pr = 1 / (1 + np.exp(-(logit(q) + pfx + scene_fx[A["scene"]])))
                chosen = ours if rng.random() < pr else other
            rows.append({"n": k + 1, "left": left, "right": right,
                         "choice": "left" if chosen == left else "right", "chosen": chosen,
                         "rt_ms": int(rng.integers(600, 6000))})
        res = {"study": STUDY, "version": VERSION, "build": key["build"], "participant": code,
               "eligible": {"adult": "yes", "vision": "yes"}, "complete": True,
               "n_trials": len(rows), "trials": rows}
        (out_dir / ("street_study_%s.json" % code)).write_text(json.dumps(res))


def selftest(work):
    import numpy as np
    work = Path(work)
    if work.exists() and any(work.iterdir()):
        _die("--work %s must be empty or new" % work)
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    n_ok = [0]

    def check(cond, what):
        if not cond:
            _die("SELFTEST FAILED: " + what)
        n_ok[0] += 1
        print("  ok  " + what)

    print("1. fetch on a fake Sol tree")
    sol = _fake_sol(work / "sol", rng)
    tar = work / "study_2afc_src.tar"
    fetch(sol, tar)
    with tarfile.open(str(tar)) as tf:
        names = tf.getnames()
    check(len([n for n in names if n.endswith(".png")]) == N_FETCH * len(KINDS),
          "the tar holds %d pairs x %d images" % (N_FETCH, len(KINDS)))
    man = json.loads(tarfile.open(str(tar)).extractfile("study_2afc_src/manifest.json").read())
    dis = [r["dis"] for r in man["ranked"]]
    check(dis == sorted(dis, reverse=True), "ranked by disoccluded share, largest first")
    check(len({r["scene"] for r in man["ranked"]}) == len(man["ranked"]), "one pair per scene")
    check(all(man["seen_identical_across_runs"].values()), "kept pixels identical across runs")

    print("2. build, twice (deterministic)")
    key = build(tar, work / "build")
    key2 = build(tar, work / "build_again")
    h1 = (work / "build" / "street_study.html").read_bytes()
    h2 = (work / "build_again" / "street_study.html").read_bytes()
    check(key["build"] == key2["build"] and h1 == h2, "the same tar gives the same page")
    check(len(key["trials"]) == N_TEST * len(COMPARISONS) + N_CHECK,
          "%d trials" % (N_TEST * len(COMPARISONS) + N_CHECK))
    check(sum(1 for s in key["scenes"] if s["role"] == "test") == N_TEST
          and len(key["attention"]) == N_CHECK, "40 test scenes, 6 attention checks")
    check(len(key["images"]) == N_TEST * 4 + N_CHECK * 2, "172 images, each its own code")
    for s in key["scenes"]:
        y, x = s["window_yx"]
        r0, r1, c0, c1 = s["rect"]
        if not (r0 <= y and y + WIN <= r1 and c0 <= x and x + WIN <= c1):
            _die("SELFTEST FAILED: window outside the scored region at scene %d" % s["index"])
    check(True, "every window lies inside its scored region")
    import re
    for mode, pg in key["pages"].items():
        raw = (work / "build" / pg["file"]).read_bytes()
        check(_sha1(raw) == pg["sha1"], "%s page: the file is the one key.json names" % mode)
        html = raw.decode("utf-8")
        check(all(c in html for c in key["images"]) and key["build"] in html,
              "%s page: holds every image code and the build id" % mode)
        head, rest = html.split("const D = ", 1)
        blob, tail = rest.split("\n", 1)
        shell = head + tail
        data = json.loads(blob.rstrip().rstrip(";"))
        check(set(data) == {"build", "trials", "breakEvery", "blankMs", "images"}
              and all(len(c) == 8 for c in data["images"]),
              "%s page: its data is opaque codes and images only" % mode)
        credit = re.search(r'<p class="small" id="credit".*?</p>', shell, re.S)
        end = shell.index('id="s-end"')
        check(credit is not None and credit.start() > end
              and shell.index('id="s-inelig"') > credit.start(),
              "%s page: the dataset credit is on the end screen only" % mode)
        bare = (shell[:credit.start()] + shell[credit.end():]).lower()
        check(not any(m in bare for m in ("flash3d", "telea", "ours", "scenelift", "wb2",
                                          "nuscenes", "controlnet")),
              "%s page: its text names no method and, before the end, no dataset" % mode)
        check("http://" not in html and "https://" not in html,
              "%s page: loads nothing from the web" % mode)
        check(('ONLINE = "%s" === "online"' % mode) in html, "%s page: its mode is set" % mode)
    lo = (work / "build" / "street_study.html").read_bytes().decode("utf-8")
    on = (work / "build" / "street_study_online.html").read_bytes().decode("utf-8")
    check(lo.split("const D = ", 1)[1].split("\n", 1)[0] == on.split("const D = ", 1)[1].split("\n", 1)[0],
          "both pages carry the same trials and images")
    firsts = [imgs_m for imgs_m in (key["images"][t[0]]["method"] for t in key["trials"]
                                    if not key["images"][t[0]]["corrupt"]
                                    and not key["images"][t[1]]["corrupt"])]
    frac_first = sum(1 for m in firsts if m == "ours") / float(len(firsts))
    check(0.3 < frac_first < 0.7, "ours is not always first in the page's list (%.2f)" % frac_first)

    print("3. the crop window")
    d = np.zeros((512, 512), bool)
    d[130:140, 30:40] = True                     # a small hole at the top-left corner
    d[300:360, 300:400] = True                   # the largest
    pos, info = crop_window(d, (126, 386, 25, 487))
    check(pos == (min(max(int(round(329.5 - 96)), 126), 386 - WIN),
                  min(max(int(round(349.5 - 96)), 25), 487 - WIN)),
          "centred on the largest component, shifted to fit")
    pos, info = crop_window(d, (126, 300, 25, 487))
    check(pos is None and "smaller" in info, "a region lower than 192 rows has no window")
    pos, info = crop_window(np.zeros((512, 512), bool), (126, 386, 25, 487))
    check(pos is None and "no disocclusion" in info, "no hole, no window")

    print("4. the analysis on simulated participants")
    rates = {"telea": 0.8, "flash3d": 0.5, "flash3d_re10k": 0.2}
    res_dir = work / "results"
    simulate(key, res_dir, 13, rates, rng, check_fails=[0] * 12 + [1])
    simulate(key, res_dir, 2, rates, rng, check_fails=[2, 5], tag="bad")
    # the researcher's export repeats two sessions: they must count once
    dup = [json.loads(p.read_text()) for p in sorted(res_dir.glob("*.json"))[:2]]
    (res_dir / "street_study_all_2_sessions.json").write_text(json.dumps(dup))
    # a pilot session (street_study.html#pilot) must never count
    pil = json.loads(sorted(res_dir.glob("street_study_SIM*.json"))[0].read_text())
    pil["participant"], pil["pilot"] = "PILOT001", True
    (res_dir / "street_study_PILOT_PILOT001.json").write_text(json.dumps(pil))
    chk = analyse(work / "build" / "key.json", [res_dir])
    check(set(chk) == {"n_sessions", "n_pilot_skipped", "n_excluded", "n_included"}
          and chk["n_pilot_skipped"] == 1, "without --final: counts only, no preference shown")
    res = analyse(work / "build" / "key.json", [res_dir], work / "analysis.json", final=True)
    check(res["n_sessions"] == 15 and res["n_excluded"] == 2 and res["n_included"] == 13
          and res["n_pilot_skipped"] == 1,
          "15 sessions, the 2 with more than one failed check excluded, duplicates once, "
          "the pilot skipped")
    c = res["comparisons"]
    check(c["ours vs telea"]["reading"] == "ours preferred", "0.8 reads as preferred")
    check(c["ours vs flash3d_re10k"]["reading"] == "ours not preferred",
          "0.2 reads as not preferred")
    check(abs(c["ours vs telea"]["share"] - 0.8) < 0.1 and
          abs(c["ours vs flash3d_re10k"]["share"] - 0.2) < 0.1, "shares near the truth")
    levels = sorted(r["level"] for r in c.values())
    check(abs(levels[-1] - (1 - ALPHA / 3)) < 1e-12, "the smallest p is read at 1 - alpha/3")

    print("5. false positives at a true 0.5 (200 studies, 13 people, no effects)")
    kk = {"images": key["images"], "trials": key["trials"], "scenes": key["scenes"],
          "build": key["build"], "attention": key["attention"]}
    hits, n_sim = 0, 200
    sim_dir = work / "sim_null"
    for s in range(n_sim):
        dd = sim_dir / ("%03d" % s)
        simulate(kk, dd, 13, {k: 0.5 for k in COMPARISONS}, np.random.default_rng(100 + s),
                 sd_person=0.0, sd_scene=0.0)
        r = analyse(work / "build" / "key.json", [dd], quiet=True, n_boot=1000, final=True)
        hits += any(v["reading"] != "tie" for v in r["comparisons"].values())
    check(hits <= 0.09 * n_sim, "family-wise false positives %d of %d (<= 9%%)" % (hits, n_sim))

    print("6. the reader refuses bad files")
    bad = json.loads(sorted(res_dir.glob("street_study_SIM*.json"))[0].read_text())
    bad["trials"] = bad["trials"][:-1]
    bad["participant"] = "SHORT001"
    (work / "bad1").mkdir()
    (work / "bad1" / "x.json").write_text(json.dumps(bad))
    try:
        load_results(key, [work / "bad1"])
        _die("SELFTEST FAILED: a short session was accepted")
    except SystemExit as e:
        check("answers" in str(e), "a short session is refused")
    bad = json.loads(sorted(res_dir.glob("street_study_SIM*.json"))[0].read_text())
    bad["build"] = "000000000000"
    (work / "bad2").mkdir()
    (work / "bad2" / "x.json").write_text(json.dumps(bad))
    try:
        load_results(key, [work / "bad2"])
        _die("SELFTEST FAILED: a session from another build was accepted")
    except SystemExit as e:
        check("build" in str(e), "a session from another build is refused")
    (work / "build_again" / "results" / "street_study_X.json").write_text("{}")
    try:
        build(tar, work / "build_again")
        _die("SELFTEST FAILED: a rebuild over existing results went ahead")
    except SystemExit as e:
        check("refusing" in str(e), "a rebuild over existing results is refused")

    print("7. the server (online page, answers, close)")
    import datetime
    import http.client
    import threading
    srv_dir = work / "build"
    log_lines = []
    far = datetime.datetime.now().astimezone() + datetime.timedelta(days=30)

    def start(**kw):
        h, inf = make_server(srv_dir, 0, log=log_lines.append, **kw)
        threading.Thread(target=h.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return h, inf

    def req(inf, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", inf["port"], timeout=20)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        out = (r.status, dict(r.getheaders()), r.read())
        c.close()
        return out

    httpd, inf = start(close=far)
    tok = inf["token"]
    st, hd, bd = req(inf, "GET", "/%s/" % tok)
    check(st == 200 and _sha1(bd) == key["pages"]["online"]["sha1"]
          and "connect-src 'self'" in hd.get("Content-Security-Policy", ""),
          "the server sends exactly the online page, locked to itself")
    check(req(inf, "GET", "/%s" % tok)[0] == 301 and req(inf, "GET", "/")[0] == 404
          and req(inf, "GET", "/%sx/" % tok)[0] == 404 and req(inf, "GET", "/%s/key.json" % tok)[0] == 404
          and req(inf, "POST", "/result", "{}")[0] == 404,
          "nothing else answers: only the secret path, no files")
    sess = json.loads(sorted(res_dir.glob("street_study_SIM*.json"))[0].read_text())
    sess.update(participant="TESTAAA2", mode="online",
                screen={"min_w": 1280, "min_h": 650, "dpr": 1.25, "full_trials": 126})
    post = lambda r, h=None: req(inf, "POST", "/%s/result" % tok, json.dumps(r).encode(), h)
    st, _, bd = post(sess)
    saved = srv_dir / "results" / "street_study_TESTAAA2.json"
    check(st == 200 and json.loads(bd)["ok"] and saved.exists()
          and json.loads(saved.read_text()) == sess, "a finished session is saved as sent")
    check(post(sess)[0] == 200 and len(list((srv_dir / "results").glob("*.json"))) == 1,
          "sending it again is harmless (one file)")
    other = json.loads(json.dumps(sess))
    t0 = other["trials"][0]
    t0["choice"] = "right" if t0["choice"] == "left" else "left"
    t0["chosen"] = t0[t0["choice"]]
    check(post(other)[0] == 409 and json.loads(saved.read_text()) == sess,
          "other answers under the same code are refused, the file kept")
    short = dict(sess, participant="TESTAAA3", trials=sess["trials"][:-1])
    wrongb = dict(sess, participant="TESTAAA4", build="000000000000")
    badcode = dict(sess, participant="../../x")
    bad_rt = json.loads(json.dumps(sess))
    bad_rt["participant"], bad_rt["trials"][5]["rt_ms"] = "TESTAAA5", "1"
    check(all(post(r)[0] == 400 for r in (short, wrongb, badcode, bad_rt))
          and req(inf, "POST", "/%s/result" % tok, b"not json")[0] == 400,
          "short, other-build, bad-code, bad-time and non-JSON sessions are refused")
    st, _, _ = req(inf, "POST", "/%s/result" % tok, b"{}", {"Content-Length": str(MAX_BODY + 1)})
    check(st == 413, "an oversized upload is refused before it is read")
    check(len(list((srv_dir / "results").glob("*"))) == 1, "nothing refused was written")
    pil = dict(sess, participant="PLTAAAA2", pilot=True)
    check(post(pil)[0] == 200 and (srv_dir / "pilots" / "street_study_PILOT_PLTAAAA2.json").exists()
          and len(list((srv_dir / "results").glob("*.json"))) == 1,
          "a pilot is saved in pilots/, never in results/")
    httpd.shutdown()
    httpd.server_close()
    now = datetime.datetime.now().astimezone()
    httpd, inf = start(close=now - datetime.timedelta(hours=1))
    tok = inf["token"]
    st, _, bd = req(inf, "GET", "/%s/" % tok)
    late = dict(sess, participant="LATEAAA2")
    st2 = req(inf, "POST", "/%s/result" % tok, json.dumps(late).encode())[0]
    check(st == 200 and b"has closed" in bd and st2 == 200,
          "after the close: no new sessions, answers of sessions under way still taken")
    httpd.shutdown()
    httpd.server_close()
    httpd, inf = start(close=now - datetime.timedelta(hours=GRACE_H + 1))
    late2 = dict(sess, participant="LATEAAA3")
    check(req(inf, "POST", "/%s/result" % inf["token"], json.dumps(late2).encode())[0] == 403,
          "a day after the close nothing is taken")
    httpd.shutdown()
    httpd.server_close()
    n_res, n_inc = _counts(key, [srv_dir / "results"])
    httpd, inf = start(close=far, max_included=n_inc)
    check(n_inc >= 1 and b"has closed" in req(inf, "GET", "/%s/" % inf["token"])[2],
          "at the included cap the page closes (%d included)" % n_inc)
    httpd.shutdown()
    httpd.server_close()
    check(log_lines and not any("127.0.0.1" in ln for ln in log_lines)
          and all("saved" in ln or "REFUSED" in ln for ln in log_lines),
          "the server logs no addresses, only saves and refusals")

    print("8. the fallback code")
    code = _encode_code(key, sess)
    back = decode_code(key, code)
    check(len(code) < 800 and back["participant"] == sess["participant"]
          and back["trials"] == sess["trials"] and back["screen"] == sess["screen"],
          "a session survives the code (%d characters)" % len(code))
    broken = code[:300] + ("A" if code[300] != "A" else "B") + code[301:]
    try:
        decode_code(key, broken)
        _die("SELFTEST FAILED: a changed code was read")
    except ValueError as e:
        check("checksum" in str(e), "a changed character is caught")
    try:
        decode_code(key, code[:500])
        _die("SELFTEST FAILED: a cut code was read")
    except ValueError as e:
        check("cut" in str(e), "a cut code is caught")
    msg = work / "messages.txt"
    wrapped = "\n".join(code[i:i + 70] for i in range(0, len(code), 70))
    other_s = dict(sess, participant="CDDEAAA2")
    msg.write_text("hi, here it is:\n%s\nthanks!\n\n%s done" % (wrapped, _encode_code(key, other_s)))
    imp = work / "import_dir"
    imp.mkdir()
    (imp / "key.json").write_text(json.dumps(key))
    check(import_code(imp, [str(msg)]) == 2 and import_code(imp, [str(msg)]) == 0
          and len(list((imp / "results").glob("*.json"))) == 2,
          "codes inside messages, wrapped or not, import once")
    check(_counts(key, [imp / "results"])[0] == 2, "imported sessions read like the others")

    print("9. the tunnel (a stand-in cloudflared, no internet)")
    fake = work / "fake_cloudflared.py"
    fake.write_text("import os, time\nprint('INF |  https://fake-%d-tunnel.trycloudflare.com  |' "
                    "% os.getpid(), flush=True)\ntime.sleep(120)\n", encoding="utf-8")
    tdir = work / "tunnel"
    tdir.mkdir()
    seen, dead, tlog = [], set(), []

    def probe(link):                     # the first address never answers
        if link not in seen:
            seen.append(link)
        return link != seen[0] and link not in dead

    def until(cond, secs=60):
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            if cond():
                return True
            time.sleep(0.05)
        return False

    lt = _Tunnel([sys.executable, str(fake)], 1, "TOKENtok1", tdir, log=tlog.append, probe=probe,
                 timing={"WAIT_S": 1.5, "POLL_S": 0.05, "CHECK_S": 0.2, "FAILS": 2,
                         "RESTART_S": 0.1})
    link_txt = lambda: (tdir / "link.txt").read_text(encoding="ascii").strip()
    banners = lambda: [ln for ln in tlog if "SEND THIS LINK" in ln]
    ok1 = until(lambda: len(seen) >= 2 and lt.link == seen[1])
    check(ok1 and link_txt() == seen[1] and seen[0] != seen[1]
          and all(s.endswith("/TOKENtok1/") for s in seen)
          and any("did not answer within" in ln for ln in tlog)
          and len(banners()) == 1 and seen[1] in banners()[0] and "REPLACES" not in banners()[0],
          "an address that never answers is dropped; the next is announced once it answers")
    dead.add(seen[1])
    ok2 = until(lambda: len(seen) >= 3 and lt.link == seen[2])
    check(ok2 and link_txt() == seen[2] and any("stopped answering" in ln for ln in tlog)
          and len(banners()) == 2 and seen[2] in banners()[1] and "REPLACES" in banners()[1],
          "a link that stops answering is replaced, and the new one sent as a replacement")
    last = lt.proc
    lt.stop()
    check(until(lambda: last.poll() is not None, 20), "stopping the server ends cloudflared")
    print("selftest: %d checks passed; placeholder pages %s and %s" % (
        n_ok[0], work / "build" / "street_study.html", work / "build" / "street_study_online.html"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fetch", help="on Sol: pack the ranked pairs into a tar")
    f.add_argument("--root", default=".", help="the deepcamera folder on Sol")
    f.add_argument("--out", default="study_2afc_src.tar")
    f.add_argument("--n", type=int, default=N_FETCH)
    b = sub.add_parser("build", help="here: crops, key and the offline page")
    b.add_argument("--src", required=True, help="study_2afc_src.tar from fetch")
    b.add_argument("--out_dir", default="study_2afc")
    b.add_argument("--team", default=None, help="who runs the study, for the information sheet")
    b.add_argument("--contact", default=None, help="a contact for questions (name, email)")
    b.add_argument("--payment", default=None, help="the payment sentence, if any")
    b.add_argument("--force", action="store_true",
                   help="build even though results/ holds files (pilots or tests only)")
    a = sub.add_parser("analyse", help="here: check the files; with --final, the declared analysis")
    a.add_argument("--key", default="study_2afc/key.json")
    a.add_argument("--results", nargs="+", default=["study_2afc/results"])
    a.add_argument("--output", default="study_2afc/analysis.json")
    a.add_argument("--final", action="store_true",
                   help="collection is closed (stopping rule): run the declared analysis, once")
    s = sub.add_parser("serve", help="here: serve the online page from this PC and save answers")
    s.add_argument("--dir", default="study_2afc")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--tunnel", action="store_true",
                   help="also open a temporary public link (Cloudflare quick tunnel, needs "
                        "cloudflared) and print it")
    s.add_argument("--cloudflared", default=None, help="cloudflared.exe if it is not on PATH")
    s.add_argument("--close", default=CLOSE,
                   help="the declared close, this PC's time (moves only before the first session)")
    s.add_argument("--max_included", type=int, default=MAX_INCLUDED)
    i = sub.add_parser("import-code", help="here: codes participants sent by message -> results/")
    i.add_argument("codes", nargs="+", help="text files holding pasted codes, or codes themselves")
    i.add_argument("--dir", default="study_2afc")
    t = sub.add_parser("selftest", help="here: the whole chain on placeholders")
    t.add_argument("--work", required=True, help="an empty folder outside the repo")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        fetch(args.root, args.out, args.n)
    elif args.cmd == "build":
        build(args.src, args.out_dir, args.team, args.contact, args.payment, args.force)
    elif args.cmd == "serve":
        serve(args.dir, args.port, args.close, args.max_included, args.tunnel, args.cloudflared)
    elif args.cmd == "import-code":
        import_code(args.dir, args.codes)
    elif args.cmd == "analyse":
        analyse(args.key, args.results, args.output if args.final else None, final=args.final)
    elif args.cmd == "selftest":
        selftest(args.work)
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
