"""
Freeze a collected dataset: a manifest of every sample's files (size and
SHA-256) and one fingerprint for the whole set. Protocol step 1 of
fresh_town_capture_plan.md, section 5: written when the collection ends,
committed, and checked wherever the data is copied (Windows -> Sol) and again
before the final evaluation.

Standard library only, so it runs in any Python 3.8+ on Windows or Sol, with or
without the project's environment. It reads file bytes and nothing else: no
image is opened and no number is computed from the data (section 5: nobody
looks before the plan is declared).

    python freeze_manifest.py write --data_dir ./carla_data_fresh --output manifest_fresh.json
    python freeze_manifest.py check --data_dir /scratch/vshonnav/deepcamera/carla_data_fresh --manifest manifest_fresh.json
    python freeze_manifest.py selftest

A sample is a sub-folder whose name does not start with "_" or "." (what
CARLADataset loads); "_quarantine" and the like are listed, not hashed.
Top-level files (selection_log.jsonl, ...) are hashed too: they are the
collection's record -- all but the reports `amodal_capture.py report` and
`inspect` rewrite from the data (DERIVED). `write` refuses a sample that lacks a
core file -- an interrupted one: the capture holds actors.json back until the
sample's amodal record is in -- unless --allow_incomplete; move such samples
into _quarantine/ first. `check` exits 0 only when every file matches and
nothing was added.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

MANIFEST_VERSION = 1
CORE_FILES = ("src_rgb.png", "tgt_rgb.png", "src_depth.npy", "tgt_depth.npy", "src_seg.npy",
              "tgt_seg.npy", "src_instance.npy", "tgt_instance.npy", "camera.json",
              "actors.json", "amodal.npz")
JUNK = {"Thumbs.db", "desktop.ini"}                 # what Windows leaves in folders
DERIVED = {"capture_report.json", "amodal_qa.tsv"}  # rewritten by `report` / `inspect`: not frozen


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _keep(p: Path) -> bool:
    return not p.name.startswith(".") and p.name not in JUNK


def _files(root: Path, skip: set) -> list:
    """Every file under root, sorted, as (POSIX path relative to root, Path)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if _keep(p) and p.resolve() not in skip:
                out.append((p.relative_to(root).as_posix(), p))
    return out


def scan(data_dir: Path, skip: set = frozenset()) -> dict:
    """{"samples": {name: {rel: [size, sha]}}, "top": {rel: [size, sha]},
    "set_aside": [names], "incomplete": {name: [missing core files]}}."""
    samples, top, aside, incomplete = {}, {}, [], {}
    for p in sorted(data_dir.iterdir(), key=lambda q: q.name):
        if not _keep(p) or p.resolve() in skip:
            continue
        if p.is_dir():
            if p.name.startswith("_"):
                aside.append(p.name)
                continue
            files = {rel: [q.stat().st_size, _sha256(q)] for rel, q in _files(p, skip)}
            samples[p.name] = files
            missing = [c for c in CORE_FILES if c not in files]
            if missing:
                incomplete[p.name] = missing
        elif p.name not in DERIVED:
            top[p.name] = [p.stat().st_size, _sha256(p)]
    return {"samples": samples, "top": top, "set_aside": aside, "incomplete": incomplete}


def fingerprint(samples: dict, top: dict) -> str:
    """One SHA-256 over every (path, size, hash), in path order."""
    lines = [f"{name}/{rel}\t{v[0]}\t{v[1]}" for name, files in samples.items()
             for rel, v in files.items()]
    lines += [f"./{rel}\t{v[0]}\t{v[1]}" for rel, v in top.items()]
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def write(data_dir: str, output: str, allow_incomplete: bool = False) -> dict:
    root, out = Path(data_dir), Path(output)
    if not root.is_dir():
        raise SystemExit(f"no such folder: {root}")
    s = scan(root, skip={out.resolve()})
    if s["incomplete"] and not allow_incomplete:
        bad = sorted(s["incomplete"])
        raise SystemExit(f"{len(bad)} sample(s) lack a core file -- interrupted captures? Move "
                         f"them into {root / '_quarantine'} (or pass --allow_incomplete): "
                         + ", ".join(f"{n} {s['incomplete'][n]}" for n in bad[:10])
                         + (" ..." if len(bad) > 10 else ""))
    man = {"manifest_version": MANIFEST_VERSION,
           "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "data_dir": str(root.resolve()), "n_samples": len(s["samples"]),
           "n_files": sum(len(f) for f in s["samples"].values()) + len(s["top"]),
           "total_bytes": (sum(v[0] for f in s["samples"].values() for v in f.values())
                           + sum(v[0] for v in s["top"].values())),
           "fingerprint": fingerprint(s["samples"], s["top"]),
           "set_aside": s["set_aside"], "incomplete": s["incomplete"],
           "top": s["top"], "samples": s["samples"]}
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmp, out)
    print(f"froze {man['n_samples']} samples, {man['n_files']} files, "
          f"{man['total_bytes'] / 1e9:.2f} GB -> {out}")
    print(f"fingerprint {man['fingerprint']}")
    if s["set_aside"]:
        print(f"not part of it (set aside): {', '.join(s['set_aside'])}")
    return man


def check(data_dir: str, manifest: str) -> int:
    root, mp = Path(data_dir), Path(manifest)
    man = json.loads(mp.read_text())
    if man.get("manifest_version") != MANIFEST_VERSION:
        print(f"FAIL: manifest version {man.get('manifest_version')}, this tool reads "
              f"{MANIFEST_VERSION}")
        return 1
    s = scan(root, skip={mp.resolve()})
    want = {f"{n}/{r}": v for n, f in man["samples"].items() for r, v in f.items()}
    want.update({f"./{r}": v for r, v in man["top"].items()})
    have = {f"{n}/{r}": v for n, f in s["samples"].items() for r, v in f.items()}
    have.update({f"./{r}": v for r, v in s["top"].items()})
    missing = sorted(set(want) - set(have))
    added = sorted(set(have) - set(want))
    changed = sorted(k for k in set(want) & set(have) if want[k] != have[k])
    for label, keys in (("missing", missing), ("added", added), ("changed", changed)):
        if keys:
            print(f"  {label}: {len(keys)} file(s), e.g. " + ", ".join(keys[:5]))
    fp = fingerprint(s["samples"], s["top"])
    if missing or added or changed or fp != man["fingerprint"]:
        print(f"FAIL: {data_dir} does not match {manifest} ({len(missing)} missing, "
              f"{len(added)} added, {len(changed)} changed)")
        return 1
    print(f"OK: {man['n_samples']} samples, {man['n_files']} files match {manifest} "
          f"(fingerprint {fp[:16]}...)")
    return 0


def selftest() -> int:
    fails = []

    def ok(name, cond):
        print(("  PASS  " if cond else "  FAIL  ") + name)
        if not cond:
            fails.append(name)

    root = Path(tempfile.mkdtemp(prefix="manifest_test_"))
    try:
        d = root / "data"
        for k in range(3):
            sd = d / f"TownXX_{k:06d}"
            sd.mkdir(parents=True)
            for c in CORE_FILES:
                (sd / c).write_bytes(f"{sd.name}/{c}".encode() * (k + 1))
        (d / "TownXX_000002" / "skeletons.npz").write_bytes(b"bones")
        (d / "selection_log.jsonl").write_text('{"placement": 1}\n')
        (d / "_quarantine" / "TownXX_000099").mkdir(parents=True)
        (d / "_quarantine" / "TownXX_000099" / "src_rgb.png").write_bytes(b"x")
        (d / ".DS_Store").write_bytes(b"junk")
        (d / "TownXX_000001" / "Thumbs.db").write_bytes(b"junk")
        mf = root / "m.json"
        m = write(str(d), str(mf))
        ok("write: 3 samples, 34 files (11 core x 3 + skeletons) + the selection log; quarantine "
           "and OS junk left out",
           m["n_samples"] == 3 and m["n_files"] == 35 and m["set_aside"] == ["_quarantine"]
           and "Thumbs.db" not in m["samples"]["TownXX_000001"] and ".DS_Store" not in m["top"])
        ok("check: an untouched copy matches", check(str(d), str(mf)) == 0)
        (d / "capture_report.json").write_text('{"rerun": true}')
        ok("...also after `report` rewrites capture_report.json (derived, not frozen)",
           check(str(d), str(mf)) == 0)
        cp = root / "copy"
        shutil.copytree(d, cp)
        ok("...and so does a copy elsewhere (paths are relative)", check(str(cp), str(mf)) == 0)
        m2 = write(str(cp), str(root / "m2.json"))
        ok("the fingerprint does not depend on where the data sits",
           m2["fingerprint"] == m["fingerprint"])
        (cp / "TownXX_000000" / "src_depth.npy").write_bytes(b"edited")
        ok("check: an edited file fails", check(str(cp), str(mf)) == 1)
        shutil.copy2(d / "TownXX_000000" / "src_depth.npy", cp / "TownXX_000000" / "src_depth.npy")
        (cp / "TownXX_000001" / "amodal.npz").unlink()
        ok("check: a deleted file fails", check(str(cp), str(mf)) == 1)
        shutil.copy2(d / "TownXX_000001" / "amodal.npz", cp / "TownXX_000001" / "amodal.npz")
        shutil.copytree(cp / "TownXX_000002", cp / "TownXX_000003")
        ok("check: an added sample fails", check(str(cp), str(mf)) == 1)
        shutil.rmtree(cp / "TownXX_000003")
        ok("...and with it gone again the copy matches", check(str(cp), str(mf)) == 0)
        (d / "TownXX_000002" / "actors.json").rename(d / "TownXX_000002" / "actors.pending")
        try:
            write(str(d), str(root / "m3.json"))
            refused = False
        except SystemExit as e:
            refused = "TownXX_000002" in str(e)
        ok("write: an interrupted sample (actors.json held back) is refused", refused)
        m4 = write(str(d), str(root / "m4.json"), allow_incomplete=True)
        ok("...unless --allow_incomplete, which records it",
           m4["incomplete"] == {"TownXX_000002": ["actors.json"]})
        m5 = write(str(d), str(d / "inside.json"), allow_incomplete=True)
        ok("a manifest written inside the folder does not list itself",
           "inside.json" not in m5["top"] and check(str(d), str(d / "inside.json")) == 0)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("ALL PASS" if not fails else f"{len(fails)} FAILED")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("write", help="hash every sample and write the manifest")
    w.add_argument("--data_dir", required=True)
    w.add_argument("--output", required=True)
    w.add_argument("--allow_incomplete", action="store_true",
                   help="freeze even with samples missing a core file (they are listed)")
    c = sub.add_parser("check", help="re-hash the data and compare with a manifest")
    c.add_argument("--data_dir", required=True)
    c.add_argument("--manifest", required=True)
    sub.add_parser("selftest", help="tests on a temporary fake dataset")
    a = ap.parse_args()
    if a.mode == "write":
        write(a.data_dir, a.output, a.allow_incomplete)
        return 0
    if a.mode == "check":
        return check(a.data_dir, a.manifest)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
