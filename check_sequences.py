#!/usr/bin/env python3
"""
check_sequences.py - completeness / integrity check of the rendered sequences BEFORE blti.py.


Checks per sequence folder (named like temporal.gsc: Volume-level-method-lit-rate-vmethod-subdiv-motion):
  missing      frame numbers 0, step, .., (N-1)*step that are absent   (fatal for blti)
  extra        off-design frame numbers, duplicate numbers, files with other names
  truncated    PNG signature / IEND chunk missing, or empty file (reads 8 + 12 bytes)
  size         width x height in the PNG header != expected
And against the design: expected sequences that are absent, and folders that are not part of the design.

Usage
  python check_sequences.py -i [directory]
  python check_sequences.py -i [directory] --scenes Head1 Head2 Tree1 Tree2 Aneurism1 Aneurism2   # partial render
  python check_sequences.py -i baseline --frames 100 --step 10 --level 0 --rates 8 --methods analytic --vmethods --scenes ML1 ML2
                                                                    # baseline.gsc (frame numbers r * frameStep)
Writes check_report.csv (one row per sequence with problems) and prints a summary.
Exit code 0 = every expected sequence complete and clean, 1 = problems found.
"""
from __future__ import annotations

import argparse
import csv
import re
import struct
import sys
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"
IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"

SCENES = ["Head1", "Head2", "Tree1", "Tree2", "Aneurism1", "Aneurism2", "ML1", "ML2"]
METHODS = ["lin", "quadB", "quadBf", "cubicB", "cubicBf", "cr"]
VMETHODS = ["linvs", "crvs", "hermvs", "monhermvs"]
RATES = [1, 5, 10, 15]
SUBDIVS = [1, 3, 6, 12]
MOTIONS = ["rot-x", "rot-y", "rot-diag", "trans-x", "trans-y"]


def expected_names(scenes, level, lits, motions, methods, rates, vmethods, subdivs):
    out = []
    for v in scenes:
        for lit in lits:
            for m in methods:
                for r in rates:
                    for mo in motions:
                        out.append(f"{v}-{level}-{m}-{lit}-{r}-n-0-{mo}")
                if vmethods:
                    for vm in vmethods:
                        for s in subdivs:
                            for mo in motions:
                                out.append(f"{v}-{level}-{m}-{lit}-1-{vm}-{s}-{mo}")
    return out


def _runs(nums):
    """[3,4,5,9] -> '3-5,9' (first 8 runs)."""
    if not nums:
        return ""
    nums = sorted(nums)
    runs, a, b = [], nums[0], nums[0]
    for x in nums[1:]:
        if x == b + 1:
            b = x
        else:
            runs.append((a, b))
            a = b = x
    runs.append((a, b))
    s = ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs[:8])
    return s + (",..." if len(runs) > 8 else "")


def check_png(p: Path, w: int, h: int):
    try:
        size = p.stat().st_size
        if size < 8 + 25 + 12:
            return "truncated"
        with p.open("rb") as f:
            head = f.read(24)
            f.seek(-12, 2)
            tail = f.read(12)
        if head[:8] != PNG_SIG or tail != IEND:
            return "truncated"
        pw, ph = struct.unpack(">II", head[16:24])
        if (pw, ph) != (w, h):
            return f"size {pw}x{ph}"
    except OSError as e:
        return f"unreadable ({e.__class__.__name__})"
    return None


def check_seq(args):
    folder, n, step, w, h = args
    name = folder.name
    pat = re.compile(re.escape(name) + r"-(\d+)\.png$", re.I)
    nums, others, bad = {}, [], {}
    dup = []
    for p in folder.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if not m:
            others.append(p.name)
            continue
        k = int(m.group(1))
        if k in nums:
            dup.append(k)
        nums[k] = p
    expected = [i * step for i in range(n)]
    expset = set(expected)
    missing = [k for k in expected if k not in nums]
    extra = sorted(k for k in nums if k not in expset)
    for k in expected:
        p = nums.get(k)
        if p is None:
            continue
        e = check_png(p, w, h)
        if e:
            bad.setdefault(e, []).append(k)
    return dict(
        sequence=name,
        frames=len([k for k in nums if k in expset]),
        missing=len(missing),
        missing_frames=_runs(missing),
        extra=len(extra) + len(dup) + len(others),
        extra_detail=";".join(x for x in (f"off-design frames: {_runs(extra)}" if extra else "", f"duplicates: {_runs(dup)}" if dup else "",
                                         f"other files: {len(others)} e.g. {others[0]}" if others else "") if x),
        bad_png=sum(len(v) for v in bad.values()),
        bad_detail=";".join(f"{e}: {_runs(v)}" for e, v in bad.items()),
    )


def build_argument_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input-dir", type=Path, required=True, help="folder that contains one sub-folder per sequence")
    ap.add_argument("--frames", type=int, default=1000, help="frames per sequence")
    ap.add_argument("--step", type=int, default=1, help="frame-number step (baseline.gsc: frameStep 10 -> 0, 10, .., 990)")
    ap.add_argument("--size", type=int, nargs=2, default=[512, 512], metavar=("W", "H"))
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--scenes", nargs="+", default=SCENES, help="scenes expected in this folder (for a partial render)")
    ap.add_argument("--lit", nargs="+", default=["n", "l"], choices=["n", "l"])
    ap.add_argument("--motions", nargs="+", default=MOTIONS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--rates", nargs="+", default=RATES)
    ap.add_argument("--vmethods", nargs="*", default=VMETHODS)
    ap.add_argument("--subdivs", nargs="+", default=SUBDIVS)
    ap.add_argument("--report", type=Path, default=Path("check_report.csv"))
    return ap


def main(argv=None):
    ap = build_argument_parser()
    a = ap.parse_args(argv)

    if not a.input_dir.is_dir():
        ap.error(f"{a.input_dir} is not a folder")
    if a.frames < 1 or a.step < 1:
        ap.error("--frames and --step must be >= 1")
    folders = {p.name: p for p in a.input_dir.iterdir() if p.is_dir()}
    exp = expected_names(a.scenes, a.level, a.lit, a.motions, a.methods, a.rates, a.vmethods, a.subdivs)
    expset = set(exp)
    absent = [s for s in exp if s not in folders]
    not_in_design = sorted(s for s in folders if exp and s not in expset)
    todo = [folders[s] for s in (exp if exp else sorted(folders)) if s in folders]
    w, h = a.size
    ctodo = len(todo)
    print(f"{len(folders)} folders found; design expects {len(exp) if exp else 'n/a'}; checking {ctodo}")

    rows = []
    for i, f in enumerate(todo):
        rows.append(check_seq((f, a.frames, a.step, w, h)))
        if (i + 1) % 100 == 0 or i + 1 == ctodo:
            print(f"  checked {i+1}/{ctodo}", flush=True)

    problem = [r for r in rows if r["missing"] or r["extra"] or r["bad_png"]]
    problem.sort(key=lambda r: r["sequence"])
    with a.report.open("w", newline="") as fh:
        cols = ["status", "sequence", "frames", "missing", "missing_frames", "extra", "extra_detail", "bad_png", "bad_detail"]
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for s in absent:
            wr.writerow(dict(status="ABSENT", sequence=s, frames=0))
        for r in problem:
            fatal = r["missing"] or r["bad_png"]
            wr.writerow(dict(status="FATAL" if fatal else "WARN", **r))
        for s in not_in_design:
            wr.writerow(dict(status="NOT_IN_DESIGN", sequence=s))

    fatal = [r for r in problem if r["missing"] or r["bad_png"]]
    print("\nsummary")
    print(f"  complete and clean      {len(rows) - len(problem)}")
    print(f"  ABSENT (not rendered)   {len(absent)}")
    print(f"  FATAL (missing/corrupt) {len(fatal)}   -> re-render these before blti.py")
    print(f"  WARN (extra files) {len(problem) - len(fatal)}")
    print(f"  NOT_IN_DESIGN folders   {len(not_in_design)}   -> blti.py would process them too; move them out")
    for r in fatal[:10]:
        print(f"    {r['sequence']}: missing {r['missing_frames'] or '-'}  bad {r['bad_detail'] or '-'}")
    print(f"report: {a.report.resolve()}")
    return 0 if not (absent or problem or not_in_design) else 1


if __name__ == "__main__":
    sys.exit(main())
