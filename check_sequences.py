#!/usr/bin/env python3
"""
check_sequences.py - completeness / integrity check of the rendered sequences BEFORE blti.py.


Checks per sequence folder (named like temporal.gsc: Volume-level-method-lit-rate-vmethod-subdiv-motion):
  missing      frame numbers 0..N-1 that are absent             (fatal for blti2)
  extra        frames >= N, duplicate numbers, files with other names
  truncated    PNG signature / IEND chunk missing, or empty file (cheap, reads 8 + 12 bytes)
  size         width x height in the PNG header != expected     (cheap)
  decode       --decode: full decode with OpenCV (slow; catches corruption inside the file)
And against the design: expected sequences that are absent, and folders that are not part of the design.

Usage
  python check_sequences.py -i [directory] --workers 16
  python check_sequences.py -i [directory] --scenes Head1 Head2 Tree1 Tree2 Aneurism1 Aneurism2   # partial render
  python check_sequences.py -i ... --decode                                                                # thorough
Writes check_report.csv (one row per sequence with problems) and prints a summary.
Exit code 0 = every expected sequence complete and clean, 1 = problems found.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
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


def expected_names(scenes, level, lits, motions):
    out = []
    for v in scenes:
        for lit in lits:
            for m in METHODS:
                for r in RATES:
                    for mo in motions:
                        out.append(f"{v}-{level}-{m}-{lit}-{r}-n-0-{mo}")
                for vm in VMETHODS:
                    for s in SUBDIVS:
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
    folder, n, w, h, decode = args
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
    missing = [k for k in range(n) if k not in nums]
    extra = sorted(k for k in nums if k >= n)
    for k in range(n):
        p = nums.get(k)
        if p is None:
            continue
        e = check_png(p, w, h)
        if e:
            bad.setdefault(e, []).append(k)
    dec = []
    if decode:
        import cv2

        for k in range(n):
            p = nums.get(k)
            if p is not None and k not in sum(bad.values(), []):
                im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if im is None or im.shape[0] != h or im.shape[1] != w:
                    dec.append(k)
    return dict(
        sequence=name,
        frames=len([k for k in nums if k < n]),
        missing=len(missing),
        missing_frames=_runs(missing),
        extra=len(extra) + len(dup) + len(others),
        extra_detail=";".join(x for x in (f"frames>={n}: {_runs(extra)}" if extra else "", f"duplicates: {_runs(dup)}" if dup else "",
                                         f"other files: {len(others)} e.g. {others[0]}" if others else "") if x),
        bad_png=sum(len(v) for v in bad.values()),
        bad_detail=";".join(f"{e}: {_runs(v)}" for e, v in bad.items()),
        decode_fail=_runs(dec),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input-dir", type=Path, required=True, help="folder that contains one sub-folder per sequence")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 512], metavar=("W", "H"))
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--scenes", nargs="+", default=SCENES, help="scenes expected in this folder (for a partial render)")
    ap.add_argument("--lit", nargs="+", default=["n", "l"], choices=["n", "l"])
    ap.add_argument("--motions", nargs="+", default=MOTIONS)
    ap.add_argument("--decode", action="store_true", help="fully decode every PNG with OpenCV (slow)")
    ap.add_argument("--workers", type=int, default=0, help="0 = all CPU cores")
    ap.add_argument("--report", type=Path, default=Path("check_report.csv"))
    a = ap.parse_args(argv)

    if not a.input_dir.is_dir():
        ap.error(f"{a.input_dir} is not a folder")
    folders = {p.name: p for p in a.input_dir.iterdir() if p.is_dir()}
    exp = expected_names(a.scenes, a.level, a.lit, a.motions)
    expset = set(exp)
    absent = [s for s in exp if s not in folders]
    not_in_design = sorted(s for s in folders if exp and s not in expset)
    todo = [folders[s] for s in (exp if exp else sorted(folders)) if s in folders]
    w, h = a.size
    workers = a.workers or mp.cpu_count()
    print(f"{len(folders)} folders found; design expects {len(exp) if exp else 'n/a'}; checking {len(todo)} with {workers} workers"
          f"{' (+decode)' if a.decode else ''}", flush=True)

    jobs = [(f, a.frames, w, h, a.decode) for f in todo]
    rows = []
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(check_seq, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  checked {i}/{len(jobs)}", flush=True)

    problem = [r for r in rows if r["missing"] or r["extra"] or r["bad_png"] or r["decode_fail"]]
    problem.sort(key=lambda r: r["sequence"])
    with a.report.open("w", newline="") as fh:
        cols = ["status", "sequence", "frames", "missing", "missing_frames", "extra", "extra_detail", "bad_png", "bad_detail", "decode_fail"]
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for s in absent:
            wr.writerow(dict(status="ABSENT", sequence=s, frames=0))
        for r in problem:
            fatal = r["missing"] or r["bad_png"] or r["decode_fail"]
            wr.writerow(dict(status="FATAL" if fatal else "WARN", **r))
        for s in not_in_design:
            wr.writerow(dict(status="NOT_IN_DESIGN", sequence=s))

    fatal = [r for r in problem if r["missing"] or r["bad_png"] or r["decode_fail"]]
    print("\nsummary")
    print(f"  complete and clean      {len(rows) - len(problem)}")
    print(f"  ABSENT (not rendered)   {len(absent)}")
    print(f"  FATAL (missing/corrupt) {len(fatal)}   -> re-render these before blti2.py")
    print(f"  WARN (extra files) {len(problem) - len(fatal)}")
    print(f"  NOT_IN_DESIGN folders   {len(not_in_design)}   -> blti2.py would process them too; move them out")
    for r in fatal[:10]:
        print(f"    {r['sequence']}: missing {r['missing_frames'] or '-'}  bad {r['bad_detail'] or r['decode_fail'] or '-'}")
    print(f"report: {a.report.resolve()}")
    return 0 if not (absent or problem or not_in_design) else 1


if __name__ == "__main__":
    sys.exit(main())
