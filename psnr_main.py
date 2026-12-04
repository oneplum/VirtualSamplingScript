#!/usr/bin/env python3
"""PSNR of the temporal-experiment renderings, with the reference logic of the original quality scripts.

Original logic (data/quality/py/plot_quality_baseline_psnr.py, plot_quality_virtual_samples_psnr.py):
  * PSNR = 20 log10(255) - 10 log10(MSE), MSE over all RGB pixels of the 8-bit image (background included);
    identical images give +inf.
  * True sampling (level l, rate r): reference = level 0, rate 8 ("legacy baseline").
    Analytic datasets (ML1, ML2): the analytic rendering. Other datasets: --discrete-reference-mode
      shared       one method's level-0 image for all methods (default, method --discrete-baseline-method = lin)
      per_method   each method's own level-0 image
      average_all  mean of the PSNRs against the level-0 images of all six methods
  * Virtual sampling (level l, method m, vs, n): reference = same dataset, lighting, level and method,
    true sampling at rate --vs-reference-rate. Default 15, as stated in the paper ("references generated
    using 15 times the number of true samples"); the original plot script defaults to 10.
  * Per configuration the PSNR is averaged over the views (original: 100 directions, 3.6 degrees about y).

Mapping to the current data (folder names parsed with common.parse_name):
  <scene>-<level>-<method>-<n|l>-<rate>-<vmethod>-<subdiv>-<motion>/<same>-<frame>.png
  rot-y frame 10 k has the orientation of quality view k (0.36 deg/frame vs 3.6 deg/view), so
  --motion rot-y --frame-step 10 reproduces the 100 views of the original evaluation exactly.
  Level-0 references come from baseline.gsc (rate 8, same naming). The analytic reference may be named
  with virtual method "n" or "0" (baseline.gsc currently writes "0"); both are accepted.

I/O: one thread reads all PNGs in sorted order (each reference sequence once per group of targets),
a process pool decodes and compares. On a hard disk this is limited by reading, not by computing.

Output (per motion, in <out>/<motion>/): psnr_per_view.csv (one row per configuration and view) and psnr_config.csv (mean, std, count per
configuration, same keys as the BLTI tables).

    python psnr_main.py --images D:/data/main/images --refs <baseline_output> --out D:/data/main/psnr
    python psnr_main.py ... --motion rot-y rot-x rot-diag trans-x trans-y   (serially, one subfolder each)
    python psnr_main.py --images D:/data/main/images --only vs --out D:/data/main/psnr   (no references needed)
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
from PIL import Image

from common import METHOD_ORDER, parse_name

MOTIONS = ("rot-x", "rot-y", "rot-diag", "trans-x", "trans-y")


def psnr(reference: np.ndarray, target: np.ndarray) -> float:
    if reference.shape != target.shape:
        raise ValueError(f"image shapes differ: {reference.shape} vs {target.shape}")
    mse = np.mean((reference - target) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)


def split_motion(name: str) -> tuple[str, str] | None:
    for mo in MOTIONS:
        if name.endswith("-" + mo):
            return name[: -len(mo) - 1], mo
    return None


def find_sequences(root: Path, motion: str) -> list[dict]:
    """All sequence folders below root (flat or one scene level deep) for the given motion."""
    seqs = []
    dirs = [d for d in root.iterdir() if d.is_dir()]
    dirs += [d for top in list(dirs) for d in top.iterdir() if d.is_dir()]
    for d in dirs:
        sm = split_motion(d.name)
        if sm is None or sm[1] != motion:
            continue
        stem = sm[0]
        parts = stem.split("-")
        if len(parts) != 7:
            continue
        fb = parse_name(stem)  # dataset, level, method, lighting, rate, vmethod ('n' -> 'none'), subdiv
        vm = fb.virtual_sampling_method
        if vm == "0":  # analytic reference written by baseline.gsc with vmethod 0
            vm = "none"
        seqs.append(dict(path=d, dataset=fb.dataset_name, level=fb.level, method=fb.method,
                         lit=fb.lighting_enabled, rate=fb.true_samples, vm=vm, vs=fb.virtual_samples))
    return seqs


def frame_path(seq: dict, frame: int) -> Path:
    return seq["path"] / f"{seq['path'].name}-{frame}.png"


def build_jobs(targets, refs, args, log):
    """Return list of (key_dict, target_seq, [reference_seqs], reference_description)."""
    jobs = []
    ref0 = defaultdict(dict)  # (dataset, lit) -> method -> seq   (level 0, rate 8, no VS)
    for s in refs:
        if s["level"] == 0 and s["vm"] == "none" and s["rate"] == args.reference_rate:
            ref0[(s["dataset"], s["lit"])][s["method"]] = s
    same_level = {}  # (dataset, lit, level, method, rate) -> seq  for VS references
    for s in targets:
        if s["vm"] == "none":
            same_level[(s["dataset"], s["lit"], s["level"], s["method"], s["rate"])] = s

    for s in targets:
        if s["level"] != args.level:
            continue
        key = dict(dataset_name=s["dataset"], level=s["level"], method=s["method"], lighting_enabled=s["lit"],
                   true_samples=s["rate"], virtual_sampling_method=s["vm"], virtual_samples=s["vs"])
        if s["vm"] == "none":
            if args.only == "vs":
                continue
            avail = ref0.get((s["dataset"], s["lit"]), {})
            if "analytic" in avail:
                jobs.append((key, s, [avail["analytic"]], "analytic"))
            elif args.discrete_reference_mode == "per_method":
                if s["method"] in avail:
                    jobs.append((key, s, [avail[s["method"]]], s["method"]))
                else:
                    log(f"missing level-0 reference {s['dataset']} lit={s['lit']} method={s['method']}")
            elif args.discrete_reference_mode == "average_all":
                rs = [avail[m] for m in METHOD_ORDER if m in avail]
                if rs:
                    jobs.append((key, s, rs, "all_methods"))
                else:
                    log(f"missing level-0 references {s['dataset']} lit={s['lit']}")
            else:
                m = args.discrete_baseline_method
                if m in avail:
                    jobs.append((key, s, [avail[m]], m))
                else:
                    log(f"missing level-0 reference {s['dataset']} lit={s['lit']} method={m}")
        else:
            if args.only == "ts":
                continue
            r = same_level.get((s["dataset"], s["lit"], s["level"], s["method"], args.vs_reference_rate))
            if r is None:
                log(f"missing rate-{args.vs_reference_rate} reference for {s['path'].name}")
                continue
            jobs.append((key, s, [r], f"{s['method']}@{args.vs_reference_rate}"))
    return jobs


def read_frames(seq: dict, frames) -> list[bytes | None]:
    """Raw PNG bytes of the given frames of one sequence, read in order (None if missing)."""
    out = []
    for fr in frames:
        p = frame_path(seq, fr)
        try:
            out.append(p.read_bytes())
        except FileNotFoundError:
            out.append(None)
    return out


def decode(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def run_task(task):
    """Decode and compare one target sequence against its reference(s); runs in a worker process."""
    key, desc, target_name, frames, target_bytes, ref_bytes = task
    rows, problems = [], []
    for i, fr in enumerate(frames):
        tb = target_bytes[i]
        rbs = [rb[i] for rb in ref_bytes]
        if tb is None or any(rb is None for rb in rbs):
            problems.append(f"missing frame {fr} for {target_name}")
            continue
        t = decode(tb)
        vals = [psnr(decode(rb), t) for rb in rbs]
        rows.append(dict(**key, reference=desc, reference_count=len(vals), view=fr,
                         psnr_db=statistics.fmean(vals)))
    return rows, problems


def run_jobs(jobs, frames, workers, warnings):
    """Read all files from one thread in disk-friendly order, compute in a process pool.

    Jobs are sorted by reference so that each reference sequence is read once and shared by all
    targets that use it (e.g. 16 virtual-sampling configurations per reference)."""
    jobs = sorted(jobs, key=lambda j: (tuple(str(r["path"]) for r in j[2]), str(j[1]["path"])))
    rows, pending, ref_cache = [], set(), {}
    done = 0

    def collect(block):
        nonlocal done
        finished, rest = wait(pending, return_when=FIRST_COMPLETED) if block else (
            {f for f in pending if f.done()}, None)
        for f in finished:
            r, p = f.result()
            rows.extend(r)
            warnings.extend(p)
            pending.discard(f)
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)

    with ProcessPoolExecutor(workers) as ex:
        for key, target, refs, desc in jobs:
            ref_keys = [str(r["path"]) for r in refs]
            for r, k in zip(refs, ref_keys):
                if k not in ref_cache:
                    ref_cache[k] = read_frames(r, frames)
            for k in list(ref_cache):  # keep only the references of the current group
                if k not in ref_keys:
                    del ref_cache[k]
            task = (key, desc, target["path"].name, frames, read_frames(target, frames),
                    [ref_cache[k] for k in ref_keys])
            pending.add(ex.submit(run_task, task))
            while len(pending) >= 2 * workers:
                collect(block=True)
            collect(block=False)
        while pending:
            collect(block=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="folder with the level-1 sequences (scene subfolders allowed)")
    ap.add_argument("--refs", type=Path, default=None, help="folder with the level-0 rate-8 sequences of baseline.gsc")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--motion", nargs="+", default=["rot-y"], choices=MOTIONS,
                    help="processed one after another; results go to <out>/<motion>/ (rot-y = original evaluation)")
    ap.add_argument("--frame-step", type=int, default=10, help="10 = the 100 views of the original evaluation")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--reference-rate", type=int, default=8)
    ap.add_argument("--discrete-reference-mode", choices=("shared", "per_method", "average_all"), default="shared")
    ap.add_argument("--discrete-baseline-method", choices=METHOD_ORDER, default="lin")
    ap.add_argument("--vs-reference-rate", type=int, default=15,
                    help="paper: references with 15 times the true samples (original script default: 10)")
    ap.add_argument("--only", choices=("all", "ts", "vs"), default="all")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    status = 0
    for motion in args.motion:
        status |= run_motion(args, motion, args.out / motion)
    return status


def run_motion(args, motion: str, out: Path) -> int:
    t0 = time.time()
    warnings = []
    log = lambda m: warnings.append(m)
    targets = find_sequences(args.images, motion)
    refs = find_sequences(args.refs, motion) if args.refs else []
    if args.datasets:
        targets = [s for s in targets if s["dataset"] in args.datasets]
        refs = [s for s in refs if s["dataset"] in args.datasets]
    print(f"[{motion}] {len(targets)} target sequences, {len(refs)} reference sequences", flush=True)
    jobs = build_jobs(targets, refs, args, log)
    frames = list(range(0, args.frames, args.frame_step))
    print(f"[{motion}] {len(jobs)} configurations x {len(frames)} views", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    rows = run_jobs(jobs, frames, args.workers, warnings)

    if not rows:
        print(f"[{motion}] no rows", file=sys.stderr)
        for w in warnings[:20]:
            print("Warning:", w, file=sys.stderr)
        return 1
    fields = list(rows[0])
    keys = [k for k in fields if k not in ("view", "psnr_db", "reference_count")]
    rows.sort(key=lambda r: (tuple(str(r[k]) for k in keys), r["view"]))  # completion order is arbitrary
    with (out / "psnr_per_view.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r["psnr_db"])
    with (out / "psnr_config.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(keys + ["view_count", "n_inf", "mean_psnr_db", "stddev_psnr_db"])
        for k, v in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
            fin = [x for x in v if math.isfinite(x)]
            mean = statistics.fmean(v) if len(fin) == len(v) else float("inf")
            sd = statistics.pstdev(v) if len(fin) == len(v) and len(v) > 1 else 0.0
            w.writerow(list(k) + [len(v), len(v) - len(fin), round(mean, 4), round(sd, 4)])
    (out / "psnr_warnings.txt").write_text("\n".join(warnings), encoding="utf-8")
    (out / "psnr_run.txt").write_text(" ".join(sys.argv), encoding="utf-8")
    print(f"[{motion}] wrote {len(rows)} rows, {len(groups)} configurations, {len(warnings)} warnings "
          f"-> {out} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
