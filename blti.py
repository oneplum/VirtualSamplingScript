#!/usr/bin/env python3
"""
blti.py - temporal coherence (BLTI) per window of rendered image sequences. Metric, parameters and columns: experiment_design.md.

Input
  -i        one sequence folder, or a folder with sequence folders directly in it or one level below;
            sequence folders are named volume-level-method-lighting-rate-vmethod-subdiv-motion-axis
Output
  -o        part-*.parquet (or .csv): one row per sequence, stride and window; bands.json: settings of the run

    python blti.py -i [sequence directory] -o [directory] --strides 1 2 5 --workers 0
    python blti.py -i [sequence directory] -o [directory] --bands 3 10 --workers 0
    python blti.py -i [sequence directory] -o [directory] ... --resume     # continue an interrupted run
    python blti.py --selftest
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from common import load_rgb_image, parse_name, warn, write_to_file

SEQ_RE = re.compile(r"-(rot|trans)-(x|y|z|diag)$")

PATTERN = "*.png"

# BLTI parameters (Appendix D: alpha, p, gamma; eps: denominator floor)
BLTI_ALPHA = 2**0.5
BLTI_P = 95.0
BLTI_GAMMA = 2.0
BLTI_EPS = 1e-6

BORDER_SHARE = 0.5


@dataclass
class Cfg:
    sigma0: float = 0.5
    bands: tuple = (0, 11)
    start: int = 0
    strides: tuple = (1,)
    window: int = 100
    hop: int | None = None
    per_frame: bool = False
    sc: tuple | None = None


# ---------------------------------------------------------------------------
# BLTI core (Appendix D): scales, bands, edge weights, weighted RMS
# ---------------------------------------------------------------------------


def scales(sigma0: float, K: int) -> tuple:
    return tuple(sigma0 * (BLTI_ALPHA**k) for k in range(K + 1))


def band_wavelengths(sc: tuple) -> list:
    return [
        math.pi
        * math.sqrt(
            2 * (sc[k + 1] ** 2 - sc[k] ** 2) / math.log(sc[k + 1] ** 2 / sc[k] ** 2)
        )
        for k in range(len(sc) - 1)
    ]


def compute_bands(frame: np.ndarray, sc: tuple) -> list[np.ndarray]:
    bands: list[np.ndarray] = []

    curr = cv2.GaussianBlur(frame, (0, 0), sigmaX=sc[0])

    for sigma in sc[1:]:
        next = cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma)
        bands.append(curr - next)
        curr = next

    return bands


def edge_weights(frame: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.hypot(gx, gy)

    q_p = np.percentile(gradient, BLTI_P)
    if q_p == 0:
        return np.zeros_like(gradient, dtype=np.float64)

    normalized = np.clip(gradient / q_p, 0.0, 1.0)

    return normalized**BLTI_GAMMA


def weighted_rms(weight: np.ndarray, X: np.ndarray) -> float:
    sum_weight = np.sum(weight)
    if sum_weight < BLTI_EPS:
        return float(np.sqrt(np.mean(X**2)))

    return float(np.sqrt(np.sum(weight * X**2) / sum_weight))


# ---------------------------------------------------------------------------
# Image border: coarsest band whose edge weight does not lie mostly within 2 sigma of the border
# ---------------------------------------------------------------------------


def border_widths(sc: tuple) -> list:
    return [math.ceil(round(2 * s, 6)) for s in sc[1:]]


def border_max_band(w: np.ndarray, widths: list) -> int:
    tot = float(w.sum())
    for k in range(len(widths) - 1, -1, -1):
        m = widths[k]
        if tot - float(w[m:-m, m:-m].sum()) <= BORDER_SHARE * tot:
            return k
    return -1


# ---------------------------------------------------------------------------
# Per-frame loading and BLTI over one window
# ---------------------------------------------------------------------------


def _load(path: Path, sc: tuple, widths: list, first: int):
    rgb = load_rgb_image(path) / 255.0
    img = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    bands = compute_bands(img, sc[first:])
    w = edge_weights(img)
    tot = float(w.sum())
    return bands, w, float(w.mean()), int(tot == 0), border_max_band(w, widths)


def compute_blti(frame_paths: list, cfg: Cfg, window_idxs: list | None = None):
    vals = {}
    fstat = {}
    if window_idxs is None:
        window_idxs = range(len(frame_paths))

    if len(window_idxs) != cfg.window:
        return vals, fstat

    if window_idxs[-1] >= len(frame_paths):
        return vals, fstat

    widths = border_widths(cfg.sc)
    first, last = cfg.bands
    n = last - first + 1

    def load(i):
        bands, w, em, zero, bm = _load(frame_paths[window_idxs[i]], cfg.sc, widths, first)
        fstat[window_idxs[i]] = (em, zero, bm)
        return bands, w

    bands_p, _ = load(0)
    bands_c, w = load(1)

    for t in range(1, cfg.window - 1):
        bands_n, w_n = load(t + 1)
        th = np.empty(n)
        rr = np.empty(n)
        rs = np.empty(n)
        for k in range(n):
            R = bands_c[k] - 0.5 * (bands_p[k] + bands_n[k])
            S = 0.5 * (bands_n[k] - bands_p[k])
            rr[k] = weighted_rms(w, R)
            rs[k] = weighted_rms(w, S)
            th[k] = rr[k] / max(rs[k], BLTI_EPS)
        vals[window_idxs[t]] = (th, rr, rs)
        bands_p = bands_c
        bands_c = bands_n
        w = w_n

    return vals, fstat


# ---------------------------------------------------------------------------
# Sequences and windows (strides, hop) -> output rows
# ---------------------------------------------------------------------------


def load_sequences(root: Path) -> list:
    # seq
    if SEQ_RE.search(root.name):
        return [root]

    out = []
    for e in os.scandir(root):
        if not e.is_dir():
            continue
        if SEQ_RE.search(e.name):
            # root/seq
            out.append(Path(e.path))
        else:
            # root/xx/seq
            for e2 in os.scandir(e.path):
                if e2.is_dir() and SEQ_RE.search(e2.name):
                    out.append(Path(e2.path))
    return sorted(out, key=lambda p: p.name)


def compute_sequence(path: Path, cfg: Cfg):
    frame_paths = sorted(
        path.glob(PATTERN), key=lambda x: int(x.stem.rsplit("-", 1)[-1])
    )
    N = len(frame_paths)
    if N < cfg.window:
        return path.name, [], [], f"need >= {cfg.window} frames, found {N}"

    try:
        return _compute_sequence(path, cfg, frame_paths, N)
    except Exception as exc:  # noqa: BLE001
        return path.name, [], [], f"{type(exc).__name__}: {exc}"


def hop_of(cfg: Cfg, stride: int) -> int:
    return cfg.window * stride if cfg.hop is None else cfg.hop


def _compute_sequence(path, cfg, frame_paths, N):
    base = asdict(parse_name(path.name))
    names = range(cfg.bands[0], cfg.bands[1] + 1)
    resolution = load_rgb_image(frame_paths[0]).shape[1] if cfg.per_frame else None
    rows, frows = [], []
    for s in cfg.strides:
        seq_start = cfg.start
        seq_len = cfg.window * s
        while seq_start < N:
            seq_end = seq_start + seq_len
            if seq_end > N:
                break
            window_idxs = range(seq_start, seq_end, s)
            vals, fstat = compute_blti(frame_paths, cfg, window_idxs)
            th = np.mean([vals[t][0] for t in vals], axis=0)
            rr = np.mean([vals[t][1] for t in vals], axis=0)
            rs = np.mean([vals[t][2] for t in vals], axis=0)
            em = [fstat[t][0] for t in fstat]
            row = dict(base)
            row.update(
                stride=s,
                window_len=cfg.window,
                start_frame=seq_start,
                edge_mass_mean=float(np.mean(em)),
                edge_mass_min=float(np.min(em)),
                zero_weight_frames=int(np.sum([fstat[t][1] for t in fstat])),
                border_max_band=int(np.min([fstat[t][2] for t in fstat])),
            )
            for col, v in (("blti", th), ("rmsr", rr), ("rmss", rs)):
                row.update({f"{col}_{k}": float(x) for k, x in zip(names, v)})
            rows.append(row)

            if cfg.per_frame:
                for t, (th, rr, rs) in sorted(vals.items()):
                    fr = dict(base)
                    fr.update(
                        resolution=resolution,
                        stride=s,
                        frame_idx=t,
                        edge_mass=fstat[t][0],
                        zero_weight=fstat[t][1],
                        border_max_band=fstat[t][2],
                    )
                    for k, *v in zip(names, th, rr, rs):
                        fr[f"blti_{k}"], fr[f"rmsr_{k}"], fr[f"rmss_{k}"] = map(float, v)
                    frows.append(fr)

            seq_start += hop_of(cfg, s)

    if not rows:
        return (
            path.name,
            [],
            [],
            f"no complete window: {N} frames, start {cfg.start}, window {cfg.window}, strides {cfg.strides}",
        )
    return path.name, rows, frows, ""


# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------

_CFG = None


def _init_worker(cfg):
    global _CFG
    _CFG = cfg
    cv2.setNumThreads(1)


def _run_one(p: Path, cfg: Cfg):
    t = time.perf_counter()
    name, rows, frows, err = compute_sequence(p, cfg)
    return name, rows, frows, err, time.perf_counter() - t


def _run_in_worker(p: Path):
    return _run_one(p, _CFG)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def selftest() -> int:
    rng = np.random.default_rng(0)
    img = rng.random((128, 128))
    b1 = compute_bands(img, scales(1.0, 6))
    b2 = compute_bands(img, scales(0.5, 9))
    d = max(float(np.abs(b2[j + 2] - b1[j]).max()) for j in range(6))
    print(
        f"re-indexing identity  B_j(sigma0=1) == B_(j+2)(sigma0=0.5): max |diff| = {d:.2e}"
    )
    sc = scales(0.5, 12)
    x = np.arange(512)
    worst = 0.0
    for k, wl in enumerate(band_wavelengths(sc)):
        for q in (16, 8, 4):
            B = [
                compute_bands(np.tile(np.sin(2 * np.pi * (x / wl - t / q)), (16, 1)), sc[k : k + 2])[0]
                for t in range(q + 2)
            ]
            one = np.ones_like(B[0])
            th = np.mean([
                weighted_rms(one, c - 0.5 * (p + n)) / weighted_rms(one, 0.5 * (n - p))
                for p, c, n in zip(B, B[1:], B[2:])
            ])
            worst = max(worst, abs(th / math.tan(math.pi / q) - 1))
    print(
        f"stripes moving 1/16, 1/8, 1/4 wavelength per frame: theta = tan(pi*d/wavelength), largest error {100 * worst:.2f} %"
    )
    ok = d < 1e-9 and worst < 0.05
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def build_argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        help="a sequence folder, or a folder with sequence folders in it or one level below",
    )
    ap.add_argument("-o", "--output-dir", type=Path, default=Path("temporal_data"))
    ap.add_argument("--output-format", default="parquet", choices=("parquet", "csv"))
    ap.add_argument("--sigma0", type=float, default=0.5, help="scale of band 0 in px")
    ap.add_argument(
        "--bands",
        type=int,
        nargs=2,
        default=[0, 11],
        metavar=("FIRST", "LAST"),
        help="bands to compute; band k lies between sigma0*sqrt(2)^k and sigma0*sqrt(2)^(k+1), so its number does not depend on FIRST and LAST",
    )
    ap.add_argument("--strides", type=int, nargs="+", default=[1])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument(
        "--window",
        type=int,
        default=100,
        help="frames per sub-sequence (of the strided sequence)",
    )
    ap.add_argument(
        "--hop",
        type=int,
        default=None,
        help="distance between window starts, in original frames, for all strides (default: window x stride, windows do not overlap)",
    )
    ap.add_argument(
        "--match",
        default=None,
        metavar="REGEX",
        help="only process sequences whose name matches this regular expression",
    )
    ap.add_argument(
        "--per-frame",
        action="store_true",
        help="also write per-centre-frame values (large)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="sequences per output file (a file is written after every batch)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="sequences processed in parallel (0 = all CPU cores). Each worker is single-threaded.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run in the same output dir (skips sequences listed in done_sequences.txt; settings must match)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="only process the first N sequences (quick test / timing)",
    )
    ap.add_argument("--selftest", action="store_true")
    return ap


def main() -> int:
    ap = build_argument_parser()
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    if a.input_dir is None or not a.input_dir.is_dir():
        ap.error("--input-dir must be an existing directory")
    if a.window < 3:
        ap.error("window must be >= 3")
    if a.hop is not None and a.hop < 1:
        ap.error("hop must be >= 1")
    if not 0 <= a.bands[0] <= a.bands[1]:
        ap.error("bands must be 0 <= FIRST <= LAST")
    out_dir = a.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Cfg(
        sigma0=a.sigma0,
        bands=tuple(a.bands),
        start=a.start,
        strides=tuple(sorted(set(a.strides))),
        window=a.window,
        hop=a.hop,
        per_frame=a.per_frame,
        sc=scales(a.sigma0, a.bands[1] + 1),
    )

    wl = band_wavelengths(cfg.sc)
    settings = {
        "sigma0": cfg.sigma0,
        "bands": list(cfg.bands),
        "scales_px": cfg.sc,
        "peak_wavelength_px": wl,
        "start": cfg.start,
        "strides": list(cfg.strides),
        "window": cfg.window,
        "hop": [hop_of(cfg, s) for s in cfg.strides],
        "border_px": border_widths(cfg.sc),
    }
    done_file = out_dir / "done_sequences.txt"
    existing = sorted(out_dir.glob(f"part-*.{a.output_format}"))
    done_names: set = set()
    if a.resume:
        bj = out_dir / "bands.json"
        if bj.exists():
            old = json.loads(bj.read_text())
            diff = [
                k
                for k in (
                    "sigma0",
                    "bands",
                    "start",
                    "strides",
                    "window",
                    "hop",
                    "border_px",
                )
                if old.get(k) != settings[k]
            ]
            if diff:
                ap.error(
                    f"--resume: settings differ from the earlier run in {diff}; use a new --output-dir"
                )
        if done_file.exists():
            done_names = {x for x in done_file.read_text().split("\n") if x}
        part = len(existing)
    else:
        if existing:
            ap.error(
                f"{out_dir} already contains part files; use --resume or another --output-dir (nothing was deleted)"
            )
        done_file.write_text("")
        part = 0
    (out_dir / "bands.json").write_text(json.dumps(settings, indent=2))
    print(
        "bands (peak wavelength px):",
        ", ".join(f"{k}:{w:.2f}" for k, w in enumerate(wl) if k >= cfg.bands[0]),
    )

    all_seqs = load_sequences(a.input_dir)
    if a.match:
        all_seqs = [p for p in all_seqs if re.search(a.match, p.name)]
    seqs = [p for p in all_seqs if p.name not in done_names]
    if a.limit > 0:
        seqs = seqs[: a.limit]
    total = len(seqs)
    workers = a.workers if a.workers > 0 else (os.cpu_count() or 1)
    workers = max(1, min(workers, total)) if total else 1
    print(
        f"Found {len(all_seqs)} sequences ({len(done_names)} already done, {total} to do); start {cfg.start}, strides {cfg.strides}; "
        f"window {cfg.window}; hop {settings['hop']}; workers {workers}",
        flush=True,
    )
    rows_b, frows_b, names_b = [], [], []
    done = failed = 0
    t0 = time.perf_counter()

    def flush():
        nonlocal part
        if not rows_b:
            return
        out = out_dir / f"part-{part:05d}.{a.output_format}"
        write_to_file(out, rows_b, a.output_format)
        if frows_b:
            pf = out_dir / "per_frame"
            pf.mkdir(exist_ok=True)
            write_to_file(
                pf / f"part-{part:05d}.{a.output_format}", frows_b, a.output_format
            )
        with done_file.open("a") as fh:  # recorded only after the part file exists
            fh.write("\n".join(names_b) + "\n")
        print(
            f"      saved {out.name} ({len(rows_b):,} rows, {len(names_b)} sequences)",
            flush=True,
        )
        rows_b.clear()
        frows_b.clear()
        names_b.clear()
        part += 1

    def handle(res):
        nonlocal done, failed
        name, rows, frows, err, dt = res
        done += 1
        if err:
            failed += 1
            warn(f"{name}: {err}", stream=sys.stderr)
        else:
            rows_b.extend(rows)
            frows_b.extend(frows)
            names_b.append(name)
        el = time.perf_counter() - t0
        eta = el / done * (total - done)
        print(
            f"[{done}/{total}] {name}  {dt:6.1f}s{'  FAILED' if err else ''}  elapsed {el / 60:6.1f} min  ETA {eta / 60:7.1f} min",
            flush=True,
        )
        if len(names_b) >= a.batch_size:
            flush()

    if workers == 1:
        for p in seqs:
            handle(_run_one(p, cfg))
    else:
        with mp.Pool(workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            for res in pool.imap_unordered(_run_in_worker, seqs, chunksize=1):
                handle(res)
    flush()
    print(
        f"done: {done - failed} ok, {failed} failed, time={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
