#!/usr/bin/env python3

"""
input: directory path of sequences
output: csv or parquet
sequence name format: volname-level-method-lighting-rate-vmethod-subdiv-transforms-axis
one row per (sequence, stride, window); columns:
  parse_name() fields (dataset_name,level,method,lighting_enabled,true_samples,virtual_sampling_method,virtual_samples,trans_type,trans_axis),
  sigma0, stride, window_len, start_frame, n_centers, edge_mass_mean/min, border_mass_max,
  diagnostics (NOT part of BLTI, for window screening): white_frac_mean/max (pixels with all channels >= 0.99), flat_frac_mean,
     hardedge_area_mean / hardedge_wmass_mean (area / edge-weight share of boundaries between two flat colour regions),
     zero_weight_frames (frames whose edge weights are all zero -> theta falls back to the unweighted RMS),
     sil_0..sil_{K-1} (share of the weighted residual energy sum(w R^2) lying on those hard edges, mean over centre frames),
  blti_0.., rmsr_0.., rmss_0..
speed: --workers N processes N sequences in parallel; --no-sil skips the hard-edge diagnostics (flat_frac, hardedge_*, sil_* become NaN, ~35 % faster);
a progress line with timing and ETA is printed after every sequence; --resume continues an interrupted run.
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
from typing import Any

import cv2
import numpy as np

from common import load_rgb_image, parse_name, warn, write_to_file

PATTERN = "*.png"
BLTI_ALPHA = 2**0.5
BLTI_P = 95.0
BLTI_GAMMA = 2.0
BLTI_EPS = 1e-6
SEQ_RE = re.compile(r"-(rot|trans)-(x|y|z|diag)$")


@dataclass
class Cfg:
    sigma0: float = 0.5
    K: int = 9
    start: int = 0
    strides: tuple = (1, 2, 4)
    window: int = 100
    hop: int = 100
    border: int = 16
    per_frame: bool = False
    sc: tuple | None = None
    sil: bool = True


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


def _luminance_image(path: Path) -> np.ndarray:
    rgb = load_rgb_image(path) / 255.0
    limage = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return limage


def _edge_weights(frame: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.hypot(gx, gy)

    q_p = np.percentile(gradient, BLTI_P)
    if q_p == 0:
        return np.zeros_like(gradient, dtype=np.float64)

    normalized = np.clip(gradient / q_p, 0.0, 1.0)

    return normalized**BLTI_GAMMA


def _weighted_rms(weight: np.ndarray, X: np.ndarray) -> float:
    sum_weight = np.sum(weight)
    if sum_weight < BLTI_EPS:
        return float(np.sqrt(np.mean(X**2)))

    return float(np.sqrt(np.sum(weight * X**2) / sum_weight))


def _compute_bands(frame: np.ndarray, sc: tuple) -> list[np.ndarray]:
    bands: list[np.ndarray] = []

    curr = cv2.GaussianBlur(frame, (0, 0), sigmaX=sc[0])

    for sigma in sc[1:]:
        next = cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma)
        bands.append(curr - next)
        curr = next

    return bands


# --- diagnostics (not part of BLTI; written next to it so that windows can be screened without looking at theta) ---------------
FLAT_STD = 0.004        # a pixel is "flat" if the luminance std in its 7x7 neighbourhood is below this
FLAT_MIN_AREA = 300     # a flat colour class counts only if it covers at least this many flat pixels
HARD_DIL = 5            # two flat classes closer than ~2*HARD_DIL px are treated as separated by a hard edge
HARD_STEP = 0.2         # ... and the luminance range in a 5x5 neighbourhood must be at least this (a step, not a smooth gradient)
WHITE_MIN = 0.99        # "white" = all channels at least this


def _hard_edge_zone(rgb: np.ndarray, lum: np.ndarray):
    """pixels within ~3 px of a boundary between two different FLAT colour regions (e.g. white volume face against the background).
    Returns (zone, flat). Content edges inside textured regions are not part of the zone."""
    mu = cv2.blur(lum, (7, 7))
    flat = np.sqrt(np.maximum(cv2.blur(lum * lum, (7, 7)) - mu * mu, 0.0)) < FLAT_STD
    q = np.round(rgb * 15).astype(np.int32)
    key = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    keys, counts = np.unique(key[flat], return_counts=True)
    cnt = np.zeros(lum.shape, np.int16)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * HARD_DIL + 1, 2 * HARD_DIL + 1))
    for kk, cc in zip(keys, counts):
        if cc >= FLAT_MIN_AREA:
            cnt += cv2.dilate((flat & (key == kk)).astype(np.uint8), kern).astype(np.int16)
    step = (cv2.dilate(lum, np.ones((5, 5), np.uint8)) - cv2.erode(lum, np.ones((5, 5), np.uint8))) >= HARD_STEP
    zone = (cnt >= 2) & step
    return cv2.dilate(zone.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, flat


def _load(path: Path, sc: tuple, border: int, sil: bool = True):
    rgb = load_rgb_image(path) / 255.0
    img = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    bands = _compute_bands(img, sc)
    w = _edge_weights(img)
    tot = float(w.sum())
    m = border
    if tot > 0 and m > 0:
        inner = float(w[m:-m, m:-m].sum())
        border_mass = (tot - inner) / tot
    else:
        border_mass = 0.0
    if sil:
        zone, flat = _hard_edge_zone(rgb, img)
        flat_frac = float(flat.mean())
        hardedge_area = float(zone.mean())
        hardedge_wmass = float(w[zone].sum() / tot) if tot > 0 else 0.0
    else:
        zone = None
        flat_frac = hardedge_area = hardedge_wmass = float("nan")
    diag = dict(
        white_frac=float((rgb.min(axis=-1) >= WHITE_MIN).mean()),
        flat_frac=flat_frac,
        hardedge_area=hardedge_area,
        hardedge_wmass=hardedge_wmass,
        zero_weight=int(tot == 0),
    )
    return bands, w, float(w.mean()), border_mass, zone, diag


def _share(weight: np.ndarray, zone: np.ndarray, X: np.ndarray) -> float:
    """share of the weighted energy sum(w X^2) that lies in the hard-edge zone (same unweighted fallback as _weighted_rms)."""
    if np.sum(weight) < BLTI_EPS:
        weight = np.ones_like(X)
    tot = float(np.sum(weight * X ** 2))
    return float(np.sum(weight[zone] * X[zone] ** 2) / tot) if tot > 0 else 0.0


def compute_blti(frame_paths: list, cfg: Cfg, window_idxs: list | None = None):
    vals = {}
    fstat = {}
    if window_idxs is None:
        window_idxs = range(len(frame_paths))

    if len(window_idxs) != cfg.window:
        return vals, fstat

    if window_idxs[-1] >= len(frame_paths):
        return vals, fstat

    def load(i):
        bands, w, em, bm, zone, diag = _load(frame_paths[window_idxs[i]], cfg.sc, cfg.border, cfg.sil)
        fstat[window_idxs[i]] = (em, bm, diag)
        return bands, w, zone

    bands_p, _, _ = load(0)
    bands_c, w, zone = load(1)

    for t in range(1, cfg.window - 1):
        bands_n, w_n, zone_n = load(t + 1)
        th = np.empty(cfg.K)
        rr = np.empty(cfg.K)
        rs = np.empty(cfg.K)
        sil = np.empty(cfg.K)
        for k in range(cfg.K):
            R = bands_c[k] - 0.5 * (bands_p[k] + bands_n[k])
            S = 0.5 * (bands_n[k] - bands_p[k])
            rr[k] = _weighted_rms(w, R)
            rs[k] = _weighted_rms(w, S)
            th[k] = rr[k] / max(rs[k], BLTI_EPS)
            sil[k] = _share(w, zone, R) if zone is not None else np.nan
        vals[window_idxs[t]] = (th, rr, rs, sil)
        bands_p = bands_c
        bands_c = bands_n
        w = w_n
        zone = zone_n

    return vals, fstat


def compute_sequence(path: Path, cfg: Cfg):
    frame_paths = sorted(
        path.glob(PATTERN), key=lambda x: int(x.stem.rsplit("-", 1)[-1])
    )
    N = len(frame_paths)
    if N < cfg.window:
        return path.name, [], [], f"window must be >= {cfg.window}"

    try:
        return _compute_sequence(path, cfg, frame_paths, N)
    except Exception as exc:  # noqa: BLE001
        return path.name, [], [], f"{type(exc).__name__}: {exc}"


def _compute_sequence(path, cfg, frame_paths, N):
    base = asdict(parse_name(path.name))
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
            sl = np.mean([vals[t][3] for t in vals], axis=0)
            dg = [fstat[t][2] for t in fstat]
            em = [fstat[t][0] for t in fstat]
            bm = [fstat[t][1] for t in fstat]
            row = dict(base)
            cs = [seq_start + i * s for i in range(1, cfg.window - 1)]
            row.update(
                sigma0=cfg.sigma0,
                stride=s,
                window_len=cfg.window,
                start_frame=seq_start,
                n_centers=len(cs),
                edge_mass_mean=float(np.mean(em)),
                edge_mass_min=float(np.min(em)),
                border_mass_max=float(np.max(bm)),
                white_frac_mean=float(np.mean([d["white_frac"] for d in dg])),
                white_frac_max=float(np.max([d["white_frac"] for d in dg])),
                flat_frac_mean=float(np.mean([d["flat_frac"] for d in dg])),
                hardedge_area_mean=float(np.mean([d["hardedge_area"] for d in dg])),
                hardedge_wmass_mean=float(np.mean([d["hardedge_wmass"] for d in dg])),
                zero_weight_frames=int(np.sum([d["zero_weight"] for d in dg])),
            )
            for k in range(cfg.K):
                row[f"blti_{k}"] = float(th[k])
            for k in range(cfg.K):
                row[f"rmsr_{k}"] = float(rr[k])
            for k in range(cfg.K):
                row[f"rmss_{k}"] = float(rs[k])
            for k in range(cfg.K):
                row[f"sil_{k}"] = float(sl[k])
            rows.append(row)

            if cfg.per_frame:
                for t, (th, rr, rs, sl_t) in sorted(vals.items()):
                    fr = dict(base)
                    fr.update(
                        resolution=512,
                        sigma0=cfg.sigma0,
                        stride=s,
                        frame_idx=t,
                        edge_mass=fstat[t][0],
                        border_mass=fstat[t][1],
                        **fstat[t][2],
                    )
                    for k in range(cfg.K):
                        fr[f"blti_{k}"] = float(th[k])
                        fr[f"rmsr_{k}"] = float(rr[k])
                        fr[f"rmss_{k}"] = float(rs[k])
                        fr[f"sil_{k}"] = float(sl_t[k])
                    frows.append(fr)

            seq_start += cfg.hop

    return path.name, rows, frows, ""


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


def selftest() -> int:
    rng = np.random.default_rng(0)
    img = rng.random((128, 128))
    b1 = _compute_bands(img, scales(1.0, 6))
    b2 = _compute_bands(img, scales(0.5, 9))
    d = max(float(np.abs(b2[j + 2] - b1[j]).max()) for j in range(6))
    print(
        f"re-indexing identity  B_j(sigma0=1) == B_(j+2)(sigma0=0.5): max |diff| = {d:.2e}"
    )
    for s0, K in ((1.0, 6), (0.5, 9)):
        print(
            f"sigma0={s0}, K={K}: peak wavelengths px =",
            [round(x, 2) for x in band_wavelengths(scales(s0, K))],
        )
    return 0 if d < 1e-9 else 1


def build_argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strided / windowed BLTI.")
    p.add_argument("-i", "--input-dir", type=Path)
    p.add_argument("-o", "--output-dir", type=Path, default=Path("temporal_data"))
    p.add_argument("--output-format", choices=("parquet", "csv"), default="parquet")
    p.add_argument("--sigma0", type=float, default=0.5)
    p.add_argument("--K", type=int, default=9)
    p.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--start", type=int, default=0)
    p.add_argument(
        "--window",
        type=int,
        default=100,
        help="frames per sub-sequence (of the strided sequence)",
    )
    p.add_argument(
        "--hop",
        type=int,
        default=100,
        help="distance between window starts, in original frames",
    )
    p.add_argument("--border", type=int, default=16)
    p.add_argument(
        "--per-frame",
        action="store_true",
        help="also write per-centre-frame values (large)",
    )
    p.add_argument(
        "--batch-size", type=int, default=20, help="sequences per output file (a file is written after every batch)"
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="sequences processed in parallel (0 = all CPU cores). Each worker is single-threaded.",
    )
    p.add_argument(
        "--no-sil",
        action="store_true",
        help="skip the hard-edge diagnostics (flat_frac, hardedge_*, sil_* = NaN); about 35%% faster",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run in the same output dir (skips sequences listed in done_sequences.txt; settings must match)",
    )
    p.add_argument("--limit", type=int, default=0, help="only process the first N sequences (quick test / timing)")
    p.add_argument("--selftest", action="store_true")
    return p


_CFG = None


def _init_worker(cfg):
    global _CFG
    _CFG = cfg
    cv2.setNumThreads(1)  # parallelism is across sequences; OpenCV threads would only oversubscribe the CPU


def _run_one(p: Path, cfg: Cfg):
    t = time.perf_counter()
    name, rows, frows, err = compute_sequence(p, cfg)
    return name, rows, frows, err, time.perf_counter() - t


def _run_in_worker(p: Path):
    return _run_one(p, _CFG)


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.input_dir is None or not args.input_dir.is_dir():
        parser.error("--input-dir must be an existing directory")
    if args.window < 3:
        parser.error("window must be great equal 3")
    cfg = Cfg(
        args.sigma0,
        args.K,
        args.start,
        tuple(sorted(set(args.strides))),
        args.window,
        args.hop,
        args.border,
        args.per_frame,
    )
    cfg.sc = scales(cfg.sigma0, cfg.K)
    wl = band_wavelengths(cfg.sc)

    cfg.sil = not args.no_sil
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "sigma0": cfg.sigma0,
        "K": cfg.K,
        "scales_px": cfg.sc,
        "peak_wavelength_px": wl,
        "start": cfg.start,
        "strides": list(cfg.strides),
        "window": cfg.window,
        "hop": cfg.hop,
        "border": cfg.border,
        "sil": cfg.sil,
    }
    done_file = out_dir / "done_sequences.txt"
    existing = sorted(out_dir.glob(f"part-*.{args.output_format}"))
    done_names: set = set()
    if args.resume:
        bj = out_dir / "bands.json"
        if bj.exists():
            old = json.loads(bj.read_text())
            diff = [k for k in ("sigma0", "K", "start", "strides", "window", "hop", "border", "sil") if k in old and old[k] != settings[k]]
            if diff:
                parser.error(f"--resume: settings differ from the earlier run in {diff}; use a new --output-dir")
        if done_file.exists():
            done_names = {x for x in done_file.read_text().split("\n") if x}
        part = len(existing)
    else:
        if existing:
            parser.error(f"{out_dir} already contains part files; use --resume or another --output-dir (nothing was deleted)")
        done_file.write_text("")
        part = 0
    (out_dir / "bands.json").write_text(json.dumps(settings, indent=2))
    print(
        "bands (peak wavelength px):",
        ", ".join(f"{k}:{w:.2f}" for k, w in enumerate(wl)),
    )

    all_seqs = load_sequences(args.input_dir)
    seqs = [p for p in all_seqs if p.name not in done_names]
    if args.limit > 0:
        seqs = seqs[: args.limit]
    total = len(seqs)
    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    workers = max(1, min(workers, total)) if total else 1
    print(
        f"Found {len(all_seqs)} sequences ({len(done_names)} already done, {total} to do); start {cfg.start}, strides {cfg.strides}; "
        f"window {cfg.window}; hop {cfg.hop}; workers {workers}; sil {cfg.sil}",
        flush=True,
    )
    rows_b, frows_b, names_b = [], [], []
    done = failed = 0
    t0 = time.perf_counter()

    def flush():
        nonlocal part
        if not rows_b:
            return
        out = out_dir / f"part-{part:05d}.{args.output_format}"
        write_to_file(out, rows_b, args.output_format)
        if frows_b:
            pf = out_dir / "per_frame"
            pf.mkdir(exist_ok=True)
            write_to_file(pf / f"part-{part:05d}.{args.output_format}", frows_b, args.output_format)
        with done_file.open("a") as fh:  # recorded only after the part file exists
            fh.write("\n".join(names_b) + "\n")
        print(f"      saved {out.name} ({len(rows_b):,} rows, {len(names_b)} sequences)", flush=True)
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
            f"[{done}/{total}] {name}  {dt:6.1f}s{'  FAILED' if err else ''}  elapsed {el/60:6.1f} min  ETA {eta/60:7.1f} min",
            flush=True,
        )
        if len(names_b) >= args.batch_size:
            flush()

    if workers == 1:
        for p in seqs:
            handle(_run_one(p, cfg))
    else:
        with mp.Pool(workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            for res in pool.imap_unordered(_run_in_worker, seqs, chunksize=1):
                handle(res)
    flush()
    print(f"done: {done - failed} ok, {failed} failed, time={time.perf_counter() - t0:.1f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
