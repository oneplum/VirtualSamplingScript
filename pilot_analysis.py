#!/usr/bin/env python3
"""
pilot_analysis.py - prepares the experiment from rendered sequences: marks invalid windows and chooses the render step and the BLTI bands.

Input
  -i        folder with sequence folders; every scene, lighting and motion found there is used
Output
  -o        windows.csv         measured: blank frames and share of the edge weights at the image border, per window
            image_motion.csv    measured: image motion per sequence and step
            decisions.json      decided from them: step and reported bands for rot and for trans, first valid band per scene,
                                lighting and motion, invalid windows

    python pilot_analysis.py -i [sequence directory] -o [directory] --workers 0
    python pilot_analysis.py -i [sequence directory] -o [directory] --match "lin-[nl]-15-"     # only some of the sequences
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from blti import PATTERN, Cfg, band_wavelengths, edge_weights, load_sequences, scales
from common import load_rgb_image, parse_name

FLOW_EVERY = 50
STEP_MAX_FLOW = 1 / 8
MAX_BORDER = 0.5
MIN_SCENES = 5

SIGMAS = scales(Cfg.sigma0, Cfg.bands[1] + 1)
WAVELENGTHS = dict(enumerate(band_wavelengths(SIGMAS)))
BORDER_PX = [math.ceil(round(2 * s, 6)) for s in SIGMAS[1:]]


# ---------------------------------------------------------------------------
# 1: measurements per sequence: edge weights per window, image motion
# ---------------------------------------------------------------------------


def border_shares(w):
    total = float(w.sum())
    if total == 0:
        return [0.0] * len(BORDER_PX)
    return [1 - float(w[m:-m, m:-m].sum()) / total for m in BORDER_PX]


def flow_on_structures(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    flow = dis.calc(a, b, None)
    g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    q = np.quantile(g, 0.95)
    mask = g >= 0.25 * q if q > 0 else np.zeros_like(g, bool)
    return np.hypot(flow[..., 0], flow[..., 1])[mask]


def measure(seq, strides):
    cv2.setNumThreads(1)
    frames = sorted(seq.glob(PATTERN), key=lambda x: int(x.stem.rsplit("-", 1)[-1]))
    info = parse_name(seq.name)
    key = dict(sequence=seq.name, scene=info.dataset_name, lighting="lit" if info.lighting_enabled else "unlit",
               type=info.trans_type, axis=info.trans_axis)
    pairs = {st: range(0, len(frames) - st, FLOW_EVERY) for st in strides}
    needed = {i for st in strides for t in pairs[st] for i in (t, t + st)}
    blank, share, grey = [], [], {}
    for i, f in enumerate(frames):
        rgb = load_rgb_image(f)
        img = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        w = edge_weights(img / 255)
        blank.append(not w.any())
        share.append(border_shares(w))
        if i in needed:
            grey[i] = np.round(img).astype(np.uint8)

    windows = []
    for s in range(0, len(frames) - Cfg.window + 1, Cfg.window):
        top = np.max(share[s : s + Cfg.window], axis=0)
        windows.append(dict(key, start_frame=s, blank_frames=sum(blank[s : s + Cfg.window]),
                            **{f"border_share_{k}": float(x) for k, x in enumerate(top)}))
    motion = []
    for st in strides:
        m = [flow_on_structures(grey[t], grey[t + st]) for t in pairs[st]]
        m = np.concatenate(m) if m else np.empty(0)
        if not len(m):
            raise ValueError(f"{seq.name}: no motion measurable at stride {st} ({len(frames)} frames)")
        motion.append(dict(key, stride=st, median_px=float(np.median(m)), p90_px=float(np.quantile(m, 0.9))))
    return windows, motion


def measure_all(root, match, strides, workers):
    seqs = [p for p in load_sequences(Path(root)) if re.search(match, p.name)]
    if not seqs:
        raise SystemExit("no sequences found")
    windows, motion = [], []
    with mp.Pool(min(workers or os.cpu_count() or 1, len(seqs))) as pool:
        for i, (w, m) in enumerate(pool.imap(partial(measure, strides=strides), seqs), 1):
            windows += w
            motion += m
            print(f"[{i}/{len(seqs)}] {seqs[i - 1].name}", flush=True)
    return pd.DataFrame(windows), pd.DataFrame(motion)


# ---------------------------------------------------------------------------
# 2: invalid windows
# ---------------------------------------------------------------------------


def invalid_windows(windows):
    rows = []
    for r in windows.to_dict("records"):
        near = [k for k in WAVELENGTHS if r[f"border_share_{k}"] > MAX_BORDER]
        if r["blank_frames"] or near:
            rows.append(dict(scene=r["scene"], lighting=r["lighting"], motion=f"{r['type']}-{r['axis']}", start_frame=int(r["start_frame"]),
                             reason="blank frame" if r["blank_frames"] else "image border",
                             invalid_from_band=0 if r["blank_frames"] else near[0]))
    return rows


# ---------------------------------------------------------------------------
# 3: render step and bands, rotation and translation on their own
# ---------------------------------------------------------------------------


def choose_step(motion):
    m = motion.groupby(["type", "stride", "lighting", "axis", "scene"]).median_px.max()
    valid = pd.DataFrame({k: m <= STEP_MAX_FLOW * wl for k, wl in WAVELENGTHS.items()})
    scenes = valid.groupby(level=["type", "stride", "lighting", "axis"]).sum()
    out = {}
    for kind, n in scenes.groupby(level="type"):
        fewest = n.groupby(level="stride").min()
        bands = {int(st): [k for k in WAVELENGTHS if fewest.loc[st, k] >= MIN_SCENES] for st in fewest.index}
        best = max(bands, key=lambda st: (len(bands[st]), st))
        first = len(WAVELENGTHS) - valid.loc[(kind, best)].sum(axis=1)
        out[kind] = dict(stride=best, bands=bands[best], largest_motion_px=round(float(m.loc[(kind, best)].max()), 4), bands_per_stride=bands,
                         valid_scenes={f"{lit} {kind}-{axis}": x.tolist() for (lit, axis), x in n.loc[(kind, best)].iterrows()},
                         first_band={f"{scene} {lit} {kind}-{axis}": int(k) for (lit, axis, scene), k in first.items()})
    return out


def to_json(decisions):
    return re.sub(r'\[[^\[\]{}]*\]|\{[^{}]*"start_frame"[^{}]*\}', lambda x: re.sub(r"\s+", " ", x[0]), json.dumps(decisions, indent=1))


def run(a):
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    windows, motion = measure_all(a.input_dir, a.match, sorted(set(a.strides)), a.workers)
    invalid, steps = invalid_windows(windows), choose_step(motion)
    windows.to_csv(out / "windows.csv", index=False, float_format="%.6f")
    motion.to_csv(out / "image_motion.csv", index=False, float_format="%.4f")
    (out / "decisions.json").write_text(to_json(dict(steps_and_bands=steps, invalid_windows=invalid)), encoding="utf-8")
    for kind, d in steps.items():
        print(f"{kind}: stride {d['stride']}, bands {d['bands'] or 'none (fewer than ' + str(MIN_SCENES) + ' valid scenes)'}, "
              f"largest motion {d['largest_motion_px']:.3f} px")
        for st, bands in d["bands_per_stride"].items():
            print(f"  stride {st}: bands {bands}")
        print("  valid scenes per band:")
        print(pd.DataFrame.from_dict(d["valid_scenes"], orient="index").to_string())
    print(f"invalid windows: {len(invalid)} of {len(windows)}")
    print("written to", out)
    return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input-dir")
    ap.add_argument("-o", "--output-dir", default="pilot_report")
    ap.add_argument("--match", default="", metavar="REGEX", help="only sequences whose name matches this regular expression")
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 5], help="candidate steps, as multiples of the rendered step")
    ap.add_argument("--workers", type=int, default=0, help="sequences measured in parallel (0 = all CPU cores)")
    a = ap.parse_args(argv)
    if not a.input_dir:
        ap.error("--input-dir is required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
