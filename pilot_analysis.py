#!/usr/bin/env python3
"""
pilot_analysis.py - prepares the experiment from rendered sequences: marks invalid windows and chooses the render step and the BLTI bands.

Input
  -i        folder with sequence folders; every scene, lighting and motion found there is used
Output
  -o        windows.csv, image_motion.csv      measurements per window and per sequence
            invalid_windows.csv                windows with a blank frame or with structures mostly at the image border
            step_choice.csv, decisions.json    step and bands for rot and for trans

    python pilot_analysis.py -i [sequence directory] -o [directory] --workers 0
    python pilot_analysis.py -i [sequence directory] -o [directory] --match "lin-[nl]-15-"     # only some of the sequences
    python pilot_analysis.py --selftest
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
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 5, 7, 1.5, 0)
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
            rows.append({c: r[c] for c in ("sequence", "scene", "lighting", "type", "axis", "start_frame")}
                        | dict(reason="blank frame" if r["blank_frames"] else "image border",
                               invalid_from_band=0 if r["blank_frames"] else near[0]))
    return pd.DataFrame(rows, columns=["sequence", "scene", "lighting", "type", "axis", "start_frame", "reason", "invalid_from_band"])


# ---------------------------------------------------------------------------
# 3: render step and bands, rotation and translation on their own
# ---------------------------------------------------------------------------


def choose_step(motion):
    out, rows = {}, []
    for kind, g in motion.groupby("type"):
        fastest = g.loc[g.groupby("stride").median_px.idxmax()].set_index("stride")
        p90 = g.groupby("stride").p90_px.max()
        valid = {st: [k for k, wl in WAVELENGTHS.items() if fastest.median_px[st] <= STEP_MAX_FLOW * wl] for st in fastest.index}
        chosen = max(valid, key=lambda st: (len(valid[st]), st))
        rows += [dict(type=kind, stride=st, largest_motion_px=fastest.median_px[st], fastest_sequence=fastest.sequence[st],
                      largest_p90_px=p90[st], n_bands=len(valid[st]), bands=" ".join(map(str, valid[st])), chosen=st == chosen) for st in valid]
        out[kind] = dict(stride=int(chosen), bands=valid[chosen], largest_motion_px=float(fastest.median_px[chosen]))
    return out, pd.DataFrame(rows)


def run(a):
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    windows, motion = measure_all(a.input_dir, a.match, sorted(set(a.strides)), a.workers)
    invalid = invalid_windows(windows)
    decisions, table = choose_step(motion)
    windows.to_csv(out / "windows.csv", index=False, float_format="%.6f")
    invalid.to_csv(out / "invalid_windows.csv", index=False)
    motion.to_csv(out / "image_motion.csv", index=False, float_format="%.4f")
    table.to_csv(out / "step_choice.csv", index=False, float_format="%.4f")
    (out / "decisions.json").write_text(json.dumps(decisions, indent=1), encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"invalid windows: {len(invalid)} of {len(windows)}")
    for kind, d in decisions.items():
        print(f"{kind}: stride {d['stride']}, bands {d['bands'] or 'none (motion too large)'}")
    print("written to", out)
    return 0


# ---------------------------------------------------------------------------
# Self-test: choice on tables with known truth, measurements on generated images
# ---------------------------------------------------------------------------


def _table(**px):
    return pd.DataFrame([dict(sequence=f"{name}{st}", type=name.split("_")[0], stride=st, median_px=st * v, p90_px=2 * st * v)
                         for name, v in px.items() for st in (1, 2, 5)])


def selftest():
    import tempfile

    def choice(**px):
        return {k: (d["stride"], d["bands"]) for k, d in choose_step(_table(**px))[0].items()}

    every = list(range(12))
    checks = [
        ("0.2 px per step: all 12 bands only at stride 1", choice(rot=0.2) == {"rot": (1, every)}),
        ("0.05 px per step: all 12 bands at every stride -> largest stride", choice(rot=0.05) == {"rot": (5, every)}),
        ("the fastest sequence decides: 0.6 px -> bands from 5.3 px (band 2)", choice(rot_a=0.2, rot_b=0.6) == {"rot": (1, every[2:])}),
        ("rotation and translation on their own", choice(rot=0.2, trans=1.0) == {"rot": (1, every), "trans": (1, every[4:])}),
        ("motion too large for every band -> no bands", choice(rot=50.0)["rot"][1] == []),
    ]
    with tempfile.TemporaryDirectory() as d:
        noise = np.random.default_rng(0).integers(0, 256, (200, 400), np.uint8)
        tex = cv2.GaussianBlur(noise.astype(float), (0, 0), 3)
        tex = np.uint8(255 * (tex - tex.min()) / np.ptp(tex))
        for name, speed in (("AnyScene-0-cr-l-7-n-0-trans-z", 1), ("Other-1-lin-n-15-n-0-rot-y", 2)):
            (Path(d) / name).mkdir()
            for t in range(60 if speed == 2 else 200):
                img = tex[:, speed * t % 100 : speed * t % 100 + 200].copy()
                if speed == 1 and t == 30:
                    img[:] = 0
                if speed == 1 and t == 170:
                    img[:] = 0
                    img[:, :18] = noise[:, :18]
                cv2.imwrite(str(Path(d) / name / f"{name}-{t}.png"), img)
        got = [measure(p, (1, 2, 5)) for p in load_sequences(Path(d))]
        m = [r for _, x in got for r in x]
        w = pd.DataFrame([r for x, _ in got for r in x])
        bad = invalid_windows(w)
    checks += [
        ("any scene, method, lighting, motion and number of frames is measured",
         {(r["scene"], r["lighting"], r["type"], r["axis"]) for r in m} == {("AnyScene", "lit", "trans", "z"), ("Other", "unlit", "rot", "y")}),
        ("texture moving 1 and 2 px per frame: measured motion within 5 %",
         all(abs(r["median_px"] / r["stride"] / (1 if r["type"] == "trans" else 2) - 1) < 0.05 for r in m)),
    ]
    checks += [
        ("one blank frame -> window 0 invalid in all bands; structures only in the outer 18 px -> window 100 invalid from band 6 (12 px) on",
         list(zip(bad.start_frame, bad.reason, bad.invalid_from_band)) == [(0, "blank frame", 0), (100, "image border", 6)]),
        ("windows only from complete groups of 100 frames", list(w.start_frame) == [0, 100]),
    ]
    w.loc[1, [f"border_share_{k}" for k in WAVELENGTHS]] = 0.5
    checks += [("border share of exactly 0.50 -> valid", len(invalid_windows(w)) == 1)]
    for text, ok in checks:
        print(("PASS " if ok else "FAIL ") + text)
    return 0 if all(ok for _, ok in checks) else 1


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
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.input_dir:
        ap.error("--input-dir is required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
