#!/usr/bin/env python3
"""
test_pilot_analysis.py - checks pilot_analysis.py on tables with known truth and on generated images.

    python tests/test_pilot_analysis.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blti import load_sequences
from pilot_analysis import WAVELENGTHS, choose_step, flow_on_structures, invalid_windows, measure, to_json


def _table(**px):
    rows = []
    for name, v in px.items():
        kind, _, axis = name.partition("_")
        for scene, speed in enumerate(v if isinstance(v, list) else [v] * 8):
            rows += [dict(sequence=f"{name}-{scene}-{st}", scene=f"S{scene}", lighting=lit, type=kind, axis=axis or "x", stride=st,
                          median_px=st * speed, p90_px=2 * st * speed) for lit in ("lit", "unlit") for st in (1, 2, 5)]
    return pd.DataFrame(rows)


def main():
    import tempfile

    def choice(**px):
        return {k: (d["stride"], d["bands"]) for k, d in choose_step(_table(**px)).items()}

    every = list(range(12))
    mixed = _table(rot_x=[0.2] * 5 + [2.8] * 3, rot_y=[0.2] * 8)
    mixed.loc[(mixed.scene == "S0") & (mixed.axis == "y") & (mixed.lighting == "lit"), "median_px"] *= 3
    mixed = choose_step(mixed)["rot"]
    first, scenes = mixed["first_band"], mixed["valid_scenes"]
    checks = [
        ("0.2 px per step: all 12 bands only at stride 1", choice(rot=0.2) == {"rot": (1, every)}),
        ("0.05 px per step: all 12 bands at every stride -> largest stride", choice(rot=0.05) == {"rot": (5, every)}),
        ("three fast scenes (2.8 px) of eight do not limit the others: all 12 bands", choice(rot=[0.2] * 5 + [2.8] * 3) == {"rot": (1, every)}),
        ("four fast scenes: only bands where at least 5 scenes are valid (from 24 px, band 7)", choice(rot=[0.2] * 4 + [2.8] * 4) == {"rot": (1, every[7:])}),
        ("every axis must have 5 valid scenes: the slower axis alone is not enough",
         choice(rot_x=[0.2] * 4 + [0.6] * 4, rot_y=0.2) == {"rot": (1, every[2:])}),
        ("first band per scene, lighting and motion: S0 0.6 px lit rot-y -> 2, only there; S7 2.8 px rot-x -> 7",
         [first[x] for x in ("S0 lit rot-y", "S0 unlit rot-y", "S0 lit rot-x", "S7 lit rot-x", "S7 lit rot-y")] == [2, 0, 0, 7, 0]),
        ("valid scenes per band: rot-x 5 up to band 6, then 8; rot-y lit 7 up to band 1, then 8",
         scenes["lit rot-x"] == [5] * 7 + [8] * 5 and scenes["lit rot-y"] == [7] * 2 + [8] * 10),
        ("bands of every candidate step are listed, 0.2 px per step", mixed["bands_per_stride"] == {1: every, 2: every[1:], 5: every[4:]}),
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
        smooth = cv2.GaussianBlur(noise.astype(float), (0, 0), 10)
        smooth = np.uint8(255 * (smooth - smooth.min()) / np.ptp(smooth))
        weak = np.uint8(100 + (tex / 255 - 0.5) * 60)
        slow = {n: float(np.median(flow_on_structures(x[:, :200].copy(), x[:, 1:201].copy()))) for n, x in (("smooth", smooth), ("weak", weak))}
        got = [measure(p, (1, 2, 5)) for p in load_sequences(Path(d))]
        m = [r for _, x in got for r in x]
        w = pd.DataFrame([r for x, _ in got for r in x])
        bad = invalid_windows(w)
    checks += [
        ("any scene, method, lighting, motion and number of frames is measured",
         {(r["scene"], r["lighting"], r["type"], r["axis"]) for r in m} == {("AnyScene", "lit", "trans", "z"), ("Other", "unlit", "rot", "y")}),
        ("smooth texture and texture with low contrast, 1 px: measured motion within 5 %", all(abs(v - 1) < 0.05 for v in slow.values())),
        ("texture moving 1 and 2 px per frame: measured motion within 5 %",
         all(abs(r["median_px"] / r["stride"] / (1 if r["type"] == "trans" else 2) - 1) < 0.05 for r in m)),
    ]
    checks += [
        ("one blank frame -> window 0 invalid in all bands; structures only in the outer 18 px -> window 100 invalid from band 6 (12 px) on",
         [tuple(x.values()) for x in bad] == [("AnyScene", "lit", "trans-z", 0, "blank frame", 0), ("AnyScene", "lit", "trans-z", 100, "image border", 6)]),
        ("decisions.json can be read back unchanged", json.loads(to_json(dict(a=mixed["valid_scenes"], b=bad))) == dict(a=mixed["valid_scenes"], b=bad)),
        ("windows only from complete groups of 100 frames", list(w.start_frame) == [0, 100]),
    ]
    w.loc[1, [f"border_share_{k}" for k in WAVELENGTHS]] = 0.5
    checks += [("border share of exactly 0.50 -> valid", len(invalid_windows(w)) == 1)]
    for text, ok in checks:
        print(("PASS " if ok else "FAIL ") + text)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
