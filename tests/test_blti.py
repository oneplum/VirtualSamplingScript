#!/usr/bin/env python3
"""
test_blti.py - checks blti.py: bands do not depend on sigma0, and theta of moving stripes follows tan(pi*d/wavelength).

    python tests/test_blti.py
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blti import band_wavelengths, compute_bands, scales, weighted_rms


def main() -> int:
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


if __name__ == "__main__":
    sys.exit(main())
