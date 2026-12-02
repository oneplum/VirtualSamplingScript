# Pilot decisions (tasks 8 and 9)

Data: lin@1 and lin@15, 8 scenes x unlit/lit x 5 motions, level 1, 1000 frames, 512x512, blti2.py (sigma0 0.5, K 9, window 100),
tiled design (hop = 100 x stride) at strides 1, 2 and 5. Every stride covers the full 360 deg circle (10, 5 and 2 windows).
All numbers below come from `pilot_decide.py` (tables in this folder) and were re-computed independently from the raw parquet files.
Contrast = difference of log theta (endpoint: mean over bands 2-7), lin@15 minus lin@1, mean over windows and the three rotations,
scene = unit (n = 8 per lighting). Negative = lin@15 is more stable.

## 8a  Stride: choose 1 (0.36 deg per frame)

| stride | step | windows (span) | effect unlit [95% CI] | effect lit [95% CI] | t unlit / lit | scenes beyond 10 % margin (unlit / lit) | lin@1 cells at ceiling (unlit / lit) | agreement with stride 1 (Pearson, 16 units) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.36 deg | 10 (36 deg) | -44.1 % [-62.9, -15.8] | -50.0 % [-64.4, -29.9] | -3.36 / -4.85 | 5 / 8 | 13 % / 15 % | 1 |
| 2 | 0.72 deg | 5 (72 deg) | -27.6 % [-46.0, -3.0] | -30.6 % [-46.1, -10.6] | -2.61 / -3.41 | 5 / 7 | 0 % / 10 % | 0.89 |
| 5 | 1.80 deg | 2 (180 deg) | -9.9 % [-20.1, +1.5] | -9.2 % [-16.8, -0.9] | -2.07 / -2.62 | 2 / 3 | 9 % / 33 % | 0.71 |

Why stride 1, in order of weight:
1. Only stride 1 resolves the strongest available contrast beyond the 10 % margin in both lightings (verdict "better > margin").
   Stride 2 does so only for lit; at stride 5 the unlit interval contains 0.
2. The effect shrinks monotonically with stride in every band (band medians in `ceiling_by_band.csv` / report) and for every rotation axis,
   both lightings. A stride 4 run (288 deg) would fall between strides 2 and 5 and cannot beat stride 1, so it is not needed.
3. Stride 5 saturates: 33 % of the lin@1 cells (lit) are at the ceiling and Tree1-lit is at the ceiling for both lin@1 and lin@15, so its "no effect"
   there is saturation, not stability.
4. Data efficiency: with the same 1000 rendered frames stride 1 gives 980 centre frames, stride 2 490, stride 5 196.
5. Stride 1 is the step that is actually displayed in an animation (0.36 deg per frame).
Not decisive: split-half reliability of the scene contrast is about the same for all strides (r 0.975 - 0.987), so it did not discriminate.
Limit: only lin@1 vs lin@15 was measured, and 0.36 deg is the smallest step available. The monotone trend suggests an even smaller step would
be at least as sensitive, but that would need new renders and is not planned.
Main run: stride 1 only, window 100, hop 100, all 10 windows. Strides 2 and 5 are not computed again.

## 8b  Windows per sequence: all 10
Resampling (stride 1, windows dropped at random): <= 5 % error of the scene contrast needs k >= 6 windows (unlit) and k >= 8 (lit).
Dropping a single window changes the scene contrast by a median 1.3 % (unlit) / 1.8 % (lit), at most 3.6 % / 4.4 % in the worst scene.
The frames are rendered anyway and the BLTI cost is about 1.5 min per sequence per core (measured on my test core; check your own with --limit 2), so all 10 windows (full orbit, no subsampling).
Evenly spread subsets (k = 5, 72 deg apart) look suspiciously good (0.25 % / 1.0 %) while k = 4 and k = 6 do not: aliasing with the view geometry, do not use.

## 8c  sigma0 = 0.5, K = 9, T = 100; primary bands 2-7 (5.3 - 30.2 px)
Bands 2-7 are exactly the six bands of Appendix D (sigma0 = 1, K = 6; verified identity B_j(sigma0=1) = B_(j+2)(sigma0=0.5)).
Band 0 (2.7 px) is the noisiest: 20 % (unlit) / 51 % (lit) of its lin@1 cells are at the ceiling and its effect is weak (-8 / -13 %).
Band 8 (42.7 px) has the same effect as band 7 (plateau, -67 / -69 %) and adds nothing to the endpoint but sensitivity to the 16 px border.
Bands 0, 1 and 8 stay in the data as descriptive bands (fine shimmer, coarse crawl), not in the endpoint. T = 100 was fixed, not tested.

## 8d  Margin: keep 10 %
Noise of the scene contrast from view placement: split-half RMS 0.049 (log) for 5-window halves, so about 0.035 (3.5 %) for the 10-window estimate;
leave-one-window-out worst scene 4.4 %. Both are well below 10 % (log 0.095). The pilot has no phase-shifted null copy; an optional check costs no rendering:
`python blti2.py -i pilot -o pilot_blti_s1_off50 --strides 1 --start 50 --hop 100 --workers N` (windows shifted by half a window, 9 windows).
Raise the margin only if its 95th percentile of the scene-level difference exceeds 10 %.
Three unlit scenes (Tree1, Tree2, ML2) have a lin@1 -> lin@15 gap of only 5 - 6 %: below the margin, so for them "no difference" is the expected verdict.

## 8e  Window screening (frozen rules)
R1 validity, applied identically to ALL configurations of a (scene, lighting, motion, start window) so that comparisons stay paired (analyze_main.py step 0 already does this):
drop the window if any frame has edge_mass < 0.002 (blank or all-white frame) or border mass > 0.5.
Pilot: triggers only for ML2-unlit rot-x, windows starting at 200, 300, 400 (zero_weight_frames 75 - 100 of 100). The border rule never triggered, also not for translation.
zero_weight_frames is bimodal (0 or >= 75), so any threshold between 1 and 74 gives the same result.
R2 silhouette flag (sensitivity analysis only, never an exclusion in the primary analysis because it is computed from the residual itself):
window flagged when the mean of sil_2..sil_7 >= 0.5. Pilot: 0 flagged windows in 15 of 16 scene x lighting units (their largest value is 0.06).

## 8f  ML2 rule
ML2-unlit is a silhouette-dominated scene: 56 of 100 stride-1 window rows are flagged (median sil 0.55, 90th percentile 0.90): rot-x 15/20, trans-y 19/20, trans-x 13/20, rot-diag 5/20, rot-y 4/20 (rows = 10 windows x 2 rates).
Window screening cannot repair that: only 17 of the 27 valid windows survive sil < 0.5, and 2 survive sil < 0.25.
lin@15 vs lin@1 for ML2-unlit: -6.5 % with the validity rule only, -14.8 % with sil < 0.5 (rot-x -34 %, rot-y and rot-diag about -3 %).
Rule: ML2-unlit stays in the primary analysis (scene = unit, n = 8) with R1 only; the R2-screened result (threshold 0.5) is reported next to it as a
pre-specified sensitivity analysis; a verdict that involves ML2-unlit is stated only if both agree, otherwise it is marked "silhouette-dependent".
ML2-lit is clean (sil median 0.00) because its transfer function differs: check that ML2-lit TF (0.397 / 0.006) against the paper first.

## 9  Ceiling-band diagnostic
Independent noise between frames gives rho = -1/2 and theta = sqrt(3) = 1.73. A band cell (one band, one window) is "at ceiling" when theta >= 0.9 x sqrt(3) = 1.56 (rho <= -0.42).
Theta can exceed sqrt(3) (Aneurism1-lit lin@1 has a median of 1.90), so the ceiling means "no temporal coherence left", not a hard cap.
Per configuration (primary bands x windows x rotations, stride 1): share at ceiling.
- Aneurism1 lin@1: 87 % (unlit, median theta 1.73) and 87 % (lit, median 1.90): censored.
- Every other scene x lighting x lin@1 cell set: 0 - 13 % (largest: Head1-unlit 13 %, Aneurism2-lit 10 %). lin@15: 0 % everywhere except Tree1-lit 5 %.
- Across bands (lin@1): 12 - 17 % unlit and 13 - 22 % lit for bands 2-8; band 0 lit 51 %.
Rule for the main analysis: report the share for every configuration; flag a configuration as censored at >= 50 %.
A contrast with a censored side is a lower bound (a decorrelated configuration cannot look worse). A verdict "equivalent" is not allowed when either side is censored, and two censored configurations are
"indistinguishable (saturated)". Expected in the main run: Aneurism1 baselines, and more configurations of Aneurism1 and the lowest sampling rates.

## Also from the pilot (not asked, needed for the design)
- Rotations: a single axis differs from the three-axis mean by 5 - 14 % RMSE (tolerance 5 %, only lit rot-x is below it): keep rot-x, rot-y and rot-diag.
- Translation gate (stride 1, lin@1/lin@15 ratio in the coarse bands, rule: median ratio >= 1.5 and >= 2/3 of the scenes above 1.3):
  lit passes (median 1.52 / 1.55, 6 of 8 scenes), unlit fails (1.05 / 1.02, 2 of 8). Applied per lighting, translation would be analysed for lit only.
