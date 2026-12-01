# Pilot: what to render and how to read it

## Render (1000 frames each, 512x512, level 1, same naming as the main experiment)
| Set | Content | Sequences | Frames |
|---|---|---|---|
| pilot/ | 8 scenes x unlit/lit x {lin@1, lin@15} x {rot-x, rot-y, rot-diag, trans-x, trans-y} | 160 | 160 k |
| pilot_null/ | the same two configurations, 3 rotations only, start angle +0.18 deg (half a step); identical file names | 96 | 96 k |
Total 256 k frames (about 2.7 % of the 9.6 M of the main experiment). lin@1 and lin@15 are main-experiment configurations, so pilot/ is reused.
Optional, only if the translation gate passes: trans null with start position +0.0005.

## BLTI
    python blti2.py -i pilot      -o pilot_blti      --sigma0 0.5 --K 9 --strides 1 2 4 5 --window 100 --hop 100 --frames 1000 --multi-process -w 8
    python blti2.py -i pilot_null -o pilot_null_blti --sigma0 0.5 --K 9 --strides 1       --window 100 --hop 100 --frames 1000 --multi-process -w 8
    python pilot_analysis.py --blti pilot_blti --null pilot_null_blti --out pilot_results

## Decisions, written down before the pilot is looked at
| Decision | Rule | Output |
|---|---|---|
| windows per sequence (view-angle coverage) | smallest k with median per-scene RMSE <= 5 % and 95th percentile of the 8-scene-mean error <= 5 %, per lighting; take the larger | A: window_resampling.csv, fig_resampling.png |
| stride / step | main run uses stride 1 unless stride 1 retains the largest share of the effect and strides >= 2 lose it | B: stride_sensitivity.csv |
| margin | max(10 %, largest scene-level 95th percentile of the null contrast); equivalence claims are only possible if the null SD is below the printed limit (0.114 for n=8, margin 10 %) | C: null_contrast.csv |
| gap closure usable | share of scenes whose lin@1 -> lin@15 gap exceeds the margin | D: margin_vs_gap.csv |
| primary bands | fixed from image evidence and the band profile before the main run; not tuned on H1-H3 | E: band_profile.csv, fig_bands.png |
| number of motions | single-axis endpoints within 5 % of the 3-axis mean -> fewer rotations in the main run; translation gate preview decides whether translation is rendered | F: motions.csv |

## Caveats
- Choose by precision and coverage, never by where the lin@1 -> lin@15 gap is largest (lin@15 is also the upper anchor of step 3).
- Evenly spread start angles can alias with a periodic view dependence (for example a 90 deg grid symmetry). The script reports random and spread subsets side by side; if spread is not clearly better, prefer jittered starts.
- The null contrast measures phase sensitivity of the pipeline. It is a lower bound on the variation a method contrast has to beat, not a substitute for the scene-level CI.
- Self-test uses synthetic data only. No real pilot data exist yet.
