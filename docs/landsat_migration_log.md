# Landsat Migration Log

## 2026-10-21: Pixel Size From Raster Metadata

Change: scripts read pixel area from each raster's transform instead of a hard-coded
10 m value (PIX_HA = 0.01). New shared settings in scripts/sensor_config.py:
LCI_SENSOR, LCI_RF_DIR, LCI_OUT_DIR (defaults reproduce the Sentinel-2 setup).

Test script: scripts/interpreter_change_stable_conflicts.py

- 10 m Sentinel-2: committed vs. edited version produced byte-identical outputs
  (5 files, 72 interpreter pairs).
- 30 m Landsat (/vol/v1/HLS_Prithvi/HLS_prithvi_outputs): ran successfully,
  29 interpreter pairs, 0.09 ha per pixel; area_ha = pixels x 0.09 on all rows.

Landsat run command:

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs \
    LCI_OUT_DIR=reports_landsat python scripts/interpreter_change_stable_conflicts.py

Open items:
- Landsat results are provisional (not committed) pending two open questions about the Landsat
  reference data: whether all-zero edge rows/columns (code 0) are padding, and whether the
  June batch used an older label set.
- Some scripts (e.g. spatial_structure, sampling_experiment_ABCD, window_sampling_approach*,
  build_spectral_confusion, model_class_ci_5class) follow LCI_RF_DIR but not LCI_OUT_DIR.
  Do not run them with LCI_RF_DIR set until they use out_path, or they will overwrite reports/.
- Scripts that need data/raw/model_maps/ were only checked for clean imports and identical
  file patterns (model maps not on Islay); full output comparison still to do.

## 2026-10-21: beaver_example_figure.py Scale Bar, Zoom, and Overlap Fix

Change: the scale bar (length, height, position), patch-box padding, and zoom margin are now set
in meters and converted with each raster's resolution, instead of fixed pixel counts that assumed
10 m. At 30 m the old bar was 100 px (3 km) but labeled "1 km", and the zoom margin (45 px)
covered nearly the whole 113-px cell. The 1 km scale bar now moves to the bottom-right when its
bar or label would overlap the padded patch box (prints a WARN if both corners collide).

- 10 m Sentinel-2 (variables unset, outputs to scratch): bekka 36142 and mina 13691 are
  byte-identical to the previous version. peter 07373 changed on purpose: its patch is in the
  bottom-left corner, so the old bar ran through the patch box. The bar is now bottom-right.
- 30 m Landsat: ran successfully, outputs in reports_landsat/reports/beaver_examples/
  (bekka 50601: 81 px, ~7.3 ha; myscon 07373: 20 px, ~1.8 ha; 0.09 ha per pixel). Bar is
  1000/30 = 33.3 px, matching its "1 km" label; zoom margin is 15 px. Both PNGs inspected:
  no text or bar overlaps the patch, the box, or the panel edge.

Landsat run command:

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs \
    LCI_OUT_DIR=reports_landsat python scripts/beaver_example_figure.py

Open items:
- Grid 10333 sample 41 is skipped (ALREADY_SHOWN, from the Sentinel-2 work); decide whether to
  keep skipping it for Landsat.

## 2026-10-22: plot_change_stable_examples.py Cell Width in the Title

Change: the cell width in each figure title was `a.shape[1] * 10 / 1000` km, which assumed 10 m
pixels. It now uses the raster's pixel width (`abs(transform.a)` times the CRS linear unit). At
30 m the old title said 1.1 km for a 113-px Landsat cell; it now says 3.4 km (113 x 30 m).

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel): reran interpreter_change_stable_conflicts.py
  and plot_change_stable_examples.py. All 10 example PNGs and all CSV/text outputs are
  byte-identical to the copy saved before the fix.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): the CSV/text outputs are unchanged, and only the 10 PNGs changed.
  Every Landsat rf_class raster is 113 px wide at 30 m, so all 10 titles now say 3.4 km
  (checked visually on rank01 and rank07).
- No other 10 m assumptions were found: the figure has no scale bar, and hectares in the title
  come from the CSV, which uses SC.uniform_pixel_area_m2.

Open item (fixed 2026-10-22, see below): the legend (`bbox_to_anchor=(0.5, 0.20)`) was drawn
over the bottom strip of both map panels, hiding part of the map and some outlines.

## 2026-10-22: plot_change_stable_examples.py Legend Overlap Fixed

Change: the legend now sits in its own strip between the maps and the caption, so it no longer
covers the map panels, the outlines, or any text. The script measures the legend height with the
renderer, makes the figure taller by that height plus a 0.15 in gap above and below (rounded up to
whole 150 dpi pixels), and anchors the legend 0.15 in under the drawn map bottoms. The maps, title,
and caption keep the same size and spacing as before. A fit-check prints the legend, map, and
caption positions for each figure and a WARN if the legend overlaps a map column or the caption, or
is wider than the figure.

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel): the CSV/text outputs are byte-identical. The
  10 example PNGs changed only in legend position. Pixel comparison with the copy saved before the
  fix: the title band and caption are pixel-identical (the caption is shifted down by the new
  strip, 76 or 102 px). Above the old legend, the map band differs only by 1-2/255 anti-aliasing
  on contour-line edges, which is not visible. The only real change is the old legend band: the
  map pixels it used to hide are now shown, and the legend is drawn below the maps. Figures are
  76 or 102 px taller (one or two legend rows).
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): the CSV/text outputs are unchanged. No WARNs in any of the 10
  figures. The legend strip of all 10 was inspected visually: the legend is clear of the maps,
  the outlines, and the caption.
- Python environment for these runs: /vol/v1/bekka/venvs/lci (matplotlib 3.11.2).

## 2026-10-22: change_class_examples.py Scale Bar, Zoom, and Overlap Fix

Change: the same 10 m assumptions that beaver_example_figure.py had (fixed 2026-10-21) are now
gone from change_class_examples.py. The 1 km scale bar was a fixed 100 px, which is right at 10 m
but almost the whole 113-px cell at 30 m. The bar length, bar height and offset, the patch-box
padding (6 px = 60 m) and the zoom margin (45 px = 450 m) are now set in meters and converted with
the raster's pixel size (`abs(transform.a)`). The script reuses `_overlaps` from
beaver_example_figure.py. If the bar or its label would overlap the padded patch box, the bar
moves to the bottom-right corner, as in the beaver script. If that corner is also blocked, it
tries top-right and then top-left, with the label below the bar. It prints which corner it used,
or a WARN if every corner collides.

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel, all four classes): a fresh run of the
  unchanged script was byte-identical to the existing check_sentinel PNGs and was saved as the
  "before" copy. After the fix, 16 of 20 PNGs are byte-identical. The other 4 changed on purpose,
  because the old bar crossed the patch box: harvest peter 48800, development robert 01993,
  insect_disease peter 51183, and beaver peter 07373. In each of these the bar is now
  bottom-right. Image sizes are unchanged, and the only pixel differences are in the bar and
  "1 km" label rows, at the old bottom-left spot and the new bottom-right spot. All four were
  inspected: the bar no longer touches the box.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat, all four classes): every cell is 113 x 113 px at 30 m. The bar is
  1000/30 = 33.3 px, which matches its "1 km" label. Box padding is 2 px and the zoom margin is
  15 px. The zoom panels now show 5-68% of the cell; with the old 45 px margin they showed most
  of it. Bar moves: insect_disease bekka 31832 and beaver myscon 07373 went bottom-right.
  harvest bekka 37243 went top-right, because its 130 ha patch box reaches both bottom corners
  (the first version, with only the bottom-right fallback, warned and the bar crossed the box).
  No WARNs. All 20 PNGs were inspected: no bar or label overlaps the patch box, a box edge, or
  the panel edge.
- Python environment: /vol/v1/bekka/venvs/lci.

Open items:
- With --class beaver, this script writes to reports/beaver_examples/ with the same file names
  as beaver_example_figure.py (for example beaver_example_bekka_cell36142_sample567.png). Whichever
  runs last overwrites the other's figure under the same LCI_OUT_DIR.
- beaver_example_figure.py still has only the bottom-right fallback. None of its current figures
  need more, but it would warn on a cell like harvest 37243.

## 2026-10-22: Scripts Passing on Both Sensors Without Code Changes

- interpreter_change_change_conflicts.py: Sentinel-2 output byte-identical to the committed
  reports/; Landsat 29 pairs, 45 conflict px (4.0 ha) at 0.09 ha/px. Cosmetic: the
  "a few thousand pixels" note (printed when < 5000 px) is inaccurate for Landsat.
- inspect_and_plot.py (--stats-all and --montage 9, run separately; the script does one task
  per run): Sentinel-2 class distribution identical to an earlier laptop run (272 rasters);
  Landsat read all 391 rasters, codes 13/40/50/62 present, Fire only in 1 raster (315 px).
  Montages look correct for both sensors.

Open items:
- Urban (code 0) is present in nearly every raster for both sensors (Sentinel-2 271/272,
  Landsat 388/391) and is about twice as common in Landsat (5.9% vs 3.0%). Check whether
  all-zero edge rows/columns are padding in the Sentinel-2 rasters as well as Landsat.

## 2026-10-22: compare_interpreters.py Passes on Both Sensors

- No code changes needed. Sentinel-2 (72 pairs) and Landsat (29 pairs) both ran without
  errors; agreement metrics in per_pair_metrics.csv are in range and the figures have no
  overlapping text. Outputs go under outputs/, which is gitignored, so there is no committed
  copy to diff against; the edit itself was verified byte-identical on Sentinel-2 earlier.

All seven scripts that need only the interpreter rasters now run on both sensors:
interpreter_change_stable_conflicts, interpreter_change_change_conflicts, compare_interpreters,
plot_change_stable_examples, change_class_examples, beaver_example_figure, inspect_and_plot.

## 2026-10-26: disagreement_geometry.py

Changes:
- Output folder now goes through SC.out_path. Before, it was a fixed
  "reports/interpreter_agreement/geometry", so LCI_OUT_DIR was ignored and any run, including a
  Landsat run, overwrote the committed reports/.
- The width_ecdf.png caption said "the resolution limit at 10 m". It now uses the raster's pixel
  side (square root of the pixel area), so it reads "10 m" on Sentinel-2 and "30 m" on Landsat.
  The script now stops with an error if the cells have different pixel sizes.
- Docstring and comments no longer say "69 cells", "1 px = 0.01 ha" or "0.1 ha = 10 px at 10 m";
  pixel size is described in general terms. No thresholds changed.

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel): 72 pairs. All 6 outputs are byte-identical
  before and after the caption/docstring edit. Against the committed reports/: the 3 CSVs are
  byte-identical; area_ecdf_focus.png and shape_index_ecdf_focus.png are pixel-identical (only
  the embedded matplotlib version differs, 3.11.0 vs 3.11.2); the committed width_ecdf.png was
  later post-processed by annotate_figures.py (extra text panel), so it is not this script's
  direct output. Nothing differs because of the newer data.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): 29 pairs, 29,301 patches (21,341 disagreement, 7,960 agreement),
  0.09 ha per pixel on every row. No "10 m" or "0.01 ha" text in the CSVs or figures. All 3
  figures inspected: no overlapping text. Development->Urban has only 1 patch, so its curve is
  not drawn (curves need >= 3 patches) and that panel shows only Urban->Development (n=11).

Open items (open for decision; not changed):
- AREA_THRESH_HA = 0.1 ha (frac_area_under/over_0p1ha, console "<0.1ha"): 10 px at 10 m, about
  1.1 px at 30 m. The smallest Landsat patch is 0.09 ha, so "< 0.1 ha" now means exactly the
  single-pixel patches.
- Width cut-offs of 1 and 2 px (frac_le_1px, frac_le_2px, frac_gt_2px and the dashed lines on
  width_ecdf.png) are in pixels: 10/20 m on Sentinel-2, 30/60 m on Landsat.
- width_ecdf.png x-axis limit of 8 px: 80 m vs 240 m. The Landsat curve is flat by ~3.5 px, so
  nothing is cut off.
- annotate_figures.py (separate script) still says "10 m each" in its width_ecdf.png text; it
  would be wrong if run on the Landsat figures.

## 2026-10-26: disagreement_geometry_bysize.py

Changes:
- Added os.makedirs(OUT, exist_ok=True) in main(). All 4 outputs already went through
  SC.out_path (OUT = DG.OUT), but the script never created the folder. It only ever ran against
  the existing reports/ folder, so with LCI_OUT_DIR set to a new folder the first to_csv would
  have failed. Without LCI_OUT_DIR this does nothing.
- Importing disagreement_geometry (and compare_interpreters, sensor_config) writes nothing:
  imported with LCI_OUT_DIR set to an empty scratch folder, which was still empty afterwards.

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel): 72 pairs, 255,985 disagreement patches.
  size_conditional_summary.csv and gs_wetland_top10.csv are byte-identical to the committed
  reports/. Nothing differs because of the newer data.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): 29 pairs, 21,341 disagreement patches, 0.09 ha per pixel on every
  row of gs_wetland_top10.csv. No "10 m" or "0.01 ha" text in the CSVs or figures (the figures
  give no resolution). Development->Urban has only 1 patch, so that ECDF panel shows only
  Urban->Development.
- git status after each run: nothing under reports/, outputs/ or exports/ modified.

PNG differences against the committed reports/ (Sentinel-2):
- gs_wetland_top10.png: the committed copy was later post-processed by annotate_figures.py
  (extra caption strip, 4533 vs 4350 px tall), so it is not this script's direct output. In
  the shared 4350 rows, 363 pixels differ by at most 2/255 (antialiasing, matplotlib 3.11.0 vs
  3.11.2).
- shape_index_area_weighted_ecdf.png: same curves and title, but the committed copy has larger
  axis-label, tick and legend fonts than the committed code produces. The plotting code is
  unchanged since fd99751, the commit that last wrote this PNG, and there is no matplotlibrc, so
  the committed PNG was not made by the committed code. Rerunning this script to regenerate
  figure_3_4c would shrink the fonts.

Open items (not changed):
1. gs_wetland_top10.png: the legend lists only the stable classes (codes 0-5), so the change
   classes shown in the maps (yellow and others) are missing from it.
2. gs_wetland_top10.png: the last word of the bottom caption ("patch.") overlaps the top
   border of the legend box, on both sensors.
3. Open for decision: THRESH_HA = 0.1 ha (the lt_0.1ha / ge_0.1ha bins) is 10 px at 10 m but
   about 1.1 px at 30 m. On Landsat, lt_0.1ha holds only the single-pixel patches (0.09 ha) and
   ge_0.1ha everything 2 px (0.18 ha) or larger.

## 2026-10-26: reviewer_directional_asymmetry.py

Changes:
- OUT is now SC.out_path("reports/interpreter_agreement"); it was the hard-coded
  "reports/interpreter_agreement", so LCI_OUT_DIR was ignored and a check run would have
  overwritten the committed CSVs and heatmap. All 3 outputs are built from OUT.
- Added os.makedirs(OUT, exist_ok=True) at the start of main(). Without LCI_OUT_DIR both
  changes leave the output location as before.
- Docstring made sensor-neutral: "all 69 double-interpreted pairs" -> "all double-interpreted
  pairs of the selected sensor", and the Outputs line notes LCI_OUT_DIR. No thresholds changed.
- The imported helpers (CI.load_legend, CI.find_pairs, CI.confusion) only read files.

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel): 72 pairs, 5 reviewers.
  reviewer_class_overassignment.csv and reviewer_directed_classpairs.csv are byte-identical to
  the committed reports/. reviewer_overassignment_heatmap.png is pixel-identical; only the
  embedded matplotlib version differs (3.11.0 vs 3.11.2). Nothing differs because of the newer
  data (the committed outputs already used 72 pairs; the old docstring's 69 was stale).
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): 29 pairs, 3 reviewers (bekka 24, myscon 23, robert 11 pairs),
  0.09 ha per pixel from the raster transform. No "10 m", "10m" or "0.01 ha" text in the CSVs or
  figure. Heatmap inspected: no overlapping text. Significant over-assignments: robert
  Insect/Disease (+5.81) and myscon Unknown (+4.17), both on about 5 ha.
- git status after each run: nothing under reports/, outputs/ or exports/ modified.

Hard-coded values (open for decision; not changed):

| Value | Where | 10 m | 30 m |
|---|---|---|---|
| self + partner < 50 px: class skipped for that reviewer | main(), class loop | 0.5 ha | 4.5 ha |
| pair < 200 px: directed class pair skipped | main(), class-pair loop | 2 ha | 18 ha |
| +1 px pseudo-count in log2((a + 1) / (b + 1)) | index, bootstrap, class pairs | 0.01 ha | 0.09 ha (pulls small classes harder toward 0) |

Bootstrap count (2000), seed (42) and dpi (140) do not depend on resolution.

Skipped by the minimum-pixel rules:

| | Class rule (< 50 px) | Pair rule (< 200 px) |
|---|---|---|
| Sentinel-2 | 5 of 65 reviewer x class cells; all Fire (0 px), one per reviewer | 442 of 780 directed pairs skipped (206 with > 0 px); 338 kept (43%) |
| Landsat | 4 of 39 cells: myscon Fire (0 px); robert Other (0 px), Unknown (31 px, ~2.8 ha), Development (23 px, ~2.1 ha) | 378 of 468 skipped (168 with > 0 px); 90 kept (19%) |

On Landsat the class rule drops classes that do have disagreement, which never happens on
Sentinel-2.

Open items (not changed):
1. Fire is missing from the Landsat heatmap: the column list in heatmap() is fixed and has no
   "Fire", so the column is dropped silently although the CSV has values (bekka +8.30, robert
   -8.30). The fix should show Fire only when it has data, so the Sentinel-2 figure (no Fire
   pixels) stays unchanged.
2. Reviewer letters are assigned alphabetically per sensor, so they mean different people on
   the two figures (Landsat A/B/C = bekka/myscon/robert; on Sentinel-2 bekka is B and robert
   is E). The code comment says they match reviewer_letter_key.csv (figure 3.5), which holds
   only for Sentinel-2.
3. Cells removed by the 50 px rule show as blank white with no explanation in the figure
   (Landsat: robert Other, Development, Unknown).

## 2026-10-26: spatial_tolerance.py

This script was not part of the earlier sensor-agnostic edits. It already found its rasters
through CI.find_pairs (LCI_SENSOR, LCI_RF_DIR) and uses no pixel area or meter text.

Changes:
- Added `import sensor_config as SC`.
- OUT is now SC.out_path("reports/interpreter_agreement"); it was the hard-coded
  "reports/interpreter_agreement", so LCI_OUT_DIR was ignored and a check run would have
  overwritten the committed CSV and PNG. Both outputs are built from OUT.
- Added os.makedirs(OUT, exist_ok=True) at the start of main(). Without LCI_OUT_DIR both
  changes leave the output location as before.
- MIN_DENOM_PX comment corrected from "~500 ha pooled" to "~50 ha pooled at 10 m (~450 ha at
  30 m)"; the value (5000 px) is unchanged. Docstring and the silent shape-mismatch skip left
  as they were.

- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel): 72 pairs. spatial_tolerance_delta.csv is
  byte-identical to the committed reports/. spatial_tolerance_delta.png is pixel-identical
  (1522x1379); only the embedded matplotlib version differs (3.11.0 vs 3.11.2). The committed
  PNG is the raw script output (no annotate_figures.py post-processing).
- Seeding confirmed: the null shifts and the pair bootstrap each use default_rng(42); the rerun
  reproduced every value, including all bootstrap CI bounds. Shifts drawn:
  [(3,-5), (3,-5), (-5,5), (5,-4)] px on both sensors.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): 29 pairs (find_pairs also returns 29, so the shape check skipped
  none). No "10 m", "0.01 ha" or km text in the CSV or figure. Figure inspected: no overlapping
  text; each panel shows 6 of 13 legend classes (Urban, Water, Wetland, Grass/Shrub,
  Agriculture, Forest), the rest removed by MIN_DENOM_PX.
- git status after each run: nothing under reports/, outputs/ or exports/ modified.

Hard-coded values (open for decision; not changed):

| Value | Meaning | 10 m | 30 m |
|---|---|---|---|
| WINDOWS = [3, 5] | match tolerance of +/-1 / +/-2 px | +/-10 / +/-20 m | +/-30 / +/-60 m |
| Null shifts, 3-5 px per axis | offset for the heterogeneity null | 30-50 m | 90-150 m |
| N_NULL = 4 | shifted copies averaged for the null | same | same |
| MIN_DENOM_PX = 5000 | minimum pooled class size to plot/print (CSV keeps all) | 50 ha | 450 ha |

Bootstrap count (2000), seed (42) and dpi (140) do not depend on resolution.

Classes left out by MIN_DENOM_PX (per direction):

| | A->B | B->A |
|---|---|---|
| Sentinel-2 | 2: Unknown (3068 px), Beaver (3911) | 2: Unknown (2008), Development (2777) |
| Landsat | 5: Unknown (60), Harvest (2864), Development (26), Fire (315), Beaver (74); Other and Insect/Disease have 0 px | 6: Unknown (109), Other (179), Harvest (2057), Development (73), Insect/Disease (108), Beaver (120); Fire has 0 px |

Open items (not changed):
1. MIN_DENOM_PX is in pixels, so the area cut is 9x larger on Landsat. Harvest is dropped on
   Landsat at 2864 px (~258 ha), about five times the 50 ha that qualifies a class on
   Sentinel-2. On Sentinel-2, Development is plotted in A->B but not in B->A.
2. Landsat results look different: delta_net_5 is negative for every class and delta_net_3 is
   ~0 or below (only Urban A->B slightly positive, +0.010, CI spans 0). Sentinel-2 had
   Development (+0.082) and Urban (+0.044) recovering above null. The fixed pixel windows and
   null shifts are 3x larger in meters on Landsat, which likely contributes; needs a decision on
   how to interpret or whether to scale the windows/shifts.
3. Docstring still says "For each of the 69 pairs"; Sentinel-2 finds 72 and Landsat 29.
4. annotate_figures.py's caption for spatial_tolerance_delta.png contains a Sentinel-2-specific
   interpretation ("only Urban/Development recover above null ... no >1-pixel
   misregistration"); it does not hold for the Landsat figure and should not be reused for it.

## 2026-10-28: Small/Large Patch Threshold Per Sensor (Decision)

Decision: the small/large disagreement-patch split is 5 pixels on Landsat (30 m,
0.45 ha) instead of 0.1 ha. Sentinel-2 keeps 0.1 ha and must stay byte-identical. "Small" is
still strictly below the threshold. This closes the open items on AREA_THRESH_HA
(disagreement_geometry.py, 2026-10-26) and THRESH_HA (disagreement_geometry_bysize.py, item 3).

Changes:
- disagreement_geometry.py: AREA_THRESH_HA replaced by SIZE_SPLITS, keyed by pixel area from
  the raster transform: 100 m^2 -> area_ha < 0.1 (same comparison as before); 900 m^2 ->
  area_px < 5 (whole pixels, so no float edge at 0.45 ha). Any other pixel area raises
  ValueError via size_split(). is_small() applies the rule; _pair_stats/write_summaries take
  the split.
- Labels on Landsat: patchpair_summary.csv columns frac_area_under_5px / frac_area_over_5px;
  size_conditional_summary.csv size_bin lt_5px / ge_5px; console "<5px (0.45ha)" and
  "(>=5 px (0.45 ha) patches)". Sentinel-2 keeps *_0p1ha, lt_0.1ha / ge_0.1ha, "<0.1ha".
- disagreement_geometry_bysize.py: THRESH_HA removed; uses DG.size_split / DG.is_small.
  build_patches now also returns the pixel area and raises ValueError if cells have
  different pixel areas (the same check disagreement_geometry.py already had).
- Docstrings in both scripts describe the per-sensor split; the quoted 55-83% / ~83% are
  marked as Sentinel-2 results.
- No figure draws or labels the threshold, so no figure code changed.

Checks (baseline = unedited scripts run first into <dir>/before, edited into <dir>/after):
- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel/{before,after}): all 10 outputs of both
  scripts (5 CSV, 5 PNG) byte-identical (cmp). Console output identical except the
  output-folder path.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat/{before,after}): only patchpair_summary.csv and
  size_conditional_summary.csv changed; patch_geometry.csv, width_distribution.csv,
  gs_wetland_top10.csv and all 5 PNGs byte-identical.
- Figures inspected (Landsat): no new overlap. The known overlap in gs_wetland_top10.png
  (caption "patch." touching the legend box, both sensors) is unchanged; not fixed here
  because fixing it would change the Sentinel-2 PNG.

Landsat split, all disagreement patches (21,341 patches, 5,667.93 ha):

| Rule | Small n (share) | Small area (share) | Large n (share) | Large area (share) |
|---|---|---|---|---|
| before: < 0.1 ha (= 1 px only) | 13,052 (61.2%) | 1,174.68 ha (20.7%) | 8,289 (38.8%) | 4,493.25 ha (79.3%) |
| after: < 5 px (1-4 px) | 19,028 (89.2%) | 2,535.75 ha (44.7%) | 2,313 (10.8%) | 3,132.18 ha (55.3%) |

For comparison, Sentinel-2 at < 0.1 ha (1-9 px): small 232,804 (90.9%) of 255,985 patches,
27.3% of 18,423.49 ha.

Landsat share of disagreement area in small patches, per focus pair (before -> after):
Forest->Wetland 17% -> 39%; Wetland->Forest 18% -> 40%; Agriculture->Grass/Shrub 13% -> 32%;
Grass/Shrub->Agriculture 15% -> 37%; Grass/Shrub->Forest 23% -> 49%; Forest->Grass/Shrub
28% -> 58%; Grass/Shrub->Wetland 7% -> 16%; Wetland->Grass/Shrub 19% -> 43%;
Development->Urban 100% -> 100% (1 patch); Urban->Development 50% -> 100% (11 patches).

Large-patch geometry on Landsat (ALL disagreement): area-weighted median shape index 1.963 ->
2.331, area-weighted median width 0.905 -> 1.099 px.

Open items (not changed):
1. Urban->Development has no patch of 5 px or more on Landsat, so size_conditional_summary.csv
   has no ge_5px row for it (empty bins are skipped, as before).
2. Column and bin names now differ by sensor (*_0p1ha vs *_5px), so anything that joins the
   two sensors' summaries must map them.

## 2026-10-28: reviewer_directional_asymmetry.py Minimum Sample Sizes Per Sensor (Decision)

Decision: the minimum pooled pixel counts are 6 px (class rule, self + partner) and
22 px (pair rule) on Landsat (30 m; 0.54 ha / 1.98 ha) instead of 50 / 200 px (4.5 ha / 18 ha).
Sentinel-2 keeps 50 / 200 px and must stay byte-identical. Skipped is still strictly below.
This closes the 50 px and 200 px rows of the 2026-10-26 "Hard-coded values" table for this
script. The +1 px pseudo-count row stays as it was.

Changes:
- MIN_PX added, keyed by pixel area from the raster transform: 100 m^2 -> cls 50, pair 200;
  900 m^2 -> cls 6, pair 22. min_px() raises ValueError for any other pixel area (same pattern
  as SIZE_SPLITS / size_split() in disagreement_geometry.py).
- build_pair_cms() now returns pix_m2; main() computes pix_ha = pix_m2 / SC.M2_PER_HA (the
  same expression as before) and uses mp["cls"] / mp["pair"] in the two skip tests.
- Docstring: one sentence on the per-sensor minimums. 50 and 200 appeared nowhere else (no
  console text, CSV column, figure text or caption in annotate_figures.py,
  build_thesis_materials.py, reports/README.md, the reliability memo or THESIS_FIGURES_AND_TABLES.md).
- Unchanged: +1 pseudo-count, bootstrap (2000, seed 42), reviewer letters, Fire column, blank
  cells, dpi.

Checks (baseline = unedited script run first into <dir>/before, edited into <dir>/after):
- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel/{before,after}): all 3 outputs
  byte-identical (cmp). Console output identical except the output-folder path.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat/{before,after}): all 3 outputs changed, by added rows/cells only.
  Every row of both "before" CSVs is present unchanged in "after".

Landsat, skipped by the minimum-pixel rules:

| | Class rule | Pair rule |
|---|---|---|
| before (< 50 / < 200 px) | 4 of 39 cells | 378 of 468 skipped (168 with > 0 px); 90 kept (19%) |
| after (< 6 / < 22 px) | 2 of 39 cells: myscon Fire, robert Other (both 0 px) | 322 of 468 skipped (112 with > 0 px); 146 kept (31%) |

- Cells added: robert Development +1.66 [+0.58, +3.29], significant (1.6 vs 0.4 ha); robert
  Unknown +0.81 [-4.81, +5.36], not significant (1.8 vs 1.0 ha). Robert Development is a new
  third significant over-assignment, after robert Insect/Disease (+5.81) and myscon Unknown
  (+4.17).
- Pairs added: 56 (bekka 26, myscon 18, robert 12), 22-172 px. 8 of them involve Fire. The
  largest are the bekka/robert Forest<->Fire (172 px, log2 +/-7.44) and Harvest<->Fire
  (130 px, +/-7.03) pairs.
- Heatmap: two cells filled in (reviewer C Development +1.66*, Unknown +0.81). The color scale
  is unchanged (+/-7.49, set by Other) and all other cells are the same. Inspected: no
  overlapping text.

Open items from 2026-10-26: item 3 (blank cells, no explanation) stays open, but on Landsat
it now concerns only robert Other (0 px). Items 1 (Fire column) and 2 (reviewer letters) are
unchanged.

## 2026-10-28: spatial_tolerance.py Minimum Class Denominator Per Sensor (Decision)

Decision: MIN_DENOM_PX is 500 px on Landsat (30 m, 45 ha pooled) instead of 5000 px
(450 ha). Sentinel-2 keeps 5000 px (50 ha) and must stay byte-identical. The comparison is
unchanged: a class is plotted/printed if denom_px >= the minimum, left out if strictly below.
The windows (3x3 and 5x5), null shifts, N_NULL, bootstrap and dpi are unchanged. This closes
open item 1 of the 2026-10-26 spatial_tolerance.py entry and the MIN_DENOM_PX row of its
"Hard-coded values" table.

Changes:
- MIN_DENOM_PX is now a dict keyed by pixel area from the raster transform: 100 m^2 -> 5000,
  900 m^2 -> 500. min_denom_px() raises ValueError for any other pixel area (same pattern as
  MIN_PX / min_px() in reviewer_directional_asymmetry.py); checked with 400 m^2.
- stack_pairs() also returns SC.uniform_pixel_area_m2() over the rasters it used (ValueError
  if they differ). main() looks up the minimum before the bootstrap and passes it to plot()
  and the console table. No random draws were added, so shifts and bootstrap are unchanged.
- The old comment "~50 ha pooled at 10 m (~450 ha at 30 m)" is replaced by per-entry comments
  (50 ha at 10 m, 45 ha at 30 m). Docstring: one sentence giving the per-sensor minimum
  (5000 px at 10 m, 500 px at 30 m) and that small classes stay in the CSV.
- The threshold appears nowhere else: no figure text, CSV column, or caption in
  annotate_figures.py, build_thesis_materials.py, build_chapter3_named_figures.py,
  reports/README.md, the reliability memo or THESIS_FIGURES_AND_TABLES.md. The console line
  reads "classes with denom>=500 px" on Landsat.

Checks (baseline = unedited script run first into <dir>/before, edited into <dir>/after):
- 10 m Sentinel-2 (only LCI_OUT_DIR=check_sentinel/{before,after}): both outputs
  (spatial_tolerance_delta.csv, .png) byte-identical (cmp); the CSV is also identical to the
  committed reports/ copy. Console output identical except the output-folder path.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat/{before,after}): 29 pairs. spatial_tolerance_delta.csv is
  byte-identical (the minimum never filtered the CSV), so no row changed. Only the PNG and the
  console table changed.

Landsat classes left out by MIN_DENOM_PX:

| | A->B | B->A |
|---|---|---|
| before (< 5000 px) | 5: Unknown (60), Harvest (2864), Development (26), Fire (315), Beaver (74) | 6: Unknown (109), Other (179), Harvest (2057), Development (73), Insect/Disease (108), Beaver (120) |
| after (< 500 px) | 4: Unknown, Development, Fire, Beaver | 5: Unknown, Other, Development, Insect/Disease, Beaver |

(0-px classes are not in the CSV: Other and Insect/Disease A->B, Fire B->A.)

- Added: Harvest in both panels (6 -> 7 classes each). A->B: delta_net_3 +0.014
  [-0.059, +0.089], delta_net_5 -0.039; it is now the first bar (highest delta_net_3) and the
  first row of the console table, CI spans 0. B->A: delta_net_3 -0.049 [-0.086, -0.006],
  delta_net_5 -0.145; third bar. Like every other Landsat class, Harvest does not recover
  significantly above the null, and its 5x5 is below its 3x3.
- Figure: the shared y-axis upper limit rises from ~0.07 to ~0.10 (Harvest A->B CI top
  +0.089), so the other bars are drawn slightly shorter; their values are unchanged. Image size
  1522 x 1376 in both. Inspected: no overlapping text; the Harvest error bar stays clear of the
  legend.

Open items (not changed):
- Fire A->B (315 px, 28 ha) is still left out on Landsat.
- Items 2-4 of the 2026-10-26 entry (negative Landsat recovery and the fixed pixel
  windows/shifts, "69 pairs" in the docstring, Sentinel-2-specific caption in
  annotate_figures.py) are still open.

## 2026-10-29: Prithvi Loader and --prithvi in collapsed_5class_confusion.py

Change: new shared loader scripts/prithvi_loader.py for the Prithvi change-detection outputs, and
a --prithvi path in scripts/collapsed_5class_confusion.py that scores the four Prithvi models
against the 30 m Landsat references. Only this one script is adapted so far.

Data (read-only):
- Prithvi outputs: /home/server/hpc/emapr/prithvi_change_results/outputs/<label_year>/<model>/<cell_id>.tif
  (per-year folders only; the 4 model folders directly under outputs/ are not used). 28,224 tiles
  (21 years x 4 models x 336 cells), all 112 x 112, 30 m, EPSG:5070, 5 float32 softmax bands named
  agriculture, development, harvest, insect_disease_defo, background. 0 NaN/inf, no value outside
  [0, 1], max |band sum - 1| = 2.6e-7, no exact argmax ties. Every tile sits 9.1021 m east and
  0.0729 m north of the 30 m reference grid; chip and output grids agree on every tile.
- Chips: chips/<label_year>/<cell_id>.tif, no NaN anywhere, no nodata value set (nodata=None, mask
  all_valid on all 7,056 files). Missing input is stored as 0 in all 6 bands: 10,172,332 of
  88,510,464 output pixels (11.5%) have all-zero input in at least one of the 4 years (323 of 336
  cells; 7 cells are all-zero in every year). No inference code (.py/.ipynb) is present under
  prithvi_change_results, only README.txt and checkpoint.txt files.
- Agriculture is never the argmax in any model, tile or pixel.
- References: /vol/v1/HLS_Prithvi/HLS_prithvi_outputs, 391 rf_class rasters (16 empty folders).
  366 match a Prithvi output under the "target" rule (all 4 models present); 25 do not (25 grid
  cells outside the 336, all in the CKIT_RF_*_grid_Landsat_* folders). Under center-based lookup
  every matched reference has exactly 12,544 pixels under a Prithvi pixel (1:1); the extra row(s)
  and column (112-338 px) are nodata.

Design (prithvi_loader.py):
- Settings: PRITHVI_ROOT (LCI_PRITHVI_ROOT), PRITHVI_MODELS, PRITHVI_YEAR_RULE = "target",
  PRITHVI_ZERO_INPUT = "any_year" ("any_year" | "label_year" | "none"), PRITHVI_BANDS,
  PRITHVI_COLLAPSE (background 1 Stable, harvest 2, development 3, insect_disease_defo 4,
  agriculture AGRICULTURE = 6; Beaver 5 never produced).
- read_probs() refuses anything that is not the documented 5-band float32 probability stack
  (band names in order, finite, in [0, 1], sums to 1 within 1e-4), so the bands can never be
  read as class codes. collapsed_argmax(): argmax first, then collapse. align_to_reference():
  center-based lookup onto each reference raster's own grid (index arithmetic, no resampling);
  reference pixels with no Prithvi pixel under the center are nodata. zero_input_mask(): from the
  chip's center crop. load_for_reference(): aligned codes plus the aligned zero-input mask, unmasked,
  or None when no output exists.

Changes to collapsed_5class_confusion.py:
- --prithvi: 4x4 census (Stable, Harvest, Development, Insect/Disease). Unknown, Fire and Beaver
  reference pixels excluded; Beaver reference pixels and what each model predicted on them in
  side_beaver.csv; Prithvi agriculture kept out of the matrix and reported by reference class in
  side_agriculture.csv. Main result masked by PRITHVI_ZERO_INPUT, unmasked result alongside
  (_masked / _unmasked files, mask column in metrics_long.csv). CIs with FPC = 1, labeled "no FPC,
  Landsat frame size unknown" (Sentinel-2 keeps N_FRAME = 21561). Also writes reference.txt
  (provenance, provisional choices, open questions, pixel accounting), scored_cells.csv and
  no_prithvi_match.csv. --prithvi requires LCI_OUT_DIR and refuses --preds.
- --truth is refused for --prithvi and for any LCI_SENSOR other than Sentinel-2.
- metrics(), ratio_cis() and plot_rownorm() take any square matrix size (plot_rownorm gains
  labels= and scheme=); bootstrap_cis() gains metrics_fn= (default metrics). The defaults
  reproduce the 5x5 behavior used by the ~15 importing scripts.
- Macro-F1 for --prithvi only (metrics_f1_zero): a class present in the reference whose F1 is
  undefined (never predicted, or predicted with no true positive) gets F1 = 0 and counts in
  macro-F1 instead of being dropped, in the point estimate, the per-class F1 and the bootstrap
  CIs. Sentinel-2 keeps metrics() unchanged (undefined F1 dropped by nanmean).

Decisions (PROVISIONAL / TO BE CONFIRMED):
- Year rule "target" (Prithvi label year = reference target year): TO BE CONFIRMED.
- Reference selection: seeded dedup (default_rng seed 42) over double-interpretations, PROVISIONAL;
  no Landsat truth set exists and exports/truth_selections.csv is never used for Landsat.
  362 cells after dedup, 337 scored, 25 without a Prithvi output.
- Zero-input mask: pixels with all-zero chip input in any of the 4 years are masked, PROVISIONAL;
  unmasked reported alongside.
- Agriculture: own category, side table only (0 px predicted).
- Beaver: excluded from the matrix like Unknown, side table.

Checks:
- 10 m Sentinel-2 end-to-end, ON SYNTHETIC MODEL MAPS: the real model inputs
  (data/raw/model_maps, data/raw/transfer_predictions) are on Google Drive, not on Islay, so the
  byte-identical check used deterministic synthetic model maps (reference crosswalk plus seeded
  noise) built in a scratch folder, with the real rf_class_maps and truth CSV linked in. The
  unedited (HEAD) and edited scripts were run with default settings (no LCI_* set) in both
  configurations (default dedup + static mosaics, and --truth --preds): all 20 outputs per
  configuration, PNGs included, byte-identical (diff -r), console output identical. Repeated after
  the macro-F1 change: still identical. This is not a run on the real model maps.
- Shared helpers, directly: the HEAD version (git show HEAD:scripts/collapsed_5class_confusion.py)
  and the edited version were loaded side by side and called on seeded random 5x5 confusion
  matrices, including empty rows, empty columns, both, no true positives, sparse, all-zero,
  single-class and off-diagonal-only matrices. metrics(): 63/63 identical (exact float bits, NaN
  included, same keys in the same order); ratio_cis(): 20/20 identical (N = 21561, 1000 and inf,
  stacks with a class never in the reference or never predicted); bootstrap_cis() with the default
  metrics_fn: 20/20 identical; plot_rownorm() with default arguments: 15/15 PNGs byte-identical.
  Negative controls (a perturbed matrix, NaN vs 0) are detected as different. This covers the
  functions the importing scripts call, independently of the synthetic end-to-end run.
- 30 m Landsat (LCI_SENSOR=Landsat, LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs,
  LCI_OUT_DIR=check_landsat): spot-check of 9 cells (reference heights 112/113/114, both vertical
  offsets, one fully zero-input cell, partly masked cells) x 4 models against an independent
  rasterio reproject (nearest) of the argmax and of the chip zero-input mask: 72/72 identical.
  All 8 confusion figures inspected: no overlapping text.

Pixel accounting (deduped, 337 cells): 4,302,701 reference px, 4,227,328 under a Prithvi pixel,
599,882 (14.2%) with zero input in some year; Beaver 1,343 px (1,312 after masking), Unknown/Fire
1,033 px (900).

Results (OA ratio CI; others bootstrap; no FPC). Masked = main, unmasked alongside:

| Model | Mask | Cells | OA | All-Stable | kappa | macro-F1 | F1 Harvest | F1 Dev | F1 I/D |
|---|---|---|---|---|---|---|---|---|---|
| fcn_frozen | any_year | 326 | 0.976 | 0.986 | 0.184 | 0.325 | 0.293 | 0.017 | 0.004 |
| fcn_frozen | none | 337 | 0.977 | 0.987 | 0.180 | 0.325 | 0.291 | 0.016 | 0.004 |
| fcn_random | any_year | 326 | 0.979 | 0.986 | 0.164 | 0.307 | 0.218 | 0.013 | 0.008 |
| fcn_random | none | 337 | 0.981 | 0.987 | 0.161 | 0.306 | 0.215 | 0.013 | 0.008 |
| fcn_unfrozen | any_year | 326 | 0.984 | 0.986 | 0.241 | 0.326* | 0.288 | 0.024 | 0.000* |
| fcn_unfrozen | none | 337 | 0.986 | 0.987 | 0.242 | 0.326* | 0.289 | 0.023 | 0.000* |
| unet3d | any_year | 326 | 0.985 | 0.986 | 0.211 | 0.326 | 0.238 | 0.070 | 0.004 |
| unet3d | none | 337 | 0.987 | 0.987 | 0.213 | 0.325 | 0.239 | 0.066 | 0.004 |

*fcn_unfrozen has 0 correct Insect/Disease pixels, so its I/D F1 is undefined; it now counts as
0 (metrics_f1_zero). Before this change it was dropped and macro-F1 read 0.435 (masked and
unmasked), a 3-class average. Macro-F1 95% bootstrap CIs (masked): fcn_frozen 0.311-0.340,
fcn_random 0.293-0.323, fcn_unfrozen 0.311-0.342, unet3d 0.304-0.351 (was 0.304-0.448, inflated
by resamples where I/D F1 was undefined). The other point estimates are unchanged; the figures do
not show F1 and are unchanged.
11 masked cells drop out entirely (all their pixels have zero input).

Run command (from the repo root; writes check_landsat/reports/collapsed_5class_confusion/):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

Open questions:
- Year rule: is the Prithvi label year the reference target year?
- Agriculture: what Prithvi "agriculture" means (conversion to agriculture?) and where it belongs
  in the collapsed scheme. It is never predicted at present.
- Zero vs NaN in chips: chips store missing input as 0; unknown whether inference converted 0 to
  NaN/-1, or whether these are the chip files used for inference.
- Landsat N_FRAME: frame size for the grid_112 cells unknown, so no FPC.
- Truth set: no adjudicated Landsat truth set; seeded dedup in the meantime.
- Not changed: reference code 0 (Urban) still folds into Stable; the 2026-10-21 question whether
  all-zero edge rows/columns are padding applies here too (225,198 code-0 px in the footprint).
- Done: macro-F1 on --prithvi counts an undefined F1 as 0 (see above); Sentinel-2 unchanged.

## 2026-10-29: Prithvi Label-Year Offset Diagnostic (scripts/prithvi_year_offset.py)

Read-only diagnostic of the provisional year rule (label year = reference target year). Each
reference cell is scored against the Prithvi output for label year = target year + offset, offset
-2..+2. A cell is skipped for an offset when no output exists for that year. Everything else is as
in collapsed_5class_confusion.py --prithvi: seeded dedup (seed 42, 362 cells), argmax and
center-based lookup via prithvi_loader.py, 4x4 census (Beaver, Unknown and Fire excluded;
agriculture out of the matrix), metrics_f1_zero, and the zero-input mask "any_year" taken from
the chip of the offset label year. prithvi_loader.py and collapsed_5class_confusion.py are
imported, not changed. The script refuses to run without LCI_OUT_DIR or with a sensor other than
Landsat (both refusals tested). Checks: offset 0 reproduces the --prithvi any_year row for every
model (326 cells, same kappa and F1s). A rerun from scripts/ gave byte-identical
outputs to the first run in check_landsat/year_offset/ (all 3 files, cmp).

Results, kappa / Harvest F1 (mask any_year). Cells = cells with an output for that year / cells
contributing valid pixels. The last column is offset 0 restricted to the 311 cells that have all
five offsets:

| Model | -2 (311/301) | -1 (322/312) | 0 (337/326) | +1 (337/326) | +2 (337/328) | 0, all-5 cells (311/300) |
|---|---|---|---|---|---|---|
| fcn_frozen | 0.021 / 0.039 | **0.261 / 0.372** | 0.184 / 0.293 | -0.000 / 0.009 | -0.005 / 0.005 | 0.182 / 0.290 |
| fcn_random | 0.006 / 0.014 | **0.238 / 0.317** | 0.164 / 0.218 | -0.003 / 0.004 | -0.006 / 0.003 | 0.164 / 0.220 |
| fcn_unfrozen | 0.027 / 0.039 | **0.336 / 0.376** | 0.241 / 0.288 | 0.000 / 0.007 | -0.005 / 0.003 | 0.242 / 0.288 |
| unet3d | 0.008 / 0.017 | **0.309 / 0.346** | 0.211 / 0.238 | 0.001 / 0.005 | -0.005 / 0.001 | 0.216 / 0.242 |

Offset -1 fits best for all four models. Compared with offset 0, kappa rises by 0.07-0.10 and Harvest
F1 by 0.08-0.11, with both Harvest recall and precision higher. +1 and +2 are at chance (kappa
~0) and -2 is near it, so the signal is tied to one year. Restricting offset 0 to the all-5 cells
moves kappa and Harvest F1 by <= 0.005, so the gain is not a cell-set effect. Harvest recall,
precision, Development F1 and Insect/Disease F1 per model and offset are in
year_offset_metrics.csv.

Caveats:
- The restricted (all-5 cells) comparison was computed for offset 0 only; offset -1 uses 322
  cells, not 311. Given how little the restriction moves offset 0, the ranking should hold.
- Development F1 favors -1 for three models; for unet3d it is 0.070 at offset 0 vs 0.064 at -1
  (0.076 at 0 on the all-5 cells). Insect/Disease F1 is <= ~0.02 at every offset, too small to
  discriminate.
- Only the any_year mask was run (not unmasked). Reference selection is still the provisional
  seeded dedup, and there are no CIs here.
- A best-fit offset of -1 means the chip years Y-1..Y+2 cover target-2..target+1. This is
  consistent with the label year being defined one year earlier than the reference target year.
  The diagnostic does not establish the definition.

Decision: PRITHVI_YEAR_RULE stays "target" in prithvi_loader.py until the Prithvi label-year
definition is confirmed. The --prithvi results above are unchanged.

Independent chip check: all 7,056 chips are float32 and none contains NaN. Pixels where all six
bands are zero vary strongly by year within a chip. For example, cell 00173 (label year 2018) has
46 to 13,649 such pixels per year (2479, 46, 621, 13,649 for Y-1..Y+2). Partial zeros (some bands
zero, not all) stay at ~120-320 per year (124, 171, 120, 316). This is consistent with missing
input stored as 0 rather than NaN.

Run command (from the repo root; writes check_landsat/reports/prithvi_year_offset/):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/prithvi_year_offset.py

## 2026-11-05: Prithvi Grid Offset Documented (Decision)

Decision: keep the existing center-based lookup in prithvi_loader.py and document the grid offset
as a known limitation. Documentation only; no calculation changes.

- The Prithvi grid is offset 9.10 m east and 0.07 m north of the 30 m reference grid (9.1021 m,
  0.0729 m), identically on every tile. Measured on all 28,224 Prithvi outputs (2026-10-29) and
  re-checked from the file headers on 2026-11-05; all 391 reference rasters sit on the 30 m grid.
- Each reference pixel takes the Prithvi pixel under its center. That pixel overlaps it by about
  70% of its area ((30 - 9.10)/30 x (30 - 0.07)/30 = 69.5%).
- So near class boundaries, especially at small change patches such as harvests, some
  model-reference disagreement may come from the grid offset rather than the model.
- Because both grids have 30 m pixels, center-based lookup is equivalent to nearest-neighbor
  resampling (confirmed by the 72/72 spot check against rasterio reproject with nearest).
  Interpolating the class codes was not used because it would create meaningless class values;
  interpolating the probabilities before taking the argmax would be a valid alternative that
  accounts for the partial overlap, but it smooths neighboring predictions.

Changes: the prithvi_loader.py module docstring, and one new "grid offset:" line in the
reference.txt provenance written by collapsed_5class_confusion.py --prithvi. It goes after the CIs
line, so summary.txt and summary_by_variant.md, which quote the earlier provenance lines, are
unchanged. The Sentinel-2 path is not touched.

Check: re-ran --prithvi into check_offset_doc/. All 32 outputs have the same file list as
check_landsat/reports/collapsed_5class_confusion/; 31 are byte-identical (cmp), including all 8
PNGs. reference.txt differs only by the added "grid offset:" line (line 11).

Run command (from the repo root):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_offset_doc /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-11-05: Prithvi Year Rule Confirmed (target - 1) and Agriculture Handling (Decisions)

Decisions:

1. Use the confirmed one-year offset for Prithvi: label year = reference target year - 1.
2. Agriculture: exclude it from the primary change-class matrix and report it separately.

Confirmed points:

- Year: for a chip covering 2001, 2002, 2003, 2004 the label year is 2002 and the change happened
  between 2002 and 2003. Our reference target year is the year the change is visible (2003), so
  the Prithvi label year = reference target year - 1. This matches the label-year offset
  diagnostic (scripts/prithvi_year_offset.py, 2026-10-29): offset -1 fit best for all four models.
- Zero input: missing input was set to 0 in all bands and 0 was used as missing, so the models saw
  0. The README's NaN -> -1 step did not apply. This closes the zero-input open question
  (the zero-input entries of 2026-10-29 are left as the historical record).
- Agriculture: the agriculture band is a change class (agricultural change), not stable
  agricultural land.

Changes (Prithvi code only):

- scripts/prithvi_loader.py: new YEAR_RULES table, with "target_minus_1" (offset -1, CONFIRMED,
  now the default PRITHVI_YEAR_RULE) and "target" (offset 0, superseded, kept so the earlier run
  stays reproducible); LCI_PRITHVI_YEAR_RULE=target selects it without editing code. New helper
  available_label_years(). Docstring and comments: year rule, zero-input meaning and agriculture
  marked confirmed; "which years the zero-input mask covers" stays PROVISIONAL.
- scripts/collapsed_5class_confusion.py, --prithvi only (module docstring paragraph and the
  Prithvi section): the open-question line in reference.txt becomes "zero input (confirmed): ...";
  the year-rule line names the rule and its status; agriculture is labeled "agricultural change
  (no reference counterpart); excluded from the primary matrix and reported separately, per
  decision". Renamed side_agriculture.csv -> side_agricultural_change.csv and column
  predicted_agriculture_px -> predicted_agricultural_change_px; side_beaver.csv label
  "Agriculture (TBC)" -> "Agricultural change". no_prithvi_match.csv gains a reason column.
- scripts/prithvi_year_offset.py: one docstring sentence noting offset -1 is now the confirmed
  rule. No calculation change; not re-run.
- Sentinel-2 path unaffected: every changed line of collapsed_5class_confusion.py is in the
  --prithvi docstring paragraph or the Prithvi section (main_prithvi and its constants);
  prithvi_loader.py is imported only by --prithvi and the offset diagnostic.

Checks:

- Reproducibility: LCI_PRITHVI_YEAR_RULE=target re-run (scratch folder) against
  check_landsat/reports/collapsed_5class_confusion/: all 16 confusion CSVs, metrics_long.csv,
  scored_cells.csv and all 8 PNGs byte-identical. no_prithvi_match.csv, side_agriculture.csv
  (now side_agricultural_change.csv) and side_beaver.csv differ only by the new reason column
  and the intended renames; their values are identical.
- New run against the offset -1 row of the year-offset diagnostic (mask any_year): cells with
  output 322, cells scored 312, valid px 3,470,355, kappa and Harvest F1 identical to 5 dp for all
  four models.
- All 8 new confusion PNGs read back: no text overlaps borders, boxes or arrows.

Results (check_year_rule/reports/collapsed_5class_confusion/; 95% CIs: OA ratio estimator,
others cell bootstrap, no FPC):

| model | mask | cells | OA | kappa | macro-F1 | F1 Harvest | kappa (old, target) | F1 Harvest (old, target) |
|---|---|---:|---|---|---|---|---|---|
| fcn_frozen | any_year | 312 | 0.979 | 0.261 (0.200-0.319) | 0.351 | 0.372 (0.289-0.451) | 0.184 | 0.293 |
| fcn_frozen | none | 322 | 0.980 | 0.257 (0.200-0.309) | 0.350 | 0.373 (0.290-0.445) | 0.180 | 0.291 |
| fcn_random | any_year | 312 | 0.980 | 0.238 (0.176-0.297) | 0.334 | 0.317 (0.239-0.393) | 0.164 | 0.218 |
| fcn_random | none | 322 | 0.981 | 0.232 (0.175-0.287) | 0.333 | 0.319 (0.243-0.388) | 0.161 | 0.215 |
| fcn_unfrozen | any_year | 312 | 0.986 | 0.336 (0.263-0.405) | 0.364 | 0.376 (0.296-0.451) | 0.241 | 0.288 |
| fcn_unfrozen | none | 322 | 0.987 | 0.333 (0.262-0.395) | 0.362 | 0.376 (0.298-0.445) | 0.242 | 0.289 |
| unet3d | any_year | 312 | 0.986 | 0.309 (0.230-0.384) | 0.355 | 0.346 (0.257-0.429) | 0.211 | 0.238 |
| unet3d | none | 322 | 0.987 | 0.304 (0.232-0.375) | 0.352 | 0.339 (0.254-0.416) | 0.213 | 0.239 |

Old target-rule runs scored 326 (masked) / 337 (unmasked) cells. Under target - 1, 322 of the 362
de-duplicated cells have an output and 40 are listed in no_prithvi_match.csv: 16 with target 2004
(label year 2003, outside the available outputs 2004-2024) and 24 with no output for the cell in
its label year (target 2005: 7, 2009: 6, 2016: 5, 2017: 4, 2014: 2). Agricultural change is never
the argmax: 0 px for every model and mask, under both year rules, so side_agricultural_change.csv
is all zeros.

Still open / provisional: reference selection (seeded dedup, seed 42; no Landsat truth set);
which years the zero-input mask covers (any_year default; label_year and none available); no FPC
(Landsat frame size unknown).

Run commands (from the repo root):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_year_rule /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi
    # earlier target rule, for reproducibility:
    LCI_PRITHVI_YEAR_RULE=target LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=<scratch> /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-11-05: Prithvi Reference Selection Kept (Seeded, Seed 42) With Sensitivity Analysis (Decision)

Decision: keep the reproducible seeded selection (default_rng seed 42) of one
interpretation per double-interpreted Landsat location for collapsed_5class_confusion.py --prithvi,
with the sensitivity analysis documented. The selection is no longer listed as provisional. Still
provisional: which years the zero-input mask covers (any_year default), and no FPC (Landsat frame
size unknown). No calculation changes; the Sentinel-2 path is untouched.

Code (wording only):
- scripts/prithvi_dedup_check.py: new, a copy of the read-only check
  check_landsat/dedup_check/dedup_check.py. Changes: outputs go to
  $LCI_OUT_DIR/reports/prithvi_dedup_check/ (refuses to run without LCI_OUT_DIR; Landsat only, as
  before), the import path points at scripts/, the docstring is updated, and the summary gets one
  closing line naming offset -1 as the confirmed rule. The offsets stay explicit (-1 and 0, label
  year = target + offset, zero-input mask any_year), independent of
  prithvi_loader.PRITHVI_YEAR_RULE, so the new target_minus_1 default needed no adaptation.
- scripts/collapsed_5class_confusion.py --prithvi: in reference.txt, summary.txt,
  summary_by_variant.md, the docstring and the comments, "PROVISIONAL seeded dedup" becomes: "reproducible
  seeded selection (seed 42) of one interpretation per double-interpreted location, kept per
  decision; sensitivity analysis in scripts/prithvi_dedup_check.py: using the other reviewer's map
  for all double-interpreted cells changes the results by at most 0.006. The best model stays the
  same on every metric except Development F1, where fcn_unfrozen and unet3d are nearly tied (0.0006
  apart) and swap places." The summaries' PROVISIONAL list drops "reference selection".

Sensitivity analysis (method): 391 reference rasters, 362 locations; 29 locations have two
interpretations (none has more): bekka+myscon 18, bekka+robert 6, myscon+robert 5. All pairs are on
the same grid. Pick A = the seed-42 selection (the primary result); pick B = the same 362 cells,
except every double-interpreted location uses the other reviewer's map. Both picks are scored with
the --prithvi pipeline (argmax, center lookup, zero-input mask any_year, 4x4 census with Beaver
excluded and agriculture excluded from the primary matrix, metrics with undefined F1 = 0). The
differences B - A are compared against pick A's 95% cell-bootstrap CI width (seed 42, 2000 draws),
at offsets -1 and 0. 8 metrics: OA, kappa, macro-F1, Harvest recall/precision/F1, Development
F1, Insect/Disease F1.

Results:
- Reviewer agreement on the 29 locations (5-class collapse, pixels valid in both maps): 0.993
  overall (bekka+myscon 0.992, bekka+robert 0.991, myscon+robert 0.997); per location median
  0.997, minimum 0.953. Most of the disagreement is in Harvest: bekka 1,673 vs myscon 963 px on
  their 18 shared locations (bekka+robert 685 vs 455; myscon+robert 506 vs 639).
- Largest |B - A| over the 64 entries (4 models x 8 metrics x 2 offsets): 0.0058 (fcn_frozen,
  Harvest precision, offset 0); at the confirmed offset -1 it is 0.0050 (fcn_unfrozen, Harvest F1).
  The largest |B - A| / CI width is 0.04; none of the 64 is above 0.25.
- Pick A at offset -1 matches the committed check_year_rule/ masked results (within 5e-6, CSV
  rounding), so the check describes the current primary results.
- Best model (offset -1, the confirmed year rule): unchanged on every metric except Development
  F1, where fcn_unfrozen (0.0650 -> 0.0630) and unet3d (0.0644 -> 0.0643), 0.0006 apart, swap
  places. Full rankings changed for 1 of 8 metrics at offset -1.
- Under the old target-year rule (offset 0), macro-F1 had a similar near-tie swap: unet3d and
  fcn_unfrozen, 0.0001 apart (best model unet3d 0.3260 under pick A, fcn_unfrozen 0.3265 under pick B);
  Insect/Disease F1 also reordered below first place (fcn_frozen vs unet3d, 0.0001 apart). Offset -1
  is the confirmed rule; offset 0 is reported for reference only.

Verification:
- scripts/prithvi_dedup_check.py into check_dedup/ reproduces check_landsat/dedup_check/:
  multi_interpreted_locations.csv and pick_A_vs_B_metrics.csv are byte-identical;
  dedup_check_summary.md differs only by the added closing line about offset -1.
- --prithvi re-run into check_year_rule2/: all 29 numeric CSVs and PNGs are byte-identical to
  check_year_rule/; only reference.txt, summary.txt and summary_by_variant.md differ (selection
  wording).

Run commands (from the repo root):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_dedup /vol/v1/bekka/venvs/lci/bin/python scripts/prithvi_dedup_check.py
    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_year_rule2 /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-11-06: Prithvi Evaluation Outputs: Confusion Matrix, Class Metrics, Binary Change, Uncertainty

Decision: "Evaluation: Focus on the confusion matrix, class-specific metrics, binary
change detection, and uncertainty estimates." Implemented in collapsed_5class_confusion.py
--prithvi as new output files; the existing census outputs are unchanged apart from the frame-size
wording. The Sentinel-2 path is untouched.

Implementation choices:
- Binary change vs stable: Change = Harvest + Development + Insect/Disease, for both reference and
  prediction. Agricultural-change predictions, Unknown/Fire and Beaver reference pixels are
  excluded, as in the 4x4, so the 2x2 covers exactly the 4x4 pixels. The 2x2 is tallied from the
  pixels per cell (not folded from the 4x4) and checked against the folded 4x4 in every cell.
- One sensitivity row per model and mask with Beaver reference pixels counted as reference Change
  (the Sentinel-2 build_binary_change.py counts Beaver as change). Matrix files and PNGs are made
  for the main result only.
- Class metrics: UA, PA and F1 for Stable, Harvest, Development and Insect/Disease; UA = user's
  accuracy (precision, low UA means commission), PA = producer's accuracy (recall, low PA means
  omission), as in the Sentinel-2 scripts. Undefined F1 = 0, as before. No separate omission or
  commission error columns.
- Uncertainty: every CI in the new files is a cell bootstrap (seed 42, 2000 draws, percentile 95%
  CI) with no FPC (slightly conservative). The census files keep their ratio-estimator OA CIs, so
  their OA CIs differ slightly from the bootstrap OA CIs in the new files; each file names its CI
  method.
- Model differences: paired cell bootstrap (the same resampled cells for both models in every
  draw, 2000 draws, seed 42) of model_a - model_b for kappa, macro-F1, Harvest F1 and Change F1,
  for all 6 model pairs and both masks. Pairing is by cell_id with an assert that the cell sets
  match. The 48 CIs are not adjusted for multiple comparisons.
- Masked runs (zero-input mask any_year) are the main tables; unmasked runs are shown alongside.

Settings (module constants in collapsed_5class_confusion.py):
- LANDSAT_FRAME_N = 21561: the 21,561-cell GEE grid asset
  projects/ee-burnsmin/assets/grid_112_naip_brackets_5_11_26, counted in GEE by the user; the same
  grid as the Sentinel-2 N_FRAME. Provisional, pending how cells were drawn per target year.
- LANDSAT_APPLY_FPC = False: affects only the ratio-estimator CIs (off: N = inf, FPC = 1, so every
  existing CI is numerically unchanged). The bootstrap CIs never carry an FPC: the frame may turn
  out to be per target year, so a single-N scaling would not be correct.
- Wording: "Landsat frame size unknown" is replaced in reference.txt, summary.txt,
  summary_by_variant.md, the ci_note column of metrics_long.csv, the docstring and the comments
  by: "Landsat frame N = 21,561 (same grid as Sentinel-2; provisional, pending how cells were drawn
  per target year); FPC not applied, pending a decision". The new files use the same wording.
- plot_rownorm() gets an optional title= argument (default = the existing title, so the existing
  PNGs are unchanged); the binary PNGs use a Title Case first line.

New output files (reports/collapsed_5class_confusion/ under LCI_OUT_DIR):
- binary_<model>_<masked|unmasked>_counts.csv / _rownorm.csv / .png: binary 2x2 (Stable, Change;
  reference on rows), 8 of each.
- eval_class_metrics.csv: model, mask, class, UA, PA, F1 (each with _ci_lo/_ci_hi),
  ref_support_px, pred_support_px, n_cells, ci_method, ci_note (32 rows).
- eval_binary_metrics.csv: model, mask, beaver (excluded | as_change), n_cells, TN, FP, FN, TP,
  total_px, change_UA/PA/F1, stable_UA/PA/F1, OA, kappa, baseline_OA (each with _ci_lo/_ci_hi),
  ci_method, ci_note (16 rows).
- eval_model_differences.csv: mask, model_a, model_b, metric, est_a, est_b, diff_a_minus_b,
  ci_lo, ci_hi, excludes_0, n_cells, draws, seed, ci_method, ci_note (48 rows).
- evaluation_summary.txt / .md: leads with the four items (confusion matrix, class metrics,
  binary change, CIs), and states for each model difference whether its CI excludes 0.

Verification (all runs into check_eval/):
- Baseline: the unchanged script (HEAD d830e13) run into check_eval/baseline_head/ reproduces all
  32 files in check_year_rule2/ byte-for-byte.
- After the change (check_eval/eval/): 28 of the 32 existing files are byte-identical (sha256),
  including every CSV other than metrics_long.csv and every PNG. The 4 that differ:
  reference.txt and summary.txt (one line each, the frame-size wording), summary_by_variant.md
  (lines 3 and 5, the same wording), and metrics_long.csv (only the ci_note column; all 12 other
  columns are identical, checked as raw text and parsed).
- Totals: for all 8 model/mask runs the 2x2 total equals the 4x4 total (3,470,355 masked,
  4,036,947 unmasked), and the 2x2 equals the 4x4 folded to Stable/Change in every cell.
- Cross-checks: the class UA/PA/F1 and their bootstrap CIs in eval_class_metrics.csv equal the
  precision/recall/F1 and boot_ci_lo/hi in metrics_long.csv exactly (largest difference 0); the
  binary Stable UA/PA/F1 equal the 4x4 Stable values exactly.
- Hand spot-check: cell grid 00173, sample 489, target 2016 (unet3d, masked), rebuilt from the
  raw interpreted codes without the script's collapse functions: [[10732, 162], [141, 63]], equal
  to the script; one pixel checked by hand (reference code 20, Prithvi code 2: true positive). The
  same rule summed over all unet3d masked cells equals the saved 2x2. The Beaver row adds 1,239 to
  FN and 10 to TP, matching side_beaver.csv.
- FPC switch: a throwaway copy with LANDSAT_APPLY_FPC = True (check_eval/fpc_on/) changes only
  ratio_se, ratio_ci_lo and ratio_ci_hi in metrics_long.csv (SEs scaled by about 0.993 =
  sqrt(1 - n/N), within 5-decimal rounding); the bootstrap columns are unchanged and the eval_*.csv
  files differ only in ci_note.
- PNG fit check: all 8 binary PNGs measured after drawing: every cell label lies inside its cell
  and the title sits 32 px above the tick labels; 0 warnings. Two PNGs also inspected visually.

Results (masked, the main run; 312 cells, 3,470,355 px):
- Change F1: fcn_unfrozen 0.348 (0.275-0.417), unet3d 0.324 (0.247-0.398), fcn_frozen 0.284
  (0.224-0.341), fcn_random 0.263 (0.201-0.322).
- fcn_unfrozen and unet3d are not separable: all four difference CIs include 0 (kappa +0.027,
  -0.001 to +0.057; macro-F1 +0.009; Harvest F1 +0.030; Change F1 +0.024). In the unmasked run the
  kappa and Harvest F1 differences between them exclude 0, so this pair's ordering depends on the
  mask.
- fcn_random is worst: it is lower than each of the other three models on all four metrics, and
  all 12 of its difference CIs exclude 0.
- Most error is change called Stable: 72-77% of reference change pixels are predicted Stable
  (Change PA 0.23-0.28). Missed change (FN) outnumbers false change (FP) for every model, by about
  3:1 for fcn_unfrozen and unet3d, but for fcn_frozen the two are nearly equal (35,693 vs 35,604).
- Beaver-as-change sensitivity changes Change F1 by at most 0.0055 (masked).

Run command (from the repo root):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_eval/eval /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-11-06: Prithvi Evaluation Summary: Grid-Offset Line and Undefined-Draws Footnote

Two follow-ups to the evaluation outputs, from a code review. Only evaluation_summary.txt/.md
change; every other output is byte-identical.

What changed (collapsed_5class_confusion.py):
- Grid offset: evaluation_summary.txt/.md now include the grid-offset limitation line (Prithvi
  grid 9.10 m east / 0.07 m north of the reference grid; center lookup, about 70% overlap),
  placed right after "map field". The provenance lines are now selected by label (the text
  before the first ": ") via EVAL_PROVENANCE and _provenance_lines() instead of by position
  (provenance[1:9]); _provenance_lines() raises if a label is missing or duplicated, so adding or
  reordering provenance lines cannot silently drop one. The census "CIs" line stays out (the
  evaluation summary has its own bootstrap CI text). summary.txt, summary_by_variant.md and
  reference.txt are unchanged (they keep provenance[1:10]).
- Undefined draws: a footnote in section 4 explains that draws where a metric is undefined (e.g.
  UA of a rare class with no predictions in the resampled cells) are left out by nanpercentile,
  so such a CI rests on fewer than 2000 draws. Its last sentence is computed at run time: either
  "all 2000 draws were defined for every one of the N CIs", or the number of CIs below 2000 with
  a table (file, model, mask, metric, defined draws).
- bootstrap_cis() and paired_bootstrap_diff() get an optional defined= argument (default None,
  existing behavior unchanged): a dict passed in is filled with the number of defined draws per
  metric; the return value and the random draws are unchanged.
- No new CSV columns: the eval_*.csv files are unchanged.

Probe (unchanged script, wrapper counting NaN draws, check_eval2/probe/): all 2000 draws were
defined for every CI (688 bootstrapped metrics across 44 bootstrap calls), so no current CI
dropped any draws. The evaluation summary reports 312 CIs, all on 2000 draws.

Verification (all runs into check_eval2/):
- check_eval2/eval/ vs check_eval/eval/ (sha256), same 61 files: the 32 census files, the 24
  binary files (8 PNGs, 16 CSVs) and the 3 eval_*.csv are byte-identical; evaluation_summary.txt
  and .md differ only by the two insertions (the grid-offset line and the footnote paragraph).
- Synthetic checks: bootstrap_cis (default metrics() on 5x5 matrices, and metrics_f1_zero) and
  paired_bootstrap_diff give identical results with and without defined=; with a rare class the
  counts fall below 2000 (UA defined in 1729 of 2000 draws); _provenance_lines() returns the lines
  in EVAL_PROVENANCE order and raises on a missing or duplicated label; the footnote fallback
  (fewer than 2000 draws, with its table) renders correctly in a synthetic write_evaluation() run
  (check_eval2/synthetic/).

The change affects only the --prithvi (Landsat) evaluation outputs; the Sentinel-2 path is unchanged (the shared bootstrap function behaves identically by default, confirmed by an equivalence check).

Run command (from the repo root):

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_eval2/eval /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-11-09: Evaluation Summary Footnote Wording Corrected

The footnote in evaluation_summary.txt/.md said F1 is undefined in a bootstrap draw only when the
class is absent from both the resampled reference and the predictions. The code actually makes F1
undefined whenever the class is absent from the resampled reference, whether or not the model
predicts it; when the class is present in the reference, an undefined F1 is set to 0. The sentence
now says this.

Text change only in scripts/collapsed_5class_confusion.py; no calculation or numbers changed.

Check: a run into check_footnote/ was compared with check_confirm/. Every CSV and PNG is
byte-identical, and evaluation_summary.txt and .md differ only in this sentence.

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=check_footnote /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-11-10: New Script: Prithvi Disagreement Panels

New Landsat-only script scripts/prithvi_disagreement_panels.py. For selected cells it draws the
interpreted reference next to the four Prithvi model maps (fcn_unfrozen, unet3d, fcn_frozen,
fcn_random) and an agree/disagree map for fcn_unfrozen, in the same four classes as the evaluation.
It uses the same cells, de-duplication, loader, class collapse and zero-input mask as
collapsed_5class_confusion.py --prithvi.

Cell selection: top 10 cells by fcn_unfrozen disagreement, top 10 by interpreted change (Harvest +
Development + Insect/Disease), or a given list (--cells). Output: one PNG per cell and a summary CSV
per mode.

Masked input: the chips set water, cloud and shadow to 0. A check over the 322 cells found that
about 53% of zero-input pixels are reference Water. Pixels that are zero in all 4 years are almost
all water; pixels that are zero in only some years are mostly cloud or shadow over land. The legend
therefore says "Masked Input (Water, Cloud or Shadow)". Some reference "Urban" (code 0) pixels in
cells 37611, 37060, 45732 and 51391 are masked in every year and are likely water; this belongs to
the open code-0 question.

Checks: agree and valid pixel totals match the masked evaluation confusion matrices exactly for all
four models; an independent read of the raw outputs for cells 43520 and 45592 matched with 0
differing pixels; map orientation, options, refusals and reproducibility were checked; no text
overlaps. The script refuses to run without LCI_OUT_DIR, on a sensor other than Landsat, or with an
output path inside reports/ or the Prithvi data folders.

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/prithvi_disagreement_panels.py --mode both

## 2026-11-11: New Script: Prithvi Per-Class F1 vs Interpreter Agreement

New Landsat-only script scripts/prithvi_class_ci_vs_interpreter.py, the Landsat counterpart of
scripts/model_class_ci_5class.py. For each of the four Prithvi models it draws per-class F1 (with a
95% CI) next to the inter-interpreter agreement for the same class, computed from the Landsat
double-interpreted pairs. The interpreter agreement is a benchmark for reference noise, not a strict
upper bound: each model is scored against one interpretation and can in principle score above it.

Inputs: the Landsat interpreted reference rasters (LCI_RF_DIR); the Prithvi outputs and chips, read
through scripts/prithvi_loader.py; and eval_class_metrics.csv, written by
collapsed_5class_confusion.py --prithvi, given with --eval-csv (required); the script checks its own
numbers against it. Same scheme as the evaluation: Stable, Harvest, Development, Insect/Disease;
Beaver, Unknown/Fire and agricultural change excluded; only pixels with a Prithvi pixel under the
reference pixel center; zero-input mask any_year.

Model side: the 312 scored cells, rebuilt with the evaluation's own functions (seeded selection,
metrics_f1_zero, cell bootstrap, seed 42, 2000 draws). Interpreter side: of the 29 Landsat
double-interpreted pairs, 27 have Prithvi output (the 2 with target year 2004 have label year 2003,
which has no outputs) and 26 are used (cell 28412 is fully zero-input masked). Both reviewers' maps
are collapsed the same way, a pixel counts when both assigned one of the four classes,
F1 = 2TP/(row + col), and the CI comes from a pair bootstrap (seed 42, 2000 draws).

Interpreter agreement (26 pairs):

    Stable          0.996 (0.993 to 0.998)
    Harvest         0.515 (0.257 to 0.713)   15 pairs, 3,312 px
    Development     0.356 (0.040 to 0.579)    9 pairs, 74 px
    Insect/Disease  0.000 (0.000 to 0.000)    7 pairs, 81 px; the two interpreters never agreed

Model F1, all 312 cells / paired 26 cells:

    model         Stable          Harvest         Development     Insect/Disease
    fcn_frozen    0.990 / 0.993   0.372 / 0.228   0.031 / 0.070   0.011 / 0.008
    fcn_random    0.990 / 0.991   0.317 / 0.219   0.016 / 0.016   0.011 / 0.000
    fcn_unfrozen  0.993 / 0.996   0.376 / 0.355   0.065 / 0.114   0.023 / 0.000
    unet3d        0.993 / 0.995   0.346 / 0.198   0.064 / 0.012   0.016 / 0.000

"Gap all" is model F1 on all 312 cells minus interpreter F1 on the 26 pairs. It has no CI, because
the two sides use different cells and different resampling units. "Gap paired" is model F1 on only
the 26 paired cells (same cells and pixels as the interpreters, reference = the seeded-selected
reviewer) minus interpreter F1, with a paired bootstrap CI (the same resampled pairs for both).

For Harvest every paired-gap CI includes 0 (for example fcn_unfrozen -0.160, -0.339 to 0.092), so
on 26 pairs the models cannot be shown to fall below the interpreters. For Development the paired
gap excludes 0 for fcn_frozen, fcn_random and fcn_unfrozen (for example fcn_unfrozen -0.242, -0.403
to -0.030); for unet3d the upper bound is 0.000. Three models score clearly lower on Harvest on the
paired cells than on all cells (0.20 to 0.23 vs 0.32 to 0.37); fcn_unfrozen barely changes (0.355
vs 0.376).

Outputs (in $LCI_OUT_DIR/reports/prithvi_vs_interpreter/): prithvi_vs_interpreter_class_f1.csv
(one row per series, model, scope and class), prithvi_vs_interpreter_gap.csv (interpreter, model
all and paired, both gaps), pairs_used.csv (all 29 pairs and why each is used or not), one forest
plot per model (forest_prithvi_<model>.png), a combined forest_prithvi_all_models.png, and note.md.

Checks: all 16 any_year rows of eval_class_metrics.csv are reproduced exactly (UA, PA, F1 and CIs
to 5 decimals, supports and n_cells); the script stops before writing anything if they do not
match. The figure fit-check (every text against every other text, marker, interval and threshold
line) reports 0 WARN, and all five figures were read. The script refuses to run without
--eval-csv, without LCI_OUT_DIR, or on a sensor other than Landsat (all three tested by running
it); the output-folder check (refusing paths inside reports/, /vol/v1/HLS_Prithvi,
/home/server/hpc/emapr or the Prithvi root, including the path LCI_OUT_DIR=. resolves to) was
tested by calling check_out_path() directly.

Run the evaluation into reports_landsat first, then this script:

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi
    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/prithvi_class_ci_vs_interpreter.py --eval-csv reports_landsat/reports/collapsed_5class_confusion/eval_class_metrics.csv

## 2026-11-11: Sentinel-2-Only Scripts (Do Not Use for Landsat or Prithvi)

These are Sentinel-2 scripts. Run with no LCI_* settings, they work as designed on Sentinel-2 and
write the committed results in reports/. They have not been updated for Landsat or Prithvi. They
read the reference rasters through sensor_config, so they follow LCI_SENSOR and LCI_RF_DIR, but
they write to hard-coded paths under reports/ and ignore LCI_OUT_DIR. Run with the Landsat
settings, they would overwrite the committed Sentinel-2 results in reports/ with Landsat results,
even if LCI_OUT_DIR is set. So do not use them for Landsat or Prithvi. Where a Landsat/Prithvi
version is needed, it is written as a new script (for example,
prithvi_class_ci_vs_interpreter.py replaces model_class_ci_5class.py for Prithvi).
This list (20 scripts) replaces the five named in the 2026-10-21 entry.

    build_binary_change.py                 reports/binary_change_no_change
    build_changecap_sensitivity.py         reports/sensitivity_changecap
    build_changecap_sensitivity_5class.py  reports/sensitivity_changecap_5class
    build_spectral_confusion.py            reports/spectral_composite_classified_maps
    build_transfer_confusion_5class.py     reports/transfer_confusion_adjudicated_5class
    changecap_disagreement_panels.py       reports/sensitivity_changecap_5class/...
    changecap_reference_comparison.py      reports/sensitivity_changecap_5class
    dedup_sensitivity.py                   reports/model_comparison
    interpreter_class_ci.py                reports/interpreter_agreement
    model_class_ci_5class.py               reports/model_vs_interpreter_5class
    per_cell_change_f1.py                  reports/per_cell_change_f1
    per_cell_f1_5class.py                  reports/per_cell_f1_5class
    sampling_experiment_ABCD.py            reports/Case_ABCD_sampling,
                                           reports/Case_ABCD_sampling_5class
    spatial_structure.py                   reports/spatial_structure
    spectral_collapsed_5class.py           reports/spectral_composite_classified_maps/
                                           collapsed_5class
    spectral_disagreement_panels.py        reports/spectral_composite_classified_maps/
                                           comparison/...
    window_sampling_approachA.py           reports/window_sampling_by_approach/
                                           Case_A_window_sampling
    window_sampling_approachB.py           reports/window_sampling_by_approach/
                                           Case_B_window_sampling
    window_sampling_approachC.py           reports/window_sampling_by_approach/
                                           Case_C_window_sampling
    window_sampling_approachD.py           reports/window_sampling_by_approach/
                                           Case_D_window_sampling

adjudication_effect.py (uses out_path, so not in the list above): the metric label
"dilution_180cell", and the "180-cell" comments and console text, now cover 199 locations
(9.06% -> 8.19%). Fix the label before any Sentinel-2 regeneration.

## 2026-11-12: New Script: Prithvi Per-Cell F1 per Change Class

New Landsat-only script scripts/prithvi_per_cell_change_f1.py, the Landsat counterpart of
scripts/per_cell_change_f1.py (Sentinel-2 only). For each of the four Prithvi models, each scored
grid cell and each change class (Harvest, Development, Insect/Disease), it builds the cell's 4x4
confusion matrix against the interpreted Landsat reference and computes that class's F1 in the cell.
It then shows the distribution of per-cell F1 across cells, per model and class. Stable is kept in
the matrix but not analyzed.

Inputs: the Landsat interpreted reference rasters (LCI_RF_DIR); the Prithvi outputs and chips, read
through scripts/prithvi_loader.py; and the collapsed_5class_confusion.py --prithvi outputs, given
with --eval-csv (required): eval_class_metrics.csv, and from the same folder the masked confusion
count CSVs and scored_cells.csv. Same scheme and cells as the evaluation: Stable, Harvest,
Development, Insect/Disease; Beaver, Unknown/Fire and agricultural change excluded; only pixels with
a Prithvi pixel under the reference pixel center; zero-input mask any_year; the 312 scored cells
with seeded reviewer selection (seed 42). This differs from the Sentinel-2 script, which used the
adjudicated truth list (--truth): no Landsat truth set exists, so the evaluation's seeded selection
is used, as decided on 2026-11-05. The per-cell matrices come from the evaluation's own functions,
through prithvi_class_ci_vs_interpreter.model_cells(). All four models are scored on the same cells,
so there is no separate common cell set as in the Sentinel-2 script.

Include rule: by default a cell counts for a class if the class is in the reference or the
prediction (--include ref_or_pred), so a cell where only the model predicts the class scores 0;
--include ref_only counts only cells with the class in the reference. The figures use the default
rule; the summary CSV and note.md report both. Per-cell F1 = 2TP / (reference px + predicted px) of
the class in the cell, 0 when there is no true positive. This equals the evaluation's
metrics_f1_zero on every cell where the class is in the reference, but metrics_f1_zero leaves a
prediction-only cell undefined, which would silently drop the commission cells the default rule is
meant to include. No minimum pixel count: cells with fewer than 5 px of the class in reference +
prediction are kept and counted; no cell scores exactly 1.

Results (default rule, N = included cells):

    model         Harvest              Development          Insect/Disease
                  N    mean   pooled   N    mean   pooled   N    mean   pooled
    fcn_frozen    198  0.198  0.372    177  0.019  0.031    257  0.003  0.011
    fcn_random    201  0.166  0.317    268  0.012  0.016     94  0.003  0.011
    fcn_unfrozen  192  0.208  0.376    138  0.034  0.065     69  0.004  0.023
    unet3d        209  0.171  0.346    121  0.035  0.064     96  0.003  0.016

The median per-cell F1 is 0 in every (model, class) tile, because most included cells score 0. The
per-cell mean is about half the pooled F1 of the evaluation for Harvest (0.17 to 0.21 vs 0.32 to
0.38) and also below it for the other two classes. Many included cells are prediction-only
(commission): fcn_frozen Insect/Disease 210 of 257 (82%), fcn_random Development 188 of 268 (70%),
fcn_frozen Development 97 of 177 (55%), unet3d Insect/Disease 49 of 96 (51%). Those distributions
mostly measure false alarms. Under the reference-only rule N is 161 (Harvest), 80 (Development)
and 47 (Insect/Disease) for every model; the means are 0.208 to 0.248 for Harvest, 0.041 to 0.058
for Development and 0.005 to 0.014 for Insect/Disease, and the medians stay 0 except fcn_frozen
Harvest (0.033) and fcn_unfrozen Harvest (0.009).

Outputs (in $LCI_OUT_DIR/reports/prithvi_per_cell_change_f1/): prithvi_per_cell_change_f1.csv (one
row per model, change class and cell with the class in reference or prediction),
prithvi_change_f1_summary.csv (per include rule, class and model: N, composition, small cells,
mean, median, quartiles, F1 = 0 / 1 counts, pooled F1), prithvi_change_f1_violins.png,
prithvi_change_f1_heatmap.png (mean per-cell F1, with median and n in each tile), and note.md.

Checks, all before anything is written (the script stops on any difference): the per-cell matrices
summed over the 312 cells equal the masked confusion count CSVs entry by entry for all four models;
the reference and predicted supports and n_cells equal all 16 any_year rows of
eval_class_metrics.csv; 2TP/(ref+pred) equals metrics_f1_zero on all 1,152 (model, cell, class)
cases with the class in the reference; all 312 cells are listed in scored_cells.csv. The figure
fit-check (every text against every other text, the canvas edge and every plot area; heat tile text
inside its tile) reports 0 WARN, and both figures were read. The script refuses to run without
--eval-csv, without LCI_OUT_DIR, or on a sensor other than Landsat (all three tested by running
it); the output-folder check (check_out_path, reused from prithvi_class_ci_vs_interpreter.py) was
tested by calling it directly and by running with LCI_OUT_DIR=., which resolves into reports/.

Run the evaluation into reports_landsat first, then this script:

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi
    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/prithvi_per_cell_change_f1.py --eval-csv reports_landsat/reports/collapsed_5class_confusion/eval_class_metrics.csv

## 2026-11-12: New Script: Prithvi Per-Cell Macro-F1 (4 Classes)

New Landsat-only script scripts/prithvi_per_cell_f1_4class.py, the Landsat counterpart of
scripts/per_cell_f1_5class.py (Sentinel-2 only). For each of the four Prithvi models and each scored
grid cell, it builds the cell's 4x4 confusion matrix against the interpreted Landsat reference and
computes the cell's macro-F1: the unweighted mean of the per-class F1 over the classes included in
the cell. Four classes (Stable, Harvest, Development, Insect/Disease), since Beaver is excluded for
Prithvi.

Inputs and method: the per-cell matrices come from prithvi_class_ci_vs_interpreter.model_cells()
and the per-class F1 (2TP / (reference px + predicted px), 0 when there is no true positive) from
prithvi_per_cell_change_f1.cell_f1(). Same cells, scheme and seeded reviewer selection (seed 42) as
the evaluation, whereas the Sentinel-2 script used the adjudicated truth list (--truth): label year
= reference target year - 1; Beaver and Unknown/Fire excluded; only pixels with a Prithvi pixel
under the reference pixel center; zero-input mask any_year; the 312 scored cells. Agricultural
change is excluded from the matrix as in the evaluation; no model predicts it (0 px). Inputs are
the Landsat interpreted reference rasters (LCI_RF_DIR), the Prithvi outputs and chips, and the
collapsed_5class_confusion.py --prithvi outputs, given with --eval-csv (required). Include rule: a
class counts in a cell's macro-F1 if it is in the reference or the prediction (default, used for
the figures), or only if it is in the reference (reported in the summary CSV and note.md). All four
models share the same 312 cells, so there is no common cell set as in the Sentinel-2 script.

Results: Stable scores about 1 and the change classes about 0 in most cells, so a cell's macro-F1
is close to 1/n, where n is the number of classes included. Under the default rule the median per
model is 1.000 with 1 class, 0.499 to 0.500 with 2, 0.332 to 0.333 with 3 and 0.249 to 0.250 with
4. The per-cell macro-F1 therefore mostly counts the classes in a cell, and under the default rule a
model that predicts less change includes fewer classes and scores higher:

    model         Stable-only cells   mean per-cell macro-F1   pooled macro-F1 (evaluation)
    fcn_frozen    11                  0.405                    0.351
    fcn_random    20                  0.440                    0.334
    fcn_unfrozen  54                  0.571                    0.364
    unet3d        55                  0.555                    0.355

Under the reference-only rule every model has the same cell composition (99 / 144 / 63 / 6 cells
with 1 / 2 / 3 / 4 reference classes) and the means are 0.667 to 0.680, so the models are nearly
equal per cell. The reference-only rows are the fairer model comparison.

Outputs (in $LCI_OUT_DIR/reports/prithvi_per_cell_f1_4class/): prithvi_per_cell_f1_4class.csv (one
row per model and cell: macro-F1, classes included and Stable-only flag under both rules, number of
reference classes, per-class F1), prithvi_per_cell_f1_summary.csv (per include rule, model and
subset, all cells or excluding Stable-only cells: counts, cells by number of included classes,
mean, median, quartiles, min, max, pooled macro-F1), prithvi_f1_violin.png (per-cell macro-F1 by
model, Stable-only cells as hollow points, 1/n guide lines), prithvi_f1_by_n_classes.png
(reference classes per cell; macro-F1 by classes included, per model), and note.md.

Checks, all before anything is written (the script stops on any difference): the per-cell matrices
summed over the 312 cells equal the masked confusion count CSVs entry by entry for all four models;
the reference and predicted supports and n_cells equal all 16 any_year rows of
eval_class_metrics.csv; all 312 cells are listed in scored_cells.csv; the pooled macro-F1
(metrics_f1_zero on the pooled matrix) equals the any_year macro_F1 in metrics_long.csv to 5
decimals for all four models; the per-cell macro-F1 under the reference-only rule equals
metrics_f1_zero macro-F1 on all 1,248 (model, cell) cases. The figure fit-check reports 0 WARN,
and both figures were read. The script refuses to run without --eval-csv, without LCI_OUT_DIR, or
on a sensor other than Landsat (all three tested by running it); the output-folder check
(check_out_path, reused from prithvi_class_ci_vs_interpreter.py) was tested by calling it directly
and by running with LCI_OUT_DIR=., which resolves into reports/.

Run the evaluation into reports_landsat first, then this script:

    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi
    LCI_SENSOR=Landsat LCI_RF_DIR=/vol/v1/HLS_Prithvi/HLS_prithvi_outputs LCI_OUT_DIR=reports_landsat /vol/v1/bekka/venvs/lci/bin/python scripts/prithvi_per_cell_f1_4class.py --eval-csv reports_landsat/reports/collapsed_5class_confusion/eval_class_metrics.csv

## 2026-11-16: Reproducibility and Sensitivity Checks

Read-only checks of the Landsat interpreter and Prithvi results. No script, setting or result changed.

Sensitivity checks (2026-11-06, check_sens/sens_checks.py; outputs in check_sens/). Both checks use
the evaluation's own functions from collapsed_5class_confusion.py --prithvi; unchanged, they reproduce
all 176 compared values of eval_class_metrics.csv and eval_binary_metrics.csv exactly. Each check
compares kappa, macro-F1, Harvest UA/PA/F1 and Change UA/PA/F1 per model and mask with the
unweighted result.
- Reference code 0 (check2_drop_code0_cells.csv): the 3 scored cells where code 0 marks missing
  imagery (37611, 51372, 52163) are dropped. Largest change 0.00084 (fcn_frozen Change UA, unmasked;
  0.00067 masked), at most 0.008 of the CI width; no ranking changes.
- Year weighting (check1_year_weighted.csv, check1_cells_per_year.csv): each cell is weighted by
  N_year / n_year, with N_year = NAIP-covered cells of its target year in
  grid_112_naip_brackets_5_11_26 and n_year = scored cells of that year (2004 has none). Largest
  change in kappa, macro-F1, Harvest F1 and Change F1: 0.0076 (fcn_random Change F1, masked); their
  model rankings are unchanged under both masks. UA moves more: up to 0.020 masked and 0.040
  unmasked (unet3d Harvest UA, 0.19 of its CI width), and two UA rankings change (masked Change UA:
  fcn_frozen and fcn_random swap third and fourth; unmasked Harvest UA: unet3d moves from third to
  first).
Neither check changes a conclusion in this log; those rest on kappa, macro-F1, Harvest F1 and
Change F1.

Recap run (2026-11-11, check_recap_landsat/): 19 Landsat runs, the 15 interpreter commands and the
4 Prithvi scripts (collapsed_5class_confusion.py --prithvi, prithvi_year_offset.py,
prithvi_dedup_check.py, prithvi_disagreement_panels.py --mode both), all exit 0 with no errors.
Data checks (data_checks/):
- (A) Codes: the 391 Landsat reference rasters contain only codes 0, 1, 2, 3, 4, 5, 10, 13, 20,
  30, 40, 50 and 62; none is outside 0..62 (codes_Landsat.csv).
- (B) Samples: 362 grid + sample + target keys and 362 grid + target keys, so no grid cell and
  target year appears under more than one sample number (grid_target_multi_sample_Landsat.csv is
  empty), and no Prithvi output (cell + label year) is shared by two locations.

Code review (2026-11-11), two points with no effect on the results:
- collapse_reference() maps any code outside 0..62 to class index 0, so such a pixel would count as
  Stable. Data check A found no such code.
- deduped_cells() groups rasters by grid, sample and target (location_key), so one grid cell and
  target year under two sample numbers would be kept twice. Data check B found none.

Reruns (2026-11-16):
- The 7 Prithvi scripts at commit 5c7d8bf (collapsed_5class_confusion.py --prithvi,
  prithvi_year_offset.py, prithvi_dedup_check.py, prithvi_disagreement_panels.py --mode both,
  prithvi_class_ci_vs_interpreter.py, prithvi_per_cell_change_f1.py, prithvi_per_cell_f1_4class.py)
  into check_fullrun2/: all exit 0, no WARN, and the eval-csv checks of the last three pass. All 108
  files are byte-identical to check_fullrun/. Every Prithvi number in this log for the current year
  rule (target - 1, mask any_year) that the outputs contain reproduces, except two rounding ranges,
  fixed in efcbad3: the Harvest F1 rise from offset 0 to -1 (unet3d +0.108; now 0.08-0.11) and
  Change PA (unet3d 0.2346; now 0.23-0.28).
- The 11 interpreter scripts (15 commands, in the recap order and with its options) into
  check_interp_landsat/: all exit 0, no WARN. All 91 files are byte-identical to
  check_recap_landsat/. The checked numbers reproduce: 29 pairs; 0.09 ha per pixel; 45 change-change
  conflict px (4.0 ha); 29,301 patches (21,341 disagreement); 19,028 disagreement patches under
  5 px (89.2%); the significant over-assignments robert Insect/Disease +5.81, myscon Unknown +4.17
  and robert Development +1.66; Harvest A->B delta_net_3 +0.014.

## 2026-12-08: New Prithvi Maps (Year Rule target), Clean Landsat References, Checks

New maps (2026-12-03): chips in folder Y now cover Y-2..Y+1, so the year rule is target (label year =
reference target year; offset 0 best for all four models, check_fullrun_newmaps_target, 2026-12-04).
target_minus_1 is kept for runs on the maps before 2026-12-03 (LCI_PRITHVI_YEAR_RULE).

Clean references (2026-12-07, /vol/v1/HLS_Prithvi/HLS_prithvi_outputs_clean, now the Landsat default
in sensor_config.py; LCI_RF_DIR still overrides it): the 391 originals resampled with nearest neighbor
onto the Prithvi grid_112 cell (112 x 112 px); because the offset is under half a pixel, nearest
neighbor keeps every original pixel value, which amounts to shifting each label 9.10 m east and
0.07 m north and dropping the 1-2 margin rows/columns (the all-0 padding). Checked 2026-12-08: 391/391
equal the original minus the discarded rows/columns. The pre-2026-12-07 originals stay in
HLS_prithvi_outputs.
- Prithvi scores identical (check_fullrun_clean vs check_fullrun_newdefault): every score CSV
  byte-identical, 327 scored cells; reference_px 4,302,701 -> 4,227,328 and no_prithvi_px
  75,373 -> 0 (the removed margins); the panel PNGs differ only by the cropped frame.
- Dedup check: largest pick A vs pick B change 0.005 (fcn_unfrozen Harvest F1), no ranking change.
- Grid offset: the files now coincide with the Prithvi grid; the labels were drawn on the original
  grid, so the ~70% ground overlap remains as a documented limitation.

Interpreter agreement (29 pairs, check_interp_clean): the padding had inflated agreement. Mean
per-pair kappa 0.7005 -> 0.6715, mean over the 28 defined pairs (28412: both reviewers all Water,
kappa undefined and skipped by pandas; with the padding it scored 1.0); mean agreement
0.8301 -> 0.8286; pooled kappa 0.7564 -> 0.7524; Urban F1 0.657 -> 0.570 (support 36,799 -> 29,029 px).
In spatial_tolerance, the two Urban window-5 net-delta CIs now include 0 (A->B -0.138 to 0.031,
B->A -0.158 to 0.0003; both were below 0 with the padding); no other verdict changed.

Code 0 inside cells (check_code0, 2026-12-08): no margin padding left. 6 rasters still have all-0
rows/columns: mostly dense-urban cells (08483, 41922, 51391), except 37611, which was confirmed
against imagery as water with the imagery removed (code 0 = no data there), and 51372 (cols 0,
11-26) and 52163 (cols 109-111), whose straight-edged class-0 blocks are still unresolved. None of
the 6 is double-interpreted. Edge lines are no sharper than their inner neighbours, and in the 29
pairs class 0 is not concentrated at the edges (7.2% within 2 px vs 7.0% of area).

Sensitivity checks rerun (check_sens_clean, copy of check_sens/sens_checks.py with the baseline path
changed): 176/176 values reproduce check_fullrun_clean. Year weighting: largest change Harvest UA
(0.021 masked, 0.038 unmasked, at most 0.19 of the CI width); the masked Change UA swap is gone, and
the unmasked Harvest UA move of unet3d from third to first remains. Dropping 37611, 51372 and 52163:
at most 0.0006, no ranking change. No conclusion changes.

Script wording updated to match (sensor_config.py default; year rule, reference-selection and
grid-offset text in collapsed_5class_confusion.py, prithvi_loader.py and the Prithvi note writers).
Verified by check_fullrun_final (no LCI_RF_DIR set) against check_fullrun_clean.

Landsat run commands (reference folder now from the default):

    LCI_SENSOR=Landsat LCI_OUT_DIR=check_fullrun_final /vol/v1/bekka/venvs/lci/bin/python scripts/collapsed_5class_confusion.py --prithvi

## 2026-12-08: Peter's Maps Added (405 References, 42 Pairs); Stale Text and a Label Swap Fixed

New maps: 14 Landsat references by Peter in the clean folder (HLS_prithvi_outputs_clean, now 405:
bekka 343, myscon 33, peter 14, robert 15). All 14 are on the grid_112 cell (112 x 112, 30 m,
EPSG:5070), and the 391 earlier maps are unchanged pixel for pixel (check_finalPrithvirun_inventory). 13 of
the 14 are second interpretations of existing locations, so locations go 362 -> 363 and
double-interpreted pairs 29 -> 42 (bekka+peter 7, myscon+peter 3, peter+robert 3).

Prithvi (check_finalPrithvirun_beforefix_results vs check_fullrun_final, all 7 scripts exit 0, no WARN): scored cells
unchanged (337; 327 with the zero-input mask), because Peter's one new location (38731, target 2011)
has no Prithvi output for its label year and the seed-42 picks at the new pairs only swap reviewer
maps. Pixels 3,650,008 -> 3,650,353 (masked). Kappa, macro-F1, Harvest F1 and Change F1 fall by at
most 0.0064 (masked fcn_frozen Harvest F1 0.366 -> 0.360); one of 48 model-difference verdicts
changes (masked kappa fcn_unfrozen - unet3d, 0.026, CI now 0.0007 to 0.054). Offset 0 stays best for
all four models. Dedup check: largest pick A vs pick B change 0.014 (unet3d Harvest P; Harvest F1
0.009, kappa 0.007), no ranking change (0 of 16). prithvi_vs_interpreter uses 36 of the 42 pairs (5
new ones have no Prithvi output in the label year, 28412 none after the mask); interpreter Harvest
F1 0.515 -> 0.636, and the paired model - interpreter Harvest gap now excludes 0 for all four models.

Interpreters (check_finalPrithvirun_beforefix_interp vs check_interp_clean, 15 commands exit 0, no WARN): mean per-pair
kappa 0.6715 -> 0.6311, pooled kappa 0.7524 -> 0.7188, pooled agreement 0.8286 -> 0.8113, Urban F1
0.570 -> 0.513. New significant over-assignments: robert Wetland +1.83, peter Agriculture +1.40;
robert Insect/Disease +5.81 -> +7.08. Heatmap letters shift (C peter, D robert).

Checks rerun with Peter's maps:
- Code 0 (check_finalPrithvirun_code0): the all-0 row/column and edge-block groups are unchanged (the same 6
  and 42 rasters, all earlier maps); none of Peter's maps has an all-0 row/column, edge strip or
  rectangular edge block. Cell 32811 (Urban 1,079 px, 8.6%) has rounded corner blobs mapped as
  Urban where Bekka mapped Forest/Wetland/Water (one bottom blob matches Bekka's Urban); judged an
  interpretation difference, not missing imagery. 32811 is not scored (no Prithvi output for 2005).
- Sensitivity (check_finalPrithvirun_sens, copy of check_sens_clean/sens_checks.py with the baseline at
  check_finalPrithvirun_beforefix_results): 176/176 values reproduce. Year weighting: largest change on kappa, macro-F1,
  Harvest F1 and Change F1 0.0062 (fcn_random Change F1, masked; 0.053 of the CI width), no ranking
  change on these; Harvest UA up to 0.039 (unet3d unmasked, 0.19 of the CI width), and two Harvest UA
  rankings change (unmasked unet3d third -> first, as before; masked fcn_frozen and fcn_unfrozen,
  0.0001 apart, swap second and third). Dropping 37611, 51372 and 52163: at most 0.0006, no ranking
  change.

Script fixes (text and labels only; no score changes):
- collapsed_5class_confusion.py: the reference-selection note no longer quotes a number ("at most
  0.005 ...", stale) or a ranking claim and points to prithvi_dedup_check/dedup_check_summary.md;
  the grid-offset line now reads "checked on all references with a Prithvi output: 374 of 405 maps,
  2026-12-08" (was "all 366 references").
- compare_interpreters.py: the pooled matrix was built in legend order (Other 13 before Unknown 10)
  but labelled in sorted order, so the Other and Unknown values were swapped in
  global_confusion_matrix.csv/.png and global_metrics.txt (Landsat, 42 pairs: Other F1 is 0.017 on
  1,317 px and Unknown 0.577 on 163 px; they were printed the other way round). Codes are now sorted
  before the matrices are built; pooled agreement, kappa, macro-F1 and all other classes are
  unchanged.
- interpreter_change_change_conflicts.py: the fixed remark "a few thousand pixels" (printed for any
  total under 5,000; Landsat has 60 px) is removed.
- reviewer_directional_asymmetry.py: comment corrected; the letters are assigned alphabetically to
  the reviewers that have pairs, so they need not match figure 3.5's key.

Final run with the fixed scripts (check_finalPrithvirun_results, check_finalPrithvirun_interp):
22 commands exit 0, no WARN; vs check_finalPrithvirun_beforefix_results / check_finalPrithvirun_beforefix_interp only the expected files differ (5 Prithvi text files: reference-selection and alignment lines; global_confusion_matrix.csv/.png and global_metrics.txt: Other/Unknown values on their right labels, all else identical; change_change_conflicts/summary.txt: remark removed); no score changes.

Landsat run commands (no LCI_RF_DIR; interpreter commands in this order):

    unset LCI_RF_DIR
    export PYTHONDONTWRITEBYTECODE=1 LCI_SENSOR=Landsat
    PY=/vol/v1/bekka/venvs/lci/bin/python
    E=check_finalPrithvirun_results/reports/collapsed_5class_confusion/eval_class_metrics.csv
    export LCI_OUT_DIR=check_finalPrithvirun_results
    $PY scripts/collapsed_5class_confusion.py --prithvi
    $PY scripts/prithvi_year_offset.py
    $PY scripts/prithvi_dedup_check.py
    $PY scripts/prithvi_disagreement_panels.py --mode both
    $PY scripts/prithvi_class_ci_vs_interpreter.py --eval-csv $E
    $PY scripts/prithvi_per_cell_change_f1.py --eval-csv $E
    $PY scripts/prithvi_per_cell_f1_4class.py --eval-csv $E
    export LCI_OUT_DIR=check_finalPrithvirun_interp
    $PY scripts/inspect_and_plot.py --stats-all
    $PY scripts/inspect_and_plot.py --montage 9
    $PY scripts/compare_interpreters.py
    $PY scripts/interpreter_change_stable_conflicts.py
    $PY scripts/plot_change_stable_examples.py
    $PY scripts/interpreter_change_change_conflicts.py
    $PY scripts/disagreement_geometry.py
    $PY scripts/disagreement_geometry_bysize.py
    $PY scripts/reviewer_directional_asymmetry.py
    $PY scripts/spatial_tolerance.py
    $PY scripts/change_class_examples.py --class harvest
    $PY scripts/change_class_examples.py --class development
    $PY scripts/change_class_examples.py --class insect_disease
    $PY scripts/change_class_examples.py --class beaver
    $PY scripts/beaver_example_figure.py

- 2026-12-09: prithvi_class_ci_vs_interpreter.py wording: the interpreter agreement is called a
  benchmark, not a ceiling (two figure titles, the note.md heading and the docstring). Tested into
  check_finalPrithvirun_benchmark/: all CSVs identical to check_finalPrithvirun_results; only the
  titles and the heading changed.
- 2026-12-09: the 5 PNGs and note.md in check_finalPrithvirun_results/reports/prithvi_vs_interpreter/
  replaced with the benchmark versions (CSVs identical, so only the titles and the heading differ);
  check_finalPrithvirun_benchmark/ then deleted.
- 2026-12-09: fresh rerun of the 7 Prithvi scripts (check_finalPrithvirun_rerun/, since deleted):
  every file in check_finalPrithvirun_results/reports/ reproduced exactly
  (run before the benchmark wording change).
- 2026-12-09: PrithviFinalResultsReport.docx, its Sources file and Project Overview v5 written from
  check_finalPrithvirun_results, check_finalPrithvirun_interp and check_finalPrithvirun_sens; every
  number checked against them. The Islay and laptop copies have identical fingerprints.
- 2026-12-09 cleanup: deleted check_finalPrithvirun_rerun, check_finalPrithvirun_benchmark,
  check_fullrun_newdefault, check_fullrun_newmaps_target and check_fullrun_clean; 19 check_* folders
  remain. check_finalPrithvirun_beforefix_results, check_finalPrithvirun_beforefix_interp and
  check_finalPrithvirun_fixes are kept until check_finalPrithvirun_sens/sens_checks.py is repointed:
  its line 32 still names check_fullrun_peter, the folder's name before it was renamed to
  check_finalPrithvirun_beforefix_results (the files inside the renamed folders were not edited).

## 2026-12-10: Code Review Fixes (Text, Checks, Fire Reporting)

- Correction to the 2026-12-08 "Peter's Maps Added" entry: the seed-42 picks did not change only
  at the new pairs. 15 locations changed pick, 7 of them pairs that existed before and got no new
  map: the seeded draws are taken in sorted location order from one random stream, so a new pair
  earlier in that order shifts the later draws.
- Correction to the 2026-12-08 "Peter's Maps Added" entry ("Offset 0 stays best for all four
  models"): in check_finalPrithvirun_results, offset 0 gives the highest Harvest F1 and kappa for
  all four models (also Harvest recall and precision), but not the highest value on every metric:
  unet3d Development F1 is higher at offset +1 (0.060 vs 0.058). The year-rule text in the
  collapsed_5class_confusion reports now says so.
- Text fixes, no number changes: folder names of deleted runs replaced with citations of this log
  (collapsed_5class_confusion, prithvi_loader, prithvi_disagreement_panels); LCI_SENSOR=Landsat in
  sensor_config and the collapsed_5class_confusion help; the zero-input mask text follows the
  mask rule; matrix-size docstrings; "highest kappa, macro-F1 and Harvest F1" instead of "the
  best model"; spatial_tolerance no longer says 69 pairs; the mean per-pair kappa line in
  global_metrics.txt says 41 of 42 pairs (undefined for 28412).
- Fire (40) is excluded from the change/stable and change/change conflict totals (still 3,514
  and 60 px) and reported on its own line, like Unknown: 185 px Fire-vs-stable (16.6 ha), 130 px
  Fire-vs-change (11.7 ha), all in one pair.
- prithvi_class_ci_vs_interpreter and prithvi_per_cell_change_f1 now stop if the data no longer
  support the fixed caption and note text (Insect/Disease never agreed, Harvest the only class with
  usable support, few Development pixels; no cell scores 1, every small cell scores 0).
- beaver_example_figure reports that the skipped cell (grid 10333 sample 41) has no beaver patch.
- Check scripts: sens_checks.py baseline repointed to check_finalPrithvirun_results (176 of 176
  values reproduced) and the 2004 note removed; code0_scan.py kappa check reads
  check_finalPrithvirun_interp (42 pairs, 41 defined, mean 0.6311, 0.6161 with the undefined
  pair as 0, median 0.6486); verify_earlier.py compares against check_fullrun_final; old folder
  names removed from docstrings.
- Rerun into check_fix_results, check_fix_interp, check_fix_sens, check_fix_code0 and
  check_fix_inventory: all 28 commands exit 0, no WARN; every PNG and results CSV byte-identical
  to the check_finalPrithvirun_* folders; only the text files above, kappa_mean_check.csv and the
  2004 note in check1_cells_per_year.csv differ.
- The changed text files were copied into the check_finalPrithvirun_* folders, so they match the
  committed scripts: in check_finalPrithvirun_results, reports/collapsed_5class_confusion/
  reference.txt, evaluation_summary.md, evaluation_summary.txt, summary.txt and
  summary_by_variant.md, and reports/prithvi_per_cell_change_f1/note.md; in
  check_finalPrithvirun_interp, summary.txt and COLUMNS.md in both
  reports/interpreter_agreement/change_stable_conflicts/ and change_change_conflicts/, and
  outputs/interpreter_agreement/global_metrics.txt; in check_finalPrithvirun_sens,
  check1_cells_per_year.csv and run.log; in check_finalPrithvirun_code0, kappa_mean_check.csv.
  The earlier versions are kept in check_fix_results/replaced_originals/. All other PNGs, CSVs and
  logs there are unchanged.
- With the sens_checks.py baseline repointed, no script reads
  check_finalPrithvirun_beforefix_results, check_finalPrithvirun_beforefix_interp or
  check_finalPrithvirun_fixes any more
  (check_finalPrithvirun_beforefix_results/main_metrics_before_after.csv holds the before/after
  comparison of Peter's maps).
