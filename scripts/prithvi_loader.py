"""Shared loader for the Prithvi change-detection outputs (Landsat, 30 m), for comparison with the
interpreted Landsat reference rasters.

Source (read-only): PRITHVI_ROOT/outputs/<label_year>/<model>/<cell_id>.tif, one per grid_112 cell,
label year and model. Only the per-year folders are read; the four extra model folders that used to
sit directly under outputs/ were removed with the 2026-12-03 maps. Each output is 112 x 112 px at
30 m, EPSG:5070, 5 float32 softmax bands (agriculture, development, harvest, insect_disease_defo,
background) with no argmax applied and no nodata marker. The model input chips are
PRITHVI_ROOT/chips/<label_year>/<cell_id>.tif (224 x 224 px, the output cell plus 56 px of context,
4 years x 6 bands).

read_probs() refuses any file that is not exactly that 5-band probability stack, so the bands can
never be read as class codes. collapsed_argmax() takes the argmax and maps it to the collapsed codes
of collapsed_5class_confusion.py (1 Stable, 2 Harvest, 3 Development, 4 Insect/Disease); agriculture
gets its own code AGRICULTURE (6): agricultural change (no reference counterpart); excluded from the
primary matrix and reported separately, per decision. Beaver (5) is never produced. align_to_reference() then puts the codes on a reference raster's own grid by centre-based
lookup: each reference pixel takes the Prithvi pixel under its centre, or NODATA (0) when there is
none.

Grid offset (known limitation, documented 2026-11-05): the original references
(/vol/v1/HLS_Prithvi/HLS_prithvi_outputs) sit on a grid that the Prithvi grid is offset 9.10 m east
and 0.07 m north of, identically on every tile (measured on all 28,224 outputs). The clean references
(HLS_prithvi_outputs_clean, 2026-12-07, the Landsat default) were resampled with nearest neighbor onto
the Prithvi grid_112 cell (112 x 112 px); because the offset is under half a pixel, nearest neighbor
keeps every original pixel value, which amounts to shifting each label 9.10 m east and 0.07 m north
and dropping the 1-2 margin rows/columns. Their pixels coincide with the Prithvi pixels, and
centre-based lookup gives the same pixel pairs as on the originals, so the Prithvi scores are
identical (docs/landsat_migration_log.md, 2026-12-08 "New Prithvi Maps (Year Rule target), Clean
Landsat References, Checks"). The labels were drawn on the original
grid, so on the ground a label and its Prithvi pixel overlap by about 70% of a pixel. Near class
boundaries, especially at small change patches such as harvests, some disagreement may come from
that offset rather than the model. Because both grids have 30 m
pixels, centre-based lookup is equivalent to nearest-neighbour resampling (confirmed by the 72/72
spot check against rasterio reproject with nearest). Interpolating the class codes was not used
because it would create meaningless class values; interpolating the probabilities before taking the
argmax would be a valid alternative that accounts for the partial overlap, but it smooths
neighbouring predictions. Decision: keep centre-based lookup and document the limitation (see
docs/landsat_migration_log.md).

Settings (see docs/landsat_migration_log.md):
  PRITHVI_YEAR_RULE      "target" (default). Year rule for the maps from 2026-12-03: label year =
                         reference target year. A chip in folder Y covers Y-2..Y+1 (e.g. folder 2004
                         holds 2002-2005), and offset 0 gives the highest Harvest F1 and kappa
                         for all four models in scripts/prithvi_year_offset.py
                         (docs/landsat_migration_log.md, 2026-12-08; corrected 2026-12-10).
                         "target_minus_1" (label year = target year - 1) applied to the maps before
                         2026-12-03, whose chip in folder Y covered Y-1..Y+2; kept so runs on those
                         maps stay reproducible.
  PRITHVI_ZERO_INPUT     which pixels to mask because their input is all-zero (all 6 bands) in the
                         chip: "any_year" (any of the 4 input years, the default), "label_year", or
                         "none". Zero input (confirmed): missing input was set to 0 in all
                         bands and 0 was used as missing, so the models saw 0 (the README's
                         NaN -> -1 step did not apply). Which years to mask stays PROVISIONAL.
  Agriculture            agriculture (confirmed): the agriculture band is agricultural change, not
                         stable agricultural land.

    LCI_PRITHVI_ROOT=/path/to/prithvi_change_results  overrides PRITHVI_ROOT.
    LCI_PRITHVI_YEAR_RULE=target_minus_1              overrides PRITHVI_YEAR_RULE (maps before 2026-12-03).
"""

import functools
import os
import re

import numpy as np
import rasterio

_root_env = os.environ.get("LCI_PRITHVI_ROOT")
PRITHVI_ROOT = (os.path.abspath(_root_env) if _root_env
                else "/home/server/hpc/emapr/prithvi_change_results")
OUTPUTS_DIR = os.path.join(PRITHVI_ROOT, "outputs")
CHIPS_DIR = os.path.join(PRITHVI_ROOT, "chips")

PRITHVI_MODELS = ["fcn_frozen_encoder_q1_w2", "fcn_random_encoder_q1_w2",
                  "fcn_unfrozen_encoder_q1_w2", "unet3d_q1_w2"]

# year rule -> (label-year offset from the reference target year, status)
YEAR_RULES = {
    "target": (0, "maps from 2026-12-03 (offset 0 gives the highest Harvest F1 and kappa in the "
                  "year-offset diagnostic)"),
    "target_minus_1": (-1, "maps before 2026-12-03 (confirmed 2026-11-05), kept for reproducibility"),
}
PRITHVI_YEAR_RULE = os.environ.get("LCI_PRITHVI_YEAR_RULE", "target")
if PRITHVI_YEAR_RULE not in YEAR_RULES:
    raise ValueError(f"unknown PRITHVI_YEAR_RULE {PRITHVI_YEAR_RULE!r}, expected one of {list(YEAR_RULES)}")
PRITHVI_ZERO_INPUT = "any_year"         # PROVISIONAL: "any_year", "label_year" or "none"
ZERO_INPUT_RULES = ("any_year", "label_year", "none")

PRITHVI_BANDS = ("agriculture", "development", "harvest", "insect_disease_defo", "background")
NODATA = 0
AGRICULTURE = 6                         # agricultural change (no reference counterpart); excluded
                                        # from the primary matrix and reported separately, per decision
# band index (argmax) -> collapsed code: agriculture, development, harvest, insect, background
PRITHVI_COLLAPSE = np.array([AGRICULTURE, 3, 2, 4, 1], np.uint8)

SUM_TOL = 1e-4                          # max |sum of bands - 1| per pixel
PIXEL_M = 30.0
EPSG = 5070
CELL_PX = 112
CHIP_MARGIN = 56                        # chip = cell + 56 px on every side
CHIP_YEARS, CHIP_BANDS = 4, 6           # chip bands ordered year by year: Y-2, Y-1, Y, Y+1 (maps from 2026-12-03)
LABEL_YEAR_INDEX = 2                    # Y sits at index 2 of the 4 chip years (was 1 for the maps before 2026-12-03)


def label_year(target_year):
    """Prithvi label year for a reference target year, under PRITHVI_YEAR_RULE."""
    return int(target_year) + YEAR_RULES[PRITHVI_YEAR_RULE][0]


def available_label_years():
    """Sorted label years that have a per-year folder under OUTPUTS_DIR."""
    return sorted(int(d) for d in os.listdir(OUTPUTS_DIR) if re.fullmatch(r"\d{4}", d))


def prithvi_path(model, year, cell_id):
    if model not in PRITHVI_MODELS:
        raise ValueError(f"unknown Prithvi model {model!r}")
    return os.path.join(OUTPUTS_DIR, str(int(year)), model, f"{cell_id}.tif")


def chip_path(year, cell_id):
    return os.path.join(CHIPS_DIR, str(int(year)), f"{cell_id}.tif")


def _check_grid(ds, what):
    t = ds.transform
    if ds.crs is None or ds.crs.to_epsg() != EPSG or t.b or t.d or t.a != PIXEL_M or t.e != -PIXEL_M:
        raise ValueError(f"{what} {ds.name}: expected EPSG:{EPSG} at {PIXEL_M:g} m north-up, "
                         f"got {ds.crs} {tuple(t)[:6]}")


def read_probs(path):
    """(probs (5, 112, 112) float32, transform) for one Prithvi output; ValueError unless it is the
    documented probability stack: 5 float32 bands named PRITHVI_BANDS in order, all finite, in
    [0, 1], summing to 1 within SUM_TOL."""
    with rasterio.open(path) as ds:
        _check_grid(ds, "Prithvi output")
        if ds.count != len(PRITHVI_BANDS) or tuple(ds.descriptions) != PRITHVI_BANDS:
            raise ValueError(f"{path}: bands {ds.descriptions}, expected {PRITHVI_BANDS}")
        if set(ds.dtypes) != {"float32"}:
            raise ValueError(f"{path}: dtype {ds.dtypes}, expected float32 probabilities")
        if (ds.height, ds.width) != (CELL_PX, CELL_PX):
            raise ValueError(f"{path}: shape {ds.height}x{ds.width}, expected {CELL_PX}x{CELL_PX}")
        probs, transform = ds.read(), ds.transform
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1 + SUM_TOL).any():
        raise ValueError(f"{path}: non-finite or out-of-range probabilities")
    dev = np.abs(probs.sum(0, dtype=np.float64) - 1).max()
    if dev > SUM_TOL:
        raise ValueError(f"{path}: bands sum to 1 +/- {dev:.2g}, above {SUM_TOL:g}")
    return probs, transform


def collapsed_argmax(probs):
    """Argmax over the 5 bands -> collapsed codes (uint8): 1 Stable, 2 Harvest, 3 Development,
    4 Insect/Disease, AGRICULTURE for agriculture. Ties go to the lower band index."""
    return PRITHVI_COLLAPSE[np.argmax(probs, axis=0)]


@functools.lru_cache(maxsize=64)
def _zero_input(year, cell_id):
    """(per-year all-zero input (4, 112, 112) bool, transform of the centre crop) from the chip."""
    with rasterio.open(chip_path(year, cell_id)) as ds:
        _check_grid(ds, "Prithvi chip")
        if ds.count != CHIP_YEARS * CHIP_BANDS:
            raise ValueError(f"{ds.name}: {ds.count} bands, expected {CHIP_YEARS * CHIP_BANDS}")
        a = ds.read()
        transform = ds.transform * ds.transform.translation(CHIP_MARGIN, CHIP_MARGIN)
    crop = a.reshape(CHIP_YEARS, CHIP_BANDS, *a.shape[1:])[
        :, :, CHIP_MARGIN:CHIP_MARGIN + CELL_PX, CHIP_MARGIN:CHIP_MARGIN + CELL_PX]
    return (crop == 0).all(1), transform


def zero_input_mask(year, cell_id, transform, rule=None):
    """Bool (112, 112), True where the chip input is all-zero under `rule` (default
    PRITHVI_ZERO_INPUT). `transform` is the output's; the chip's centre crop must sit on it."""
    rule = PRITHVI_ZERO_INPUT if rule is None else rule
    if rule not in ZERO_INPUT_RULES:
        raise ValueError(f"unknown zero-input rule {rule!r}, expected one of {ZERO_INPUT_RULES}")
    if rule == "none":
        return np.zeros((CELL_PX, CELL_PX), bool)
    per_year, crop_transform = _zero_input(int(year), cell_id)
    if not crop_transform.almost_equals(transform, precision=1e-6):
        raise ValueError(f"chip {year}/{cell_id} centre crop is not on the output grid")
    return per_year.any(0) if rule == "any_year" else per_year[LABEL_YEAR_INDEX].copy()


def align_to_reference(arr, src_transform, ref_ds, fill=NODATA):
    """Centre-based lookup of a 2-D Prithvi-grid array onto the reference raster's own grid: each
    reference pixel takes the value under its centre, or `fill` where no Prithvi pixel is."""
    _check_grid(ref_ds, "reference")
    t = ref_ds.transform
    xs = t.c + (np.arange(ref_ds.width) + 0.5) * t.a
    ys = t.f + (np.arange(ref_ds.height) + 0.5) * t.e
    cols = np.floor((xs - src_transform.c) / src_transform.a).astype(int)
    rows = np.floor((ys - src_transform.f) / src_transform.e).astype(int)
    vc = (cols >= 0) & (cols < arr.shape[1])
    vr = (rows >= 0) & (rows < arr.shape[0])
    out = np.full((ref_ds.height, ref_ds.width), fill, dtype=arr.dtype)
    out[np.ix_(vr, vc)] = arr[np.ix_(rows[vr], cols[vc])]
    return out


_REF_RX = re.compile(r"reviewer_([A-Za-z]+)_grid_(\d+)_sample_(\d+)_sensor_[A-Za-z0-9_-]+?_target_(\d{4})")


def parse_reference(path):
    """(cell_id, target_year, reviewer) from a reference raster filename."""
    m = _REF_RX.search(os.path.basename(path))
    if not m:
        raise ValueError(f"cannot parse reviewer/grid/target from {path}")
    return m.group(2).zfill(5), int(m.group(4)), m.group(1).lower()


def load_for_reference(ref_path, model):
    """Prithvi map field for one reference raster and model, on the reference grid, or None when no
    output exists for its cell and label year. Returns (codes, zero_input, label_year, path):
    codes are collapsed_argmax codes with NODATA where no Prithvi pixel is under the reference pixel
    centre; zero_input is the PRITHVI_ZERO_INPUT mask on the same grid (False where no Prithvi
    pixel). Codes are not masked here, so callers can report masked and unmasked results."""
    cell_id, target, _ = parse_reference(ref_path)
    year = label_year(target)
    path = prithvi_path(model, year, cell_id)
    if not os.path.exists(path):
        return None
    probs, transform = read_probs(path)
    codes = collapsed_argmax(probs)
    zero = zero_input_mask(year, cell_id, transform)
    with rasterio.open(ref_path) as ref_ds:
        return (align_to_reference(codes, transform, ref_ds),
                align_to_reference(zero, transform, ref_ds, fill=False), year, path)
