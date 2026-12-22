"""Step 9: region-specific analysis (ROIs).

An ROI is a polygon (or rectangle) in ORIGINAL image pixels with a region label
(Cortex, Hippocampus - CA1/CA2/CA3/DG, PFC, Other). Everything is measured inside
each ROI only, with the calibration converting pixels to µm, µm² and mm²:

  image-based   ROI area, tissue area in the ROI, stain intensity (hematoxylin /
                eosin OD, integrated OD, grayscale; always on the raw image),
                cell-free (vacuolated) area %
  nucleus-based nuclei whose CENTROID lies in the ROI: count and density, neurons
                (Step 6), pyknosis (Step 7) and nuclear morphology / crowding (Step 8),
                using the per-nucleus results of those steps

`analyze_rois` returns one flat, tidy dict per ROI (one value per parameter), ready
for a table with image / animal / group / region columns.

Densities are given per mm² of ROI (the sampled area) and per mm² of tissue in the ROI.
A parameter whose inputs do not exist yet (e.g. neurons not classified) is None.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import draw
from skimage.measure import points_in_poly

from app.modules.he import morphology, neurons, pyknosis, stain
from app.modules.he import segmentation as seg

REGION_LABELS = ("Cortex", "Hippocampus – CA1", "Hippocampus – CA2", "Hippocampus – CA3",
                 "Hippocampus – DG", "PFC", "Other")
MAX_ROIS = 50
MAX_NUCLEI = 20000


def region_group(label: str) -> str:
    """'Hippocampus – CA1' -> 'Hippocampus'; other labels are their own group."""
    return "Hippocampus" if label.startswith("Hippocampus") else label


# ----------------------------------------------------------------- geometry
def polygon_area_px2(points) -> float:
    p = np.asarray(points, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def roi_area_mm2(points, um_per_px: float) -> float:
    """Polygon area in mm² (shoelace formula, exact for the drawn outline)."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    return polygon_area_px2(points) * um_per_px ** 2 / 1e6


def validate_roi(points, width: float | None = None, height: float | None = None) -> np.ndarray:
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or len(p) > 5000 or not np.isfinite(p).all():
        raise ValueError("an ROI needs 3 to 5000 valid (x, y) points")
    if polygon_area_px2(p) <= 0:
        raise ValueError("the ROI outline has no area")
    if width is not None and height is not None and (p[:, 0].max() <= 0 or p[:, 1].max() <= 0
                                                     or p[:, 0].min() >= width or p[:, 1].min() >= height):
        raise ValueError("the ROI lies outside the image")
    return p


def rect_points(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    return [[xa, ya], [xb, ya], [xb, yb], [xa, yb]]


def rect_from_size(cx: float, cy: float, w_um: float, h_um: float, um_per_px: float,
                   width: float, height: float) -> list[list[float]]:
    """Rectangle of a given physical size centred on (cx, cy) and shifted to stay inside the image:
    use the same size on every image so the sampling area is consistent."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    w, h = w_um / um_per_px, h_um / um_per_px
    if w <= 0 or h <= 0:
        raise ValueError("width and height must be > 0")
    if w > width or h > height:
        raise ValueError("the rectangle is larger than the image")
    x0 = min(max(cx - w / 2, 0.0), width - w)
    y0 = min(max(cy - h / 2, 0.0), height - h)
    return rect_points(x0, y0, x0 + w, y0 + h)


def nuclei_inside(nuclei: list[dict], points) -> np.ndarray:
    """Boolean array: which nuclei have their CENTROID (cx, cy, original px) inside the ROI."""
    if not nuclei:
        return np.zeros(0, bool)
    pts = np.array([[n["cx"], n["cy"]] for n in nuclei], float)
    return np.asarray(points_in_poly(pts, np.asarray(points, float)), bool)


def roi_mask(shape: tuple[int, int], sx: float, sy: float, points) -> np.ndarray:
    """Raster of the ROI at analysis resolution (same pixel convention as the nuclei outlines)."""
    p = np.asarray(points, float)
    rr, cc = draw.polygon(p[:, 1] / sy - 0.5, p[:, 0] / sx - 0.5, shape=shape)
    m = np.zeros(shape, bool)
    m[rr, cc] = True
    return m


# -------------------------------------------------------------- image-based
def _f(x, nd=4):
    return None if x is None or not math.isfinite(float(x)) else round(float(x), nd)


def _stats(v: np.ndarray):
    if v.size == 0:
        return None, None, None
    return float(v.mean()), float(np.median(v)), float(v.std())


def _holes(rgb: np.ndarray, empty_od: float):
    """Pale holes completely enclosed by tissue (labelled), plus the tissue mask used for them."""
    t = stain.tissue_mask(rgb, empty_od)
    holes, n = ndi.label(ndi.binary_fill_holes(t) & ~t)
    return t, holes, n


def _image_measures(conc, gray, tissue, cf, mask, eff_um, min_vac, max_vac) -> dict:
    """Stain intensity and cell-free area inside one ROI mask (same definitions as Steps 4 and 8)."""
    px_um2 = eff_um ** 2
    region = tissue & mask
    n_mask = int(mask.sum())
    hm, hmed, hsd = _stats(conc[..., 0][region])
    em, emed, esd = _stats(conc[..., 1][region])
    gm, _, gsd = _stats(gray[region])
    out = {
        "tissue_in_roi_mm2": _f(region.sum() * px_um2 / 1e6, 6),
        "tissue_fraction": _f(region.sum() / n_mask) if n_mask else None,
        "h_mean_od": _f(hm), "h_median_od": _f(hmed), "h_sd_od": _f(hsd),
        "e_mean_od": _f(em), "e_median_od": _f(emed), "e_sd_od": _f(esd),
        "gray_mean": _f(gm, 2), "gray_sd": _f(gsd, 2),
        "h_iod_um2": _f(float(conc[..., 0][region].sum()) * px_um2, 2),
        "e_iod_um2": _f(float(conc[..., 1][region].sum()) * px_um2, 2),
    }
    # cell-free area: a hole counts as a vacuole if its WHOLE size is within the limits; only the part
    # inside the ROI is measured, and it is counted when most of it lies inside
    t_cf, holes, n_holes = cf
    inside = np.bincount(holes[mask].ravel(), minlength=n_holes + 1)[1:] * px_um2 if n_holes else np.array([])
    whole = np.bincount(holes.ravel(), minlength=n_holes + 1)[1:] * px_um2 if n_holes else np.array([])
    is_vac = (whole >= min_vac) & (whole <= max_vac)
    is_pore = whole < min_vac
    vac = float(inside[is_vac].sum()) if n_holes else 0.0
    pore = float(inside[is_pore].sum()) if n_holes else 0.0
    region_um2 = float((t_cf & mask).sum()) * px_um2 + pore + vac
    major = is_vac & (inside > 0.5 * whole) if n_holes else np.array([], bool)
    out.update({
        "cell_free_pct": _f(100.0 * vac / region_um2, 3) if region_um2 > 0 else None,
        "vacuole_count": int(major.sum()) if n_holes else 0,
        "vacuole_mean_um2": _f(whole[major].mean(), 2) if n_holes and major.any() else None,
    })
    return out


# ------------------------------------------------------------ nucleus-based
def _nuclei_measures(rows: list[dict], roi_mm2: float, tissue_mm2: float | None, um_per_px: float,
                     exclude_border: bool) -> dict:
    def per(n, area):
        return _f(n / area, 2) if area else None

    n = len(rows)
    out: dict = {"nuclei_count": n, "nuclei_per_mm2_roi": per(n, roi_mm2), "nuclei_per_mm2_tissue": per(n, tissue_mm2)}

    cls = [r for r in rows if r.get("cls") in neurons.CLASSES]          # Step 6
    s = neurons.neuron_summary(cls, None)
    out.update({
        "neuron_count": s["neuron_count"] if cls else None, "non_neuron_count": s["non_neuron_count"] if cls else None,
        "neuron_unclassified": (n - len(cls)) if cls else None,
        "percent_neurons": _f(s["percent_neurons"], 2) if cls else None,
        "neurons_per_mm2_roi": per(s["neuron_count"], roi_mm2) if cls else None,
        "neurons_per_mm2_tissue": per(s["neuron_count"], tissue_mm2) if cls else None,
    })

    pk = [r for r in rows if r.get("pyk") in pyknosis.STATUSES]         # Step 7
    ps = pyknosis.summarize([r["pyk"] for r in pk], pk, roi_mm2) if pk else None
    out.update({
        "pyknosis_evaluated": ps["evaluated"] if ps else None,
        "pyknotic_count": ps["pyknotic_count"] if ps else None,
        "pyknotic_percent": _f(ps["pyknotic_percent"], 2) if ps else None,
        "pyknotic_per_mm2_roi": per(ps["pyknotic_count"], roi_mm2) if ps else None,
        "pyknotic_per_mm2_tissue": per(ps["pyknotic_count"], tissue_mm2) if ps else None,
        "pyknotic_mean_area_um2": _f(ps["pyknotic_mean_area_um2"], 2) if ps else None,
        "pyknotic_mean_circularity": _f(ps["pyknotic_mean_circularity"]) if ps else None,
        "pyknotic_mean_solidity": _f(ps["pyknotic_mean_solidity"]) if ps else None,
        "pyknotic_mean_eccentricity": _f(ps["pyknotic_mean_eccentricity"]) if ps else None,
        "pyknosis_unclassified": (n - len(pk)) if pk else None,
    })

    ms = morphology.morphology_summary(rows, um_per_px, tissue_mm2 or roi_mm2, exclude_border)   # Step 8
    out["morph_nuclei_used"] = ms["n_used"]
    for k in morphology.FEATURES:
        st = ms["stats"][k]
        out[f"{k}_mean"], out[f"{k}_median"], out[f"{k}_sd"] = st["mean"], st["median"], st["sd"]
    nn = ms["nn"] or {}
    out.update({
        "nuclear_area_ratio_pct": ms["nuclear_area_ratio_pct"] if tissue_mm2 else None,
        "nn_distance_mean_um": nn.get("mean"), "nn_distance_median_um": nn.get("median"),
        "clark_evans_r": nn.get("clark_evans_r"),
    })
    return out


# ----------------------------------------------------------------- pipeline
def analyze_rois(data: bytes, um_per_px: float, rois: list[dict], nuclei: list[dict] | None = None,
                 bg_od_threshold: float = stain.DEFAULT_BG_OD, empty_od_threshold: float = stain.DEFAULT_BG_OD,
                 min_vacuole_um2: float = 10.0, max_vacuole_um2: float = 3000.0, exclude_border: bool = True,
                 max_side: int = stain.ANALYSIS_MAX_SIDE) -> dict:
    """Measure every ROI of one image. rois: [{id, label, points}]; nuclei: per-nucleus rows
    {id, cx, cy, touches_border, area_um2, perimeter_um, circularity, solidity, aspect_ratio, eccentricity,
    cls?, pyk?} (None/absent = that step has not been run)."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    if not rois or len(rois) > MAX_ROIS:
        raise ValueError(f"give between 1 and {MAX_ROIS} ROIs")
    if not 0.01 <= bg_od_threshold <= 1.5 or not 0.01 <= empty_od_threshold <= 1.5:
        raise ValueError("OD thresholds out of range (0.01-1.5)")
    if not 0 < min_vacuole_um2 < max_vacuole_um2 <= 1e6:
        raise ValueError("need 0 < min_vacuole_um2 < max_vacuole_um2")
    nuclei = nuclei or []
    if len(nuclei) > MAX_NUCLEI:
        raise ValueError(f"too many nuclei (max {MAX_NUCLEI})")

    rgb, ow, oh = seg.load_analysis_rgb(data, max_side)
    sx, sy = ow / rgb.shape[1], oh / rgb.shape[0]
    eff = um_per_px * sx
    conc = stain.separate_stains(rgb)
    tissue = stain.tissue_mask(rgb, bg_od_threshold)
    gray = rgb.astype(np.float32) @ neurons.GRAY_WEIGHTS
    cf = _holes(rgb, empty_od_threshold)

    out, seen = [], set()
    for roi in rois:
        rid, label = roi.get("id"), str(roi.get("label", ""))[:80]
        if rid in seen:
            raise ValueError(f"duplicate ROI id {rid}")
        seen.add(rid)
        pts = validate_roi(roi.get("points"), ow, oh)
        mask = roi_mask(rgb.shape[:2], sx, sy, pts)
        warnings: list[str] = []
        inside_image = bool((pts[:, 0] >= 0).all() and (pts[:, 1] >= 0).all() and (pts[:, 0] <= ow).all() and (pts[:, 1] <= oh).all())
        if inside_image:
            area_mm2 = roi_area_mm2(pts, um_per_px)
        else:
            area_mm2 = float(mask.sum()) * eff ** 2 / 1e6
            warnings.append("The ROI extends beyond the image; only the part inside the image is measured.")
        img = _image_measures(conc, gray, tissue, cf, mask, eff, min_vacuole_um2, max_vacuole_um2)
        if not img["tissue_in_roi_mm2"]:
            warnings.append("No tissue inside this ROI.")
        sel = nuclei_inside(nuclei, pts)
        rows = [r for r, ok in zip(nuclei, sel) if ok]
        if not nuclei:
            warnings.append("No nuclei given: segment the image (Step 5) for counts, neurons, pyknosis and morphology.")
        out.append({
            "roi_id": rid, "roi_label": label, "region_group": region_group(label), "whole_image": bool(roi.get("whole_image", False)),
            "roi_area_mm2": _f(area_mm2, 6),
            **img,
            **(_nuclei_measures(rows, area_mm2, img["tissue_in_roi_mm2"] or None, um_per_px, exclude_border) if nuclei else {}),
            "warnings": warnings,
        })
    return {"rois": out, "analysis_scale": round(sx, 3), "um_per_px": um_per_px}


def parse_json_list(text: str, what: str, limit: int) -> list[dict]:
    try:
        v = json.loads(text)
    except ValueError:
        raise ValueError(f"{what} must be valid JSON")
    if not isinstance(v, list) or len(v) > limit or not all(isinstance(i, dict) for i in v):
        raise ValueError(f"{what} must be a JSON list (max {limit}) of objects")
    return v


def parse_nuclei(text: str) -> list[dict]:
    rows = parse_json_list(text, "nuclei", MAX_NUCLEI)
    for r in rows:
        for k in ("id", "cx", "cy"):
            if not isinstance(r.get(k), (int, float)) or isinstance(r.get(k), bool) or not math.isfinite(r[k]):
                raise ValueError(f"every nucleus needs a numeric '{k}'")
    return rows
