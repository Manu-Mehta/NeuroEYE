"""Step 8: nuclear and tissue morphology (H&E).

Per image (per ROI from Step 9 on):

* Nuclear shape: mean / median / SD ... of area, perimeter, circularity, solidity,
  aspect ratio (major/minor axis) and eccentricity, plus the nuclear-to-total-area
  ratio (all nuclear area / tissue area).
* Crowding: nearest-neighbour distance between nuclear centroids and the
  Clark-Evans ratio R (R < 1 clustered / crowded, R = 1 random, R > 1 dispersed).
* Cell-free (vacuolated / empty) area %: holes completely enclosed by tissue.
* Layer thickness of a hippocampal pyramidal / granule layer the user outlines.
* Distribution tables (fixed bins, so images and groups can be pooled) for histograms.

Nuclei cut by the image edge have artefactual size/shape and artefactual
neighbours, so they can be left out of the per-nucleus statistics (they still
count as neighbours of other nuclei and in the nuclear-area ratio).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import draw, measure, morphology

from app.modules.he import segmentation as seg
from app.modules.he import stain

FEATURES = ["area_um2", "perimeter_um", "circularity", "solidity", "aspect_ratio", "eccentricity"]

# fixed (low, high, n_bins) per feature; values outside are counted in the outer bins
BIN_SPECS = {
    "area_um2": (0.0, 300.0, 30),
    "perimeter_um": (0.0, 100.0, 25),
    "circularity": (0.5, 1.0, 20),
    "solidity": (0.7, 1.0, 20),
    "aspect_ratio": (1.0, 3.0, 20),
    "eccentricity": (0.0, 1.0, 20),
    "nn_distance_um": (0.0, 40.0, 20),
}


def _f(x, nd=4):
    return None if x is None or not math.isfinite(float(x)) else round(float(x), nd)


def describe(values) -> dict:
    """n, mean, median, SD, SEM, quartiles, min, max (None-safe)."""
    v = np.array([x for x in values if x is not None and math.isfinite(x)], float)
    n = len(v)
    if n == 0:
        return {"n": 0, **{k: None for k in ("mean", "median", "sd", "sem", "p25", "p75", "min", "max")}}
    sd = float(v.std(ddof=1)) if n > 1 else None
    return {
        "n": n, "mean": _f(v.mean()), "median": _f(np.median(v)), "sd": _f(sd),
        "sem": _f(sd / math.sqrt(n)) if sd is not None else None,
        "p25": _f(np.percentile(v, 25)), "p75": _f(np.percentile(v, 75)), "min": _f(v.min()), "max": _f(v.max()),
    }


def histogram(values, feature: str) -> dict:
    """Fixed-bin histogram table: edges, counts; out-of-range values go into the outer bins."""
    lo, hi, nb = BIN_SPECS[feature]
    v = np.array([x for x in values if x is not None and math.isfinite(x)], float)
    counts, edges = np.histogram(np.clip(v, lo, hi), bins=nb, range=(lo, hi))
    return {"edges": [round(float(e), 4) for e in edges], "counts": [int(c) for c in counts], "n": int(len(v)),
            "n_clipped": int(((v < lo) | (v > hi)).sum())}


def nn_distances(points_um: np.ndarray) -> np.ndarray:
    """Distance from each point to its nearest OTHER point (NaN if fewer than 2 points)."""
    if len(points_um) < 2:
        return np.full(len(points_um), np.nan)
    d, _ = cKDTree(points_um).query(points_um, k=2)
    return d[:, 1]


def morphology_summary(rows: list[dict], um_per_px: float, tissue_area_mm2: float | None,
                       exclude_border: bool = True) -> dict:
    """rows: [{id, cx, cy (original px), touches_border, area_um2, perimeter_um, circularity, solidity,
    aspect_ratio, eccentricity}] (values may be None) -> statistics, crowding and distribution tables."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    n_total = len(rows)
    used = [r for r in rows if not (exclude_border and r.get("touches_border"))]

    stats = {k: describe([r.get(k) for r in used]) for k in FEATURES}
    dists = {k: histogram([r.get(k) for r in used], k) for k in FEATURES}

    # nuclear-to-total-area ratio: ALL nuclei (edge-cut nuclei still cover tissue) / tissue area
    nuclear_um2 = float(sum(r["area_um2"] for r in rows if r.get("area_um2") is not None))
    tissue_um2 = tissue_area_mm2 * 1e6 if tissue_area_mm2 else None
    ratio = 100.0 * nuclear_um2 / tissue_um2 if tissue_um2 else None

    # crowding: every nucleus is a possible neighbour; statistics use the same nuclei as above
    nn = None
    nn_by_id: dict[str, float | None] = {}
    if n_total >= 2:
        pts = np.array([[r["cx"], r["cy"]] for r in rows], float) * um_per_px
        d_all = nn_distances(pts)
        nn_by_id = {str(r["id"]): _f(d, 3) for r, d in zip(rows, d_all)}
        keep = np.array([not (exclude_border and r.get("touches_border")) for r in rows])
        d_used = d_all[keep]
        dists["nn_distance_um"] = histogram(d_used, "nn_distance_um")
        if len(d_used):
            r_expected = 0.5 / math.sqrt(n_total / tissue_um2) if tissue_um2 else None
            nn = {**{k: v for k, v in describe(d_used).items() if k in ("n", "mean", "median", "sd", "sem")},
                  "clark_evans_r": _f(float(d_used.mean()) / r_expected) if r_expected else None,
                  "density_per_mm2": _f(n_total / tissue_area_mm2, 1) if tissue_area_mm2 else None}
    else:
        dists["nn_distance_um"] = histogram([], "nn_distance_um")
    return {
        "n_total": n_total, "n_used": len(used), "n_excluded_border": n_total - len(used),
        "stats": stats, "nuclear_area_um2": _f(nuclear_um2, 2), "nuclear_area_ratio_pct": _f(ratio, 3),
        "nn": nn, "nn_by_id": nn_by_id, "distributions": dists,
    }


# ----------------------------------------------------------- cell-free area
def cell_free_area(rgb: np.ndarray, eff_um: float, sx: float, sy: float, empty_od: float = stain.DEFAULT_BG_OD,
                   min_um2: float = 10.0, max_um2: float = 3000.0, max_outlines: int = 300) -> dict:
    """Cell-free (vacuolated / empty) area: pale holes completely ENCLOSED by tissue.

    holes smaller than `min_um2` are pores (counted as tissue); holes larger than `max_um2` are tears or
    ventricles (left out of the denominator). cell-free % = vacuoles / (tissue + small pores + vacuoles)."""
    tissue = stain.tissue_mask(rgb, empty_od)
    holes, n = ndi.label(ndi.binary_fill_holes(tissue) & ~tissue)
    px_um2 = eff_um ** 2
    sizes = np.bincount(holes.ravel(), minlength=n + 1)[1:] * px_um2 if n else np.array([])
    is_vac = (sizes >= min_um2) & (sizes <= max_um2)
    is_pore = sizes < min_um2
    tissue_um2 = float(tissue.sum()) * px_um2
    vac_um2 = float(sizes[is_vac].sum()) if n else 0.0
    pore_um2 = float(sizes[is_pore].sum()) if n else 0.0
    region_um2 = tissue_um2 + pore_um2 + vac_um2

    outlines = []
    if n:
        objs = ndi.find_objects(holes)                          # bounding slices, index = label - 1
        order = np.argsort(-sizes)
        for k in [int(i) for i in order if is_vac[i]][:max_outlines]:
            sl = objs[k]
            sub = np.pad(holes[sl] == (k + 1), 1).astype(float)
            cs = measure.find_contours(sub, 0.5)
            if not cs:
                continue
            c = measure.approximate_polygon(max(cs, key=len), tolerance=1.0)
            outlines.append({
                "area_um2": _f(sizes[k], 2),
                "contour": [[round((x - 1 + sl[1].start + 0.5) * sx, 1), round((y - 1 + sl[0].start + 0.5) * sy, 1)] for y, x in c[:-1]],
            })
    vac_sizes = sizes[is_vac] if n else np.array([])
    return {
        "tissue_mm2": _f(tissue_um2 / 1e6, 5), "tissue_region_mm2": _f(region_um2 / 1e6, 5),
        "cell_free_mm2": _f(vac_um2 / 1e6, 6),
        "cell_free_percent": _f(100.0 * vac_um2 / region_um2, 3) if region_um2 else None,
        "vacuole_count": int(is_vac.sum()) if n else 0,
        "vacuole_mean_um2": _f(vac_sizes.mean(), 2) if len(vac_sizes) else None,
        "vacuole_median_um2": _f(np.median(vac_sizes), 2) if len(vac_sizes) else None,
        "vacuoles": outlines,
    }


def cell_free_from_bytes(data: bytes, um_per_px: float, empty_od: float, min_um2: float, max_um2: float,
                         max_side: int = stain.ANALYSIS_MAX_SIDE) -> dict:
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    if not 0.01 <= empty_od <= 1.5:
        raise ValueError("empty_od_threshold out of range (0.01-1.5)")
    if not 0 < min_um2 < max_um2 <= 1e6:
        raise ValueError("need 0 < min_vacuole_um2 < max_vacuole_um2")
    rgb, ow, oh = seg.load_analysis_rgb(data, max_side)
    sx, sy = ow / rgb.shape[1], oh / rgb.shape[0]
    out = cell_free_area(rgb, um_per_px * sx, sx, sy, empty_od, min_um2, max_um2)
    out["warnings"] = [] if out["tissue_mm2"] else ["No tissue detected (check the threshold)."]
    return out


# ---------------------------------------------------------- layer thickness
def layer_thickness(points_px: list[list[float]], um_per_px: float, max_dim: int = 2500) -> dict:
    """Thickness of a layer outlined as a polygon (original pixel coordinates): the polygon is rasterised,
    its medial axis found, and the thickness read as twice the distance to the outline along that axis.
    Spurs at corners and the two ends of the band (where the axis runs into the outline) are pruned."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    pts = np.asarray(points_px, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("a layer needs at least 3 valid points")
    pts_um = pts * um_per_px
    x, y = pts_um[:, 0], pts_um[:, 1]
    area_um2 = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area_um2 <= 0:
        raise ValueError("the layer outline has no area")
    span = float(max(x.max() - x.min(), y.max() - y.min()))
    step = max(um_per_px, span / max_dim)                       # raster pixel size in um
    rr, cc = draw.polygon((y - y.min()) / step + 2, (x - x.min()) / step + 2,
                          shape=(int((y.max() - y.min()) / step) + 5, int((x.max() - x.min()) / step) + 5))
    mask = np.zeros((int((y.max() - y.min()) / step) + 5, int((x.max() - x.min()) / step) + 5), bool)
    mask[rr, cc] = True
    if mask.sum() < 20:
        raise ValueError("the layer is too small to measure")
    skel, dist = morphology.medial_axis(mask, return_distance=True)
    # the pixel-grid axis can wander a pixel off the true centre; reading the local maximum of the distance map
    # around each axis pixel recovers the inscribed-circle radius there (otherwise curved layers read ~5% thin)
    dist = ndi.maximum_filter(dist, size=5)
    t = (2.0 * dist[skel] - 1.0) * step                         # width in um at each axis pixel
    t = t[t > 0]
    if len(t) == 0:
        raise ValueError("could not find the layer's axis")
    keep = t >= 0.7 * np.percentile(t, 90)                      # drop spurs / ends
    t = t[keep]
    mean = float(t.mean())
    return {
        "area_um2": _f(area_um2, 1),
        "length_um": _f(area_um2 / mean, 1),
        "thickness_mean_um": _f(mean, 2), "thickness_median_um": _f(np.median(t), 2),
        "thickness_sd_um": _f(t.std(ddof=1), 2) if len(t) > 1 else None,
        "thickness_p10_um": _f(np.percentile(t, 10), 2), "thickness_p90_um": _f(np.percentile(t, 90), 2),
        "thickness_min_um": _f(t.min(), 2), "thickness_max_um": _f(t.max(), 2),
        "n_samples": int(len(t)), "raster_um_per_px": _f(step, 4),
    }
