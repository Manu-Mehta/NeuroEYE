"""Step 5: nuclei segmentation and total cell count (H&E).

Pipeline
--------
1. Colour-deconvolve the image (Ruifrok & Johnston, see stain.py) and use the
   hematoxylin concentration as the "nuclear" signal.
2. Segment nuclei with
     * Cellpose (if installed; optional, heavy), or
     * a classical fallback: smoothed H channel -> Otsu (or local) threshold ->
       hole filling -> distance-transform watershed to split touching nuclei.
3. Filter by area (µm²), measure every nucleus (area, perimeter, equivalent
   diameter, mean H optical density, centroid) and return a labelled mask plus
   one table row per nucleus.

Units: all lengths/areas returned are in µm / µm²; coordinates (centroid,
contour) are in ORIGINAL image pixels so they can be drawn on the full image
even when very large images were analysed at reduced size.

Intensity (mean H OD) is always measured on the RAW image, even when Macenko
normalisation is used to help the segmentation (same rule as stain.py).
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology
from skimage import segmentation as skseg

from app.modules.he import stain

MIN_H_CONC = 0.08          # absolute floor for the H threshold (OD units)
ENGINES = ("auto", "classical", "cellpose")
_CACHE_MAX = 3             # decoded images kept in memory (speeds up manual edits)


# ------------------------------------------------------------- parameters
@dataclass
class SegParams:
    engine: str = "auto"              # auto | classical | cellpose
    diameter_um: float = 8.0          # typical nuclear diameter
    threshold_scale: float = 1.0      # classical: threshold = Otsu x this (lower = more sensitive)
    cellprob_threshold: float = 0.0   # cellpose: cell-probability threshold (-6 .. 6)
    min_area_um2: float = 10.0
    max_area_um2: float = 350.0
    split_touching: bool = True       # watershed split of touching nuclei
    adaptive: bool = False            # classical: local threshold for uneven staining
    bg_od_threshold: float = stain.DEFAULT_BG_OD
    normalize: str = "none"           # none | macenko (segmentation only)

    def validate(self) -> "SegParams":
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        if not 1.0 <= self.diameter_um <= 60.0:
            raise ValueError("diameter_um out of range (1-60)")
        if not 0.3 <= self.threshold_scale <= 2.0:
            raise ValueError("threshold_scale out of range (0.3-2.0)")
        if not -6.0 <= self.cellprob_threshold <= 6.0:
            raise ValueError("cellprob_threshold out of range (-6 to 6)")
        if not 0 < self.min_area_um2 < self.max_area_um2 <= 5000:
            raise ValueError("need 0 < min_area_um2 < max_area_um2 <= 5000")
        if not 0.01 <= self.bg_od_threshold <= 1.5:
            raise ValueError("bg_od_threshold out of range (0.01-1.5)")
        if self.normalize not in ("none", "macenko"):
            raise ValueError("normalize must be 'none' or 'macenko'")
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "SegParams":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known}).validate()


# ----------------------------------------------------------------- engines
def cellpose_available() -> bool:
    """True if the optional `cellpose` package is installed (not imported here:
    importing it loads PyTorch, which is slow)."""
    return importlib.util.find_spec("cellpose") is not None


def resolve_engine(requested: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if requested == "classical":
        return "classical", warnings
    if cellpose_available():
        return "cellpose", warnings
    if requested == "cellpose":
        warnings.append("Cellpose is not installed on the server; used the classical method instead.")
    return "classical", warnings


# ------------------------------------------------------------ image access
_CACHE: "OrderedDict[tuple, tuple[np.ndarray, int, int]]" = OrderedDict()


def load_analysis_rgb(data: bytes, max_side: int = stain.ANALYSIS_MAX_SIDE) -> tuple[np.ndarray, int, int]:
    """Decode to 8-bit RGB (area-averaged down to `max_side`) -> (rgb, orig_w, orig_h).
    Decoded images are cached so repeated manual edits on one image are fast."""
    from app.io_utils import _to_rgb

    key = (hashlib.sha1(data).hexdigest(), max_side)
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    img = Image.open(io.BytesIO(data))
    width, height = img.size
    rgb_img = _to_rgb(img)
    scale = max(1.0, max(width, height) / max_side)
    if scale > 1.0:
        rgb_img = rgb_img.resize((round(width / scale), round(height / scale)), Image.BOX)
    entry = (np.asarray(rgb_img, dtype=np.uint8), width, height)
    _CACHE[key] = entry
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return entry


def _h_channel(rgb: np.ndarray) -> np.ndarray:
    """Hematoxylin concentration only (cheaper than separating all three stains)."""
    od = stain.rgb_to_od(rgb)
    return np.clip(od @ stain._INV[:, 0].astype(np.float32), 0, None)


# ------------------------------------------------------ classical segmentation
def _remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    lab, n = ndi.label(mask)
    if not n:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def _split_touching(mask: np.ndarray, d_px: float) -> np.ndarray:
    """Distance-transform watershed with h-maxima markers (robust to noisy peaks)."""
    dist = ndi.distance_transform_edt(mask)
    dist = ndi.gaussian_filter(dist, max(0.5, d_px / 16.0))
    h = max(0.4, 0.1 * d_px / 2.0)
    markers, _ = ndi.label(morphology.h_maxima(dist, h))
    labels = skseg.watershed(-dist, markers, mask=mask)
    # components that got no marker keep their own label
    missing, n = ndi.label(mask & (labels == 0))
    if n:
        labels = labels.copy()
        labels[missing > 0] = missing[missing > 0] + labels.max()
    return labels


def _classical_labels(h: np.ndarray, tissue: np.ndarray, d_px: float, p: SegParams,
                      min_px: float) -> np.ndarray:
    hs = ndi.gaussian_filter(h, max(0.7, d_px / 12.0))
    vals = hs[tissue]
    if vals.size < 100:
        return np.zeros(h.shape, np.int32)
    thr = max(float(filters.threshold_otsu(vals)) * p.threshold_scale, MIN_H_CONC)
    if p.adaptive:
        block = max(15, int(5 * d_px) | 1)
        local = filters.threshold_local(hs, block_size=block, method="gaussian")
        mask = (hs > 0.6 * thr) & (hs > local)
    else:
        mask = hs > thr
    mask &= tissue
    mask = ndi.binary_fill_holes(mask)                      # vesicular nuclei have pale centres
    r = int(0.12 * d_px)
    if r >= 1:
        mask = ndi.binary_opening(mask, structure=morphology.disk(r))
    mask = _remove_small(mask, max(4, int(0.3 * min_px)))
    if p.split_touching:
        return _split_touching(mask, d_px).astype(np.int32)
    return ndi.label(mask)[0].astype(np.int32)


# ------------------------------------------------------- cellpose (optional)
_CP_MODEL = None


def _cellpose_labels(h: np.ndarray, tissue: np.ndarray, d_px: float, p: SegParams) -> np.ndarray:
    """Cellpose on the hematoxylin channel (nuclei bright on dark, like DAPI).
    Works with Cellpose 2/3 (model 'nuclei') and 4 (generalist model)."""
    global _CP_MODEL
    from cellpose import models  # imported lazily: pulls in PyTorch

    if _CP_MODEL is None:
        try:
            _CP_MODEL = models.CellposeModel(gpu=False, model_type="nuclei")
        except Exception:
            _CP_MODEL = models.CellposeModel(gpu=False)
    lo, hi = np.percentile(h[tissue], (1, 99.5)) if tissue.any() else (0.0, 1.0)
    img = (np.clip((h - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    kwargs = dict(diameter=d_px, cellprob_threshold=p.cellprob_threshold, flow_threshold=0.4)
    try:
        masks = _CP_MODEL.eval(img, channels=[0, 0], **kwargs)[0]
    except TypeError:
        masks = _CP_MODEL.eval(img, **kwargs)[0]
    masks = np.asarray(masks, dtype=np.int32)
    masks[~tissue] = 0
    return masks


# ------------------------------------------------------------- measurements
def _filter_relabel(labels: np.ndarray, min_px: float, max_px: float) -> np.ndarray:
    n = int(labels.max())
    if n == 0:
        return labels.astype(np.int32)
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    keep = (areas >= min_px) & (areas <= max_px)
    keep[0] = False
    lut = np.where(keep, np.cumsum(keep), 0)
    return lut[labels].astype(np.int32)


def _contour(region, sx: float, sy: float, r0: int, c0: int) -> list[list[float]]:
    """Simplified outline (original-pixel coordinates) of one region."""
    minr, minc, _, _ = region.bbox
    padded = np.pad(region.image, 1).astype(float)
    contours = measure.find_contours(padded, 0.5)
    if not contours:
        return []
    c = measure.approximate_polygon(max(contours, key=len), tolerance=0.6)
    if len(c) > 1 and np.allclose(c[0], c[-1]):
        c = c[:-1]
    return [[round((x - 1 + minc + c0 + 0.5) * sx, 1), round((y - 1 + minr + r0 + 0.5) * sy, 1)]
            for y, x in c]


def _records(labels: np.ndarray, h_raw: np.ndarray, eff_um: float, sx: float, sy: float,
             offset: tuple[int, int] = (0, 0), full_shape: tuple[int, int] | None = None) -> list[dict]:
    """One dict per labelled nucleus. `offset`/`full_shape` let a window of the
    image be measured while coordinates and border flags refer to the full image."""
    n = int(labels.max())
    if n == 0:
        return []
    r0, c0 = offset
    fh, fw = full_shape or labels.shape
    means = ndi.mean(h_raw, labels, index=np.arange(1, n + 1))
    out = []
    for reg in measure.regionprops(labels):
        area_um2 = float(reg.area) * eff_um ** 2
        minr, minc, maxr, maxc = reg.bbox
        cy, cx = reg.centroid
        out.append({
            "id": int(reg.label),
            "cx": round((cx + c0 + 0.5) * sx, 1),
            "cy": round((cy + r0 + 0.5) * sy, 1),
            "area_um2": round(area_um2, 3),
            "perimeter_um": round(float(reg.perimeter) * eff_um, 3),
            "equiv_diameter_um": round(float(np.sqrt(4.0 * area_um2 / np.pi)), 3),
            "mean_h_od": round(float(means[reg.label - 1]), 4),
            "touches_border": bool(minr + r0 == 0 or minc + c0 == 0 or maxr + r0 >= fh or maxc + c0 >= fw),
            "source": "auto",
            "contour": _contour(reg, sx, sy, r0, c0),
        })
    return out


def summarize(nuclei: list[dict], tissue_area_mm2: float | None) -> dict:
    """Count, density (cells per mm² of TISSUE) and size summary."""
    n = len(nuclei)
    areas = np.array([x["area_um2"] for x in nuclei], float)
    return {
        "count": n,
        "density_per_mm2": (n / tissue_area_mm2) if tissue_area_mm2 else None,
        "mean_area_um2": float(areas.mean()) if n else None,
        "median_area_um2": float(np.median(areas)) if n else None,
        "mean_h_od": float(np.mean([x["mean_h_od"] for x in nuclei])) if n else None,
    }


# ------------------------------------------------------------ entry points
def segment_array(rgb: np.ndarray, eff_um: float, p: SegParams
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, list[str]]:
    """Segment one RGB array whose pixel size is `eff_um` µm.
    Returns (labels, tissue_mask, h_raw, engine_used, warnings)."""
    engine, warnings = resolve_engine(p.engine)
    d_px = p.diameter_um / eff_um
    if d_px < 6:
        warnings.append(f"Nuclei are only ~{d_px:.1f} px wide at this resolution; segmentation will be unreliable.")
    tissue = stain.tissue_mask(rgb, p.bg_od_threshold)
    h_raw = _h_channel(rgb)
    h_seg = _h_channel(stain.normalize_macenko(rgb)) if p.normalize == "macenko" else h_raw

    if engine == "cellpose":
        labels = _cellpose_labels(h_seg, tissue, d_px, p)
    else:
        min_px = p.min_area_um2 / eff_um ** 2
        labels = _classical_labels(h_seg, tissue, d_px, p, min_px)
    labels = _filter_relabel(labels, p.min_area_um2 / eff_um ** 2, p.max_area_um2 / eff_um ** 2)
    return labels, tissue, h_raw, engine, warnings


def segment_image(data: bytes, um_per_px: float, p: SegParams,
                  max_side: int = stain.ANALYSIS_MAX_SIDE) -> dict:
    """Segment an image file. Returns nuclei table (+ outlines), counts and settings."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    p.validate()
    rgb, ow, oh = load_analysis_rgb(data, max_side)
    sx, sy = ow / rgb.shape[1], oh / rgb.shape[0]
    eff_um = um_per_px * sx

    labels, tissue, h_raw, engine, warnings = segment_array(rgb, eff_um, p)
    nuclei = _records(labels, h_raw, eff_um, sx, sy)
    tissue_mm2 = float(tissue.sum()) * eff_um ** 2 / 1e6
    if tissue_mm2 == 0:
        warnings.append("No tissue detected (check the background sensitivity).")
    return {
        "width": ow, "height": oh, "um_per_px": um_per_px,
        "engine_requested": p.engine, "engine_used": engine, "warnings": warnings,
        "params": asdict(p),
        "analysis_scale": round(sx, 3),
        "tissue_area_mm2": tissue_mm2,
        "image_area_mm2": ow * oh * um_per_px ** 2 / 1e6,
        "nuclei": nuclei,
        "summary": summarize(nuclei, tissue_mm2),
    }


def segment_labels(data: bytes, um_per_px: float, p: SegParams,
                   max_side: int = stain.ANALYSIS_MAX_SIDE) -> np.ndarray:
    """The labelled mask itself (int32, 0 = background) at analysis resolution."""
    rgb, ow, _ = load_analysis_rgb(data, max_side)
    return segment_array(rgb, um_per_px * ow / rgb.shape[1], p.validate())[0]


def nucleus_at(data: bytes, x: float, y: float, um_per_px: float, p: SegParams,
               max_side: int = stain.ANALYSIS_MAX_SIDE) -> dict:
    """Outline ONE nucleus at a user click (x, y in original pixels), for adding
    missed nuclei. Region-grows from the click on the H channel (half-maximum
    threshold); falls back to a disc of the typical diameter if that fails."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    p.validate()
    rgb, ow, oh = load_analysis_rgb(data, max_side)
    ih, iw = rgb.shape[:2]
    if not (0 <= x < ow and 0 <= y < oh):
        raise ValueError("click is outside the image")
    sx, sy = ow / iw, oh / ih
    eff_um = um_per_px * sx
    d_px = p.diameter_um / eff_um
    cx, cy = min(iw - 1, int(x / sx)), min(ih - 1, int(y / sy))

    half = int(max(6, 2.0 * d_px))
    r0, r1 = max(0, cy - half), min(ih, cy + half + 1)
    c0, c1 = max(0, cx - half), min(iw, cx + half + 1)
    h_win = _h_channel(rgb[r0:r1, c0:c1])
    hs = ndi.gaussian_filter(h_win, max(0.7, d_px / 12.0))
    py, px = cy - r0, cx - c0

    expected = np.pi * (d_px / 2.0) ** 2
    comp = None
    pr = max(2, int(0.35 * d_px))
    peak = hs[max(0, py - pr):py + pr + 1, max(0, px - pr):px + pr + 1].max()
    bg = float(np.percentile(hs, 20))
    if peak - bg >= 0.05:
        mask = ndi.binary_fill_holes(hs > bg + 0.5 * (peak - bg))
        lab = _split_touching(mask, d_px) if p.split_touching else ndi.label(mask)[0]
        lid = lab[py, px]
        if lid == 0:                                    # click just outside: take the nearest region
            dist, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
            if dist[py, px] <= 0.6 * d_px:
                lid = lab[iy[py, px], ix[py, px]]
        if lid:
            cand = lab == lid
            if 0.25 * expected <= cand.sum() <= 4.0 * expected:
                comp = cand
    method = "region"
    if comp is None:                                    # fallback: disc of the typical diameter
        yy, xx = np.ogrid[:h_win.shape[0], :h_win.shape[1]]
        comp = (yy - py) ** 2 + (xx - px) ** 2 <= (d_px / 2.0) ** 2
        method = "disc"
    labels = comp.astype(np.int32)
    rec = _records(labels, h_win, eff_um, sx, sy, offset=(r0, c0), full_shape=(ih, iw))[0]
    rec.update({"source": "manual", "method": method})
    return rec
