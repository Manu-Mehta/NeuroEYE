"""Step 4: H&E colour deconvolution and stain-intensity measurement.

Method (Ruifrok & Johnston): RGB -> optical density (OD) -> unmix with the
haematoxylin / eosin / residual stain vectors. "Hematoxylin OD" is the amount
of haematoxylin along its unit vector, in OD units (0 = none).

IMPORTANT for between-group comparisons: intensity metrics are always measured
on the RAW image. Stain normalisation (Macenko) removes batch effects but also
removes real intensity differences, so it is offered for previews and later for
segmentation only.
"""
import io
import base64

import numpy as np
from PIL import Image
from scipy import ndimage

# Ruifrok & Johnston stain vectors (rows: haematoxylin, eosin, residual).
_RAW = np.array([[0.65, 0.70, 0.29],
                 [0.07, 0.99, 0.11],
                 [0.27, 0.57, 0.78]])
STAIN_VECTORS = _RAW / np.linalg.norm(_RAW, axis=1, keepdims=True)
_INV = np.linalg.inv(STAIN_VECTORS)

DEFAULT_BG_OD = 0.15      # tissue if (OD_R + OD_G + OD_B) >= this
MIN_SPECK_PX = 50         # ignore tissue specks smaller than this
ANALYSIS_MAX_SIDE = 3000  # larger images are area-averaged down for analysis

# Macenko reference stain matrix / 99th-percentile concentrations (widely used defaults).
_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
_MAXC_REF = np.array([1.9705, 1.0308])


# ------------------------------------------------------------------ basics
def rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB -> optical density (log10), white (255) ~ 0."""
    return -np.log10((rgb.astype(np.float32) + 1.0) / 256.0)


def od_to_rgb(od: np.ndarray) -> np.ndarray:
    return np.clip(256.0 * np.power(10.0, -od) - 1.0, 0, 255).astype(np.uint8)


def separate_stains(rgb: np.ndarray) -> np.ndarray:
    """Return concentrations (H, E, residual) per pixel, clipped at 0. Shape (h, w, 3)."""
    conc = rgb_to_od(rgb) @ _INV.astype(np.float32)
    return np.clip(conc, 0, None)


def tissue_mask(rgb: np.ndarray, bg_od_threshold: float = DEFAULT_BG_OD) -> np.ndarray:
    """True where there is tissue (stain), False for empty glass / white background.
    Holes inside tissue (vacuoles, lumens) are deliberately kept as non-tissue."""
    mask = rgb_to_od(rgb).sum(axis=2) >= bg_od_threshold
    labels, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
        keep = np.concatenate(([False], sizes >= MIN_SPECK_PX))
        mask = keep[labels]
    return mask


# ----------------------------------------------------------- normalisation
def normalize_macenko(rgb: np.ndarray, alpha: float = 1.0, beta: float = 0.15,
                      max_fit_pixels: int = 200_000) -> np.ndarray:
    """Macenko stain normalisation to a fixed reference. Raises ValueError if the
    image has too little stained tissue to estimate the stain vectors."""
    io_ = 255.0
    od = -np.log((rgb.reshape(-1, 3).astype(np.float64) + 1.0) / io_)
    od_hat = od[~np.any(od < beta, axis=1)]
    if len(od_hat) < 100:
        raise ValueError("Not enough stained pixels to estimate stain vectors for normalisation.")
    if len(od_hat) > max_fit_pixels:
        idx = np.random.default_rng(0).choice(len(od_hat), max_fit_pixels, replace=False)
        od_fit = od_hat[idx]
    else:
        od_fit = od_hat

    _, eigvecs = np.linalg.eigh(np.cov(od_fit.T))
    plane = eigvecs[:, 1:3]
    that = od_fit @ plane
    phi = np.arctan2(that[:, 1], that[:, 0])
    v_min = plane @ np.array([np.cos(np.percentile(phi, alpha)), np.sin(np.percentile(phi, alpha))])
    v_max = plane @ np.array([np.cos(np.percentile(phi, 100 - alpha)), np.sin(np.percentile(phi, 100 - alpha))])
    he = np.stack((v_min, v_max), axis=1) if v_min[0] > v_max[0] else np.stack((v_max, v_min), axis=1)

    conc = np.linalg.pinv(he) @ od.T                       # (2, N)
    max_c = np.percentile(conc[:, ~np.any(od < beta, axis=1)], 99, axis=1)
    conc = conc / (max_c / _MAXC_REF)[:, None]
    out = io_ * np.exp(-(_HE_REF @ conc))
    return np.clip(out.T, 0, 255).astype(np.uint8).reshape(rgb.shape)


# ---------------------------------------------------------------- metrics
def _stats(values: np.ndarray) -> tuple[float, float, float]:
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(values.mean()), float(np.median(values)), float(values.std())


def compute_stain_metrics(rgb: np.ndarray, um_per_px: float | None = None,
                          bg_od_threshold: float = DEFAULT_BG_OD,
                          roi_mask: np.ndarray | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """Stain-intensity metrics over tissue pixels (optionally restricted to an ROI mask).

    `um_per_px` must refer to THIS array's pixels (see analyze_image for rescaling).
    Returns (metrics, tissue_mask, concentrations)."""
    conc = separate_stains(rgb)
    tissue = tissue_mask(rgb, bg_od_threshold)
    region = tissue if roi_mask is None else (tissue & roi_mask)
    n_region = int(region.sum())
    n_total = int(roi_mask.sum()) if roi_mask is not None else int(tissue.size)

    h_mean, h_med, h_sd = _stats(conc[..., 0][region])
    e_mean, e_med, e_sd = _stats(conc[..., 1][region])
    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    g_mean, _, g_sd = _stats(gray[region])

    metrics = {
        "tissue_fraction": n_region / n_total if n_total else float("nan"),
        "h_mean_od": h_mean, "h_median_od": h_med, "h_sd_od": h_sd,
        "e_mean_od": e_mean, "e_median_od": e_med, "e_sd_od": e_sd,
        "gray_mean": g_mean, "gray_sd": g_sd,
        "tissue_area_mm2": None, "h_iod_um2": None, "e_iod_um2": None,
    }
    if um_per_px:
        px_um2 = um_per_px ** 2
        metrics["tissue_area_mm2"] = n_region * px_um2 / 1e6
        # Integrated OD in OD·µm²: comparable between images of different pixel size.
        metrics["h_iod_um2"] = float(conc[..., 0][region].sum()) * px_um2
        metrics["e_iod_um2"] = float(conc[..., 1][region].sum()) * px_um2
    return metrics, tissue, conc


# ---------------------------------------------------------------- previews
def _png_data_url(arr: np.ndarray, max_side: int) -> str:
    im = Image.fromarray(arr)
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def stain_only_image(conc_channel: np.ndarray, stain_index: int) -> np.ndarray:
    """What the image would look like with only one stain present."""
    od = conc_channel[..., None] * STAIN_VECTORS[stain_index][None, None, :].astype(np.float32)
    return od_to_rgb(od)


def mask_overlay(rgb: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    bg = ~tissue
    out[bg] = (0.35 * out[bg] + 0.65 * np.array([229, 100, 107])).astype(np.uint8)  # non-tissue tinted red
    return out


def make_previews(rgb: np.ndarray, tissue: np.ndarray, conc: np.ndarray,
                  normalized: np.ndarray | None, max_side: int = 700) -> dict:
    previews = {
        "original": _png_data_url(rgb, max_side),
        "hematoxylin": _png_data_url(stain_only_image(conc[..., 0], 0), max_side),
        "eosin": _png_data_url(stain_only_image(conc[..., 1], 1), max_side),
        "tissue_mask": _png_data_url(mask_overlay(rgb, tissue), max_side),
    }
    if normalized is not None:
        previews["normalized"] = _png_data_url(normalized, max_side)
    return previews


# ------------------------------------------------------------ entry point
def analyze_image(img: Image.Image, um_per_px: float | None = None,
                  bg_od_threshold: float = DEFAULT_BG_OD, want_previews: bool = True,
                  normalize: str = "none", max_side: int = ANALYSIS_MAX_SIDE) -> dict:
    """Run stain analysis on a Pillow image. Very large images are area-averaged
    down to `max_side` first; the pixel size is rescaled so areas stay correct."""
    from app.io_utils import _to_rgb

    width, height = img.size
    rgb_img = _to_rgb(img)
    scale = max(1.0, max(width, height) / max_side)
    if scale > 1.0:
        rgb_img = rgb_img.resize((round(width / scale), round(height / scale)), Image.BOX)
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    eff_um = um_per_px * (width / rgb.shape[1]) if um_per_px else None

    metrics, tissue, conc = compute_stain_metrics(rgb, eff_um, bg_od_threshold)
    metrics.update({
        "um_per_px": um_per_px,
        "bg_od_threshold": bg_od_threshold,
        "analysis_scale": round(scale, 3),
        "analysis_width": int(rgb.shape[1]),
        "analysis_height": int(rgb.shape[0]),
        "measured_on": "raw",
    })
    result = {"metrics": metrics}
    if want_previews:
        normalized = normalize_macenko(rgb) if normalize == "macenko" else None
        result["previews"] = make_previews(rgb, tissue, conc, normalized)
    return result
