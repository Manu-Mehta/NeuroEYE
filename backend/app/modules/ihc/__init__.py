"""DAB immunohistochemistry: colour deconvolution, positive area, H-score, positive cell count."""
import numpy as np
from skimage import color, measure, morphology

DEFAULTS = {"weak": 0.15, "moderate": 0.35, "strong": 0.6, "tissue_gray": 0.88, "min_cell_um2": 20.0}


def analyze(rgb: np.ndarray, mask: np.ndarray, um: float, p: dict) -> dict:
    p = {**DEFAULTS, **p}
    dab = color.rgb2hed(rgb)[..., 2]
    tissue = mask & (color.rgb2gray(rgb) < p["tissue_gray"])
    n = int(tissue.sum())
    values = dab[tissue]
    pos = tissue & (dab >= p["weak"])
    pct = lambda lo, hi=np.inf: 100 * float(((values >= lo) & (values < hi)).sum()) / n if n else 0.0
    min_px = max(int(p["min_cell_um2"] / um**2), 1)
    cells = measure.label(morphology.remove_small_objects(morphology.binary_opening(pos), min_px))
    count = int(cells.max())
    mm2 = n * um**2 / 1e6
    return {
        "tissue_area_mm2": mm2,
        "positive_area_pct": pct(p["weak"]),
        # area-based H-score (0-300)
        "h_score": pct(p["weak"], p["moderate"]) + 2 * pct(p["moderate"], p["strong"]) + 3 * pct(p["strong"]),
        "mean_dab_od": float(values.mean()) if n else 0.0,
        "positive_cell_count": count,
        "positive_cells_per_mm2": count / mm2 if mm2 else 0.0,
    }
