"""Step 14: agreement between automated results and a blinded expert's manual counts."""
import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def agreement(auto: list[float], manual: list[float]) -> dict:
    a, m = np.asarray(auto, float), np.asarray(manual, float)
    keep = np.isfinite(a) & np.isfinite(m)
    a, m = a[keep], m[keep]
    n = len(a)
    out = {"n": n, "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None,
           "bias": None, "loa_low": None, "loa_high": None,
           "points": [{"mean": float((x + y) / 2), "diff": float(x - y)} for x, y in zip(a, m)]}
    if n >= 2:
        d = a - m  # Bland-Altman: automated minus manual
        bias, sd = float(d.mean()), float(d.std(ddof=1))
        out.update(bias=bias, loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd)
    if n >= 3 and np.ptp(a) > 0 and np.ptp(m) > 0:
        r, p = stats.pearsonr(a, m)
        rho, ps = stats.spearmanr(a, m)
        out.update(pearson_r=float(r), pearson_p=float(p), spearman_rho=float(rho), spearman_p=float(ps))
    return out


def scores(tp: int, fp: int, fn: int) -> dict:
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}


def match_points(auto: list, manual: list, max_dist: float) -> dict:
    """One-to-one matching: as many pairs within max_dist as possible, then the closest."""
    tp = 0
    if auto and manual:
        dist = cdist(np.asarray(auto, float), np.asarray(manual, float))
        rows, cols = linear_sum_assignment(np.where(dist <= max_dist, dist, 1e9))
        tp = int((dist[rows, cols] <= max_dist).sum())
    return scores(tp, len(auto) - tp, len(manual) - tp)
