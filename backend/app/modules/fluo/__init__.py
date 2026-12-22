"""Fluorescence: background subtraction, mean intensity, CTCF, colocalization."""
import numpy as np

CHANNELS = ("red", "green", "blue")


def analyze(img: np.ndarray, mask: np.ndarray, um: float, p: dict) -> dict:
    """img is (h, w) or (h, w, 3) in raw grey levels. p["background"] is a fixed level;
    if it is missing, the image's p["percentile"] is used."""
    planes = {"gray": img} if img.ndim == 2 else {c: img[..., i] for i, c in enumerate(CHANNELS)}
    area = int(mask.sum())
    out: dict = {"area_um2": area * um**2}
    signal = {}
    for name, plane in planes.items():
        x = plane.astype(float)
        bg = p.get("background")
        bg = float(np.percentile(x, p.get("percentile", 5))) if bg is None else float(bg)
        inside = x[mask]
        out[f"{name}_background"] = bg
        out[f"{name}_mfi"] = float(np.clip(inside - bg, 0, None).mean()) if area else 0.0
        out[f"{name}_ctcf"] = float(inside.sum() - area * bg)
        signal[name] = np.clip(inside - bg, 0, None)
    pair = p.get("coloc")
    if pair and all(c in signal for c in pair):
        a, b = signal[pair[0]], signal[pair[1]]
        ok = a.size > 1 and a.std() > 0 and b.std() > 0
        out["pearson_r"] = float(np.corrcoef(a, b)[0, 1]) if ok else None
        out["manders_m1"] = float(a[b > 0].sum() / a.sum()) if a.sum() else None
        out["manders_m2"] = float(b[a > 0].sum() / b.sum()) if b.sum() else None
    return out
