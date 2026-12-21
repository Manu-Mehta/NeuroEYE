"""Step 3: pixel size (µm per pixel) from a scale bar, reference image or manual entry.

All later measurements (areas, densities) are converted with these helpers, so
they are always expressed in µm, µm² and cells/mm².
"""
import io

import numpy as np
from PIL import Image

from app.io_utils import _to_uint8

UNIT_TO_UM = {"nm": 1e-3, "um": 1.0, "µm": 1.0, "mm": 1e3}


def um_per_pixel(pixel_length: float, real_length: float, unit: str = "µm") -> float:
    """µm per pixel from a line of `pixel_length` px that spans `real_length` `unit`."""
    if pixel_length <= 0:
        raise ValueError("pixel_length must be > 0")
    if real_length <= 0:
        raise ValueError("real_length must be > 0")
    if unit not in UNIT_TO_UM:
        raise ValueError(f"unknown unit '{unit}'")
    return real_length * UNIT_TO_UM[unit] / pixel_length


def is_plausible(um_per_px: float) -> bool:
    """Typical light-microscopy pixel sizes are ~0.05-5 µm/px; flag anything wildly off."""
    return 0.01 <= um_per_px <= 20.0


def area_um2(area_px: float, um_per_px: float) -> float:
    return area_px * um_per_px ** 2


def area_mm2(area_px: float, um_per_px: float) -> float:
    return area_um2(area_px, um_per_px) / 1e6


# ---------------------------------------------------------------- detection
def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], row, [False])).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _bars_in_mask(mask: np.ndarray, min_len: int, max_len: int, max_thick: int, polarity: str) -> list[dict]:
    """Group horizontal runs on consecutive rows into thin, bar-shaped objects."""
    open_bars: list[dict] = []
    bars: list[dict] = []
    for r in range(mask.shape[0]):
        runs = [(s, e) for s, e in _row_runs(mask[r]) if min_len <= e - s <= max_len]
        used: set[int] = set()
        still_open = []
        for b in open_bars:
            match = None
            for i, (s, e) in enumerate(runs):
                if i not in used and abs(s - b["s"]) <= 2 and abs(e - b["e"]) <= 2:
                    match = i
                    break
            if match is None:
                bars.append(b)
            else:
                used.add(match)
                b["bottom"] = r
                still_open.append(b)
        for i, (s, e) in enumerate(runs):
            if i not in used:
                still_open.append({"s": s, "e": e, "top": r, "bottom": r})
        open_bars = still_open
    bars += open_bars

    h = mask.shape[0]
    out = []
    for b in bars:
        thick = b["bottom"] - b["top"] + 1
        if thick < 2 or thick > max_thick:
            continue
        s, e = b["s"], b["e"]
        above = float(mask[b["top"] - 3:b["top"], s:e].mean()) if b["top"] >= 3 else 0.0
        below = float(mask[b["bottom"] + 1:b["bottom"] + 4, s:e].mean()) if b["bottom"] + 1 < h else 0.0
        if above > 0.5 or below > 0.5:      # part of a larger blob, not an isolated bar
            continue
        out.append({
            "s": s, "e": e,
            "y_mid": (b["top"] + b["bottom"]) / 2.0,
            "thickness_px": thick,
            "polarity": polarity,
            "confidence": round(1.0 - max(above, below), 2),
        })
    return out


def detect_scale_bar(data: bytes, bottom_fraction: float = 0.3, max_candidates: int = 3) -> list[dict]:
    """Suggest scale-bar candidates in the bottom part of the image.

    This is a heuristic: it looks for thin, isolated, high-contrast horizontal
    bars. Results are SUGGESTIONS in original-image pixel coordinates; the user
    must confirm the line and type the label value.
    """
    img = Image.open(io.BytesIO(data))
    width, height = img.size
    y0 = int(height * (1.0 - bottom_fraction))
    arr = np.array(img.crop((0, y0, width, height)))
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2).astype(arr.dtype)
    arr = _to_uint8(arr)

    min_len = max(20, int(0.02 * width))
    max_len = int(0.5 * width)
    max_thick = max(8, int(0.04 * height))

    found: list[dict] = []
    for polarity, mask in (("dark", arr <= 40), ("bright", arr >= 215)):
        found += _bars_in_mask(mask, min_len, max_len, max_thick, polarity)

    found.sort(key=lambda b: (b["confidence"], b["e"] - b["s"]), reverse=True)
    return [
        {
            "x1": b["s"], "y1": y0 + b["y_mid"], "x2": b["e"], "y2": y0 + b["y_mid"],
            "length_px": b["e"] - b["s"],
            "thickness_px": b["thickness_px"],
            "polarity": b["polarity"],
            "confidence": b["confidence"],
        }
        for b in found[:max_candidates]
    ]
