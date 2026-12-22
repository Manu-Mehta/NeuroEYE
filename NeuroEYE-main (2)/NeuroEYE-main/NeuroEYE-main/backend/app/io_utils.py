"""Image loading helpers (Steps 2-3) and, later, CSV export helpers (Step 13)."""
import base64
import io

import numpy as np
from PIL import Image

# Whole-slide scans can be huge; refuse anything beyond ~300 megapixels.
Image.MAX_IMAGE_PIXELS = 300_000_000


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale 16-bit / float data to 8-bit for preview purposes only."""
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float64)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _to_rgb(img: Image.Image) -> Image.Image:
    """8-bit RGB copy of any Pillow image (handles 16-bit, float, CMYK ...)."""
    if img.mode in ("RGB", "RGBA", "L", "LA", "P"):
        return img.convert("RGB")
    return Image.fromarray(_to_uint8(np.array(img))).convert("RGB")


def inspect_image(data: bytes, thumb_size: int = 256) -> dict:
    """Return pixel size, format and a small PNG thumbnail (as a data URL)."""
    img = Image.open(io.BytesIO(data))
    width, height = img.size
    fmt = img.format or "unknown"
    mode = img.mode

    thumb = _to_rgb(img)
    thumb.thumbnail((thumb_size, thumb_size))
    buf = io.BytesIO()
    thumb.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "width": width,
        "height": height,
        "format": fmt,
        "mode": mode,
        "thumbnail": f"data:image/png;base64,{b64}",
    }


def make_preview(data: bytes, max_size: int = 2000) -> tuple[bytes, int, int]:
    """Browser-displayable PNG (downscaled if larger than max_size) plus the
    ORIGINAL pixel size, so measurements made on the preview can be converted
    back to original pixels."""
    img = Image.open(io.BytesIO(data))
    width, height = img.size
    rgb = _to_rgb(img)
    if max(width, height) > max_size:
        rgb.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, "PNG")
    return buf.getvalue(), width, height
