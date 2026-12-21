import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.modules.he.calibration import area_mm2, area_um2, detect_scale_bar, is_plausible, um_per_pixel

client = TestClient(app)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def test_um_per_pixel_units():
    assert um_per_pixel(200, 100, "µm") == pytest.approx(0.5)
    assert um_per_pixel(500, 1, "mm") == pytest.approx(2.0)
    assert um_per_pixel(1000, 50_000, "nm") == pytest.approx(0.05)
    with pytest.raises(ValueError):
        um_per_pixel(0, 100)


def test_area_conversion():
    assert area_um2(100, 0.5) == pytest.approx(25.0)
    assert area_mm2(4_000_000, 0.5) == pytest.approx(1.0)


def test_plausibility():
    assert is_plausible(0.325) and not is_plausible(500)


def test_detect_dark_bar_on_white():
    img = np.full((800, 1200, 3), 255, np.uint8)
    img[740:746, 900:1100] = 0
    c = detect_scale_bar(_png(img))
    assert c and abs(c[0]["length_px"] - 200) <= 2
    assert abs(c[0]["y1"] - 742.5) <= 2


def test_detect_white_bar_on_dark():
    img = np.full((800, 1200, 3), 20, np.uint8)
    img[740:746, 900:1100] = 255
    c = detect_scale_bar(_png(img))
    assert c and abs(c[0]["length_px"] - 200) <= 2 and c[0]["polarity"] == "bright"


def test_detect_nothing_on_blank():
    assert detect_scale_bar(_png(np.full((400, 600, 3), 255, np.uint8))) == []


def test_detect_endpoint_and_preview_endpoint():
    img = np.full((800, 1200, 3), 255, np.uint8)
    img[740:746, 900:1100] = 0
    r = client.post("/calibration/detect-scale-bar", files={"file": ("a.png", _png(img), "image/png")})
    assert r.status_code == 200 and r.json()["candidates"]

    big = np.zeros((3000, 4000, 3), np.uint8)
    r = client.post("/images/preview", files={"file": ("b.png", _png(big), "image/png")}, data={"max_size": "1000"})
    assert r.status_code == 200
    assert r.headers["X-Original-Width"] == "4000" and r.headers["X-Original-Height"] == "3000"
    assert max(Image.open(io.BytesIO(r.content)).size) == 1000
