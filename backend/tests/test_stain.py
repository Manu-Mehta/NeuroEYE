import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.modules.he import stain

client = TestClient(app)


def _synthetic(h_conc, e_conc, size=(200, 200), bg=True):
    """Build an RGB image from known H and E concentrations."""
    od = h_conc * stain.STAIN_VECTORS[0] + e_conc * stain.STAIN_VECTORS[1]
    img = np.broadcast_to(stain.od_to_rgb(od.astype(np.float32)), (*size, 3)).copy()
    if bg:
        img[:, : size[1] // 2] = 255       # left half: empty glass
    return img


def test_deconvolution_recovers_known_concentrations():
    img = _synthetic(0.8, 0.4)
    conc = stain.separate_stains(img)
    tissue = img.sum(axis=2) < 3 * 255
    assert conc[..., 0][tissue].mean() == pytest.approx(0.8, abs=0.05)
    assert conc[..., 1][tissue].mean() == pytest.approx(0.4, abs=0.05)


def test_tissue_mask_and_area():
    img = _synthetic(0.6, 0.3)
    m, tissue, _ = stain.compute_stain_metrics(img, um_per_px=0.5)
    assert m["tissue_fraction"] == pytest.approx(0.5, abs=0.01)
    assert m["tissue_area_mm2"] == pytest.approx(100 * 200 * 0.25 / 1e6, rel=0.01)
    assert m["h_iod_um2"] == pytest.approx(m["h_mean_od"] * 100 * 200 * 0.25, rel=0.01)


def test_stronger_stain_gives_higher_intensity():
    weak = stain.compute_stain_metrics(_synthetic(0.3, 0.3))[0]
    strong = stain.compute_stain_metrics(_synthetic(0.9, 0.3))[0]
    assert strong["h_mean_od"] > weak["h_mean_od"] * 2
    assert strong["e_mean_od"] == pytest.approx(weak["e_mean_od"], abs=0.05)


def test_roi_mask_restricts_measurement():
    img = _synthetic(0.7, 0.3, bg=False)
    img[:, 100:] = _synthetic(0.2, 0.3, bg=False)[:, 100:]
    roi = np.zeros(img.shape[:2], bool)
    roi[:, 100:] = True
    inside = stain.compute_stain_metrics(img, roi_mask=roi)[0]
    outside = stain.compute_stain_metrics(img, roi_mask=~roi)[0]
    assert inside["h_mean_od"] < outside["h_mean_od"]


def test_downscaling_keeps_area_correct():
    img = Image.fromarray(_synthetic(0.6, 0.3, size=(400, 400)))
    full = stain.analyze_image(img, 0.5, want_previews=False, max_side=10_000)["metrics"]
    small = stain.analyze_image(img, 0.5, want_previews=False, max_side=100)["metrics"]
    assert small["analysis_scale"] == pytest.approx(4.0)
    assert small["tissue_area_mm2"] == pytest.approx(full["tissue_area_mm2"], rel=0.05)


def test_macenko_reduces_stain_intensity_differences():
    rng = np.random.default_rng(1)
    h = rng.uniform(0.2, 1.0, (120, 120))
    e = rng.uniform(0.2, 0.8, (120, 120))

    def make(scale):
        od = (h * scale)[..., None] * stain.STAIN_VECTORS[0] + (e * scale)[..., None] * stain.STAIN_VECTORS[1]
        return stain.od_to_rgb(od.astype(np.float32))

    a, b = make(1.0), make(0.6)
    na, nb = stain.normalize_macenko(a), stain.normalize_macenko(b)
    raw_diff = abs(a.mean() - b.mean())
    norm_diff = abs(na.mean() - nb.mean())
    assert norm_diff < raw_diff * 0.5


def test_macenko_rejects_blank_image():
    with pytest.raises(ValueError):
        stain.normalize_macenko(np.full((50, 50, 3), 255, np.uint8))


def test_endpoint_returns_metrics_and_previews():
    buf = io.BytesIO()
    Image.fromarray(_synthetic(0.7, 0.4)).save(buf, "PNG")
    r = client.post(
        "/he/stain-analyze",
        files={"file": ("a.png", buf.getvalue(), "image/png")},
        data={"um_per_px": "0.5", "previews": "true", "normalize": "none"},
    )
    assert r.status_code == 200
    j = r.json()
    assert j["metrics"]["measured_on"] == "raw"
    assert set(j["previews"]) >= {"original", "hematoxylin", "eosin", "tissue_mask"}


def test_endpoint_validation():
    r = client.post("/he/stain-analyze", files={"file": ("a.png", b"junk", "image/png")})
    assert r.status_code == 422
