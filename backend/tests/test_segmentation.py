import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.modules.he import segmentation as seg
from app.modules.he import stain

client = TestClient(app)
UM = 0.5                      # µm per pixel
D_PX = 16                     # 16 px = 8 µm nuclei -> area ~ 50.3 µm²
AREA_UM2 = np.pi * (D_PX * UM / 2) ** 2


def _image(centers, radii=None, h=0.9, size=(300, 300), e=0.25, seed=0):
    """Pink eosin background with dark hematoxylin discs at known positions."""
    H, W = size
    radii = radii or [D_PX / 2] * len(centers)
    yy, xx = np.mgrid[:H, :W]
    conc_h = np.zeros(size, np.float32)
    for (cx, cy), r in zip(centers, radii):
        conc_h = np.maximum(conc_h, ((xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2) * h)
    od = (conc_h[..., None] * stain.STAIN_VECTORS[0] + e * stain.STAIN_VECTORS[1]).astype(np.float32)
    rgb = stain.od_to_rgb(od).astype(np.float32)
    rgb += np.random.default_rng(seed).normal(0, 2.0, rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


SEP = [(50, 50), (150, 60), (240, 70), (60, 160), (160, 170), (250, 180), (70, 250), (170, 260)]


def test_counts_separated_nuclei_with_correct_size_and_position():
    out = seg.segment_image(_png(_image(SEP)), UM, seg.SegParams())
    assert out["engine_used"] == "classical"
    assert out["summary"]["count"] == len(SEP)
    found = sorted((n["cx"], n["cy"]) for n in out["nuclei"])
    for (fx, fy), (tx, ty) in zip(found, sorted(SEP)):
        assert abs(fx - tx) < 1.5 and abs(fy - ty) < 1.5
    for n in out["nuclei"]:
        assert n["area_um2"] == pytest.approx(AREA_UM2, rel=0.15)
        assert n["equiv_diameter_um"] == pytest.approx(8.0, rel=0.1)
        assert n["perimeter_um"] > 0 and n["mean_h_od"] > 0.5
        assert len(n["contour"]) >= 6 and not n["touches_border"]


def test_touching_nuclei_are_split_only_when_requested():
    arr = _png(_image([(100, 100), (116, 100)]))          # centres 16 px apart: touching
    split = seg.segment_image(arr, UM, seg.SegParams(split_touching=True))
    merged = seg.segment_image(arr, UM, seg.SegParams(split_touching=False))
    assert split["summary"]["count"] == 2
    assert merged["summary"]["count"] == 1


def test_area_filter_removes_debris_and_clumps():
    img = _image(SEP[:3] + [(60, 250), (200, 230)], radii=[8, 8, 8, 2, 30])   # 2 px speck, 30 px blob
    out = seg.segment_image(_png(img), UM, seg.SegParams(min_area_um2=10, max_area_um2=150, split_touching=False))
    assert out["summary"]["count"] == 3
    out_all = seg.segment_image(_png(img), UM, seg.SegParams(min_area_um2=1, max_area_um2=2000, split_touching=False))
    assert out_all["summary"]["count"] == 5


def test_darker_nucleus_has_higher_mean_h_od():
    img = _image([(60, 60)], h=0.5)
    img2 = _image([(60, 60)], h=1.1)
    a = seg.segment_image(_png(img), UM, seg.SegParams())["nuclei"][0]["mean_h_od"]
    b = seg.segment_image(_png(img2), UM, seg.SegParams())["nuclei"][0]["mean_h_od"]
    assert b > a * 1.5


def test_empty_glass_gives_zero_nuclei():
    out = seg.segment_image(_png(np.full((200, 200, 3), 255, np.uint8)), UM, seg.SegParams())
    assert out["summary"]["count"] == 0
    assert out["tissue_area_mm2"] == 0
    assert out["warnings"]


def test_border_nucleus_is_flagged():
    out = seg.segment_image(_png(_image([(3, 100), (150, 150)], size=(300, 300))), UM, seg.SegParams(min_area_um2=5))
    flags = {round(n["cx"] / 100): n["touches_border"] for n in out["nuclei"]}
    assert flags[0] is True and flags[2] is False


def test_density_uses_tissue_area():
    img = _image(SEP)
    img[:, :150] = 255                                    # left half is empty glass -> excluded
    out = seg.segment_image(_png(img), UM, seg.SegParams())
    expected_tissue = 300 * 150 * UM ** 2 / 1e6
    assert out["tissue_area_mm2"] == pytest.approx(expected_tissue, rel=0.05)
    assert out["summary"]["density_per_mm2"] == pytest.approx(out["summary"]["count"] / out["tissue_area_mm2"])


def test_large_image_is_downscaled_but_units_stay_correct():
    img = _image(SEP)
    out = seg.segment_image(_png(img), UM, seg.SegParams(), max_side=150)   # analysed at half size
    assert out["analysis_scale"] == 2.0
    assert out["summary"]["count"] == len(SEP)
    assert out["nuclei"][0]["area_um2"] == pytest.approx(AREA_UM2, rel=0.25)
    assert max(n["cx"] for n in out["nuclei"]) > 200        # coordinates are in ORIGINAL pixels


def test_cellpose_request_falls_back_when_not_installed(monkeypatch):
    monkeypatch.setattr(seg, "cellpose_available", lambda: False)
    out = seg.segment_image(_png(_image(SEP[:2])), UM, seg.SegParams(engine="cellpose"))
    assert out["engine_used"] == "classical"
    assert any("Cellpose" in w for w in out["warnings"])


def test_labelled_mask_matches_table():
    labels = seg.segment_labels(_png(_image(SEP)), UM, seg.SegParams())
    assert labels.max() == len(SEP) and labels.dtype == np.int32


def test_macenko_option_runs_and_still_counts():
    out = seg.segment_image(_png(_image(SEP, e=0.3)), UM, seg.SegParams(normalize="macenko"))
    assert out["summary"]["count"] == len(SEP)


def test_adaptive_threshold_option_counts():
    out = seg.segment_image(_png(_image(SEP)), UM, seg.SegParams(adaptive=True))
    assert out["summary"]["count"] == len(SEP)


# ---------------------------------------------------------- manual add
def test_nucleus_at_outlines_a_missed_nucleus():
    data = _png(_image([(100, 100)]))
    n = seg.nucleus_at(data, 101, 99, UM, seg.SegParams())
    assert n["source"] == "manual" and n["method"] == "region"
    assert n["area_um2"] == pytest.approx(AREA_UM2, rel=0.2)
    assert abs(n["cx"] - 100) < 2 and abs(n["cy"] - 100) < 2


def test_nucleus_at_empty_spot_uses_disc_fallback():
    data = _png(_image([(100, 100)]))
    n = seg.nucleus_at(data, 220, 220, UM, seg.SegParams())
    assert n["method"] == "disc"
    assert n["area_um2"] == pytest.approx(AREA_UM2, rel=0.2)


def test_nucleus_at_splits_from_touching_neighbour():
    data = _png(_image([(100, 100), (116, 100)]))
    n = seg.nucleus_at(data, 100, 100, UM, seg.SegParams())
    assert n["area_um2"] < 1.5 * AREA_UM2 and n["cx"] < 108


def test_nucleus_at_rejects_click_outside_image():
    with pytest.raises(ValueError):
        seg.nucleus_at(_png(_image([(100, 100)])), 999, 5, UM, seg.SegParams())


# ---------------------------------------------------------------- API
def _post(path, arr, **data):
    return client.post(path, files={"file": ("a.png", _png(arr), "image/png")}, data=data)


def test_api_segment():
    r = _post("/he/segment", _image(SEP), um_per_px="0.5")
    assert r.status_code == 200
    j = r.json()
    assert j["summary"]["count"] == len(SEP) and len(j["nuclei"]) == len(SEP)
    assert j["width"] == 300 and j["height"] == 300
    xs = [p[0] for n in j["nuclei"] for p in n["contour"]]
    assert 0 <= min(xs) and max(xs) <= 300


def test_api_segment_blocks_uncalibrated_and_bad_params():
    assert _post("/he/segment", _image(SEP)).status_code == 422                          # no um_per_px
    assert _post("/he/segment", _image(SEP), um_per_px="0").status_code == 422
    assert _post("/he/segment", _image(SEP), um_per_px="0.5", min_area_um2="500", max_area_um2="100").status_code == 422
    assert _post("/he/segment", _image(SEP), um_per_px="0.5", engine="bogus").status_code == 422


def test_api_segment_garbage_file():
    r = client.post("/he/segment", files={"file": ("x.png", b"nope", "image/png")}, data={"um_per_px": "0.5"})
    assert r.status_code == 422


def test_api_nucleus_at_and_engines():
    r = _post("/he/nucleus-at", _image([(100, 100)]), x="100", y="100", um_per_px="0.5")
    assert r.status_code == 200 and r.json()["source"] == "manual"
    assert _post("/he/nucleus-at", _image([(100, 100)]), x="900", y="100", um_per_px="0.5").status_code == 422
    e = client.get("/he/segmentation-engines").json()
    assert e["classical"] is True and e["default"] in ("classical", "cellpose")
