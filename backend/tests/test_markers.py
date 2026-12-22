import numpy as np
import pytest

from app.modules import fluo, ihc


def test_fluo_ctcf_and_coloc():
    img = np.full((10, 10, 3), 10, np.uint8)
    img[:5, :, 0] = img[:5, :, 1] = 110
    r = fluo.analyze(img, np.ones((10, 10), bool), 0.5, {"background": 10, "coloc": ["red", "green"]})
    assert r["red_mfi"] == pytest.approx(50)
    assert r["red_ctcf"] == pytest.approx(5000)
    assert r["pearson_r"] == pytest.approx(1) and r["manders_m1"] == pytest.approx(1)


def test_ihc_brown_half():
    img = np.full((100, 100, 3), 200, np.uint8)
    img[:, :50] = (110, 70, 40)
    r = ihc.analyze(img, np.ones((100, 100), bool), 1.0, {})
    assert r["positive_area_pct"] == pytest.approx(50, abs=1)
    assert r["positive_cell_count"] == 1
