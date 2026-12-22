import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules import validation as V
from app.modules.he.calibration import area_mm2, area_um2, um_per_pixel
from app.modules.stats import tests as T


def test_known_scale_and_area():
    um = um_per_pixel(200, 100)
    assert um == pytest.approx(0.5)
    assert area_um2(100, um) == pytest.approx(25)
    assert area_mm2(4_000_000, um) == pytest.approx(1.0)


def test_agreement_constant_offset():
    r = V.agreement([11, 21, 31, 41], [10, 20, 30, 40])
    assert r["pearson_r"] == pytest.approx(1) and r["spearman_rho"] == pytest.approx(1)
    assert r["bias"] == r["loa_low"] == r["loa_high"] == pytest.approx(1)


def test_matching_is_one_to_one():
    r = V.match_points([(0, 0), (1, 0), (50, 50)], [(0, 0), (100, 100)], 5)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 1)


def test_statistics_on_synthetic_groups():
    rows = [{"group": g, "animal": f"{g}{i}", "y": base + i} for g, base in (("A", 10), ("B", 30)) for i in range(5)]
    r = T.analyze_parameter(pd.DataFrame(rows), "y", "group", "animal", None, None, ["A", "B"], None, "holm")
    assert r["p"] < 0.001


def test_endpoint():
    body = {"detection": [{"file_name": "a", "auto": [[0, 0]], "manual": [[1, 1]], "max_dist_px": 5}]}
    res = TestClient(app).post("/validation/analyze", json=body)
    assert res.json()["detection"]["overall"]["f1"] == 1
