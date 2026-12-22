import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.modules.he import morphology as mo
from app.modules.he import neurons as nr
from app.modules.he import segmentation as seg
from app.modules.he import stain

client = TestClient(app)
UM = 0.5


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def sector(r0, r1, a0=0.2, a1=2.2, cx=500, cy=500, n=60):
    ang = np.linspace(a0, a1, n)
    return ([(cx + r1 * np.cos(a), cy + r1 * np.sin(a)) for a in ang]
            + [(cx + r0 * np.cos(a), cy + r0 * np.sin(a)) for a in ang[::-1]])


def row(i, cx, cy, **kw):
    base = dict(id=i, cx=cx, cy=cy, touches_border=False, area_um2=50.0, perimeter_um=26.0, circularity=0.95,
                solidity=0.97, aspect_ratio=1.2, eccentricity=0.4)
    return {**base, **kw}


# ------------------------------------------------------------ descriptive stats
def test_describe_ignores_missing_and_handles_empty():
    d = mo.describe([1, 2, 3, 4, None, float("nan")])
    assert d["n"] == 4 and d["mean"] == 2.5 and d["median"] == 2.5 and d["min"] == 1 and d["max"] == 4
    assert d["sd"] == pytest.approx(1.291, abs=1e-3) and d["sem"] == pytest.approx(0.6455, abs=1e-3)
    e = mo.describe([])
    assert e["n"] == 0 and e["mean"] is None
    assert mo.describe([5.0])["sd"] is None


def test_histogram_fixed_bins_and_clipping():
    h = mo.histogram([1, 5, 12, 999, -4], "area_um2")           # 30 bins over 0-300
    assert len(h["edges"]) == 31 and sum(h["counts"]) == 5 and h["n"] == 5 and h["n_clipped"] == 2
    assert h["counts"][0] == 3 and h["counts"][-1] == 1         # -4, 1, 5 in the first bin; 999 clipped into the last
    assert mo.histogram([], "circularity")["n"] == 0


def test_nn_distances_known_points():
    d = mo.nn_distances(np.array([[0, 0], [3, 4], [100, 100]], float))
    assert d[0] == pytest.approx(5) and d[1] == pytest.approx(5) and d[2] == pytest.approx(math.hypot(97, 96))
    assert np.isnan(mo.nn_distances(np.array([[1.0, 1.0]]))[0])


# -------------------------------------------------------------- summary
def test_summary_statistics_ratio_and_crowding():
    rows = [row(i, 100 + 40 * i, 100, area_um2=40.0 + 10 * i) for i in range(5)]     # 80 px apart? -> 40 px = 20 um apart
    s = mo.morphology_summary(rows, UM, 0.01)                                         # tissue 0.01 mm2 = 10,000 um2
    assert s["n_total"] == 5 and s["n_used"] == 5
    assert s["stats"]["area_um2"]["mean"] == 60 and s["stats"]["area_um2"]["median"] == 60
    assert s["nuclear_area_um2"] == 300 and s["nuclear_area_ratio_pct"] == pytest.approx(3.0)
    assert s["nn"]["mean"] == pytest.approx(20.0) and s["nn"]["median"] == pytest.approx(20.0)
    # Clark-Evans: expected = 0.5/sqrt(5/10000) = 22.36 um -> R = 20/22.36
    assert s["nn"]["clark_evans_r"] == pytest.approx(20.0 / (0.5 / math.sqrt(5 / 10000)), abs=1e-3)
    assert s["nn"]["density_per_mm2"] == pytest.approx(500.0)
    assert set(s["nn_by_id"]) == {"0", "1", "2", "3", "4"} and all(v == pytest.approx(20.0) for v in s["nn_by_id"].values())
    assert set(s["distributions"]) == set(mo.FEATURES) | {"nn_distance_um"}


def test_clark_evans_distinguishes_clustered_from_dispersed():
    rng = np.random.default_rng(0)
    side_px = 2000                                                                     # 1000 um square
    area_mm2 = (side_px * UM) ** 2 / 1e6
    grid = [row(i * 20 + j, 50 + i * 100, 50 + j * 100) for i in range(20) for j in range(20)]       # regular lattice
    clustered = [row(k, 500 + rng.normal(0, 60), 500 + rng.normal(0, 60)) for k in range(400)]
    rand = [row(k, rng.uniform(0, side_px), rng.uniform(0, side_px)) for k in range(400)]
    r = {name: mo.morphology_summary(rows, UM, area_mm2, exclude_border=False)["nn"]["clark_evans_r"]
         for name, rows in (("grid", grid), ("clustered", clustered), ("random", rand))}
    assert r["grid"] > 1.8 and r["clustered"] < 0.5 and 0.8 < r["random"] < 1.2


def test_exclude_border_nuclei_from_statistics_but_not_from_area_ratio():
    rows = [row(1, 100, 100), row(2, 200, 100), row(3, 300, 100, touches_border=True, area_um2=500.0, circularity=0.2)]
    with_b = mo.morphology_summary(rows, UM, 0.01, exclude_border=False)
    without = mo.morphology_summary(rows, UM, 0.01, exclude_border=True)
    assert with_b["n_used"] == 3 and without["n_used"] == 2 and without["n_excluded_border"] == 1
    assert without["stats"]["area_um2"]["mean"] == 50 and with_b["stats"]["area_um2"]["mean"] > 100
    assert without["stats"]["circularity"]["mean"] == 0.95
    assert without["nuclear_area_um2"] == with_b["nuclear_area_um2"] == 600               # edge-cut nuclei still cover tissue


def test_summary_edge_cases():
    assert mo.morphology_summary([], UM, 0.01)["nn"] is None
    one = mo.morphology_summary([row(1, 10, 10)], UM, 0.01)
    assert one["nn"] is None and one["stats"]["area_um2"]["n"] == 1
    none_area = mo.morphology_summary([row(1, 10, 10, area_um2=None), row(2, 50, 50)], UM, None)
    assert none_area["nuclear_area_ratio_pct"] is None and none_area["stats"]["area_um2"]["n"] == 1
    with pytest.raises(ValueError):
        mo.morphology_summary([], 0, 0.01)


# -------------------------------------------------------------- new features
def test_features_now_include_perimeter_and_aspect_ratio():
    yy, xx = np.mgrid[:300, :300]
    h = np.maximum(np.clip((12 - np.hypot(xx - 80, yy - 80)) / 1.5 + 0.5, 0, 1),                 # round
                   np.clip((1 - np.hypot((xx - 200) / 30, (yy - 200) / 10)) * 10 + 0.5, 0, 1)) * 0.9   # 3:1 ellipse
    od = h[..., None] * stain.STAIN_VECTORS[0] + 0.25 * stain.STAIN_VECTORS[1]
    data = png(stain.od_to_rgb(od.astype(np.float32)))
    out = seg.segment_image(data, UM, seg.SegParams(threshold_scale=0.6, diameter_um=8))
    rows, _, _ = nr.compute_features(data, UM, out["nuclei"])
    byx = {round(n["cx"] / 100): r for n, r in zip(out["nuclei"], rows)}
    round_, ellipse = byx[1], byx[2]
    assert round_["aspect_ratio"] == pytest.approx(1.0, abs=0.12) and ellipse["aspect_ratio"] == pytest.approx(3.0, rel=0.15)
    assert round_["perimeter_um"] == pytest.approx(2 * math.pi * 12 * UM, rel=0.1)
    assert ellipse["eccentricity"] > 0.9 > round_["eccentricity"]


# ------------------------------------------------------------ cell-free area
def tissue_with_vacuoles():
    S = 400
    od = np.full((S, S), 0.5, np.float32)                                   # tissue everywhere ...
    yy, xx = np.mgrid[:S, :S]
    od[(xx - 100) ** 2 + (yy - 100) ** 2 <= 20 ** 2] = 0.0                  # vacuole, r=20 px = 10 um -> 314 um2
    od[(xx - 250) ** 2 + (yy - 120) ** 2 <= 10 ** 2] = 0.0                  # vacuole, r=10 px = 5 um -> 78.5 um2
    od[(xx - 300) ** 2 + (yy - 300) ** 2 <= 2 ** 2] = 0.0                   # tiny pore (~3 um2)
    od[:, :40] = 0.0                                                        # empty glass strip on the left edge
    od[330:400, 150:320] = 0.0                                              # a bay open to the image edge (not a vacuole)
    rgb = stain.od_to_rgb((od[..., None] * (stain.STAIN_VECTORS[1])).astype(np.float32))
    return rgb


def test_cell_free_area_counts_only_enclosed_holes():
    rgb = tissue_with_vacuoles()
    r = mo.cell_free_area(rgb, UM, 1.0, 1.0, empty_od=0.15, min_um2=10, max_um2=3000)
    assert r["vacuole_count"] == 2
    assert r["cell_free_mm2"] * 1e6 == pytest.approx(math.pi * 100 + math.pi * 25, rel=0.1)
    # denominator = tissue + pores + vacuoles; the glass strip and the open bay are excluded
    region_um2 = r["tissue_region_mm2"] * 1e6
    assert r["cell_free_percent"] == pytest.approx(100 * r["cell_free_mm2"] * 1e6 / region_um2, rel=1e-2)
    assert 0.5 < r["cell_free_percent"] < 2.0
    assert len(r["vacuoles"]) == 2 and all(len(v["contour"]) >= 4 for v in r["vacuoles"])
    xs = [p[0] for v in r["vacuoles"] for p in v["contour"]]
    assert min(xs) > 60 and max(xs) < 280


def test_cell_free_size_limits_and_empty_tissue():
    rgb = tissue_with_vacuoles()
    only_big = mo.cell_free_area(rgb, UM, 1.0, 1.0, min_um2=100, max_um2=3000)
    assert only_big["vacuole_count"] == 1
    none = mo.cell_free_area(rgb, UM, 1.0, 1.0, min_um2=10, max_um2=100)      # 314 um2 hole is now "too big" (a tear)
    assert none["vacuole_count"] == 1 and none["vacuoles"][0]["area_um2"] < 100
    blank = mo.cell_free_area(np.full((100, 100, 3), 255, np.uint8), UM, 1.0, 1.0)
    assert blank["cell_free_percent"] is None and blank["vacuole_count"] == 0


def test_cell_free_from_bytes_validation():
    data = png(tissue_with_vacuoles())
    assert mo.cell_free_from_bytes(data, UM, 0.15, 10, 3000)["vacuole_count"] == 2
    with pytest.raises(ValueError):
        mo.cell_free_from_bytes(data, 0, 0.15, 10, 3000)
    with pytest.raises(ValueError):
        mo.cell_free_from_bytes(data, UM, 0.15, 500, 100)


# ---------------------------------------------------------- layer thickness
@pytest.mark.parametrize("thick", [10, 20, 40, 80])
def test_curved_layer_thickness_matches_geometry(thick):
    r = mo.layer_thickness(sector(200, 200 + thick), 1.0)
    assert r["thickness_median_um"] == pytest.approx(thick, abs=1.0 + 0.04 * thick)
    assert r["thickness_mean_um"] == pytest.approx(thick, abs=1.5 + 0.06 * thick)
    true_area = 0.5 * 2.0 * ((200 + thick) ** 2 - 200 ** 2)
    assert r["area_um2"] == pytest.approx(true_area, rel=0.01)


def test_straight_layer_and_calibration_scaling():
    r = mo.layer_thickness([(100, 100), (900, 100), (900, 130), (100, 130)], 1.0)
    assert r["thickness_median_um"] == pytest.approx(30, abs=1.0) and r["length_um"] == pytest.approx(800, rel=0.06)
    half = mo.layer_thickness([(100, 100), (900, 100), (900, 130), (100, 130)], 0.5)    # same pixels, half the pixel size
    assert half["thickness_median_um"] == pytest.approx(15, abs=0.7)


def test_layer_thickness_with_ragged_edges_reports_variation():
    ang = np.linspace(0.2, 2.2, 120)
    w = 30 + 4 * np.sin(ang * 14)
    pts = ([(500 + (200 + w[i]) * np.cos(a), 500 + (200 + w[i]) * np.sin(a)) for i, a in enumerate(ang)]
           + [(500 + 200 * np.cos(a), 500 + 200 * np.sin(a)) for a in ang[::-1]])
    r = mo.layer_thickness(pts, 1.0)
    assert r["thickness_mean_um"] == pytest.approx(30, abs=2.5) and 1.5 < r["thickness_sd_um"] < 5
    assert r["thickness_p10_um"] < r["thickness_median_um"] < r["thickness_p90_um"]


def test_layer_thickness_rejects_bad_input():
    for bad in ([], [[0, 0], [1, 1]], [[0, 0], [1, 1], [2, 2]], [[0, 0], [5, 0], [5, 2]], [[0, 0], [1, 0], [float("nan"), 3]]):
        with pytest.raises(ValueError):
            mo.layer_thickness(bad, 1.0)
    with pytest.raises(ValueError):
        mo.layer_thickness(sector(100, 130), 0)


# ---------------------------------------------------------------------- API
def test_api_summary():
    rows = [row(i, 100 + 40 * i, 100) for i in range(5)]
    r = client.post("/he/morphology/summary", json={"um_per_px": 0.5, "tissue_area_mm2": 0.01, "nuclei": rows})
    assert r.status_code == 200 and r.json()["nn"]["mean"] == pytest.approx(20.0)
    assert client.post("/he/morphology/summary", json={"um_per_px": 0, "nuclei": rows}).status_code == 422
    assert client.post("/he/morphology/summary", json={"um_per_px": 0.5}).status_code == 422
    assert client.post("/he/morphology/summary", json={"um_per_px": 0.5, "nuclei": [{"id": 1}]}).status_code == 422


def test_api_cell_free_and_layer():
    files = {"file": ("a.png", png(tissue_with_vacuoles()), "image/png")}
    r = client.post("/he/morphology/cell-free", files=files, data={"um_per_px": "0.5"})
    assert r.status_code == 200 and r.json()["vacuole_count"] == 2
    files = {"file": ("a.png", png(tissue_with_vacuoles()), "image/png")}
    assert client.post("/he/morphology/cell-free", files=files, data={"um_per_px": "0.5", "min_vacuole_um2": "900", "max_vacuole_um2": "10"}).status_code == 422
    assert client.post("/he/morphology/cell-free", files={"file": ("x.png", b"junk", "image/png")}, data={"um_per_px": "0.5"}).status_code == 422
    t = client.post("/he/morphology/layer-thickness", json={"points": [list(p) for p in sector(200, 240)], "um_per_px": 1.0})
    assert t.status_code == 200 and t.json()["thickness_median_um"] == pytest.approx(40, abs=3)
    assert client.post("/he/morphology/layer-thickness", json={"points": [[0, 0], [1, 1]], "um_per_px": 1.0}).status_code == 422
