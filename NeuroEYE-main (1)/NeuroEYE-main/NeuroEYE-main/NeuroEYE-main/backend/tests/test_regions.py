import io
import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.modules.he import neurons as nr
from app.modules.he import pyknosis as pk
from app.modules.he import regions as rg
from app.modules.he import segmentation as seg
from app.modules.he import stain

client = TestClient(app)
UM = 0.5


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def roi(i, label, pts):
    return {"id": i, "label": label, "points": pts}


# --------------------------------------------------------------- geometry
def test_area_in_mm2_uses_the_calibration():
    sq = rg.rect_points(0, 0, 1000, 800)                              # 1000 x 800 px
    assert rg.polygon_area_px2(sq) == 800000
    assert rg.roi_area_mm2(sq, 0.5) == pytest.approx(0.2)             # 500 x 400 um = 0.2 mm2
    assert rg.roi_area_mm2(sq, 1.0) == pytest.approx(0.8)
    tri = [[0, 0], [100, 0], [0, 100]]
    assert rg.roi_area_mm2(tri, 1.0) == pytest.approx(0.005)
    with pytest.raises(ValueError):
        rg.roi_area_mm2(sq, 0)


def test_validate_roi():
    assert rg.validate_roi([[0, 0], [10, 0], [10, 10]]).shape == (3, 2)
    for bad in ([], [[0, 0], [1, 1]], [[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 0], [float("nan"), 3]], [[0, 0, 1], [1, 0, 1], [1, 1, 1]]):
        with pytest.raises(ValueError):
            rg.validate_roi(bad)
    with pytest.raises(ValueError, match="outside"):
        rg.validate_roi([[500, 500], [600, 500], [600, 600]], 100, 100)


def test_fixed_size_rectangle_is_clamped_inside_the_image():
    p = rg.rect_from_size(500, 400, 100, 80, 0.5, 1000, 800)           # 200 x 160 px centred
    assert p == [[400, 320], [600, 320], [600, 480], [400, 480]]
    near = rg.rect_from_size(10, 10, 100, 80, 0.5, 1000, 800)           # centre too close to the corner -> shifted in
    assert near[0] == [0, 0] and rg.polygon_area_px2(near) == 200 * 160
    assert rg.roi_area_mm2(near, 0.5) == pytest.approx(100 * 80 / 1e6)
    with pytest.raises(ValueError, match="larger than the image"):
        rg.rect_from_size(5, 5, 1000, 80, 0.5, 1000, 800)


def test_nuclei_inside_uses_the_centroid_and_handles_concave_shapes():
    L = [[0, 0], [100, 0], [100, 40], [40, 40], [40, 100], [0, 100]]      # L-shaped ROI
    n = [{"cx": 20, "cy": 20}, {"cx": 80, "cy": 20}, {"cx": 20, "cy": 80}, {"cx": 80, "cy": 80}, {"cx": 150, "cy": 20}]
    assert rg.nuclei_inside(n, L).tolist() == [True, True, True, False, False]
    assert rg.nuclei_inside([], L).size == 0


def test_roi_mask_area_matches_polygon():
    m = rg.roi_mask((200, 300), 1.0, 1.0, rg.rect_points(50, 40, 250, 140))
    assert m.sum() == pytest.approx(200 * 100, rel=0.02)
    half = rg.roi_mask((100, 150), 2.0, 2.0, rg.rect_points(50, 40, 250, 140))        # analysis image half the size
    assert half.sum() == pytest.approx(100 * 50, rel=0.03)


# ------------------------------------------------------- image-based measures
def striped_image():
    """Left third: strongly H-stained tissue; middle third: pale tissue; right third: empty glass."""
    S = 300
    od = np.zeros((S, S, 3), np.float32)
    od[:, :100] = 0.9 * stain.STAIN_VECTORS[0] + 0.3 * stain.STAIN_VECTORS[1]
    od[:, 100:200] = 0.1 * stain.STAIN_VECTORS[0] + 0.3 * stain.STAIN_VECTORS[1]
    return stain.od_to_rgb(od)


def test_whole_image_roi_reproduces_the_step4_stain_metrics():
    rgb = striped_image()
    r = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(0, 0, 300, 300))])["rois"][0]
    m, _, _ = stain.compute_stain_metrics(rgb, UM)
    assert r["h_mean_od"] == pytest.approx(m["h_mean_od"], abs=1e-3) and r["e_mean_od"] == pytest.approx(m["e_mean_od"], abs=1e-3)
    assert r["tissue_in_roi_mm2"] == pytest.approx(m["tissue_area_mm2"], rel=1e-3)
    assert r["h_iod_um2"] == pytest.approx(m["h_iod_um2"], rel=1e-3)
    assert r["roi_area_mm2"] == pytest.approx(300 * 300 * UM ** 2 / 1e6) and r["tissue_fraction"] == pytest.approx(m["tissue_fraction"], abs=1e-3)


def test_measurements_come_from_inside_the_roi_only():
    rgb = striped_image()
    res = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295)),
                                          roi(2, "PFC", rg.rect_points(105, 5, 195, 295)),
                                          roi(3, "Other", rg.rect_points(205, 5, 295, 295))])["rois"]
    dark, pale, glass = res
    assert dark["h_mean_od"] > 5 * pale["h_mean_od"] and dark["h_iod_um2"] > pale["h_iod_um2"]
    assert dark["tissue_fraction"] > 0.95 and glass["tissue_fraction"] < 0.05 and glass["tissue_in_roi_mm2"] in (0, None, 0.0)
    assert any("No tissue" in w for w in glass["warnings"])
    assert dark["roi_label"] == "Cortex" and dark["region_group"] == "Cortex" and pale["roi_id"] == 2


def test_roi_extending_beyond_the_image_reports_the_clipped_area():
    rgb = striped_image()
    r = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(150, 150, 450, 450))])["rois"][0]
    assert r["roi_area_mm2"] == pytest.approx(150 * 150 * UM ** 2 / 1e6, rel=0.03)
    assert any("beyond the image" in w for w in r["warnings"])


def vacuole_image():
    S = 400
    od = np.full((S, S), 0.5, np.float32)
    yy, xx = np.mgrid[:S, :S]
    for cx, cy, r in ((60, 100, 20), (110, 250, 14), (300, 100, 20), (190, 200, 24)):    # last one straddles the ROI boundary at x=200 (about 2/3 of it on the left)
        od[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 0.0
    return stain.od_to_rgb((od[..., None] * stain.STAIN_VECTORS[1]).astype(np.float32))


def test_cell_free_area_is_measured_inside_each_roi():
    data = png(vacuole_image())
    left, right = rg.analyze_rois(data, UM, [roi(1, "Cortex", rg.rect_points(0, 0, 200, 400)), roi(2, "Cortex", rg.rect_points(200, 0, 400, 400))])["rois"]
    # the straddling hole is counted where most of it lies (left), but its part inside each ROI is measured in both
    assert left["vacuole_count"] == 3 and right["vacuole_count"] == 1
    assert left["cell_free_pct"] > 0 and right["cell_free_pct"] > 0
    whole = rg.analyze_rois(data, UM, [roi(1, "Cortex", rg.rect_points(0, 0, 400, 400))])["rois"][0]
    assert whole["vacuole_count"] == 4 and left["vacuole_count"] + right["vacuole_count"] == whole["vacuole_count"]
    # vacuole area is additive: area-weighted ROI percentages reproduce the whole-image percentage
    assert whole["cell_free_pct"] == pytest.approx(
        (left["cell_free_pct"] * left["roi_area_mm2"] + right["cell_free_pct"] * right["roi_area_mm2"]) / whole["roi_area_mm2"], rel=0.1)
    outside = rg.analyze_rois(data, UM, [roi(1, "Cortex", rg.rect_points(120, 280, 190, 390))])["rois"][0]     # no vacuole in here
    assert outside["vacuole_count"] == 0 and outside["cell_free_pct"] == 0


# ------------------------------------------------------- nucleus-based measures
def nrow(i, x, y, **kw):
    base = dict(id=i, cx=x, cy=y, touches_border=False, area_um2=50.0, perimeter_um=26.0, circularity=0.95, solidity=0.97,
                aspect_ratio=1.2, eccentricity=0.4, cls=None, pyk=None)
    return {**base, **kw}


def test_counts_densities_neurons_and_pyknosis_per_roi():
    rgb = striped_image()
    nuclei = ([nrow(i, 20 + 8 * i, 100, cls="neuron", pyk="normal") for i in range(6)]                 # 6 neurons in the left ROI
              + [nrow(10 + i, 20 + 8 * i, 200, cls="non_neuron", pyk="pyknotic" if i < 2 else "normal", area_um2=20.0) for i in range(4)]
              + [nrow(100 + i, 120 + 8 * i, 150, cls="non_neuron", pyk="normal") for i in range(3)])  # 3 in the middle ROI
    res = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295)), roi(2, "PFC", rg.rect_points(105, 5, 195, 295))], nuclei)["rois"]
    a, b = res
    area_a = 90 * 290 * UM ** 2 / 1e6
    assert a["nuclei_count"] == 10 and b["nuclei_count"] == 3
    assert a["nuclei_per_mm2_roi"] == pytest.approx(10 / area_a, rel=1e-2)
    assert a["neuron_count"] == 6 and a["non_neuron_count"] == 4 and a["percent_neurons"] == 60.0
    assert a["neurons_per_mm2_roi"] == pytest.approx(6 / area_a, rel=1e-2)
    assert a["neurons_per_mm2_tissue"] == pytest.approx(6 / a["tissue_in_roi_mm2"], rel=1e-2)
    assert a["pyknotic_count"] == 2 and a["pyknosis_evaluated"] == 10 and a["pyknotic_percent"] == 20.0
    assert a["pyknotic_mean_area_um2"] == 20.0 and b["pyknotic_count"] == 0 and b["pyknotic_percent"] == 0.0
    assert b["neuron_count"] == 0 and b["non_neuron_count"] == 3
    assert a["area_um2_mean"] == pytest.approx((6 * 50 + 4 * 20) / 10) and a["circularity_mean"] == pytest.approx(0.95)
    assert a["nuclear_area_ratio_pct"] == pytest.approx(100 * (6 * 50 + 4 * 20) / (a["tissue_in_roi_mm2"] * 1e6), rel=1e-2)


def test_missing_steps_give_none_not_zero():
    rgb = striped_image()
    nuclei = [nrow(i, 20 + 8 * i, 100) for i in range(5)]                 # segmented, but not classified and no pyknosis run
    a = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295))], nuclei)["rois"][0]
    assert a["nuclei_count"] == 5 and a["area_um2_mean"] == 50
    for k in ("neuron_count", "percent_neurons", "neurons_per_mm2_roi", "pyknotic_count", "pyknotic_percent", "pyknosis_unclassified"):
        assert a[k] is None
    partial = [nrow(0, 20, 100, cls="neuron"), nrow(1, 30, 100)]          # one unclassified nucleus is reported, not hidden
    b = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295))], partial)["rois"][0]
    assert b["neuron_count"] == 1 and b["neuron_unclassified"] == 1
    no_nuclei = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295))])["rois"][0]
    assert "nuclei_count" not in no_nuclei and no_nuclei["h_mean_od"] is not None and any("No nuclei" in w for w in no_nuclei["warnings"])


def test_empty_roi_and_edge_nuclei_option():
    rgb = striped_image()
    nuclei = [nrow(1, 20, 100), nrow(2, 30, 100, touches_border=True, area_um2=500.0, circularity=0.2)]
    r = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295)), roi(2, "PFC", rg.rect_points(105, 5, 195, 295))], nuclei)["rois"]
    assert r[0]["morph_nuclei_used"] == 1 and r[0]["area_um2_mean"] == 50 and r[0]["nuclei_count"] == 2
    assert r[1]["nuclei_count"] == 0 and r[1]["area_um2_mean"] is None
    inc = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295))], nuclei, exclude_border=False)["rois"][0]
    assert inc["morph_nuclei_used"] == 2


def test_overlapping_rois_and_input_validation():
    rgb = striped_image()
    a, b = rg.analyze_rois(png(rgb), UM, [roi(1, "Cortex", rg.rect_points(0, 0, 200, 300)), roi(2, "PFC", rg.rect_points(100, 0, 300, 300))])["rois"]
    assert a["roi_area_mm2"] == pytest.approx(b["roi_area_mm2"])
    for kw in (dict(rois=[]), dict(rois=[roi(1, "A", [[0, 0], [1, 1]])]), dict(rois=[roi(1, "A", rg.rect_points(0, 0, 9, 9))] * 2)):
        with pytest.raises(ValueError):
            rg.analyze_rois(png(rgb), UM, kw["rois"])
    with pytest.raises(ValueError):
        rg.analyze_rois(png(rgb), 0, [roi(1, "A", rg.rect_points(0, 0, 9, 9))])
    with pytest.raises(ValueError):
        rg.analyze_rois(png(rgb), UM, [roi(i, "A", rg.rect_points(0, 0, 9, 9)) for i in range(51)])


def test_region_groups():
    assert rg.region_group("Hippocampus – CA1") == "Hippocampus" and rg.region_group("PFC") == "PFC"
    assert "Hippocampus – DG" in rg.REGION_LABELS and len(rg.REGION_LABELS) == 7


# --------------------------------- full pipeline (Steps 5-8) inside two regions
def make_two_region_tissue():
    """Left half: crowded dark glia-like nuclei. Right half: sparse large pale neurons."""
    rng = np.random.default_rng(0)
    S = 600
    yy, xx = np.mgrid[:S, :S]
    h = np.zeros((S, S), np.float32)
    truth = []
    for i in range(5):
        for j in range(8):                                   # 40 small dark nuclei, left half
            cx, cy = 30 + i * 55 + rng.uniform(-6, 6), 40 + j * 65 + rng.uniform(-6, 6)
            h = np.maximum(h, np.clip((6 - np.hypot(xx - cx, yy - cy)) / 1.5 + 0.5, 0, 1) * 1.0)
            truth.append((cx, cy))
    for i in range(3):
        for j in range(4):                                   # 12 large pale nuclei, right half
            cx, cy = 340 + i * 90 + rng.uniform(-6, 6), 70 + j * 150 + rng.uniform(-6, 6)
            h = np.maximum(h, np.clip((11 - np.hypot(xx - cx, yy - cy)) / 1.5 + 0.5, 0, 1) * 0.6)
            truth.append((cx, cy))
    od = h[..., None] * stain.STAIN_VECTORS[0] + 0.25 * stain.STAIN_VECTORS[1]
    return stain.od_to_rgb(od.astype(np.float32)), truth


def test_full_pipeline_inside_two_regions():
    rgb, truth = make_two_region_tissue()
    data = png(rgb)
    out = seg.segment_image(data, UM, seg.SegParams(threshold_scale=0.6))
    feats, _, _ = nr.compute_features(data, UM, out["nuclei"])
    cls = {c["id"]: c["cls"] for c in nr.classify_rules([{"id": f["id"], "features": f} for f in feats], nr.NeuronRules(use_nucleolus=False, use_cytoplasm=False))}
    pyk = {c["id"]: c["status"] for c in pk.classify([{"id": f["id"], "features": f, "touches_border": n["touches_border"]} for f, n in zip(feats, out["nuclei"])], pk.PyknosisRules())}
    rows = [{"id": n["id"], "cx": n["cx"], "cy": n["cy"], "touches_border": n["touches_border"], "area_um2": f["area_um2"], "perimeter_um": f["perimeter_um"],
             "circularity": f["circularity"], "solidity": f["solidity"], "aspect_ratio": f["aspect_ratio"], "eccentricity": f["eccentricity"],
             "cls": cls[n["id"]], "pyk": pyk[n["id"]]} for n, f in zip(out["nuclei"], feats)]
    left, right = rg.analyze_rois(data, UM, [roi(1, "Cortex", rg.rect_points(0, 0, 300, 600)), roi(2, "Hippocampus – CA1", rg.rect_points(300, 0, 600, 600))], rows)["rois"]
    assert left["nuclei_count"] == 40 and right["nuclei_count"] == 12 and left["nuclei_count"] + right["nuclei_count"] == len(rows)
    assert left["neuron_count"] == 0 and right["neuron_count"] == 12 and right["percent_neurons"] == 100.0
    assert left["neurons_per_mm2_roi"] == 0 and right["neurons_per_mm2_roi"] == pytest.approx(12 / (300 * 600 * UM ** 2 / 1e6), rel=0.01)
    assert left["area_um2_mean"] < 0.5 * right["area_um2_mean"] and left["nuclei_per_mm2_roi"] > 3 * right["nuclei_per_mm2_roi"]
    assert left["h_mean_od"] != right["h_mean_od"] and right["region_group"] == "Hippocampus"
    assert left["nn_distance_mean_um"] is not None and left["clark_evans_r"] is not None


# ---------------------------------------------------------------------- API
def post(rois, nuclei=None, **extra):
    data = {"um_per_px": "0.5", "rois": json.dumps(rois), **extra}
    if nuclei is not None:
        data["nuclei"] = json.dumps(nuclei)
    return client.post("/he/roi/analyze", files={"file": ("a.png", png(striped_image()), "image/png")}, data=data)


def test_api_analyze():
    r = post([roi(1, "Cortex", rg.rect_points(5, 5, 95, 295))], [nrow(1, 20, 100, cls="neuron", pyk="normal")])
    assert r.status_code == 200
    row = r.json()["rois"][0]
    assert row["nuclei_count"] == 1 and row["neuron_count"] == 1 and row["roi_label"] == "Cortex" and row["h_mean_od"] > 0
    only_image = post([roi(1, "PFC", rg.rect_points(5, 5, 95, 295))])
    assert only_image.status_code == 200 and "nuclei_count" not in only_image.json()["rois"][0]


def test_api_validation():
    good = [roi(1, "Cortex", rg.rect_points(5, 5, 95, 295))]
    assert client.post("/he/roi/analyze", files={"file": ("a.png", png(striped_image()), "image/png")}, data={"um_per_px": "0", "rois": json.dumps(good)}).status_code == 422
    assert client.post("/he/roi/analyze", files={"file": ("a.png", png(striped_image()), "image/png")}, data={"um_per_px": "0.5"}).status_code == 422
    assert post(good, [{"id": 1}]).status_code == 422                                  # nucleus without cx / cy
    assert client.post("/he/roi/analyze", files={"file": ("a.png", png(striped_image()), "image/png")}, data={"um_per_px": "0.5", "rois": "nope"}).status_code == 422
    assert post([roi(1, "Cortex", [[0, 0], [5, 5]])]).status_code == 422
    assert post(good, min_vacuole_um2="500", max_vacuole_um2="10").status_code == 422
    assert client.post("/he/roi/analyze", files={"file": ("x.png", b"junk", "image/png")}, data={"um_per_px": "0.5", "rois": json.dumps(good)}).status_code == 422
