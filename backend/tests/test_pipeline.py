import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.modules import REGISTRY
from app.modules.he import neurons as nr
from app.modules.he import pipeline as pl
from app.modules.he import pyknosis as pk
from app.modules.he import regions as rg
from app.modules.he import segmentation as seg
from app.modules.he import stain
from tests.test_regions import make_two_region_tissue

client = TestClient(app)
UM = 0.5
META = {"file_name": "A1 cortex #1.png", "image_id": "img-7", "group": "Control", "animal_id": "A1", "region": "Cortex", "magnification": "20x"}
# neurons in this synthetic tissue have no nucleolus or stained cytoplasm: use the area + paleness rules only
PARAMS = {"seg": {"threshold_scale": 0.6},
          "neuron": {"method": "rules", "rules": {"use_nucleolus": False, "use_cytoplasm": False}}}
ROIS = [{"id": 1, "label": "Cortex", "points": rg.rect_points(0, 0, 300, 600)},
        {"id": 2, "label": "Hippocampus – CA1", "points": rg.rect_points(300, 0, 600, 600)}]


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


@pytest.fixture(scope="module")
def tissue():
    rgb, truth = make_two_region_tissue()
    return {"data": png(rgb), "rgb": rgb, "truth": truth}


@pytest.fixture(scope="module")
def full(tissue):
    return pl.run_pipeline_full(tissue["data"], META, UM, ROIS, PARAMS)


# ------------------------------------------------------------- the analysis
def test_pipeline_runs_every_step_and_returns_both_tables(tissue):
    nuclei, rois = pl.run_pipeline(tissue["data"], META, UM, ROIS, PARAMS)
    assert len(nuclei) == 52 and len(rois) == 2
    n0 = nuclei[0]
    for k in ("file_name", "group", "animal_id", "nucleus_id", "cx_px", "area_um2", "circularity", "gray_min", "aspect_ratio", "class", "pyknosis", "rois"):
        assert k in n0
    assert n0["file_name"] == META["file_name"] and n0["group"] == "Control"
    left, right = rois
    assert left["file_name"] == META["file_name"] and left["animal_id"] == "A1" and left["image_region"] == "Cortex" and left["um_per_px"] == UM
    assert left["roi_label"] == "Cortex" and right["roi_label"] == "Hippocampus – CA1" and right["region_group"] == "Hippocampus"
    assert left["nuclei_count"] == 40 and right["nuclei_count"] == 12
    assert left["neuron_count"] == 0 and right["neuron_count"] == 12 and right["percent_neurons"] == 100.0
    assert left["h_mean_od"] is not None and left["cell_free_pct"] is not None and left["roi_area_mm2"] == pytest.approx(300 * 600 * UM ** 2 / 1e6)


def test_per_nucleus_classes_and_regions_follow_the_layout(tissue):
    nuclei, _ = pl.run_pipeline(tissue["data"], META, UM, ROIS, PARAMS)
    for n in nuclei:
        left = n["cx_px"] < 300
        assert n["rois"] == ("Cortex" if left else "Hippocampus – CA1")
        assert n["class"] == ("non_neuron" if left else "neuron")
        assert n["pyknosis"] in pk.STATUSES


def test_pipeline_equals_running_the_steps_one_by_one(tissue, full):
    """The batch pipeline must give exactly what Steps 5-9 give when run separately with the same settings."""
    p = pl.PipelineParams.from_dict(PARAMS)
    s = seg.segment_image(tissue["data"], UM, p.seg)
    frows, _, _ = nr.compute_features(tissue["data"], UM, [{"id": n["id"], "contour": n["contour"], "area_um2": n["area_um2"]} for n in s["nuclei"]], p.ring_um, p.seg.bg_od_threshold)
    cls = nr.classify_rules([{"id": r["id"], "features": r} for r in frows], p.neuron_rules)
    pyk = pk.classify([{"id": r["id"], "features": r, "touches_border": n["touches_border"]} for r, n in zip(frows, s["nuclei"])], p.pyknosis)
    assert [n["id"] for n in full["nuclei"]] == [n["id"] for n in s["nuclei"]]
    assert [n["cls"] for n in full["nuclei"]] == [c["cls"] for c in cls]
    assert [n["pyk"] for n in full["nuclei"]] == [c["status"] for c in pyk]
    assert [n["area_um2"] for n in full["nuclei"]] == [n["area_um2"] for n in s["nuclei"]]
    assert full["tissue_area_mm2"] == pytest.approx(s["tissue_area_mm2"])
    direct = rg.analyze_rois(tissue["data"], UM, ROIS, [
        {"id": n["id"], "cx": n["cx"], "cy": n["cy"], "touches_border": n["touches_border"], "area_um2": r["area_um2"], "perimeter_um": r["perimeter_um"],
         "circularity": r["circularity"], "solidity": r["solidity"], "aspect_ratio": r["aspect_ratio"], "eccentricity": r["eccentricity"],
         "cls": c["cls"], "pyk": k["status"]} for n, r, c, k in zip(s["nuclei"], frows, cls, pyk)])["rois"]
    assert full["rois"] == direct


def test_whole_image_is_used_when_no_roi_is_given(tissue):
    res = pl.run_pipeline_full(tissue["data"], META, UM, None, PARAMS, include_qc=False)
    assert len(res["rois"]) == 1 and res["rois"][0]["whole_image"] is True and res["rois"][0]["roi_label"] == "Cortex"
    assert res["rois"][0]["nuclei_count"] == 52 and res["rois"][0]["roi_area_mm2"] == pytest.approx(600 * 600 * UM ** 2 / 1e6)
    other = pl.run_pipeline_full(tissue["data"], {**META, "region": "Not a region"}, UM, None, PARAMS, include_qc=False)
    assert other["rois"][0]["roi_label"] == "Other"
    with pytest.raises(ValueError, match="no ROI"):
        pl.run_pipeline_full(tissue["data"], META, UM, None, {**PARAMS, "use_whole_image": False}, include_qc=False)


def test_image_wide_morphology_and_cell_free_are_included(full):
    assert full["image_morphology"]["n_total"] == 52 and full["image_morphology"]["nn"]["mean"] > 0
    assert "vacuole_count" in full["cell_free"] and full["engine_used"] == "classical"
    assert set(full["timings"]) >= {"segmentation", "features", "neurons", "pyknosis", "rois", "morphology"}
    assert full["pipeline_version"] == pl.PIPELINE_VERSION and full["code_hash"] == pl.CODE_HASH
    assert full["params"]["neuron"]["method"] == "rules" and "training" not in full["params"]


def test_results_are_deterministic(tissue):
    a = pl.run_pipeline(tissue["data"], META, UM, ROIS, PARAMS)
    b = pl.run_pipeline(tissue["data"], META, UM, ROIS, PARAMS)
    assert a == b


def test_changing_a_parameter_changes_the_result(tissue):
    strict = pl.run_pipeline(tissue["data"], META, UM, ROIS, {**PARAMS, "neuron": {"method": "rules", "rules": {"use_nucleolus": False, "use_cytoplasm": False, "min_area_um2": 900}}})
    assert strict[1][1]["neuron_count"] == 0


def test_random_forest_mode_uses_the_given_training_cells(tissue, full):
    train = [{"features": n["features"], "label": n["cls"]} for n in full["nuclei"]]
    assert {t["label"] for t in train} == {"neuron", "non_neuron"}
    res = pl.run_pipeline_full(tissue["data"], META, UM, ROIS, {**PARAMS, "neuron": {"method": "model"}, "training": train}, include_qc=False)
    assert res["params"]["neuron"]["method"] == "model" and res["params"]["neuron"]["training_cells"] == 52
    assert res["rois"][1]["neuron_count"] == 12 and res["rois"][0]["neuron_count"] == 0


def test_inputs_are_validated(tissue):
    for bad in ({"neuron": {"method": "magic"}}, {"neuron": {"method": "model"}}, {"seg": {"min_area_um2": 500, "max_area_um2": 10}},
                {"pyknosis": {"hyper_basis": "x"}}, {"morph": {"min_vacuole_um2": 50, "max_vacuole_um2": 5}}, {"morph": {"ring_um": 99}}):
        with pytest.raises(ValueError):
            pl.run_pipeline_full(tissue["data"], META, UM, ROIS, bad, include_qc=False)
    for cal in (0, -1, None, "x", {"um_per_px": 0}, {}):
        with pytest.raises(ValueError):
            pl.run_pipeline_full(tissue["data"], META, cal, ROIS, PARAMS, include_qc=False)
    with pytest.raises(ValueError):
        pl.run_pipeline_full(b"not an image", META, UM, ROIS, PARAMS, include_qc=False)
    with pytest.raises(ValueError):
        pl.run_pipeline_full(12345, META, UM, ROIS, PARAMS, include_qc=False)


def test_image_can_be_given_as_pil_image_path_or_calibration_dict(tissue, tmp_path):
    f = tmp_path / "t.png"
    f.write_bytes(tissue["data"])
    a = pl.run_pipeline(Image.fromarray(tissue["rgb"]), META, UM, ROIS, PARAMS)
    b = pl.run_pipeline(f, META, {"um_per_px": UM, "source": "scalebar"}, ROIS, PARAMS)
    assert a[1] == b[1] and len(a[0]) == 52


def test_module_interface_still_works(tissue):
    out = REGISTRY["he"].analyze(tissue["data"], UM, ROIS[1], {**PARAMS, "metadata": META})
    assert len(out["summary"]) == 1 and out["summary"][0]["neuron_count"] == 12 and out["summary"][0]["roi_label"] == "Hippocampus – CA1"


# ------------------------------------------------------------------- cache
def test_cache_hits_for_identical_requests_and_misses_when_anything_changes(tissue, tmp_path):
    kw = dict(include_qc=False, out_dir=tmp_path)
    first = pl.run_pipeline_full(tissue["data"], META, UM, ROIS, PARAMS, **kw)
    assert first["cached"] is False and len(list((tmp_path / "cache").glob("*.json"))) == 1
    second = pl.run_pipeline_full(tissue["data"], {**META, "group": "Other group"}, UM, ROIS, PARAMS, **kw)
    assert second["cached"] is True and second["cache_key"] == first["cache_key"]
    assert second["rois"] == first["rois"] and second["meta"]["group"] == "Other group"          # metadata is not part of the key
    assert pl.run_pipeline_full(tissue["data"], META, UM, ROIS, PARAMS, include_qc=False, out_dir=tmp_path, use_cache=False)["cached"] is False
    changed = [(UM, ROIS, PARAMS, tissue["data"]),
               (0.4, ROIS, PARAMS, tissue["data"]),                                                                 # recalibrated
               (UM, ROIS[:1], PARAMS, tissue["data"]),                                                              # other ROIs
               (UM, ROIS, {**PARAMS, "pyknosis": {"max_area_um2": 12}}, tissue["data"]),                            # other parameter
               (UM, ROIS, PARAMS, tissue["data"] + b"\0")]                                                          # other image
    keys = {pl.run_pipeline_full(d, META, c, r, p, **kw)["cache_key"] for c, r, p, d in changed}
    assert len(keys) == 5


def test_cache_key_contains_the_code_hash(tissue, monkeypatch):
    p = pl.PipelineParams.from_dict(PARAMS)
    k1 = pl.cache_key(tissue["data"], UM, [], p)
    monkeypatch.setattr(pl, "CODE_HASH", "different")
    assert pl.cache_key(tissue["data"], UM, [], p) != k1


def test_cache_is_pruned_and_a_broken_cache_file_is_ignored(tissue, tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "CACHE_MAX_FILES", 3)
    for i in range(6):
        pl._cache_put(tmp_path / "cache", f"k{i}", {"i": i})
    assert len(list((tmp_path / "cache").glob("*.json"))) == 3
    (tmp_path / "cache" / "bad.json").write_text("{not json")
    assert pl._cache_get(tmp_path / "cache", "bad") is None and pl._cache_get(tmp_path / "cache", "missing") is None


# ---------------------------------------------------------------------- QC
def test_qc_overlay_is_saved_and_shows_the_classes(tissue, tmp_path):
    res = pl.run_pipeline_full(tissue["data"], META, UM, ROIS, PARAMS, out_dir=tmp_path, qc_max_side=400)
    qc = Image.open(io.BytesIO(res["qc_png"]))
    assert qc.format == "PNG" and max(qc.size) == 400
    path = tmp_path / "qc" / "A1_cortex_1_img7_qc.png"                     # unsafe characters replaced; image id added
    assert res["qc_path"] == str(path) and path.exists() and path.read_bytes() == res["qc_png"]
    a = np.asarray(qc.convert("RGB")).astype(int)

    def n_near(color):
        return int((np.abs(a - np.array(color)).sum(axis=2) < 40).sum())
    assert n_near(pl.QC_COLORS["neuron"]) > 100 and n_near(pl.QC_COLORS["non_neuron"]) > 100          # both classes are drawn
    assert n_near((76, 201, 240)) > 0 and n_near((246, 173, 85)) > 0                                   # the two ROI colours are drawn


def test_qc_marks_pyknotic_nuclei_in_red_and_respects_options(tissue, tmp_path):
    res = pl.run_pipeline_full(tissue["data"], META, UM, ROIS, {**PARAMS, "pyknosis": {"max_area_um2": 500, "min_h_rel": 0.5, "min_circularity": 0.3, "min_solidity": 0.3}},
                               qc_max_side=500)
    a = np.asarray(Image.open(io.BytesIO(res["qc_png"])).convert("RGB")).astype(int)
    assert int((np.abs(a - np.array(pl.QC_COLORS["pyknotic"])).sum(axis=2) < 40).sum()) > 100
    assert pl.run_pipeline_full(tissue["data"], META, UM, ROIS, PARAMS, include_qc=False)["qc_png"] is None
    with pytest.raises(ValueError):
        pl.run_pipeline_full(tissue["data"], META, UM, ROIS, PARAMS, qc_max_side=10)


# --------------------------------------------------------------------- API
def post(tissue, **over):
    data = {"um_per_px": "0.5", "metadata": json.dumps(META), "rois": json.dumps(ROIS), "params": json.dumps(PARAMS), "qc_max_side": "400", **over}
    return client.post("/he/pipeline/run", files={"file": ("a.png", tissue["data"], "image/png")}, data=data)


def test_api_run_saves_files_and_returns_everything(tissue, tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROEYE_OUTPUT_DIR", str(tmp_path))
    r = post(tissue)
    assert r.status_code == 200
    j = r.json()
    assert len(j["nuclei"]) == 52 and len(j["rois"]) == 2 and j["cached"] is False and j["engine_used"] == "classical"
    assert j["nuclei"][0]["contour"] and "features" in j["nuclei"][0] and j["rois"][1]["neuron_count"] == 12
    assert Image.open(io.BytesIO(base64.b64decode(j["qc_png_base64"]))).format == "PNG"
    assert (tmp_path / "qc").exists() and len(list((tmp_path / "qc").glob("*_qc.png"))) == 1
    again = post(tissue).json()
    assert again["cached"] is True and again["rois"] == j["rois"]
    assert post(tissue, use_cache="false").json()["cached"] is False
    assert post(tissue, include_qc="false").json()["qc_png_base64"] is None


def test_api_can_switch_file_output_off(tissue, tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROEYE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("NEUROEYE_SAVE_FILES", "0")
    assert post(tissue).status_code == 200 and not (tmp_path / "qc").exists() and not (tmp_path / "cache").exists()
    assert client.get("/he/pipeline/info").json()["output_dir"] is None


def test_api_info_and_validation(tissue):
    info = client.get("/he/pipeline/info").json()
    assert info["pipeline_version"] == pl.PIPELINE_VERSION and info["code_hash"] == pl.CODE_HASH
    assert post(tissue, um_per_px="0").status_code == 422
    assert post(tissue, params="nope").status_code == 422
    assert post(tissue, rois='{"a": 1}').status_code == 422
    assert post(tissue, params=json.dumps({"neuron": {"method": "model"}})).status_code == 422
    assert post(tissue, rois="[]", params=json.dumps({**PARAMS, "use_whole_image": False})).status_code == 422
    assert client.post("/he/pipeline/run", files={"file": ("x.png", b"junk", "image/png")}, data={"um_per_px": "0.5"}).status_code == 422


def test_qc_text_is_plain_ascii():
    assert pl._ascii("Hippocampus – CA1 · 0.045 mm² 0.5 µm/px") == "Hippocampus - CA1 | 0.045 mm2 0.5 um/px"
    assert pl._ascii("café_ü.png") == "caf?_?.png"
