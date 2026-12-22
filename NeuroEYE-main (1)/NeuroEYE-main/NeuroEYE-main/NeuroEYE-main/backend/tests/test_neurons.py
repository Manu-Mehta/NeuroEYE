import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scipy import ndimage as ndi

from app.main import app
from app.modules.he import neurons as nr
from app.modules.he import segmentation as seg
from app.modules.he import stain

client = TestClient(app)
UM = 0.5


# ------------------------------------------------ synthetic neurons vs glia
def make_tissue(seed=0, grid=6, spacing=100):
    """Neurons: large, pale, dark nucleolus, stained cytoplasmic rim.
    Glia: small, dark, uniform. Returns (rgb, [(cx, cy, 'neuron' | 'non_neuron')])."""
    rng = np.random.default_rng(seed)
    size = grid * spacing
    yy, xx = np.mgrid[:size, :size]
    h = np.zeros((size, size), np.float32)
    e = np.full((size, size), 0.25, np.float32)
    kinds = np.array(["neuron"] * (grid * grid // 2) + ["non_neuron"] * (grid * grid - grid * grid // 2))
    rng.shuffle(kinds)
    truth = []
    for i, kind in enumerate(kinds):
        gy, gx = divmod(i, grid)
        cx = gx * spacing + spacing / 2 + rng.uniform(-8, 8)
        cy = gy * spacing + spacing / 2 + rng.uniform(-8, 8)
        d = np.hypot(xx - cx, yy - cy)
        if kind == "neuron":
            r = rng.uniform(10, 12.5)
            body = np.clip((r - d) / 1.5 + 0.5, 0, 1)
            dens = 0.6 * (1 + 0.25 * np.clip((d - (r - 3)) / 3, 0, 1))
            nucleolus = np.clip((2.5 - np.hypot(xx - cx + 3, yy - cy - 2)) / 1.0 + 0.5, 0, 1) * 0.7
            h = np.maximum(h, body * dens + nucleolus * body)
            cyto = np.clip((r + 9 - d) / 6, 0, 1) * np.clip((d - r) / 2, 0, 1)
            e += cyto * 0.35
            h += cyto * 0.12
        else:
            r = rng.uniform(5, 7)
            h = np.maximum(h, np.clip((r - d) / 1.5 + 0.5, 0, 1) * rng.uniform(0.9, 1.1))
        truth.append((cx, cy, kind))
    e += 0.3 * ndi.gaussian_filter(rng.normal(size=(size, size)), 6)
    od = h[..., None] * stain.STAIN_VECTORS[0] + e[..., None] * stain.STAIN_VECTORS[1]
    rgb = stain.od_to_rgb(od.astype(np.float32)).astype(np.float32) + rng.normal(0, 2.5, (size, size, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8), truth


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def truth_map(nuclei, truth, tol=8):
    out = {}
    for n in nuclei:
        d = [np.hypot(n["cx"] - t[0], n["cy"] - t[1]) for t in truth]
        j = int(np.argmin(d))
        if d[j] < tol:
            out[n["id"]] = truth[j][2]
    return out


@pytest.fixture(scope="module")
def tissue():
    rgb, truth = make_tissue(1)
    data = png(rgb)
    out = seg.segment_image(data, UM, seg.SegParams(threshold_scale=0.6))
    rows, ref, warn = nr.compute_features(data, UM, out["nuclei"])
    return {"data": data, "truth": truth, "nuclei": out["nuclei"], "rows": rows, "ref": ref,
            "tmap": truth_map(out["nuclei"], truth)}


def feats(rows):
    return [{"id": r["id"], "features": r} for r in rows]


# ----------------------------------------------------------------- features
def test_every_nucleus_gets_features(tissue):
    assert len(tissue["rows"]) == len(tissue["nuclei"]) == 36
    assert len(tissue["tmap"]) == 36
    for r in tissue["rows"]:
        assert set(nr.FEATURE_KEYS) <= set(r)
        assert r["area_um2"] > 0 and r["h_mean_od"] > 0


def test_features_separate_neurons_from_glia(tissue):
    def mean(kind, key):
        return np.mean([r[key] for r in tissue["rows"] if tissue["tmap"][r["id"]] == kind])
    assert mean("neuron", "area_um2") > 2 * mean("non_neuron", "area_um2")
    assert mean("neuron", "h_rel") < mean("non_neuron", "h_rel")              # paler
    assert mean("neuron", "nucleolus_ratio") > 1.5 > mean("non_neuron", "nucleolus_ratio")
    assert mean("neuron", "ring_e_rel") > 1.5 > mean("non_neuron", "ring_e_rel") * 1.2
    assert all(0 < r["circularity"] <= 1 for r in tissue["rows"])


def test_area_is_taken_from_step5_value_when_given(tissue):
    n = dict(tissue["nuclei"][0], area_um2=123.456)
    rows, _, _ = nr.compute_features(tissue["data"], UM, [n])
    assert rows[0]["area_um2"] == pytest.approx(123.456)


def test_h_rel_is_relative_to_image_median(tissue):
    vals = np.array([r["h_mean_od"] for r in tissue["rows"]])
    rel = np.array([r["h_rel"] for r in tissue["rows"]])
    assert np.median(rel) == pytest.approx(1.0, abs=0.01)
    assert rel == pytest.approx(vals / np.median(vals), rel=0.01)


def test_degenerate_outline_does_not_crash(tissue):
    rows, _, _ = nr.compute_features(tissue["data"], UM, [{"id": 1, "contour": [], "cx": 50.0, "cy": 50.0}, {"id": 2, "contour": []}])
    assert len(rows) == 2 and rows[1]["area_um2"] is None


def test_features_need_calibration(tissue):
    with pytest.raises(ValueError):
        nr.compute_features(tissue["data"], 0, tissue["nuclei"])


# -------------------------------------------------------------------- rules
def test_default_rules_classify_synthetic_tissue(tissue):
    res = nr.classify_rules(feats(tissue["rows"]), nr.NeuronRules())
    acc = np.mean([c["cls"] == tissue["tmap"][c["id"]] for c in res])
    assert acc >= 0.95
    assert all(0 <= c["score"] <= 1 for c in res)


def test_thresholds_are_adjustable(tissue):
    all_rows = feats(tissue["rows"])
    strict = nr.classify_rules(all_rows, nr.NeuronRules(min_area_um2=1999, score_threshold=1.0))
    assert not any(c["cls"] == "neuron" for c in strict)
    lax = nr.classify_rules(all_rows, nr.NeuronRules(min_area_um2=1, max_h_rel=3, min_nucleolus_ratio=0.5,
                                                     min_ring_rel=0.1, score_threshold=0.5))
    assert all(c["cls"] == "neuron" for c in lax)
    area_only = nr.classify_rules(all_rows, nr.NeuronRules(use_pale=False, use_nucleolus=False, use_cytoplasm=False,
                                                           min_area_um2=70))
    for c in area_only:
        assert (c["cls"] == "neuron") == (tissue["rows"][[r["id"] for r in tissue["rows"]].index(c["id"])]["area_um2"] >= 70)
        assert c["passed"] in ([], ["area"])


def test_rules_need_an_enabled_criterion():
    with pytest.raises(ValueError):
        nr.NeuronRules(use_area=False, use_pale=False, use_nucleolus=False, use_cytoplasm=False).validate()


def test_missing_features_fail_their_criterion_without_crashing():
    res = nr.classify_rules([{"id": 1, "features": {}}, {"id": 2, "features": {"area_um2": 100.0, "h_rel": 0.5}}],
                            nr.NeuronRules(use_nucleolus=False, use_cytoplasm=False))
    assert res[0]["cls"] == "non_neuron" and res[0]["passed"] == []
    assert res[1]["cls"] == "neuron" and res[1]["passed"] == ["area", "pale"]


# ----------------------------------------------------------- random forest
def training_set(tissue, per_class=15):
    out, seen = [], {"neuron": 0, "non_neuron": 0}
    for r in tissue["rows"]:
        k = tissue["tmap"][r["id"]]
        if seen[k] < per_class:
            seen[k] += 1
            out.append({"features": r, "label": k})
    return out


def test_evaluate_reports_heldout_accuracy(tissue):
    rep = nr.evaluate_model(training_set(tissue, 15))
    assert rep["n_labelled"] == {"neuron": 15, "non_neuron": 15}
    assert rep["n_train"] + rep["n_test"] == 30 and rep["n_test"] >= 6
    ho = rep["holdout"]
    assert ho["accuracy"] >= 0.8 and 0 <= ho["accuracy_ci95"][0] <= ho["accuracy"] <= ho["accuracy_ci95"][1] <= 1
    assert sum(map(sum, ho["confusion"])) == rep["n_test"]
    assert set(ho["per_class"]) == {"neuron", "non_neuron"}
    assert rep["cross_val"]["folds"] == 5
    assert rep["feature_importance"][0]["importance"] >= rep["feature_importance"][-1]["importance"]
    assert any("optimistic" in w for w in rep["warnings"]) and any("Fewer than 50" in w for w in rep["warnings"])


def test_evaluate_is_deterministic(tissue):
    t = training_set(tissue, 12)
    assert nr.evaluate_model(t) == nr.evaluate_model(t)


def test_model_classification_matches_truth(tissue):
    res = nr.classify_model(feats(tissue["rows"]), training_set(tissue, 12))
    acc = np.mean([c["cls"] == tissue["tmap"][c["id"]] for c in res])
    assert acc >= 0.9
    assert nr.classify_model(feats(tissue["rows"]), training_set(tissue, 12)) == res


def test_model_needs_enough_labels(tissue):
    with pytest.raises(ValueError, match="at least 5"):
        nr.evaluate_model(training_set(tissue, 4))
    one_class = [t for t in training_set(tissue, 15) if t["label"] == "neuron"]
    with pytest.raises(ValueError):
        nr.classify_model(feats(tissue["rows"]), one_class)


def test_model_handles_missing_feature_values(tissue):
    t = training_set(tissue, 10)
    for row in t[::3]:
        row["features"] = dict(row["features"], nucleolus_ratio=None, ring_e_rel=None)
    res = nr.classify_model([{"id": 1, "features": {"area_um2": 100.0}}], t)
    assert res[0]["cls"] in nr.CLASSES


def test_neuron_summary_density():
    s = nr.neuron_summary([{"cls": "neuron"}, {"cls": "neuron"}, {"cls": "non_neuron"}, {"cls": "non_neuron"}], 0.5)
    assert s["neuron_count"] == 2 and s["percent_neurons"] == 50.0 and s["neuronal_density_per_mm2"] == 4.0
    assert nr.neuron_summary([], None)["neuronal_density_per_mm2"] is None


# ---------------------------------------------------------------------- API
def post_features(tissue, **over):
    items = [{"id": n["id"], "contour": n["contour"], "area_um2": n["area_um2"]} for n in tissue["nuclei"]]
    data = {"um_per_px": "0.5", "nuclei": json.dumps(items), **over}
    return client.post("/he/neuron/features", files={"file": ("a.png", tissue["data"], "image/png")}, data=data)


def test_api_features_then_classify_rules(tissue):
    r = post_features(tissue)
    assert r.status_code == 200
    j = r.json()
    assert len(j["features"]) == 36 and j["ref"]["h_ref"] > 0
    c = client.post("/he/neuron/classify", json={
        "mode": "rules", "rules": {"min_area_um2": 60},
        "nuclei": [{"id": f["id"], "features": f} for f in j["features"]]})
    assert c.status_code == 200
    classes = c.json()["classes"]
    assert sum(x["cls"] == "neuron" for x in classes) == 18
    assert c.json()["summary"]["neuron_count"] == 18


def test_api_classify_model_and_evaluate(tissue):
    train = [{"features": t["features"], "label": t["label"]} for t in training_set(tissue, 12)]
    nuclei = [{"id": r["id"], "features": r} for r in tissue["rows"]]
    c = client.post("/he/neuron/classify", json={"mode": "model", "nuclei": nuclei, "training": train})
    assert c.status_code == 200 and len(c.json()["classes"]) == 36
    e = client.post("/he/neuron/evaluate", json={"training": train})
    assert e.status_code == 200 and "holdout" in e.json()


def test_api_validation_errors(tissue):
    assert post_features(tissue, um_per_px="0").status_code == 422
    assert post_features(tissue, nuclei="not json").status_code == 422
    assert post_features(tissue, ring_um="50").status_code == 422
    nuclei = [{"id": 1, "features": {"area_um2": 50.0}}]
    assert client.post("/he/neuron/classify", json={"mode": "model", "nuclei": nuclei}).status_code == 422
    assert client.post("/he/neuron/classify", json={"mode": "rules", "nuclei": nuclei, "rules": {"score_threshold": 5}}).status_code == 422
    assert client.post("/he/neuron/classify", json={"mode": "nonsense", "nuclei": nuclei}).status_code == 422
    few = [{"features": {"area_um2": 1.0}, "label": "neuron"}] * 3
    assert client.post("/he/neuron/evaluate", json={"training": few}).status_code == 422
