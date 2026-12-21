import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scipy import ndimage as ndi

from app.main import app
from app.modules.he import neurons as nr
from app.modules.he import pyknosis as pk
from app.modules.he import segmentation as seg
from app.modules.he import stain

client = TestClient(app)
UM = 0.25          # 40x-like: 0.25 um per pixel


def make_tissue(seed=1, grid=5, spacing=160):
    """pyknotic = small + very dark + round (half with a hypereosinophilic halo).
    Decoys: small_pale (small but not dark), large_dark (dark but big), elongated_dark (small, dark, not round)."""
    rng = np.random.default_rng(seed)
    size = grid * spacing
    yy, xx = np.mgrid[:size, :size]
    h = np.zeros((size, size), np.float32)
    e = np.full((size, size), 0.25, np.float32)
    kinds = ["pyknotic"] * 5 + ["normal"] * 12 + ["small_pale"] * 3 + ["large_dark"] * 3 + ["elongated_dark"] * 2
    rng.shuffle(kinds)
    truth = []
    for i, k in enumerate(kinds):
        gy, gx = divmod(i, grid)
        cx = gx * spacing + spacing / 2 + rng.uniform(-10, 10)
        cy = gy * spacing + spacing / 2 + rng.uniform(-10, 10)
        dx, dy = xx - cx, yy - cy
        if k == "elongated_dark":
            a, b, ang = 3.5 / UM, 1.3 / UM, rng.uniform(0, np.pi)
            u = dx * np.cos(ang) + dy * np.sin(ang)
            v = -dx * np.sin(ang) + dy * np.cos(ang)
            body, dens = np.clip((1 - np.hypot(u / a, v / b)) * min(a, b) / 1.2 + 0.5, 0, 1), 1.6
        else:
            r_um = {"pyknotic": rng.uniform(1.8, 2.2), "normal": rng.uniform(4, 5), "small_pale": 2.0, "large_dark": 4.5}[k]
            dens = {"pyknotic": 1.6, "normal": 0.7, "small_pale": 0.5, "large_dark": 1.6}[k]
            d = np.hypot(dx, dy)
            r = r_um / UM
            body = np.clip((r - d) / 1.5 + 0.5, 0, 1)
            if k == "pyknotic" and i % 2 == 0:
                e += np.clip((r + 14 - d) / 8, 0, 1) * np.clip((d - r) / 2, 0, 1) * 0.6
        h = np.maximum(h, body * dens)
        truth.append((cx, cy, k))
    e += 0.3 * ndi.gaussian_filter(rng.normal(size=(size, size)), 8)
    od = h[..., None] * stain.STAIN_VECTORS[0] + e[..., None] * stain.STAIN_VECTORS[1]
    rgb = stain.od_to_rgb(od.astype(np.float32)).astype(np.float32) + rng.normal(0, 2.5, (size, size, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8), truth


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


@pytest.fixture(scope="module")
def tissue():
    rgb, truth = make_tissue()
    data = png(rgb)
    out = seg.segment_image(data, UM, seg.SegParams(threshold_scale=0.5, diameter_um=5, min_area_um2=4, max_area_um2=400))
    rows, ref, _ = nr.compute_features(data, UM, out["nuclei"])
    kinds = {}
    for n in out["nuclei"]:
        d = [np.hypot(n["cx"] - t[0], n["cy"] - t[1]) for t in truth]
        j = int(np.argmin(d))
        assert d[j] < 12
        kinds[n["id"]] = truth[j][2]
    prow = [{"id": r["id"], "features": r, "touches_border": n["touches_border"]} for r, n in zip(rows, out["nuclei"])]
    return {"nuclei": out["nuclei"], "rows": rows, "kinds": kinds, "prow": prow}


def flagged(tissue, rules):
    res = pk.classify(tissue["prow"], rules)
    return {tissue["kinds"][c["id"]] for c in res if c["status"] == "pyknotic"}, res


def count(tissue, rules, kind):
    res = pk.classify(tissue["prow"], rules)
    return sum(1 for c in res if tissue["kinds"][c["id"]] == kind and c["status"] == "pyknotic")


# --------------------------------------------------------- extra features
def test_step7_features_are_measured(tissue):
    for r in tissue["rows"]:
        for k in ("h_max_od", "h_std_od", "gray_mean", "gray_min", "gray_std"):
            assert r[k] is not None
        assert r["gray_min"] <= r["gray_mean"] <= 255 and r["h_max_od"] >= r["h_mean_od"] > 0
    mean = lambda kind, key: np.mean([r[key] for r in tissue["rows"] if tissue["kinds"][r["id"]] == kind])
    assert mean("pyknotic", "gray_mean") < mean("normal", "gray_mean") - 15        # pyknotic nuclei are darker
    assert mean("pyknotic", "gray_min") < mean("normal", "gray_min")
    assert mean("pyknotic", "area_um2") < 0.4 * mean("normal", "area_um2")


# ---------------------------------------------------------------- detection
def test_default_rules_find_exactly_the_pyknotic_nuclei(tissue):
    kinds, res = flagged(tissue, pk.PyknosisRules())
    assert kinds == {"pyknotic"}
    assert sum(c["status"] == "pyknotic" for c in res) == 5
    assert all(set(c["passed"]) == {"area", "hyper", "shape"} for c in res if c["status"] == "pyknotic")


def test_each_criterion_matters(tissue):
    assert count(tissue, pk.PyknosisRules(use_area=False), "large_dark") == 3             # big dark nuclei need the size criterion
    assert count(tissue, pk.PyknosisRules(use_hyper=False), "small_pale") == 3            # small pale nuclei need the darkness criterion
    assert count(tissue, pk.PyknosisRules(use_shape=False), "elongated_dark") == 2        # elongated nuclei need the roundness criterion
    for kind in ("large_dark", "small_pale", "elongated_dark", "normal"):
        assert count(tissue, pk.PyknosisRules(), kind) == 0


def test_thresholds_are_adjustable(tissue):
    assert count(tissue, pk.PyknosisRules(max_area_um2=5), "pyknotic") == 0
    assert count(tissue, pk.PyknosisRules(min_h_rel=4.9), "pyknotic") == 0
    assert count(tissue, pk.PyknosisRules(min_circularity=1.0, min_solidity=1.0), "pyknotic") < 5       # stricter shape -> fewer
    assert count(tissue, pk.PyknosisRules(max_area_um2=500, min_h_rel=0.5, min_circularity=0.3, min_solidity=0.3), "normal") == 12


def test_absolute_od_basis(tissue):
    assert flagged(tissue, pk.PyknosisRules(hyper_basis="absolute", min_h_od=1.0))[0] == {"pyknotic"}
    assert count(tissue, pk.PyknosisRules(hyper_basis="absolute", min_h_od=2.9), "pyknotic") == 0


def test_optional_hypereosinophilic_cytoplasm(tissue):
    with_halo = count(tissue, pk.PyknosisRules(use_eosin=True), "pyknotic")
    assert 0 < with_halo < 5                                                              # only the ones with an eosinophilic halo
    res = pk.classify(tissue["prow"], pk.PyknosisRules(use_eosin=True))
    assert all("eosin" in c["passed"] for c in res if c["status"] == "pyknotic")


def test_at_least_n_of_enabled_criteria(tissue):
    all_three = count(tissue, pk.PyknosisRules(), "elongated_dark") + count(tissue, pk.PyknosisRules(), "large_dark")
    two_of_three = (count(tissue, pk.PyknosisRules(require_all=False, min_passed=2), "elongated_dark")
                    + count(tissue, pk.PyknosisRules(require_all=False, min_passed=2), "large_dark"))
    assert all_three == 0 and two_of_three == 5            # elongated: area+hyper pass; large: hyper+shape pass


# ------------------------------------------------------------ edge handling
def test_edge_cut_nuclei_are_not_evaluated(tissue):
    rows = [dict(r, touches_border=True) for r in tissue["prow"]]
    res = pk.classify(rows, pk.PyknosisRules())
    assert all(c["status"] == "not_evaluated" for c in res)
    res2 = pk.classify(rows, pk.PyknosisRules(exclude_border=False))
    assert sum(c["status"] == "pyknotic" for c in res2) == 5


def test_missing_features_never_flag_pyknosis():
    res = pk.classify([{"id": 1, "features": {}}, {"id": 2, "features": {"area_um2": 10.0, "h_rel": None}}], pk.PyknosisRules())
    assert [c["status"] for c in res] == ["normal", "normal"]


def test_invalid_rules_are_rejected():
    for bad in (dict(use_area=False, use_hyper=False, use_shape=False, use_eosin=False), dict(hyper_basis="x"),
                dict(max_area_um2=0), dict(min_circularity=1.5), dict(require_all=False, min_passed=4)):
        with pytest.raises(ValueError):
            pk.PyknosisRules.from_dict(bad)
    pk.PyknosisRules.from_dict({"unknown_key": 1})          # unknown keys are ignored


# ------------------------------------------------------------------ summary
def test_summary_percent_density_and_shape(tissue):
    res = pk.classify(tissue["prow"], pk.PyknosisRules())
    s = pk.summarize([c["status"] for c in res], tissue["rows"], 0.04)
    assert s["pyknotic_count"] == 5 and s["normal_count"] == 20 and s["evaluated"] == 25 and s["not_evaluated"] == 0
    assert s["pyknotic_percent"] == pytest.approx(20.0)
    assert s["pyknotic_density_per_mm2"] == pytest.approx(5 / 0.04)
    assert 5 < s["pyknotic_mean_area_um2"] < 30 and s["pyknotic_mean_area_um2"] < s["normal_mean_area_um2"]
    assert s["pyknotic_mean_circularity"] > 0.9 and 0 <= s["pyknotic_mean_eccentricity"] < 1


def test_summary_excludes_unevaluated_from_percent():
    feats = [{"area_um2": 10.0, "circularity": 1.0}] * 4
    s = pk.summarize(["pyknotic", "normal", "not_evaluated", "not_evaluated"], feats, None)
    assert s["evaluated"] == 2 and s["pyknotic_percent"] == 50.0 and s["not_evaluated"] == 2
    assert s["pyknotic_density_per_mm2"] is None
    empty = pk.summarize([], [], 1.0)
    assert empty["pyknotic_percent"] is None and empty["pyknotic_mean_area_um2"] is None


# ---------------------------------------------------------------------- API
def test_api_classify(tissue):
    r = client.post("/he/pyknosis/classify", json={"nuclei": tissue["prow"], "rules": {"max_area_um2": 30}})
    assert r.status_code == 200
    res = r.json()["results"]
    assert len(res) == 25 and sum(c["status"] == "pyknotic" for c in res) == 5
    r2 = client.post("/he/pyknosis/classify", json={"nuclei": tissue["prow"]})
    assert r2.status_code == 200 and r2.json()["results"] == res            # default rules = same as the explicit ones


def test_api_validation(tissue):
    n = tissue["prow"][:2]
    assert client.post("/he/pyknosis/classify", json={"nuclei": n, "rules": {"hyper_basis": "x"}}).status_code == 422
    assert client.post("/he/pyknosis/classify", json={"nuclei": n, "rules": {"use_area": False, "use_hyper": False, "use_shape": False}}).status_code == 422
    assert client.post("/he/pyknosis/classify", json={"rules": {}}).status_code == 422
    assert client.post("/he/pyknosis/classify", json={"nuclei": []}).json() == {"results": []}
