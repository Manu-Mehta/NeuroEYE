import numpy as np
from fastapi.testclient import TestClient
from scipy import stats

from app.main import app

client = TestClient(app)
Q = stats.norm.ppf((np.arange(5) + 0.5) / 5)


def rows(shift=5.0, animal_col="animal"):
    out = []
    for region in ("Cortex", "Hippocampus – CA1"):
        for grp, s in (("Control", 0.0), ("Test 1", shift)):
            for an in range(5):
                for roi in range(2):                          # two ROIs per animal
                    out.append({"group": grp, animal_col: f"{grp[0]}{an}", "region": region,
                                "pyknotic_percent": 10 + s + Q[an] + 0.2 * (roi - 0.5),
                                "neuron_density": 100 + 4 * Q[(an + (grp == "Test 1")) % 5]})
    return out


def post(**kw):
    body = {"rows": rows(), "parameters": ["pyknotic_percent", "neuron_density"]} | kw
    return client.post("/stats/analyze", json=body)


def test_info():
    r = client.get("/stats/info").json()
    assert "welch" in r["two_group_tests"] and "kruskal" in r["multi_group_tests"]


def test_analyze_uses_animals_not_rois():
    r = post()
    assert r.status_code == 200
    j = r.json()
    assert j["n_animals"] == 10 and len(j["animal_level"]) == 20          # 10 animals x 2 regions
    d = {(x["region"], x["parameter"]): x for x in j["details"]}
    assert len(d) == 4 and all(x["n_total"] == 10 for x in d.values())      # n = animals (10), not 20 ROIs
    x = d[("Cortex", "pyknotic_percent")]
    assert x["p"] < 0.001 and x["stars"] in ("***", "****") and x["reason"] and x["allowed_tests"]
    assert d[("Cortex", "neuron_density")]["p"] > 0.05


def test_override_and_json_has_no_nan():
    r = post(overrides=[{"region": "Cortex", "parameter": "pyknotic_percent", "test": "mannwhitney"}])
    j = r.json()
    x = next(i for i in j["details"] if i["region"] == "Cortex" and i["parameter"] == "pyknotic_percent")
    assert x["test"] == "mannwhitney" and x["overridden"]
    assert "NaN" not in r.text


def test_group_filter_and_correction():
    rr = rows()
    for i, row in enumerate(rr):                      # a third group to force an ANOVA family
        if i % 4 == 0:
            row["group"] = "Test 2"
            row["pyknotic_percent"] += 20
    r = client.post("/stats/analyze", json={"rows": rr, "parameters": ["pyknotic_percent"], "correction": "bonferroni"})
    assert r.status_code == 200
    r2 = client.post("/stats/analyze", json={"rows": rr, "parameters": ["pyknotic_percent"], "groups": ["Control", "Test 1"]})
    assert all(x["k"] == 2 for x in r2.json()["details"])


def test_bad_requests():
    assert client.post("/stats/analyze", json={"rows": [], "parameters": ["x"]}).status_code == 422
    assert post(parameters=["nope"]).status_code == 422
    assert client.post("/stats/analyze", json={"rows": [{"group": "a", "animal": "1", "x": 1}], "parameters": ["x"],
                                               "overrides": [{"region": "r", "parameter": "x", "test": "bogus"}]}).status_code == 422


def test_rows_without_animal_are_dropped():
    rr = rows() + [{"group": "Control", "animal": "  ", "region": "Cortex", "pyknotic_percent": 999.0, "neuron_density": 1.0}]
    j = client.post("/stats/analyze", json={"rows": rr, "parameters": ["pyknotic_percent"]}).json()
    assert j["rows_without_animal"] == 1 and j["n_animals"] == 10
