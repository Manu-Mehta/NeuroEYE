import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from scipy import stats

from app.main import app

client = TestClient(app)
Q = stats.norm.ppf((np.arange(5) + 0.5) / 5)


def roi_rows():
    out = []
    for region in ("Cortex", "Hippocampus – CA1"):
        for grp, s in (("Control", 0.0), ("Test 1", 5.0), ("Test 2", 9.0)):
            for an in range(5):
                for roi in range(2):
                    out.append({"group": grp, "animal": f"{grp[-1]}{an}", "region": region,
                                "pyknotic_percent": 10 + s + Q[an] + 0.1 * roi})
    return out


def nuclei_rows():
    rng = np.random.default_rng(0)
    return [{"group": g, "animal": "a", "region": "Cortex", "value": float(rng.normal(60 + k * 10, 8)),
             "pyknotic": bool(rng.random() < 0.1 * (k + 1))} for k, g in enumerate(("Control", "Test 1")) for _ in range(150)]


def render(**kw):
    body = {"kind": "box", "rows": roi_rows(), "parameter": "pyknotic_percent"} | kw
    return client.post("/plots/render", json=body)


def decode(r):
    return base64.b64decode(r.json()["data_base64"])


def test_info():
    assert set(client.get("/plots/info").json()["kinds"]) == {"box", "bar", "violin", "histogram", "pie", "heatmap"}


def test_box_png_with_test_info():
    r = render(region="Cortex", title="Pyknosis", ylabel="% pyknotic")
    assert r.status_code == 200
    j = r.json()
    assert decode(r).startswith(b"\x89PNG") and j["mime"] == "image/png"
    assert j["info"]["test"] and j["info"]["stars"] in ("***", "****") and j["info"]["n_per_group"] == {"Control": 5, "Test 1": 5, "Test 2": 5}


def test_300_dpi_png_svg_pdf():
    img = Image.open(io.BytesIO(decode(render(dpi=300, width_in=4, height_in=3))))
    assert img.size[0] >= 1100
    assert decode(render(fmt="svg")).lstrip().startswith(b"<?xml")
    assert decode(render(fmt="pdf")).startswith(b"%PDF")


def test_every_kind_renders():
    for kind in ("bar", "violin", "heatmap"):
        assert render(kind=kind).status_code == 200, kind
    r = client.post("/plots/render", json={"kind": "histogram", "nuclei": nuclei_rows()})
    assert r.status_code == 200 and r.json()["info"]["warnings"]
    assert client.post("/plots/render", json={"kind": "pie", "nuclei": nuclei_rows(), "region": "Cortex"}).status_code == 200


def test_override_group_filter_and_no_brackets():
    j = render(test="mannwhitney", groups=["Control", "Test 1"]).json()
    assert j["info"]["overridden"] and "Mann-Whitney" in j["info"]["test"]
    assert "test" not in render(brackets=False).json()["info"]


def test_single_group_degrades_gracefully():
    j = render(groups=["Control"]).json()
    assert j["data_base64"] and "test" not in j["info"]


def test_validation_errors():
    assert client.post("/plots/render", json={"kind": "box", "rows": [], "parameter": "x"}).status_code == 422
    assert render(parameter="nope").status_code == 422
    assert render(kind="gauge").status_code == 422
    assert render(dpi=5000).status_code == 422
    assert render(region="Nowhere").status_code == 422
    assert client.post("/plots/render", json={"kind": "pie", "nuclei": [{"group": "A"}]}).status_code == 422


def test_bad_colour_is_ignored():
    assert render(colors={"Control": "red; DROP", "Test 1": "#00ff00"}).status_code == 200
