import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _png_bytes(size=(600, 400)):
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 120, 180)).save(buf, "PNG")
    return buf.getvalue()


def _tiff16_bytes():
    import numpy as np
    arr = (np.random.rand(100, 120) * 65535).astype("uint16")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "TIFF")
    return buf.getvalue()


def test_inspect_png():
    r = client.post("/images/inspect", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert (j["width"], j["height"]) == (600, 400)
    assert j["thumbnail"].startswith("data:image/png;base64,")


def test_inspect_tiff16():
    r = client.post("/images/inspect", files={"file": ("a.tif", _tiff16_bytes(), "image/tiff")})
    assert r.status_code == 200
    assert (r.json()["width"], r.json()["height"]) == (120, 100)


def test_inspect_rejects_garbage():
    r = client.post("/images/inspect", files={"file": ("x.tif", b"not an image", "image/tiff")})
    assert r.status_code == 422
