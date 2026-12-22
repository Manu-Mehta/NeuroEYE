from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "he" in r.json()["modules"]


def test_he_parameters():
    r = client.get("/modules/he/parameters")
    assert "pyknotic_percent" in r.json()["parameters"]
