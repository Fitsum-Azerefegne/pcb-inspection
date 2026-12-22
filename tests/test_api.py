from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_loaded"] is True
    assert data["default_mode"] == "sensitive"
    assert "strict" in data["thresholds"]
    assert "sensitive" in data["thresholds"]


def test_predict_good_and_bad_images(client: TestClient) -> None:
    good_path = sorted(Path("data/processed/pcb1/test/good").iterdir())[0]
    bad_path = sorted(Path("data/processed/pcb1/test/bad").iterdir())[0]

    with good_path.open("rb") as f:
        resp_good = client.post(
            "/predict?mode=sensitive",
            files={"file": (good_path.name, f, "image/jpeg")},
        )
    assert resp_good.status_code == 200
    good_data = resp_good.json()
    assert good_data["verdict"] in ("pass", "flag")
    assert good_data["mode"] == "sensitive"
    assert isinstance(good_data["raw_score"], float)
    assert len(good_data["heatmap_png_base64"]) > 0

    with bad_path.open("rb") as f:
        resp_bad = client.post(
            "/predict?mode=sensitive",
            files={"file": (bad_path.name, f, "image/jpeg")},
        )
    assert resp_bad.status_code == 200
    bad_data = resp_bad.json()
    assert bad_data["verdict"] == "flag"


def test_predict_rejects_text_file(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400


def test_predict_rejects_invalid_mode(client: TestClient) -> None:
    good_path = sorted(Path("data/processed/pcb1/test/good").iterdir())[0]
    with good_path.open("rb") as f:
        resp = client.post(
            "/predict?mode=unknown",
            files={"file": (good_path.name, f, "image/jpeg")},
        )
    assert resp.status_code == 422
