from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.db import configure_db


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("pcb_api_test")
    db_path = tmp_dir / "test_inspections.db"
    configure_db(f"sqlite:///{db_path}")
    api_main.STORAGE_DIR = tmp_dir / "storage"

    with TestClient(api_main.app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_loaded"] is True
    assert data["default_mode"] == "sensitive"
    assert "strict" in data["thresholds"]
    assert "sensitive" in data["thresholds"]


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


def test_predict_persists_and_review_workflow(client: TestClient) -> None:
    # Find a good image that passes in strict mode (highest threshold)
    good_path = sorted(Path("data/processed/pcb1/test/good").iterdir())[0]
    bad_paths = sorted(Path("data/processed/pcb1/test/bad").iterdir())
    bad1_path, bad2_path = bad_paths[0], bad_paths[1]

    # 1. Predict on good image in strict mode -> pass (not_required)
    with good_path.open("rb") as f:
        r_good = client.post(
            "/predict?mode=strict",
            files={"file": (good_path.name, f, "image/jpeg")},
        )
    assert r_good.status_code == 200
    good_data = r_good.json()
    assert "id" in good_data
    good_id = good_data["id"]

    # 2. Predict on two bad images in sensitive mode -> flagged & pending
    with bad1_path.open("rb") as f:
        r_bad1 = client.post(
            "/predict?mode=sensitive",
            files={"file": (bad1_path.name, f, "image/jpeg")},
        )
    assert r_bad1.status_code == 200
    bad1_data = r_bad1.json()
    assert bad1_data["verdict"] == "flag"
    bad1_id = bad1_data["id"]

    with bad2_path.open("rb") as f:
        r_bad2 = client.post(
            "/predict?mode=sensitive",
            files={"file": (bad2_path.name, f, "image/jpeg")},
        )
    assert r_bad2.status_code == 200
    bad2_data = r_bad2.json()
    assert bad2_data["verdict"] == "flag"
    bad2_id = bad2_data["id"]

    # 3. Single inspection + image + heatmap endpoints work
    r_one = client.get(f"/inspections/{bad1_id}")
    assert r_one.status_code == 200
    assert r_one.json()["review_status"] == "pending"

    r_img = client.get(f"/inspections/{bad1_id}/image")
    assert r_img.status_code == 200
    assert len(r_img.content) > 0

    r_hm = client.get(f"/inspections/{bad1_id}/heatmap")
    assert r_hm.status_code == 200
    assert r_hm.headers["content-type"].startswith("image/png")

    # 4. Listing and filtering (newest first, no base64)
    r_list = client.get("/inspections?verdict=flag&status=pending&limit=10&offset=0")
    assert r_list.status_code == 200
    items = r_list.json()
    assert len(items) == 2
    assert items[0]["id"] > items[1]["id"]
    assert "heatmap_png_base64" not in items[0]

    # 5. Review changes status
    r_rev1 = client.post(
        f"/inspections/{bad1_id}/review",
        json={"decision": "confirmed_defect", "note": "Scratch on trace"},
    )
    assert r_rev1.status_code == 200
    assert r_rev1.json()["review_status"] == "confirmed_defect"
    assert r_rev1.json()["reviewer_note"] == "Scratch on trace"

    # 6. Reviewing twice returns 409
    r_rev_dup = client.post(
        f"/inspections/{bad1_id}/review",
        json={"decision": "false_alarm"},
    )
    assert r_rev_dup.status_code == 409

    # 7. Review second flagged image as false_alarm
    r_rev2 = client.post(
        f"/inspections/{bad2_id}/review",
        json={"decision": "false_alarm", "note": "Lighting glare"},
    )
    assert r_rev2.status_code == 200
    assert r_rev2.json()["review_status"] == "false_alarm"

    # 8. Reviewing a passed image returns 409
    if good_data["verdict"] == "pass":
        r_rev_pass = client.post(
            f"/inspections/{good_id}/review",
            json={"decision": "false_alarm"},
        )
        assert r_rev_pass.status_code == 409

    # 9. Stats are accurate
    r_stats = client.get("/stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert stats["total"] == 3
    assert stats["confirmed_defects"] == 1
    assert stats["false_alarms"] == 1
    assert stats["confirmed_false_alarm_rate"] == pytest.approx(0.5)
