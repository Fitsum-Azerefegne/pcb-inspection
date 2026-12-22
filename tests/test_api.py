from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.db import configure_db, init_db


@pytest.fixture(scope="module", autouse=True)
def _load_model_once():
    api_main.get_inspector()


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test_inspections.db"
    configure_db(f"sqlite:///{db_path}")
    init_db()
    api_main.STORAGE_DIR = tmp_path / "storage"
    with TestClient(api_main.app) as test_client:
        yield test_client


def _upload(client: TestClient, path: Path, mode: str = "sensitive"):
    with path.open("rb") as f:
        return client.post(
            f"/predict?mode={mode}",
            files={"file": (path.name, f, "image/jpeg")},
        )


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
    resp = _upload(client, good_path, mode="unknown")
    assert resp.status_code == 422


def test_predict_returns_id_and_creates_row(client: TestClient) -> None:
    bad_path = sorted(Path("data/processed/pcb1/test/bad").iterdir())[0]
    resp = _upload(client, bad_path, mode="sensitive")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["id"], int)

    row_resp = client.get(f"/inspections/{data['id']}")
    assert row_resp.status_code == 200
    assert row_resp.json()["filename"] == bad_path.name
    assert client.get(f"/inspections/{data['id']}/image").status_code == 200
    assert client.get(f"/inspections/{data['id']}/heatmap").status_code == 200


def test_predict_good_passes_and_bad_flagged_sensitive(client: TestClient) -> None:
    good_path = Path("data/processed/pcb1/test/good/0025.JPG")
    bad_path = sorted(Path("data/processed/pcb1/test/bad").iterdir())[0]

    r_good = _upload(client, good_path, mode="sensitive")
    assert r_good.status_code == 200
    good_id = r_good.json()["id"]
    assert r_good.json()["verdict"] == "pass"
    assert client.get(f"/inspections/{good_id}").json()["review_status"] == "not_required"

    r_bad = _upload(client, bad_path, mode="sensitive")
    assert r_bad.status_code == 200
    bad_id = r_bad.json()["id"]
    assert r_bad.json()["verdict"] == "flag"
    assert client.get(f"/inspections/{bad_id}").json()["review_status"] == "pending"


def test_list_inspections_and_filters(client: TestClient) -> None:
    good_path = sorted(Path("data/processed/pcb1/test/good").iterdir())[0]
    bad_paths = sorted(Path("data/processed/pcb1/test/bad").iterdir())

    _upload(client, good_path, mode="strict")
    id_bad1 = _upload(client, bad_paths[0], mode="sensitive").json()["id"]
    id_bad2 = _upload(client, bad_paths[1], mode="sensitive").json()["id"]
    client.post(f"/inspections/{id_bad1}/review", json={"decision": "confirmed_defect"})

    all_items = client.get("/inspections").json()
    assert len(all_items) == 3
    assert all_items[0]["id"] > all_items[1]["id"] > all_items[2]["id"]
    assert "heatmap_png_base64" not in all_items[0]

    pending_flags = client.get("/inspections?verdict=flag&status=pending").json()
    assert len(pending_flags) == 1
    assert pending_flags[0]["id"] == id_bad2

    confirmed = client.get("/inspections?status=confirmed_defect").json()
    assert len(confirmed) == 1
    assert confirmed[0]["id"] == id_bad1

    passed = client.get("/inspections?verdict=pass").json()
    assert len(passed) == 1


def test_review_changes_status_and_sets_reviewed_at(client: TestClient) -> None:
    bad_path = sorted(Path("data/processed/pcb1/test/bad").iterdir())[0]
    bad_id = _upload(client, bad_path, mode="sensitive").json()["id"]

    r_rev = client.post(
        f"/inspections/{bad_id}/review",
        json={"decision": "confirmed_defect", "note": "Scratch on trace"},
    )
    assert r_rev.status_code == 200
    body = r_rev.json()
    assert body["review_status"] == "confirmed_defect"
    assert body["reviewer_note"] == "Scratch on trace"
    assert body["reviewed_at"] is not None


def test_review_twice_returns_409(client: TestClient) -> None:
    bad_path = sorted(Path("data/processed/pcb1/test/bad").iterdir())[0]
    bad_id = _upload(client, bad_path, mode="sensitive").json()["id"]

    r1 = client.post(f"/inspections/{bad_id}/review", json={"decision": "confirmed_defect"})
    assert r1.status_code == 200

    r2 = client.post(f"/inspections/{bad_id}/review", json={"decision": "false_alarm"})
    assert r2.status_code == 409


def test_review_passed_image_returns_409(client: TestClient) -> None:
    good_path = sorted(Path("data/processed/pcb1/test/good").iterdir())[0]
    good_resp = _upload(client, good_path, mode="strict").json()
    assert good_resp["verdict"] == "pass"

    r_rev = client.post(
        f"/inspections/{good_resp['id']}/review",
        json={"decision": "false_alarm"},
    )
    assert r_rev.status_code == 409


def test_stats_numbers_after_known_actions(client: TestClient) -> None:
    good_path = sorted(Path("data/processed/pcb1/test/good").iterdir())[0]
    bad_paths = sorted(Path("data/processed/pcb1/test/bad").iterdir())

    _upload(client, good_path, mode="strict")
    id1 = _upload(client, bad_paths[0], mode="sensitive").json()["id"]
    id2 = _upload(client, bad_paths[1], mode="sensitive").json()["id"]
    _upload(client, bad_paths[2], mode="sensitive")

    client.post(f"/inspections/{id1}/review", json={"decision": "confirmed_defect"})
    client.post(f"/inspections/{id2}/review", json={"decision": "false_alarm"})

    stats = client.get("/stats").json()
    assert stats["total"] == 4
    assert stats["flagged"] == 3
    assert stats["pending_reviews"] == 1
    assert stats["confirmed_defects"] == 1
    assert stats["false_alarms"] == 1
    assert stats["confirmed_false_alarm_rate"] == pytest.approx(0.5)
