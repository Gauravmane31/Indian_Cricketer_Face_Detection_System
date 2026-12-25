"""Phase 2 API tests: thumbnails, duplicate resolution, batch review, readiness, audit log."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_duplicate_groups_and_readiness_endpoints(client):
    dups = client.get("/api/dataset/duplicates", params={"cross_identity_only": True})
    assert dups.status_code == 200
    assert dups.json()["total"] == 19
    assert dups.json()["summary"]["unresolved_cross_identity_groups"] == 19

    readiness = client.get("/api/dataset/readiness", params={"min_approved": 10})
    assert readiness.status_code == 200
    assert readiness.json()["by_gender"]["men"]["ready_for_training"] == 0
    assert readiness.json()["by_gender"]["women"]["ready_for_training"] == 0
    assert readiness.json()["by_gender"]["men"]["duplicate_conflicts"] == 16
    assert readiness.json()["by_gender"]["women"]["duplicate_conflicts"] == 14


def test_image_preview_serves_thumbnail_and_blocks_path_traversal(client):
    bad = client.get("/api/dataset/image", params={"item_id": "../../etc/passwd"})
    assert bad.status_code == 400

    missing = client.get("/api/dataset/image", params={"item_id": "NoSuchPlayer/missing.jpg"})
    assert missing.status_code == 404

    ok = client.get("/api/dataset/image", params={"item_id": "Smriti Mandhana/Image_1.jpg", "thumb": True})
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "image/jpeg"
    assert len(ok.content) > 100


def test_batch_review_rejects_mixed_players_and_accepts_same_player(client, monkeypatch, tmp_path):
    from src import dataset_ingestion as ing_mod
    from src import duplicate_review as dup_mod

    monkeypatch.setattr(ing_mod, "REVIEW_OVERRIDES_PATH", tmp_path / "decisions.json")
    monkeypatch.setattr(dup_mod, "AUDIT_LOG_PATH", tmp_path / "audit.jsonl")

    mixed = client.post(
        "/api/dataset/review/batch",
        json={
            "items": [
                {"item_id": "Virat Kohli/Image_1.jpg", "player_id": "ind_m_virat_kohli"},
                {"item_id": "Smriti Mandhana/Image_1.jpg", "player_id": "ind_w_smriti_mandhana"},
            ],
            "decision": "Approved",
            "reviewer": "api-tester",
        },
    )
    assert mixed.status_code == 400

    same = client.post(
        "/api/dataset/review/batch",
        json={
            "items": [
                {"item_id": "Smriti Mandhana/Image_1.jpg", "player_id": "ind_w_smriti_mandhana"},
                {"item_id": "Smriti Mandhana/Image_2.jpg", "player_id": "ind_w_smriti_mandhana"},
            ],
            "decision": "Approved",
            "reviewer": "api-tester",
        },
    )
    assert same.status_code == 200
    assert same.json()["count"] == 2

    log = client.get("/api/dataset/audit-log", params={"limit": 10})
    assert log.status_code == 200
    assert log.json()["count"] == 2


def test_duplicate_resolution_endpoint_isolated(client, monkeypatch, tmp_path):
    from src import duplicate_review as dup_mod

    dups = client.get("/api/dataset/duplicates", params={"cross_identity_only": True}).json()
    gid = dups["groups"][0]["group_id"]
    monkeypatch.setattr(dup_mod, "DUPLICATE_DECISIONS_PATH", tmp_path / "dup_dec.json")
    monkeypatch.setattr(dup_mod, "DUPLICATE_GROUPS_PATH", tmp_path / "dup_groups.json")
    monkeypatch.setattr(dup_mod, "AUDIT_LOG_PATH", tmp_path / "audit.jsonl")

    res = client.post(
        "/api/dataset/duplicates/resolve",
        json={"group_id": gid, "decision": "exclude", "reviewer": "api-tester", "notes": "Collision check."},
    )
    assert res.status_code == 200
    assert res.json()["decision"] == "exclude"


def test_first_cohort_endpoint_and_cohort_only_queue(client):
    cohort = client.get("/api/dataset/cohort", params={"min_approved": 10})
    assert cohort.status_code == 200
    data = cohort.json()
    assert data["by_gender"]["men"]["selected_players"] == 15
    assert data["by_gender"]["women"]["selected_players"] == 8
    assert data["overall"]["duplicate_conflicts"] == 0
    assert data["overall"]["ready_for_training"] == 0
    assert data["overall"]["approved_images"] == 0

    q = client.get("/api/dataset/review-queue", params={"cohort_only": True, "limit": 10})
    assert q.status_code == 200
    assert q.json()["total"] == 535
    assert all(
        item["player_id"] in {p["player_id"] for p in [*data["men_cohort"], *data["women_cohort"]]}
        for item in q.json()["items"]
    )
