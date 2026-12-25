"""API tests for player registry, coverage, dataset manager, and gender evaluation."""

from __future__ import annotations

import json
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


def test_list_filter_and_get_players(client):
    all_res = client.get("/api/players", params={"limit": 10})
    assert all_res.status_code == 200
    assert all_res.json()["total"] >= 324

    women_res = client.get("/api/players", params={"gender": "women", "limit": 100})
    assert women_res.status_code == 200
    assert women_res.json()["total"] >= 79
    assert all(p["gender_category"] == "women" for p in women_res.json()["items"])

    dhoni_res = client.get("/api/players", params={"q": "M.S. Dhoni"})
    assert dhoni_res.status_code == 200
    assert any(p["display_name"] == "MS Dhoni" for p in dhoni_res.json()["items"])

    single = client.get("/api/players/ind_w_smriti_mandhana")
    assert single.status_code == 200
    assert single.json()["gender_category"] == "women"

    missing = client.get("/api/players/does_not_exist")
    assert missing.status_code == 404


def test_create_player_and_duplicate_conflict(client, monkeypatch, tmp_path):
    from src import player_registry as reg_mod
    from app.api import registry_routes as routes_mod

    temp_reg = tmp_path / "players.json"
    temp_reg.write_text(
        json.dumps({"schema_version": "1.0.0", "players": [], "summary": {}}),
        encoding="utf-8",
    )
    orig_reg = reg_mod.register_new_player
    monkeypatch.setattr(
        routes_mod,
        "register_new_player",
        lambda **kwargs: orig_reg(**kwargs, path=temp_reg),
    )

    ok = client.post(
        "/api/players",
        json={"full_name": "Sample Cricketer", "gender_category": "women", "career_status": "emerging"},
    )
    assert ok.status_code == 201
    dup = client.post(
        "/api/players",
        json={"full_name": "Sample Cricketer", "gender_category": "women"},
    )
    assert dup.status_code == 409


def test_coverage_dataset_summary_and_gender_eval(client):
    cov = client.get("/api/coverage")
    assert cov.status_code == 200
    assert cov.json()["duplicate_checks_passed"] is True

    ds = client.get("/api/dataset/summary")
    assert ds.status_code == 200
    assert ds.json()["total_images_scanned"] == 7687
    assert ds.json()["cross_identity_duplicate_groups"] >= 1

    queue = client.get("/api/dataset/review-queue", params={"gender": "women", "limit": 5})
    assert queue.status_code == 200
    assert len(queue.json()["items"]) == 5

    ge = client.get("/api/evaluation/gender")
    assert ge.status_code == 200
    assert ge.json()["groups"]["women"]["trained_in_v1_model"] == 0
    assert ge.json()["groups"]["men"]["trained_in_v1_model"] == 5
    assert ge.json()["architecture_scale_benchmark"] is not None


def test_submit_review_decision_isolated(client, monkeypatch, tmp_path):
    from src import dataset_ingestion as ing_mod
    from src import duplicate_review as dup_mod

    temp_dec = tmp_path / "decisions.json"
    temp_audit = tmp_path / "audit.jsonl"
    monkeypatch.setattr(ing_mod, "REVIEW_OVERRIDES_PATH", temp_dec)
    monkeypatch.setattr(dup_mod, "AUDIT_LOG_PATH", temp_audit)
    resp = client.post(
        "/api/dataset/review",
        json={
            "item_id": "Smriti Mandhana/Image_1.jpg",
            "player_id": "ind_w_smriti_mandhana",
            "decision": "Approved",
            "reviewer": "pytest-reviewer",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["decision"] == "Approved"
    assert temp_audit.is_file()
