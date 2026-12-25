"""Phase 2.4 API tests for metadata proposals and new-player candidate endpoints."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import registry_routes
from app.main import app
from src.metadata_review import METADATA_PROPOSALS_PATH, NEW_PLAYER_CANDIDATES_PATH
from src.player_registry import REGISTRY_PATH

client = TestClient(app)


def test_metadata_proposals_list_and_filters():
    resp = client.get("/api/registry/metadata-proposals")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 27
    assert data["summary"]["auto_applied"] == 0
    assert data["metrics"]["total_proposals"] == 27
    assert data["metrics"]["with_direct_source_url"] == 4
    assert data["metrics"]["without_direct_source_url"] == 23
    assert data["metrics"]["with_conflicts"] == 6
    assert data["items"][0]["current_record"] is not None

    with_url = client.get("/api/registry/metadata-proposals?has_source_url=yes")
    assert with_url.status_code == 200
    assert with_url.json()["total"] == 4

    with_conflicts = client.get("/api/registry/metadata-proposals?has_conflicts=yes")
    assert with_conflicts.status_code == 200
    assert with_conflicts.json()["total"] == 6

    women_conflicts = client.get(
        "/api/registry/metadata-proposals?gender=women&verification_status=conflicting_sources"
    )
    assert women_conflicts.status_code == 200
    ids = {item["player_id"] for item in women_conflicts.json()["items"]}
    assert ids == {"ind_w_harleen_deol", "ind_w_veda_krishnamurthy"}

    search = client.get("/api/registry/metadata-proposals?q=radha&sort=name")
    assert search.status_code == 200
    assert search.json()["total"] == 1
    assert search.json()["items"][0]["player_id"] == "ind_w_radha_yadav"


def test_candidates_endpoint_returns_uninserted_proposals():
    resp = client.get("/api/registry/candidates?gender=women")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 10
    assert data["summary"]["inserted_into_production_registry"] == 0
    assert all(item["approval_status"] == "pending_human_approval" for item in data["items"])


def test_review_metadata_proposal_endpoint_isolated(tmp_path: Path, monkeypatch):
    reg_copy = tmp_path / "players.json"
    prop_copy = tmp_path / "metadata_proposals.json"
    shutil.copy2(REGISTRY_PATH, reg_copy)
    shutil.copy2(METADATA_PROPOSALS_PATH, prop_copy)

    # Monkeypatch both proposal path and default apply_metadata_proposal call target.
    orig_apply = registry_routes.apply_metadata_proposal

    def _isolated_apply(**kwargs):
        kwargs["registry_path"] = reg_copy
        kwargs["proposals_path"] = prop_copy
        return orig_apply(**kwargs)

    monkeypatch.setattr(registry_routes, "apply_metadata_proposal", _isolated_apply)
    monkeypatch.setattr(registry_routes, "METADATA_PROPOSALS_PATH", prop_copy)

    bad = client.post(
        "/api/registry/metadata-proposals/ind_w_radha_yadav/review",
        json={"decision": "approve_all", "reviewer": "   "},
    )
    assert bad.status_code == 400

    # Reject without reason -> 400.
    bad_rej = client.post(
        "/api/registry/metadata-proposals/ind_w_radha_yadav/review",
        json={"decision": "reject", "reviewer": "qa_reviewer", "notes": ""},
    )
    assert bad_rej.status_code == 400

    # Stale record_version -> 409 Conflict.
    stale = client.post(
        "/api/registry/metadata-proposals/ind_w_radha_yadav/review",
        json={
            "decision": "approve_all",
            "reviewer": "qa_reviewer",
            "expected_record_version": 999,
        },
    )
    assert stale.status_code == 409

    ok = client.post(
        "/api/registry/metadata-proposals/ind_w_radha_yadav/review",
        json={
            "decision": "approve_all",
            "reviewer": "qa_reviewer",
            "notes": "Verified.",
            "expected_record_version": 1,
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["metadata_status"] == "metadata_verified"
    assert body["record_version"] == 2
    assert body["image_review_status"] == "image_review_pending"
    assert body["dataset_eligibility_status"] == "not_eligible"

    # Duplicate submission -> 409 Conflict.
    dup = client.post(
        "/api/registry/metadata-proposals/ind_w_radha_yadav/review",
        json={"decision": "approve_all", "reviewer": "qa_reviewer", "notes": "Verified."},
    )
    assert dup.status_code == 409
    assert NEW_PLAYER_CANDIDATES_PATH.is_file()
