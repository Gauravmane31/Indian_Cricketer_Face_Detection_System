"""Phase 2.3 API tests for schema v2.0.0 metadata, filters, and homonyms."""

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


def test_players_api_exposes_v2_schema_and_filters(client):
    res = client.get("/api/players", params={"limit": 10})
    assert res.status_code == 200
    body = res.json()
    assert body["schema_version"] == "2.0.0"
    assert body["total"] == 329
    assert "potential_homonyms" in body
    first = body["items"][0]
    for field in (
        "homonym_disambiguator",
        "participation_categories",
        "career_span",
        "metadata_sources",
        "provenance",
        "metadata_status",
        "image_review_status",
        "dataset_eligibility_status",
        "index_status",
        "evaluation_status",
        "record_version",
        "audit_history",
    ):
        assert field in first

    verified = client.get("/api/players", params={"metadata_status": "metadata_verified", "limit": 100})
    assert verified.status_code == 200
    assert verified.json()["total"] == 30

    conflicts = client.get("/api/players", params={"eligibility_status": "duplicate_conflict", "limit": 100})
    assert conflicts.status_code == 200
    assert conflicts.json()["total"] == 30

    eligible = client.get("/api/players", params={"eligibility_status": "dataset_eligible"})
    assert eligible.status_code == 200
    assert eligible.json()["total"] == 0

    historical = client.get("/api/players", params={"participation": "historical"})
    assert historical.status_code == 200
    assert historical.json()["total"] == 3
