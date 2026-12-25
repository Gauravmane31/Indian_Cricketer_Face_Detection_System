"""Phase 2.4.1 isolated backend safety tests for metadata review workflow.

All mutations operate strictly inside `tmp_path` — live registry/proposal/audit files
are never written.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src import metadata_review as mr
from src.player_registry import REGISTRY_PATH, load_registry
from src.registry_schema import validate_registry_v2


def _copy_state(tmp_path: Path) -> tuple[Path, Path]:
    reg_copy = tmp_path / "players.json"
    prop_copy = tmp_path / "metadata_proposals.json"
    shutil.copy2(REGISTRY_PATH, reg_copy)
    shutil.copy2(mr.METADATA_PROPOSALS_PATH, prop_copy)
    return reg_copy, prop_copy


def test_metrics_computed_from_actual_proposals():
    data = mr.load_metadata_proposals(mr.METADATA_PROPOSALS_PATH)
    m = mr.compute_proposal_metrics(data["proposals"])
    assert m["total_proposals"] == len(data["proposals"]) == 27
    assert m["awaiting_human_review"] == 27
    assert m["with_direct_source_url"] == 4
    assert m["without_direct_source_url"] == 23
    assert m["with_conflicts"] == 6
    assert m["by_verification_status"]["verified"] == 21
    assert m["by_verification_status"]["partially_verified"] == 3
    assert m["by_verification_status"]["conflicting_sources"] == 3


def test_requires_reason_for_reject_and_notes_for_conflicts(tmp_path: Path):
    reg_copy, prop_copy = _copy_state(tmp_path)
    with pytest.raises(ValueError, match="rejection reason"):
        mr.apply_metadata_proposal(
            player_id="ind_w_ekta_bisht",
            decision="reject",
            reviewer="reviewer_1",
            notes="   ",
            registry_path=reg_copy,
            proposals_path=prop_copy,
        )
    with pytest.raises(ValueError, match="conflict"):
        mr.apply_metadata_proposal(
            player_id="ind_w_harleen_deol",
            decision="conflicting_sources",
            reviewer="reviewer_1",
            notes="",
            registry_path=reg_copy,
            proposals_path=prop_copy,
        )


def test_stale_record_version_and_duplicate_submission_raise_conflict(tmp_path: Path):
    reg_copy, prop_copy = _copy_state(tmp_path)
    with pytest.raises(mr.ConflictError, match="Stale record_version"):
        mr.apply_metadata_proposal(
            player_id="ind_w_radha_yadav",
            decision="approve_all",
            reviewer="reviewer_1",
            expected_record_version=99,
            registry_path=reg_copy,
            proposals_path=prop_copy,
        )

    res = mr.apply_metadata_proposal(
        player_id="ind_w_radha_yadav",
        decision="approve_all",
        reviewer="reviewer_1",
        notes="Checked BCCI.",
        expected_record_version=1,
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert res["record_version"] == 2
    assert "previous_values" in res and "new_values" in res

    with pytest.raises(mr.ConflictError, match="Duplicate submission"):
        mr.apply_metadata_proposal(
            player_id="ind_w_radha_yadav",
            decision="approve_all",
            reviewer="reviewer_1",
            notes="Checked BCCI.",
            registry_path=reg_copy,
            proposals_path=prop_copy,
        )


def test_partially_verified_applies_only_selected_fields_and_records_audit_diff(tmp_path: Path):
    reg_copy, prop_copy = _copy_state(tmp_path)
    res = mr.apply_metadata_proposal(
        player_id="ind_w_ekta_bisht",
        decision="partially_verified",
        selected_fields=["full_name", "bowling_style"],
        reviewer="human_reviewer_a",
        notes="Career status still pending retirement confirmation.",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert res["metadata_status"] == "needs_review"
    assert res["metadata_verified"] is False
    assert res["selected_fields"] == ["bowling_style", "full_name"]
    assert res["previous_values"]["bowling_style"] == "unverified"
    assert res["new_values"]["bowling_style"] == "slow_left_arm_orthodox"

    reg = load_registry(reg_copy)
    validate_registry_v2(reg)
    ekta = next(p for p in reg["players"] if p["player_id"] == "ind_w_ekta_bisht")
    assert ekta["career_status"] == "unverified"  # unselected field stays untouched
    assert len(ekta["audit_history"]) == 2  # migration event preserved!
    latest = ekta["audit_history"][-1]
    assert latest["selected_fields"] == ["bowling_style", "full_name"]
    assert latest["previous_values"]["bowling_style"] == "unverified"
    assert latest["new_values"]["bowling_style"] == "slow_left_arm_orthodox"

    props = mr.load_metadata_proposals(prop_copy)
    ekta_prop = next(p for p in props["proposals"] if p["player_id"] == "ind_w_ekta_bisht")
    assert "career_status" in ekta_prop["unresolved_fields"]
    assert props["summary"]["pending_human_approval"] == 26


def test_unresolved_decision_leaves_registry_record_untouched(tmp_path: Path):
    reg_copy, prop_copy = _copy_state(tmp_path)
    before_sha = hashlib.sha256(reg_copy.read_bytes()).hexdigest()
    res = mr.apply_metadata_proposal(
        player_id="ind_w_taniya_bhatia",
        decision="unresolved",
        reviewer="reviewer_1",
        notes="Waiting for direct BCCI profile URL.",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert res["record_modified"] is False
    assert res["record_version"] == 1
    assert hashlib.sha256(reg_copy.read_bytes()).hexdigest() == before_sha


def test_atomic_rollback_restores_players_json_if_proposals_write_fails(tmp_path: Path, monkeypatch):
    reg_copy, prop_copy = _copy_state(tmp_path)
    original_sha = hashlib.sha256(reg_copy.read_bytes()).hexdigest()
    real_write = mr._atomic_write_json

    def _fail_on_proposals(path: Path, payload: dict):
        if Path(path) == prop_copy:
            raise OSError("Simulated disk failure writing proposals")
        return real_write(path, payload)

    monkeypatch.setattr(mr, "_atomic_write_json", _fail_on_proposals)

    with pytest.raises(OSError, match="Simulated disk failure"):
        mr.apply_metadata_proposal(
            player_id="ind_w_radha_yadav",
            decision="approve_all",
            reviewer="reviewer_1",
            registry_path=reg_copy,
            proposals_path=prop_copy,
        )

    assert hashlib.sha256(reg_copy.read_bytes()).hexdigest() == original_sha
