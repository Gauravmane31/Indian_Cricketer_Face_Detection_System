"""Phase 2.4 tests: metadata verification proposals, source/career-span validation,
human approval workflow, record_version & audit_history integrity, homonyms,
alias collisions, and new-player candidate approval.

All mutating tests operate exclusively on copies inside `tmp_path`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.metadata_review import (
    METADATA_PROPOSALS_PATH,
    NEW_PLAYER_CANDIDATES_PATH,
    apply_metadata_proposal,
    approve_new_player_candidate,
    check_candidate_collisions,
    load_metadata_proposals,
    load_new_player_candidates,
    validate_career_span,
    validate_metadata_source,
    validate_proposal,
)
from src.player_registry import REGISTRY_PATH, load_registry
from src.registry_schema import validate_registry_v2


def _copy_state(tmp_path: Path) -> tuple[Path, Path, Path]:
    reg_copy = tmp_path / "players.json"
    prop_copy = tmp_path / "metadata_proposals.json"
    cand_copy = tmp_path / "new_player_candidates.json"
    shutil.copy2(REGISTRY_PATH, reg_copy)
    shutil.copy2(METADATA_PROPOSALS_PATH, prop_copy)
    shutil.copy2(NEW_PLAYER_CANDIDATES_PATH, cand_copy)
    return reg_copy, prop_copy, cand_copy


def test_real_proposals_and_candidates_are_valid_and_unapplied():
    proposals_data = load_metadata_proposals(METADATA_PROPOSALS_PATH)
    candidates_data = load_new_player_candidates(NEW_PLAYER_CANDIDATES_PATH)
    registry = load_registry(REGISTRY_PATH)
    validate_registry_v2(registry)

    existing_ids = {p["player_id"] for p in registry["players"]}
    assert len(existing_ids) == 329

    proposals = proposals_data["proposals"]
    assert len(proposals) == 27
    seen_prop_ids = set()
    for prop in proposals:
        validate_proposal(prop)
        assert prop["player_id"] in existing_ids
        assert prop["player_id"] not in seen_prop_ids
        seen_prop_ids.add(prop["player_id"])
        assert prop["decision"] == "pending_human_approval"

    # All 7 priority women's alternates must be included.
    priority_7 = {
        "ind_w_harleen_deol",
        "ind_w_ekta_bisht",
        "ind_w_shikha_pandey",
        "ind_w_poonam_yadav",
        "ind_w_rajeshwari_gayakwad",
        "ind_w_radha_yadav",
        "ind_w_taniya_bhatia",
    }
    assert priority_7 <= seen_prop_ids

    # All 26 missing-player candidates must be absent from production registry.
    candidates = candidates_data["candidates"]
    assert len(candidates) == 26
    for cand in candidates:
        assert cand["approval_status"] == "pending_human_approval"
        if cand.get("career_span"):
            validate_career_span(cand["career_span"])
        for src in cand.get("sources", []):
            validate_metadata_source(src)
        collision = check_candidate_collisions(cand, registry_path=REGISTRY_PATH)
        assert collision["id_exists"] is False, f"{cand['candidate_key']} already in registry!"
        assert collision["exact_name_matches"] == [], f"{cand['candidate_key']} name collides!"


def test_source_and_career_span_validation_rejects_bad_inputs():
    with pytest.raises(ValueError, match="source_tier"):
        validate_metadata_source({
            "source_tier": 4,
            "source_name": "Random blog",
            "source_url": None,
            "retrieval_date": "2026-12-23",
        })
    with pytest.raises(ValueError, match="source_url"):
        validate_metadata_source({
            "source_tier": 1,
            "source_name": "BCCI",
            "source_url": "ftp://example.com/bad",
            "retrieval_date": "2026-12-23",
        })
    with pytest.raises(ValueError, match="cannot precede"):
        validate_career_span({"start_year": 2020, "end_year": 2018, "verified": True})
    with pytest.raises(ValueError, match="non-metadata fields"):
        validate_proposal({
            "player_id": "ind_w_radha_yadav",
            "display_name": "Radha Yadav",
            "verification_status": "verified",
            "proposed_fields": {"image_review_status": "images_approved"},
            "sources": [{
                "source_tier": 1,
                "source_name": "BCCI",
                "source_url": None,
                "retrieval_date": "2026-12-23",
            }],
            "decision": "pending_human_approval",
        })


def test_approve_all_increments_version_preserves_image_and_eligibility_state(tmp_path: Path):
    reg_copy, prop_copy, _ = _copy_state(tmp_path)
    before = next(p for p in load_registry(reg_copy)["players"] if p["player_id"] == "ind_w_radha_yadav")
    assert before["record_version"] == 1
    assert before["image_review_status"] == "image_review_pending"
    assert before["dataset_eligibility_status"] == "not_eligible"

    result = apply_metadata_proposal(
        player_id="ind_w_radha_yadav",
        decision="approve_all",
        reviewer="test_human_reviewer",
        notes="Verified against BCCI and WPL records.",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert result["record_modified"] is True
    assert result["record_version"] == 2
    assert result["metadata_status"] == "metadata_verified"
    assert result["metadata_verified"] is True
    assert result["image_review_status"] == "image_review_pending"
    assert result["dataset_eligibility_status"] == "not_eligible"

    reg_after = load_registry(reg_copy)
    validate_registry_v2(reg_after)
    assert len(reg_after["players"]) == 329
    after = next(p for p in reg_after["players"] if p["player_id"] == "ind_w_radha_yadav")
    assert after["career_span"]["start_year"] == 2018
    assert len(after["metadata_sources"]) == 2
    assert after["audit_history"][-1]["event_type"] == "human_metadata_verification"
    assert after["audit_history"][-1]["actor_type"] == "human_reviewer"
    assert after["audit_history"][-1]["actor"] == "test_human_reviewer"


def test_approve_selected_and_conflicting_sources_and_reject(tmp_path: Path):
    reg_copy, prop_copy, _ = _copy_state(tmp_path)

    # Partial field approval on Harleen Deol keeps metadata_verified False.
    partial = apply_metadata_proposal(
        player_id="ind_w_harleen_deol",
        decision="approve_selected",
        selected_fields=["full_name", "batting_style"],
        reviewer="test_reviewer",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert partial["record_modified"] is True
    assert partial["metadata_status"] == "needs_review"
    assert partial["metadata_verified"] is False
    harleen = next(p for p in load_registry(reg_copy)["players"] if p["player_id"] == "ind_w_harleen_deol")
    assert harleen["full_name"] == "Harleen Kaur Deol"
    assert harleen["career_status"] == "unverified"  # unselected field untouched!

    # Conflicting sources decision marks needs_review without overwriting career fields.
    conflict = apply_metadata_proposal(
        player_id="ind_w_veda_krishnamurthy",
        decision="conflicting_sources",
        reviewer="test_reviewer",
        notes="T20I debut date discrepancy unresolved.",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert conflict["metadata_status"] == "needs_review"
    assert conflict["metadata_verified"] is False
    veda = next(p for p in load_registry(reg_copy)["players"] if p["player_id"] == "ind_w_veda_krishnamurthy")
    assert veda["dataset_eligibility_status"] == "duplicate_conflict"  # preserved!

    # Reject decision leaves player untouched.
    before_rej = next(p for p in load_registry(reg_copy)["players"] if p["player_id"] == "ind_w_ekta_bisht")
    rej = apply_metadata_proposal(
        player_id="ind_w_ekta_bisht",
        decision="reject",
        reviewer="test_reviewer",
        notes="Insufficient primary-source corroboration.",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    assert rej["record_modified"] is False
    assert rej["record_version"] == before_rej["record_version"]


def test_refuses_to_overwrite_tier1_verified_with_tier3_source(tmp_path: Path):
    reg_copy, prop_copy, _ = _copy_state(tmp_path)
    # First verify Radha Yadav with Tier 1+2 proposal.
    apply_metadata_proposal(
        player_id="ind_w_radha_yadav",
        decision="approve_all",
        reviewer="reviewer_a",
        registry_path=reg_copy,
        proposals_path=prop_copy,
    )
    # Replace proposal with Tier 3-only source and attempt overwrite.
    props = json.loads(prop_copy.read_text(encoding="utf-8"))
    for p in props["proposals"]:
        if p["player_id"] == "ind_w_radha_yadav":
            p["decision"] = "pending_human_approval"
            p["sources"] = [{
                "source_tier": 3,
                "source_name": "Blog summary",
                "source_url": None,
                "retrieval_date": "2026-12-23",
            }]
    prop_copy.write_text(json.dumps(props, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="weaker source tier"):
        apply_metadata_proposal(
            player_id="ind_w_radha_yadav",
            decision="approve_all",
            reviewer="reviewer_b",
            registry_path=reg_copy,
            proposals_path=prop_copy,
        )


def test_approve_new_player_candidate_requires_reviewer_and_supports_homonym(tmp_path: Path):
    reg_copy, _, cand_copy = _copy_state(tmp_path)
    with pytest.raises(ValueError, match="reviewer"):
        approve_new_player_candidate(
            candidate_key="cand_m_arshdeep_singh",
            reviewer="   ",
            registry_path=reg_copy,
            candidates_path=cand_copy,
        )

    res = approve_new_player_candidate(
        candidate_key="cand_m_arshdeep_singh",
        reviewer="test_human_reviewer",
        registry_path=reg_copy,
        candidates_path=cand_copy,
    )
    assert res["approved_player_id"] == "ind_m_arshdeep_singh"
    assert res["image_review_status"] == "awaiting_images"
    assert res["dataset_eligibility_status"] == "not_eligible"
    assert len(load_registry(reg_copy)["players"]) == 330

    # Conservative safeguard: colliding with an existing undisambiguated record is rejected.
    cands = json.loads(cand_copy.read_text(encoding="utf-8"))
    cands["candidates"].append({
        "candidate_key": "cand_m_amit_mishra_domestic",
        "proposed_full_name": "Amit Mishra",
        "gender_category": "men",
        "aliases": [],
        "homonym_disambiguator": "1991 UP pacer",
        "level": "domestic",
        "participation_categories": ["domestic"],
        "career_status": "active",
        "career_span": {"start_year": None, "end_year": None, "verified": False},
        "playing_role": "bowler",
        "teams": ["Uttar Pradesh"],
        "competitions": ["Ranji Trophy"],
        "inclusion_evidence": "Synthetic homonym test record.",
        "approval_status": "pending_human_approval",
        "sources": [],
    })
    # Two distinct homonyms that EACH supply a disambiguator can coexist safely.
    cands["candidates"].extend([
        {
            "candidate_key": "cand_m_homonym_one",
            "proposed_full_name": "Vikram TestPlayer",
            "gender_category": "men",
            "aliases": [],
            "homonym_disambiguator": "1990 Mumbai batter",
            "level": "domestic",
            "participation_categories": ["domestic"],
            "career_status": "retired",
            "career_span": {"start_year": None, "end_year": None, "verified": False},
            "playing_role": "batter",
            "teams": ["Mumbai"],
            "competitions": ["Ranji Trophy"],
            "inclusion_evidence": "Synthetic homonym coexistence test.",
            "approval_status": "pending_human_approval",
            "sources": [],
        },
        {
            "candidate_key": "cand_m_homonym_two",
            "proposed_full_name": "Vikram TestPlayer",
            "gender_category": "men",
            "aliases": [],
            "homonym_disambiguator": "2002 Delhi bowler",
            "level": "domestic",
            "participation_categories": ["domestic"],
            "career_status": "active",
            "career_span": {"start_year": None, "end_year": None, "verified": False},
            "playing_role": "bowler",
            "teams": ["Delhi"],
            "competitions": ["Ranji Trophy"],
            "inclusion_evidence": "Synthetic homonym coexistence test.",
            "approval_status": "pending_human_approval",
            "sources": [],
        },
    ])
    cand_copy.write_text(json.dumps(cands, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="collides"):
        approve_new_player_candidate(
            candidate_key="cand_m_amit_mishra_domestic",
            reviewer="test_human_reviewer",
            registry_path=reg_copy,
            candidates_path=cand_copy,
        )

    hom_one = approve_new_player_candidate(
        candidate_key="cand_m_homonym_one",
        reviewer="test_human_reviewer",
        registry_path=reg_copy,
        candidates_path=cand_copy,
    )
    hom_two = approve_new_player_candidate(
        candidate_key="cand_m_homonym_two",
        reviewer="test_human_reviewer",
        registry_path=reg_copy,
        candidates_path=cand_copy,
    )
    assert hom_one["approved_player_id"] != hom_two["approved_player_id"]
    assert any(g["normalized_name"] == "vikramtestplayer" for g in hom_two["potential_homonyms"])
