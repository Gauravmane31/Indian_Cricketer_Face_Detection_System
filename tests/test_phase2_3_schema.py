"""Phase 2.3 tests: schema v2.0.0 validation, migration, rollback, homonyms, and lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.player_registry import (
    REGISTRY_BACKUP_PATH,
    REGISTRY_PATH,
    find_duplicate_identities,
    find_potential_homonyms,
    load_registry,
    register_new_player,
)
from src.registry_schema import (
    REGISTRY_SCHEMA_VERSION,
    migrate_registry_to_v2,
    rollback_registry_from_backup,
    validate_lifecycle_transition,
    validate_registry_v2,
)
from src.training_readiness import get_training_eligible_player_ids


def test_live_registry_is_valid_v2_and_preserves_all_329_ids():
    reg = load_registry(REGISTRY_PATH)
    bak = json.loads(REGISTRY_BACKUP_PATH.read_text(encoding="utf-8"))
    validate_registry_v2(reg)

    orig_ids = [p["player_id"] for p in bak["players"]]
    mig_ids = [p["player_id"] for p in reg["players"]]
    assert len(orig_ids) == 329
    assert mig_ids == orig_ids

    # Every original field preserved verbatim
    for orig, mig in zip(bak["players"], reg["players"], strict=True):
        for k, v in orig.items():
            assert mig[k] == v, f"Mismatch on {orig['player_id']}.{k}"

    # Migration event distinct from human review
    for rec in reg["players"]:
        assert rec["record_version"] == 1
        assert rec["audit_history"][0]["actor_type"] == "system_migration"
        assert rec["audit_history"][0]["event_type"] == "schema_migration"
        assert rec["career_span"] == {"start_year": None, "end_year": None, "verified": False}
        assert rec["metadata_sources"] == []
        if rec["raw_image_count"] > 0:
            assert rec["image_review_status"] == "image_review_pending"
        else:
            assert rec["image_review_status"] == "awaiting_images"


def test_homonyms_coexist_with_distinct_disambiguators_and_block_without():
    p1 = {
        "player_id": "ind_m_arjun_sharma__delhi_1992",
        "full_name": "Arjun Sharma",
        "display_name": "Arjun Sharma",
        "homonym_disambiguator": "delhi_1992",
        "aliases": ["A. Sharma"],
    }
    p2 = {
        "player_id": "ind_m_arjun_sharma__mumbai_1998",
        "full_name": "Arjun Sharma",
        "display_name": "Arjun Sharma",
        "homonym_disambiguator": "mumbai_1998",
        "aliases": ["A Sharma"],
    }
    assert find_duplicate_identities([p1, p2]) == []
    homonyms = find_potential_homonyms([p1, p2])
    assert len(homonyms) == 1
    assert homonyms[0]["player_ids"] == [p1["player_id"], p2["player_id"]]

    # Exact duplicate (same disambiguator) -> blocked!
    p_dup = {**p2, "player_id": "ind_m_arjun_sharma__copy", "homonym_disambiguator": "delhi_1992"}
    assert find_duplicate_identities([p1, p_dup])[0]["type"] == "exact_duplicate_record"

    # Missing disambiguator -> blocked alias/name collision!
    p_nodis = {**p2, "player_id": "ind_m_arjun_sharma__none", "homonym_disambiguator": None}
    assert find_duplicate_identities([p1, p_nodis])[0]["type"] == "alias_or_name_collision"


def test_register_homonyms_in_v2_registry_and_block_duplicates(tmp_path):
    reg_file = tmp_path / "players.json"
    reg_file.write_text(
        json.dumps({"schema_version": REGISTRY_SCHEMA_VERSION, "players": [], "summary": {}}),
        encoding="utf-8",
    )
    a = register_new_player("Kiran Patel", "men", homonym_disambiguator="gujarat_1990", path=reg_file)
    b = register_new_player("Kiran Patel", "men", homonym_disambiguator="baroda_1996", path=reg_file)
    assert a["player_id"] != b["player_id"]
    assert a["metadata_status"] == "candidate"
    with pytest.raises(ValueError, match="collides|already exists"):
        register_new_player("Kiran Patel", "men", path=reg_file)


def test_migration_is_idempotent_supports_rollback_and_rejects_malformed(tmp_path):
    reg = tmp_path / "players.json"
    bak = tmp_path / "backup.json"
    sample = {
        "schema_version": "1.0.0",
        "players": [{
            "player_id": "ind_w_test",
            "full_name": "Test Player",
            "display_name": "Test Player",
            "aliases": [],
            "gender_category": "women",
            "level": "unverified",
            "career_status": "unverified",
            "playing_role": "unverified",
            "batting_style": "unverified",
            "bowling_style": "unverified",
            "teams": [],
            "competitions": [],
            "source_folder": "Test Player",
            "source_dataset": "kaggle:aviratgupta/indian-cricketers-dataset",
            "license_status": "cc0_declared_unverified_third_party_rights",
            "raw_image_count": 20,
            "valid_face_crop_count": 0,
            "unique_image_count": 20,
            "review_status": "Pending",
            "model_inclusion_status": "registered_not_trained",
            "metadata_verified": False,
            "notes": "",
        }],
    }
    orig_bytes = json.dumps(sample, indent=2).encode("utf-8")
    reg.write_bytes(orig_bytes)

    first = migrate_registry_to_v2(reg, bak)
    assert first["migrated"] is True
    after_first = reg.read_bytes()

    second = migrate_registry_to_v2(reg, bak)
    assert second["migrated"] is False and second["already_v2"] is True
    assert reg.read_bytes() == after_first

    rb = rollback_registry_from_backup(bak, reg)
    assert rb["rolled_back"] is True and rb["matches_backup"] is True
    assert reg.read_bytes() == orig_bytes

    # Refuses malformed source registry without modifying backup
    bad_reg = tmp_path / "bad.json"
    bad_reg.write_text('{"schema_version":"1.0.0"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed"):
        migrate_registry_to_v2(bad_reg, tmp_path / "bad_bak.json")


def test_validate_registry_blocks_upgrading_unverified_cc0_rights():
    reg = load_registry(REGISTRY_PATH)
    tampered = json.loads(json.dumps(reg))
    tampered["players"][0]["provenance"]["verification_status"] = "verified"
    with pytest.raises(ValueError, match="unverified Kaggle CC0"):
        validate_registry_v2(tampered)


def test_lifecycle_transitions_require_evidence_and_no_shortcuts():
    with pytest.raises(ValueError, match="reviewer and factual metadata sources"):
        validate_lifecycle_transition("metadata_status", "unverified", "metadata_verified")
    validate_lifecycle_transition(
        "metadata_status",
        "unverified",
        "metadata_verified",
        {"reviewer": "human", "sources": [{"url": "https://example.org"}]},
    )

    with pytest.raises(ValueError, match="unresolved cross-identity"):
        validate_lifecycle_transition(
            "dataset_eligibility_status",
            "duplicate_conflict",
            "dataset_eligible",
            {"approved_images": 15, "min_approved_images": 10, "unresolved_duplicate_conflicts": 1},
        )
    with pytest.raises(ValueError, match="approved images"):
        validate_lifecycle_transition(
            "dataset_eligibility_status",
            "not_eligible",
            "dataset_eligible",
            {"approved_images": 5, "min_approved_images": 10, "unresolved_duplicate_conflicts": 0},
        )
    validate_lifecycle_transition(
        "dataset_eligibility_status",
        "not_eligible",
        "dataset_eligible",
        {"approved_images": 12, "min_approved_images": 10, "unresolved_duplicate_conflicts": 0},
    )


def test_training_eligible_player_ids_remains_empty():
    assert get_training_eligible_player_ids(min_approved_images=10) == []
