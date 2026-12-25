"""Phase 2 tests: duplicate review, audit log integrity, batch rules, and training readiness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.dataset_ingestion import save_batch_review_decisions, save_review_decision
from src.duplicate_review import (
    build_duplicate_groups,
    read_audit_log,
    resolve_duplicate_group,
)
from src.training_readiness import compute_training_readiness


def _write_manifest(path: Path, rows: list[dict]) -> None:
    cols = [
        "player_id", "display_name", "gender_category", "source_folder",
        "relative_path", "extension", "file_size_bytes", "sha256",
        "width", "height", "image_mode", "integrity_status",
        "is_exact_duplicate", "source_dataset", "license_status",
        "retrieval_date", "attribution_note", "review_status", "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            base = {c: "" for c in cols}
            base.update(row)
            writer.writerow(base)


def test_duplicate_groups_and_resolution_audit_log(tmp_path):
    manifest = tmp_path / "manifest.csv"
    decisions = tmp_path / "dup_decisions.json"
    out = tmp_path / "dup_groups.json"
    audit = tmp_path / "audit.jsonl"
    sha_cross = "a" * 64
    _write_manifest(manifest, [
        {"player_id": "ind_m_rashid_patel", "display_name": "Rashid Patel", "gender_category": "men", "relative_path": "Rashid Patel/Image_6.jpg", "sha256": sha_cross, "integrity_status": "valid", "review_status": "Pending"},
        {"player_id": "ind_w_yastika_bhatia", "display_name": "Yastika Bhatia", "gender_category": "women", "relative_path": "Yastika Bhatia/Image_15.jpg", "sha256": sha_cross, "integrity_status": "duplicate", "review_status": "Pending"},
    ])
    built = build_duplicate_groups(manifest_path=manifest, decisions_path=decisions, output_path=out)
    assert built["summary"]["cross_identity_groups"] == 1
    assert built["summary"]["cross_gender_groups"] == 1
    assert built["groups"][0]["blocks_training"] is True

    # Invalid correct_identity without target_item_id
    with pytest.raises(ValueError, match="target_item_id"):
        resolve_duplicate_group(
            f"dup_{sha_cross[:12]}",
            "correct_identity",
            "reviewer-1",
            decisions_path=decisions,
            audit_log_path=audit,
            manifest_path=manifest,
            output_path=out,
        )

    # Valid resolution using real registry player ID
    res = resolve_duplicate_group(
        f"dup_{sha_cross[:12]}",
        "correct_identity",
        "reviewer-1",
        target_item_id="Yastika Bhatia/Image_15.jpg",
        corrected_player_id="ind_w_yastika_bhatia",
        notes="Confirmed correct player.",
        decisions_path=decisions,
        audit_log_path=audit,
        manifest_path=manifest,
        output_path=out,
    )
    assert res["decision"] == "correct_identity"
    after = json.loads(out.read_text(encoding="utf-8"))
    assert after["summary"]["unresolved_cross_identity_groups"] == 0
    events = read_audit_log(log_path=audit)
    assert len(events) == 1
    assert events[0]["event_type"] == "duplicate_resolution"
    assert events[0]["new_status"] == "correct_identity"


def test_batch_review_enforces_same_player(tmp_path):
    overrides = tmp_path / "decisions.json"
    audit = tmp_path / "audit.jsonl"
    # Mixed player IDs must fail atomically
    with pytest.raises(ValueError, match="same player_id"):
        save_batch_review_decisions(
            [
                {"item_id": "a.jpg", "player_id": "ind_m_a"},
                {"item_id": "b.jpg", "player_id": "ind_w_b"},
            ],
            "Approved",
            "reviewer-1",
            overrides_path=overrides,
            audit_log_path=audit,
        )
    assert not overrides.exists()

    saved = save_batch_review_decisions(
        [
            {"item_id": "a1.jpg", "player_id": "ind_w_smriti_mandhana"},
            {"item_id": "a2.jpg", "player_id": "ind_w_smriti_mandhana"},
        ],
        "Approved",
        "reviewer-1",
        overrides_path=overrides,
        audit_log_path=audit,
    )
    assert len(saved) == 2
    assert len(read_audit_log(log_path=audit)) == 2


def test_training_readiness_blocks_unresolved_duplicates_and_counts_by_gender(tmp_path):
    manifest = tmp_path / "manifest.csv"
    decisions = tmp_path / "review.json"
    dup_decisions = tmp_path / "dup_decisions.json"
    dup_out = tmp_path / "dup_groups.json"
    readiness_out = tmp_path / "readiness.json"
    audit = tmp_path / "audit.jsonl"

    rows = []
    # Virat Kohli: 10 valid unique images, all Approved -> ready_for_training
    for i in range(10):
        item_id = f"Virat Kohli/img_{i}.jpg"
        rows.append({"player_id": "ind_m_virat_kohli", "display_name": "Virat Kohli", "gender_category": "men", "relative_path": item_id, "sha256": f"v{i:063d}", "integrity_status": "valid", "review_status": "Pending"})
        save_review_decision(item_id, "ind_m_virat_kohli", "Approved", "reviewer-1", overrides_path=decisions, audit_log_path=audit)

    # Smriti Mandhana: 10 valid images, 1 shares hash with Rohit Sharma -> duplicate_conflict!
    shared_sha = "f" * 64
    for i in range(10):
        item_id = f"Smriti Mandhana/img_{i}.jpg"
        sha = shared_sha if i == 0 else f"s{i:063d}"
        rows.append({"player_id": "ind_w_smriti_mandhana", "display_name": "Smriti Mandhana", "gender_category": "women", "relative_path": item_id, "sha256": sha, "integrity_status": "valid", "review_status": "Pending"})
        save_review_decision(item_id, "ind_w_smriti_mandhana", "Approved", "reviewer-1", overrides_path=decisions, audit_log_path=audit)
    rows.append({"player_id": "ind_m_rohit_sharma", "display_name": "Rohit Sharma", "gender_category": "men", "relative_path": "Rohit Sharma/img_0.jpg", "sha256": shared_sha, "integrity_status": "duplicate", "review_status": "Pending"})

    # Harmanpreet Kaur: 2 valid images, all rejected -> excluded
    for i in range(2):
        item_id = f"Harmanpreet Kaur/img_{i}.jpg"
        rows.append({"player_id": "ind_w_harmanpreet_kaur", "display_name": "Harmanpreet Kaur", "gender_category": "women", "relative_path": item_id, "sha256": f"h{i:063d}", "integrity_status": "valid", "review_status": "Pending"})
        save_review_decision(item_id, "ind_w_harmanpreet_kaur", "Rejected", "reviewer-1", overrides_path=decisions, audit_log_path=audit)

    _write_manifest(manifest, rows)
    result = compute_training_readiness(
        min_approved_images=10,
        manifest_path=manifest,
        decisions_path=decisions,
        duplicate_decisions_path=dup_decisions,
        duplicate_output_path=dup_out,
        output_path=readiness_out,
    )
    by_id = {p["player_id"]: p for p in result["players"]}
    assert by_id["ind_m_virat_kohli"]["readiness_status"] == "ready_for_training"
    assert by_id["ind_w_smriti_mandhana"]["readiness_status"] == "duplicate_conflict"
    assert by_id["ind_m_rohit_sharma"]["readiness_status"] == "duplicate_conflict"
    assert by_id["ind_w_harmanpreet_kaur"]["readiness_status"] == "excluded"
    assert by_id["ind_w_mithali_raj"]["readiness_status"] == "missing_authorized_images"
    assert result["by_gender"]["men"]["ready_for_training"] == 1
    assert result["by_gender"]["women"]["ready_for_training"] == 0
