"""Tests for player registry, scalable retrieval, alignment, and gender evaluation."""

from __future__ import annotations

import json
import numpy as np
import pytest

from src.dataset_ingestion import save_review_decision
from src.player_registry import (
    REGISTRY_PATH,
    clean_display_name,
    find_duplicate_identities,
    load_registry,
    make_player_id,
    register_new_player,
)
from src.recognition_engine import (
    CosineNNRetriever,
    FaceAligner,
    OpenSetRejector,
    PrototypeRetriever,
    l2_normalize,
)


def test_registry_has_both_genders_and_zero_duplicates():
    reg = load_registry(REGISTRY_PATH)
    assert reg["duplicate_checks_passed"] is True
    assert find_duplicate_identities(reg["players"]) == []
    assert reg["summary"]["by_gender"]["men"]["registered"] >= 245
    assert reg["summary"]["by_gender"]["women"]["registered"] >= 79
    assert reg["summary"]["by_gender"]["women"]["trained_in_v1_model" if "trained_in_v1_model" in reg["summary"]["by_gender"]["women"] else "included_in_v1_model"] == 0
    assert reg["summary"]["by_gender"]["men"]["included_in_v1_model"] == 5


def test_clean_display_name_and_duplicate_detection():
    assert clean_display_name("M.S. Dhoni1") == "MS Dhoni"
    assert clean_display_name("Rahul Dravid2") == "Rahul Dravid"
    assert make_player_id("Smriti Mandhana", "women") == "ind_w_smriti_mandhana"
    dupes = find_duplicate_identities([
        {"player_id": "a", "full_name": "MS Dhoni", "display_name": "MS Dhoni", "aliases": ["M.S. Dhoni"]},
        {"player_id": "b", "full_name": "M.S. Dhoni", "display_name": "M.S. Dhoni", "aliases": []},
    ])
    assert len(dupes) == 1
    assert dupes[0]["type"] == "alias_or_name_collision"


def test_register_new_player_blocks_duplicates(tmp_path):
    reg_file = tmp_path / "players.json"
    reg_file.write_text(
        json.dumps({"schema_version": "1.0.0", "players": [], "summary": {}}),
        encoding="utf-8",
    )
    created = register_new_player("Test Batter", "women", aliases=["T. Batter"], path=reg_file)
    assert created["model_inclusion_status"] == "awaiting_images"
    with pytest.raises(ValueError, match="collides|already exists"):
        register_new_player("T. Batter", "women", path=reg_file)


def test_prototype_retriever_incremental_update_and_persistence(tmp_path):
    rng = np.random.default_rng(7)
    proto = PrototypeRetriever(embedding_dim=16)
    c1 = l2_normalize(rng.normal(size=16))
    c2 = l2_normalize(rng.normal(size=16))
    proto.add_or_update_identity("ind_m_a", c1 + rng.normal(scale=0.05, size=(5, 16)))
    proto.add_or_update_identity("ind_w_b", c2 + rng.normal(scale=0.05, size=(5, 16)))
    assert proto.player_count == 2
    assert proto.query(c1, 1)[0][0] == "ind_m_a"
    assert proto.query(c2, 1)[0][0] == "ind_w_b"

    # Incremental add without refitting existing identities
    c3 = l2_normalize(rng.normal(size=16))
    proto.add_or_update_identity("ind_w_c", c3[np.newaxis, :])
    assert proto.player_count == 3
    proto.save(tmp_path)
    loaded = PrototypeRetriever.load(tmp_path)
    assert loaded.player_count == 3
    assert loaded.query(c3, 1)[0][0] == "ind_w_c"
    assert loaded.remove_identity("ind_m_a") is True
    assert loaded.player_count == 2


def test_cosine_nn_retriever_returns_bounded_scores():
    rng = np.random.default_rng(11)
    v1 = l2_normalize(rng.normal(size=8))
    v2 = l2_normalize(rng.normal(size=8))
    nn = CosineNNRetriever(embedding_dim=8)
    nn.fit(np.stack([v1, v2]), ["p1", "p2"])
    ranked = nn.query(v1, top_k=2)
    assert ranked[0][0] == "p1"
    assert -1.0001 <= ranked[0][1] <= 1.0001


def test_open_set_rejector_four_states():
    rej = OpenSetRejector(reject_threshold=0.55, uncertain_margin=0.08, uncertain_band=0.05)
    assert rej.decide([("p1", 0.85), ("p2", 0.40)])["status"] == "recognized"
    assert rej.decide([("p1", 0.65), ("p2", 0.60)])["status"] == "uncertain"
    assert rej.decide([("p1", 0.57), ("p2", 0.10)])["status"] == "uncertain"
    assert rej.decide([("p1", 0.85), ("p2", 0.10)], blur_laplacian_variance=5.0)["status"] == "uncertain"
    assert rej.decide([("p1", 0.40), ("p2", 0.30)])["status"] == "unknown"


def test_face_aligner_handles_blank_and_grayscale():
    aligner = FaceAligner()
    rgb, aligned = aligner.align_crop(np.full((80, 80), 128, dtype=np.uint8))
    assert rgb.shape == (224, 224, 3)
    assert aligned is False


def test_review_decision_persists_without_mutating_sources(monkeypatch, tmp_path):
    import src.dataset_ingestion as module
    import src.duplicate_review as dup_module

    target = tmp_path / "decisions.json"
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setattr(module, "REVIEW_OVERRIDES_PATH", target)
    monkeypatch.setattr(dup_module, "AUDIT_LOG_PATH", audit)
    saved = save_review_decision("Smriti Mandhana/Image_1.jpg", "ind_w_smriti_mandhana", "Approved", "reviewer-1")
    assert saved["decision"] == "Approved"
    assert json.loads(target.read_text(encoding="utf-8"))["Smriti Mandhana/Image_1.jpg"]["reviewer"] == "reviewer-1"
    assert audit.is_file()
    with pytest.raises(ValueError):
        save_review_decision("x", "y", "InvalidDecision", "reviewer-1")
