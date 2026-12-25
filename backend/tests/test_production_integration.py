"""Phase E production integration tests for selectable SVM vs Prototype Cosine backends.

NOTE: Prototype Cosine tests below use deterministic synthetic centroid indices in
tmp_path to verify production routing, metadata, rejection, and NO-FALLBACK safety.
They do NOT represent real-world recognition accuracy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.inference_service import InferenceService
from app.services.model_service import ModelService
from src.recognition_engine import PrototypeRetriever, l2_normalize
from src.training_readiness import get_training_eligible_player_ids


class StubImages:
    def __init__(self, boxes, blur: float = 120.0):
        self.boxes = boxes
        self.blur = blur

    def decode(self, _content):
        return np.full((120, 120, 3), 120, dtype=np.uint8)

    def detect(self, _image):
        return self.boxes, 1.0

    def preprocess(self, _image, box):
        return np.full((224, 224, 3), 120, dtype=np.uint8), {
            "face_width": box[2],
            "face_height": box[3],
            "face_area_fraction": 0.1,
            "blur_laplacian_variance": self.blur,
            "brightness_mean": 120.0,
            "contrast_stddev": 40.0,
            "warnings": [],
        }


def _make_prototype_dir(tmp_path: Path, threshold: float = 0.75):
    rng = np.random.default_rng(42)
    c_virat = l2_normalize(rng.normal(size=512))
    c_smriti = l2_normalize(rng.normal(size=512))
    c_unknown = l2_normalize(rng.normal(size=512))
    proto = PrototypeRetriever(512)
    proto.add_or_update_identity("ind_m_virat_kohli", c_virat[np.newaxis, :])
    proto.add_or_update_identity("ind_w_smriti_mandhana", c_smriti[np.newaxis, :])
    proto.save(tmp_path)
    (tmp_path / "prototype_threshold.json").write_text(
        json.dumps({"threshold": threshold, "provisional": False}),
        encoding="utf-8",
    )
    return c_virat, c_smriti, c_unknown


def test_v1_svm_default_remains_intact_and_reports_version():
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["recognition_backend"] == "facenet_svm"
        assert health["model_version"] == "v1.0.0-svm-5class"
        assert health["supported_identity_count"] == 5

        info = client.get("/api/model-info").json()
        assert info["recognition_backend"] == "facenet_svm"
        assert info["model_version"] == "v1.0.0-svm-5class"
        assert info["registry_player_count"] >= 329
        assert info["rejection"]["threshold"] == pytest.approx(0.490850749562907)


def test_prototype_cosine_refuses_silent_fallback_to_svm_when_index_missing(tmp_path):
    service = ModelService(
        requested_backend="prototype_cosine",
        prototype_index_dir=tmp_path / "missing_index",
    )
    service.initialize()
    assert service.ready is False
    assert service.model_state == "error"
    assert service.backend == "prototype_cosine"
    assert service.model is None
    assert "refusing silent fallback" in (service.load_error or "").lower()


def test_prototype_cosine_production_inference_men_women_unknown_and_multiface(tmp_path):
    c_virat, c_smriti, c_unknown = _make_prototype_dir(tmp_path, threshold=0.75)
    # Create an uncertain vector partway between Virat and Smriti
    c_borderline = l2_normalize(0.75 * c_virat + 0.66 * c_smriti)

    service = ModelService(
        requested_backend="prototype_cosine",
        prototype_index_dir=tmp_path,
    )
    service.initialize()
    assert service.ready is True
    assert service.backend == "prototype_cosine"
    assert service.model_version == "v2.0.0-prototype-cosine"
    assert service.supported_identity_count == 2

    # Inject deterministic synthetic embeddings (NOT real FaceNet accuracy claims)
    service._embedder_fn = lambda _batch: np.stack([c_virat, c_smriti, c_unknown, c_borderline])

    inference = InferenceService(
        service,
        StubImages([(5, 5, 40, 40), (50, 5, 40, 40), (5, 55, 40, 40), (50, 55, 40, 40)]),
    )
    res = inference.predict(b"image")
    assert res["processing_status"] == "completed"
    assert res["recognition_backend"] == "prototype_cosine"
    assert res["model_version"] == "v2.0.0-prototype-cosine"
    assert res["supported_identity_count"] == 2
    assert res["detected_faces"] == 4

    f_men, f_women, f_unk, f_unc = res["faces"]
    # Known men's player resolved from registry
    assert f_men["player_id"] == "ind_m_virat_kohli"
    assert f_men["predicted_player"] == "Virat Kohli"
    assert f_men["gender_category"] == "men"
    assert f_men["decision_state"] == "recognized"
    assert f_men["rejected"] is False
    # NEVER show SVM / Platt wording for Prototype Cosine!
    assert "svm" not in f_men["score_label"].lower()
    assert "svm" not in f_men["score_semantics"].lower()
    assert "cosine" in f_men["score_label"].lower()

    # Known women's player resolved from registry
    assert f_women["player_id"] == "ind_w_smriti_mandhana"
    assert f_women["predicted_player"] == "Smriti Mandhana"
    assert f_women["gender_category"] == "women"
    assert f_women["decision_state"] == "recognized"

    # Unknown face rejected (never forced to closest match)
    assert f_unk["decision_state"] == "unknown"
    assert f_unk["rejected"] is True
    assert f_unk["player_id"] is None
    assert f_unk["predicted_player"] == "Unknown Player"

    # Narrow-margin/borderline vector marked uncertain (not confirmed!)
    assert f_unc["decision_state"] in {"uncertain", "unknown"}


def test_prototype_cosine_marks_severely_blurred_face_uncertain(tmp_path):
    c_virat, _, _ = _make_prototype_dir(tmp_path, threshold=0.75)
    service = ModelService(requested_backend="prototype_cosine", prototype_index_dir=tmp_path)
    service.initialize()
    service._embedder_fn = lambda _batch: np.stack([c_virat])
    inference = InferenceService(service, StubImages([(5, 5, 40, 40)], blur=4.0))
    res = inference.predict(b"blurry")
    face = res["faces"][0]
    assert face["decision_state"] == "uncertain"
    assert face["uncertain"] is True


def test_prototype_cosine_batch_inference_preserves_backend_and_semantics(tmp_path):
    c_virat, c_smriti, _ = _make_prototype_dir(tmp_path, threshold=0.75)
    service = ModelService(requested_backend="prototype_cosine", prototype_index_dir=tmp_path)
    service.initialize()
    service._embedder_fn = lambda _batch: np.stack([c_virat, c_smriti])
    inference = InferenceService(service, StubImages([(5, 5, 40, 40)]))
    results, _ = inference.predict_batch([b"img1", b"img2"])
    assert results[0]["recognition_backend"] == "prototype_cosine"
    assert results[0]["faces"][0]["predicted_player"] == "Virat Kohli"
    assert results[1]["faces"][0]["predicted_player"] == "Smriti Mandhana"
    assert "svm" not in results[0]["faces"][0]["score_label"].lower()


def test_current_dataset_safeguard_blocks_unapproved_expanded_training():
    # Current real dataset has 0 approved images and 19 unresolved cross-ID duplicate groups.
    eligible = get_training_eligible_player_ids(min_approved_images=10)
    assert eligible == []
