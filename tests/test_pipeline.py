import numpy as np
import pytest

from src.config import CLASS_NAMES, IMAGE_SIZE
from src.dataset_loader import (
    _assign_known_groups,
    _group_similar,
    _split_class,
    _split_unknown_by_identity,
    class_mapping,
)
from src.evaluate import (
    _calibration_metrics,
    _classification_metrics,
    calibrate_rejection_threshold,
)
from src.predict import _face_quality, predict_image
from src.preprocessing import crop_face, load_image, preprocess_face


def test_invalid_image_is_reported():
    with pytest.raises(ValueError, match="could not be decoded"):
        load_image(b"not an image")


def test_face_crop_resizes_and_converts_bgr_to_rgb():
    bgr = np.zeros((40, 50, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255
    crop = crop_face(bgr, (5, 5, 20, 20))
    processed = preprocess_face(crop)
    assert processed.shape == (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
    assert processed[0, 0].tolist() == [0, 0, 255]


def test_class_mapping_is_stable():
    assert class_mapping() == {name: index for index, name in enumerate(CLASS_NAMES)}


def test_kaggle_identity_mapping_keeps_targets_out_of_unknown():
    from src.dataset_downloader import _identity_assignments, _normalize_identity

    assignments = _identity_assignments()
    for class_name in CLASS_NAMES:
        assert assignments[_normalize_identity(class_name.replace("_", " "))] == class_name
    assert assignments[_normalize_identity("KL Rahul")] == "unknown"
    assert assignments[_normalize_identity("Rishabh Pant")] == "unknown"


def test_unknown_threshold_uses_validation_unknowns_when_available():
    threshold, provisional = calibrate_rejection_threshold(
        [0.8, 0.9, 0.95], [0.2, 0.3, 0.4]
    )
    assert 0.4 <= threshold <= 0.8
    assert provisional is False


def test_unknown_threshold_is_marked_provisional_without_unknown_examples():
    threshold, provisional = calibrate_rejection_threshold([0.6, 0.8, 0.9])
    assert threshold == pytest.approx(0.62)
    assert provisional is True


def test_model_output_has_five_logits_without_downloading_weights():
    from src.model import build_model

    model = build_model(weights=None)
    assert model.output_shape == (None, len(CLASS_NAMES))
    assert model.layers[-1].activation.__name__ == "softmax"


def test_model_training_step_runs_with_installed_numpy():
    from src.model import build_model

    model = build_model(weights=None)
    model.fit(
        np.zeros((1, 224, 224, 3), dtype=np.float32),
        np.zeros((1,), dtype=np.int64),
        epochs=1,
        batch_size=1,
        verbose=0,
    )


def test_split_is_deterministic_and_keeps_each_input_once(tmp_path):
    import cv2

    paths = []
    for index in range(10):
        path = tmp_path / f"{index}.jpg"
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[index * 3 : index * 3 + 5, :, :] = (index * 15, 20, 50)
        assert cv2.imwrite(str(path), image)
        paths.append(path)
    first = _split_class(paths, seed=12)
    second = _split_class(paths, seed=12)
    assert first == second
    assert sorted(path for values in first.values() for path in values) == paths


def test_near_duplicate_images_are_assigned_to_the_same_group(tmp_path):
    import cv2

    image = np.random.default_rng(17).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    first, duplicate = tmp_path / "first.jpg", tmp_path / "duplicate.jpg"
    assert cv2.imwrite(str(first), image)
    assert cv2.imwrite(str(duplicate), image)
    assert len(_group_similar([first, duplicate])) == 1


def test_duplicate_known_images_never_cross_splits_between_classes(tmp_path):
    import cv2

    image = np.random.default_rng(42).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    paths_by_class = {name: [] for name in CLASS_NAMES}
    for index in range(10):
        path = tmp_path / f"virat_{index}.jpg"
        assert cv2.imwrite(str(path), image if index < 2 else np.roll(image, index, axis=0))
        paths_by_class[CLASS_NAMES[0]].append(path)
    duplicate = tmp_path / "rohit_copy.jpg"
    assert cv2.imwrite(str(duplicate), image)
    paths_by_class[CLASS_NAMES[1]].append(duplicate)

    assignments = _assign_known_groups(paths_by_class, seed=7)
    split_by_path = {
        path: split for split, labels in assignments.items()
        for images in labels.values() for path in images
    }
    assert split_by_path[paths_by_class[CLASS_NAMES[0]][0]] == split_by_path[duplicate]


def test_unknown_identity_never_crosses_calibration_and_test(tmp_path):
    identities = []
    for person_index, identity in enumerate(
        ("person_a", "person_b", "person_c", "person_d")
    ):
        folder = tmp_path / identity
        folder.mkdir()
        for index in range(2):
            image = np.random.default_rng(person_index * 10 + index).integers(
                0, 255, (32, 32, 3), dtype=np.uint8
            )
            path = folder / f"{index}.jpg"
            import cv2

            assert cv2.imwrite(str(path), image)
            identities.append(path)
    assignments = _split_unknown_by_identity(identities, seed=42)
    identity_split = {
        path.parent.name: split for split, paths in assignments.items() for path in paths
    }
    assert len(identity_split) == 4
    assert len(set(identity_split.values())) == 2


def test_face_detector_returns_a_list_for_valid_image():
    from src.face_detector import FaceDetector

    detector = FaceDetector()
    assert detector.detect_faces(np.zeros((64, 64, 3), dtype=np.uint8)) == []


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect_faces(self, _image):
        return self.boxes


class StubModel:
    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[0.1, 0.7, 0.05, 0.1, 0.05]])


def test_prediction_multiple_faces_returns_explicit_error():
    import cv2

    ok, encoded = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    result = predict_image(encoded.tobytes(), model=StubModel(), detector=StubDetector([(0, 0, 20, 20), (20, 20, 20, 20)]))
    assert "detected 2" in result["error"]
    assert result["predicted_player"] is None


def test_prediction_applies_unknown_rejection(monkeypatch, tmp_path):
    import cv2
    import src.predict as predict_module

    ok, encoded = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    threshold_file = tmp_path / "threshold.json"
    threshold_file.write_text('{"threshold": 0.8}', encoding="utf-8")
    monkeypatch.setattr(predict_module, "THRESHOLD_PATH", threshold_file)
    result = predict_image(encoded.tobytes(), model=StubModel(), detector=StubDetector([(0, 0, 32, 32)]))
    assert result["rejected"] is True
    assert result["predicted_player"] == "Unknown Player"
    assert len(result["probabilities"]) == 5


def test_missing_model_has_useful_message(monkeypatch, tmp_path):
    import cv2
    import src.predict as predict_module

    ok, encoded = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    selection_file = tmp_path / "model_selection.json"
    selection_file.write_text('{"selected_backend":"mobilenetv2"}', encoding="utf-8")
    monkeypatch.setattr(predict_module, "MODEL_SELECTION_PATH", selection_file)
    monkeypatch.setattr(predict_module, "MODEL_PATH", tmp_path / "missing.keras")
    result = predict_image(encoded.tobytes(), detector=StubDetector([(0, 0, 32, 32)]))
    assert "Trained model not found" in result["error"]


def test_missing_calibration_does_not_use_an_arbitrary_threshold(monkeypatch, tmp_path):
    import cv2
    import src.predict as predict_module

    ok, encoded = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    threshold_file = tmp_path / "missing_threshold.json"
    monkeypatch.setattr(predict_module, "THRESHOLD_PATH", threshold_file)
    result = predict_image(
        encoded.tobytes(),
        model=StubModel(),
        detector=StubDetector([(0, 0, 32, 32)]),
    )
    assert "run evaluation" in result["error"]


def test_training_rejects_an_empty_dataset(monkeypatch, tmp_path):
    import src.train as train_module

    monkeypatch.setattr(train_module, "SPLITS_DIR", tmp_path / "empty_splits")
    with pytest.raises(ValueError, match="Insufficient training images"):
        train_module.train(epochs=1, batch_size=1)


def test_prediction_no_face_is_structured():
    import cv2

    ok, encoded = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    result = predict_image(encoded.tobytes(), model=StubModel(), detector=StubDetector([]))
    assert result["error"] == "No face was detected."
    assert result["confidence"] is None


def test_prediction_result_includes_structured_quality_and_timing(monkeypatch, tmp_path):
    import cv2
    import src.predict as predict_module

    ok, encoded = cv2.imencode(".png", np.zeros((128, 128, 3), dtype=np.uint8))
    assert ok
    threshold_file = tmp_path / "threshold.json"
    threshold_file.write_text('{"threshold": 0.5}', encoding="utf-8")
    monkeypatch.setattr(predict_module, "THRESHOLD_PATH", threshold_file)
    result = predict_image(
        encoded.tobytes(),
        model=StubModel(),
        detector=StubDetector([(10, 10, 40, 40)]),
    )
    assert result["status"] == "predicted"
    assert result["unknown_rejection_status"] == "accepted"
    assert result["class_scores"] == result["probabilities"]
    assert result["face_quality"]["face_width"] == 40
    assert result["face_quality"]["warnings"]
    assert result["timings_ms"]["total"] >= 0


def test_missing_class_mapping_fails_explicitly(monkeypatch, tmp_path):
    import src.predict as predict_module

    monkeypatch.setattr(
        predict_module, "CLASS_MAPPING_PATH", tmp_path / "missing_mapping.json"
    )
    with pytest.raises(FileNotFoundError, match="Class mapping not found"):
        predict_module._load_model()


def test_prediction_rejects_wrong_number_of_class_scores(monkeypatch, tmp_path):
    import cv2
    import src.predict as predict_module

    class InvalidScoreModel:
        def predict(self, batch, verbose=0):
            return np.zeros((1, len(CLASS_NAMES) - 1), dtype=float)

    ok, encoded = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    threshold_file = tmp_path / "threshold.json"
    threshold_file.write_text('{"threshold": 0.5}', encoding="utf-8")
    monkeypatch.setattr(predict_module, "THRESHOLD_PATH", threshold_file)
    result = predict_image(
        encoded.tobytes(),
        model=InvalidScoreModel(),
        detector=StubDetector([(0, 0, 40, 40)]),
    )
    assert "expected 5" in result["error"]
    assert result["predicted_player"] is None


def test_small_and_blurred_face_quality_is_flagged():
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    quality = _face_quality(image, (10, 10, 40, 40))
    assert quality["blur_laplacian_variance"] == pytest.approx(0.0)
    assert any("small" in warning for warning in quality["warnings"])
    assert any("blurred" in warning for warning in quality["warnings"])


def test_evaluation_reports_rejection_coverage_and_denominators():
    probabilities = np.array(
        [
            [0.90, 0.04, 0.02, 0.02, 0.02],
            [0.60, 0.25, 0.05, 0.05, 0.05],
        ]
    )
    metrics, _, _ = _classification_metrics(
        np.array([0, 1]),
        probabilities,
        threshold=0.8,
        unknown_scores=np.array([0.2, 0.9]),
    )
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["top_2_accuracy"] == pytest.approx(1.0)
    assert metrics["known_player_false_rejection_count"] == 1
    assert metrics["known_player_false_rejection_rate"] == pytest.approx(0.5)
    assert metrics["unknown_rejected_count"] == 1
    assert metrics["unknown_false_acceptance_count"] == 1
    assert metrics["overall_coverage"] == pytest.approx(0.5)
    assert metrics["accuracy_among_accepted"] == pytest.approx(0.5)
    assert metrics["sample_counts"]["overall"] == 4


def test_validation_calibration_metrics_keep_actual_sample_count():
    scores = np.array(
        [
            [0.8, 0.1, 0.05, 0.03, 0.02],
            [0.1, 0.7, 0.1, 0.05, 0.05],
        ]
    )
    result = _calibration_metrics(np.array([0, 1]), scores)
    assert result["sample_count"] == 2
    assert result["expected_calibration_error"] == pytest.approx(0.25)
    assert result["multiclass_brier_score"] >= 0


def test_dataset_review_generates_pending_contact_sheets_and_quality_report(
    monkeypatch, tmp_path
):
    import csv
    import json
    import cv2
    import src.dataset_review as review_module

    root = tmp_path / "data"
    raw_dir = root / "raw"
    processed_dir = root / "processed"
    metadata_dir = root / "metadata"
    report_dir = tmp_path / "reports"
    raw_image = raw_dir / "virat_kohli" / "sample.jpg"
    processed_image = processed_dir / "virat_kohli" / "sample_crop.jpg"
    raw_image.parent.mkdir(parents=True)
    processed_image.parent.mkdir(parents=True)
    source = np.full((120, 120, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(raw_image), source)
    assert cv2.imwrite(
        str(processed_image),
        cv2.cvtColor(cv2.resize(source, (224, 224)), cv2.COLOR_BGR2RGB),
    )
    metadata_dir.mkdir()
    raw_hash = "a" * 64
    with (metadata_dir / "validation_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source",
                "class",
                "status",
                "face_count",
                "sha256",
                "processed",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "source": "virat_kohli/sample.jpg",
                "class": "virat_kohli",
                "status": "valid",
                "face_count": 1,
                "sha256": raw_hash,
                "processed": "virat_kohli/sample_crop.jpg",
            }
        )
    with (metadata_dir / "dataset_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["organized_filename"])
        writer.writeheader()
        writer.writerow({"organized_filename": "raw/virat_kohli/sample.jpg"})
    (metadata_dir / "split_report.json").write_text(
        json.dumps({"cross_partition_near_duplicate_groups": 0}), encoding="utf-8"
    )
    monkeypatch.setattr(review_module, "METADATA_DIR", metadata_dir)
    monkeypatch.setattr(review_module, "RAW_DIR", raw_dir)
    monkeypatch.setattr(review_module, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(review_module, "REPORTS_DIR", report_dir)
    monkeypatch.setattr(
        review_module, "REVIEW_CSV", metadata_dir / "human_review.csv"
    )
    monkeypatch.setattr(
        review_module,
        "APPLIED_CORRECTIONS_CSV",
        metadata_dir / "applied_label_corrections.csv",
    )
    monkeypatch.setattr(
        review_module, "REVIEW_OUTPUT_DIR", report_dir / "dataset_review"
    )
    monkeypatch.setattr(
        review_module,
        "CONTACT_SHEET_DIR",
        report_dir / "dataset_review" / "contact_sheets",
    )

    result = review_module.generate_review_materials(
        detector=StubDetector([(30, 30, 50, 50)])
    )
    with (metadata_dir / "human_review.csv").open(
        "r", newline="", encoding="utf-8"
    ) as file:
        review_rows = list(csv.DictReader(file))
    assert result["human_review_status"] == "pending"
    assert len(review_rows) == 1
    assert review_rows[0]["review_status"] == "Pending"
    assert result["contact_sheets"]
    assert (report_dir / "dataset_review" / "face_quality_report.csv").is_file()
    assert not result["integrity_report"]["missing_manifest_files"]


def test_applied_label_corrections_require_review_metadata_and_preserve_sources(
    monkeypatch, tmp_path
):
    import csv
    import src.dataset_review as review_module
    import src.dataset_loader as loader_module

    processed_dir = tmp_path / "processed"
    crop = processed_dir / "virat_kohli" / "image.jpg"
    crop.parent.mkdir(parents=True)
    crop.write_bytes(b"crop")
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    review_file = metadata_dir / "human_review.csv"
    with review_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_id",
                "processed_path",
                "assigned_class",
                "review_status",
                "corrected_player",
                "reviewer",
                "reviewed_at",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "id-1",
                "processed_path": "virat_kohli/image.jpg",
                "assigned_class": "virat_kohli",
                "review_status": "Incorrect label",
                "corrected_player": "Rohit Sharma",
                "reviewer": "reviewer",
                "reviewed_at": "2026-12-10T12:00:00+00:00",
                "reviewer_notes": "Verified against reference.",
            }
        )
    monkeypatch.setattr(review_module, "REVIEW_CSV", review_file)
    monkeypatch.setattr(review_module, "METADATA_DIR", metadata_dir)
    monkeypatch.setattr(
        review_module,
        "APPLIED_CORRECTIONS_CSV",
        metadata_dir / "applied_label_corrections.csv",
    )
    monkeypatch.setattr(review_module, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(loader_module, "PROCESSED_DIR", processed_dir)
    result = review_module.apply_review_corrections()
    assert result["applied_correction_count"] == 1
    assert crop.read_bytes() == b"crop"
    assert loader_module._applied_label_overrides() == {
        "virat_kohli/image.jpg": "rohit_sharma"
    }


def test_split_manifest_is_reproducible_and_applies_human_corrections(
    monkeypatch, tmp_path
):
    import csv
    import cv2
    import src.dataset_loader as loader_module

    processed_dir = tmp_path / "data" / "processed"
    split_dir = tmp_path / "data" / "splits"
    metadata_dir = tmp_path / "data" / "metadata"
    rng = np.random.default_rng(42)
    for class_name in CLASS_NAMES:
        class_dir = processed_dir / class_name
        class_dir.mkdir(parents=True)
        count = 2 if class_name == CLASS_NAMES[0] else 1
        for index in range(count):
            image = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
            assert cv2.imwrite(str(class_dir / f"image_{index}.jpg"), image)
    for identity in ("person_a", "person_b"):
        identity_dir = processed_dir / "unknown" / identity
        identity_dir.mkdir(parents=True)
        image = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        assert cv2.imwrite(str(identity_dir / "image.jpg"), image)
    metadata_dir.mkdir()
    with (metadata_dir / "applied_label_corrections.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["processed_path", "corrected_class"])
        writer.writeheader()
        writer.writerow(
            {
                "processed_path": "virat_kohli/image_1.jpg",
                "corrected_class": "rohit_sharma",
            }
        )
    monkeypatch.setattr(loader_module, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(loader_module, "SPLITS_DIR", split_dir)

    first_report = loader_module.create_splits(seed=12)
    assignments_path = metadata_dir / "split_assignments.csv"
    first_assignments = assignments_path.read_text(encoding="utf-8")
    corrected = [
        row
        for row in csv.DictReader(first_assignments.splitlines())
        if row["processed_path"] == "virat_kohli/image_1.jpg"
    ]
    assert corrected[0]["original_class"] == "virat_kohli"
    assert corrected[0]["assigned_class"] == "rohit_sharma"
    stale_image = split_dir / "train" / CLASS_NAMES[0] / "stale.jpg"
    stale_image.write_bytes(b"stale")

    second_report = loader_module.create_splits(seed=12)
    assert first_report == second_report
    assert first_assignments == assignments_path.read_text(encoding="utf-8")
    assert not stale_image.exists()


def test_streamlit_app_starts_without_exceptions():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app_test = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not app_test.exception
    assert app_test.title[0].value == "Indian Cricket Player Face Identification System"
