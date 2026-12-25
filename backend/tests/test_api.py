from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cv2
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.inference_service import InferenceService


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_model_info(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    model = client.get("/api/model-info")
    assert model.status_code == 200
    assert model.json()["supported_players"] == [
        "Virat Kohli",
        "Rohit Sharma",
        "Jasprit Bumrah",
        "Shubman Gill",
        "Hardik Pandya",
    ]
    assert model.json()["rejection"]["threshold"] == pytest.approx(0.490850749562907)


def test_default_cors_allows_vite_fallback_port(monkeypatch):
    from app.core.config import Settings

    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    origins = Settings().cors_origins
    assert "http://localhost:5174" in origins
    assert "http://127.0.0.1:5174" in origins


def test_analytics(client):
    response = client.get("/api/analytics")
    assert response.status_code == 200
    data = response.json()
    assert data["metrics"]["test_image_count"] == 13
    assert len(data["confusion_matrix"]) == 5


def test_empty_and_invalid_upload(client):
    response = client.post("/api/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == 400
    response = client.post("/api/predict", files={"file": ("bad.txt", b"bad", "text/plain")})
    assert response.status_code == 415
    response = client.post("/api/predict", files={"file": ("bad.jpg", b"bad", "image/jpeg")})
    assert response.status_code == 400


def test_corrupt_and_no_face_images(client):
    corrupt = client.post(
        "/api/predict",
        files={"file": ("corrupt.png", b"not a png", "image/png")},
    )
    assert corrupt.status_code == 400
    valid_png = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()
    no_face = client.post(
        "/api/predict",
        files={"file": ("blank.png", valid_png, "image/png")},
    )
    assert no_face.status_code == 422
    assert no_face.json()["detail"] == "No face was detected."


def test_upload_size_limit(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_bytes", 4)
    response = client.post(
        "/api/predict",
        files={"file": ("large.jpg", b"12345", "image/jpeg")},
    )
    assert response.status_code == 413


def test_real_prediction_smoke(client):
    root = Path(__file__).resolve().parents[2]
    image = next((root / "data" / "splits" / "test" / "virat_kohli").glob("*"))
    if not image.is_file():
        pytest.skip("Representative test image unavailable")
    response = client.post(
        "/api/predict",
        files={"file": (image.name, image.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["detected_faces"] >= 1
    assert len(data["faces"]) == data["detected_faces"]
    assert data["faces"][0]["decision_score"] >= 0
    assert data["faces"][0]["score_semantics"]
    assert data["faces"][0]["predicted_player"] == "Virat Kohli"


def test_real_unknown_sample_uses_preserved_rejection_threshold(client):
    root = Path(__file__).resolve().parents[2]
    image = root / "data" / "splits" / "unknown" / "test" / "Dinesh Karthik" / "Image_1.jpg"
    if not image.is_file():
        pytest.skip("Representative unknown test image unavailable")
    response = client.post(
        "/api/predict",
        files={"file": (image.name, image.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    face = response.json()["faces"][0]
    assert face["predicted_player"] == "Unknown Player"
    assert face["rejected"] is True
    assert face["decision_score"] < 0.490850749562907


def test_real_batch_matches_single_prediction_and_keeps_invalid_item_isolated(client):
    root = Path(__file__).resolve().parents[2]
    image = next((root / "data" / "splits" / "test" / "virat_kohli").glob("*"))
    content = image.read_bytes()
    single = client.post(
        "/api/predict",
        files={"file": (image.name, content, "image/jpeg")},
    )
    batch = client.post(
        "/api/predict/batch",
        files=[
            ("files", ("bad.txt", b"not an image", "text/plain")),
            ("files", (image.name, content, "image/jpeg")),
        ],
    )
    assert single.status_code == 200
    assert batch.status_code == 200
    response = batch.json()
    assert response["items"][0]["status"] == "error"
    assert response["items"][1]["status"] == "completed"
    single_face = single.json()["faces"][0]
    batch_face = response["items"][1]["prediction"]["faces"][0]
    assert batch_face["predicted_player"] == single_face["predicted_player"]
    assert batch_face["rejected"] == single_face["rejected"]
    assert batch_face["decision_score"] == pytest.approx(single_face["decision_score"], abs=1e-6)
    assert response["batch_timings_ms"]["embedding_extraction_ms"] is not None


def test_batch_one_bad_image_does_not_stop_rest(client, tmp_path):
    image = tmp_path / "valid.png"
    assert cv2.imwrite(str(image), __import__("numpy").zeros((64, 64, 3), dtype=__import__("numpy").uint8))
    response = client.post(
        "/api/predict/batch",
        files=[
            ("files", ("bad.txt", b"bad", "text/plain")),
            ("files", (image.name, image.read_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert data["items"][0]["status"] == "error"
    assert data["items"][1]["status"] == "error"


class StubImages:
    def __init__(self, boxes):
        self.boxes = boxes

    def decode(self, _content):
        return np.zeros((80, 80, 3), dtype=np.uint8)

    def detect(self, _image):
        return self.boxes, 1.0

    def preprocess(self, _image, _box):
        return np.zeros((224, 224, 3), dtype=np.uint8), {
            "face_width": 40,
            "face_height": 40,
            "face_area_fraction": 0.25,
            "warnings": [],
        }


class StubModel:
    ready = True
    load_error = None
    threshold = 0.49

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self._cursor = 0

    def predict(self, batch):
        count = len(batch)
        slice_rows = self.outputs[self._cursor : self._cursor + count]
        self._cursor += count
        return np.asarray(slice_rows), {
            "embedding_extraction_ms": 1.0,
            "classification_ms": 0.1,
        }


def test_inference_returns_independent_known_and_unknown_faces():
    inference = InferenceService(
        StubModel([
            [0.8, 0.05, 0.05, 0.05, 0.05],
            [0.4, 0.25, 0.15, 0.1, 0.1],
        ]),
        StubImages([(3, 4, 20, 20), (35, 5, 25, 25)]),
    )
    response = inference.predict(b"image")
    assert response["detected_faces"] == 2
    assert response["faces"][0]["predicted_player"] == "Virat Kohli"
    assert response["faces"][0]["rejected"] is False
    assert response["faces"][1]["predicted_player"] == "Unknown Player"
    assert response["faces"][1]["rejected"] is True
    assert response["faces"][1]["box"] == {
        "x": 35,
        "y": 5,
        "width": 25,
        "height": 25,
    }


def test_batch_inference_predicts_all_faces_with_one_model_call():
    class BatchModel:
        ready = True
        load_error = None
        threshold = 0.49

        def __init__(self):
            self.calls = 0

        def predict(self, batch):
            self.calls += 1
            assert batch.shape == (4, 224, 224, 3)
            return np.asarray([
                [0.8, 0.05, 0.05, 0.05, 0.05],
                [0.4, 0.25, 0.15, 0.1, 0.1],
                [0.05, 0.8, 0.05, 0.05, 0.05],
                [0.05, 0.4, 0.25, 0.2, 0.1],
            ]), {
                "embedding_extraction_ms": 40.0,
                "classification_ms": 0.2,
            }

    model = BatchModel()
    inference = InferenceService(
        model,
        StubImages([(3, 4, 20, 20), (35, 5, 25, 25)]),
    )
    results, timings = inference.predict_batch([b"first", b"second"])
    assert model.calls == 1
    assert [item["detected_faces"] for item in results] == [2, 2]
    assert [face["predicted_player"] for face in results[0]["faces"]] == [
        "Virat Kohli",
        "Unknown Player",
    ]
    assert [face["predicted_player"] for face in results[1]["faces"]] == [
        "Rohit Sharma",
        "Unknown Player",
    ]
    assert timings["embedding_extraction_ms"] == 40.0
    assert results[0]["timings_ms"]["embedding_extraction_ms"] is None


def test_model_service_initializes_classifier_once(monkeypatch, tmp_path):
    from app.services import model_service as module
    from src.config import CLASS_NAMES

    model_path = tmp_path / "model.joblib"
    mapping_path = tmp_path / "mapping.json"
    threshold_path = tmp_path / "threshold.json"
    model_path.write_bytes(b"placeholder")
    mapping_path.write_text(
        json.dumps({name: index for index, name in enumerate(CLASS_NAMES)}),
        encoding="utf-8",
    )
    threshold_path.write_text('{"threshold": 0.490850749562907}', encoding="utf-8")
    load_count = 0

    def load_predictor():
        nonlocal load_count
        load_count += 1
        return StubModel([[0.8, 0.05, 0.05, 0.05, 0.05]])

    monkeypatch.setattr(module, "get_model_status", lambda: ("facenet_svm", model_path))
    monkeypatch.setattr(module, "SVM_MODEL_PATH", model_path)
    monkeypatch.setattr(module, "CLASS_MAPPING_PATH", mapping_path)
    monkeypatch.setattr(module, "THRESHOLD_PATH", threshold_path)
    monkeypatch.setattr(module, "load_svm_predictor", load_predictor)
    service = module.ModelService()
    service.initialize()
    service.initialize()
    assert service.ready
    assert load_count == 1


def test_liveness_readiness_and_security_headers(client):
    live = client.get("/api/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive"}
    assert live.headers["x-content-type-options"] == "nosniff"
    assert live.headers["x-frame-options"] == "DENY"
    assert live.headers["referrer-policy"] == "no-referrer"

    ready = client.get("/api/health/ready")
    assert ready.status_code == 200
    assert ready.json()["model_ready"] is True
    assert "model_state" in ready.json()
    assert "embedder_loaded" in ready.json()


def test_model_not_ready_returns_503_on_readiness_endpoint():
    from app.main import app as test_app

    original_model = test_app.state.model

    class UnreadyModel:
        ready = False
        model_state = "error"
        embedder_loaded = False
        load_error = "Model artifacts could not be loaded."

    try:
        test_app.state.model = UnreadyModel()
        with TestClient(test_app) as c:
            test_app.state.model = UnreadyModel()
            r = c.get("/api/health/ready")
            assert r.status_code == 503
            assert r.json()["status"] == "not_ready"
    finally:
        test_app.state.model = original_model


def test_spoofed_magic_bytes_and_no_path_leakage(client):
    spoofed = client.post(
        "/api/predict",
        files={"file": ("spoof.jpg", b"not-a-real-jpeg-file", "image/jpeg")},
    )
    assert spoofed.status_code == 400
    assert "no-store" in spoofed.headers.get("cache-control", "")
    assert "/home/" not in spoofed.text


def test_filename_sanitization_blocks_path_traversal():
    from app.core.security import sanitize_filename

    assert sanitize_filename("../../etc/passwd.jpg") == "passwd.jpg"
    assert sanitize_filename("C:\\Users\\alice\\photo.png") == "photo.png"
    assert sanitize_filename("bad\x00name.jpg") == "badname.jpg"
    assert sanitize_filename("") == "unnamed"


def test_inference_error_does_not_leak_filesystem_paths():
    class FailingModel:
        ready = True
        load_error = None
        threshold = 0.49

        def predict(self, _batch):
            raise OSError("[Errno 30] Read-only file system: '/home/secret/.keras-facenet'")

    inference = InferenceService(FailingModel(), StubImages([(10, 10, 30, 30)]))
    response = inference.predict(b"fake-bytes")
    assert response["processing_status"] == "error"
    assert "/home/secret" not in response["error"]
    assert "keras-facenet" not in response["error"]


def test_uploaded_images_are_not_persisted_to_disk(client, tmp_path):
    root = Path(__file__).resolve().parents[2]
    marker = "unique_privacy_probe_987654321"
    png = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()
    before_files = set(root.glob("*.png")) | set((root / "backend").glob("*.png"))
    response = client.post(
        "/api/predict",
        files={"file": (f"{marker}.png", png, "image/png")},
    )
    assert response.status_code == 422
    after_files = set(root.glob("*.png")) | set((root / "backend").glob("*.png"))
    assert before_files == after_files
    assert marker not in response.text


def test_batch_total_size_limit(client, monkeypatch):
    from app.core.config import get_settings

    png = cv2.imencode(".png", np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()
    monkeypatch.setattr(get_settings(), "max_batch_total_bytes", len(png) + 1)
    response = client.post(
        "/api/predict/batch",
        files=[
            ("files", ("a.png", png, "image/png")),
            ("files", ("b.png", png, "image/png")),
        ],
    )
    assert response.status_code == 413
