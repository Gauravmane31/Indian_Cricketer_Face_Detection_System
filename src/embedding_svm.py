"""CPU-friendly classifier using pretrained FaceNet embeddings and an SVM."""

import json
import time
from functools import lru_cache

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from src.config import CLASS_NAMES, FACENET_CACHE_DIR, MODELS_DIR, RANDOM_SEED
from src.dataset_loader import class_mapping, load_image_arrays

SVM_MODEL_PATH = MODELS_DIR / "face_embedding_svm.joblib"
_EXPECTED_EMBEDDING_DIM = 512


@lru_cache(maxsize=1)
def _facenet():
    try:
        from keras_facenet import FaceNet
    except ImportError as exc:
        raise RuntimeError(
            "keras-facenet is required for the FaceNet embedding comparison."
        ) from exc
    if FACENET_CACHE_DIR:
        return FaceNet(cache_folder=FACENET_CACHE_DIR)
    return FaceNet()


def is_facenet_loaded() -> bool:
    """Return True if the lazy FaceNet embedder has already been initialized."""
    return _facenet.cache_info().currsize > 0


def extract_embeddings(images: np.ndarray) -> np.ndarray:
    if images.ndim != 4 or images.shape[0] == 0:
        raise ValueError("Expected a non-empty image batch with shape (N, H, W, 3).")
    embedder = _facenet()
    embeddings = np.asarray(embedder.embeddings(list(images)))
    if embeddings.ndim != 2 or embeddings.shape[0] != len(images):
        raise ValueError(f"FaceNet returned unexpected embeddings shape {embeddings.shape}.")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("FaceNet returned non-finite embedding values.")
    if embeddings.shape[1] != _EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"FaceNet returned {embeddings.shape[1]} dimensions; expected {_EXPECTED_EMBEDDING_DIM}."
        )
    return embeddings


class FaceEmbeddingSVMPredictor:
    def __init__(self, classifier) -> None:
        self.classifier = classifier

    def predict_with_timing(self, images: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        started = time.perf_counter()
        embeddings = extract_embeddings(np.asarray(images))
        embedding_seconds = time.perf_counter() - started
        classification_started = time.perf_counter()
        probabilities = self.classifier.predict_proba(embeddings)
        classification_seconds = time.perf_counter() - classification_started
        return probabilities, {
            "embedding_extraction_ms": embedding_seconds * 1000,
            "classification_ms": classification_seconds * 1000,
        }

    def predict(self, images: np.ndarray, verbose: int = 0) -> np.ndarray:
        del verbose
        probabilities, _ = self.predict_with_timing(images)
        return probabilities


def train_embedding_svm() -> dict:
    import joblib

    started = time.monotonic()
    x_train, y_train = load_image_arrays("train")
    x_validation, y_validation = load_image_arrays("validation")
    if len(x_train) == 0 or len(x_validation) == 0:
        raise ValueError("Train and validation image splits are required for SVM training.")
    if set(y_train.tolist()) != set(range(len(CLASS_NAMES))):
        raise ValueError("Every target class must be present in the SVM training split.")

    train_embeddings = extract_embeddings(x_train)
    validation_embeddings = extract_embeddings(x_validation)
    classifier = SVC(
        C=1.0,
        kernel="linear",
        probability=True,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    classifier.fit(train_embeddings, y_train)
    validation_probabilities = classifier.predict_proba(validation_embeddings)
    predicted = np.argmax(validation_probabilities, axis=1)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, SVM_MODEL_PATH)
    mapping = class_mapping()
    (MODELS_DIR / "class_mapping.json").write_text(
        json.dumps(mapping, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "status": "trained",
        "model": "FaceNet 512-dimensional embeddings + linear SVM",
        "training_images": int(len(y_train)),
        "validation_images": int(len(y_validation)),
        "validation_accuracy": float(accuracy_score(y_validation, predicted)),
        "validation_macro_f1": float(
            f1_score(y_validation, predicted, average="macro", zero_division=0)
        ),
        "embedding_dimensions": int(train_embeddings.shape[1]),
        "training_seconds": round(time.monotonic() - started, 2),
        "model_path": str(SVM_MODEL_PATH),
        "pretrained_weights": True,
    }
    return result


def load_svm_predictor() -> FaceEmbeddingSVMPredictor:
    import joblib

    if not SVM_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained FaceNet SVM not found: {SVM_MODEL_PATH}")
    return FaceEmbeddingSVMPredictor(joblib.load(SVM_MODEL_PATH))
