import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from src.config import (
    CLASS_NAMES,
    CLASS_MAPPING_PATH,
    PLAYER_NAMES,
    THRESHOLD_PATH,
    UNCERTAIN_MARGIN_THRESHOLD,
    UNCERTAIN_SCORE_BAND,
)
from src.embedding_svm import (
    SVM_MODEL_PATH,
    extract_embeddings,
    is_facenet_loaded,
    load_svm_predictor,
)
from src.player_registry import load_registry
from src.predict import get_model_status
from src.recognition_engine import PrototypeRetriever

logger = logging.getLogger(__name__)

_SVM_VERSION = "v1.0.0-svm-5class"
_PROTOTYPE_VERSION = "v2.0.0-prototype-cosine"


class ModelService:
    """Thread-safe lifecycle manager supporting selectable recognition backends.

    Supported backends:
    - "facenet_svm": preserved v1 5-player FaceNet + Linear SVM baseline (default).
    - "prototype_cosine": incremental L2-normalized centroid cosine retriever
      backed by the 329-player registry. NEVER silently falls back to SVM when
      explicitly selected and its verified prototype index is missing or invalid.
    """

    def __init__(
        self,
        *,
        requested_backend: str | None = None,
        prototype_index_dir: Path | None = None,
        prototype_threshold: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._requested_backend = requested_backend
        self._prototype_index_dir = prototype_index_dir
        self._prototype_threshold_override = prototype_threshold
        self._model = None
        self._prototype_retriever: PrototypeRetriever | None = None
        self._registry_by_id: dict[str, dict] = {}
        self._backend: str | None = None
        self._model_version: str | None = None
        self._threshold: float | None = None
        self._threshold_provisional: bool | None = None
        self._model_state: str = "uninitialized"
        self._load_error: str | None = None
        self._load_seconds: float | None = None
        self._embedder_fn = extract_embeddings

    def initialize(self) -> None:
        with self._lock:
            if self._model is not None or self._prototype_retriever is not None:
                return
            self._model_state = "initializing"
            started = time.perf_counter()
            try:
                settings = get_settings()
                backend = (self._requested_backend or settings.recognition_backend).strip()
                self._load_registry_map()

                if backend == "facenet_svm":
                    self._init_svm()
                elif backend == "prototype_cosine":
                    self._init_prototype(
                        index_dir=self._prototype_index_dir or settings.prototype_index_dir,
                        default_threshold=(
                            self._prototype_threshold_override
                            if self._prototype_threshold_override is not None
                            else settings.prototype_reject_threshold
                        ),
                    )
                else:
                    raise RuntimeError(f"Unsupported recognition backend: {backend}")
                self._load_error = None
                self._model_state = "ready"
            except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
                logger.exception("Model initialization failed: %s", type(exc).__name__)
                self._backend = self._requested_backend or get_settings().recognition_backend
                self._model = None
                self._prototype_retriever = None
                self._load_error = (
                    "Verified prototype index is missing or invalid; refusing silent fallback to SVM."
                    if self._backend == "prototype_cosine"
                    else "Model artifacts could not be loaded."
                )
                self._model_state = "error"
            finally:
                self._load_seconds = time.perf_counter() - started

    def _load_registry_map(self) -> None:
        try:
            reg = load_registry()
            self._registry_by_id = {
                p["player_id"]: p for p in reg.get("players", [])
            }
        except (OSError, ValueError):
            self._registry_by_id = {}

    def _init_svm(self) -> None:
        selected, model_path = get_model_status()
        if not model_path.is_file():
            raise FileNotFoundError("Trained model artifact is missing.")
        if selected != "facenet_svm":
            raise RuntimeError("Selected model backend is unsupported.")
        if not SVM_MODEL_PATH.is_file():
            raise FileNotFoundError("Trained FaceNet SVM artifact is missing.")
        if not THRESHOLD_PATH.is_file():
            raise FileNotFoundError("Rejection threshold artifact is missing.")
        if not CLASS_MAPPING_PATH.is_file():
            raise FileNotFoundError("Trained model class mapping is missing.")
        class_mapping = json.loads(CLASS_MAPPING_PATH.read_text(encoding="utf-8"))
        expected_mapping = {
            class_name: index for index, class_name in enumerate(CLASS_NAMES)
        }
        if class_mapping != expected_mapping:
            raise ValueError("Class mapping does not match the configured model classes.")
        threshold_data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        threshold = float(threshold_data["threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError("Rejection threshold must be between 0 and 1.")
        self._model = load_svm_predictor()
        self._prototype_retriever = None
        self._backend = "facenet_svm"
        self._model_version = _SVM_VERSION
        self._threshold = threshold
        self._threshold_provisional = bool(threshold_data.get("provisional", False))

    def _init_prototype(self, index_dir: Path, default_threshold: float) -> None:
        meta_path = index_dir / "prototype_meta.json"
        npz_path = index_dir / "prototype_centroids.npz"
        if not meta_path.is_file() or not npz_path.is_file():
            raise FileNotFoundError("Prototype index artifacts are missing.")
        retriever = PrototypeRetriever.load(index_dir)
        if retriever.player_count == 0:
            raise ValueError("Prototype index contains zero identities.")

        threshold_path = index_dir / "prototype_threshold.json"
        threshold = default_threshold
        provisional = True
        if threshold_path.is_file():
            t_data = json.loads(threshold_path.read_text(encoding="utf-8"))
            threshold = float(t_data["threshold"])
            provisional = bool(t_data.get("provisional", False))
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("Prototype rejection threshold must be in [-1, 1].")

        self._prototype_retriever = retriever
        self._model = None
        self._backend = "prototype_cosine"
        self._model_version = _PROTOTYPE_VERSION
        self._threshold = threshold
        self._threshold_provisional = provisional

    @property
    def ready(self) -> bool:
        return self._model is not None or self._prototype_retriever is not None

    @property
    def backend(self) -> str:
        return self._backend or (self._requested_backend or get_settings().recognition_backend)

    @property
    def model_version(self) -> str:
        return self._model_version or (
            _PROTOTYPE_VERSION if self.backend == "prototype_cosine" else _SVM_VERSION
        )

    @property
    def supported_identity_count(self) -> int:
        if self._prototype_retriever is not None:
            return self._prototype_retriever.player_count
        return len(CLASS_NAMES) if self._model is not None else 0

    @property
    def model_state(self) -> str:
        return self._model_state

    @property
    def embedder_loaded(self) -> bool:
        return is_facenet_loaded()

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def model(self):
        with self._lock:
            return self._model

    @property
    def threshold(self) -> float:
        if self._threshold is None:
            raise RuntimeError(self._load_error or "Model is not initialized.")
        return self._threshold

    def resolve_player(self, player_id: str) -> dict:
        """Resolve a registry player_id to display metadata (fallback uses slug safely)."""
        entry = self._registry_by_id.get(player_id)
        if entry:
            return {
                "player_id": player_id,
                "display_name": entry.get("display_name", player_id),
                "gender_category": entry.get("gender_category"),
            }
        # Support legacy short class names if present in test/benchmark indices.
        if player_id in PLAYER_NAMES:
            return {
                "player_id": player_id,
                "display_name": PLAYER_NAMES[player_id],
                "gender_category": "men",
            }
        return {
            "player_id": player_id,
            "display_name": player_id.replace("_", " ").title(),
            "gender_category": None,
        }

    def predict(self, image_batch):
        if self._model is None:
            raise RuntimeError(self._load_error or "SVM model is not initialized.")
        with self._lock:
            if hasattr(self._model, "predict_with_timing"):
                return self._model.predict_with_timing(image_batch)
            probabilities = self._model.predict(image_batch, verbose=0)
            return probabilities, {"embedding_extraction_ms": None, "classification_ms": None}

    def predict_prototypes(self, image_batch: np.ndarray, top_k: int = 4) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
        if self._prototype_retriever is None:
            raise RuntimeError(self._load_error or "Prototype index is not initialized.")
        with self._lock:
            emb_start = time.perf_counter()
            embeddings = self._embedder_fn(np.asarray(image_batch))
            emb_ms = (time.perf_counter() - emb_start) * 1000
            cls_start = time.perf_counter()
            ranked = self._prototype_retriever.query_batch(embeddings, top_k=top_k)
            cls_ms = (time.perf_counter() - cls_start) * 1000
            return ranked, {
                "embedding_extraction_ms": emb_ms,
                "classification_ms": cls_ms,
            }

    def model_info(self) -> dict:
        settings = get_settings()
        proto_dir = self._prototype_index_dir or settings.prototype_index_dir
        proto_present = (proto_dir / "prototype_centroids.npz").is_file() and (
            proto_dir / "prototype_meta.json"
        ).is_file()
        is_proto = self.backend == "prototype_cosine"
        supported_names = (
            [self.resolve_player(pid)["display_name"] for pid in self._prototype_retriever.player_ids]
            if self._prototype_retriever is not None
            else [PLAYER_NAMES[name] for name in CLASS_NAMES]
        )
        return {
            "recognition_backend": self.backend,
            "model_version": self.model_version,
            "supported_identity_count": self.supported_identity_count,
            "registry_player_count": len(self._registry_by_id),
            "prototype_index_present": proto_present,
            "supported_players": supported_names[:20] if is_proto and len(supported_names) > 20 else supported_names,
            "model_architecture": (
                "FaceNet 512-dimensional embeddings + L2-normalized Prototype Cosine retrieval"
                if is_proto
                else "FaceNet 512-dimensional embeddings + linear SVM"
            ),
            "embedding_dimension": 512,
            "classifier": (
                "Per-identity L2-normalized centroid cosine similarity (incremental O(1) updates)"
                if is_proto
                else "Class-balanced linear SVC with internal Platt scaling"
            ),
            "rejection": {
                "threshold": self._threshold,
                "provisional": self._threshold_provisional,
                "backend": self.backend,
                "method": (
                    "Cosine similarity open-set rejection threshold"
                    if is_proto
                    else "Validation-derived balanced known/unknown threshold"
                ),
                "uncertain_margin_threshold": 0.08 if is_proto else UNCERTAIN_MARGIN_THRESHOLD,
                "uncertain_score_band": 0.05 if is_proto else UNCERTAIN_SCORE_BAND,
            },
            "preprocessing": {
                "face_detector": "OpenCV Haar Cascade frontal-face detector",
                "crop": "Detected bounding box, EXIF-oriented, deterministic left-to-right order, no landmark alignment",
                "input_size": [224, 224],
                "color_order": "RGB",
            },
            "limitations": [
                "Experimental academic computer vision project.",
                "The held-out known-person test contains only 13 images (2-3 per player).",
                "Unknown rejection was evaluated only on 10 other cricketers from the source dataset.",
                "All 7,687 local images remain Pending human label verification.",
                (
                    "Cosine similarity scores are NOT calibrated probabilities."
                    if is_proto
                    else "SVM Platt-scaling scores are not independently calibrated probabilities."
                ),
                "Uploaded images are processed strictly in memory and are not saved, logged, or used for training.",
                "Predictions must not be used for identity verification or consequential decisions.",
            ],
            "model_ready": self.ready,
            "model_state": self._model_state,
            "embedder_loaded": self.embedder_loaded,
            "load_seconds": self._load_seconds,
        }
