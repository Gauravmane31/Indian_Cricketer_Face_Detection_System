import logging
import time
import uuid

import numpy as np

from src.config import CLASS_NAMES, PLAYER_NAMES
from src.predict import classify_scores
from src.recognition_engine import OpenSetRejector
from .image_service import ImageService
from .model_service import ModelService

logger = logging.getLogger(__name__)

_SVM_SCORE_LABEL = "Uncalibrated SVM score"
_SVM_SCORE_SEMANTICS = (
    "SVC probability estimates with internal Platt scaling; not independently validated as calibrated probabilities."
)
_PROTO_SCORE_LABEL = "Cosine similarity (uncalibrated)"
_PROTO_SCORE_SEMANTICS = (
    "Cosine similarity in [-1, 1] to L2-normalized identity centroids; not a calibrated probability."
)


class InferenceService:
    def __init__(self, model_service: ModelService, image_service: ImageService) -> None:
        self.model = model_service
        self.images = image_service

    def predict(self, content: bytes) -> dict:
        started = time.perf_counter()
        try:
            decode_started = time.perf_counter()
            image = self.images.decode(content)
            decode_ms = (time.perf_counter() - decode_started) * 1000
        except (OSError, ValueError):
            return self._error_response("Image could not be decoded.", started)

        faces, detection_ms = self.images.detect(image)
        if not faces:
            return self._error_response("No face was detected.", started, decode_ms, detection_ms)
        if not self.model.ready:
            return self._error_response(
                "Model is not ready for inference.",
                started,
                decode_ms,
                detection_ms,
            )

        prepared_faces: list[np.ndarray] = []
        prepared_meta: list[tuple[tuple[int, int, int, int], dict]] = []
        for box in faces:
            try:
                face, quality = self.images.preprocess(image, box)
                prepared_faces.append(face.astype(np.float32))
                prepared_meta.append((box, quality))
            except (RuntimeError, ValueError, OSError) as exc:
                logger.warning("Face preprocessing failed: %s", type(exc).__name__)
                return self._error_response(
                    "Could not prepare the detected face for inference.",
                    started,
                    decode_ms,
                    detection_ms,
                )

        try:
            batch = np.stack(prepared_faces, axis=0)
            if self._is_prototype_backend():
                ranked_batch, timing = self.model.predict_prototypes(batch, top_k=4)
                embedding_ms = timing.get("embedding_extraction_ms")
                classification_ms = timing.get("classification_ms")
                face_results = [
                    self._face_result_prototype(box, quality, ranked_batch[idx])
                    for idx, (box, quality) in enumerate(prepared_meta)
                ]
            else:
                probabilities_batch, timing = self.model.predict(batch)
                embedding_ms = timing.get("embedding_extraction_ms")
                classification_ms = timing.get("classification_ms")
                probabilities_batch = np.asarray(probabilities_batch)
                if (
                    probabilities_batch.shape != (len(prepared_faces), len(CLASS_NAMES))
                    or not np.all(np.isfinite(probabilities_batch))
                    or np.any(probabilities_batch < 0)
                ):
                    raise ValueError("Model returned invalid class scores.")
                face_results = [
                    self._face_result(box, quality, probabilities_batch[idx])
                    for idx, (box, quality) in enumerate(prepared_meta)
                ]
        except (RuntimeError, ValueError, OSError) as exc:
            logger.error("Single-image inference failed: %s", type(exc).__name__)
            return self._error_response(
                "Model inference failed. Ensure local model weights are available.",
                started,
                decode_ms,
                detection_ms,
            )

        total_ms = (time.perf_counter() - started) * 1000
        return {
            "prediction_id": str(uuid.uuid4()),
            "recognition_backend": self._backend_name(),
            "model_version": self._model_version(),
            "supported_identity_count": self._identity_count(),
            "detected_faces": len(faces),
            "faces": face_results,
            "processing_status": "completed",
            "error": None,
            "timings_ms": {
                "image_decode_ms": decode_ms,
                "face_detection_ms": detection_ms,
                "embedding_extraction_ms": embedding_ms,
                "classification_ms": classification_ms,
                "total_ms": total_ms,
            },
        }

    def predict_batch(self, contents: list[bytes]) -> tuple[list[dict], dict[str, float | None]]:
        batch_started = time.perf_counter()
        results: list[dict | None] = [None] * len(contents)
        starts = [time.perf_counter() for _ in contents]
        prepared_by_image: list[list[tuple[tuple[int, int, int, int], dict]]] = [
            [] for _ in contents
        ]
        image_decode_ms: list[float | None] = [None] * len(contents)
        face_detection_ms: list[float | None] = [None] * len(contents)
        prepared_faces: list[np.ndarray] = []

        for index, content in enumerate(contents):
            decode_ms: float | None = None
            detection_ms: float | None = None
            try:
                decode_started = time.perf_counter()
                image = self.images.decode(content)
                decode_ms = (time.perf_counter() - decode_started) * 1000
                faces, detection_ms = self.images.detect(image)
                image_decode_ms[index] = decode_ms
                face_detection_ms[index] = detection_ms
                if not faces:
                    results[index] = self._error_response(
                        "No face was detected.", starts[index], decode_ms, detection_ms
                    )
                    continue
                if not self.model.ready:
                    results[index] = self._error_response(
                        "Model is not ready for inference.",
                        starts[index],
                        decode_ms,
                        detection_ms,
                    )
                    continue
                image_faces: list[tuple[tuple[int, int, int, int], dict, np.ndarray]] = []
                for box in faces:
                    face, quality = self.images.preprocess(image, box)
                    image_faces.append((box, quality, face))
                prepared_by_image[index] = [(box, quality) for box, quality, _ in image_faces]
                for _, _, face in image_faces:
                    prepared_faces.append(face.astype(np.float32))
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Batch image preprocessing failed: %s", type(exc).__name__)
                results[index] = self._error_response(
                    "Image could not be decoded or preprocessed.",
                    starts[index],
                    decode_ms,
                    detection_ms,
                )

        embedding_ms: float | None = None
        classification_ms: float | None = None
        batch_error: str | None = None
        probabilities = np.empty((0, len(CLASS_NAMES)))
        ranked_batch: list[list[tuple[str, float]]] = []
        use_proto = self._is_prototype_backend()
        if prepared_faces:
            try:
                stacked = np.stack(prepared_faces)
                if use_proto:
                    ranked_batch, timing = self.model.predict_prototypes(stacked, top_k=4)
                    embedding_ms = timing.get("embedding_extraction_ms")
                    classification_ms = timing.get("classification_ms")
                    if len(ranked_batch) != len(prepared_faces):
                        raise ValueError("Model returned invalid batch prototype rankings.")
                else:
                    probabilities, timing = self.model.predict(stacked)
                    embedding_ms = timing.get("embedding_extraction_ms")
                    classification_ms = timing.get("classification_ms")
                    probabilities = np.asarray(probabilities)
                    if (
                        probabilities.shape != (len(prepared_faces), len(CLASS_NAMES))
                        or not np.all(np.isfinite(probabilities))
                        or np.any(probabilities < 0)
                    ):
                        raise ValueError("Model returned invalid batch class scores.")
            except (RuntimeError, ValueError, OSError) as exc:
                logger.error("Batch inference failed: %s", type(exc).__name__)
                batch_error = "Batch model inference failed. Ensure local model weights are available."

        finished = time.perf_counter()
        face_offset = 0
        for index in range(len(contents)):
            if results[index] is not None:
                continue
            image_faces = prepared_by_image[index]
            if batch_error:
                results[index] = self._error_response(batch_error, starts[index])
                continue
            if not image_faces:
                results[index] = self._error_response(
                    "Model is not ready for inference.",
                    starts[index],
                )
                continue
            faces_result = []
            for box, quality in image_faces:
                if use_proto:
                    faces_result.append(
                        self._face_result_prototype(box, quality, ranked_batch[face_offset])
                    )
                else:
                    faces_result.append(
                        self._face_result(box, quality, probabilities[face_offset])
                    )
                face_offset += 1
            results[index] = {
                "prediction_id": str(uuid.uuid4()),
                "recognition_backend": self._backend_name(),
                "model_version": self._model_version(),
                "supported_identity_count": self._identity_count(),
                "detected_faces": len(image_faces),
                "faces": faces_result,
                "processing_status": "completed",
                "error": None,
                "timings_ms": {
                    "image_decode_ms": image_decode_ms[index] or 0.0,
                    "face_detection_ms": face_detection_ms[index] or 0.0,
                    "embedding_extraction_ms": None,
                    "classification_ms": None,
                    "total_ms": (finished - starts[index]) * 1000,
                },
            }

        batch_timings: dict[str, float | None] = {
            "embedding_extraction_ms": embedding_ms,
            "classification_ms": classification_ms,
            "total_ms": (finished - batch_started) * 1000,
        }
        return [result for result in results if result is not None], batch_timings

    def _is_prototype_backend(self) -> bool:
        return getattr(self.model, "backend", "facenet_svm") == "prototype_cosine"

    def _backend_name(self) -> str:
        return getattr(self.model, "backend", "facenet_svm")

    def _model_version(self) -> str:
        return getattr(self.model, "model_version", "v1.0.0-svm-5class")

    def _identity_count(self) -> int:
        return getattr(self.model, "supported_identity_count", len(CLASS_NAMES))

    def _face_result_prototype(self, box, quality: dict, ranked: list[tuple[str, float]]) -> dict:
        x, y, width, height = box
        rejector = OpenSetRejector(reject_threshold=self.model.threshold)
        decision = rejector.decide(
            ranked,
            blur_laplacian_variance=quality.get("blur_laplacian_variance"),
        )
        status = decision["status"]
        rejected = status == "unknown"
        uncertain = status == "uncertain"
        if rejected:
            player_id = None
            predicted_class = "unknown"
            predicted_player = "Unknown Player"
            gender_category = None
            decision_state = "unknown"
        else:
            meta = self.model.resolve_player(decision["player_id"])
            player_id = meta["player_id"]
            predicted_class = player_id
            predicted_player = meta["display_name"]
            gender_category = meta.get("gender_category")
            decision_state = "uncertain" if uncertain else "recognized"

        alternatives = [
            {
                "player": self.model.resolve_player(pid)["display_name"],
                "score": float(score),
            }
            for pid, score in ranked[1:4]
        ]
        return {
            "box": {"x": x, "y": y, "width": width, "height": height},
            "player_id": player_id,
            "predicted_class": predicted_class,
            "predicted_player": predicted_player,
            "gender_category": gender_category,
            "decision_state": decision_state,
            "rejected": rejected,
            "uncertain": uncertain,
            "uncertainty_reasons": decision["reasons"] if not rejected else [],
            "decision_score": decision["score"],
            "score_margin": decision["margin"],
            "score_label": _PROTO_SCORE_LABEL,
            "score_semantics": _PROTO_SCORE_SEMANTICS,
            "alternatives": alternatives,
            "quality": quality,
        }

    def _face_result(self, box, quality: dict, probabilities: np.ndarray) -> dict:
        x, y, width, height = box
        decision = classify_scores(
            probabilities,
            threshold=self.model.threshold,
            quality_warnings=quality.get("warnings"),
            blur_laplacian_variance=quality.get("blur_laplacian_variance"),
        )
        return {
            "box": {"x": x, "y": y, "width": width, "height": height},
            "player_id": None if decision["rejected"] else decision["predicted_class"],
            "predicted_class": decision["predicted_class"],
            "predicted_player": decision["predicted_player"],
            "gender_category": None if decision["rejected"] else "men",
            "decision_state": decision["decision_state"],
            "rejected": decision["rejected"],
            "uncertain": decision["uncertain"],
            "uncertainty_reasons": decision["uncertainty_reasons"],
            "decision_score": decision["decision_score"],
            "score_margin": decision["score_margin"],
            "score_label": _SVM_SCORE_LABEL,
            "score_semantics": _SVM_SCORE_SEMANTICS,
            "alternatives": [
                {
                    "player": PLAYER_NAMES[CLASS_NAMES[position]],
                    "score": float(probabilities[position]),
                }
                for position in decision["order"][1:4]
            ],
            "quality": quality,
        }

    def _error_response(
        self,
        error: str,
        started: float,
        decode_ms: float | None = None,
        detection_ms: float | None = None,
    ) -> dict:
        return {
            "prediction_id": str(uuid.uuid4()),
            "recognition_backend": self._backend_name(),
            "model_version": self._model_version(),
            "supported_identity_count": self._identity_count(),
            "detected_faces": 0,
            "faces": [],
            "processing_status": "error",
            "error": error,
            "timings_ms": {
                "image_decode_ms": decode_ms or 0.0,
                "face_detection_ms": detection_ms or 0.0,
                "embedding_extraction_ms": None,
                "classification_ms": None,
                "total_ms": (time.perf_counter() - started) * 1000,
            },
        }
