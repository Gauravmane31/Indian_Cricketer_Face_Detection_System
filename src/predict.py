import json
import time
from pathlib import Path

import numpy as np

from src.config import (
    CLASS_NAMES,
    CLASS_MAPPING_PATH,
    MODEL_PATH,
    MODEL_SELECTION_PATH,
    PLAYER_NAMES,
    THRESHOLD_PATH,
)
from src.embedding_svm import SVM_MODEL_PATH, load_svm_predictor
from src.face_detector import FaceDetector
from src.preprocessing import crop_face, load_image, preprocess_face


def _load_model():
    if not CLASS_MAPPING_PATH.is_file():
        raise FileNotFoundError(f"Class mapping not found: {CLASS_MAPPING_PATH}")
    try:
        class_mapping = json.loads(CLASS_MAPPING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read class mapping: {exc}") from exc
    expected_mapping = {name: index for index, name in enumerate(CLASS_NAMES)}
    if class_mapping != expected_mapping:
        raise ValueError(
            "Class mapping does not match the model's five configured output classes."
        )
    backend, model_path = get_model_status()
    if backend == "facenet_svm":
        return load_svm_predictor()
    if backend != "mobilenetv2":
        raise ValueError(f"Unsupported selected model backend: {backend}")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for prediction.") from exc
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    return tf.keras.models.load_model(model_path)


def get_model_status():
    backend = "mobilenetv2"
    if MODEL_SELECTION_PATH.is_file():
        selection = json.loads(MODEL_SELECTION_PATH.read_text(encoding="utf-8"))
        backend = selection.get("selected_backend", backend)
    paths = {
        "mobilenetv2": MODEL_PATH,
        "facenet_svm": SVM_MODEL_PATH,
    }
    return backend, paths.get(backend, MODEL_PATH)


def _face_quality(image, box: tuple[int, int, int, int]) -> dict:
    x, y, width, height = box
    image_height, image_width = image.shape[:2]
    crop = image[max(0, y) : min(image_height, y + height),
                 max(0, x) : min(image_width, x + width)]
    if crop.size == 0:
        return {
            "face_width": int(width),
            "face_height": int(height),
            "face_area_fraction": 0.0,
            "blur_laplacian_variance": None,
            "brightness_mean": None,
            "contrast_stddev": None,
            "warnings": ["Detected face box produced an empty crop."],
        }
    import cv2

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    warnings = []
    if min(width, height) < 60 or (width * height) / (image_width * image_height) < 0.01:
        warnings.append("Face is small relative to the image; prediction may be unreliable.")
    if blur < 30:
        warnings.append("Face crop may be blurred.")
    if brightness < 30 or brightness > 225:
        warnings.append("Face crop has extreme brightness or darkness.")
    if contrast < 15:
        warnings.append("Face crop has low contrast.")
    return {
        "face_width": int(width),
        "face_height": int(height),
        "face_area_fraction": float((width * height) / (image_width * image_height)),
        "blur_laplacian_variance": blur,
        "brightness_mean": brightness,
        "contrast_stddev": contrast,
        "warnings": warnings,
    }


def predict_image(source, model=None, detector: FaceDetector | None = None) -> dict:
    result = {
        "status": "error",
        "predicted_player": None,
        "confidence": None,
        "probabilities": {PLAYER_NAMES[name]: 0.0 for name in CLASS_NAMES},
        "class_scores": {PLAYER_NAMES[name]: 0.0 for name in CLASS_NAMES},
        "rejected": False,
        "unknown_rejection_status": "not_evaluated",
        "low_confidence": False,
        "prediction_warning": None,
        "score_semantics": None,
        "face_crop": None,
        "face_quality": None,
        "timings_ms": {
            "image_decode": None,
            "face_detection": None,
            "embedding_extraction": None,
            "classification": None,
            "total": None,
        },
        "error": None,
    }
    total_started = time.perf_counter()
    decode_started = time.perf_counter()
    try:
        image = load_image(source)
    except (OSError, ValueError) as exc:
        result["error"] = str(exc)
        result["timings_ms"]["image_decode"] = (
            time.perf_counter() - decode_started
        ) * 1000
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result

    result["timings_ms"]["image_decode"] = (
        time.perf_counter() - decode_started
    ) * 1000
    detector = detector or FaceDetector()
    detection_started = time.perf_counter()
    faces = detector.detect_faces(image)
    result["timings_ms"]["face_detection"] = (
        time.perf_counter() - detection_started
    ) * 1000
    if len(faces) == 0:
        result["error"] = "No face was detected."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    if len(faces) > 1:
        result["error"] = f"Expected one face, but detected {len(faces)}."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result

    try:
        face_quality = _face_quality(image, faces[0])
        face = preprocess_face(crop_face(image, faces[0]))
    except (ValueError, OSError) as exc:
        result["error"] = f"Could not prepare detected face: {exc}"
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    result["face_quality"] = face_quality
    result["face_crop"] = face
    if model is None:
        try:
            backend, model_path = get_model_status()
            if not model_path.is_file():
                result["error"] = f"Trained model not found: {model_path}"
                result["timings_ms"]["total"] = (
                    time.perf_counter() - total_started
                ) * 1000
                return result
            model = _load_model()
        except (OSError, RuntimeError, ValueError) as exc:
            result["error"] = str(exc)
            result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
            return result
    if not THRESHOLD_PATH.is_file():
        result["error"] = "Rejection threshold is not calibrated; run evaluation before prediction."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result

    batch = np.expand_dims(face.astype(np.float32), axis=0)
    try:
        if hasattr(model, "predict_with_timing"):
            batch_probabilities, timing = model.predict_with_timing(batch)
            result["timings_ms"]["embedding_extraction"] = timing[
                "embedding_extraction_ms"
            ]
            result["timings_ms"]["classification"] = timing["classification_ms"]
            probabilities = np.asarray(batch_probabilities)[0]
        else:
            classification_started = time.perf_counter()
            probabilities = np.asarray(model.predict(batch, verbose=0))[0]
            result["timings_ms"]["classification"] = (
                time.perf_counter() - classification_started
            ) * 1000
    except (RuntimeError, ValueError) as exc:
        result["error"] = f"Model prediction failed: {exc}"
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    if probabilities.shape != (len(CLASS_NAMES),):
        result["error"] = (
            f"Model returned {probabilities.size} probabilities; "
            f"expected {len(CLASS_NAMES)}."
        )
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        result["error"] = "Model returned invalid class probabilities."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    try:
        threshold_data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        threshold = float(threshold_data["threshold"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["error"] = f"Could not read the calibrated rejection threshold: {exc}"
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    if not 0 <= threshold <= 1:
        result["error"] = "Calibrated rejection threshold must be between 0 and 1."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    result["confidence"] = confidence
    class_scores = {
        PLAYER_NAMES[name]: float(probabilities[position])
        for position, name in enumerate(CLASS_NAMES)
    }
    result["probabilities"] = class_scores
    result["class_scores"] = class_scores
    result["rejected"] = confidence < threshold
    result["low_confidence"] = result["rejected"]
    result["unknown_rejection_status"] = (
        "rejected" if result["rejected"] else "accepted"
    )
    result["predicted_player"] = (
        "Unknown Player" if result["rejected"] else PLAYER_NAMES[CLASS_NAMES[index]]
    )
    result["status"] = "rejected" if result["rejected"] else "predicted"
    result["prediction_warning"] = (
        "Model score is below the validation-derived rejection threshold."
        if result["rejected"]
        else None
    )
    if face_quality["warnings"]:
        quality_warning = " ".join(face_quality["warnings"])
        result["prediction_warning"] = (
            f"{result['prediction_warning']} {quality_warning}".strip()
        )
    result["score_semantics"] = (
        "SVC probability estimates with internal Platt scaling; not independently "
        "validated as calibrated probabilities."
        if get_model_status()[0] == "facenet_svm"
        else "Raw MobileNetV2 softmax scores; not independently calibrated."
    )
    result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
    return result
