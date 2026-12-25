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
    SEVERE_BLUR_LAPLACIAN_THRESHOLD,
    THRESHOLD_PATH,
    UNCERTAIN_MARGIN_THRESHOLD,
    UNCERTAIN_SCORE_BAND,
)
from src.embedding_svm import SVM_MODEL_PATH, load_svm_predictor
from src.face_detector import FaceDetector
from src.preprocessing import crop_face, load_image, preprocess_face


def classify_scores(
    probabilities: np.ndarray,
    threshold: float,
    quality_warnings: list[str] | None = None,
    blur_laplacian_variance: float | None = None,
    margin_threshold: float = UNCERTAIN_MARGIN_THRESHOLD,
    score_band: float = UNCERTAIN_SCORE_BAND,
) -> dict:
    """Shared open-set decision logic for CLI and API inference.

    Returns one of three explicit states:
    - "unknown": top score is below the validation-calibrated rejection threshold.
    - "uncertain": top score passes the threshold but has a narrow top-1/top-2 margin,
      falls inside the borderline band above the threshold, or suffers severe blur.
    - "accepted": top score passes the threshold and uncertainty checks.
    """
    probs = np.asarray(probabilities, dtype=float)
    if probs.shape != (len(CLASS_NAMES),):
        raise ValueError(f"Expected {len(CLASS_NAMES)} class scores, got {probs.size}.")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("Model returned invalid class probabilities.")

    order = np.argsort(probs)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    top1_score = float(probs[top1_idx])
    top2_score = float(probs[top2_idx]) if len(order) > 1 else 0.0
    score_margin = float(top1_score - top2_score)

    rejected = top1_score < threshold
    uncertainty_reasons: list[str] = []
    if not rejected:
        if score_margin < margin_threshold:
            uncertainty_reasons.append(
                f"Narrow margin ({score_margin:.3f}) between top two candidate classes."
            )
        if top1_score < threshold + score_band:
            uncertainty_reasons.append(
                f"Decision score ({top1_score:.3f}) is close to the rejection threshold ({threshold:.3f})."
            )
        if (
            blur_laplacian_variance is not None
            and blur_laplacian_variance < SEVERE_BLUR_LAPLACIAN_THRESHOLD
        ):
            uncertainty_reasons.append(
                "Severe blur detected in face crop; prediction reliability is degraded."
            )

    uncertain = (not rejected) and bool(uncertainty_reasons)
    if rejected:
        decision_state = "unknown"
        predicted_class = "unknown"
        predicted_player = "Unknown Player"
    elif uncertain:
        decision_state = "uncertain"
        predicted_class = CLASS_NAMES[top1_idx]
        predicted_player = PLAYER_NAMES[predicted_class]
    else:
        decision_state = "accepted"
        predicted_class = CLASS_NAMES[top1_idx]
        predicted_player = PLAYER_NAMES[predicted_class]

    return {
        "decision_state": decision_state,
        "predicted_class": predicted_class,
        "predicted_player": predicted_player,
        "rejected": rejected,
        "uncertain": uncertain,
        "uncertainty_reasons": uncertainty_reasons,
        "decision_score": top1_score,
        "score_margin": score_margin,
        "top_index": top1_idx,
        "order": [int(idx) for idx in order],
        "quality_warnings": list(quality_warnings or []),
    }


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
    if x <= 1 or y <= 1 or (x + width) >= image_width - 1 or (y + height) >= image_height - 1:
        warnings.append("Face bounding box touches the image border and may be clipped.")
    aspect_ratio = width / max(1, height)
    if aspect_ratio < 0.65 or aspect_ratio > 1.55:
        warnings.append("Unusual face aspect ratio; head pose or crop may be suboptimal.")
    return {
        "face_width": int(width),
        "face_height": int(height),
        "face_area_fraction": float((width * height) / (image_width * image_height)),
        "blur_laplacian_variance": blur,
        "brightness_mean": brightness,
        "contrast_stddev": contrast,
        "warnings": warnings,
    }


def predict_image(
    source,
    model=None,
    detector: FaceDetector | None = None,
    allow_multiple_faces: bool = False,
) -> dict:
    result = {
        "status": "error",
        "predicted_player": None,
        "decision_state": "error",
        "confidence": None,
        "score_margin": None,
        "probabilities": {PLAYER_NAMES[name]: 0.0 for name in CLASS_NAMES},
        "class_scores": {PLAYER_NAMES[name]: 0.0 for name in CLASS_NAMES},
        "rejected": False,
        "uncertain": False,
        "uncertainty_reasons": [],
        "unknown_rejection_status": "not_evaluated",
        "low_confidence": False,
        "prediction_warning": None,
        "score_semantics": None,
        "face_crop": None,
        "face_quality": None,
        "detected_faces": 0,
        "faces": [],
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
    result["detected_faces"] = len(faces)
    if len(faces) == 0:
        result["error"] = "No face was detected."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    if len(faces) > 1 and not allow_multiple_faces:
        result["error"] = f"Expected one face, but detected {len(faces)}."
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result

    try:
        prepared_faces = []
        qualities = []
        for box in faces:
            qualities.append(_face_quality(image, box))
            prepared_faces.append(preprocess_face(crop_face(image, box)))
        face_quality = qualities[0]
        face = prepared_faces[0]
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

    batch = np.stack([item.astype(np.float32) for item in prepared_faces], axis=0)
    try:
        if hasattr(model, "predict_with_timing"):
            batch_probabilities, timing = model.predict_with_timing(batch)
            result["timings_ms"]["embedding_extraction"] = timing[
                "embedding_extraction_ms"
            ]
            result["timings_ms"]["classification"] = timing["classification_ms"]
            batch_probabilities = np.asarray(batch_probabilities)
        else:
            classification_started = time.perf_counter()
            batch_probabilities = np.asarray(model.predict(batch, verbose=0))
            result["timings_ms"]["classification"] = (
                time.perf_counter() - classification_started
            ) * 1000
    except (RuntimeError, ValueError) as exc:
        result["error"] = f"Model prediction failed: {exc}"
        result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
        return result
    probabilities = np.asarray(batch_probabilities)[0]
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
    decision = classify_scores(
        probabilities,
        threshold=threshold,
        quality_warnings=face_quality["warnings"],
        blur_laplacian_variance=face_quality.get("blur_laplacian_variance"),
    )
    score_semantics = (
        "SVC probability estimates with internal Platt scaling; not independently "
        "validated as calibrated probabilities."
        if get_model_status()[0] == "facenet_svm"
        else "Raw MobileNetV2 softmax scores; not independently calibrated."
    )
    face_summaries = []
    for idx, box in enumerate(faces):
        row_probs = np.asarray(batch_probabilities)[idx]
        row_decision = classify_scores(
            row_probs,
            threshold=threshold,
            quality_warnings=qualities[idx]["warnings"],
            blur_laplacian_variance=qualities[idx].get("blur_laplacian_variance"),
        )
        face_summaries.append(
            {
                "box": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]},
                "decision_state": row_decision["decision_state"],
                "predicted_class": row_decision["predicted_class"],
                "predicted_player": row_decision["predicted_player"],
                "rejected": row_decision["rejected"],
                "uncertain": row_decision["uncertain"],
                "uncertainty_reasons": row_decision["uncertainty_reasons"],
                "decision_score": row_decision["decision_score"],
                "score_margin": row_decision["score_margin"],
                "score_semantics": score_semantics,
                "quality": qualities[idx],
            }
        )
    result["faces"] = face_summaries
    result["confidence"] = decision["decision_score"]
    result["score_margin"] = decision["score_margin"]
    class_scores = {
        PLAYER_NAMES[name]: float(probabilities[position])
        for position, name in enumerate(CLASS_NAMES)
    }
    result["probabilities"] = class_scores
    result["class_scores"] = class_scores
    result["rejected"] = decision["rejected"]
    result["uncertain"] = decision["uncertain"]
    result["uncertainty_reasons"] = decision["uncertainty_reasons"]
    result["decision_state"] = decision["decision_state"]
    result["low_confidence"] = decision["rejected"] or decision["uncertain"]
    result["unknown_rejection_status"] = (
        "rejected"
        if decision["rejected"]
        else ("uncertain" if decision["uncertain"] else "accepted")
    )
    result["predicted_player"] = decision["predicted_player"]
    result["status"] = (
        "rejected"
        if decision["rejected"]
        else ("uncertain" if decision["uncertain"] else "predicted")
    )
    warnings_list: list[str] = []
    if decision["rejected"]:
        warnings_list.append("Model score is below the validation-derived rejection threshold.")
    elif decision["uncertain"]:
        warnings_list.extend(decision["uncertainty_reasons"])
    if face_quality["warnings"]:
        warnings_list.extend(face_quality["warnings"])
    result["prediction_warning"] = " ".join(warnings_list) if warnings_list else None
    result["score_semantics"] = score_semantics
    result["timings_ms"]["total"] = (time.perf_counter() - total_started) * 1000
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Classify one or more faces of five supported Indian cricket players."
    )
    parser.add_argument("image", type=Path, help="Path to a JPG/JPEG/PNG image.")
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Return predictions for every detected face instead of rejecting multi-face images.",
    )
    args = parser.parse_args()
    output = predict_image(args.image, allow_multiple_faces=args.allow_multiple)
    output.pop("face_crop", None)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
