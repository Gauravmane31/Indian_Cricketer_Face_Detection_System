import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)

from src.config import (
    CLASS_NAMES,
    EVALUATION_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    MODEL_PATH,
    MODEL_SELECTION_PATH,
    SPLITS_DIR,
    THRESHOLD_PATH,
    UNKNOWN_CLASS,
)
from src.dataset_loader import load_image_arrays
from src.embedding_svm import SVM_MODEL_PATH, load_svm_predictor


def _write_blocked_report(reason: str) -> None:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "not_evaluated",
        "reason": reason,
        "metrics": None,
        "limitations": [
            "No held-out metrics are reported until a dataset and trained model are available."
        ],
    }
    (EVALUATION_DIR / "evaluation_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (EVALUATION_DIR / "evaluation_report.txt").write_text(
        f"Evaluation not performed: {reason}\n"
        "No accuracy, precision, recall, F1-score, confusion matrix, or "
        "unknown-rejection metrics are available.\n",
        encoding="utf-8",
    )


def calibrate_rejection_threshold(known_scores, unknown_scores=None) -> tuple[float, bool]:
    known_scores = np.asarray(known_scores, dtype=float)
    if known_scores.size == 0:
        raise ValueError("Validation predictions are required for calibration.")
    if unknown_scores is None or len(unknown_scores) == 0:
        return float(np.quantile(known_scores, 0.05)), True
    unknown_scores = np.asarray(unknown_scores, dtype=float)
    candidates = np.unique(np.concatenate([known_scores, unknown_scores]))
    best_threshold, best_score = 0.5, -1.0
    for threshold in candidates:
        known_acceptance = np.mean(known_scores >= threshold)
        unknown_rejection = np.mean(unknown_scores < threshold)
        score = (known_acceptance + unknown_rejection) / 2
        if score > best_score:
            best_score, best_threshold = score, float(threshold)
    return best_threshold, False


def _load_available_models() -> dict:
    models = {}
    if MODEL_PATH.is_file():
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("TensorFlow is required to evaluate MobileNetV2.") from exc
        models["mobilenetv2"] = tf.keras.models.load_model(MODEL_PATH)
    if SVM_MODEL_PATH.is_file():
        models["facenet_svm"] = load_svm_predictor()
    return models


def _unknown_images(split: str) -> np.ndarray:
    import cv2

    root = SPLITS_DIR / UNKNOWN_CLASS / split
    images = []
    if not root.exists():
        return np.empty((0, 224, 224, 3), dtype=np.float32)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
        }:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(cv2.resize(image, (224, 224)).astype(np.float32))
    return np.asarray(images, dtype=np.float32)


def _classification_metrics(y_true, probabilities, threshold, unknown_scores):
    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    accepted = confidence >= threshold
    known_accepted_count = int(np.sum(accepted))
    known_false_rejection_count = int(len(y_true) - known_accepted_count)
    unknown_scores = np.asarray(unknown_scores, dtype=float)
    unknown_accepted_count = int(np.sum(unknown_scores >= threshold))
    unknown_rejected_count = int(len(unknown_scores) - unknown_accepted_count)
    overall_accepted_count = known_accepted_count + unknown_accepted_count
    overall_count = len(y_true) + len(unknown_scores)
    correct_known_accepted_count = int(
        np.sum((predictions == y_true) & accepted)
    )
    report = classification_report(
        y_true,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "test_image_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "top_2_accuracy": float(
            top_k_accuracy_score(
                y_true,
                probabilities,
                k=min(2, len(CLASS_NAMES)),
                labels=list(range(len(CLASS_NAMES))),
            )
        ),
        "precision_macro": float(
            precision_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, predictions, average="weighted", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, predictions, average="weighted", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, predictions, average="weighted", zero_division=0)
        ),
        "known_player_acceptance_rate": float(np.mean(accepted)),
        "known_player_accepted_count": known_accepted_count,
        "known_player_false_rejection_count": known_false_rejection_count,
        "known_player_false_rejection_rate": (
            float(known_false_rejection_count / len(y_true)) if len(y_true) else None
        ),
        "correct_known_player_classification_rate": float(
            np.mean((predictions == y_true) & accepted)
        ),
        "accuracy_when_accepted": (
            float(np.mean(predictions[accepted] == y_true[accepted]))
            if np.any(accepted)
            else None
        ),
        "unknown_rejection_rate": (
            None
            if len(unknown_scores) == 0
            else float(np.mean(np.asarray(unknown_scores) < threshold))
        ),
        "false_acceptance_rate": (
            None
            if len(unknown_scores) == 0
            else float(unknown_accepted_count / len(unknown_scores))
        ),
        "unknown_rejected_count": unknown_rejected_count,
        "unknown_false_acceptance_count": unknown_accepted_count,
        "unknown_test_images": int(len(unknown_scores)),
        "overall_coverage": (
            float(overall_accepted_count / overall_count) if overall_count else None
        ),
        "overall_coverage_count": overall_accepted_count,
        "overall_sample_count": int(overall_count),
        "accuracy_among_accepted": (
            float(correct_known_accepted_count / overall_accepted_count)
            if overall_accepted_count
            else None
        ),
        "correct_accepted_known_count": correct_known_accepted_count,
        "sample_counts": {
            "known_test": int(len(y_true)),
            "known_accepted": known_accepted_count,
            "known_false_rejected": known_false_rejection_count,
            "unknown_test": int(len(unknown_scores)),
            "unknown_rejected": unknown_rejected_count,
            "unknown_false_accepted": unknown_accepted_count,
            "overall": int(overall_count),
            "overall_accepted": overall_accepted_count,
        },
        "per_class": report,
    }
    matrix = confusion_matrix(
        y_true, predictions, labels=list(range(len(CLASS_NAMES)))
    )
    return metrics, report, matrix


def _calibration_metrics(y_true, probabilities, bin_count: int = 10) -> dict:
    probabilities = np.asarray(probabilities, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    if len(y_true) == 0 or probabilities.shape != (len(y_true), len(CLASS_NAMES)):
        raise ValueError("Calibration metrics require aligned, non-empty class scores.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Calibration metrics received non-finite class scores.")
    confidence = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = predictions == y_true
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    bin_rows = []
    weighted_gap = 0.0
    for index in range(bin_count):
        lower, upper = edges[index], edges[index + 1]
        selected = (
            (confidence >= lower)
            & (confidence <= upper if index == bin_count - 1 else confidence < upper)
        )
        count = int(np.sum(selected))
        mean_confidence = float(np.mean(confidence[selected])) if count else None
        accuracy = float(np.mean(correct[selected])) if count else None
        if count:
            weighted_gap += count / len(y_true) * abs(accuracy - mean_confidence)
        bin_rows.append(
            {
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    one_hot = np.eye(len(CLASS_NAMES), dtype=float)[y_true]
    return {
        "sample_count": int(len(y_true)),
        "expected_calibration_error": float(weighted_gap),
        "multiclass_brier_score": float(
            np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
        ),
        "bin_count": bin_count,
        "bins": bin_rows,
        "method": (
            "Top-class confidence grouped into equal-width bins; ECE and multiclass "
            "Brier score are validation diagnostics only. No post-hoc calibration "
            "transform was fitted because the validation set has only 13 images."
        ),
    }


def _write_reliability_diagram(path, calibration: dict) -> None:
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal")
    bins = [
        row for row in calibration["bins"] if row["count"] and row["accuracy"] is not None
    ]
    if bins:
        axis.plot(
            [row["mean_confidence"] for row in bins],
            [row["accuracy"] for row in bins],
            marker="o",
            label=f"Model (n={calibration['sample_count']})",
        )
    axis.set(
        xlabel="Mean top-class score",
        ylabel="Observed accuracy",
        title="Validation reliability diagram",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _write_classification_csv(path, report):
    rows = [
        {"class": key, **values}
        for key, values in report.items()
        if isinstance(values, dict)
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class", "precision", "recall", "f1-score", "support"],
        )
        writer.writeheader()
        writer.writerows(rows)


def evaluate() -> dict:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    models = _load_available_models()
    if not models:
        reason = "No trained model was found."
        _write_blocked_report(reason)
        raise FileNotFoundError(reason)
    x_val, y_val = load_image_arrays("validation")
    x_test, y_test = load_image_arrays("test")
    if len(x_val) == 0 or len(x_test) == 0:
        reason = "Validation and held-out test splits must both contain known-player images."
        _write_blocked_report(reason)
        raise ValueError(reason)
    unknown_calibration = _unknown_images("calibration")
    unknown_test = _unknown_images("test")

    try:
        selection = json.loads(MODEL_SELECTION_PATH.read_text(encoding="utf-8"))
        selected_backend = selection["selected_backend"]
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Could not read the validation-based model selection: {exc}") from exc
    if selected_backend not in models:
        raise ValueError(
            f"Selected backend {selected_backend!r} has no trained model artifact."
        )

    results = {}
    artifacts = {}
    calibrations = {}
    for backend, model in models.items():
        validation_probabilities = model.predict(x_val, verbose=0)
        validation_calibration = _calibration_metrics(y_val, validation_probabilities)
        calibrations[backend] = validation_calibration
        (EVALUATION_DIR / f"calibration_{backend}.json").write_text(
            json.dumps(validation_calibration, indent=2) + "\n", encoding="utf-8"
        )
        _write_reliability_diagram(
            FIGURES_DIR / f"reliability_{backend}.png", validation_calibration
        )
        calibration_probabilities = (
            model.predict(unknown_calibration, verbose=0)
            if len(unknown_calibration)
            else np.empty((0, len(CLASS_NAMES)))
        )
        unknown_test_probabilities = (
            model.predict(unknown_test, verbose=0)
            if len(unknown_test)
            else np.empty((0, len(CLASS_NAMES)))
        )
        threshold, provisional = calibrate_rejection_threshold(
            np.max(validation_probabilities, axis=1),
            np.max(calibration_probabilities, axis=1)
            if len(calibration_probabilities)
            else None,
        )
        test_probabilities = model.predict(x_test, verbose=0)
        unknown_scores = np.max(unknown_test_probabilities, axis=1)
        metrics, report, matrix = _classification_metrics(
            y_test, test_probabilities, threshold, unknown_scores
        )
        metrics.update(
            {
                "validation_image_count": int(len(y_val)),
                "validation_calibration": validation_calibration,
                "score_semantics": (
                    "SVC probability estimates with internal Platt scaling; "
                    "not independently validated as calibrated probabilities."
                    if backend == "facenet_svm"
                    else "Raw MobileNetV2 softmax scores; not independently calibrated."
                ),
                "unknown_calibration_images": int(len(unknown_calibration)),
                "rejection_threshold": threshold,
                "rejection_threshold_provisional": provisional,
                "unknown_calibration_identity_count": len(
                    {
                        path.parent.name
                        for path in (SPLITS_DIR / UNKNOWN_CLASS / "calibration").rglob("*")
                        if path.is_file()
                    }
                ),
                "unknown_test_identity_count": len(
                    {
                        path.parent.name
                        for path in (SPLITS_DIR / UNKNOWN_CLASS / "test").rglob("*")
                        if path.is_file()
                    }
                ),
            }
        )
        results[backend] = metrics
        artifacts[backend] = (report, matrix)
        (EVALUATION_DIR / f"evaluation_{backend}.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        _write_classification_csv(
            EVALUATION_DIR / f"classification_report_{backend}.csv", report
        )
        np.savetxt(
            EVALUATION_DIR / f"confusion_matrix_{backend}.csv",
            matrix,
            delimiter=",",
            fmt="%d",
        )

    selected_metrics = results[selected_backend]
    selected_report, selected_matrix = artifacts[selected_backend]
    THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "backend": selected_backend,
                "threshold": selected_metrics["rejection_threshold"],
                "provisional": selected_metrics["rejection_threshold_provisional"],
                "known_validation_images": len(y_val),
                "unknown_calibration_images": len(unknown_calibration),
                "unknown_calibration_identities": selected_metrics[
                    "unknown_calibration_identity_count"
                ],
                "method": "balanced known acceptance and unknown rejection"
                if len(unknown_calibration)
                else "5th percentile of known validation confidence",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    metadata_path = MODELS_DIR / "model_metadata.json"
    model_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    model_metadata["rejection_threshold"] = {
        "backend": selected_backend,
        "value": selected_metrics["rejection_threshold"],
        "provisional": selected_metrics["rejection_threshold_provisional"],
        "calibration_known_images": len(y_val),
        "calibration_unknown_images": len(unknown_calibration),
        "method": "balanced known acceptance and unknown rejection"
        if len(unknown_calibration)
        else "5th percentile of known validation confidence",
    }
    model_metadata["held_out_evaluation"] = {
        "known_test_images": selected_metrics["test_image_count"],
        "unknown_test_images": selected_metrics["unknown_test_images"],
        "unknown_test_identities": selected_metrics["unknown_test_identity_count"],
        "results_are_exploratory": True,
    }
    metadata_path.write_text(
        json.dumps(model_metadata, indent=2) + "\n", encoding="utf-8"
    )

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _write_classification_csv(
        EVALUATION_DIR / "classification_report.csv", selected_report
    )
    with (EVALUATION_DIR / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *CLASS_NAMES])
        for label, row in zip(CLASS_NAMES, selected_matrix):
            writer.writerow([label, *row.tolist()])

    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        selected_matrix,
        annot=True,
        fmt="d",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axis,
    )
    axis.set(
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Held-out Confusion Matrix ({selected_backend})",
    )
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "confusion_matrix.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        CLASS_NAMES,
        [selected_report[name]["f1-score"] for name in CLASS_NAMES],
    )
    axis.set(xlabel="Player", ylabel="F1-score", title="Held-out per-class F1-score", ylim=(0, 1))
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "per_class_f1.png")
    plt.close(figure)

    class_distribution = {
        split: [
            len(
                [
                    path
                    for path in (SPLITS_DIR / split / name).rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                ]
            )
            for name in CLASS_NAMES
        ]
        for split in ("train", "validation", "test")
    }
    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(CLASS_NAMES))
    width = 0.25
    for offset, (split, counts) in enumerate(class_distribution.items()):
        axis.bar(positions + (offset - 1) * width, counts, width, label=split)
    axis.set_xticks(positions, CLASS_NAMES, rotation=25, ha="right")
    axis.set(xlabel="Player", ylabel="Image count", title="Known-player class distribution")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "class_distribution.png")
    plt.close(figure)

    history_path = MODELS_DIR / "training_history.json"
    if history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
            if metric in history and f"val_{metric}" in history:
                figure, axis = plt.subplots(figsize=(8, 5))
                axis.plot(history[metric], label=f"Training {metric}")
                axis.plot(history[f"val_{metric}"], label=f"Validation {metric}")
                axis.set(xlabel="Epoch", ylabel=title, title=f"Training vs validation {metric}")
                axis.legend()
                figure.tight_layout()
                figure.savefig(FIGURES_DIR / f"training_validation_{metric}.png")
                plt.close(figure)

    summary = {
        "status": "completed",
        "selected_backend": selected_backend,
        "model_selection": selection,
        "test_metrics_by_backend": results,
        "validation_calibration_by_backend": calibrations,
        "class_distribution": class_distribution,
        "metrics": selected_metrics,
        "per_class": selected_report,
        "confusion_matrix": selected_matrix.tolist(),
        "limitations": [
            "Only 15-17 known-player face crops per class passed preprocessing.",
            "Each known-player test class has only two or three images; metrics are highly uncertain.",
            "Unknown rejection was tested on ten other cricketer identities, disjoint by identity between calibration and test, not on arbitrary public populations.",
            "The uploader's CC0 declaration does not independently verify rights to the third-party photographs.",
            "The dataset's folder labels were used as provided and were not individually verified by a human annotator.",
            "Validation calibration diagnostics use only 13 known images and are too small to establish reliable calibration.",
        ],
    }
    (EVALUATION_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    validation_comparison = selection.get("validation_comparison", {})
    report_lines = ["Validation model comparison:"]
    for backend, metrics in results.items():
        validation_metrics = validation_comparison.get(backend, {})
        report_lines.append(
            f"{backend}: validation accuracy="
            f"{validation_metrics.get('validation_accuracy', float('nan')):.4f}, "
            f"validation macro F1="
            f"{validation_metrics.get('validation_macro_f1', float('nan')):.4f}; "
            f"held-out accuracy={metrics['accuracy']:.4f}, "
            f"balanced accuracy={metrics['balanced_accuracy']:.4f}, "
            f"top-2 accuracy={metrics['top_2_accuracy']:.4f}, "
            f"macro F1={metrics['f1_macro']:.4f}"
        )
    validation_calibration = selected_metrics["validation_calibration"]
    accepted_accuracy = selected_metrics["accuracy_among_accepted"]
    accepted_accuracy_text = (
        f"{accepted_accuracy:.4f}" if accepted_accuracy is not None else "undefined"
    )
    report_lines.extend(
        [
            "",
            f"Selected model: {selected_backend}",
            f"Known held-out images: {selected_metrics['test_image_count']}",
            f"Accuracy: {selected_metrics['accuracy']:.4f}",
            f"Balanced accuracy: {selected_metrics['balanced_accuracy']:.4f}",
            f"Top-2 accuracy: {selected_metrics['top_2_accuracy']:.4f}",
            f"Macro precision: {selected_metrics['precision_macro']:.4f}",
            f"Macro recall: {selected_metrics['recall_macro']:.4f}",
            f"Macro F1: {selected_metrics['f1_macro']:.4f}",
            f"Weighted F1: {selected_metrics['f1_weighted']:.4f}",
            "",
            "Per-class held-out metrics (precision, recall, F1, support):",
        ]
    )
    for class_name in CLASS_NAMES:
        class_metrics = selected_report[class_name]
        report_lines.append(
            f"{class_name}: "
            f"{class_metrics['precision']:.4f}, "
            f"{class_metrics['recall']:.4f}, "
            f"{class_metrics['f1-score']:.4f}, "
            f"{int(class_metrics['support'])}"
        )
    report_lines.extend(
        [
            "",
            "Unknown rejection (threshold calibrated on validation identities):",
            f"Threshold: {selected_metrics['rejection_threshold']:.6f} "
            f"(provisional={selected_metrics['rejection_threshold_provisional']})",
            f"Known accepted: {selected_metrics['known_player_accepted_count']}/"
            f"{selected_metrics['test_image_count']}; "
            f"known false rejections: "
            f"{selected_metrics['known_player_false_rejection_count']}/"
            f"{selected_metrics['test_image_count']}",
            f"Unknown calibration: {selected_metrics['unknown_calibration_images']} "
            f"images, {selected_metrics['unknown_calibration_identity_count']} identities",
            f"Unknown test rejected: {selected_metrics['unknown_rejected_count']}/"
            f"{selected_metrics['unknown_test_images']} "
            f"({selected_metrics['unknown_rejection_rate']:.4f})",
            f"Unknown false accepts: "
            f"{selected_metrics['unknown_false_acceptance_count']}/"
            f"{selected_metrics['unknown_test_images']} "
            f"({selected_metrics['false_acceptance_rate']:.4f})",
            f"Overall accepted coverage: "
            f"{selected_metrics['overall_coverage_count']}/"
            f"{selected_metrics['overall_sample_count']} "
            f"({selected_metrics['overall_coverage']:.4f})",
            f"Accuracy among accepted: "
            f"{selected_metrics['correct_accepted_known_count']}/"
            f"{selected_metrics['overall_coverage_count']} "
            f"({accepted_accuracy_text})",
            "",
            f"Validation calibration diagnostics (n={validation_calibration['sample_count']}): "
            f"ECE={validation_calibration['expected_calibration_error']:.4f}, "
            f"multiclass Brier="
            f"{validation_calibration['multiclass_brier_score']:.4f}",
            "Calibration diagnostics are highly uncertain at this sample size.",
            "Results are exploratory because of the small known test set.",
        ]
    )
    (EVALUATION_DIR / "evaluation_report.txt").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
