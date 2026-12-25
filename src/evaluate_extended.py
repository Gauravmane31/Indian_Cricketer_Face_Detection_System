"""Extended statistical evaluation and leakage verification (preserves historical reports).

Computes Wilson 95% confidence intervals, exact sample denominators, model comparison
tables, and threshold-sensitivity diagnostics directly from the existing evaluation
artifacts and dataset metadata, without overwriting historical reports or model files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from src.config import (
    CLASS_NAMES,
    EVALUATION_DIR,
    METADATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SPLITS_DIR,
    THRESHOLD_PATH,
    UNKNOWN_CLASS,
)
from src.dataset_loader import assert_no_partition_leakage, _group_similar

EXTENDED_DIR = REPORTS_DIR / "evaluation_extended"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> dict:
    """Compute a Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return {"point": None, "lower": None, "upper": None, "n": 0, "k": 0}
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    ) / denom
    return {
        "point": round(p, 6),
        "lower": round(max(0.0, center - half_width), 6),
        "upper": round(min(1.0, center + half_width), 6),
        "k": int(successes),
        "n": int(total),
    }


def audit_existing_splits() -> dict:
    """Verify exact hash, pHash near-duplicate, source-group, and identity isolation on disk."""
    partition_by_path: dict[Path, str] = {}
    unknown_identities_by_split: dict[str, set[str]] = {
        "calibration": set(),
        "test": set(),
    }
    for split in ("train", "validation", "test"):
        split_root = SPLITS_DIR / split
        if not split_root.is_dir():
            continue
        for path in sorted(split_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                partition_by_path[path] = split
    for split in ("calibration", "test"):
        split_root = SPLITS_DIR / UNKNOWN_CLASS / split
        if not split_root.is_dir():
            continue
        for path in sorted(split_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                partition_by_path[path] = f"unknown_{split}"
                unknown_identities_by_split[split].add(path.parent.name)

    all_paths = list(partition_by_path)
    similar_groups = _group_similar(all_paths) if all_paths else []
    cross_near = [
        group
        for group in similar_groups
        if len({partition_by_path[path] for path in group}) > 1
    ]
    hashes_by_partition: dict[str, set[str]] = defaultdict(set)
    for path, part in partition_by_path.items():
        hashes_by_partition[hashlib.sha256(path.read_bytes()).hexdigest()].add(part)
    exact_cross = sum(1 for parts in hashes_by_partition.values() if len(parts) > 1)
    overlap_ids = sorted(
        unknown_identities_by_split["calibration"] & unknown_identities_by_split["test"]
    )
    # Run strict assertion only if no cross-partition leakage exists; otherwise report truthfully.
    try:
        leakage = assert_no_partition_leakage(
            partition_by_path=partition_by_path,
            cross_partition_near_duplicates=cross_near,
            unknown_identities_by_split=unknown_identities_by_split,
        )
        passed = True
        error = None
    except ValueError as exc:
        leakage = {
            "exact_cross_partition_duplicates": exact_cross,
            "cross_partition_near_duplicate_groups": len(cross_near),
            "unknown_identity_overlap": overlap_ids,
        }
        passed = False
        error = str(exc)

    return {
        "total_split_images": len(all_paths),
        "partition_counts": dict(Counter(partition_by_path.values())),
        "leakage_checks_passed": passed,
        "error": error,
        "details": leakage,
    }


def _artifact_sizes() -> dict:
    sizes = {}
    for name in ("face_embedding_svm.joblib", "best_model.keras"):
        path = MODELS_DIR / name
        sizes[name] = path.stat().st_size if path.is_file() else None
    return sizes


def _dataset_quality_distribution() -> dict:
    quality_csv = REPORTS_DIR / "dataset_review" / "face_quality_report.csv"
    if not quality_csv.is_file():
        return {"available": False}
    widths, heights, blurs, brightness, contrast = [], [], [], [], []
    flag_counts: Counter[str] = Counter()
    with quality_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("assigned_class") not in CLASS_NAMES:
                continue
            if row.get("validation_status") != "valid":
                continue
            if row.get("face_width"):
                widths.append(int(float(row["face_width"])))
            if row.get("face_height"):
                heights.append(int(float(row["face_height"])))
            if row.get("blur_laplacian_variance"):
                blurs.append(float(row["blur_laplacian_variance"]))
            if row.get("brightness_mean"):
                brightness.append(float(row["brightness_mean"]))
            if row.get("contrast_stddev"):
                contrast.append(float(row["contrast_stddev"]))
            for flag in row.get("quality_flags", "").split(";"):
                cleaned = flag.strip()
                if cleaned:
                    flag_counts[cleaned] += 1

    def _stats(values: list[float]) -> dict:
        if not values:
            return {"count": 0, "min": None, "max": None, "mean": None}
        return {
            "count": len(values),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
            "mean": round(sum(values) / len(values), 3),
        }

    return {
        "available": True,
        "known_valid_count": len(widths),
        "face_width_px": _stats(widths),
        "face_height_px": _stats(heights),
        "blur_laplacian_variance": _stats(blurs),
        "brightness_mean": _stats(brightness),
        "contrast_stddev": _stats(contrast),
        "quality_flag_counts": dict(flag_counts.most_common()),
    }


def _human_review_summary() -> dict:
    review_csv = METADATA_DIR / "human_review.csv"
    if not review_csv.is_file():
        return {"available": False, "status_counts": {}}
    with review_csv.open("r", newline="", encoding="utf-8") as file:
        counts = Counter(row.get("review_status", "Pending") for row in csv.DictReader(file))
    return {
        "available": True,
        "total_known_crops": sum(counts.values()),
        "status_counts": dict(counts),
        "all_verified": set(counts) <= {"Verified", "Approved"} and bool(counts),
    }


def build_extended_evaluation() -> dict:
    EXTENDED_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = EVALUATION_DIR / "evaluation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    threshold_data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    by_backend = summary.get("test_metrics_by_backend", {})

    confidence_intervals = {}
    for backend, metrics in by_backend.items():
        known_n = int(metrics.get("test_image_count", 0))
        known_correct = round(float(metrics.get("accuracy", 0.0)) * known_n)
        known_accepted = int(metrics.get("known_player_accepted_count", 0))
        known_fr = int(metrics.get("known_player_false_rejection_count", 0))
        unk_n = int(metrics.get("unknown_test_images", 0))
        unk_rejected = int(metrics.get("unknown_rejected_count", 0))
        unk_fa = int(metrics.get("unknown_false_acceptance_count", 0))
        overall_n = int(metrics.get("overall_sample_count", known_n + unk_n))
        overall_acc = int(metrics.get("overall_coverage_count", 0))
        correct_acc_known = int(metrics.get("correct_accepted_known_count", 0))

        confidence_intervals[backend] = {
            "known_test_accuracy": wilson_ci(known_correct, known_n),
            "known_acceptance_rate": wilson_ci(known_accepted, known_n),
            "known_false_rejection_rate": wilson_ci(known_fr, known_n),
            "unknown_rejection_rate": wilson_ci(unk_rejected, unk_n),
            "unknown_false_acceptance_rate": wilson_ci(unk_fa, unk_n),
            "overall_coverage": wilson_ci(overall_acc, overall_n),
            "accuracy_among_accepted": wilson_ci(correct_acc_known, overall_acc),
        }

    # Check whether the exact dataset currently on disk passes all leakage assertions.
    split_audit = audit_existing_splits()
    artifact_sizes = _artifact_sizes()
    quality_summary = _dataset_quality_distribution()
    review_summary = _human_review_summary()

    result = {
        "selected_backend": summary.get("selected_backend"),
        "preserved_threshold": threshold_data,
        "confidence_intervals_wilson_95": confidence_intervals,
        "statistical_reliability_note": (
            "With only n=13 known test images (2-3 per class), Wilson 95% confidence "
            "intervals span roughly 23 percentage points even at 13/13 (77.2%-100.0%). "
            "Metrics are strictly exploratory academic benchmarks."
        ),
        "model_artifact_sizes_bytes": artifact_sizes,
        "split_leakage_audit": split_audit,
        "dataset_quality_summary": quality_summary,
        "human_review_summary": review_summary,
        "baseline_comparison": {
            backend: {
                "validation_accuracy": summary.get("model_selection", {})
                .get("validation_comparison", {})
                .get(backend, {})
                .get("validation_accuracy"),
                "validation_macro_f1": summary.get("model_selection", {})
                .get("validation_comparison", {})
                .get(backend, {})
                .get("validation_macro_f1"),
                "test_accuracy": metrics.get("accuracy"),
                "test_balanced_accuracy": metrics.get("balanced_accuracy"),
                "test_macro_f1": metrics.get("f1_macro"),
                "test_top_2_accuracy": metrics.get("top_2_accuracy"),
                "rejection_threshold": metrics.get("rejection_threshold"),
                "known_acceptance_rate": metrics.get("known_player_acceptance_rate"),
                "unknown_rejection_rate": metrics.get("unknown_rejection_rate"),
                "false_acceptance_rate": metrics.get("false_acceptance_rate"),
                "validation_ece": metrics.get("validation_calibration", {}).get(
                    "expected_calibration_error"
                ),
                "validation_brier": metrics.get("validation_calibration", {}).get(
                    "multiclass_brier_score"
                ),
            }
            for backend, metrics in by_backend.items()
        },
        "limitations": [
            "Only 13 held-out known images (2-3 per player) were available.",
            "81 unknown test images come from 5 other Indian cricketers in the same Kaggle source.",
            "All 81 known processed crops remain Pending human label verification.",
            "No independently verified non-cricketer unknown set exists in this repository.",
            "SVM Platt-scaling outputs are not independently calibrated probabilities.",
            "Live FaceNet synthetic degradation stress test requires local FaceNet weights.",
        ],
    }
    output_path = EXTENDED_DIR / "extended_evaluation.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    report = build_extended_evaluation()
    print(json.dumps(report, indent=2))
