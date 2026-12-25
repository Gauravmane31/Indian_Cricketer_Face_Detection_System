"""Generate auditable dataset-review materials without changing source images."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import (
    CLASS_NAMES,
    GOVERNANCE_REVIEW_STATUSES,
    LEGACY_TO_GOVERNANCE_STATUS,
    METADATA_DIR,
    PLAYER_NAMES,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    SPLITS_DIR,
)
from src.dataset_loader import _group_similar
from src.face_detector import FaceDetector
from src.preprocessing import crop_face, load_image

REVIEW_CSV = METADATA_DIR / "human_review.csv"
APPLIED_CORRECTIONS_CSV = METADATA_DIR / "applied_label_corrections.csv"
REVIEW_OUTPUT_DIR = REPORTS_DIR / "dataset_review"
CONTACT_SHEET_DIR = REVIEW_OUTPUT_DIR / "contact_sheets"
REVIEW_STATUSES = {
    "Pending",
    "Verified",
    "Incorrect label",
    "Ambiguous",
    "Poor quality",
    *GOVERNANCE_REVIEW_STATUSES,
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SHEET_COLUMNS = 4
SHEET_ROWS = 4
THUMBNAIL_SIZE = 224
TILE_SIZE = (260, 276)


def _image_id(row: dict[str, str]) -> str:
    digest = row.get("sha256", "")
    if not digest:
        digest = hashlib.sha256(row["source"].encode("utf-8")).hexdigest()
    unique_identity = f"{row['source']}\0{digest}"
    return hashlib.sha256(unique_identity.encode("utf-8")).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required audit input is missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _relative_processed_path(value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Processed image path is not a safe relative path: {value!r}")
    resolved = (PROCESSED_DIR / relative).resolve()
    if not resolved.is_relative_to(PROCESSED_DIR.resolve()):
        raise ValueError(f"Processed image path escapes the processed directory: {value!r}")
    return resolved


def _quality_metrics(
    source_path: Path,
    processed_path: Path | None,
    face_count: int,
    detector: FaceDetector,
) -> dict:
    result = {
        "original_width": None,
        "original_height": None,
        "face_width": None,
        "face_height": None,
        "face_area_fraction": None,
        "crop_width": None,
        "crop_height": None,
        "blur_laplacian_variance": None,
        "brightness_mean": None,
        "contrast_stddev": None,
        "quality_flags": [],
    }
    image = load_image(source_path)
    height, width = image.shape[:2]
    result["original_width"] = int(width)
    result["original_height"] = int(height)
    boxes = detector.detect_faces(image)
    result["detected_face_count"] = int(face_count)
    flags = []
    if face_count == 0:
        flags.append("No face detected")
    elif face_count > 1:
        flags.append("Multiple faces detected")
    elif len(boxes) == 1:
        x, y, face_width, face_height = boxes[0]
        crop = crop_face(image, boxes[0])
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        result.update(
            {
                "face_width": int(face_width),
                "face_height": int(face_height),
                "face_area_fraction": round(
                    (face_width * face_height) / max(1, width * height), 6
                ),
                "crop_width": int(crop.shape[1]),
                "crop_height": int(crop.shape[0]),
                "blur_laplacian_variance": round(blur, 3),
                "brightness_mean": round(brightness, 3),
                "contrast_stddev": round(contrast, 3),
            }
        )
        if min(face_width, face_height) < 60 or result["face_area_fraction"] < 0.01:
            flags.append("Heuristic: small face")
        if blur < 30:
            flags.append("Heuristic: potentially blurred (Laplacian variance < 30)")
        if brightness < 30 or brightness > 225:
            flags.append("Heuristic: extreme brightness")
        if contrast < 15:
            flags.append("Heuristic: low contrast")
    else:
        flags.append("Face detection result changed since validation")
    if processed_path is None or not processed_path.is_file():
        flags.append("No processed face crop available")
    else:
        try:
            with Image.open(processed_path) as processed_image:
                processed_image.verify()
        except (OSError, ValueError):
            flags.append("Processed face crop could not be decoded")
    flags.append("Identity correctness requires human review")
    flags.append("Crop boundary completeness requires human review")
    result["quality_flags"] = flags
    return result


def _make_contact_sheets(rows: list[dict[str, str]]) -> list[str]:
    CONTACT_SHEET_DIR.mkdir(parents=True, exist_ok=True)
    sheet_paths = []
    rows_by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["assigned_class"] in CLASS_NAMES:
            rows_by_class[row["assigned_class"]].append(row)

    per_page = SHEET_COLUMNS * SHEET_ROWS
    for class_name in CLASS_NAMES:
        class_rows = sorted(
            rows_by_class[class_name], key=lambda row: row["original_filename"]
        )
        for page_number, start in enumerate(range(0, len(class_rows), per_page), 1):
            page_rows = class_rows[start : start + per_page]
            canvas = Image.new(
                "RGB",
                (SHEET_COLUMNS * TILE_SIZE[0], SHEET_ROWS * TILE_SIZE[1]),
                "white",
            )
            draw = ImageDraw.Draw(canvas)
            for index, row in enumerate(page_rows):
                processed_path = _relative_processed_path(row["processed_path"])
                with Image.open(processed_path) as image:
                    image = image.convert("RGB")
                    image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
                    x = (index % SHEET_COLUMNS) * TILE_SIZE[0]
                    y = (index // SHEET_COLUMNS) * TILE_SIZE[1]
                    image_x = x + (THUMBNAIL_SIZE - image.width) // 2 + 8
                    canvas.paste(image, (image_x, y + 6))
                    label = f"{row['original_filename']} | {row['image_id'][:12]}"
                    draw.text((x + 8, y + THUMBNAIL_SIZE + 12), label, fill="black")
                    draw.text(
                        (x + 8, y + THUMBNAIL_SIZE + 32),
                        f"Review: {row['review_status']}",
                        fill="black",
                    )
            output_path = CONTACT_SHEET_DIR / (
                f"{class_name}_page_{page_number:02d}.jpg"
            )
            canvas.save(output_path, quality=92)
            sheet_paths.append(str(output_path.relative_to(REVIEW_OUTPUT_DIR)))
    return sheet_paths


def _make_integrity_report(
    manifest_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    split_report_path: Path,
) -> dict:
    data_root = RAW_DIR.parent
    manifest_refs = [
        row["organized_filename"]
        for row in manifest_rows
        if row.get("organized_filename")
    ]
    missing_manifest_files = [
        value for value in manifest_refs if not (data_root / value).is_file()
    ]
    missing_processed_files = [
        row.get("processed", "")
        for row in validation_rows
        if row.get("status") == "valid"
        and (
            not row.get("processed")
            or not _relative_processed_path(row["processed"]).is_file()
        )
    ]
    exact_hash_counts = Counter(
        row["sha256"] for row in validation_rows if row.get("sha256")
    )
    exact_duplicate_groups = sum(count > 1 for count in exact_hash_counts.values())

    partition_by_hash: dict[str, set[str]] = defaultdict(set)
    for split_name in ("train", "validation", "test"):
        split_root = SPLITS_DIR / split_name
        if split_root.is_dir():
            for path in split_root.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    partition_by_hash[
                        hashlib.sha256(path.read_bytes()).hexdigest()
                    ].add(split_name)
    for split_name in ("calibration", "test"):
        split_root = SPLITS_DIR / "unknown" / split_name
        if split_root.is_dir():
            for path in split_root.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    partition_by_hash[
                        hashlib.sha256(path.read_bytes()).hexdigest()
                    ].add(f"unknown_{split_name}")

    processed_by_class: dict[str, list[Path]] = {}
    for class_name in (*CLASS_NAMES, "unknown"):
        class_root = PROCESSED_DIR / class_name
        processed_by_class[class_name] = [
            path
            for path in class_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ] if class_root.is_dir() else []
    near_duplicate_groups = 0
    cross_partition_groups = 0
    duplicate_image_count = 0
    all_processed_paths = [
        path for paths in processed_by_class.values() for path in paths
    ]
    groups = _group_similar(all_processed_paths) if all_processed_paths else []
    for group in groups:
        if len(group) < 2:
            continue
        near_duplicate_groups += 1
        duplicate_image_count += len(group)
        partitions = set()
        for path in group:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            partitions.update(partition_by_hash.get(digest, set()))
        if len(partitions) > 1:
            cross_partition_groups += 1

    try:
        split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        split_report = {}
    class_counts = {
        class_name: sum(
            row.get("class") == class_name and row.get("status") == "valid"
            for row in validation_rows
        )
        for class_name in (*CLASS_NAMES, "unknown")
    }
    actual_split_class_counts = {
        class_name: {
            split_name: sum(
                path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                for path in (SPLITS_DIR / split_name / class_name).rglob("*")
            )
            for split_name in ("train", "validation", "test")
        }
        for class_name in CLASS_NAMES
    }
    actual_unknown_counts = {
        split_name: sum(
            path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            for path in (SPLITS_DIR / "unknown" / split_name).rglob("*")
        )
        for split_name in ("calibration", "test")
    }
    invalid_rows = [
        row for row in validation_rows if row.get("status") == "invalid"
    ]
    reported_class_counts = split_report.get("class_counts", {})
    reported_unknown_counts = split_report.get("unknown_counts", {})
    split_counts_match = (
        actual_split_class_counts == reported_class_counts
        and actual_unknown_counts == reported_unknown_counts
    )
    return {
        "manifest_row_count": len(manifest_rows),
        "organized_manifest_file_count": len(manifest_refs),
        "missing_manifest_files": missing_manifest_files,
        "missing_processed_files": missing_processed_files,
        "corrupted_or_undecodable_image_count": len(invalid_rows),
        "invalid_image_sources": [row.get("source", "") for row in invalid_rows],
        "exact_duplicate_groups": exact_duplicate_groups,
        "near_duplicate_groups": near_duplicate_groups,
        "near_duplicate_images": duplicate_image_count,
        "cross_partition_near_duplicate_groups": cross_partition_groups,
        "reported_cross_partition_near_duplicate_groups": split_report.get(
            "cross_partition_near_duplicate_groups"
        ),
        "processed_class_counts": class_counts,
        "split_class_counts": actual_split_class_counts,
        "split_unknown_counts": actual_unknown_counts,
        "reported_split_class_counts": reported_class_counts,
        "reported_split_unknown_counts": reported_unknown_counts,
        "split_counts_match_report": split_counts_match,
        "integrity_passed": not (
            missing_manifest_files
            or missing_processed_files
            or invalid_rows
            or cross_partition_groups
        ) and split_counts_match,
    }


def generate_review_materials(
    detector: FaceDetector | None = None,
) -> dict:
    detector = detector or FaceDetector()
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_rows = _read_csv(METADATA_DIR / "validation_report.csv")
    manifest_rows = _read_csv(METADATA_DIR / "dataset_manifest.csv")
    previous_rows = []
    if REVIEW_CSV.is_file():
        previous_rows = _read_csv(REVIEW_CSV)
    previous_by_id = {row["image_id"]: row for row in previous_rows}
    validation_by_source = {row["source"]: row for row in validation_rows}
    review_rows = []
    quality_rows = []

    for validation in validation_rows:
        source_path = RAW_DIR / validation["source"]
        processed_value = validation.get("processed", "")
        processed_path = (
            _relative_processed_path(processed_value) if processed_value else None
        )
        if not source_path.is_file():
            quality = {
                "quality_flags": ["Original organized image is missing"],
                "original_width": None,
                "original_height": None,
                "face_width": None,
                "face_height": None,
                "face_area_fraction": None,
                "crop_width": None,
                "crop_height": None,
                "blur_laplacian_variance": None,
                "brightness_mean": None,
                "contrast_stddev": None,
                "detected_face_count": validation.get("face_count", ""),
            }
        else:
            try:
                quality = _quality_metrics(
                    source_path,
                    processed_path,
                    int(validation.get("face_count") or 0),
                    detector,
                )
            except (OSError, ValueError, cv2.error) as exc:
                quality = {
                    "quality_flags": [f"Quality analysis failed: {exc}"],
                    "original_width": None,
                    "original_height": None,
                    "face_width": None,
                    "face_height": None,
                    "face_area_fraction": None,
                    "crop_width": None,
                    "crop_height": None,
                    "blur_laplacian_variance": None,
                    "brightness_mean": None,
                    "contrast_stddev": None,
                    "detected_face_count": validation.get("face_count", ""),
                }
        image_id = _image_id(validation)
        previous = previous_by_id.get(image_id, {})
        quality_rows.append(
            {
                "image_id": image_id,
                "source": validation["source"],
                "assigned_class": validation["class"],
                "validation_status": validation["status"],
                **quality,
            }
        )

        if validation["class"] not in CLASS_NAMES or not processed_value:
            continue
        review_status = previous.get("review_status", "Pending")
        if review_status not in REVIEW_STATUSES:
            raise ValueError(
                f"Invalid human review status {review_status!r} for {image_id}."
            )
        review_rows.append(
            {
                "image_id": image_id,
                "original_filename": Path(validation["source"]).name,
                "source": validation["source"],
                "assigned_class": validation["class"],
                "assigned_player": PLAYER_NAMES[validation["class"]],
                "face_detection_status": validation["status"],
                "face_count": validation["face_count"],
                "processed_path": processed_value,
                "crop_width": quality.get("crop_width"),
                "crop_height": quality.get("crop_height"),
                "review_status": review_status,
                "corrected_player": previous.get("corrected_player", ""),
                "reviewer": previous.get("reviewer", ""),
                "reviewed_at": previous.get("reviewed_at", ""),
                "reviewer_notes": previous.get("reviewer_notes", ""),
            }
        )

    review_columns = [
        "image_id",
        "original_filename",
        "source",
        "assigned_class",
        "assigned_player",
        "face_detection_status",
        "face_count",
        "processed_path",
        "crop_width",
        "crop_height",
        "review_status",
        "corrected_player",
        "reviewer",
        "reviewed_at",
        "reviewer_notes",
    ]
    with REVIEW_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=review_columns)
        writer.writeheader()
        writer.writerows(review_rows)

    quality_columns = [
        "image_id",
        "source",
        "assigned_class",
        "validation_status",
        "detected_face_count",
        "original_width",
        "original_height",
        "face_width",
        "face_height",
        "face_area_fraction",
        "crop_width",
        "crop_height",
        "blur_laplacian_variance",
        "brightness_mean",
        "contrast_stddev",
        "quality_flags",
    ]
    with (REVIEW_OUTPUT_DIR / "face_quality_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=quality_columns)
        writer.writeheader()
        for row in quality_rows:
            writer.writerow(
                {
                    **row,
                    "quality_flags": "; ".join(row["quality_flags"]),
                }
            )

    sheet_paths = _make_contact_sheets(review_rows)
    integrity = _make_integrity_report(
        manifest_rows,
        validation_rows,
        METADATA_DIR / "split_report.json",
    )
    (REVIEW_OUTPUT_DIR / "dataset_integrity_report.json").write_text(
        json.dumps(integrity, indent=2) + "\n", encoding="utf-8"
    )
    index = {
        "human_review_status": "pending",
        "review_image_count": len(review_rows),
        "review_status_counts": dict(
            Counter(row["review_status"] for row in review_rows)
        ),
        "contact_sheets": sheet_paths,
        "contact_sheet_note": (
            "Contact sheets are for human review; no identity labels have been "
            "human-verified by this workflow."
        ),
        "quality_method": (
            "Blur is Laplacian variance on the detected grayscale face crop; "
            "brightness is grayscale mean on 0-255; contrast is grayscale standard "
            "deviation; face area is detected-box area divided by original image area. "
            "Flags are triage heuristics, not ground-truth quality judgments."
        ),
        "review_status_options": sorted(REVIEW_STATUSES),
        "governance_status_options": list(GOVERNANCE_REVIEW_STATUSES),
        "legacy_to_governance_status_map": LEGACY_TO_GOVERNANCE_STATUS,
        "integrity_report": integrity,
    }
    (REVIEW_OUTPUT_DIR / "review_index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    return index


def apply_review_corrections() -> dict:
    rows = _read_csv(REVIEW_CSV)
    name_to_class = {
        display_name.casefold(): class_name
        for class_name, display_name in PLAYER_NAMES.items()
    }
    name_to_class.update(
        {class_name.casefold(): class_name for class_name in CLASS_NAMES}
    )
    corrections = []
    for row in rows:
        if row.get("review_status") != "Incorrect label":
            continue
        corrected_value = row.get("corrected_player", "").strip()
        corrected_class = name_to_class.get(corrected_value.casefold())
        if corrected_class is None:
            raise ValueError(
                f"Correction for {row.get('image_id')} must name one of "
                f"{', '.join(PLAYER_NAMES.values())}."
            )
        if corrected_class == row.get("assigned_class"):
            raise ValueError(
                f"Correction for {row.get('image_id')} does not change the label."
            )
        reviewer = row.get("reviewer", "").strip()
        reviewed_at = row.get("reviewed_at", "").strip()
        if not reviewer or not reviewed_at:
            raise ValueError(
                f"Correction for {row.get('image_id')} requires reviewer and reviewed_at."
            )
        try:
            datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"Correction for {row.get('image_id')} has an invalid reviewed_at timestamp."
            ) from exc
        processed_path = row.get("processed_path", "")
        if not processed_path or not _relative_processed_path(processed_path).is_file():
            raise ValueError(
                f"Correction for {row.get('image_id')} has no existing processed crop."
            )
        corrections.append(
            {
                "image_id": row["image_id"],
                "processed_path": Path(processed_path).as_posix(),
                "original_class": row["assigned_class"],
                "corrected_class": corrected_class,
                "reviewer": reviewer,
                "reviewed_at": reviewed_at,
                "reviewer_notes": row.get("reviewer_notes", ""),
            }
        )
    columns = [
        "image_id",
        "processed_path",
        "original_class",
        "corrected_class",
        "reviewer",
        "reviewed_at",
        "reviewer_notes",
    ]
    with APPLIED_CORRECTIONS_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(corrections)
    result = {
        "applied_correction_count": len(corrections),
        "correction_file": str(APPLIED_CORRECTIONS_CSV),
        "source_images_modified": False,
        "original_manifest_modified": False,
        "next_step": "Run python -m src.dataset_loader to rebuild split copies.",
    }
    (METADATA_DIR / "label_correction_report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply-corrections",
        action="store_true",
        help="Validate reviewed label corrections and write a separate override file.",
    )
    args = parser.parse_args()
    result = apply_review_corrections() if args.apply_corrections else generate_review_materials()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
