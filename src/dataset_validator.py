import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

from src.config import (
    CLASS_NAMES,
    METADATA_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    UNKNOWN_CLASS,
)
from src.face_detector import FaceDetector
from src.preprocessing import crop_face, load_image, preprocess_face

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}


def validate_dataset(detector: FaceDetector | None = None) -> list[dict]:
    detector = detector or FaceDetector()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    seen_hashes: set[str] = set()
    previous_records = {}
    previous_report_path = METADATA_DIR / "validation_report.csv"
    if previous_report_path.is_file():
        with previous_report_path.open("r", newline="", encoding="utf-8") as file:
            previous_records = {
                row["source"]: row for row in csv.DictReader(file)
            }

    for label in (*CLASS_NAMES, UNKNOWN_CLASS):
        source_dir = RAW_DIR / label
        output_dir = PROCESSED_DIR / label
        output_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(source_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            record = {
                "source": str(path.relative_to(RAW_DIR)),
                "class": label,
                "status": "invalid",
                "face_count": 0,
                "sha256": "",
                "processed": "",
            }
            try:
                raw_bytes = path.read_bytes()
                digest = hashlib.sha256(raw_bytes).hexdigest()
                record["sha256"] = digest
                image = load_image(raw_bytes)
                faces = detector.detect_faces(image)
                record["face_count"] = len(faces)
                if digest in seen_hashes:
                    record["status"] = "duplicate"
                elif not faces:
                    record["status"] = "no_face"
                elif len(faces) > 1:
                    record["status"] = "multiple_faces"
                else:
                    face_crop = crop_face(image, faces[0])
                    gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    sharpness = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())
                    record["sharpness"] = round(sharpness, 3)
                    if min(face_crop.shape[:2]) < 30 or sharpness < 5.0:
                        record["status"] = "low_quality"
                        record["error"] = (
                            "Face crop is too small or blurred "
                            f"(Laplacian variance: {sharpness:.3f})."
                        )
                        seen_hashes.add(digest)
                        records.append(record)
                        continue
                    processed = preprocess_face(face_crop)
                    destination_dir = output_dir
                    if label == UNKNOWN_CLASS:
                        destination_dir = output_dir / path.parent.relative_to(source_dir)
                        destination_dir.mkdir(parents=True, exist_ok=True)
                    previous = previous_records.get(record["source"], {})
                    previous_output = previous.get("processed")
                    if previous.get("sha256") == digest and previous_output:
                        output_path = PROCESSED_DIR / previous_output
                        if not output_path.is_file():
                            output_path = destination_dir / f"{path.stem}_{digest[:8]}.jpg"
                    else:
                        output_path = destination_dir / f"{path.stem}_{digest[:8]}.jpg"
                    if not output_path.exists() and not cv2.imwrite(
                        str(output_path), cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)
                    ):
                        raise OSError(f"Could not save processed image: {output_path}")
                    record["processed"] = str(output_path.relative_to(PROCESSED_DIR))
                    record["status"] = "valid"
                seen_hashes.add(digest)
            except (OSError, ValueError, cv2.error) as exc:
                record["error"] = str(exc)
            records.append(record)

    output_csv = METADATA_DIR / "validation_report.csv"
    columns = [
        "source",
        "class",
        "status",
        "face_count",
        "sha256",
        "processed",
        "sharpness",
        "error",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    raw_counts = {
        label: sum(1 for row in records if row["class"] == label)
        for label in (*CLASS_NAMES, UNKNOWN_CLASS)
    }
    processed_counts = {
        label: sum(1 for row in records if row["class"] == label and row["status"] == "valid")
        for label in (*CLASS_NAMES, UNKNOWN_CLASS)
    }
    summary = {
        "raw_images_per_class": raw_counts,
        "processed_images_per_class": processed_counts,
        "valid_images": sum(row["status"] == "valid" for row in records),
        "invalid_images": sum(row["status"] == "invalid" for row in records),
        "no_face_images": sum(row["status"] == "no_face" for row in records),
        "multiple_face_images": sum(row["status"] == "multiple_faces" for row in records),
        "low_quality_images": sum(row["status"] == "low_quality" for row in records),
        "duplicate_images": sum(row["status"] == "duplicate" for row in records),
    }
    (METADATA_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    manifest_path = METADATA_DIR / "dataset_manifest.csv"
    if manifest_path.is_file():
        validation_by_source = {
            row["source"]: row["status"]
            for row in records
        }
        with manifest_path.open("r", newline="", encoding="utf-8") as file:
            manifest_rows = list(csv.DictReader(file))
            fieldnames = list(manifest_rows[0]) if manifest_rows else []
        if manifest_rows and "organized_filename" in fieldnames:
            for row in manifest_rows:
                organized_filename = row["organized_filename"]
                if not organized_filename:
                    continue
                raw_relative = Path(organized_filename).relative_to("raw")
                row["validation_status"] = validation_by_source.get(
                    str(raw_relative), row["validation_status"]
                )
            with manifest_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(manifest_rows)
    print("Image validation summary:", dict(Counter(row["status"] for row in records)))
    return records


if __name__ == "__main__":
    validate_dataset()
