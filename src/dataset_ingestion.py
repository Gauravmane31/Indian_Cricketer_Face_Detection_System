"""Scalable dataset ingestion, integrity, deduplication, and quality audit pipeline.

Scans all registered local image folders read-only (never modifies source downloads
or overwrites preserved v1 splits/models). Records provenance, license status,
integrity errors, exact SHA-256 duplicates (including cross-identity collisions),
resolution distributions, and optional Haar face-detection quality metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import DATA_DIR, METADATA_DIR
from src.player_registry import (
    KAGGLE_PLAYER_ROOT,
    build_registry,
    load_registry,
)

Image.MAX_IMAGE_PIXELS = 25_000_000

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}
ALL_IMAGE_SUFFIXES = SUPPORTED_SUFFIXES | {".gif", ".webp", ".tif", ".tiff"}
MANIFEST_PATH = METADATA_DIR / "large_scale_manifest.csv"
QUALITY_SUMMARY_PATH = METADATA_DIR / "large_scale_quality_summary.json"
REVIEW_OVERRIDES_PATH = METADATA_DIR / "dataset_review_decisions.json"


def _inspect_single_image(args: tuple[Path, Path, dict]) -> dict:
    path, root, player = args
    rel_path = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()
    record = {
        "player_id": player["player_id"],
        "display_name": player["display_name"],
        "gender_category": player["gender_category"],
        "source_folder": player["source_folder"],
        "relative_path": rel_path,
        "extension": suffix,
        "source_dataset": player["source_dataset"],
        "license_status": player["license_status"],
        "attribution_note": "Kaggle uploader aviratgupta (CC0 declared; third-party photo rights unverified)",
        "retrieval_date": "2026-12-10",
        "file_size_bytes": 0,
        "sha256": "",
        "width": 0,
        "height": 0,
        "image_mode": "",
        "integrity_status": "valid",
        "error": "",
        "review_status": "Pending",
    }
    try:
        raw = path.read_bytes()
        record["file_size_bytes"] = len(raw)
        record["sha256"] = hashlib.sha256(raw).hexdigest()
        if suffix not in SUPPORTED_SUFFIXES:
            record["integrity_status"] = "unsupported_format"
            record["error"] = f"Extension {suffix} excluded from supported training formats."
            return record
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            record["width"], record["height"] = img.size
            record["image_mode"] = img.mode
            if img.width < 32 or img.height < 32:
                record["integrity_status"] = "low_resolution"
                record["error"] = f"Image too small ({img.width}x{img.height})."
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        record["integrity_status"] = "corrupt"
        record["error"] = type(exc).__name__
    return record


def run_large_scale_audit(
    kaggle_root: Path = KAGGLE_PLAYER_ROOT,
    max_workers: int = 8,
    face_sample_per_gender: int = 0,
) -> dict:
    """Audit all registered local images read-only and rebuild registry stats."""
    started = time.monotonic()
    registry = load_registry()
    players_by_folder = {
        p["source_folder"]: p for p in registry["players"] if p.get("source_folder")
    }

    tasks: list[tuple[Path, Path, dict]] = []
    for folder_name, player in sorted(players_by_folder.items()):
        folder = kaggle_root / folder_name
        if not folder.is_dir():
            continue
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in ALL_IMAGE_SUFFIXES:
                tasks.append((file_path, kaggle_root, player))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_inspect_single_image, tasks))

    # Exact SHA-256 deduplication across entire dataset (including cross-identity collisions!)
    hash_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if rec["sha256"]:
            hash_to_indices[rec["sha256"]].append(idx)

    exact_duplicate_groups = 0
    cross_identity_duplicate_groups = 0
    exact_duplicate_extra_files = 0
    seen_hashes: set[str] = set()
    cross_identity_examples: list[dict] = []

    for digest, indices in hash_to_indices.items():
        if len(indices) > 1:
            exact_duplicate_groups += 1
            exact_duplicate_extra_files += len(indices) - 1
            pids = sorted({records[i]["player_id"] for i in indices})
            if len(pids) > 1:
                cross_identity_duplicate_groups += 1
                if len(cross_identity_examples) < 25:
                    cross_identity_examples.append(
                        {
                            "sha256_prefix": digest[:12],
                            "player_ids": pids,
                            "files": [records[i]["relative_path"] for i in indices],
                        }
                    )

    for rec in records:
        digest = rec["sha256"]
        if digest and digest in seen_hashes:
            rec["is_exact_duplicate"] = "true"
            if rec["integrity_status"] == "valid":
                rec["integrity_status"] = "duplicate"
        else:
            rec["is_exact_duplicate"] = "false"
            if digest:
                seen_hashes.add(digest)

    # Optional stratified real face-detection sample (never mutates images).
    face_audit: dict | None = None
    if face_sample_per_gender > 0:
        import cv2
        from src.face_detector import FaceDetector
        from src.preprocessing import load_image

        detector = FaceDetector()
        face_audit = {}
        for gender in ("men", "women"):
            candidates = [
                rec for rec in records
                if rec["gender_category"] == gender and rec["integrity_status"] == "valid"
            ]
            # Deterministic evenly-spaced sampling across sorted records.
            step = max(1, len(candidates) // face_sample_per_gender)
            sample = candidates[::step][:face_sample_per_gender]
            counts: Counter[str] = Counter()
            blur_vals: list[float] = []
            for rec in sample:
                try:
                    img = load_image(kaggle_root / rec["relative_path"])
                    boxes = detector.detect_faces(img)
                    if not boxes:
                        counts["no_face"] += 1
                    elif len(boxes) > 1:
                        counts["multiple_faces"] += 1
                    else:
                        counts["single_face"] += 1
                        x, y, w, h = boxes[0]
                        crop = cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
                        blur_vals.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))
                except (OSError, ValueError, cv2.error):
                    counts["decode_error"] += 1
            face_audit[gender] = {
                "sampled": len(sample),
                "outcome_counts": dict(counts),
                "single_face_rate": round(counts["single_face"] / max(1, len(sample)), 4),
                "mean_laplacian_blur": round(sum(blur_vals) / len(blur_vals), 2) if blur_vals else None,
            }

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    columns = [
        "player_id",
        "display_name",
        "gender_category",
        "source_folder",
        "relative_path",
        "extension",
        "file_size_bytes",
        "sha256",
        "width",
        "height",
        "image_mode",
        "integrity_status",
        "is_exact_duplicate",
        "source_dataset",
        "license_status",
        "retrieval_date",
        "attribution_note",
        "review_status",
        "error",
    ]
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    per_folder: dict[str, dict] = {}
    by_gender: dict[str, dict] = {}
    for gender in ("men", "women"):
        g_recs = [r for r in records if r["gender_category"] == gender]
        status_counts = Counter(r["integrity_status"] for r in g_recs)
        widths = [r["width"] for r in g_recs if r["width"] > 0]
        heights = [r["height"] for r in g_recs if r["height"] > 0]
        by_gender[gender] = {
            "total_images": len(g_recs),
            "unique_valid_images": status_counts["valid"],
            "integrity_counts": dict(status_counts),
            "extension_counts": dict(Counter(r["extension"] for r in g_recs)),
            "width_stats": {
                "min": min(widths) if widths else None,
                "max": max(widths) if widths else None,
                "mean": round(sum(widths) / len(widths), 1) if widths else None,
            },
            "height_stats": {
                "min": min(heights) if heights else None,
                "max": max(heights) if heights else None,
                "mean": round(sum(heights) / len(heights), 1) if heights else None,
            },
        }

    for folder_name in sorted(players_by_folder):
        f_recs = [r for r in records if r["source_folder"] == folder_name]
        s_counts = Counter(r["integrity_status"] for r in f_recs)
        per_folder[folder_name] = {
            "player_id": players_by_folder[folder_name]["player_id"],
            "gender_category": players_by_folder[folder_name]["gender_category"],
            "total_images": len(f_recs),
            "unique_images": len({r["sha256"] for r in f_recs if r["sha256"]}),
            "valid_images": s_counts["valid"],
            "corrupt_images": s_counts["corrupt"],
            "duplicate_images": s_counts["duplicate"],
            "unsupported_format_images": s_counts["unsupported_format"],
            "low_resolution_images": s_counts["low_resolution"],
        }

    summary = {
        "audit_seconds": round(time.monotonic() - started, 2),
        "total_folders_scanned": len(players_by_folder),
        "total_images_scanned": len(records),
        "overall_integrity_counts": dict(Counter(r["integrity_status"] for r in records)),
        "extension_counts": dict(Counter(r["extension"] for r in records)),
        "exact_duplicate_groups": exact_duplicate_groups,
        "exact_duplicate_extra_files": exact_duplicate_extra_files,
        "cross_identity_duplicate_groups": cross_identity_duplicate_groups,
        "cross_identity_duplicate_examples": cross_identity_examples,
        "by_gender": by_gender,
        "stratified_face_detection_sample": face_audit,
        "manifest_path": str(MANIFEST_PATH.relative_to(DATA_DIR.parent)),
        "license_notice": (
            "All 7,687 local files originate from Kaggle dataset aviratgupta/indian-cricketers-dataset "
            "(uploader declared CC0: Public Domain). Third-party photograph copyright/consent is NOT independently verified."
        ),
        "per_folder": per_folder,
    }
    QUALITY_SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Refresh player registry unique counts from actual scanned hashes.
    build_registry()
    return summary


def load_review_decisions() -> dict[str, dict]:
    if not REVIEW_OVERRIDES_PATH.is_file():
        return {}
    return json.loads(REVIEW_OVERRIDES_PATH.read_text(encoding="utf-8"))


def save_review_decision(
    item_id: str,
    player_id: str,
    decision: str,
    reviewer: str,
    notes: str = "",
    *,
    overrides_path: Path | None = None,
    audit_log_path: Path | None = None,
) -> dict:
    """Persist an auditable human-review decision without mutating source images."""
    allowed = {"Pending", "Approved", "Rejected", "Uncertain", "Duplicate", "Invalid"}
    if decision not in allowed:
        raise ValueError(f"Invalid review decision: {decision}")
    if not reviewer.strip():
        raise ValueError("Reviewer identifier is required.")
    from datetime import datetime, timezone
    from src.duplicate_review import append_audit_event

    target = overrides_path or REVIEW_OVERRIDES_PATH
    decisions = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    clean_id = item_id.strip()
    prev_status = decisions.get(clean_id, {}).get("decision", "Pending")
    entry = {
        "item_id": clean_id,
        "player_id": player_id.strip(),
        "decision": decision,
        "reviewer": reviewer.strip()[:80],
        "notes": notes.strip()[:400],
        "previous_status": prev_status,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    decisions[clean_id] = entry
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")

    append_audit_event(
        {
            "event_type": "image_review",
            "item_id": clean_id,
            "player_id": entry["player_id"],
            "previous_status": prev_status,
            "new_status": decision,
            "reviewer": entry["reviewer"],
            "notes": entry["notes"],
        },
        log_path=audit_log_path,
    )
    return entry


def save_batch_review_decisions(
    items: list[dict],
    decision: str,
    reviewer: str,
    notes: str = "",
    *,
    overrides_path: Path | None = None,
    audit_log_path: Path | None = None,
) -> list[dict]:
    """Batch-review multiple images ONLY if all belong to the exact same player_id."""
    if not items:
        raise ValueError("At least one item is required for batch review.")
    player_ids = {str(item.get("player_id", "")).strip() for item in items}
    if "" in player_ids or len(player_ids) != 1:
        raise ValueError(
            "Batch review is only permitted when all selected images belong to the same player_id."
        )
    results = []
    for item in items:
        results.append(
            save_review_decision(
                item_id=str(item["item_id"]),
                player_id=str(item["player_id"]),
                decision=decision,
                reviewer=reviewer,
                notes=notes,
                overrides_path=overrides_path,
                audit_log_path=audit_log_path,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--face-sample-per-gender",
        type=int,
        default=120,
        help="Deterministic stratified sample size per gender for Haar face detection audit.",
    )
    args = parser.parse_args()
    summary = run_large_scale_audit(
        max_workers=args.workers,
        face_sample_per_gender=args.face_sample_per_gender,
    )
    trimmed = {k: v for k, v in summary.items() if k != "per_folder"}
    print(json.dumps(trimmed, indent=2))


if __name__ == "__main__":
    main()
