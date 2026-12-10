"""Download and organize the explicitly licensed Kaggle cricketers dataset."""

import csv
import filecmp
import json
import re
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import kagglehub

from src.config import CLASS_NAMES, DATA_DIR, METADATA_DIR, RAW_DIR, UNKNOWN_CLASS

DATASET_HANDLE = "aviratgupta/indian-cricketers-dataset"
DATASET_URL = "https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset"
LICENSE_DECLARATION = "CC0: Public Domain"
DOWNLOAD_DIR = DATA_DIR / "downloads" / "indian-cricketers-dataset"
UNKNOWN_IDENTITIES = (
    "KL Rahul",
    "Rishabh Pant",
    "Suryakumar Yadav",
    "Shikhar Dhawan",
    "Ravindra Jadeja",
    "Suresh Raina",
    "Gautam Gambhir",
    "Dinesh Karthik",
    "Ajinkya Rahane",
    "Ishan Kishan",
)
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}
IMAGE_SUFFIXES = SUPPORTED_IMAGE_SUFFIXES | {".gif", ".webp", ".tif", ".tiff"}


def _normalize_identity(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _get_dataset_metadata() -> dict:
    request = urllib.request.Request(
        f"https://www.kaggle.com/api/v1/datasets/view/{DATASET_HANDLE}",
        headers={"User-Agent": "cricket-face-identification/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        metadata = json.load(response)
    declared_license = metadata.get("licenseNameNullable")
    if declared_license != LICENSE_DECLARATION:
        raise ValueError(
            f"Expected Kaggle license {LICENSE_DECLARATION!r}, got {declared_license!r}."
        )
    return metadata


def _find_player_root(dataset_path: Path) -> Path:
    expected = {_normalize_identity(name) for name in (*CLASS_NAMES, *UNKNOWN_IDENTITIES)}
    for candidate in dataset_path.rglob("*"):
        if candidate.is_dir() and _normalize_identity(candidate.name) == "indiancricketer":
            return candidate
    for candidate in dataset_path.iterdir():
        if candidate.is_dir() and any(
            _normalize_identity(child.name) in expected
            for child in candidate.iterdir()
            if child.is_dir()
        ):
            return candidate
    raise FileNotFoundError(f"Could not locate the player identity folders in {dataset_path}")


def _identity_assignments() -> dict[str, str]:
    assignments = {
        _normalize_identity(name.replace("_", " ")): name for name in CLASS_NAMES
    }
    assignments.update(
        {_normalize_identity(name): UNKNOWN_CLASS for name in UNKNOWN_IDENTITIES}
    )
    return assignments


def download_and_organize() -> dict:
    metadata = _get_dataset_metadata()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    for class_name in (*CLASS_NAMES, UNKNOWN_CLASS):
        (RAW_DIR / class_name).mkdir(parents=True, exist_ok=True)

    extracted_path = Path(
        kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(DOWNLOAD_DIR))
    )
    # kagglehub keeps the downloaded archive and its extracted dataset in this directory.
    dataset_root = extracted_path if extracted_path.is_dir() else DOWNLOAD_DIR
    player_root = _find_player_root(dataset_root)
    actual_identity_folders = {
        _normalize_identity(path.name): path.name
        for path in player_root.iterdir()
        if path.is_dir()
    }
    assignment_by_identity = _identity_assignments()
    missing_unknown = [
        name
        for name in UNKNOWN_IDENTITIES
        if _normalize_identity(name) not in actual_identity_folders
    ]
    if missing_unknown:
        raise ValueError(f"Unknown calibration identities missing from Kaggle dataset: {missing_unknown}")

    # The five target classes are selected by their exact labeled directory names.
    for class_name in CLASS_NAMES:
        identity = class_name.replace("_", " ")
        if _normalize_identity(identity) not in actual_identity_folders:
            raise ValueError(f"Required player folder not found: {identity}")
    manifest_path = METADATA_DIR / "dataset_manifest.csv"
    records: list[dict] = []
    image_counts = Counter()
    ignored_counts = Counter()

    files = sorted(
        path for path in player_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for source in files:
        relative = source.relative_to(dataset_root)
        identity_folder = source.parent.name
        normalized_identity = _normalize_identity(identity_folder)
        assignment = assignment_by_identity.get(normalized_identity)
        suffix = source.suffix.lower()
        if assignment is None:
            status = "not_selected_other_identity"
            assigned_class = ""
            ignored_counts[identity_folder] += 1
            organized_filename = ""
        elif suffix not in SUPPORTED_IMAGE_SUFFIXES:
            status = "unsupported_image_format"
            assigned_class = assignment
            organized_filename = ""
        else:
            status = "copied_pending_validation"
            assigned_class = assignment
            if assignment == UNKNOWN_CLASS:
                destination_dir = RAW_DIR / UNKNOWN_CLASS / identity_folder
            else:
                destination_dir = RAW_DIR / assignment
            destination_dir.mkdir(parents=True, exist_ok=True)
            organized_name = source.name
            if suffix == ".jfif":
                organized_name = f"{source.stem}.jpg"
            destination = destination_dir / organized_name
            if destination.exists():
                if not filecmp.cmp(source, destination, shallow=False):
                    raise FileExistsError(
                        f"Organized image exists but differs from the Kaggle source: {destination}"
                    )
            else:
                shutil.copy2(source, destination)
            organized_filename = str(destination.relative_to(DATA_DIR))
            image_counts[(assignment, identity_folder)] += 1

        records.append(
            {
                "source_url": DATASET_URL,
                "declared_license": LICENSE_DECLARATION,
                "original_filename": str(relative),
                "source_identity_folder": identity_folder,
                "assigned_class": assigned_class,
                "organized_filename": organized_filename,
                "validation_status": status,
            }
        )

    columns = [
        "source_url",
        "declared_license",
        "original_filename",
        "source_identity_folder",
        "assigned_class",
        "organized_filename",
        "validation_status",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    identity_counts = {}
    for folder in actual_identity_folders.values():
        assigned_class = assignment_by_identity.get(_normalize_identity(folder))
        if assigned_class is None:
            continue
        identity_counts[folder] = {
            "assigned_class": assigned_class,
            "files_copied": sum(
                count for (label, identity), count in image_counts.items()
                if identity == folder
            ),
        }
    report = {
        "dataset_url": DATASET_URL,
        "declared_license": LICENSE_DECLARATION,
        "license_notice": (
            "This is the uploader's Kaggle license declaration; it does not independently "
            "verify rights to third-party photographs."
        ),
        "dataset_title": metadata.get("titleNullable"),
        "dataset_size_bytes": metadata.get("totalBytesNullable"),
        "original_dataset_preserved_at": str(DOWNLOAD_DIR),
        "image_count_by_extension": dict(
            Counter(path.suffix.lower() for path in files)
        ),
        "identity_folder_count": len(actual_identity_folders),
        "identity_folder_image_counts": {
            identity: sum(
                path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                for path in folder.rglob("*")
            )
            for identity, folder in sorted(
                ((path.name, path) for path in player_root.iterdir() if path.is_dir()),
                key=lambda item: item[0].casefold(),
            )
        },
        "image_file_count": len(files),
        "organized_image_counts": {
            class_name: sum(
                count for (label, _), count in image_counts.items()
                if label == class_name
            )
            for class_name in (*CLASS_NAMES, UNKNOWN_CLASS)
        },
        "ignored_image_count": sum(ignored_counts.values()),
        "unsupported_selected_image_count": sum(
            row["validation_status"] == "unsupported_image_format" for row in records
        ),
        "selected_identities": identity_counts,
        "manifest_path": str(manifest_path),
        "unknown_identity_policy": (
            "Only images in ten explicitly selected non-target player folders are placed in "
            "unknown; none of the five target identities is used as unknown."
        ),
    }
    (METADATA_DIR / "dataset_sources.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    download_and_organize()
