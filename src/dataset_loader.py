import hashlib
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.config import (
    CLASS_NAMES,
    PROCESSED_DIR,
    RANDOM_SEED,
    SPLITS_DIR,
    UNKNOWN_CLASS,
)


def class_mapping() -> dict[str, int]:
    return {name: index for index, name in enumerate(CLASS_NAMES)}


def _perceptual_hash(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read processed image: {path}")
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    low_frequency = cv2.dct(np.float32(resized))[:8, :8]
    median = np.median(low_frequency[1:, 1:])
    bits = low_frequency > median
    result = 0
    for bit in bits.flat:
        result = (result << 1) | int(bit)
    return result


import re


def _source_group_key(path: Path) -> str:
    """Normalize filename stems so crops/augmentations of the same source group together."""
    stem = path.stem.casefold()
    # Strip trailing validation hash suffix (_<8hex>) and common aug/crop markers.
    stem = re.sub(r"_[0-9a-f]{8,}$", "", stem)
    stem = re.sub(r"_(crop|aug|flip|rot|blur|norm|face)\d*$", "", stem)
    return f"{path.parent.name.casefold()}::{stem}"


def assert_no_partition_leakage(
    partition_by_path: dict[Path, str],
    cross_partition_near_duplicates: list[list[Path]],
    unknown_identities_by_split: dict[str, set[str]],
) -> dict:
    """Verify exact SHA-256, near-duplicate, source-group, and unknown-identity isolation."""
    hashes_by_partition: dict[str, set[str]] = defaultdict(set)
    groups_by_partition: dict[str, set[str]] = defaultdict(set)
    for path, partition in partition_by_path.items():
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes_by_partition[digest].add(partition)
        groups_by_partition[_source_group_key(path)].add(partition)

    exact_cross_partition = [
        digest for digest, parts in hashes_by_partition.items() if len(parts) > 1
    ]
    source_group_cross_partition = [
        key for key, parts in groups_by_partition.items() if len(parts) > 1
    ]
    unknown_overlap = sorted(
        unknown_identities_by_split.get("calibration", set())
        & unknown_identities_by_split.get("test", set())
    )
    if exact_cross_partition:
        raise ValueError(
            f"Exact duplicate images cross partitions: {len(exact_cross_partition)} hash(es)."
        )
    if cross_partition_near_duplicates:
        raise ValueError(
            "Near-duplicate images cross train/validation/test or unknown partitions: "
            f"{len(cross_partition_near_duplicates)} group(s)."
        )
    if unknown_overlap:
        raise ValueError(
            f"Unknown identities overlap calibration and test: {unknown_overlap}"
        )
    if source_group_cross_partition:
        raise ValueError(
            "Source image groups cross partitions: "
            f"{len(source_group_cross_partition)} group(s)."
        )
    return {
        "exact_cross_partition_duplicates": len(exact_cross_partition),
        "cross_partition_near_duplicate_groups": len(cross_partition_near_duplicates),
        "source_group_cross_partition_overlaps": len(source_group_cross_partition),
        "unknown_identity_overlap": unknown_overlap,
    }


def _group_similar(paths: list[Path], max_distance: int = 4) -> list[list[Path]]:
    hashes = [_perceptual_hash(path) for path in paths]
    parents = list(range(len(paths)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left in range(len(paths)):
        for right in range(left + 1, len(paths)):
            if (hashes[left] ^ hashes[right]).bit_count() <= max_distance:
                parents[find(right)] = find(left)
    groups: dict[int, list[Path]] = defaultdict(list)
    for index, path in enumerate(paths):
        groups[find(index)].append(path)
    return list(groups.values())


def _split_class(paths: list[Path], seed: int) -> dict[str, list[Path]]:
    groups = _group_similar(paths)
    random.Random(seed).shuffle(groups)
    result = {"train": [], "validation": [], "test": []}
    ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}
    totals = {name: 0 for name in result}
    target_counts = {name: len(paths) * ratio for name, ratio in ratios.items()}

    if len(groups) >= 3:
        for split, group in zip(result, groups[:3]):
            result[split].extend(group)
            totals[split] += len(group)
        groups = groups[3:]

    for group in sorted(groups, key=len, reverse=True):
        split = max(
            result,
            key=lambda name: target_counts[name] - totals[name],
        )
        result[split].extend(group)
        totals[split] += len(group)
    return result


def _assign_known_groups(paths_by_class: dict[str, list[Path]], seed: int) -> dict:
    all_paths = [
        path
        for class_name in CLASS_NAMES
        for path in paths_by_class[class_name]
    ]
    path_labels = {
        path: class_name
        for class_name in CLASS_NAMES
        for path in paths_by_class[class_name]
    }
    groups = _group_similar(all_paths) if all_paths else []
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)

    splits = {name: {class_name: [] for class_name in CLASS_NAMES}
              for name in ("train", "validation", "test")}
    assigned_counts = {
        name: {class_name: 0 for class_name in CLASS_NAMES} for name in splits
    }
    ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}
    targets = {
        class_name: len(paths_by_class[class_name]) * ratios["train"]
        for class_name in CLASS_NAMES
    }
    for group in groups:
        group_counts = defaultdict(int)
        for path in group:
            group_counts[path_labels[path]] += 1
        def score(split_name: str) -> float:
            return sum(
                (
                    (
                        assigned_counts[split_name][class_name]
                        + group_counts[class_name]
                        - len(paths_by_class[class_name]) * ratios[split_name]
                    )
                    ** 2
                    - (
                        assigned_counts[split_name][class_name]
                        - len(paths_by_class[class_name]) * ratios[split_name]
                    )
                    ** 2
                )
                / max(
                    1.0,
                    (len(paths_by_class[class_name]) * ratios[split_name]) ** 2,
                )
                for class_name in CLASS_NAMES
            )

        chosen = min(splits, key=score)
        for path in group:
            splits[chosen][path_labels[path]].append(path)
            assigned_counts[chosen][path_labels[path]] += 1
    return splits


def _split_unknown_by_identity(paths: list[Path], seed: int) -> dict[str, list[Path]]:
    if not paths:
        return {"calibration": [], "test": []}
    identities: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        identities[path.parent.name].append(path)

    names = list(identities)
    random.Random(seed).shuffle(names)
    if len(names) == 1:
        return {"calibration": identities[names[0]], "test": []}

    # Keep every selected unknown identity wholly inside calibration or test.
    assignments = {"calibration": [], "test": []}
    totals = {"calibration": 0, "test": 0}
    for index, identity in enumerate(names):
        split = "calibration" if index % 2 == 0 else "test"
        assignments[split].extend(identities[identity])
        totals[split] += len(identities[identity])

    # If multiple identities contain visually near-identical copies, move their
    # linked identities to one side to prevent image-level leakage.
    all_paths = [path for paths in identities.values() for path in paths]
    similar_groups = _group_similar(all_paths)
    parent = {name: name for name in names}

    def find(identity: str) -> str:
        while parent[identity] != identity:
            parent[identity] = parent[parent[identity]]
            identity = parent[identity]
        return identity

    for group in similar_groups:
        group_identities = {path.parent.name for path in group}
        if len(group_identities) > 1:
            first = next(iter(group_identities))
            for identity in group_identities - {first}:
                parent[find(identity)] = find(first)
    components: dict[str, set[str]] = defaultdict(set)
    for identity in names:
        components[find(identity)].add(identity)
    if any(len(component) > 1 for component in components.values()):
        assignments = {"calibration": [], "test": []}
        totals = {"calibration": 0, "test": 0}
        component_list = list(components.values())
        random.Random(seed).shuffle(component_list)
        for component in component_list:
            split = min(totals, key=totals.get)
            for identity in component:
                assignments[split].extend(identities[identity])
                totals[split] += len(identities[identity])
    return assignments


def _applied_label_overrides() -> dict[str, str]:
    path = PROCESSED_DIR.parent / "metadata" / "applied_label_corrections.csv"
    if not path.is_file():
        return {}
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    overrides = {}
    for row in rows:
        processed_path = row.get("processed_path", "")
        corrected_class = row.get("corrected_class", "")
        relative = Path(processed_path)
        if (
            not processed_path
            or relative.is_absolute()
            or ".." in relative.parts
            or corrected_class not in CLASS_NAMES
        ):
            raise ValueError(f"Invalid applied label correction row: {row}")
        if processed_path in overrides:
            raise ValueError(f"Duplicate label correction for {processed_path}.")
        if not (PROCESSED_DIR / relative).is_file():
            raise FileNotFoundError(
                f"Corrected processed image is missing: {PROCESSED_DIR / relative}"
            )
        overrides[processed_path] = corrected_class
    return overrides


def _clear_generated_split_images() -> None:
    for path in SPLITS_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
        }:
            path.unlink()


def create_splits(seed: int = RANDOM_SEED) -> dict:
    summary = {}
    assignment_rows = []
    paths_by_class: dict[str, list[Path]] = {name: [] for name in CLASS_NAMES}
    for split in ("train", "validation", "test"):
        for class_name in CLASS_NAMES:
            (SPLITS_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    overrides = _applied_label_overrides()
    for source_class in CLASS_NAMES:
        for path in sorted((PROCESSED_DIR / source_class).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
            }:
                continue
            relative = path.relative_to(PROCESSED_DIR).as_posix()
            assigned_class = overrides.get(relative, source_class)
            paths_by_class[assigned_class].append(path)
    known_assignments = _assign_known_groups(paths_by_class, seed)
    _clear_generated_split_images()
    for class_name in CLASS_NAMES:
        summary[class_name] = {}
        for split, split_classes in known_assignments.items():
            split_paths = split_classes[class_name]
            destination = SPLITS_DIR / split / class_name
            for source in split_paths:
                content_hash = hashlib.sha256(source.read_bytes()).hexdigest()[:10]
                target = destination / f"{source.stem}_{content_hash}{source.suffix.lower()}"
                if not target.exists():
                    target.write_bytes(source.read_bytes())
                original_class = source.relative_to(PROCESSED_DIR).parts[0]
                identity = (
                    source.relative_to(PROCESSED_DIR).parts[1]
                    if original_class == UNKNOWN_CLASS
                    else original_class
                )
                assignment_rows.append(
                    {
                        "image_id": hashlib.sha256(
                            source.relative_to(PROCESSED_DIR).as_posix().encode("utf-8")
                            + b"\0"
                            + source.read_bytes()
                        ).hexdigest(),
                        "original_class": original_class,
                        "assigned_class": class_name,
                        "split": split,
                        "identity": identity,
                        "processed_path": source.relative_to(PROCESSED_DIR).as_posix(),
                        "split_path": target.relative_to(SPLITS_DIR).as_posix(),
                    }
                )
            summary[class_name][split] = len(split_paths)

    unknown_paths = sorted(
        path for path in (PROCESSED_DIR / UNKNOWN_CLASS).rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    unknown_assignments = _split_unknown_by_identity(unknown_paths, seed)
    for split, images in unknown_assignments.items():
        target_dir = SPLITS_DIR / UNKNOWN_CLASS / split
        for image in images:
            identity_dir = target_dir / image.parent.name
            identity_dir.mkdir(parents=True, exist_ok=True)
            target = identity_dir / image.name
            target.write_bytes(image.read_bytes())
            assignment_rows.append(
                {
                    "image_id": hashlib.sha256(
                        image.relative_to(PROCESSED_DIR).as_posix().encode("utf-8")
                        + b"\0"
                        + image.read_bytes()
                    ).hexdigest(),
                    "original_class": UNKNOWN_CLASS,
                    "assigned_class": UNKNOWN_CLASS,
                    "split": f"unknown_{split}",
                    "identity": image.parent.name,
                    "processed_path": image.relative_to(PROCESSED_DIR).as_posix(),
                    "split_path": target.relative_to(SPLITS_DIR).as_posix(),
                }
            )

    all_known_paths = [path for paths in paths_by_class.values() for path in paths]
    duplicate_groups = [
        group for group in _group_similar(all_known_paths) if len(group) > 1
    ] if all_known_paths else []
    unknown_duplicate_groups = [
        group for group in _group_similar(unknown_paths) if len(group) > 1
    ] if unknown_paths else []
    all_selected_paths = all_known_paths + unknown_paths
    selected_duplicate_groups = [
        group for group in _group_similar(all_selected_paths) if len(group) > 1
    ] if all_selected_paths else []
    partition_by_path = {}
    for split, class_assignments in known_assignments.items():
        for class_name, paths in class_assignments.items():
            for path in paths:
                partition_by_path[path] = split
    for split, paths in unknown_assignments.items():
        for path in paths:
            partition_by_path[path] = f"unknown_{split}"
    cross_partition_duplicate_groups = [
        group
        for group in selected_duplicate_groups
        if len({partition_by_path[path] for path in group}) > 1
    ]
    unknown_identities_by_split = {
        split: {path.parent.name for path in unknown_assignments[split]}
        for split in unknown_assignments
    }
    leakage_audit = assert_no_partition_leakage(
        partition_by_path=partition_by_path,
        cross_partition_near_duplicates=cross_partition_duplicate_groups,
        unknown_identities_by_split=unknown_identities_by_split,
    )
    report = {
        "seed": seed,
        "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "class_counts": summary,
        "unknown_counts": {
            split: len(unknown_assignments[split]) for split in unknown_assignments
        },
        "unknown_identity_folders": {
            split: sorted(unknown_identities_by_split[split])
            for split in unknown_assignments
        },
        "known_near_duplicate_groups": len(duplicate_groups),
        "known_near_duplicate_images": sum(len(group) for group in duplicate_groups),
        "known_cross_split_near_duplicate_groups": 0,
        "unknown_near_duplicate_groups": len(unknown_duplicate_groups),
        "unknown_near_duplicate_images": sum(
            len(group) for group in unknown_duplicate_groups
        ),
        "cross_partition_near_duplicate_groups": leakage_audit[
            "cross_partition_near_duplicate_groups"
        ],
        "leakage_audit": leakage_audit,
    }
    metadata_dir = PROCESSED_DIR.parent / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "split_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (metadata_dir / "split_assignments.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        columns = [
            "image_id",
            "original_class",
            "assigned_class",
            "split",
            "identity",
            "processed_path",
            "split_path",
        ]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(assignment_rows)
    return report


def load_image_arrays(split: str):
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    images, labels = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        for path in sorted((SPLITS_DIR / split / class_name).rglob("*")):
            if not path.is_file():
                continue
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(cv2.resize(image, (224, 224)).astype(np.float32))
            labels.append(label)
    return np.asarray(images), np.asarray(labels, dtype=np.int64)


if __name__ == "__main__":
    print(json.dumps(create_splits(), indent=2))
