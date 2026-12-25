"""Registry schema v2.0.0 specification, validation, lifecycle rules, and safe migration.

Preserves all existing v1.0.0 player IDs and values losslessly, supports homonyms
via optional `homonym_disambiguator`, separates 5 independent lifecycle status
dimensions, distinguishes migration events from human verification events, and
performs atomic, idempotent, backup-verified migrations.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REGISTRY_SCHEMA_VERSION = "2.0.0"

PARTICIPATION_CATEGORIES = (
    "international",
    "domestic",
    "historical",
    "other_competitive",
)

METADATA_STATUSES = ("candidate", "unverified", "metadata_verified", "needs_review")
IMAGE_REVIEW_STATUSES = (
    "awaiting_images",
    "image_review_pending",
    "partially_reviewed",
    "images_approved",
    "excluded",
)
DATASET_ELIGIBILITY_STATUSES = (
    "not_eligible",
    "insufficient_data",
    "duplicate_conflict",
    "dataset_eligible",
    "excluded",
)
INDEX_STATUSES = ("not_indexed", "indexed_v1_svm", "indexed_prototype")
EVALUATION_STATUSES = (
    "not_evaluated",
    "exploratory_v1_evaluated",
    "recognition_evaluated",
)

# Allowed explicit transitions (never automatic; callers must supply evidence where required).
VALID_TRANSITIONS: dict[str, dict[str, set[str]]] = {
    "metadata_status": {
        "candidate": {"unverified", "needs_review", "metadata_verified"},
        "unverified": {"needs_review", "metadata_verified"},
        "needs_review": {"unverified", "metadata_verified"},
        "metadata_verified": {"needs_review"},
    },
    "image_review_status": {
        "awaiting_images": {"image_review_pending"},
        "image_review_pending": {"partially_reviewed", "images_approved", "excluded"},
        "partially_reviewed": {"images_approved", "image_review_pending", "excluded"},
        "images_approved": {"partially_reviewed", "excluded"},
        "excluded": {"image_review_pending"},
    },
    "dataset_eligibility_status": {
        "not_eligible": {"insufficient_data", "duplicate_conflict", "dataset_eligible", "excluded"},
        "insufficient_data": {"not_eligible", "duplicate_conflict", "dataset_eligible", "excluded"},
        "duplicate_conflict": {"not_eligible", "insufficient_data", "dataset_eligible", "excluded"},
        "dataset_eligible": {"duplicate_conflict", "insufficient_data", "excluded", "not_eligible"},
        "excluded": {"not_eligible"},
    },
    "index_status": {
        "not_indexed": {"indexed_v1_svm", "indexed_prototype"},
        "indexed_v1_svm": {"not_indexed", "indexed_prototype"},
        "indexed_prototype": {"not_indexed"},
    },
    "evaluation_status": {
        "not_evaluated": {"exploratory_v1_evaluated", "recognition_evaluated"},
        "exploratory_v1_evaluated": {"recognition_evaluated", "not_evaluated"},
        "recognition_evaluated": {"not_evaluated"},
    },
}

_ALLOWED_BY_DIMENSION = {
    "metadata_status": set(METADATA_STATUSES),
    "image_review_status": set(IMAGE_REVIEW_STATUSES),
    "dataset_eligibility_status": set(DATASET_ELIGIBILITY_STATUSES),
    "index_status": set(INDEX_STATUSES),
    "evaluation_status": set(EVALUATION_STATUSES),
}

_REQUIRED_PLAYER_FIELDS = (
    "player_id",
    "full_name",
    "display_name",
    "aliases",
    "gender_category",
    "level",
    "career_status",
    "playing_role",
    "batting_style",
    "bowling_style",
    "teams",
    "competitions",
    "source_dataset",
    "license_status",
    "raw_image_count",
    "valid_face_crop_count",
    "unique_image_count",
    "review_status",
    "model_inclusion_status",
    "metadata_verified",
    # v2.0.0 fields
    "homonym_disambiguator",
    "participation_categories",
    "career_span",
    "metadata_sources",
    "provenance",
    "metadata_status",
    "image_review_status",
    "dataset_eligibility_status",
    "index_status",
    "evaluation_status",
    "record_version",
    "audit_history",
)


def validate_lifecycle_transition(
    dimension: str,
    current_status: str,
    new_status: str,
    evidence: dict[str, Any] | None = None,
) -> None:
    """Enforce valid lifecycle transitions and required evidence (zero auto-shortcuts)."""
    if dimension not in VALID_TRANSITIONS:
        raise ValueError(f"Unknown lifecycle dimension: {dimension}")
    allowed_next = VALID_TRANSITIONS[dimension].get(current_status, set())
    if new_status not in allowed_next:
        raise ValueError(
            f"Invalid {dimension} transition: {current_status!r} -> {new_status!r}."
        )
    ev = evidence or {}
    if dimension == "metadata_status" and new_status == "metadata_verified":
        if not ev.get("reviewer") or not ev.get("sources"):
            raise ValueError(
                "Transition to metadata_verified requires reviewer and factual metadata sources."
            )
    if dimension == "image_review_status" and new_status == "images_approved":
        if not ev.get("reviewer") or int(ev.get("approved_images", 0)) < 1:
            raise ValueError(
                "Transition to images_approved requires reviewer and approved_images >= 1."
            )
    if dimension == "dataset_eligibility_status" and new_status == "dataset_eligible":
        min_req = int(ev.get("min_approved_images", 10))
        approved = int(ev.get("approved_images", 0))
        conflicts = int(ev.get("unresolved_duplicate_conflicts", 0))
        if conflicts > 0:
            raise ValueError(
                "Cannot become dataset_eligible with unresolved cross-identity duplicate conflicts."
            )
        if approved < min_req:
            raise ValueError(
                f"Cannot become dataset_eligible with {approved} approved images (requires >= {min_req})."
            )
    if dimension == "index_status" and new_status == "indexed_prototype":
        if not ev.get("index_version"):
            raise ValueError("Transition to indexed_prototype requires index_version.")
    if dimension == "evaluation_status" and new_status == "recognition_evaluated":
        if not ev.get("evaluation_report"):
            raise ValueError("Transition to recognition_evaluated requires evaluation_report.")


def build_default_provenance(record: dict[str, Any]) -> dict[str, Any]:
    """Build conservative provenance block without upgrading unverified rights claims."""
    src = str(record.get("source_dataset") or "")
    license_status = str(record.get("license_status") or "not_applicable_no_images")
    if src.startswith("kaggle:"):
        return {
            "source_type": "kaggle_dataset",
            "source_name": src,
            "source_url": "https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset",
            "retrieval_date": "2026-12-10",
            "verification_status": "unverified_third_party_rights",
            "attribution": "Kaggle uploader aviratgupta (CC0 declared; third-party photo rights unverified)",
            "license_status": license_status,
            "reviewer_ref": None,
        }
    return {
        "source_type": "none" if not record.get("raw_image_count") else "manual",
        "source_name": src or None,
        "source_url": None,
        "retrieval_date": None,
        "verification_status": "not_applicable_no_images" if not record.get("raw_image_count") else "unverified",
        "attribution": None,
        "license_status": license_status,
        "reviewer_ref": None,
    }


def enrich_record_to_v2(
    record: dict[str, Any],
    *,
    blocked_player_ids: set[str] | None = None,
    migration_timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Losslessly enrich a v1.0.0 player record to v2.0.0 using conservative defaults."""
    blocked = blocked_player_ids or set()
    ts = migration_timestamp_utc or datetime.now(timezone.utc).isoformat()
    out = dict(record)

    # Homonym disambiguator stays optional/None for existing unique records.
    out.setdefault("homonym_disambiguator", None)

    # Derive participation categories strictly from existing explicit fields (never infer).
    participation: list[str] = []
    if record.get("level") == "international":
        participation.append("international")
    elif record.get("level") == "domestic":
        participation.append("domestic")
    if record.get("career_status") == "historical" and "historical" not in participation:
        participation.append("historical")
    out.setdefault("participation_categories", participation)

    # Never invent career dates or factual metadata sources.
    out.setdefault("career_span", {"start_year": None, "end_year": None, "verified": False})
    out.setdefault("metadata_sources", [])
    out.setdefault("provenance", build_default_provenance(record))

    # Separate lifecycle dimensions (all conservative — zero auto-approvals or shortcuts).
    out.setdefault(
        "metadata_status",
        "metadata_verified" if record.get("metadata_verified") is True else "unverified",
    )
    out.setdefault(
        "image_review_status",
        "awaiting_images" if int(record.get("raw_image_count", 0)) == 0 else "image_review_pending",
    )
    pid = record.get("player_id", "")
    if pid in blocked:
        default_elig = "duplicate_conflict"
    elif record.get("model_inclusion_status") == "insufficient_data":
        default_elig = "insufficient_data"
    else:
        default_elig = "not_eligible"
    out.setdefault("dataset_eligibility_status", default_elig)

    out.setdefault(
        "index_status",
        "indexed_v1_svm" if record.get("model_inclusion_status") == "included_v1" else "not_indexed",
    )
    out.setdefault(
        "evaluation_status",
        "exploratory_v1_evaluated"
        if record.get("model_inclusion_status") in {"included_v1", "unknown_calibration", "unknown_test"}
        else "not_evaluated",
    )

    out.setdefault("record_version", 1)
    if "audit_history" not in out:
        out["audit_history"] = [
            {
                "event_type": "schema_migration",
                "actor_type": "system_migration",
                "actor": "registry_schema_v2_migrator",
                "from_schema_version": "1.0.0",
                "to_schema_version": REGISTRY_SCHEMA_VERSION,
                "from_version": 0,
                "to_version": 1,
                "timestamp_utc": ts,
                "summary": "Lossless migration from schema v1.0.0 to v2.0.0 with conservative defaults (not a human verification).",
            }
        ]
    return out


def validate_registry_v2(payload: dict[str, Any]) -> None:
    """Strictly validate a v2.0.0 registry payload; raise ValueError on any defect."""
    if not isinstance(payload, dict):
        raise ValueError("Registry payload must be a JSON object.")
    if payload.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ValueError(
            f"Expected schema_version {REGISTRY_SCHEMA_VERSION!r}, got {payload.get('schema_version')!r}."
        )
    players = payload.get("players")
    if not isinstance(players, list):
        raise ValueError("Registry 'players' must be a list.")

    seen_ids: set[str] = set()
    for idx, rec in enumerate(players):
        if not isinstance(rec, dict):
            raise ValueError(f"Player record at index {idx} must be an object.")
        missing = [f for f in _REQUIRED_PLAYER_FIELDS if f not in rec]
        if missing:
            raise ValueError(f"Record {rec.get('player_id', idx)} missing required fields: {missing}")

        pid = rec["player_id"]
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"Record at index {idx} has invalid player_id.")
        if pid in seen_ids:
            raise ValueError(f"Duplicate player_id in registry: {pid}")
        seen_ids.add(pid)

        disamb = rec["homonym_disambiguator"]
        if disamb is not None and (not isinstance(disamb, str) or not disamb.strip()):
            raise ValueError(f"Record {pid} has invalid homonym_disambiguator: {disamb!r}")

        part = rec["participation_categories"]
        if not isinstance(part, list) or any(c not in PARTICIPATION_CATEGORIES for c in part):
            raise ValueError(f"Record {pid} has invalid participation_categories: {part!r}")

        span = rec["career_span"]
        if not isinstance(span, dict) or not {"start_year", "end_year", "verified"} <= set(span):
            raise ValueError(f"Record {pid} has malformed career_span.")
        for yr_key in ("start_year", "end_year"):
            val = span[yr_key]
            if val is not None and not isinstance(val, int):
                raise ValueError(f"Record {pid} career_span.{yr_key} must be int or null.")

        if not isinstance(rec["metadata_sources"], list):
            raise ValueError(f"Record {pid} metadata_sources must be a list.")

        prov = rec["provenance"]
        if not isinstance(prov, dict) or "verification_status" not in prov:
            raise ValueError(f"Record {pid} has malformed provenance object.")
        if (
            rec.get("license_status") == "cc0_declared_unverified_third_party_rights"
            and prov.get("verification_status") == "verified"
        ):
            raise ValueError(
                f"Record {pid} improperly marks unverified Kaggle CC0 rights as verified."
            )

        for dim, allowed in _ALLOWED_BY_DIMENSION.items():
            if rec[dim] not in allowed:
                raise ValueError(f"Record {pid} has invalid {dim}: {rec[dim]!r}")

        if not isinstance(rec["record_version"], int) or rec["record_version"] < 1:
            raise ValueError(f"Record {pid} record_version must be an integer >= 1.")

        history = rec["audit_history"]
        if not isinstance(history, list) or len(history) == 0:
            raise ValueError(f"Record {pid} audit_history must be a non-empty list.")
        for ev in history:
            if not isinstance(ev, dict) or not {"event_type", "actor_type", "timestamp_utc"} <= set(ev):
                raise ValueError(f"Record {pid} contains malformed audit_history entry.")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_blocked_player_ids(duplicate_groups_path: Path | None) -> set[str]:
    if not duplicate_groups_path or not duplicate_groups_path.is_file():
        return set()
    data = json.loads(duplicate_groups_path.read_text(encoding="utf-8"))
    return set(data.get("summary", {}).get("blocked_player_ids", []))


def migrate_registry_to_v2(
    registry_path: Path,
    backup_path: Path,
    *,
    duplicate_groups_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically and idempotently migrate players.json from v1.0.0 to v2.0.0.

    - Never overwrites an existing backup with differing contents.
    - Validates the complete migrated registry in memory before writing.
    - Writes via temp file + fsync + os.replace().
    - Rerunning on a v2.0.0 registry is a verified no-op (no duplicate history events).
    """
    if not registry_path.is_file():
        raise FileNotFoundError(f"Registry file not found: {registry_path}")

    original_raw = registry_path.read_bytes()
    original_sha = hashlib.sha256(original_raw).hexdigest()
    payload = json.loads(original_raw.decode("utf-8"))

    if not isinstance(payload, dict) or "players" not in payload or not isinstance(payload["players"], list):
        raise ValueError("Malformed registry JSON: missing 'players' list.")

    current_version = payload.get("schema_version")
    if current_version == REGISTRY_SCHEMA_VERSION:
        validate_registry_v2(payload)
        return {
            "migrated": False,
            "already_v2": True,
            "schema_version": current_version,
            "player_count": len(payload["players"]),
            "backup_path": str(backup_path) if backup_path.is_file() else None,
            "registry_sha256": original_sha,
        }

    if current_version != "1.0.0":
        raise ValueError(f"Unsupported source schema_version for migration: {current_version!r}")

    # Create verified, non-overwriting backup before any mutation.
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if backup_path.exists():
        if _sha256_file(backup_path) != original_sha:
            raise FileExistsError(
                f"Backup already exists with different content; refusing to overwrite: {backup_path}"
            )
    else:
        shutil.copy2(registry_path, backup_path)
        if _sha256_file(backup_path) != original_sha:
            raise RuntimeError("Backup SHA-256 verification failed.")

    blocked_ids = _load_blocked_player_ids(duplicate_groups_path)
    original_ids = [rec["player_id"] for rec in payload["players"]]
    if len(set(original_ids)) != len(original_ids):
        raise ValueError("Source v1.0.0 registry contains duplicate player_id entries.")

    migration_ts = datetime.now(timezone.utc).isoformat()
    migrated_players = [
        enrich_record_to_v2(
            rec,
            blocked_player_ids=blocked_ids,
            migration_timestamp_utc=migration_ts,
        )
        for rec in payload["players"]
    ]

    # Verify lossless preservation of EVERY original field/value.
    for orig, mig in zip(payload["players"], migrated_players, strict=True):
        for key, value in orig.items():
            if mig.get(key) != value:
                raise RuntimeError(
                    f"Migration value mismatch for {orig['player_id']}.{key}: {mig.get(key)!r} != {value!r}"
                )

    migrated_payload = dict(payload)
    migrated_payload["schema_version"] = REGISTRY_SCHEMA_VERSION
    migrated_payload["players"] = migrated_players
    migrated_payload["lifecycle_dimensions"] = {
        "metadata_status": list(METADATA_STATUSES),
        "image_review_status": list(IMAGE_REVIEW_STATUSES),
        "dataset_eligibility_status": list(DATASET_ELIGIBILITY_STATUSES),
        "index_status": list(INDEX_STATUSES),
        "evaluation_status": list(EVALUATION_STATUSES),
    }

    # Strict validation in memory before touching disk.
    validate_registry_v2(migrated_payload)
    migrated_ids = [rec["player_id"] for rec in migrated_players]
    if migrated_ids != original_ids:
        raise RuntimeError("Player ID order/set changed during migration.")

    serialized = json.dumps(migrated_payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=registry_path.parent, suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, registry_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "migrated": True,
        "already_v2": False,
        "from_schema_version": "1.0.0",
        "to_schema_version": REGISTRY_SCHEMA_VERSION,
        "player_count": len(migrated_players),
        "ids_preserved": len(migrated_ids),
        "backup_path": str(backup_path),
        "backup_sha256": _sha256_file(backup_path),
        "migrated_sha256": _sha256_file(registry_path),
        "migration_timestamp_utc": migration_ts,
        "blocked_player_ids_tagged": len(blocked_ids),
    }


def rollback_registry_from_backup(backup_path: Path, registry_path: Path) -> dict[str, Any]:
    """Restore registry file atomically from a verified backup."""
    if not backup_path.is_file():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    backup_raw = backup_path.read_bytes()
    backup_sha = hashlib.sha256(backup_raw).hexdigest()
    parsed = json.loads(backup_raw.decode("utf-8"))
    if not isinstance(parsed, dict) or "players" not in parsed:
        raise ValueError("Backup file is not a valid registry JSON.")

    fd, tmp_name = tempfile.mkstemp(dir=registry_path.parent, suffix=".rollback.tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            tmp_file.write(backup_raw)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, registry_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return {
        "rolled_back": True,
        "restored_schema_version": parsed.get("schema_version"),
        "restored_player_count": len(parsed.get("players", [])),
        "sha256": _sha256_file(registry_path),
        "matches_backup": _sha256_file(registry_path) == backup_sha,
    }
