"""Auditable duplicate-review workflow and append-only JSONL review audit log.

Identifies all exact SHA-256 duplicate groups (cross-identity and intra-identity)
from large_scale_manifest.csv without modifying any source images or silently
merging player identities. Prevents unresolved cross-identity conflicts from
entering training eligibility.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.config import METADATA_DIR
from src.player_registry import load_registry

MANIFEST_PATH = METADATA_DIR / "large_scale_manifest.csv"
DUPLICATE_GROUPS_PATH = METADATA_DIR / "duplicate_groups.json"
DUPLICATE_DECISIONS_PATH = METADATA_DIR / "duplicate_review_decisions.json"
AUDIT_LOG_PATH = METADATA_DIR / "review_audit_log.jsonl"

VALID_DUPLICATE_DECISIONS = frozenset({
    "same_photo",
    "different_photos",
    "correct_identity",
    "exclude",
    "unresolved",
})


def append_audit_event(event: dict, log_path: Path | None = None) -> dict:
    """Append a structured, immutable review event to the JSONL audit log."""
    target = log_path or AUDIT_LOG_PATH
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def read_audit_log(limit: int = 100, log_path: Path | None = None) -> list[dict]:
    """Read the most recent audit log events (newest first)."""
    target = log_path or AUDIT_LOG_PATH
    if not target.is_file():
        return []
    lines = [line.strip() for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    events = []
    for line in reversed(lines[-limit:]):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def load_duplicate_decisions(path: Path | None = None) -> dict[str, dict]:
    target = path or DUPLICATE_DECISIONS_PATH
    if not target.is_file():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def build_duplicate_groups(
    manifest_path: Path | None = None,
    decisions_path: Path | None = None,
    output_path: Path | None = None,
) -> dict:
    """Build exact SHA-256 duplicate groups enriched with provenance and review state."""
    m_path = manifest_path or MANIFEST_PATH
    if not m_path.is_file():
        raise FileNotFoundError(f"Large-scale manifest missing: {m_path}")

    by_sha: dict[str, list[dict]] = defaultdict(list)
    with m_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            sha = (row.get("sha256") or "").strip()
            if sha:
                by_sha[sha].append(row)

    decisions = load_duplicate_decisions(decisions_path)
    groups: list[dict] = []

    for sha in sorted(by_sha):
        rows = by_sha[sha]
        if len(rows) < 2:
            continue
        group_id = f"dup_{sha[:12]}"
        player_ids = sorted({r["player_id"] for r in rows if r.get("player_id")})
        genders = sorted({r["gender_category"] for r in rows if r.get("gender_category")})
        cross_identity = len(player_ids) > 1
        decision_entry = decisions.get(group_id)
        resolution_status = decision_entry["decision"] if decision_entry else "unresolved"
        is_resolved = resolution_status in {
            "same_photo",
            "different_photos",
            "correct_identity",
            "exclude",
        }
        groups.append({
            "group_id": group_id,
            "sha256": sha,
            "sha256_prefix": sha[:12],
            "match_type": "exact_sha256",
            "cross_identity": cross_identity,
            "cross_gender": len(genders) > 1,
            "player_ids": player_ids,
            "genders": genders,
            "file_count": len(rows),
            "resolution_status": resolution_status,
            "resolved": is_resolved,
            "blocks_training": cross_identity and not is_resolved,
            "decision": decision_entry,
            "images": [
                {
                    "item_id": r["relative_path"],
                    "player_id": r["player_id"],
                    "display_name": r["display_name"],
                    "gender_category": r["gender_category"],
                    "source_folder": r["source_folder"],
                    "width": int(r["width"]) if r.get("width") else 0,
                    "height": int(r["height"]) if r.get("height") else 0,
                    "extension": r.get("extension", ""),
                    "file_size_bytes": int(r["file_size_bytes"]) if r.get("file_size_bytes") else 0,
                    "integrity_status": r.get("integrity_status", "valid"),
                    "source_dataset": r.get("source_dataset", ""),
                    "license_status": r.get("license_status", ""),
                    "retrieval_date": r.get("retrieval_date", ""),
                    "attribution_note": r.get("attribution_note", ""),
                }
                for r in sorted(rows, key=lambda x: x["relative_path"])
            ],
        })

    # Sort cross-identity and cross-gender conflicts to the top for immediate human attention.
    groups.sort(
        key=lambda g: (
            0 if g["cross_gender"] else (1 if g["cross_identity"] else 2),
            0 if not g["resolved"] else 1,
            g["group_id"],
        )
    )

    cross_groups = [g for g in groups if g["cross_identity"]]
    summary = {
        "total_groups": len(groups),
        "cross_identity_groups": len(cross_groups),
        "cross_gender_groups": sum(1 for g in groups if g["cross_gender"]),
        "intra_identity_groups": len(groups) - len(cross_groups),
        "resolved_groups": sum(1 for g in groups if g["resolved"]),
        "unresolved_groups": sum(1 for g in groups if not g["resolved"]),
        "unresolved_cross_identity_groups": sum(1 for g in cross_groups if not g["resolved"]),
        "blocked_player_ids": sorted({
            pid for g in cross_groups if not g["resolved"] for pid in g["player_ids"]
        }),
    }
    payload = {"summary": summary, "groups": groups}
    target = output_path or DUPLICATE_GROUPS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def resolve_duplicate_group(
    group_id: str,
    decision: str,
    reviewer: str,
    *,
    target_item_id: str | None = None,
    corrected_player_id: str | None = None,
    notes: str = "",
    decisions_path: Path | None = None,
    audit_log_path: Path | None = None,
    manifest_path: Path | None = None,
    output_path: Path | None = None,
) -> dict:
    """Record an explicit human decision on a duplicate group and append to audit log."""
    if decision not in VALID_DUPLICATE_DECISIONS:
        raise ValueError(f"Unsupported duplicate decision: {decision}")
    if not reviewer.strip():
        raise ValueError("Reviewer identifier is required.")

    current = build_duplicate_groups(
        manifest_path=manifest_path,
        decisions_path=decisions_path,
        output_path=output_path,
    )
    group = next((g for g in current["groups"] if g["group_id"] == group_id), None)
    if group is None:
        raise KeyError(f"Duplicate group not found: {group_id}")

    item_ids = {img["item_id"] for img in group["images"]}
    if decision == "correct_identity":
        if not target_item_id or target_item_id not in item_ids:
            raise ValueError("correct_identity requires a valid target_item_id inside this group.")
        if not corrected_player_id:
            raise ValueError("correct_identity requires corrected_player_id.")
        registry_ids = {p["player_id"] for p in load_registry().get("players", [])}
        if corrected_player_id not in registry_ids:
            raise ValueError(f"corrected_player_id not found in player registry: {corrected_player_id}")
    if decision == "exclude" and target_item_id and target_item_id not in item_ids:
        raise ValueError("target_item_id must belong to this duplicate group.")

    d_path = decisions_path or DUPLICATE_DECISIONS_PATH
    decisions = load_duplicate_decisions(d_path)
    previous_status = decisions.get(group_id, {}).get("decision", "unresolved")

    entry = {
        "group_id": group_id,
        "sha256": group["sha256"],
        "decision": decision,
        "target_item_id": target_item_id,
        "corrected_player_id": corrected_player_id,
        "reviewer": reviewer.strip()[:80],
        "notes": notes.strip()[:500],
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "previous_status": previous_status,
    }
    decisions[group_id] = entry
    d_path.parent.mkdir(parents=True, exist_ok=True)
    d_path.write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")

    append_audit_event(
        {
            "event_type": "duplicate_resolution",
            "group_id": group_id,
            "sha256_prefix": group["sha256_prefix"],
            "player_ids": group["player_ids"],
            "target_item_id": target_item_id,
            "corrected_player_id": corrected_player_id,
            "previous_status": previous_status,
            "new_status": decision,
            "reviewer": entry["reviewer"],
            "notes": entry["notes"],
        },
        log_path=audit_log_path,
    )

    # Refresh duplicate_groups.json with updated resolution state.
    build_duplicate_groups(
        manifest_path=manifest_path,
        decisions_path=d_path,
        output_path=output_path,
    )
    return entry


if __name__ == "__main__":
    data = build_duplicate_groups()
    print(json.dumps(data["summary"], indent=2))
