"""Per-player and gender-aware training-readiness evaluator.

Strictly excludes:
- Pending / unreviewed images
- Rejected / Invalid / Duplicate images
- Any player involved in an unresolved cross-identity duplicate group
- Any player with fewer than `min_approved_images` approved images

Never automatically approves images or modifies source datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.config import METADATA_DIR
from src.dataset_ingestion import MANIFEST_PATH, load_review_decisions
from src.duplicate_review import build_duplicate_groups
from src.player_registry import load_registry

READINESS_OUTPUT_PATH = METADATA_DIR / "training_readiness.json"


def compute_training_readiness(
    min_approved_images: int = 10,
    *,
    manifest_path: Path | None = None,
    decisions_path: Path | None = None,
    duplicate_decisions_path: Path | None = None,
    duplicate_output_path: Path | None = None,
    output_path: Path | None = None,
) -> dict:
    """Compute honest training eligibility for all registered players by gender."""
    if min_approved_images < 1:
        raise ValueError("min_approved_images must be at least 1.")

    registry = load_registry()
    players = registry["players"]
    m_path = manifest_path or MANIFEST_PATH
    dup_payload = build_duplicate_groups(
        manifest_path=m_path,
        decisions_path=duplicate_decisions_path,
        output_path=duplicate_output_path,
    )
    blocked_player_ids = set(dup_payload["summary"]["blocked_player_ids"])

    review_decisions = (
        json.loads(decisions_path.read_text(encoding="utf-8"))
        if decisions_path and decisions_path.is_file()
        else load_review_decisions()
    )

    counts_by_player: dict[str, Counter[str]] = defaultdict(Counter)
    quality_by_player: dict[str, Counter[str]] = defaultdict(Counter)
    if m_path.is_file():
        with m_path.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                pid = row.get("player_id", "")
                if not pid:
                    continue
                item_id = row.get("relative_path", "")
                integrity = row.get("integrity_status", "valid")
                override = review_decisions.get(item_id)
                eff_status = override["decision"] if override else row.get("review_status", "Pending")
                counts_by_player[pid][eff_status] += 1
                counts_by_player[pid]["_total"] += 1
                quality_by_player[pid][integrity] += 1

    player_reports: list[dict] = []
    for p in players:
        pid = p["player_id"]
        c = counts_by_player[pid]
        q = quality_by_player[pid]
        total_imgs = c["_total"]
        approved = c["Approved"]
        pending = c["Pending"]
        rejected = c["Rejected"] + c["Invalid"] + c["Duplicate"]
        uncertain = c["Uncertain"]
        valid_integrity = q["valid"]
        has_dup_conflict = pid in blocked_player_ids

        if total_imgs == 0:
            readiness_status = "missing_authorized_images"
            reason = "No local images registered; awaiting authorized sources."
        elif has_dup_conflict:
            readiness_status = "duplicate_conflict"
            reason = "Unresolved cross-identity exact duplicate group blocks training."
        elif approved >= min_approved_images:
            readiness_status = "ready_for_training"
            reason = f"Meets threshold ({approved} approved >= {min_approved_images}) with no unresolved conflicts."
        elif rejected == total_imgs and total_imgs > 0:
            readiness_status = "excluded"
            reason = "All available images were rejected, duplicate, or invalid."
        elif valid_integrity < min_approved_images:
            readiness_status = "insufficient_approved_images"
            reason = f"Only {valid_integrity} valid unique image(s) available (threshold: {min_approved_images})."
        elif approved > 0:
            readiness_status = "insufficient_approved_images"
            reason = f"Only {approved}/{min_approved_images} approved so far; {pending} still pending."
        else:
            readiness_status = "pending_human_review"
            reason = f"{pending} image(s) awaiting human review; 0 approved."

        player_reports.append({
            "player_id": pid,
            "display_name": p["display_name"],
            "gender_category": p["gender_category"],
            "level": p["level"],
            "career_status": p["career_status"],
            "readiness_status": readiness_status,
            "eligible_for_training": readiness_status == "ready_for_training",
            "reason": reason,
            "total_images": total_imgs,
            "valid_integrity_images": valid_integrity,
            "approved_images": approved,
            "pending_images": pending,
            "rejected_images": rejected,
            "uncertain_images": uncertain,
            "corrupt_images": q["corrupt"],
            "unsupported_format_images": q["unsupported_format"],
            "duplicate_integrity_images": q["duplicate"],
            "has_unresolved_duplicate_conflict": has_dup_conflict,
            "license_status": p["license_status"],
        })

    by_gender: dict[str, dict] = {}
    for g in ("men", "women"):
        g_rows = [r for r in player_reports if r["gender_category"] == g]
        g_status = Counter(r["readiness_status"] for r in g_rows)
        by_gender[g] = {
            "registered_players": len(g_rows),
            "players_with_images": sum(1 for r in g_rows if r["total_images"] > 0),
            "approved_images": sum(r["approved_images"] for r in g_rows),
            "pending_images": sum(r["pending_images"] for r in g_rows),
            "rejected_images": sum(r["rejected_images"] for r in g_rows),
            "uncertain_images": sum(r["uncertain_images"] for r in g_rows),
            "ready_for_training": g_status["ready_for_training"],
            "duplicate_conflicts": g_status["duplicate_conflict"],
            "insufficient_approved_images": g_status["insufficient_approved_images"],
            "pending_human_review": g_status["pending_human_review"],
            "missing_authorized_images": g_status["missing_authorized_images"],
            "excluded": g_status["excluded"],
        }

    overall_status = Counter(r["readiness_status"] for r in player_reports)
    payload = {
        "schema_version": "1.0.0",
        "min_approved_images": min_approved_images,
        "overall": {
            "total_players": len(player_reports),
            "total_images": sum(r["total_images"] for r in player_reports),
            "approved_images": sum(r["approved_images"] for r in player_reports),
            "pending_images": sum(r["pending_images"] for r in player_reports),
            "rejected_images": sum(r["rejected_images"] for r in player_reports),
            "uncertain_images": sum(r["uncertain_images"] for r in player_reports),
            "readiness_counts": dict(overall_status),
        },
        "duplicate_summary": dup_payload["summary"],
        "by_gender": by_gender,
        "players": player_reports,
    }
    target = output_path or READINESS_OUTPUT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def get_training_eligible_player_ids(
    min_approved_images: int = 10,
    *,
    manifest_path: Path | None = None,
    decisions_path: Path | None = None,
    duplicate_decisions_path: Path | None = None,
    duplicate_output_path: Path | None = None,
    output_path: Path | None = None,
) -> list[str]:
    """Return ONLY player IDs with >= min approved images and zero unresolved cross-ID conflicts."""
    report = compute_training_readiness(
        min_approved_images=min_approved_images,
        manifest_path=manifest_path,
        decisions_path=decisions_path,
        duplicate_decisions_path=duplicate_decisions_path,
        duplicate_output_path=duplicate_output_path,
        output_path=output_path,
    )
    return [
        p["player_id"]
        for p in report["players"]
        if p["eligible_for_training"] and not p["has_unresolved_duplicate_conflict"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-approved", type=int, default=10)
    args = parser.parse_args()
    data = compute_training_readiness(min_approved_images=args.min_approved)
    print(json.dumps({k: v for k, v in data.items() if k != "players"}, indent=2))


if __name__ == "__main__":
    main()
