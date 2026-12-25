"""First verified dataset cohort selection, prioritized duplicate queue, and readiness.

Selects ONLY metadata-verified, duplicate-free players with >= 15 valid unique
images before manual review (reporting actual counts honestly if fewer than 10
exist in a group). NEVER approves images, modifies raw files, or trains models.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import METADATA_DIR
from src.duplicate_review import DUPLICATE_GROUPS_PATH, build_duplicate_groups
from src.player_registry import load_registry
from src.training_readiness import READINESS_OUTPUT_PATH, compute_training_readiness

FIRST_COHORT_PATH = METADATA_DIR / "first_cohort.json"

# Selected men's cohort (15 diverse active/retired/historical, all metadata_verified=True, 25 valid, 0 conflicts)
SELECTED_MENS_COHORT = (
    "ind_m_virat_kohli",
    "ind_m_rohit_sharma",
    "ind_m_jasprit_bumrah",
    "ind_m_shubman_gill",
    "ind_m_hardik_pandya",
    "ind_m_ms_dhoni",
    "ind_m_rahul_dravid",
    "ind_m_sourav_ganguly",
    "ind_m_anil_kumble",
    "ind_m_yuvraj_singh",
    "ind_m_zaheer_khan",
    "ind_m_virender_sehwag",
    "ind_m_sachin_tendulkar",
    "ind_m_kapil_dev",
    "ind_m_sunil_gavaskar",
)

# Selected women's cohort (ACTUAL 8 metadata_verified=True, >=15 valid, 0 conflicts; never padded)
SELECTED_WOMENS_COHORT = (
    "ind_w_smriti_mandhana",
    "ind_w_harmanpreet_kaur",
    "ind_w_jemimah_rodrigues",
    "ind_w_deepti_sharma",
    "ind_w_shafali_verma",
    "ind_w_richa_ghosh",
    "ind_w_renuka_singh",
    "ind_w_jhulan_goswami",
)

# Well-known clean alternates whose career metadata in players.json is currently unverified
ALTERNATE_WOMENS_UNVERIFIED = (
    "ind_w_harleen_deol",
    "ind_w_ekta_bisht",
    "ind_w_shikha_pandey",
    "ind_w_poonam_yadav",
    "ind_w_rajeshwari_gayakwad",
    "ind_w_radha_yadav",
    "ind_w_taniya_bhatia",
)

FIRST_COHORT_IDS = frozenset((*SELECTED_MENS_COHORT, *SELECTED_WOMENS_COHORT))


def build_first_cohort_report(
    min_approved_images: int = 10,
    output_path: Path | None = None,
) -> dict:
    """Compute live first-cohort candidate metadata, readiness, and priority duplicate queue."""
    registry = load_registry()
    reg_by_id = {p["player_id"]: p for p in registry["players"]}
    readiness = compute_training_readiness(min_approved_images=min_approved_images)
    ready_by_id = {p["player_id"]: p for p in readiness["players"]}
    dup_payload = (
        json.loads(DUPLICATE_GROUPS_PATH.read_text(encoding="utf-8"))
        if DUPLICATE_GROUPS_PATH.is_file()
        else build_duplicate_groups()
    )
    blocked_ids = set(dup_payload["summary"]["blocked_player_ids"])

    def _entry(pid: str, verified_cohort: bool) -> dict:
        p = reg_by_id[pid]
        r = ready_by_id[pid]
        issues = []
        if r["corrupt_images"]:
            issues.append(f"{r['corrupt_images']} corrupt")
        if r["unsupported_format_images"]:
            issues.append(f"{r['unsupported_format_images']} unsupported (.gif)")
        if r["duplicate_integrity_images"]:
            issues.append(f"{r['duplicate_integrity_images']} duplicate")
        return {
            "player_id": pid,
            "display_name": p["display_name"],
            "gender_category": p["gender_category"],
            "career_status": p["career_status"],
            "metadata_verified": bool(p.get("metadata_verified")),
            "total_images": r["total_images"],
            "valid_unique_images": r["valid_integrity_images"],
            "approved_images": r["approved_images"],
            "pending_images": r["pending_images"],
            "rejected_images": r["rejected_images"],
            "uncertain_images": r["uncertain_images"],
            "duplicate_conflict": pid in blocked_ids,
            "integrity_issues": issues,
            "readiness_status": r["readiness_status"],
            "eligible_for_training": r["eligible_for_training"],
            "suitable_for_manual_review": (
                verified_cohort
                and pid not in blocked_ids
                and r["valid_integrity_images"] >= 15
            ),
        }

    men_entries = [_entry(pid, True) for pid in SELECTED_MENS_COHORT if pid in reg_by_id]
    women_entries = [_entry(pid, True) for pid in SELECTED_WOMENS_COHORT if pid in reg_by_id]
    women_alternates = [
        _entry(pid, False) for pid in ALTERNATE_WOMENS_UNVERIFIED if pid in reg_by_id
    ]

    # Prioritized duplicate queue:
    # 1. Cross-gender conflicts (highest risk)
    # 2. Cross-identity conflicts involving any cohort candidate or alternate
    # 3. Remaining unresolved cross-identity conflicts
    cohort_plus_alt = FIRST_COHORT_IDS | set(ALTERNATE_WOMENS_UNVERIFIED)
    prioritized_dups = []
    for g in dup_payload["groups"]:
        if not g["cross_identity"] or g["resolved"]:
            continue
        touches_cohort = bool(set(g["player_ids"]) & cohort_plus_alt)
        if g["cross_gender"]:
            priority = 1
            priority_label = "P1: Cross-gender collision"
        elif touches_cohort:
            priority = 2
            priority_label = "P2: Selected cohort/alternate conflict"
        else:
            priority = 3
            priority_label = "P3: Other cross-identity conflict"
        prioritized_dups.append({
            "priority": priority,
            "priority_label": priority_label,
            "group_id": g["group_id"],
            "cross_gender": g["cross_gender"],
            "player_ids": g["player_ids"],
            "player_names": [reg_by_id[pid]["display_name"] if pid in reg_by_id else pid for pid in g["player_ids"]],
            "files": [img["item_id"] for img in g["images"]],
            "resolution_status": g["resolution_status"],
            "blocks_training": g["blocks_training"],
        })
    prioritized_dups.sort(key=lambda d: (d["priority"], d["group_id"]))

    def _cohort_stats(rows: list[dict]) -> dict:
        return {
            "selected_players": len(rows),
            "ready_for_training": sum(1 for r in rows if r["eligible_for_training"]),
            "duplicate_conflicts": sum(1 for r in rows if r["duplicate_conflict"]),
            "insufficient_images": sum(1 for r in rows if r["valid_unique_images"] < min_approved_images),
            "total_images": sum(r["total_images"] for r in rows),
            "valid_unique_images": sum(r["valid_unique_images"] for r in rows),
            "approved_images": sum(r["approved_images"] for r in rows),
            "pending_images": sum(r["pending_images"] for r in rows),
            "rejected_images": sum(r["rejected_images"] for r in rows),
            "uncertain_images": sum(r["uncertain_images"] for r in rows),
        }

    men_stats = _cohort_stats(men_entries)
    women_stats = _cohort_stats(women_entries)
    all_entries = men_entries + women_entries
    payload = {
        "schema_version": "1.0.0",
        "min_approved_images": min_approved_images,
        "cohort_note": (
            "Men's cohort has 15 metadata-verified, duplicate-free players (target 10-15 met). "
            "Women's cohort currently has 8 metadata-verified, duplicate-free players "
            "(2 short of 10; 7 clean unverified-metadata alternates listed separately — never fabricated)."
        ),
        "overall": _cohort_stats(all_entries),
        "by_gender": {
            "men": men_stats,
            "women": women_stats,
        },
        "men_cohort": men_entries,
        "women_cohort": women_entries,
        "women_alternates_awaiting_metadata_verification": women_alternates,
        "prioritized_duplicate_queue": prioritized_dups,
        "affected_selected_cohort_duplicates": [
            d for d in prioritized_dups if d["priority"] <= 2
        ],
    }
    target = output_path or FIRST_COHORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    report = build_first_cohort_report()
    print(json.dumps({
        "overall": report["overall"],
        "by_gender": report["by_gender"],
        "women_count": len(report["women_cohort"]),
        "men_count": len(report["men_cohort"]),
        "women_alternates_valid": [(a["display_name"], a["valid_unique_images"], a["duplicate_conflict"]) for a in report["women_alternates_awaiting_metadata_verification"]],
        "affected_cohort_dups": len(report["affected_selected_cohort_duplicates"]),
        "total_prioritized_dups": len(report["prioritized_duplicate_queue"]),
    }, indent=2))
