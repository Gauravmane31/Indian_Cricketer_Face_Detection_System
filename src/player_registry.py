"""Extensible, ID-based Indian Cricketer Registry (men's & women's).

Uses stable unique IDs rather than display names, prevents duplicate identities
across spelling differences/initials/aliases, and marks any unverified player
metadata explicitly instead of fabricating facts.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from src.config import CLASS_NAMES, DATA_DIR, PROJECT_ROOT
from src.registry_schema import (
    REGISTRY_SCHEMA_VERSION,
    enrich_record_to_v2,
    validate_registry_v2,
)

REGISTRY_DIR = DATA_DIR / "registry"
REGISTRY_PATH = REGISTRY_DIR / "players.json"
REGISTRY_BACKUP_PATH = REGISTRY_DIR / "backups" / "players_v1_0_0_backup.json"
KAGGLE_PLAYER_ROOT = DATA_DIR / "downloads" / "indian-cricketers-dataset" / "indian cricketer"

GenderCategory = Literal["men", "women", "unspecified"]
CareerStatus = Literal["active", "retired", "historical", "emerging", "unverified"]
LevelCategory = Literal["international", "domestic", "unverified"]
ReviewStatus = Literal["Pending", "Approved", "Rejected", "Uncertain", "Duplicate", "Invalid"]
ModelInclusionStatus = Literal[
    "included_v1",
    "unknown_calibration",
    "unknown_test",
    "registered_not_trained",
    "awaiting_images",
    "insufficient_data",
    "excluded",
]

# Verified metadata overrides ONLY for well-established facts; everything else stays "unverified".
_VERIFIED_CAREER_PROFILES: dict[str, dict] = {
    "Virat Kohli": {
        "career_status": "active",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Royal Challengers Bengaluru", "Delhi"],
    },
    "Rohit Sharma": {
        "career_status": "active",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Mumbai Indians", "Mumbai"],
    },
    "Jasprit Bumrah": {
        "career_status": "active",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_fast",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Mumbai Indians", "Gujarat"],
    },
    "Shubman Gill": {
        "career_status": "active",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Gujarat Titans", "Punjab"],
    },
    "Hardik Pandya": {
        "career_status": "active",
        "level": "international",
        "playing_role": "all_rounder",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium_fast",
        "competitions": ["ODI", "T20I", "IPL"],
        "teams": ["India", "Mumbai Indians", "Baroda"],
    },
    "Smriti Mandhana": {
        "career_status": "active",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "left_hand_bat",
        "bowling_style": "right_arm_medium",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "Royal Challengers Bengaluru Women", "Maharashtra"],
    },
    "Harmanpreet Kaur": {
        "career_status": "active",
        "level": "international",
        "playing_role": "all_rounder",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "Mumbai Indians Women", "Punjab"],
    },
    "Jemimah Rodrigues": {
        "career_status": "active",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "Delhi Capitals Women", "Mumbai"],
    },
    "Deepti Sharma": {
        "career_status": "active",
        "level": "international",
        "playing_role": "all_rounder",
        "batting_style": "left_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "UP Warriorz", "Bengal"],
    },
    "Shafali Verma": {
        "career_status": "active",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "Delhi Capitals Women", "Haryana"],
    },
    "Richa Ghosh": {
        "career_status": "active",
        "level": "international",
        "playing_role": "wicketkeeper_batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "unverified",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "Royal Challengers Bengaluru Women", "Bengal"],
    },
    "Jhulan Goswami": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium_fast",
        "competitions": ["Test", "ODI", "T20I"],
        "teams": ["India Women", "Bengal"],
    },
    "Renuka Singh": {
        "career_status": "active",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium_fast",
        "competitions": ["Test", "ODI", "T20I", "WPL"],
        "teams": ["India Women", "Royal Challengers Bengaluru Women", "Himachal Pradesh"],
    },
    "Sachin Tendulkar": {
        "career_status": "historical",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_legbreak_offbreak",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Mumbai Indians", "Mumbai"],
    },
    "MS Dhoni": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "wicketkeeper_batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Chennai Super Kings", "Jharkhand"],
        "extra_aliases": ["M.S. Dhoni", "Mahendra Singh Dhoni", "M S Dhoni"],
    },
    "Kapil Dev": {
        "career_status": "historical",
        "level": "international",
        "playing_role": "all_rounder",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_fast_medium",
        "competitions": ["Test", "ODI"],
        "teams": ["India", "Haryana"],
    },
    "Sunil Gavaskar": {
        "career_status": "historical",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium",
        "competitions": ["Test", "ODI"],
        "teams": ["India", "Mumbai"],
    },
    "Rahul Dravid": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Karnataka"],
    },
    "Sourav Ganguly": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "left_hand_bat",
        "bowling_style": "right_arm_medium",
        "competitions": ["Test", "ODI", "IPL"],
        "teams": ["India", "Bengal"],
    },
    "Anil Kumble": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_legbreak",
        "competitions": ["Test", "ODI", "IPL"],
        "teams": ["India", "Karnataka"],
    },
    "Yuvraj Singh": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "all_rounder",
        "batting_style": "left_hand_bat",
        "bowling_style": "slow_left_arm_orthodox",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Punjab"],
    },
    "Zaheer Khan": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "left_arm_fast_medium",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Mumbai"],
    },
    "Virender Sehwag": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Delhi"],
    },
    "Harbhajan Singh": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Punjab"],
    },
    "Ashish Nehra": {
        "career_status": "retired",
        "level": "international",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "left_arm_medium_fast",
        "competitions": ["Test", "ODI", "T20I", "IPL"],
        "teams": ["India", "Delhi"],
    },
}

# Verified women's Indian cricket folder names present in the local Kaggle download.
WOMEN_DATASET_FOLDERS = frozenset({
    "Amita Sharma", "Amrita Pratapsinh Shinde", "Anagha Deshpande", "Archana Das",
    "Arundhati Kirkire", "Asha Rawat", "Babita Mandlik", "Beas Sarkar",
    "Bindeshwari Goyal", "Challuru Prathyusha", "Dayalan Hemalatha", "Deepti Sharma",
    "Devika Palshikar", "Devika Vaidya", "Diana David", "Ekta Bisht",
    "Gouher Sultana", "Harleen Deol", "Harmanpreet Kaur", "Jaya Sharma",
    "Jemimah Rodrigues", "Jhulan Goswami", "Karu Jain", "Kavita Roy",
    "Madhuri Mehta", "Mamata Kanojia", "Mansi Joshi", "Meghna Singh",
    "Mona Meshram", "Monica Patel", "Monica Sumra", "Neha Tanwar",
    "Nidhi Buley", "Niranjana Nagarajan", "Nooshin Al Khadeer", "Nuzhat Parween",
    "Pooja Vastrakar", "Poonam Raut", "Poonam Yadav", "Preeti Bose",
    "Preeti Dimri", "Priya Punia", "Priyanka Roy", "Radha Yadav",
    "Rajeshwari Gayakwad", "Rajeshwari Goyal", "Rasanara Parwin", "Ravi Kalpana",
    "Reema Malhotra", "Renuka Singh", "Richa Ghosh", "Ritu Dhrub",
    "Rumeli Dhar", "Sabbhineni Meghana", "Samantha Lobatto", "Seema Pujare",
    "Shafali Verma", "Shikha Pandey", "Shilpa Gupta", "Shubhlakshmi Sharma",
    "Simran Bahadur", "Smriti Mandhana", "Sneh Rana", "Sneha Deepthi",
    "Snehal Pradhan", "Soni Yadav", "Soniya Dabir", "Sravanthi Naidu",
    "Sukanya Parida", "Sulakshana Naik", "Sunetra Paranjpe", "Sushma Verma",
    "Swagatika Rath", "Taniya Bhatia", "Thirush Kamini", "Varsha Raffel",
    "Veda Krishnamurthy", "Vellaswamy Vanitha", "Yastika Bhatia",
})

# Unknown splits from preserved v1 evaluation.
UNKNOWN_CALIBRATION_FOLDERS = frozenset({
    "Ajinkya Rahane", "Gautam Gambhir", "Ravindra Jadeja", "Shikhar Dhawan", "Suryakumar Yadav",
})
UNKNOWN_TEST_FOLDERS = frozenset({
    "Dinesh Karthik", "Ishan Kishan", "KL Rahul", "Rishabh Pant", "Suresh Raina",
})

# Optional placeholder registrations for notable emerging/domestic players awaiting authorized images
# (explicitly marked awaiting_images with 0 images).
ADDITIONAL_AWAITING_IMAGE_PLAYERS: tuple[dict, ...] = (
    {
        "full_name": "Yashasvi Jaiswal",
        "display_name": "Yashasvi Jaiswal",
        "gender_category": "men",
        "level": "international",
        "career_status": "emerging",
        "playing_role": "batter",
        "batting_style": "left_hand_bat",
        "bowling_style": "right_arm_legbreak",
        "competitions": ["Test", "T20I", "IPL"],
        "teams": ["India", "Rajasthan Royals", "Mumbai"],
    },
    {
        "full_name": "Shreyanka Patil",
        "display_name": "Shreyanka Patil",
        "gender_category": "women",
        "level": "international",
        "career_status": "emerging",
        "playing_role": "all_rounder",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["ODI", "T20I", "WPL"],
        "teams": ["India Women", "Royal Challengers Bengaluru Women", "Karnataka"],
    },
    {
        "full_name": "Arundhati Reddy",
        "display_name": "Arundhati Reddy",
        "gender_category": "women",
        "level": "international",
        "career_status": "active",
        "playing_role": "bowler",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_medium_fast",
        "competitions": ["ODI", "T20I", "WPL"],
        "teams": ["India Women", "Delhi Capitals Women", "Kerala"],
    },
    {
        "full_name": "Rinku Singh",
        "display_name": "Rinku Singh",
        "gender_category": "men",
        "level": "international",
        "career_status": "emerging",
        "playing_role": "batter",
        "batting_style": "left_hand_bat",
        "bowling_style": "right_arm_offbreak",
        "competitions": ["ODI", "T20I", "IPL"],
        "teams": ["India", "Kolkata Knight Riders", "Uttar Pradesh"],
    },
    {
        "full_name": "Mithali Raj",
        "display_name": "Mithali Raj",
        "gender_category": "women",
        "level": "international",
        "career_status": "retired",
        "playing_role": "batter",
        "batting_style": "right_hand_bat",
        "bowling_style": "right_arm_legbreak",
        "competitions": ["Test", "ODI", "T20I"],
        "teams": ["India Women", "Railways"],
    },
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".jfif", ".gif", ".webp", ".tif", ".tiff"}


def normalize_key(value: str) -> str:
    """Canonical comparison key ignoring punctuation, case, spaces, and trailing digits."""
    stripped = re.sub(r"\d+$", "", value.strip())
    return re.sub(r"[^a-z0-9]", "", stripped.casefold())


def clean_display_name(folder_name: str) -> str:
    """Strip dataset folder numeric suffixes (e.g., 'M.S. Dhoni1' -> 'MS Dhoni')."""
    cleaned = re.sub(r"\d+$", "", folder_name).strip()
    if cleaned == "M.S. Dhoni":
        return "MS Dhoni"
    return cleaned


def make_player_id(
    full_name: str,
    gender_category: str,
    homonym_disambiguator: str | None = None,
) -> str:
    prefix = "ind_w" if gender_category == "women" else ("ind_m" if gender_category == "men" else "ind_u")
    slug = re.sub(r"[^a-z0-9]+", "_", full_name.casefold()).strip("_")
    if homonym_disambiguator and homonym_disambiguator.strip():
        disamb = re.sub(r"[^a-z0-9]+", "_", homonym_disambiguator.casefold()).strip("_")
        return f"{prefix}_{slug}__{disamb}"
    return f"{prefix}_{slug}"


@dataclass
class PlayerRecord:
    player_id: str
    full_name: str
    display_name: str
    aliases: list[str]
    gender_category: str
    level: str
    career_status: str
    playing_role: str
    batting_style: str
    bowling_style: str
    teams: list[str]
    competitions: list[str]
    source_folder: str | None
    source_dataset: str
    license_status: str
    raw_image_count: int
    valid_face_crop_count: int
    unique_image_count: int
    review_status: str
    model_inclusion_status: str
    metadata_verified: bool
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def find_duplicate_identities(players: list[dict]) -> list[dict]:
    """Detect hard ID/record duplicates and alias collisions while allowing homonyms.

    Two distinct players MAY share the same normalized name when BOTH carry
    distinct, non-empty `homonym_disambiguator` values. Those cases are returned
    separately by `find_potential_homonyms()` for human awareness instead of
    blocking coexistence.
    """
    by_id: dict[str, list[str]] = {}
    by_key_entries: dict[str, list[dict]] = {}
    for player in players:
        pid = player["player_id"]
        by_id.setdefault(pid, []).append(player["display_name"])
        disamb = (player.get("homonym_disambiguator") or "").strip().casefold()
        keys = {normalize_key(player["full_name"]), normalize_key(player["display_name"])}
        for alias in player.get("aliases", []):
            if alias:
                keys.add(normalize_key(alias))
        for key in keys:
            if key:
                by_key_entries.setdefault(key, []).append(
                    {"player_id": pid, "disambiguator": disamb}
                )

    duplicates: list[dict] = []
    for pid, names in by_id.items():
        if len(names) > 1:
            duplicates.append({"type": "duplicate_player_id", "key": pid, "player_ids": [pid]})

    for key, entries in by_key_entries.items():
        distinct_pids = sorted({e["player_id"] for e in entries})
        if len(distinct_pids) <= 1:
            continue
        # Deduplicate per player_id
        disamb_by_pid = {e["player_id"]: e["disambiguator"] for e in entries}
        disamb_values = list(disamb_by_pid.values())
        if all(disamb_values) and len(set(disamb_values)) == len(disamb_values):
            # Distinct non-empty homonym disambiguators -> allowed to coexist!
            continue
        # Either missing disambiguator(s) or identical disambiguator -> blocking collision.
        collision_type = (
            "exact_duplicate_record"
            if len(set(disamb_values)) == 1 and disamb_values[0] != ""
            else "alias_or_name_collision"
        )
        duplicates.append({
            "type": collision_type,
            "key": key,
            "player_ids": distinct_pids,
        })
    return duplicates


def find_potential_homonyms(players: list[dict]) -> list[dict]:
    """Identify distinct players sharing a normalized name via distinct disambiguators."""
    by_key: dict[str, set[str]] = {}
    for player in players:
        key = normalize_key(player.get("display_name") or player.get("full_name", ""))
        if key:
            by_key.setdefault(key, set()).add(player["player_id"])
    return [
        {"normalized_name": key, "player_ids": sorted(pids)}
        for key, pids in sorted(by_key.items())
        if len(pids) > 1
    ]


def _load_v1_valid_counts() -> dict[str, int]:
    summary_path = DATA_DIR / "metadata" / "dataset_summary.json"
    if not summary_path.is_file():
        return {}
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        k: int(v) for k, v in data.get("processed_images_per_class", {}).items() if k != "unknown"
    }


def build_registry(
    kaggle_root: Path = KAGGLE_PLAYER_ROOT,
    output_path: Path = REGISTRY_PATH,
    min_images_for_training: int = 10,
) -> dict:
    """Build the centralized player registry from actual local dataset folders + awaiting-image records."""
    v1_valid_counts = _load_v1_valid_counts()
    v1_class_by_norm = {normalize_key(c.replace("_", " ")): c for c in CLASS_NAMES}

    # Load large-scale audit counts if already computed.
    audit_path = DATA_DIR / "metadata" / "large_scale_quality_summary.json"
    audit_by_folder: dict[str, dict] = {}
    if audit_path.is_file():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_by_folder = audit_data.get("per_folder", {})

    players: list[PlayerRecord] = []
    if kaggle_root.is_dir():
        folders = sorted(
            (p for p in kaggle_root.iterdir() if p.is_dir()),
            key=lambda p: p.name.casefold(),
        )
        for folder in folders:
            folder_name = folder.name
            display_name = clean_display_name(folder_name)
            gender = "women" if folder_name in WOMEN_DATASET_FOLDERS else "men"
            player_id = make_player_id(display_name, gender)
            raw_count = sum(
                1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
            norm = normalize_key(display_name)
            v1_class = v1_class_by_norm.get(norm)
            audit_info = audit_by_folder.get(folder_name, {})
            valid_count = int(
                audit_info.get("valid_face_crops", v1_valid_counts.get(v1_class, 0) if v1_class else 0)
            )
            unique_count = int(audit_info.get("unique_images", raw_count))

            if v1_class:
                inclusion = "included_v1"
            elif folder_name in UNKNOWN_CALIBRATION_FOLDERS:
                inclusion = "unknown_calibration"
            elif folder_name in UNKNOWN_TEST_FOLDERS:
                inclusion = "unknown_test"
            elif raw_count < min_images_for_training:
                inclusion = "insufficient_data"
            else:
                inclusion = "registered_not_trained"

            profile = _VERIFIED_CAREER_PROFILES.get(display_name, {})
            aliases = [folder_name] if folder_name != display_name else []
            for extra in profile.get("extra_aliases", []):
                if extra not in aliases and extra != display_name:
                    aliases.append(extra)

            players.append(
                PlayerRecord(
                    player_id=player_id,
                    full_name=display_name,
                    display_name=display_name,
                    aliases=aliases,
                    gender_category=gender,
                    level=profile.get("level", "international" if gender == "women" else "unverified"),
                    career_status=profile.get("career_status", "unverified"),
                    playing_role=profile.get("playing_role", "unverified"),
                    batting_style=profile.get("batting_style", "unverified"),
                    bowling_style=profile.get("bowling_style", "unverified"),
                    teams=list(profile.get("teams", [])),
                    competitions=list(profile.get("competitions", [])),
                    source_folder=folder_name,
                    source_dataset="kaggle:aviratgupta/indian-cricketers-dataset",
                    license_status="cc0_declared_unverified_third_party_rights",
                    raw_image_count=raw_count,
                    valid_face_crop_count=valid_count,
                    unique_image_count=unique_count,
                    review_status="Pending",
                    model_inclusion_status=inclusion,
                    metadata_verified=bool(profile),
                    notes=(
                        "Included in preserved v1 FaceNet+SVM model (labels still Pending human review)."
                        if inclusion == "included_v1"
                        else (
                            "Below minimum raw image threshold for training."
                            if inclusion == "insufficient_data"
                            else ""
                        )
                    ),
                )
            )

    existing_keys = {normalize_key(p.display_name) for p in players}
    for extra in ADDITIONAL_AWAITING_IMAGE_PLAYERS:
        if normalize_key(extra["display_name"]) in existing_keys:
            continue
        pid = make_player_id(extra["display_name"], extra["gender_category"])
        players.append(
            PlayerRecord(
                player_id=pid,
                full_name=extra["full_name"],
                display_name=extra["display_name"],
                aliases=[],
                gender_category=extra["gender_category"],
                level=extra["level"],
                career_status=extra["career_status"],
                playing_role=extra["playing_role"],
                batting_style=extra["batting_style"],
                bowling_style=extra["bowling_style"],
                teams=list(extra.get("teams", [])),
                competitions=list(extra.get("competitions", [])),
                source_folder=None,
                source_dataset="none_awaiting_authorized_source",
                license_status="not_applicable_no_images",
                raw_image_count=0,
                valid_face_crop_count=0,
                unique_image_count=0,
                review_status="Pending",
                model_inclusion_status="awaiting_images",
                metadata_verified=True,
                notes="Registered identity awaiting authorized, openly licensed photographs.",
            )
        )

    player_dicts = [p.to_dict() for p in players]
    duplicates = find_duplicate_identities(player_dicts)
    if duplicates:
        raise ValueError(f"Duplicate identities detected in player registry: {duplicates}")

    summary = compute_coverage_summary(player_dicts)
    payload = {
        "schema_version": "1.0.0",
        "min_images_for_training": min_images_for_training,
        "summary": summary,
        "duplicate_checks_passed": len(duplicates) == 0,
        "players": player_dicts,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def compute_coverage_summary(players: list[dict]) -> dict:
    gender_counts = Counter(p["gender_category"] for p in players)
    inclusion_counts = Counter(p["model_inclusion_status"] for p in players)
    review_counts = Counter(p["review_status"] for p in players)
    career_counts = Counter(p["career_status"] for p in players)
    level_counts = Counter(p["level"] for p in players)
    by_gender = {}
    for g in ("men", "women"):
        group = [p for p in players if p["gender_category"] == g]
        by_gender[g] = {
            "registered": len(group),
            "with_images": sum(1 for p in group if p["raw_image_count"] > 0),
            "awaiting_images": sum(1 for p in group if p["model_inclusion_status"] == "awaiting_images"),
            "insufficient_data": sum(1 for p in group if p["model_inclusion_status"] == "insufficient_data"),
            "included_in_v1_model": sum(1 for p in group if p["model_inclusion_status"] == "included_v1"),
            "raw_images": sum(int(p["raw_image_count"]) for p in group),
            "unique_images": sum(int(p["unique_image_count"]) for p in group),
            "valid_face_crops_audited": sum(int(p["valid_face_crop_count"]) for p in group),
        }
    return {
        "total_registered": len(players),
        "by_gender": by_gender,
        "gender_counts": dict(gender_counts),
        "model_inclusion_counts": dict(inclusion_counts),
        "review_status_counts": dict(review_counts),
        "career_status_counts": dict(career_counts),
        "level_counts": dict(level_counts),
        "total_raw_images": sum(int(p["raw_image_count"]) for p in players),
        "total_unique_images": sum(int(p["unique_image_count"]) for p in players),
    }


def load_registry(path: Path = REGISTRY_PATH) -> dict:
    if not path.is_file():
        return build_registry(output_path=path)
    return json.loads(path.read_text(encoding="utf-8"))


def register_new_player(
    full_name: str,
    gender_category: str,
    *,
    display_name: str | None = None,
    homonym_disambiguator: str | None = None,
    aliases: list[str] | None = None,
    level: str = "unverified",
    career_status: str = "unverified",
    participation_categories: list[str] | None = None,
    career_span: dict | None = None,
    metadata_sources: list[dict] | None = None,
    playing_role: str = "unverified",
    batting_style: str = "unverified",
    bowling_style: str = "unverified",
    teams: list[str] | None = None,
    competitions: list[str] | None = None,
    notes: str = "",
    path: Path = REGISTRY_PATH,
) -> dict:
    """Safely add a new player after checking for duplicate IDs/names/aliases.

    Allows two distinct players to share the same normalized name ONLY when each
    provides a distinct non-empty `homonym_disambiguator`.
    """
    cleaned_full = full_name.strip()
    cleaned_display = (display_name or cleaned_full).strip()
    cleaned_disamb = (
        homonym_disambiguator.strip() if homonym_disambiguator and homonym_disambiguator.strip() else None
    )
    if not cleaned_full:
        raise ValueError("Player full_name is required.")
    if gender_category not in {"men", "women", "unspecified"}:
        raise ValueError("gender_category must be 'men', 'women', or 'unspecified'.")

    registry = load_registry(path)
    candidate_id = make_player_id(cleaned_display, gender_category, cleaned_disamb)
    base_candidate = PlayerRecord(
        player_id=candidate_id,
        full_name=cleaned_full,
        display_name=cleaned_display,
        aliases=sorted({a.strip() for a in (aliases or []) if a.strip()}),
        gender_category=gender_category,
        level=level,
        career_status=career_status,
        playing_role=playing_role,
        batting_style=batting_style,
        bowling_style=bowling_style,
        teams=list(teams or []),
        competitions=list(competitions or []),
        source_folder=None,
        source_dataset="manual_registration",
        license_status="not_applicable_no_images",
        raw_image_count=0,
        valid_face_crop_count=0,
        unique_image_count=0,
        review_status="Pending",
        model_inclusion_status="awaiting_images",
        metadata_verified=False,
        notes=notes,
    ).to_dict()

    if registry.get("schema_version") == REGISTRY_SCHEMA_VERSION:
        base_candidate["homonym_disambiguator"] = cleaned_disamb
        if participation_categories is not None:
            base_candidate["participation_categories"] = list(participation_categories)
        if career_span is not None:
            base_candidate["career_span"] = dict(career_span)
        if metadata_sources is not None:
            base_candidate["metadata_sources"] = list(metadata_sources)
        candidate = enrich_record_to_v2(base_candidate)
        candidate["metadata_status"] = "candidate"
        candidate["audit_history"] = [
            {
                "event_type": "player_registered",
                "actor_type": "manual_registration",
                "actor": "registry_api_or_cli",
                "from_version": 0,
                "to_version": 1,
                "timestamp_utc": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(),
                "summary": "New candidate player registered (metadata and images unverified).",
            }
        ]
    else:
        candidate = base_candidate
        candidate["homonym_disambiguator"] = cleaned_disamb

    duplicates = find_duplicate_identities([*registry["players"], candidate])
    if duplicates:
        raise ValueError(f"Player already exists or collides with existing alias: {duplicates}")

    registry["players"].append(candidate)
    if registry.get("schema_version") == REGISTRY_SCHEMA_VERSION:
        validate_registry_v2(registry)
    registry["summary"] = compute_coverage_summary(registry["players"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return candidate


if __name__ == "__main__":
    data = build_registry()
    print(json.dumps(data["summary"], indent=2))
