"""FastAPI endpoints for Player Registry, Coverage, Dataset Manager, and Gender Evaluation."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.config import DATA_DIR, METADATA_DIR, REPORTS_DIR
from src.dataset_ingestion import (
    MANIFEST_PATH,
    QUALITY_SUMMARY_PATH,
    load_review_decisions,
    save_batch_review_decisions,
    save_review_decision,
)
from src.duplicate_review import (
    DUPLICATE_GROUPS_PATH,
    build_duplicate_groups,
    read_audit_log,
    resolve_duplicate_group,
)
from src.first_cohort import FIRST_COHORT_IDS, build_first_cohort_report
from src.gender_evaluation import OUTPUT_PATH as GENDER_EVAL_PATH
from src.gender_evaluation import build_gender_evaluation
from src.metadata_review import (
    METADATA_PROPOSALS_PATH,
    NEW_PLAYER_CANDIDATES_PATH,
    ConflictError,
    apply_metadata_proposal,
    compute_proposal_metrics,
    load_metadata_proposals,
    load_new_player_candidates,
)
from src.player_registry import (
    KAGGLE_PLAYER_ROOT,
    find_potential_homonyms,
    load_registry,
    normalize_key,
    register_new_player,
)
from src.training_readiness import compute_training_readiness

Image.MAX_IMAGE_PIXELS = 25_000_000

router = APIRouter(prefix="/api", tags=["registry"])


class RegisterPlayerRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    display_name: str | None = Field(default=None, max_length=120)
    homonym_disambiguator: str | None = Field(default=None, max_length=80)
    gender_category: str = Field(..., pattern="^(men|women|unspecified)$")
    aliases: list[str] = Field(default_factory=list, max_length=10)
    level: str = Field(default="unverified", pattern="^(international|domestic|unverified)$")
    participation_categories: list[str] | None = Field(default=None, max_length=6)
    career_status: str = Field(
        default="unverified", pattern="^(active|retired|historical|emerging|unverified)$"
    )
    career_span: dict[str, Any] | None = None
    metadata_sources: list[dict[str, Any]] | None = None
    playing_role: str = Field(default="unverified", max_length=60)
    batting_style: str = Field(default="unverified", max_length=60)
    bowling_style: str = Field(default="unverified", max_length=60)
    teams: list[str] = Field(default_factory=list, max_length=15)
    competitions: list[str] = Field(default_factory=list, max_length=10)
    notes: str = Field(default="", max_length=500)


class ReviewDecisionRequest(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=200)
    player_id: str = Field(..., min_length=1, max_length=120)
    decision: str = Field(
        ..., pattern="^(Pending|Approved|Rejected|Uncertain|Duplicate|Invalid)$"
    )
    reviewer: str = Field(..., min_length=1, max_length=80)
    notes: str = Field(default="", max_length=400)


class BatchReviewItem(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=200)
    player_id: str = Field(..., min_length=1, max_length=120)


class BatchReviewRequest(BaseModel):
    items: list[BatchReviewItem] = Field(..., min_length=1, max_length=50)
    decision: str = Field(
        ..., pattern="^(Pending|Approved|Rejected|Uncertain|Duplicate|Invalid)$"
    )
    reviewer: str = Field(..., min_length=1, max_length=80)
    notes: str = Field(default="", max_length=400)


class DuplicateResolutionRequest(BaseModel):
    group_id: str = Field(..., min_length=1, max_length=60)
    decision: str = Field(
        ..., pattern="^(same_photo|different_photos|correct_identity|exclude|unresolved)$"
    )
    reviewer: str = Field(..., min_length=1, max_length=80)
    target_item_id: str | None = Field(default=None, max_length=240)
    corrected_player_id: str | None = Field(default=None, max_length=120)
    notes: str = Field(default="", max_length=500)


@router.get("/players")
def list_players(
    q: str = Query(default="", max_length=100),
    gender: str = Query(default="all", pattern="^(all|men|women|unspecified)$"),
    status: str = Query(
        default="all", pattern="^(all|active|retired|historical|emerging|unverified)$"
    ),
    level: str = Query(default="all", pattern="^(all|international|domestic|unverified)$"),
    participation: str = Query(default="all", max_length=40),
    metadata_status: str = Query(default="all", max_length=40),
    eligibility_status: str = Query(default="all", max_length=40),
    model_status: str = Query(default="all", max_length=40),
    review_status: str = Query(default="all", max_length=40),
    limit: int = Query(default=60, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    registry = load_registry()
    players = registry.get("players", [])
    needle = normalize_key(q) if q.strip() else ""

    filtered = []
    for p in players:
        if gender != "all" and p.get("gender_category") != gender:
            continue
        if status != "all" and p.get("career_status") != status:
            continue
        if level != "all" and p.get("level") != level:
            continue
        if participation != "all" and participation not in p.get("participation_categories", []):
            continue
        if metadata_status != "all" and p.get("metadata_status") != metadata_status:
            continue
        if eligibility_status != "all" and p.get("dataset_eligibility_status") != eligibility_status:
            continue
        if model_status != "all" and p.get("model_inclusion_status") != model_status:
            continue
        if review_status != "all" and p.get("review_status") != review_status:
            continue
        if needle:
            keys = [p.get("display_name", ""), p.get("full_name", ""), p.get("player_id", "")]
            keys.extend(p.get("aliases", []))
            if not any(needle in normalize_key(k) for k in keys if k):
                continue
        filtered.append(p)

    return {
        "schema_version": registry.get("schema_version", "1.0.0"),
        "total": len(filtered),
        "limit": limit,
        "offset": offset,
        "items": filtered[offset : offset + limit],
        "potential_homonyms": find_potential_homonyms(players),
        "registry_summary": registry.get("summary", {}),
    }


@router.get("/players/{player_id}")
def get_player(player_id: str) -> dict[str, Any]:
    registry = load_registry()
    for player in registry.get("players", []):
        if player.get("player_id") == player_id:
            return player
    raise HTTPException(status_code=404, detail="Player ID not found in registry.")


@router.post("/players", status_code=201)
def create_player(payload: RegisterPlayerRequest) -> dict[str, Any]:
    try:
        return register_new_player(
            full_name=payload.full_name,
            display_name=payload.display_name,
            homonym_disambiguator=payload.homonym_disambiguator,
            gender_category=payload.gender_category,
            aliases=payload.aliases,
            level=payload.level,
            participation_categories=payload.participation_categories,
            career_status=payload.career_status,
            career_span=payload.career_span,
            metadata_sources=payload.metadata_sources,
            playing_role=payload.playing_role,
            batting_style=payload.batting_style,
            bowling_style=payload.bowling_style,
            teams=payload.teams,
            competitions=payload.competitions,
            notes=payload.notes,
        )
    except ValueError as exc:
        msg = str(exc)
        code = 409 if "already exists" in msg.lower() or "collides" in msg.lower() else 400
        raise HTTPException(status_code=code, detail=msg) from exc


@router.get("/coverage")
def coverage_report() -> dict[str, Any]:
    registry = load_registry()
    return {
        "schema_version": registry.get("schema_version"),
        "min_images_for_training": registry.get("min_images_for_training", 10),
        "duplicate_checks_passed": registry.get("duplicate_checks_passed", True),
        "summary": registry.get("summary", {}),
    }


@router.get("/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    if not QUALITY_SUMMARY_PATH.is_file():
        raise HTTPException(status_code=404, detail="Large-scale dataset audit not generated yet.")
    data = json.loads(QUALITY_SUMMARY_PATH.read_text(encoding="utf-8"))
    # Omit bulky per_folder map in default summary payload to keep API snappy.
    return {k: v for k, v in data.items() if k != "per_folder"}


@router.get("/dataset/review-queue")
def review_queue(
    status: str = Query(default="all", max_length=40),
    gender: str = Query(default="all", pattern="^(all|men|women)$"),
    integrity: str = Query(default="all", max_length=40),
    player_id: str = Query(default="all", max_length=120),
    cohort_only: bool = Query(default=False),
    q: str = Query(default="", max_length=100),
    limit: int = Query(default=40, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise HTTPException(status_code=404, detail="Large-scale manifest not generated yet.")
    decisions = load_review_decisions()
    dup_by_item: dict[str, str] = {}
    if DUPLICATE_GROUPS_PATH.is_file():
        dup_data = json.loads(DUPLICATE_GROUPS_PATH.read_text(encoding="utf-8"))
        for group in dup_data.get("groups", []):
            for img in group.get("images", []):
                dup_by_item[img["item_id"]] = group["group_id"]

    needle = normalize_key(q) if q.strip() else ""
    items = []
    total = 0
    progress_counts = {"Pending": 0, "Approved": 0, "Rejected": 0, "Uncertain": 0}
    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            item_id = row.get("relative_path", "")
            row_pid = row.get("player_id", "")
            if cohort_only and row_pid not in FIRST_COHORT_IDS:
                continue
            override = decisions.get(item_id)
            effective_status = override["decision"] if override else row.get("review_status", "Pending")
            if effective_status in progress_counts:
                progress_counts[effective_status] += 1
            if player_id != "all" and row_pid != player_id:
                continue
            if gender != "all" and row.get("gender_category") != gender:
                continue
            if integrity != "all" and row.get("integrity_status") != integrity:
                continue
            if status != "all" and effective_status != status:
                continue
            if needle:
                name_key = normalize_key(row.get("display_name", ""))
                path_key = normalize_key(item_id)
                if needle not in name_key and needle not in path_key:
                    continue
            if offset <= total < offset + limit:
                items.append({
                    "item_id": item_id,
                    "player_id": row.get("player_id"),
                    "display_name": row.get("display_name"),
                    "gender_category": row.get("gender_category"),
                    "integrity_status": row.get("integrity_status"),
                    "width": int(row["width"]) if row.get("width") else 0,
                    "height": int(row["height"]) if row.get("height") else 0,
                    "extension": row.get("extension"),
                    "source_dataset": row.get("source_dataset"),
                    "license_status": row.get("license_status"),
                    "duplicate_group_id": dup_by_item.get(item_id),
                    "review_status": effective_status,
                    "reviewer": override["reviewer"] if override else "",
                    "reviewed_at_utc": override["reviewed_at_utc"] if override else "",
                    "notes": override["notes"] if override else "",
                })
            total += 1
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "decisions_recorded": len(decisions),
        "progress_counts": progress_counts,
        "items": items,
    }


@router.post("/dataset/review")
def submit_review_decision(payload: ReviewDecisionRequest) -> dict[str, Any]:
    try:
        return save_review_decision(
            item_id=payload.item_id,
            player_id=payload.player_id,
            decision=payload.decision,
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/dataset/review/batch")
def submit_batch_review_decision(payload: BatchReviewRequest) -> dict[str, Any]:
    try:
        saved = save_batch_review_decisions(
            items=[item.model_dump() for item in payload.items],
            decision=payload.decision,
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
        return {"count": len(saved), "decisions": saved}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/dataset/duplicates")
def list_duplicate_groups(
    cross_identity_only: bool = Query(default=False),
    resolution_status: str = Query(default="all", max_length=40),
) -> dict[str, Any]:
    data = (
        json.loads(DUPLICATE_GROUPS_PATH.read_text(encoding="utf-8"))
        if DUPLICATE_GROUPS_PATH.is_file()
        else build_duplicate_groups()
    )
    groups = data.get("groups", [])
    if cross_identity_only:
        groups = [g for g in groups if g.get("cross_identity")]
    if resolution_status != "all":
        groups = [g for g in groups if g.get("resolution_status") == resolution_status]
    return {"summary": data.get("summary", {}), "total": len(groups), "groups": groups}


@router.post("/dataset/duplicates/resolve")
def resolve_duplicate(payload: DuplicateResolutionRequest) -> dict[str, Any]:
    try:
        return resolve_duplicate_group(
            group_id=payload.group_id,
            decision=payload.decision,
            reviewer=payload.reviewer,
            target_item_id=payload.target_item_id,
            corrected_player_id=payload.corrected_player_id,
            notes=payload.notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/dataset/image")
def preview_dataset_image(
    item_id: str = Query(..., min_length=1, max_length=240),
    thumb: bool = Query(default=True),
) -> Response:
    """Serve a read-only local dataset thumbnail with strict root containment."""
    root = KAGGLE_PLAYER_ROOT.resolve()
    rel = Path(item_id)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=400, detail="Invalid image identifier.")
    target = (root / rel).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Dataset image not found.")
    try:
        with Image.open(target) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            if thumb:
                img.thumbnail((280, 280), Image.Resampling.LANCZOS)
            else:
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
            return Response(
                content=buf.getvalue(),
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=300"},
            )
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=422, detail="Image cannot be safely previewed.") from exc


@router.get("/dataset/readiness")
def training_readiness(
    min_approved: int = Query(default=10, ge=1, le=100),
    status: str = Query(default="all", max_length=40),
    gender: str = Query(default="all", pattern="^(all|men|women)$"),
) -> dict[str, Any]:
    data = compute_training_readiness(min_approved_images=min_approved)
    players = data.get("players", [])
    if gender != "all":
        players = [p for p in players if p.get("gender_category") == gender]
    if status != "all":
        players = [p for p in players if p.get("readiness_status") == status]
    return {
        "min_approved_images": data["min_approved_images"],
        "overall": data["overall"],
        "duplicate_summary": data["duplicate_summary"],
        "by_gender": data["by_gender"],
        "total_filtered_players": len(players),
        "players": players,
    }


@router.get("/dataset/cohort")
def get_first_cohort(min_approved: int = Query(default=10, ge=1, le=50)) -> dict[str, Any]:
    return build_first_cohort_report(min_approved_images=min_approved)


@router.get("/dataset/audit-log")
def get_audit_log(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    events = read_audit_log(limit=limit)
    return {"count": len(events), "events": events}


@router.get("/evaluation/gender")
def gender_evaluation() -> dict[str, Any]:
    data = (
        json.loads(GENDER_EVAL_PATH.read_text(encoding="utf-8"))
        if GENDER_EVAL_PATH.is_file()
        else build_gender_evaluation()
    )
    arch_path = REPORTS_DIR / "evaluation_extended" / "architecture_scale_benchmark.json"
    arch = json.loads(arch_path.read_text(encoding="utf-8")) if arch_path.is_file() else None
    return {
        **data,
        "architecture_scale_benchmark": arch,
    }


class MetadataReviewDecisionRequest(BaseModel):
    decision: str = Field(
        ...,
        pattern="^(approve_all|approve_selected|partially_verified|conflicting_sources|reject|unresolved)$",
    )
    reviewer: str = Field(..., min_length=1, max_length=80)
    selected_fields: list[str] | None = Field(default=None, max_length=20)
    notes: str = Field(default="", max_length=500)
    expected_record_version: int | None = Field(default=None, ge=1)


_CURRENT_SNAPSHOT_FIELDS = (
    "player_id",
    "full_name",
    "display_name",
    "aliases",
    "gender_category",
    "level",
    "participation_categories",
    "career_status",
    "career_span",
    "playing_role",
    "batting_style",
    "bowling_style",
    "teams",
    "competitions",
    "notes",
    "metadata_status",
    "metadata_verified",
    "image_review_status",
    "dataset_eligibility_status",
    "record_version",
    "metadata_sources",
    "audit_history",
)


@router.get("/registry/metadata-proposals")
def list_metadata_proposals(
    q: str = Query(default="", max_length=100),
    verification_status: str = Query(default="all", max_length=40),
    decision: str = Query(default="all", max_length=40),
    gender: str = Query(default="all", pattern="^(all|men|women)$"),
    has_source_url: str = Query(default="all", pattern="^(all|yes|no)$"),
    has_conflicts: str = Query(default="all", pattern="^(all|yes|no)$"),
    sort: str = Query(default="priority", pattern="^(priority|name)$"),
) -> dict[str, Any]:
    data = load_metadata_proposals(METADATA_PROPOSALS_PATH)
    all_proposals = data.get("proposals", [])
    metrics = compute_proposal_metrics(all_proposals)

    registry = load_registry()
    players_by_id = {p.get("player_id"): p for p in registry.get("players", [])}

    needle = normalize_key(q) if q.strip() else ""
    filtered: list[dict[str, Any]] = []
    for item in all_proposals:
        if verification_status != "all" and item.get("verification_status") != verification_status:
            continue
        if decision != "all" and item.get("decision") != decision:
            continue
        if gender != "all" and item.get("gender_category") != gender:
            continue
        item_has_url = any(bool(src.get("source_url")) for src in item.get("sources") or [])
        if has_source_url == "yes" and not item_has_url:
            continue
        if has_source_url == "no" and item_has_url:
            continue
        item_has_conflict = bool(item.get("conflicts"))
        if has_conflicts == "yes" and not item_has_conflict:
            continue
        if has_conflicts == "no" and item_has_conflict:
            continue
        if needle:
            name_key = normalize_key(item.get("display_name", ""))
            pid_key = normalize_key(item.get("player_id", ""))
            if needle not in name_key and needle not in pid_key:
                continue

        player = players_by_id.get(item.get("player_id"))
        current_record = (
            {field: player.get(field) for field in _CURRENT_SNAPSHOT_FIELDS if field in player}
            if player
            else None
        )
        enriched = dict(item)
        enriched["has_direct_source_url"] = item_has_url
        enriched["current_record"] = current_record
        filtered.append(enriched)

    def _priority_key(item: dict[str, Any]) -> tuple[int, int, str]:
        dec = item.get("decision", "pending_human_approval")
        dec_rank = 0 if dec == "pending_human_approval" else (1 if dec == "unresolved" else 2)
        group_rank = 0 if item.get("priority_group") == "women_first_cohort_alternate" else 1
        return (dec_rank, group_rank, str(item.get("display_name", "")).lower())

    if sort == "name":
        filtered.sort(key=lambda item: str(item.get("display_name", "")).lower())
    else:
        filtered.sort(key=_priority_key)

    return {
        "schema_version": data.get("schema_version", "1.0.0"),
        "summary": data.get("summary", {}),
        "metrics": metrics,
        "total": len(filtered),
        "items": filtered,
    }


@router.post("/registry/metadata-proposals/{player_id}/review")
def review_metadata_proposal(
    player_id: str, payload: MetadataReviewDecisionRequest
) -> dict[str, Any]:
    try:
        return apply_metadata_proposal(
            player_id=player_id,
            decision=payload.decision,
            reviewer=payload.reviewer,
            selected_fields=payload.selected_fields,
            notes=payload.notes,
            expected_record_version=payload.expected_record_version,
            proposals_path=METADATA_PROPOSALS_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/registry/candidates")
def list_new_player_candidates(
    gender: str = Query(default="all", pattern="^(all|men|women)$"),
    approval_status: str = Query(default="all", max_length=40),
) -> dict[str, Any]:
    data = load_new_player_candidates(NEW_PLAYER_CANDIDATES_PATH)
    items = data.get("candidates", [])
    if gender != "all":
        items = [c for c in items if c.get("gender_category") == gender]
    if approval_status != "all":
        items = [c for c in items if c.get("approval_status") == approval_status]
    return {
        "schema_version": data.get("schema_version", "1.0.0"),
        "summary": data.get("summary", {}),
        "total": len(items),
        "items": items,
    }
