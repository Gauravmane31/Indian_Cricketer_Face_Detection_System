"""Human-in-the-loop metadata verification & new player candidate review workflow (Phase 2.4).

Strictly separates researched metadata proposals and missing-player candidates from
the production registry (`data/registry/players.json`). No proposal is auto-applied
and no candidate is auto-inserted without an explicit human reviewer decision.

Safeguards:
- Never modifies image_review_status, dataset_eligibility_status, index_status,
  evaluation_status, raw_image_count, provenance, or license_status.
- Never overwrites verified metadata fields with weaker source tiers.
- Never fabricates reviewer identities, career spans, or source URLs.
- Validates schema v2.0.0, career_span bounds, source tiers, and homonym safety.
- Uses atomic JSON writes (temp file + fsync + os.replace).
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DATA_DIR
from src.player_registry import (
    REGISTRY_PATH,
    compute_coverage_summary,
    find_duplicate_identities,
    find_potential_homonyms,
    load_registry,
    make_player_id,
    normalize_key,
    register_new_player,
)
from src.registry_schema import (
    PARTICIPATION_CATEGORIES,
    REGISTRY_SCHEMA_VERSION,
    validate_registry_v2,
)

METADATA_PROPOSALS_PATH = DATA_DIR / "registry" / "metadata_proposals.json"
NEW_PLAYER_CANDIDATES_PATH = DATA_DIR / "registry" / "new_player_candidates.json"

VERIFICATION_STATUSES = (
    "verified",
    "partially_verified",
    "unverified",
    "conflicting_sources",
    "insufficient_evidence",
)

REVIEWER_DECISIONS = (
    "approve_all",
    "approve_selected",
    "partially_verified",
    "conflicting_sources",
    "reject",
    "unresolved",
)

# Fields that metadata review is allowed to update (NEVER image/eligibility/model fields).
ALLOWED_METADATA_FIELDS = frozenset({
    "full_name",
    "display_name",
    "aliases",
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
})

# Lower number = stronger authority (Tier 1 official > Tier 2 reputable DB > Tier 3 news/supplementary).
VALID_SOURCE_TIERS = (1, 2, 3)


class ConflictError(ValueError):
    """Raised on stale record versions or duplicate review submissions (HTTP 409)."""


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    serialized = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, serialized)


def compute_proposal_metrics(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute live overview metrics strictly from actual proposal entries."""
    by_verification: dict[str, int] = {s: 0 for s in VERIFICATION_STATUSES}
    by_decision: dict[str, int] = {}
    with_direct_url = 0
    without_direct_url = 0
    with_conflicts = 0
    pending_count = 0

    for item in proposals:
        vs = str(item.get("verification_status", "unverified"))
        by_verification[vs] = by_verification.get(vs, 0) + 1
        dec = str(item.get("decision", "pending_human_approval"))
        by_decision[dec] = by_decision.get(dec, 0) + 1
        if dec in {"pending_human_approval", "unresolved"}:
            pending_count += 1
        sources = item.get("sources") or []
        if any(bool(src.get("source_url")) for src in sources):
            with_direct_url += 1
        else:
            without_direct_url += 1
        if item.get("conflicts"):
            with_conflicts += 1

    return {
        "total_proposals": len(proposals),
        "by_verification_status": by_verification,
        "by_decision": by_decision,
        "with_direct_source_url": with_direct_url,
        "without_direct_source_url": without_direct_url,
        "with_conflicts": with_conflicts,
        "awaiting_human_review": pending_count,
    }


def validate_metadata_source(source: dict[str, Any]) -> None:
    """Validate a single metadata source reference entry."""
    if not isinstance(source, dict):
        raise ValueError("Metadata source entry must be an object.")
    tier = source.get("source_tier")
    if tier not in VALID_SOURCE_TIERS:
        raise ValueError(f"Invalid source_tier {tier!r}; must be 1, 2, or 3.")
    if not isinstance(source.get("source_name"), str) or not source["source_name"].strip():
        raise ValueError("Metadata source requires a non-empty 'source_name'.")
    retrieval_date = source.get("retrieval_date")
    if not isinstance(retrieval_date, str) or not retrieval_date.strip():
        raise ValueError("Metadata source requires a non-empty 'retrieval_date'.")
    url = source.get("source_url")
    if url is not None and (not isinstance(url, str) or not url.startswith(("https://", "http://"))):
        raise ValueError(f"Invalid source_url {url!r}; must be null or http(s) URL.")


def validate_career_span(span: dict[str, Any]) -> None:
    """Validate career_span structure and chronological bounds."""
    if not isinstance(span, dict) or not {"start_year", "end_year", "verified"} <= set(span):
        raise ValueError("career_span must contain 'start_year', 'end_year', and 'verified'.")
    start = span["start_year"]
    end = span["end_year"]
    if start is not None:
        if not isinstance(start, int) or not (1900 <= start <= 2100):
            raise ValueError(f"Invalid career_span.start_year: {start!r}")
    if end is not None:
        if not isinstance(end, int) or not (1900 <= end <= 2100):
            raise ValueError(f"Invalid career_span.end_year: {end!r}")
    if start is not None and end is not None and end < start:
        raise ValueError(f"career_span.end_year ({end}) cannot precede start_year ({start}).")
    if not isinstance(span["verified"], bool):
        raise ValueError("career_span.verified must be a boolean.")


def validate_proposal(proposal: dict[str, Any]) -> None:
    """Strictly validate a researched metadata proposal before storage or application."""
    if not isinstance(proposal, dict):
        raise ValueError("Proposal must be a JSON object.")
    for req in ("player_id", "display_name", "verification_status", "proposed_fields", "sources", "decision"):
        if req not in proposal:
            raise ValueError(f"Proposal missing required field: {req}")
    if proposal["verification_status"] not in VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification_status: {proposal['verification_status']!r}")
    proposed_fields = proposal["proposed_fields"]
    if not isinstance(proposed_fields, dict):
        raise ValueError("proposed_fields must be a JSON object.")
    forbidden = set(proposed_fields) - ALLOWED_METADATA_FIELDS
    if forbidden:
        raise ValueError(
            f"Proposal {proposal['player_id']} attempts to modify non-metadata fields: {sorted(forbidden)}"
        )
    if "participation_categories" in proposed_fields:
        cats = proposed_fields["participation_categories"]
        if not isinstance(cats, list) or any(c not in PARTICIPATION_CATEGORIES for c in cats):
            raise ValueError(f"Invalid participation_categories in proposal: {cats!r}")
    if "career_span" in proposed_fields:
        validate_career_span(proposed_fields["career_span"])
    sources = proposal["sources"]
    if not isinstance(sources, list):
        raise ValueError("Proposal 'sources' must be a list.")
    if proposal["verification_status"] == "verified" and not sources:
        raise ValueError("Proposal marked 'verified' must include at least one supporting source.")
    for src in sources:
        validate_metadata_source(src)


def _best_source_tier(sources: list[dict[str, Any]]) -> int | None:
    tiers = [int(s["source_tier"]) for s in sources if s.get("source_tier") in VALID_SOURCE_TIERS]
    return min(tiers) if tiers else None


def load_metadata_proposals(path: Path = METADATA_PROPOSALS_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": "1.0.0", "proposals": [], "summary": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def load_new_player_candidates(path: Path = NEW_PLAYER_CANDIDATES_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": "1.0.0", "candidates": [], "summary": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def apply_metadata_proposal(
    *,
    player_id: str,
    decision: str,
    reviewer: str,
    selected_fields: list[str] | None = None,
    notes: str = "",
    expected_record_version: int | None = None,
    registry_path: Path = REGISTRY_PATH,
    proposals_path: Path = METADATA_PROPOSALS_PATH,
) -> dict[str, Any]:
    """Apply an explicit human reviewer decision on a metadata proposal.

    Guarantees:
    - Never touches image_review_status, dataset_eligibility_status, index_status,
      evaluation_status, provenance, or license_status.
    - Enforces optimistic concurrency when `expected_record_version` is supplied.
    - Blocks duplicate re-submissions of identical already-recorded decisions.
    - Requires explicit notes for `reject` and `conflicting_sources`.
    - Increments record_version only when player metadata actually changes.
    - Never overwrites already-verified metadata with strictly weaker source tiers.
    - Records previous_values, new_values, and selected_fields in audit_history.
    - Rolls back players.json atomically if persisting metadata_proposals.json fails.
    """
    if decision not in REVIEWER_DECISIONS:
        raise ValueError(f"Unsupported reviewer decision: {decision!r}")
    cleaned_reviewer = reviewer.strip()
    if not cleaned_reviewer:
        raise ValueError("An explicit human reviewer identifier is required.")
    cleaned_notes = notes.strip()
    if decision == "reject" and not cleaned_notes:
        raise ValueError("An explicit rejection reason is required when decision='reject'.")
    if decision == "conflicting_sources" and not cleaned_notes:
        raise ValueError(
            "Reviewer notes explaining the unresolved conflict are required when decision='conflicting_sources'."
        )

    proposals_payload = load_metadata_proposals(proposals_path)
    proposal = next(
        (item for item in proposals_payload.get("proposals", []) if item.get("player_id") == player_id),
        None,
    )
    if proposal is None:
        raise KeyError(f"No metadata proposal found for player_id={player_id!r}.")
    validate_proposal(proposal)

    normalized_selected = sorted(set(selected_fields)) if selected_fields else None
    existing_decision = proposal.get("decision")
    if (
        existing_decision not in {None, "pending_human_approval"}
        and existing_decision == decision
        and (
            decision == "approve_all"
            or sorted(proposal.get("approved_fields") or []) == (normalized_selected or [])
        )
        and (proposal.get("reviewer_notes") or "") == cleaned_notes
    ):
        raise ConflictError(
            f"Duplicate submission: proposal {player_id} already recorded decision {decision!r}."
        )

    original_registry_bytes = registry_path.read_bytes()
    registry = json.loads(original_registry_bytes.decode("utf-8"))
    if registry.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ValueError(
            f"Expected registry schema {REGISTRY_SCHEMA_VERSION!r}, got {registry.get('schema_version')!r}."
        )
    player = next(
        (p for p in registry.get("players", []) if p.get("player_id") == player_id),
        None,
    )
    if player is None:
        raise KeyError(f"player_id={player_id!r} not found in registry.")

    old_version = int(player.get("record_version", 1))
    if expected_record_version is not None and int(expected_record_version) != old_version:
        raise ConflictError(
            f"Stale record_version for {player_id}: expected {expected_record_version}, actual {old_version}."
        )

    ts = datetime.now(timezone.utc).isoformat()
    changed_fields: list[str] = []
    previous_values: dict[str, Any] = {}
    new_values: dict[str, Any] = {}
    record_modified = False

    def _update_field(field_name: str, value: Any) -> None:
        prev = player.get(field_name)
        if prev != value:
            previous_values[field_name] = prev
            new_values[field_name] = value
            player[field_name] = value
            changed_fields.append(field_name)

    def _update_summary() -> None:
        metrics = compute_proposal_metrics(proposals_payload.get("proposals", []))
        summary = dict(proposals_payload.get("summary") or {})
        summary["pending_human_approval"] = metrics["by_decision"].get("pending_human_approval", 0)
        summary["awaiting_human_review"] = metrics["awaiting_human_review"]
        summary["by_decision"] = metrics["by_decision"]
        proposals_payload["summary"] = summary

    if decision in {"reject", "unresolved"}:
        proposal["decision"] = decision
        proposal["reviewed_by"] = cleaned_reviewer
        proposal["reviewed_at_utc"] = ts
        proposal["reviewer_notes"] = cleaned_notes
        proposal.pop("approved_fields", None)
        _update_summary()
        _atomic_write_json(proposals_path, proposals_payload)
        return {
            "player_id": player_id,
            "decision": decision,
            "record_modified": False,
            "record_version": old_version,
            "changed_fields": [],
            "selected_fields": [],
            "previous_values": {},
            "new_values": {},
            "metadata_status": player.get("metadata_status"),
            "metadata_verified": player.get("metadata_verified"),
            "image_review_status": player.get("image_review_status"),
            "dataset_eligibility_status": player.get("dataset_eligibility_status"),
        }

    # Prevent overwriting already-verified records with strictly weaker source tier.
    existing_tier = _best_source_tier(player.get("metadata_sources", []))
    proposed_tier = _best_source_tier(proposal.get("sources", []))
    if (
        player.get("metadata_status") == "metadata_verified"
        and decision in {"approve_all", "approve_selected", "partially_verified"}
        and existing_tier is not None
        and proposed_tier is not None
        and proposed_tier > existing_tier
    ):
        raise ValueError(
            f"Refusing to overwrite verified metadata (tier {existing_tier}) "
            f"with weaker source tier {proposed_tier} for {player_id}."
        )

    if decision == "conflicting_sources":
        _update_field("metadata_status", "needs_review")
        _update_field("metadata_verified", False)
        record_modified = bool(changed_fields)
    else:
        proposed_fields = proposal.get("proposed_fields", {})
        if decision == "approve_selected":
            if not normalized_selected:
                raise ValueError("selected_fields must be provided when decision='approve_selected'.")
            invalid_sel = set(normalized_selected) - set(proposed_fields)
            if invalid_sel:
                raise ValueError(f"Selected fields not present in proposal: {sorted(invalid_sel)}")
            fields_to_apply = {k: proposed_fields[k] for k in normalized_selected}
        elif decision == "partially_verified" and normalized_selected is not None:
            invalid_sel = set(normalized_selected) - set(proposed_fields)
            if invalid_sel:
                raise ValueError(f"Selected fields not present in proposal: {sorted(invalid_sel)}")
            fields_to_apply = {k: proposed_fields[k] for k in normalized_selected}
        else:
            fields_to_apply = dict(proposed_fields)

        # Require sources before promoting to metadata_verified.
        if decision == "approve_all" and not proposal.get("sources"):
            raise ValueError("Cannot approve_all without at least one supporting metadata source.")

        for field, new_val in fields_to_apply.items():
            if field not in ALLOWED_METADATA_FIELDS:
                raise ValueError(f"Field {field!r} is not mutable via metadata review.")
            _update_field(field, new_val)

        # Append non-duplicate sources.
        existing_src_keys = {
            (s.get("source_name"), s.get("source_url"), s.get("retrieval_date"))
            for s in player.get("metadata_sources", [])
        }
        added_sources = []
        for src in proposal.get("sources", []):
            key = (src.get("source_name"), src.get("source_url"), src.get("retrieval_date"))
            if key not in existing_src_keys:
                added_sources.append(src)
                existing_src_keys.add(key)
        if added_sources:
            _update_field("metadata_sources", list(player.get("metadata_sources", [])) + added_sources)

        target_status = "metadata_verified" if decision == "approve_all" else "needs_review"
        target_verified = decision == "approve_all"
        _update_field("metadata_status", target_status)
        _update_field("metadata_verified", target_verified)

        record_modified = bool(changed_fields)

    proposal["decision"] = decision
    proposal["reviewed_by"] = cleaned_reviewer
    proposal["reviewed_at_utc"] = ts
    proposal["reviewer_notes"] = cleaned_notes
    if normalized_selected is not None and decision in {"approve_selected", "partially_verified"}:
        proposal["approved_fields"] = normalized_selected
        proposal["unresolved_fields"] = sorted(set(proposal.get("proposed_fields", {})) - set(normalized_selected))
    elif decision == "approve_all":
        proposal["approved_fields"] = sorted(proposal.get("proposed_fields", {}))
        proposal.pop("unresolved_fields", None)
    else:
        proposal.pop("approved_fields", None)
    _update_summary()

    if record_modified:
        new_version = old_version + 1
        player["record_version"] = new_version
        player["audit_history"].append({
            "event_type": "human_metadata_verification",
            "actor_type": "human_reviewer",
            "actor": cleaned_reviewer,
            "decision": decision,
            "from_version": old_version,
            "to_version": new_version,
            "selected_fields": normalized_selected,
            "changed_fields": changed_fields,
            "previous_values": previous_values,
            "new_values": new_values,
            "source_count": len(proposal.get("sources", [])),
            "timestamp_utc": ts,
            "notes": cleaned_notes,
        })
        registry["summary"] = compute_coverage_summary(registry["players"])
        validate_registry_v2(registry)
        _atomic_write_json(registry_path, registry)
        try:
            _atomic_write_json(proposals_path, proposals_payload)
        except Exception:
            # Transactional rollback: restore players.json byte-for-byte if proposals write fails.
            _atomic_write_bytes(registry_path, original_registry_bytes)
            raise
    else:
        new_version = old_version
        _atomic_write_json(proposals_path, proposals_payload)

    return {
        "player_id": player_id,
        "decision": decision,
        "record_modified": record_modified,
        "record_version": new_version,
        "changed_fields": changed_fields,
        "selected_fields": normalized_selected or [],
        "previous_values": previous_values,
        "new_values": new_values,
        "metadata_status": player.get("metadata_status"),
        "metadata_verified": player.get("metadata_verified"),
        # Explicitly confirm image/eligibility dimensions were untouched.
        "image_review_status": player.get("image_review_status"),
        "dataset_eligibility_status": player.get("dataset_eligibility_status"),
    }


def check_candidate_collisions(
    candidate: dict[str, Any],
    *,
    registry_path: Path = REGISTRY_PATH,
) -> dict[str, Any]:
    """Check a proposed new player candidate against existing registry IDs, aliases, and homonyms."""
    registry = load_registry(registry_path)
    players = registry.get("players", [])
    cand_id = make_player_id(
        candidate.get("proposed_full_name", ""),
        candidate.get("gender_category", "unspecified"),
        candidate.get("homonym_disambiguator"),
    )
    existing_ids = {p["player_id"] for p in players}
    name_key = normalize_key(candidate.get("proposed_full_name", ""))
    alias_keys = {normalize_key(a) for a in candidate.get("aliases", []) if a}

    exact_name_matches = []
    alias_matches = []
    for p in players:
        p_keys = {normalize_key(p.get("display_name", "")), normalize_key(p.get("full_name", ""))}
        p_aliases = {normalize_key(a) for a in p.get("aliases", []) if a}
        if name_key and name_key in p_keys:
            exact_name_matches.append(p["player_id"])
        if alias_keys and (alias_keys & (p_keys | p_aliases)):
            alias_matches.append(p["player_id"])

    return {
        "proposed_player_id": cand_id,
        "id_exists": cand_id in existing_ids,
        "exact_name_matches": exact_name_matches,
        "alias_matches": alias_matches,
        "potential_homonym": bool(exact_name_matches) and not candidate.get("homonym_disambiguator"),
    }


def approve_new_player_candidate(
    *,
    candidate_key: str,
    reviewer: str,
    homonym_disambiguator: str | None = None,
    notes: str = "",
    registry_path: Path = REGISTRY_PATH,
    candidates_path: Path = NEW_PLAYER_CANDIDATES_PATH,
) -> dict[str, Any]:
    """Insert an explicitly human-approved candidate into players.json (never auto-run)."""
    cleaned_reviewer = reviewer.strip()
    if not cleaned_reviewer:
        raise ValueError("An explicit human reviewer identifier is required.")

    payload = load_new_player_candidates(candidates_path)
    candidate = next(
        (c for c in payload.get("candidates", []) if c.get("candidate_key") == candidate_key),
        None,
    )
    if candidate is None:
        raise KeyError(f"No candidate found for candidate_key={candidate_key!r}.")
    if candidate.get("approval_status") == "approved":
        raise ValueError(f"Candidate {candidate_key!r} has already been approved.")

    for src in candidate.get("sources", []):
        validate_metadata_source(src)
    if candidate.get("career_span"):
        validate_career_span(candidate["career_span"])

    disamb = homonym_disambiguator or candidate.get("homonym_disambiguator")
    created = register_new_player(
        full_name=candidate["proposed_full_name"],
        display_name=candidate.get("display_name") or candidate["proposed_full_name"],
        homonym_disambiguator=disamb,
        gender_category=candidate["gender_category"],
        aliases=candidate.get("aliases", []),
        level=candidate.get("level", "unverified"),
        career_status=candidate.get("career_status", "unverified"),
        participation_categories=candidate.get("participation_categories"),
        career_span=candidate.get("career_span"),
        metadata_sources=candidate.get("sources", []),
        playing_role=candidate.get("playing_role", "unverified"),
        batting_style=candidate.get("batting_style", "unverified"),
        bowling_style=candidate.get("bowling_style", "unverified"),
        teams=candidate.get("teams", []),
        competitions=candidate.get("competitions", []),
        notes=notes.strip() or candidate.get("inclusion_evidence", ""),
        path=registry_path,
    )

    # Confirm registry stays valid and free of hard duplicates (homonyms allowed when disambiguated).
    registry = load_registry(registry_path)
    validate_registry_v2(registry)
    dups = find_duplicate_identities(registry["players"])
    if any(d.get("type") in {"duplicate_player_id", "exact_duplicate_record"} for d in dups):
        raise ValueError(f"Candidate approval introduced duplicate record conflict: {dups}")

    ts = datetime.now(timezone.utc).isoformat()
    candidate["approval_status"] = "approved"
    candidate["approved_player_id"] = created["player_id"]
    candidate["reviewed_by"] = cleaned_reviewer
    candidate["reviewed_at_utc"] = ts
    candidate["reviewer_notes"] = notes.strip()
    _atomic_write_json(candidates_path, payload)

    return {
        "candidate_key": candidate_key,
        "approved_player_id": created["player_id"],
        "approval_status": "approved",
        "image_review_status": created["image_review_status"],
        "dataset_eligibility_status": created["dataset_eligibility_status"],
        "potential_homonyms": find_potential_homonyms(registry["players"]),
    }
