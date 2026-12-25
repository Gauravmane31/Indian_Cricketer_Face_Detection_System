# Phase 2.4.1 — Human Metadata Review Interface Report

**Date:** 2026-12-23  
**Project:** `Cricketer_Name_Identifier` (`/run/media/gaurav/New Volume/Edufyi/Cricketer_Name_Identifier`)  
**Status:** Complete — all 27 metadata proposals remain `pending_human_approval`

---

## 1. Pre-Implementation Architecture Audit

Completed strictly read-only prior to any edits and documented in [PHASE_2_4_1_PRE_IMPLEMENTATION_AUDIT.md](file:///run/media/gaurav/New%20Volume/Edufyi/Cricketer_Name_Identifier/reports/PHASE_2_4_1_PRE_IMPLEMENTATION_AUDIT.md). Identified and fixed 8 backend safety/contract gaps: missing `expected_record_version` optimistic concurrency check, missing duplicate-submission guard, non-transactional dual-file write, missing `selected_fields` / `previous_values` / `new_values` in `audit_history`, missing mandatory notes on `reject` / `conflicting_sources`, `partially_verified` ignoring `selected_fields`, static proposal `summary`, and missing read-only `current_record` + live `metrics` on `GET /api/registry/metadata-proposals`.

---

## 2. Files Created & Modified

- **Created:**
  - `reports/PHASE_2_4_1_PRE_IMPLEMENTATION_AUDIT.md`
  - `reports/PHASE_2_4_1_HUMAN_METADATA_REVIEW_INTERFACE_REPORT.md`
  - `frontend/src/types/metadataReview.ts`
  - `frontend/src/pages/MetadataReview.tsx`
  - `frontend/src/pages/MetadataReview.test.tsx`
  - `tests/test_phase2_4_1_safety.py`
- **Modified:**
  - `src/metadata_review.py` — `ConflictError` (`409`), `expected_record_version`, duplicate-submission guard, mandatory notes on `reject` / `conflicting_sources`, `selected_fields` support for `partially_verified`, byte-exact rollback of `players.json` if writing `metadata_proposals.json` fails, enriched `audit_history` (`selected_fields`, `previous_values`, `new_values`), `compute_proposal_metrics()`, live `summary` recalculation.
  - `backend/app/api/registry_routes.py` — added `q`, `has_source_url`, `has_conflicts`, `sort` query params, attached live `metrics` and read-only `current_record` snapshot, added optional `expected_record_version` to `MetadataReviewDecisionRequest`, mapped `ConflictError` → HTTP `409 Conflict`.
  - `frontend/src/App.tsx` — added lazy-loaded route `/metadata-review` and sidebar nav entry `Metadata Review`.
  - `tests/test_phase2_4_metadata.py` — passed explicit `notes` on `reject` test and reset `decision` to `pending_human_approval` in the source-tier overwrite test so both new guards behave accurately.
  - `backend/tests/test_phase2_4_api.py` — added tests for `metrics`, `current_record`, `has_source_url`/`has_conflicts`/`q`/`sort` filters, HTTP `400` missing reject reason, HTTP `409` stale version, and HTTP `409` duplicate submission.

---

## 3. Frontend Route & User Workflow

- **Route:** `/metadata-review` (lazy chunk `MetadataReview-*.js`: `26.10 kB`, gzip `6.46 kB`).
- **Two clearly separated tabs:**
  1. **Existing-player proposals:** Backend-driven overview cards (`Total proposals`, `Awaiting review`, `Research: verified`, `Research: partial`, `With direct URL`, `Missing URL`, `With conflicts`, and human-decision pill counts), search/filter/sort bar (default: pending & priority first), scrollable proposal list, individual detail pane with field-by-field current vs proposed comparison, source evidence cards, conflict alert, explicit human review form, and confirmation modal.
  2. **New-player candidates (read-only):** Displays the `26` uninserted candidates cleanly separated from approval controls (approval/insertion intentionally disabled in Phase 2.4.1).

---

## 4. API Contracts Used / Extended (Backward-Compatible)

- **`GET /api/registry/metadata-proposals`**
  - Existing params retained: `verification_status`, `decision`, `gender`.
  - New optional params: `q`, `has_source_url` (`all|yes|no`), `has_conflicts` (`all|yes|no`), `sort` (`priority|name`).
  - Response extended with live `metrics` and per-item read-only `has_direct_source_url` + `current_record`.
- **`POST /api/registry/metadata-proposals/{player_id}/review`**
  - Request accepts `{ decision, reviewer, selected_fields?, notes?, expected_record_version? }`.
  - HTTP codes: `200` confirmed, `400` validation error (missing reviewer, empty reject/conflict notes, missing selected fields, weaker source tier), `404` unknown player/proposal, `409` stale `expected_record_version` or duplicate submission.
- **`GET /api/registry/candidates`** — used read-only.

---

## 5. Human Decision Handling

All 6 existing decisions are supported strictly per individual player (zero global approve-all button):
- `approve_all`: individual confirmation dialog lists player name/ID, expected version, all modified fields, evidence warnings, reviewer, and notes.
- `approve_selected`: checkboxes start unchecked; requires ≥1 selected field.
- `partially_verified`: retains only checked verified fields and records remaining fields in `unresolved_fields`.
- `conflicting_sources`: preserves conflicts, marks `metadata_status: "needs_review"`, requires reviewer notes explaining the conflict.
- `reject`: requires explicit rejection reason; preserves proposal record.
- `unresolved`: leaves `players.json` completely untouched; allows optional notes.
- Reviewer identity is required manually (no hardcoded `admin` default). Reviewer notes persist when switching decisions. Success is displayed only after server confirmation, followed by an automatic backend refresh.

---

## 6. Source-Completeness Warnings

- Displays exact warning **`Source URL missing — independent source verification required.`** whenever `source_url === null` (both in the proposal alert banner, per-source evidence cards, and inside the confirmation dialog when modifying fields without a direct URL).
- Never fabricates URLs from publisher names.
- Honestly reports evidence status (`Direct source URL`, `Multiple supporting sources (URL present)`, `Publisher name only`, `Multiple sources (publisher name only)`, `Conflicting sources`, `No source`) without inventing per-field URL mappings absent from stored data.

---

## 7. Audit-History Behavior

Every modifying decision appends a `human_metadata_verification` event (`actor_type: "human_reviewer"`) to `audit_history` preserving all prior entries (including schema migration history) and recording: `actor`, `decision`, `from_version`, `to_version`, `selected_fields`, `changed_fields`, `previous_values`, `new_values`, `source_count`, `timestamp_utc`, and `notes`. Failed writes to `metadata_proposals.json` roll back `players.json` byte-for-byte.

---

## 8. Test Isolation Safeguards

- Confirmed `backend/tests/` uses the single canonical import path `app.api.registry_routes` (matching `backend/app/main.py`).
- All mutating tests copy JSON fixtures into `tmp_path` and monkeypatch module paths.
- Pre- and post-suite SHA-256 integrity check executed across all 8 protected files (`assert all_ok` passed).

---

## 9. Verification Results & Exact Commands

```bash
.venv/bin/python -m compileall -q src backend/app         # Exit 0 (no errors)
.venv/bin/python -m pytest -q tests                        # 64 passed, 2 warnings (9.45s)
.venv/bin/python -m pytest -q backend/tests -k "not test_real_"  # 36 passed, 3 deselected, 1 warning (2.23s)
cd frontend && npm test                                    # 6 files, 26 passed (2.63s)
cd frontend && npm run lint                                # 0 warnings, 0 errors (136ms, 20 files)
cd frontend && npx tsc -b --pretty false                   # Exit 0 (no errors)
cd frontend && npm run build                               # Built in 836ms
```

*(3 live FaceNet backend tests remain deselected inside the sandbox due to read-only `~/.keras-facenet`, previously verified passing outside sandbox on Fedora.)*

---

## 10. Before / After SHA-256 Comparison

| Protected File | Before | After | Match |
|---|---|---|---|
| `data/registry/players.json` | `4eade38e1a5418ccc14d9e743567a60d0429d97d1159d23f77c98e6b49f7661b` | `4eade38e1a5418ccc14d9e743567a60d0429d97d1159d23f77c98e6b49f7661b` | `OK` |
| `data/registry/metadata_proposals.json` | `07b82ecc81d39e4ab84845df80743d15064bf11cb94fac0c8dbf7d35a22f7260` | `07b82ecc81d39e4ab84845df80743d15064bf11cb94fac0c8dbf7d35a22f7260` | `OK` |
| `data/registry/new_player_candidates.json` | `df8d17c81aa9af6b47186b2e88649e005c827fac50581813aaa068ce2b00cee0` | `df8d17c81aa9af6b47186b2e88649e005c827fac50581813aaa068ce2b00cee0` | `OK` |
| `data/metadata/review_audit_log.jsonl` | `5f4c4eb889b3796ac9e76f9d55b05267627ac4c1fb024c7a2730a3419b6d4e1f` | `5f4c4eb889b3796ac9e76f9d55b05267627ac4c1fb024c7a2730a3419b6d4e1f` | `OK` |
| `data/registry/backups/players_v1_0_0_backup.json` | `426d9078e71185b06ef039485b70e798b2d644725c35d9f5264fe3f51cf1cfee` | `426d9078e71185b06ef039485b70e798b2d644725c35d9f5264fe3f51cf1cfee` | `OK` |
| `models/model_selection.json` | `202707d7735a65261cb24a84877d33d464657e2288063ef8e470b227b492ae1f` | `202707d7735a65261cb24a84877d33d464657e2288063ef8e470b227b492ae1f` | `OK` |
| `models/rejection_threshold.json` | `befba6ffa36e35406e5e0a70d65fc5cbbebc589e16f071a84a17cee21e7dabe3` | `befba6ffa36e35406e5e0a70d65fc5cbbebc589e16f071a84a17cee21e7dabe3` | `OK` |
| `models/face_embedding_svm.joblib` | `456f4de8f2f30a7df1d79027e1a387e61cca6b12adf42dbf4bdedd1525236ba8` | `456f4de8f2f30a7df1d79027e1a387e61cca6b12adf42dbf4bdedd1525236ba8` | `OK` |

---

## 11–16. Safety Confirmations & Remaining Limitations

- **11. Counts:** `329` existing players (`schema_version: 2.0.0`), `27` metadata proposals (`27/27` `pending_human_approval`).
- **12. Zero proposals automatically approved:** Confirmed (`27/27` still `pending_human_approval`).
- **13. Zero candidates inserted:** Confirmed (`26/26` still `pending_human_approval`).
- **14. Zero images approved:** Confirmed (`dataset_review_decisions.json` and `duplicate_review_decisions.json` absent; `training_eligible_ids: []`).
- **15. Zero model training / prototype index:** Confirmed (`models/prototype_index/` absent; `facenet_svm` and threshold `0.490850749562907` unchanged).
- **16. Remaining limitations:**
  - `23/27` proposals currently lack a directly inspectable `source_url` (publisher name only). Stored `sources[]` objects do not yet carry per-field `supported_fields[]` arrays, so field-level attribution reflects proposal-level evidence honestly.
  - `272` remaining unverified players in `players.json` have not yet been researched.
  - Candidate approval/insertion UI is intentionally out of scope for Phase 2.4.1.
  - Nothing was staged, committed, pushed, or deployed.
