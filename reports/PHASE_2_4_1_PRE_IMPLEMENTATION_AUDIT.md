# Phase 2.4.1 — Pre-Implementation Architecture Audit

**Date:** 2026-12-23  
**Project:** `Cricketer_Name_Identifier` (`/run/media/gaurav/New Volume/Edufyi/Cricketer_Name_Identifier`)  
**Mode:** Strictly read-only audit prior to any Phase 2.4.1 edits

---

## 1. Baseline State & Protected File Hashes

| Protected File | SHA-256 (Before Phase 2.4.1) |
|---|---|
| `data/registry/players.json` | `4eade38e1a5418ccc14d9e743567a60d0429d97d1159d23f77c98e6b49f7661b` |
| `data/registry/metadata_proposals.json` | `07b82ecc81d39e4ab84845df80743d15064bf11cb94fac0c8dbf7d35a22f7260` |
| `data/registry/new_player_candidates.json` | `df8d17c81aa9af6b47186b2e88649e005c827fac50581813aaa068ce2b00cee0` |
| `data/metadata/review_audit_log.jsonl` | `5f4c4eb889b3796ac9e76f9d55b05267627ac4c1fb024c7a2730a3419b6d4e1f` |
| `data/registry/backups/players_v1_0_0_backup.json` | `426d9078e71185b06ef039485b70e798b2d644725c35d9f5264fe3f51cf1cfee` |
| `models/model_selection.json` | `202707d7735a65261cb24a84877d33d464657e2288063ef8e470b227b492ae1f` |
| `models/rejection_threshold.json` | `befba6ffa36e35406e5e0a70d65fc5cbbebc589e16f071a84a17cee21e7dabe3` |
| `models/face_embedding_svm.joblib` | `456f4de8f2f30a7df1d79027e1a387e61cca6b12adf42dbf4bdedd1525236ba8` |

**Verified live counts:**
- `data/registry/players.json`: schema `2.0.0`, **`329`** players (`30` `metadata_verified`, `299` `unverified`).
- `data/registry/metadata_proposals.json`: **`27`** proposals (`21` `verified`, `3` `partially_verified`, `3` `conflicting_sources`; **`27/27` `pending_human_approval`**; `0` auto-applied).
- Source URL completeness: **`4`** proposals have ≥1 direct `source_url` (ESPNcricinfo); **`23`** proposals have `0` direct `source_url` entries (publisher name only).
- Conflict entries: **`6`** proposals contain non-empty `conflicts[]` (`3` with research status `conflicting_sources` + `3` with `partially_verified` career-status nuances).
- `data/registry/new_player_candidates.json`: **`26`** candidates, all `pending_human_approval`, `0` inserted.
- `models/prototype_index/`: **absent**.
- `training_eligible_ids`: `[]`.
- `git status --short`: `74` pre-existing working-tree entries preserved.

---

## 2. Existing Architecture & API Contracts Audited

### Files Inspected
- Backend/ML: `src/metadata_review.py`, `src/registry_schema.py`, `src/player_registry.py`, `backend/app/main.py`, `backend/app/api/registry_routes.py`, `backend/tests/test_phase2_4_api.py`, `backend/tests/test_phase2_api.py`.
- Data: `data/registry/players.json`, `data/registry/metadata_proposals.json`, `data/registry/new_player_candidates.json`.
- Frontend: `frontend/package.json`, `frontend/src/main.tsx`, `frontend/src/App.tsx`, `frontend/src/services/api.ts`, `frontend/src/types/api.ts`, `frontend/src/index.css`, `frontend/src/pages/Players.tsx`, `frontend/src/pages/RegistryPages.test.tsx`.

### Existing Endpoints & Exact Contracts
1. `GET /api/registry/metadata-proposals`
   - Query params: `verification_status` (`all` | status), `decision` (`all` | decision), `gender` (`all` | `men` | `women`).
   - Current response: `{ schema_version, summary, total, items }`.
2. `POST /api/registry/metadata-proposals/{player_id}/review`
   - Request JSON: `{ decision, reviewer, selected_fields?, notes? }`.
   - Allowed decisions: `approve_all | approve_selected | partially_verified | conflicting_sources | reject | unresolved`.
   - Returns: `{ player_id, decision, record_modified, record_version, changed_fields, metadata_status, metadata_verified?, image_review_status?, dataset_eligibility_status? }`.
3. `GET /api/registry/candidates` (read-only)
   - Query params: `gender`, `approval_status`.
   - Returns: `{ schema_version, summary, total, items }`.

### Existing Frontend Architecture & Scripts
- React `19.3.1`, TypeScript `~7.0.2`, Vite `8.4.0`, `react-router-dom` `7.18.7`, `axios` `1.22.0`, `lucide-react` `1.90.0`, Tailwind CSS v4, `vitest` `5.1.2`, `oxlint` `1.94.0`.
- Configured `frontend/package.json` scripts:
  - Test: `npm test` (`vitest run`)
  - Lint: `npm run lint` (`oxlint`)
  - Typecheck + build: `npm run build` (`tsc -b && vite build`) (plus `cd frontend && npx tsc -b --pretty false`)
- Routing in `frontend/src/App.tsx`: lazy-loaded pages inside `<Shell>` sidebar (`/` Dashboard, `/identify`, `/batch`, `/players`, `/dataset`, `/performance`, `/about`). Best fit for Phase 2.4.1: dedicated lazy-loaded route **`/metadata-review`** (`frontend/src/pages/MetadataReview.tsx`) linked cleanly in the sidebar next to Player Explorer & Dataset Manager.

---

## 3. Audit Findings — Gaps Identified Before Implementation

1. **No optimistic concurrency / stale-version guard:** Neither `apply_metadata_proposal()` nor `POST /api/registry/metadata-proposals/{player_id}/review` checks `expected_record_version`. Two concurrent reviewers could overwrite each other silently.
2. **No duplicate-submission guard:** Re-submitting the identical already-applied decision is not rejected with `409 Conflict`.
3. **Non-transactional dual-file write:** `apply_metadata_proposal()` writes `players.json` first and then `metadata_proposals.json` separately without rolling back `players.json` if the second write fails.
4. **Incomplete `audit_history` payload:** Existing audit events record `changed_fields`, `decision`, `from_version`, `to_version`, `source_count`, and `notes`, but omit `selected_fields`, `previous_values`, and `new_values`.
5. **Missing mandatory reasons on `reject` / `conflicting_sources`:** `notes` currently accepts empty strings even for `reject` and `conflicting_sources`.
6. **`partially_verified` ignores `selected_fields`:** Currently applies all `proposed_fields` when `decision == "partially_verified"`, rather than allowing a reviewer to retain only verified fields and leave unsupported fields unresolved.
7. **Static `summary` in `metadata_proposals.json`:** `apply_metadata_proposal()` does not recompute live approval/decision counts after saving.
8. **Missing read-only `current_record` & computed metrics in `GET /api/registry/metadata-proposals`:** Adding each proposal's live `current_record` snapshot and live `metrics` (counts of research status, human decision status, direct `source_url` presence, conflicts, pending review) ensures single-request accuracy and prevents hardcoded UI counts.
9. **Source-to-field granularity limit:** Stored `sources[]` objects have `{ source_name, source_tier, source_url, retrieval_date, evidence_note }` and **no** `supported_fields[]` array. Per safety rules, the UI must **not** fabricate per-field URL mappings; it must present proposal-level evidence honestly alongside explicit missing-URL warnings (`Source URL missing — independent source verification required.`).
10. **Canonical backend import path:** Confirmed `backend/tests/` now uses `app.api.registry_routes` exclusively (0 remaining `backend.` imports). We will add an automated integrity test fixture verifying all 8 protected file SHA-256 hashes stay identical across test runs.

---

## 4. Implementation Plan (Minimal, Backward-Compatible)

1. **Harden `src/metadata_review.py` & `backend/app/api/registry_routes.py`:**
   - Optional `expected_record_version` check → raises `RuntimeError` / custom `ConflictError` mapped to HTTP `409 Conflict`.
   - Duplicate-submission guard (rejects re-submitting identical already-reviewed `decision` + `selected_fields` with `409 Conflict`).
   - Transactional rollback restoring original `players.json` bytes if writing `metadata_proposals.json` fails.
   - Add `selected_fields`, `previous_values`, and `new_values` to appended `human_metadata_verification` audit entries.
   - Allow `partially_verified` to apply only `selected_fields` when supplied (while keeping backward compatibility).
   - Enforce non-empty `notes` for `reject` and `conflicting_sources`.
   - Recompute `summary` counts on proposal updates and compute live `metrics` + attach read-only `current_record` on `GET /api/registry/metadata-proposals`.
   - Zero changes to `players.json`, `metadata_proposals.json`, `new_player_candidates.json`, `models/*`, or `registry_schema.py` version `2.0.0`.
2. **Build `frontend/src/pages/MetadataReview.tsx` + route `/metadata-review`:**
   - Overview metrics computed strictly from backend `metrics`.
   - Search, gender, research status, approval status, source completeness, conflict filters, and sort (default: pending first, then priority/name).
   - Individual detail view with player info, research status vs human approval status badges, field-by-field current vs proposed comparison table, source evidence cards with explicit missing-URL warning, conflict display, and a read-only tab/section showing the `26` uninserted candidates cleanly separated from approval actions.
   - All 6 explicit individual decisions with confirmation dialog (never global approve-all, never pre-selected fields on `approve_selected`, required reviewer name, required reason for `reject` / conflict notes for `conflicting_sources`, explicit refresh from backend after server confirmation).
3. **Add comprehensive isolated backend & frontend tests** verifying every requirement plus a pre/post SHA-256 integrity guard across all 8 protected files.
4. **Run full verification & write `reports/PHASE_2_4_1_HUMAN_METADATA_REVIEW_INTERFACE_REPORT.md`.**
