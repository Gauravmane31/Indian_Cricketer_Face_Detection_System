# Phase 2.3 — Registry Schema v2.0.0 Migration Report

**Date:** 2026-12-23  
**Previous Schema:** `1.0.0`  
**New Schema:** `2.0.0`  
**Migration Timestamp (UTC):** `2026-12-23T16:16:39.769783+00:00`

---

## 1. Migration & Backup Locations

| Artifact | Path | SHA-256 |
|---|---|---|
| Verified non-overwriting backup (`v1.0.0`) | `data/registry/backups/players_v1_0_0_backup.json` | `426d9078e71185b06ef039485b70e798b2d644725c35d9f5264fe3f51cf1cfee` |
| Active migrated registry (`v2.0.0`) | `data/registry/players.json` | `4eade38e1a5418ccc14d9e743567a60d0429d97d1159d23f77c98e6b49f7661b` |

- **Idempotency verified:** Running `migrate_registry_to_v2()` a second time returned `{"migrated": false, "already_v2": true}` with identical SHA-256 (`4eade38e...`) and zero duplicated `audit_history` events.
- **Atomic write:** Validated entire payload in memory, wrote temporary file + `fsync`, and swapped via `os.replace()`.

## 2. Preservation Verification

- **Original player count:** `329` (`247` men, `82` women)
- **Migrated player count:** **`329`** (`247` men, `82` women)
- **ID preservation:** **`329/329`** exact order and strings preserved (`test_live_registry_is_valid_v2_and_preserves_all_329_ids`)
- **Field preservation:** Every original `v1.0.0` field and value verified equal verbatim.
- **Conservative v2 defaults applied (zero invented metadata):**
  - `homonym_disambiguator`: `null` (existing unique records)
  - `career_span`: `{"start_year": null, "end_year": null, "verified": false}`
  - `metadata_sources`: `[]`
  - `provenance.verification_status`: `"unverified_third_party_rights"` for Kaggle CC0 records (never upgraded!)
  - `record_version`: `1`
  - `audit_history[0]`: `event_type: "schema_migration"`, `actor_type: "system_migration"` (explicitly distinct from human verification)
  - `image_review_status`: `image_review_pending` for `324` players with images; `awaiting_images` for `5` players with `0` images
  - `dataset_eligibility_status`: `duplicate_conflict` (`30` blocked IDs), `insufficient_data` (`1`: *Ravi Shastri*), `not_eligible` (`298`); **`dataset_eligible`: `0`**
  - `index_status`: `indexed_v1_svm` (`5`), `not_indexed` (`324`)
  - `evaluation_status`: `exploratory_v1_evaluated` (`15`), `not_evaluated` (`314`)

## 3. Homonym Handling Fix

`find_duplicate_identities()` in [src/player_registry.py](../src/player_registry.py) now distinguishes:
- `duplicate_player_id` (hard blocking collision)
- `exact_duplicate_record` (same normalized name + same non-empty disambiguator — blocking)
- `alias_or_name_collision` (missing disambiguator(s) or alias collision — blocking)
- **Homonyms** (same normalized name + **distinct** non-empty `homonym_disambiguator` values) → **allowed to coexist**, surfaced via `find_potential_homonyms()`.

## 4. Exact Files Created / Modified

- **Created:** `src/registry_schema.py`, `data/registry/backups/players_v1_0_0_backup.json`, `tests/test_phase2_3_schema.py`, `backend/tests/test_phase2_3_api.py`, `reports/PHASE_2_3_REGISTRY_INCLUSION_POLICY.md`, `reports/PHASE_2_3_REGISTRY_MIGRATION_REPORT.md`
- **Modified:** `src/player_registry.py`, `data/registry/players.json`, `backend/app/api/registry_routes.py`, `frontend/src/pages/Players.tsx`

## 5. Rollback Instructions

```bash
.venv/bin/python -c "
from pathlib import Path
from src.registry_schema import rollback_registry_from_backup
print(rollback_registry_from_backup(
    Path('data/registry/backups/players_v1_0_0_backup.json'),
    Path('data/registry/players.json'),
))
"
```
This atomically restores `v1.0.0` byte-for-byte (`426d9078...`).

## 6. Known Limitations

- `299/329` players remain `metadata_status: "unverified"`.
- `career_span` and `metadata_sources` are intentionally empty pending Phase 2.4 authoritative sourcing.
- All `7,687` local images remain `Pending` human review; `get_training_eligible_player_ids()` returns `[]`.
- `models/face_embedding_svm.joblib` (`v1.0.0-svm-5class`), `models/rejection_threshold.json` (`0.490850749562907`), and `models/model_selection.json` (`facenet_svm`) remain completely untouched.
