# Phase 2.3 — Registry Inclusion and Identity-Verification Policy

**Date:** 2026-12-23  
**Schema Version:** `2.0.0`

> **Scope note:** Supporting a broad, extensible schema does **not** imply that the registry covers every Indian cricketer. Currently **`329`** players are registered (`247` men, `82` women), of whom **`30`** have verified core metadata and **`299`** await metadata verification.

---

## 1. Who Qualifies as an Indian Cricketer in This Project

A player qualifies for inclusion only when reliable, public competitive cricket records establish documented participation in one or more recognized Indian cricket categories:

1. **International (`international`):** ≥ 1 official Test, ODI, or T20I appearance for India (men's or women's senior international teams).
2. **Domestic (`domestic`):** ≥ 1 official First-Class (Ranji, Duleep, Irani), List A (Vijay Hazare, Senior Women's One Day), T20 (Syed Mushtaq Ali, Senior Women's T20), IPL, or WPL appearance.
3. **Historical (`historical`):** Pre-modern documented international or major First-Class Indian cricketers supported by authoritative archival records.
4. **Other Competitive (`other_competitive`):** Documented India A, U-19 World Cup, or recognized senior state/zonal competitions.

**Out of scope / excluded:** Undocumented amateur, club, recreational, or private individuals.

## 2. Verification Evidence Standards

- **Metadata verification (`metadata_status: "metadata_verified"`):** Requires an explicit `reviewer` identifier AND at least one factual source in `metadata_sources[]` (e.g., official board record, authoritative scorecard archive, or encyclopedia entry with reference URL/date).
- **Unknown attributes:** Must remain `null`, `[]`, or `"unverified"`. Career start/end years, teams, roles, batting/bowling styles, and competition tiers must **never** be guessed or inferred from filenames or photos.
- **Conflicting sources:** Set `metadata_status: "needs_review"`, document both references in `notes`/`metadata_sources[]`, and leave the disputed attribute unverified until resolved by a human reviewer.

## 3. Homonyms & Aliases

- **Never key identity on a display name.** Always reference immutable `player_id`.
- **Distinct players sharing the same name (homonyms):** Both must carry distinct, non-empty `homonym_disambiguator` values (e.g., `state_birthyear`), producing distinct IDs (`ind_m_arjun_sharma__delhi_1992`, `ind_m_arjun_sharma__mumbai_1998`). They are flagged via `find_potential_homonyms()` for reviewer visibility rather than blocked or merged.
- **Missing or identical disambiguators / alias collisions:** Treated as blocking collisions requiring human disambiguation.
- **No automatic merging** and **no identity inference from facial appearance**.

## 4. Image Provenance & Licensing

- Record `source_type`, `source_name`, `source_url`, `retrieval_date`, `verification_status`, `attribution`, `license_status`, and `reviewer_ref`.
- Kaggle's uploader-declared `CC0: Public Domain` tag remains **`cc0_declared_unverified_third_party_rights`** and must **never** be silently upgraded to `verified`.

## 5. Lifecycle Stages & Non-Automatic Progression

Five independent status dimensions prevent shortcuts:
1. `metadata_status`: `candidate` → `unverified` / `needs_review` → `metadata_verified`
2. `image_review_status`: `awaiting_images` → `image_review_pending` → `partially_reviewed` → `images_approved`
3. `dataset_eligibility_status`: `not_eligible` / `insufficient_data` / `duplicate_conflict` → `dataset_eligible` (requires `>= min_approved_images` AND `0` unresolved cross-identity conflicts)
4. `index_status`: `not_indexed` → `indexed_v1_svm` / `indexed_prototype`
5. `evaluation_status`: `not_evaluated` → `exploratory_v1_evaluated` / `recognition_evaluated`

## 6. Corrections Without Losing History

- Every content correction increments `record_version` and appends an immutable event to `audit_history` distinguishing `actor_type: "system_migration"` from `actor_type: "human_reviewer"`.
- Historical migration and review entries are never deleted or overwritten.
