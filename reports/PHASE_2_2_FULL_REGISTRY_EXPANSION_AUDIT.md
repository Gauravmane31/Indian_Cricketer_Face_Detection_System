# Phase 2.2 — Full Indian Cricketer Registry Expansion Audit and Design

**Date:** 2026-12-23  
**Project:** `Cricketer_Name_Identifier` (`/run/media/gaurav/New Volume/Edufyi/Cricketer_Name_Identifier`)  
**Mode:** Strictly read-only audit and architecture design (no training, no dataset modification, no code edits, no model changes)

> **Epistemic labels used throughout this document:**
> - **[FACT]** — Verified directly from live files on disk during this audit.
> - **[RECOMMENDATION]** — Proposed engineering design for future phases.
> - **[UNRESOLVED]** — Cannot be verified from the repository and requires human input or external authoritative records.

---

## 1. Executive Summary

- **[FACT]** The repository currently holds a clean, extensible **329-player registry (`schema_version: 1.0.0`)** covering `247` men's and `82` women's Indian cricketers, backed by a read-only audit of **`7,687` real local image files** (`324` folders from Kaggle `aviratgupta/indian-cricketers-dataset`), a **23-player first-cohort candidate list** (`15` men, `8` women), a modular `FaceNet + Prototype Cosine / Cosine-NN / SVM` recognition engine, selectable backend wiring in FastAPI (`RECOGNITION_BACKEND`), and a React **Player Explorer + Dataset Manager** UI.
- **[FACT]** Production serving remains strictly on the preserved **`v1` five-player `facenet_svm` baseline** (`v1.0.0-svm-5class`, threshold `0.490850749562907`). **`models/prototype_index/` does not exist**, **`0` images are human-approved**, **`7,687` images are `Pending`**, and **`19` unresolved cross-identity duplicate groups** (including `2` cross-gender collisions) block **`30` players**.
- **[FACT]** The current `v1.0.0` registry schema and `PrototypeRetriever` have concrete architectural limitations that would block safe scaling to *thousands* of international, domestic, retired, and historical Indian cricketers—most notably: (a) homonym/same-name collision rejection in `find_duplicate_identities()`, (b) missing factual source citations, career years, and record versions, (c) single-centroid-only prototypes with no index versioning/activation/rollback manifest, and (d) hardcoded `OpenSetRejector` uncertainty margins inside `InferenceService`.
- **[RECOMMENDATION]** Execute expansion incrementally across **Phases 2.3 → 7** with strict data-readiness gates, factual source citations for every metadata field, multi-prototype-capable versioned indexes, and independent open-set threshold calibration.

---

## 2. Current Project Baseline

All values below are **[FACT]** verified directly from live disk files (zero estimates):

| Baseline Metric | Exact Value | Source |
|---|---:|---|
| Total registered players | **`329`** | `data/registry/players.json` |
| Men's registered players | **`247`** (`245` with images, `2` awaiting images) | `data/registry/players.json` |
| Women's registered players | **`82`** (`79` with images, `3` awaiting images) | `data/registry/players.json` |
| By documented level | `international`: **`101`**, `unverified`: **`228`**, `domestic`: **`0`** | `data/registry/players.json` |
| By career status | `active`: **`13`**, `retired`: **`11`**, `historical`: **`3`**, `emerging`: **`3`**, `unverified`: **`299`** | `data/registry/players.json` |
| Players with `metadata_verified: true` | **`30`** (`19` men, `11` women — incl. `5` awaiting images) | `data/registry/players.json` |
| Players awaiting metadata verification | **`299`** | `data/registry/players.json` |
| Players with local images | **`324`** (`245` men, `79` women) | `data/registry/players.json` |
| Players with approved images (`>=1`) | **`0`** | `data/metadata/training_readiness.json` |
| Players with insufficient data (`<10` raw) | **`1`** (`Ravi Shastri`, `9` raw images) | `data/registry/players.json` |
| Players missing authorized images (`0` raw) | **`5`** (`2` men, `3` women) | `data/registry/players.json` |
| Players blocked by duplicate conflicts | **`30`** (`16` men, `14` women) | `data/metadata/duplicate_groups.json` |
| Total duplicate groups | **`22`** (`19` cross-identity, `2` cross-gender, `3` intra-identity) | `data/metadata/duplicate_groups.json` |
| Unresolved duplicate groups | **`22`** (`0` resolved) | `data/metadata/duplicate_groups.json` |
| Total local images scanned | **`7,687`** (`6,107` men, `1,580` women) | `data/metadata/large_scale_manifest.csv` |
| Images by integrity status | `valid`: **`7,633`**, `duplicate`: **`24`**, `unsupported_format` (`.gif`): **`17`**, `corrupt`/`>25 MP`: **`13`** | `data/metadata/large_scale_quality_summary.json` |
| Images by approval status | `Pending`: **`7,687`**, `Approved`: **`0`**, `Rejected`: **`0`**, `Uncertain`: **`0`** | `data/metadata/training_readiness.json` |
| Manifest provenance completeness | Missing `attribution_note`: **`0`**, missing `retrieval_date`: **`0`**, missing `sha256`: **`0`** | `data/metadata/large_scale_manifest.csv` |
| License status across all `7,687` rows | `cc0_declared_unverified_third_party_rights` (**`7,687/7,687`**) | `data/metadata/large_scale_manifest.csv` |
| First-cohort candidates (`metadata_verified`, clean, `>=15`) | **`23`** (`15` men / `375` imgs, `8` women / `160` imgs, `0` approved) | `data/metadata/first_cohort.json` |
| Active model backend (`model_selection.json`) | **`facenet_svm`** (`v1.0.0-svm-5class`, `5` men's classes, `0` women's) | `models/model_selection.json` |
| Preserved `v1` rejection threshold | **`0.490850749562907`** (`provisional: false`) | `models/rejection_threshold.json` |
| `models/prototype_index/` present? | **No (`absent`)** | Filesystem check |
| `dataset_review_decisions.json` / `duplicate_review_decisions.json` | **Both absent** (`0` real human decisions) | Filesystem check |
| `review_audit_log.jsonl` lines | **`5`** *(historical pytest artifact lines disclosed in Phase 2.1)* | `data/metadata/review_audit_log.jsonl` |
| Individual `career_start` / `career_end` / `metadata_sources` / `record_version` | **Unavailable (`not in schema`)** | `data/registry/players.json` |
| Verified non-cricketer unknown evaluation set | **Unavailable** | Repository audit |
| Live FaceNet `v1` architecture comparison (small held-out `n=13`/`n=81`) | `facenet_prototype_cosine`: `1.0` top-1, `1.0` known acc., `1.0` unk. rej., `0.0` FAR @ val thr `0.753474` | `reports/evaluation_extended/live_architecture_comparison.json` |

---

## 3. Existing Registry Architecture (Files Audited)

- **[FACT] Core ML & registry modules inspected:**
  - `src/player_registry.py` (693 lines) — builds `data/registry/players.json`, normalizes names/aliases, runs `find_duplicate_identities()`, provides `register_new_player()`.
  - `src/dataset_ingestion.py` (388 lines) — scans `data/downloads/indian-cricketers-dataset/indian cricketer/`, validates decode/resolution/SHA-256, logs `save_review_decision()` & same-player-only `save_batch_review_decisions()`.
  - `src/duplicate_review.py` (255 lines) — builds exact SHA-256 duplicate groups (`22`), sorts cross-gender first, supports 5 human decisions, appends to `review_audit_log.jsonl`.
  - `src/training_readiness.py` (206 lines) — enforces `min_approved_images` + blocks unresolved cross-identity conflicts + exposes `get_training_eligible_player_ids()`.
  - `src/recognition_engine.py` (303 lines) — `l2_normalize`, `FaceAligner`, `OpenSetRejector`, `PrototypeRetriever`, `CosineNNRetriever`.
  - `src/benchmark_architectures.py` (202 lines) — synthetic scalability benchmark (`5→324`) and live FaceNet comparison.
  - `src/gender_evaluation.py` (104 lines) — independent men's/women's coverage & evaluation summary.
  - `src/first_cohort.py` (206 lines) — `15` men / `8` women verified clean candidate selector + priority duplicate queue.
  - `src/config.py` (73), `src/predict.py` (417), `src/preprocessing.py` (86), `src/face_detector.py` (43), `src/embedding_svm.py` (125).
- **[FACT] Backend & Frontend modules inspected:**
  - `backend/app/core/config.py` (53), `backend/app/services/model_service.py` (325), `backend/app/services/inference_service.py` (366), `backend/app/api/routes.py` (214), `backend/app/api/registry_routes.py` (412).
  - `frontend/src/App.tsx` (911), `frontend/src/pages/DatasetManager.tsx` (702), `frontend/src/pages/Players.tsx` (316), `frontend/src/pages/Performance.tsx` (425).
- **[FACT] Test suites inspected:**
  - `tests/test_pipeline.py` (732), `tests/test_large_scale.py` (124), `tests/test_phase2_review.py` (163).
  - `backend/tests/test_api.py` (404), `backend/tests/test_registry_api.py` (115), `backend/tests/test_phase2_api.py` (123), `backend/tests/test_production_integration.py` (180).
  - `frontend/src/App.test.tsx` (301), `frontend/src/pages/RegistryPages.test.tsx` (194).

---

## 4. Current Coverage and Data-Quality Gaps

1. **[FACT] Extreme metadata gap:** `299/329` players (`90.9%`) have `unverified` `playing_role`, `batting_style`, `career_status`, empty `teams`, and empty `competitions`; `300/329` have `unverified` `bowling_style`; `228/329` have `unverified` `level`.
2. **[FACT] Zero domestic-level coverage verified:** `0` players are currently tagged `domestic`. All `101` classified entries are `international`.
3. **[FACT] Gender representation gap:** Active `v1` model covers `5` men's players and **`0` women's players**. Women's folders contain `20%` fewer raw images per player (`20` vs `25`).
4. **[FACT] Detector yield gap:** In the stratified `n=240` Haar audit, single-face detection succeeded on **`66.7%`** of men's images vs **`56.7%`** of women's images (`15.8%` vs `8.3%` no-face drop rate).
5. **[FACT] Unresolved duplicate contamination:** `19` cross-identity exact SHA-256 duplicate groups (including `2` cross-gender collisions) block `30` players. Near-duplicate (`pHash`) cross-identity auditing has **not** yet been run across all `7,687` files (only on the `242`-image `v1` subset).
6. **[FACT] Registry schema limitations (`v1.0.0`):**
   - `find_duplicate_identities()` treats identical normalized names as hard errors — **homonyms (two distinct Indian cricketers with the same name) cannot coexist**.
   - `make_player_id()` derives IDs from name + gender only (no disambiguator or immutable external reference ID).
   - No `career_start_year` / `career_end_year`, `metadata_sources[]`, `record_version`, `audit_history[]`, or `lifecycle_stage`.
   - `unique_image_count` in `players.json` is counted **per folder** (`6,103 + 1,580 = 7,683`), not globally deduplicated (`7,633` valid unique).
7. **[FACT] Single-prototype & unversioned index limits:** `PrototypeRetriever` stores 1 centroid per player with no multi-prototype support, no index manifest/checksum/activation pointer, and no atomic rollback. `InferenceService._face_result_prototype()` hardcodes `OpenSetRejector`'s `uncertain_margin=0.08` / `uncertain_band=0.05` instead of reading index-calibrated parameters.
8. **[FACT] Licensing gap:** `7,687/7,687` local files rely on Kaggle's uploader-declared `CC0` tag; third-party photograph copyright and publicity rights remain **unverified**.

---

## 5. Proposed Registry Schema (`v2.0.0`) — [RECOMMENDATION]

Keep every existing `v1.0.0` `player_id` intact (backward compatible) and store schema `v2.0.0` records in JSON (or SQLite once player count exceeds ~`2,000` for indexed queries):

```json
{
  "schema_version": "2.0.0",
  "player_id": "ind_m_virat_kohli",
  "external_ids": {
    "wikidata_qid": null,
    "espncricinfo_id": null
  },
  "full_name": "Virat Kohli",
  "display_name": "Virat Kohli",
  "homonym_disambiguator": null,
  "aliases": ["V Kohli"],
  "gender_category": "men",
  "competition_categories": ["Test", "ODI", "T20I", "IPL", "first_class"],
  "cricket_level": "international",
  "career_status": "active",
  "career_span": { "start_year": null, "end_year": null, "verified": false },
  "teams": ["India", "Royal Challengers Bengaluru", "Delhi"],
  "playing_role": "batter",
  "batting_style": "right_hand_bat",
  "bowling_style": "right_arm_medium",
  "lifecycle_stage": "image_awaiting_human_review",
  "metadata_verification": {
    "status": "verified",
    "verified_by": null,
    "verified_at_utc": null,
    "sources": [
      { "field_group": "core_identity", "source_type": "official_record", "url": null, "retrieved_at": null, "note": "Populate from authoritative record in Phase 2.4" }
    ]
  },
  "dataset_stats": {
    "source_folder": "Virat Kohli",
    "raw_images": 25,
    "valid_unique_global": 25,
    "approved_images": 0,
    "pending_images": 25,
    "rejected_images": 0,
    "uncertain_images": 0,
    "duplicate_conflict_count": 0
  },
  "eligibility": {
    "training_eligible": false,
    "indexed_in_versions": [],
    "tested_in_eval_versions": []
  },
  "record_version": 1,
  "audit_history": []
}
```

### Identity Integrity Rules
- **Never key identity on display name alone.** Always join on immutable `player_id`.
- **Support homonyms:** Allow identical `display_name` values when `homonym_disambiguator` (e.g., `state_birthyear_role` or `external_ids.wikidata_qid`) differs; only flag a collision when both normalized name/alias **and** disambiguator overlap (or disambiguator is absent).
- **Alias uniqueness:** Maintain a separate alias index pointing to one or more candidate `player_id`s (never silently overwrite).
- **No automatic merges** and **no identity inference from facial appearance**.
- **Preserve all 329 existing `player_id` strings** during migration from `v1.0.0` → `v2.0.0`.

---

## 6. Player Inclusion and Identity-Verification Policy — [RECOMMENDATION]

| Category | Inclusion Eligibility Rule | Required Verification Evidence |
|---|---|---|
| **International (Men & Women)** | Any player with ≥ 1 official Test, ODI, or T20I appearance for India | Authoritative scorecard/board/encyclopedia reference + verified dates |
| **Domestic (Men & Women)** | Any player with ≥ 1 official First-Class (Ranji/Duleep/Irani), List A (Vijay Hazare/Senior Women's One Day), T20 (Syed Mushtaq Ali/Senior Women's T20), IPL, or WPL appearance | Official competition or board record |
| **Former / Retired** | Same participation rules as above, `career_status: "retired"` | Career end year or official retirement announcement if known |
| **Historical** | Pre-modern documented international or major First-Class Indian cricketers where verifiable archival records & appropriately licensed photos exist | Historical archive citation; mark unavailable attributes explicitly |
| **Other Competitive** | Documented India A, U-19 World Cup, or recognized state/zonal senior competitions (clearly tagged `level: "domestic_other"`) | Official squad/match record |
| **Excluded / Out-of-scope** | Undocumented amateur/club/recreational players or private individuals | Explicitly out of scope; never enroll |

---

## 7. Candidate Expansion Workflow — [RECOMMENDATION]

Strict 11-step state machine separating **8 explicit lifecycle stages** (`candidate` → `metadata_verified` → `image_available` → `image_awaiting_human_review` → `image_approved` → `player_training_eligible` → `player_indexed` → `player_recognition_tested`):

1. **Candidate player discovery** (authoritative rosters, never scraped arbitrarily).
2. **Identity & cricket-participation verification** (confirm official appearances & era).
3. **Duplicate-name, homonym & alias check** (check normalized keys + disambiguators).
4. **Stable `player_id` assignment** (immutable; append `_<disambiguator>` only for homonyms).
5. **Metadata source recording** (URL/title/date per field group; leave unknown fields `null`/`unverified`).
6. **Image-source recording** (origin, retrieval date, original filename, SHA-256).
7. **Image rights & license review** (per-image license verification & attribution text).
8. **Human image identity review** (visual confirmation via Dataset Manager, never filename trust).
9. **Exact (`SHA-256`) + near-duplicate (`pHash`) detection** (global across ALL players & genders).
10. **Dataset eligibility evaluation** (≥ `min_approved_images`, zero unresolved conflicts, quality check).
11. **Approval, indexing & immutable audit history** (append-only JSONL + versioned manifest).

> **Invariant:** A record having `image_available` must **never** advance to `player_training_eligible` without passing Steps 7–10.

---

## 8. Image Provenance and Rights Workflow — [RECOMMENDATION]

- Track per-image fields: `source_url`, `source_type` (`wikimedia_commons`, `official_press_permitted`, `licensed_dataset`, `kaggle_unverified`), `license_spdx`, `attribution_required`, `attribution_text`, `rights_verified` (`bool`), `rights_verified_by`, `rights_verified_at_utc`.
- **Policy gate:** Support configurable `REQUIRE_VERIFIED_RIGHTS=true|false` (default `true` for any public redistribution/demo build; local academic experiments must display the unverified-rights banner).
- **Never** bypass website access controls, robots/ToS restrictions, or assume publicly reachable images are licensed for reuse.

---

## 9. Scalable Recognition Architecture — [RECOMMENDATION]

### A. Single vs. Multiple vs. Hybrid Prototypes
| Strategy | Pros | Cons | Recommendation |
|---|---|---|---|
| **Single average centroid** | Tiny (`~2 KB/player`), fastest (`0.08 ms` @ 324 IDs), smooths minor noise | Blurs large appearance shifts (age, beard/no-beard, side profile, lighting) | Good initial baseline for `v2.0` (`23–324` players) |
| **Multi-prototype (k=2–4 sub-centers/player)** | Captures distinct eras/angles/facial hair via k-means or medoids on approved embeddings | `2–4×` storage, slightly higher risk of overfitting noisy crops / false accepts | Evaluate empirically against single centroid once reviewed data exists |
| **Hybrid (primary centroid + outlier-checked sub-prototypes)** | Best robustness for historical/retired players spanning decades | Slightly more index build logic | **Recommended empirical target for Phase 3/4** |

### B. Incremental Versioned Index Design
```text
models/indexes/
  active_index.json                     # Atomic pointer: {"version": "proto_v2_2026_12_30", "sha256": "..."}
  proto_v2_2026_12_30/
    prototype_centroids.npz             # Float32 L2-normalized vectors + player_id_index map
    prototype_meta.json                 # Schema, embedder key/hash, approved manifest SHA-256,
                                        # calibrated reject_threshold, uncertain_margin, uncertain_band
    index_integrity.json                # Vector finiteness, norm=1.0 checks, row count, SHA-256 checksums
```
- **Incremental add:** Append new approved player's embedding(s) → write a **new** immutable version directory → verify checksums, zero NaN/Inf, unit norms, and regression smoke tests → atomically flip `active_index.json`.
- **Player removal / identity correction:** Rebuild only that player's entry (or mark tombstone in new version directory); never mutate old index directories in place.
- **Rollback:** Repoint `active_index.json` to the previous validated version directory in `< 1 s`.
- **Calibration metadata coupling:** `InferenceService` must read `reject_threshold`, `uncertain_margin`, and `uncertain_band` directly from the active index's `prototype_meta.json` instead of hardcoding values.
- **Preservation:** The `v1` SVM model remains completely independent in `models/face_embedding_svm.joblib` + `models/rejection_threshold.json`.

### C. Search Scalability (Exact Cosine vs. ANN)
- **[FACT]** Measured exact cosine search across `324` identities (`512`-D) takes **`0.083 ms`** mean query time (`630 KB`).
- **[RECOMMENDATION]** Exact BLAS matrix multiply (`q @ C.T`) remains `< 1 ms` up to **`~10,000+` players** (`10,000 × 512 × 4 B ≈ 20 MB`). **Do NOT introduce FAISS/Milvus/Qdrant/ANN** unless real measured latency or memory exceeds budget (e.g., `> 25,000` vectors).

### D. Open-Set Recognition & Thresholding
- Preserve 4 explicit outcomes: **`recognized`**, **`uncertain`**, **`unknown`**, **`invalid_image`**.
- **Never** treat raw cosine similarity as a calibrated probability.
- **Never** reuse the `v1` SVM threshold (`0.490850749562907`) for Prototype Cosine (completely different score space; live benchmark showed Prototype Cosine val threshold around `0.753474` on `v1`'s tiny splits).
- Select thresholds strictly on **validation data** containing **both** held-out known images (men & women) and **disjoint unknown identities** (other cricketers **plus** non-cricketers).

---

## 10. Multiple-Face Recognition Design — [RECOMMENDATION]

Pipeline executed strictly per image with **zero** contextual/jersey/position shortcuts:
1. **Detect all faces:** Upgrade evaluation beyond Haar Cascade (e.g., benchmark lightweight OpenCV YuNet / DNN detector vs. Haar—especially important given the measured `10%` women's single-face yield gap) with deterministic left-to-right ordering.
2. **Independent quality gate per face:** Bounding-box bounds, minimum face size (`>= 48–60 px`), blur (Laplacian), brightness/contrast, border clipping, pose/aspect ratio.
3. **Align each face independently** (`FaceAligner`, safe fallback if landmarks missing).
4. **Batched embedding extraction** (one FaceNet call for all `K` valid faces in the photo).
5. **Vectorized cosine lookup** (`embeddings @ centroids.T`) returning top-4 candidates per face.
6. **Independent 4-state `OpenSetRejector`** per face (`recognized` / `uncertain` / `unknown` / quality-flagged).
7. **Return one structured entry per detected face**, preserving mixed outcomes (e.g., 2 recognized + 1 uncertain + 2 unknown in the same group photo). Never identify private individuals.

---

## 11. Evaluation Strategy — [RECOMMENDATION]

- **Strict partitioning:**
  - *Photograph/source-disjoint* splits across train / val / test (no crop or variant of the same source photo crosses partitions; enforce both `SHA-256` and global `pHash` checks).
  - *Player-disjoint* unknown partitions (`unknown_calibration` vs `unknown_test`), including **both other cricketers AND non-cricketers** (and separate men's/women's unknown sets).
- **Subgroup slices to report (with Wilson 95% CIs & exact denominators):**
  - Men's vs. Women's cohorts (never pooled blindly).
  - Similar-looking player pairs (hard negatives / sibling & teammate confusion).
  - Cross-era / career-period photos (young vs. veteran).
  - Camera/lighting/blur/pose degradation & group/multi-face photos.
  - Per-player F1 + macro-averaged metrics.
- **Metrics:** Top-1, Top-3/Top-5, Precision, Recall, Macro F1, FAR, FRR, Unknown Rejection Recall, Coverage, Accuracy-among-accepted, Face Detection Recall (men vs women), Multi-face exact-match rate, Latency (p50/p95), Index RAM/disk size.
- **Explicit separation of evidence tiers (never combined):**
  1. Synthetic unit/scalability tests
  2. Small exploratory cohorts (`n < 20` per class)
  3. Held-out source-disjoint evaluation
  4. Real-world field performance (not claimed until independently validated)

---

## 12. Dependency-Aware Implementation Roadmap

| Phase | Objective | Key Files / Modules | Preconditions | Tests & Acceptance Criteria | Key Risk & Rollback |
|---|---|---|---|---|---|
| **2.2 (Current)** | Read-only audit & design | `reports/PHASE_2_2_FULL_REGISTRY_EXPANSION_AUDIT.md` | None | Git status clean of unintended edits; v1 untouched | Zero risk (read-only) |
| **2.3** | Registry schema `v2.0.0`, homonym support & inclusion policy | `src/player_registry.py`, `src/registry_schema.py`, migration script, `tests/test_large_scale.py` | Phase 2.2 approved | All 329 existing IDs preserved; homonym test passes; schema validation passes | Keep `players.v1.backup.json` |
| **2.4** | Verified candidate registry expansion (international, domestic, historical, WPL/IPL) | `data/registry/players.json`, registry CLI/API | Phase 2.3 | Authoritative source citation required for every `verified` field; 0 invented metadata | Revert JSON snapshot |
| **2.5** | Image sourcing, rights tracking & global `pHash` near-duplicate audit | `src/dataset_ingestion.py`, `src/duplicate_review.py` | Phase 2.4 | Per-image license fields populated; global `pHash` audit run across all local files | Read-only source folders preserved |
| **2.6** | Human review of first cohort (`23`+) + P1/P3 duplicate resolution | Dataset Manager UI, `data/metadata/*_decisions.json` | Phase 2.5 | ≥10 approved unique imgs/player & 0 unresolved conflicts for every training-eligible player | Append-only audit log preserved |
| **3** | Expanded embedding cache + versioned multi-prototype index build | `src/recognition_engine.py`, `src/index_builder.py`, `models/indexes/` | Phase 2.6 (`>=1` eligible cohort) | Reproducible build, checksum verification, incremental add/remove, atomic rollback test | Repoint `active_index.json` or keep `facenet_svm` |
| **4** | Open-set evaluation (men vs women, known vs cricketer & non-cricketer unknowns) | `src/gender_evaluation.py`, `src/evaluate_index.py` | Phase 3 | Independent val threshold calibration; Wilson CIs; single vs multi-prototype comparison | Do not activate if regression vs v1 on shared subset |
| **5** | Multi-face recognition upgrade (benchmark YuNet/DNN vs Haar) | `src/face_detector.py`, `backend/app/services/inference_service.py` | Phase 4 | Group-photo test suite (mixed known/unknown/uncertain/blur); improved women's face recall | Keep Haar selectable behind flag |
| **6** | Full-scale latency, memory, concurrency & reliability benchmark | `src/benchmark_architectures.py`, `backend/tests/` | Phase 5 | Measured p50/p95 cold/warm/batch latency & RAM at target class count | Tune batch size / rollback index |
| **7** | Controlled production rollout (`active_index.json` activation) | `backend/app/services/model_service.py`, `frontend/` | Phase 6 passed | Smoke E2E verified, UI displays exact version/index/limitations, rollback tested | Flip `RECOGNITION_BACKEND=facenet_svm` immediately |

---

## 13. Risks and Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Cross-identity / cross-gender label pollution | **Critical** | Global SHA-256 + pHash scan, mandatory human review, unresolved conflicts block training |
| Homonym collisions as domestic scale grows | **High** | Schema `v2.0.0` `homonym_disambiguator` + external IDs |
| Haar Cascade gender bias (`56.7%` women vs `66.7%` men) | **High** | Benchmark modern DNN detector (e.g., YuNet) in Phase 5; never auto-delete no-face photos |
| Unverified third-party copyright / publicity rights | **High** | Per-image `rights_verified` gate + Wikimedia/authorized sources for expansion |
| Over-confident open-set false accepts at large `N` | **High** | Calibrate rejection threshold & margin on **validation** unknowns (cricketers + non-cricketers) separately for each index version |
| Accidental regression or silent fallback to v1 | **Medium** | Atomic `active_index.json`, strict no-fallback behavior when `prototype_cosine` is explicitly requested |
| Audit log pollution from automated tests | **Medium** | Always isolate `AUDIT_LOG_PATH` and decision files in `tmp_path` (fixed in Phase 2.1) |

---

## 14. Exact Files Future Phases Should Modify (Not Modified in Phase 2.2)

- **Phase 2.3–2.4:** `src/player_registry.py`, new `src/registry_schema.py`, `data/registry/players.json`, `backend/app/api/registry_routes.py`, `frontend/src/pages/Players.tsx`
- **Phase 2.5–2.6:** `src/dataset_ingestion.py`, `src/duplicate_review.py`, `src/training_readiness.py`, `frontend/src/pages/DatasetManager.tsx`
- **Phase 3–4:** `src/recognition_engine.py`, new `src/index_builder.py`, `src/gender_evaluation.py`, `src/benchmark_architectures.py`, `models/indexes/` (new directory only)
- **Phase 5–7:** `src/face_detector.py`, `backend/app/services/model_service.py`, `backend/app/services/inference_service.py`, `frontend/src/App.tsx`, `frontend/src/pages/Performance.tsx`

---

## 15. Items That Must Remain Untouched

- `models/face_embedding_svm.joblib`
- `models/best_model.keras`
- `models/class_mapping.json`
- `models/model_selection.json` (`selected_backend: "facenet_svm"`)
- `models/rejection_threshold.json` (`0.490850749562907`)
- `models/model_metadata.json`, `models/training_history.json`, `models/training_metadata.json`
- `data/downloads/indian-cricketers-dataset/` (original raw downloads)
- `data/raw/`, `data/processed/`, `data/splits/` (`v1` dataset snapshot)
- `data/metadata/human_review.csv` and `data/metadata/review_audit_log.jsonl` (historical logs)
- `reports/evaluation/`, `reports/baseline_before_large_scale_upgrade/`, `reports/evaluation_extended/live_architecture_comparison.json`

---

## Unresolved Questions Requiring Human Input

1. **[UNRESOLVED]** Which authoritative external reference source (e.g., Wikidata QIDs, official BCCI/ICC records, or curated CSV) should be used in Phase 2.4 to populate `metadata_sources[]` and domestic-level coverage?
2. **[UNRESOLVED]** For local academic testing vs. portfolio publication, do you want `REQUIRE_VERIFIED_RIGHTS=true` (strict exclusion of Kaggle unverified-rights photos) or a local-only academic mode retaining the rights disclaimer?
3. **[UNRESOLVED]** Will you provide or authorize a separate **non-cricketer unknown evaluation set** (openly licensed) so open-set FAR can be evaluated beyond Indian cricketers?
4. **[UNRESOLVED]** Should the 2 women's alternates needed to reach `10` verified women's cohort players be drawn from the 7 listed clean players (*Harleen Deol*, *Ekta Bisht*, *Shikha Pandey*, *Poonam Yadav*, *Rajeshwari Gayakwad*, *Radha Yadav*, *Taniya Bhatia*)?
