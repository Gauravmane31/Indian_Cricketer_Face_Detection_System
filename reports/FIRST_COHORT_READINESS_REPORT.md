# FIRST COHORT READINESS REPORT

**Date:** 2026-12-23  
**Threshold:** `min_approved_images = 10`  
**Machine Report:** [data/metadata/first_cohort.json](../data/metadata/first_cohort.json)

---

## 1. Readiness Summary (Honest Pre-Review Baseline)

| Group | Selected Players | Total Images | Valid Unique | Approved | Pending | Rejected | Uncertain | Dup Conflicts | Ready for Training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Men's Cohort** | **15** | 375 | 375 | **0** | 375 | 0 | 0 | 0 | **0** |
| **Women's Cohort** | **8** | 160 | 159 | **0** | 160 | 0 | 0 | 0 | **0** |
| **Overall First Cohort** | **23** | **535** | **534** | **0** | **535** | **0** | **0** | **0** | **0** |

*(Global dataset across all 329 registered players: `7,687` pending, `0` approved, `19` unresolved cross-identity duplicates blocking `30` non-cohort players, `5` missing authorized images, `1` insufficient data: `Ravi Shastri` with `9` raw images.)*

## 2. Audit Finding Fixed During Phase 2.1

- Inspecting `data/metadata/review_audit_log.jsonl` revealed **5 historical test lines** (`reviewer-1`, `pytest-reviewer` on `Smriti Mandhana/Image_1.jpg`) appended by two earlier unit tests that monkeypatched `REVIEW_OVERRIDES_PATH` without monkeypatching `AUDIT_LOG_PATH`.
- **Both tests are now fixed** to isolate `AUDIT_LOG_PATH` into `tmp_path`.
- Per the safeguard *"Do not change historical review decisions,"* those existing log lines were **left intact** and are disclosed transparently here. Both `dataset_review_decisions.json` and `duplicate_review_decisions.json` remain absent (**`0` real human decisions recorded**).

## 3. Safeguard Verification Checklist

- [x] `0` images automatically approved.
- [x] `0` player identities automatically corrected or merged.
- [x] `0` unresolved duplicate groups removed.
- [x] Original dataset images untouched (`data/downloads/`, `data/raw/`, `data/processed/`, `data/splits/`).
- [x] Existing `v1` model artifacts & threshold (`0.490850749562907`) untouched.
- [x] `models/prototype_index/` **not created** (no unapproved index generated).
- [x] Expanded training remains strictly disabled (`get_training_eligible_player_ids()` returns `[]`).
