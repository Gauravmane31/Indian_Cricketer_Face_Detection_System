# Phase 2.4 — Verified Candidate Registry Expansion Report

**Date:** 2026-12-23  
**Project:** `Cricketer_Name_Identifier` (`/run/media/gaurav/New Volume/Edufyi/Cricketer_Name_Identifier`)  
**Registry schema:** `v2.0.0` (preserved intact)  
**Mode:** Evidence-backed metadata proposal generation + human-approval workflow (zero automatic mutation of `data/registry/players.json`, zero image approval, zero model training)

---

## 1. Executive Summary

- **Design principle applied:** Researched metadata for existing unverified players is stored as reviewable proposals in `data/registry/metadata_proposals.json` (`decision: "pending_human_approval"`), and missing Indian cricketers are stored separately in `data/registry/new_player_candidates.json` (`approval_status: "pending_human_approval"`). **No unreviewed metadata was auto-applied**, **no candidate was auto-inserted**, and **no human reviewer identity was fabricated**.
- **All 7 priority women's alternates** from Phase 2.1 were researched first against Tier 1/2/3 cricket sources, with explicit nuance preserved around active domestic/WPL participation versus lack of formal international retirement announcements, and a documented bowling-style variance on Harleen Deol.
- **27 existing unverified players researched in this pass** (`15` women, `12` men): `21` `verified`, `3` `partially_verified`, `3` `conflicting_sources`. The remaining `272` of `299` unverified records remain explicitly `unverified` (zero guessed facts).
- **26 missing Indian cricketer candidates proposed** (`16` men, `10` women), including a domestic-only Ranji Trophy example (`Abhimanyu Easwaran`), recent multi-format men's and women's internationals, and historical pioneers (`C. K. Nayudu`, `Lala Amarnath`, `Vijay Merchant`, `Polly Umrigar`, `Shantha Rangaswamy`, `Diana Edulji`). All `26` were verified absent from the `329` existing IDs/names.
- **Human-in-the-loop workflow implemented** (`src/metadata_review.py` + 3 FastAPI endpoints under `/api/registry/`), supporting all 6 reviewer decisions (`approve_all`, `approve_selected`, `partially_verified`, `conflicting_sources`, `reject`, `unresolved`), strict source-tier overwrite protection, `career_span` bounds validation, `record_version` increments, and immutable `audit_history` appends.

---

## 2. Initial Baseline (Verified Before Phase 2.4 Changes)

| Metric | Exact Value |
|---|---:|
| Registry schema version | `2.0.0` |
| Registered players | `329` (`247` men, `82` women) |
| `metadata_verified` | `30` (`19` men, `11` women — incl. `5` awaiting images) |
| `metadata_status: unverified` | `299` (`228` men, `71` women) |
| Existing `level` field discrepancy observed | `228` men `unverified`, **all `82` women already tagged `international`** (even the `71` with `metadata_status: unverified`), `0` `domestic` |
| Players with local images / awaiting images | `324` / `5` |
| Total local images & review state | `7,687` (`100%` `Pending`, `0` approved) |
| Unresolved duplicate groups / blocked players | `22` (`19` cross-identity, `2` cross-gender, `3` intra-identity) / `30` blocked players |
| `training_eligible` players | `0` |
| Default model backend / `v1` threshold | `facenet_svm` / `0.490850749562907` |

---

## 3. Source Hierarchy & Quality Analysis

| Tier | Sources Used | Verification Handling |
|---|---|---|
| **Tier 1 (Official)** | BCCI (`bcci.tv`), ICC (`icc-cricket.com`), IPL (`iplt20.com`), WPL (`wplt20.com`) | Primary authority for debuts, participation, international retirement announcements, and franchise participation. |
| **Tier 2 (Reputable DBs/Reference)** | ESPNcricinfo (`espncricinfo.com`), Wikipedia, Britannica, Cricket Australia (`cricket.com.au`), CREX | Corroborates full legal names, roles, styles, domestic teams, and debut dates. |
| **Tier 3 (Supplementary)** | Official franchise pages (Delhi Capitals, Gujarat Giants, Mumbai Indians), Indian Express, NDTV, Hindustan Times, WomenCricket.in | Used only as supplementary corroboration; **flagged as conflict** when sole source for a major event (e.g., Ajinkya Rahane's reported July 30, 2026 retirement). |

**URL integrity note:** Web search returned HTTP redirect links for most pages; only **4 verbatim ESPNcricinfo profile URLs** were returned directly and stored in `source_url`:
- `https://www.espncricinfo.com/cricketers/harleen-deol-1110037`
- `https://www.espncricinfo.com/cricketers/ekta-bisht-507106`
- `https://www.espncricinfo.com/cricketers/shikha-pandey-625371`
- `https://www.espncricinfo.com/cricketers/poonam-yadav-625372`

For all remaining citations, `source_url` is explicitly stored as `null` alongside the verified publisher name and `evidence_note`. **Zero URLs were fabricated or guessed.**

---

## 4. Priority 7 Women's Alternates — Research Results

| Player ID | Display Name | Status | Career Span | Career Status | Notable Nuance / Conflict |
|---|---|---|---|---|---|
| `ind_w_harleen_deol` | Harleen Deol | `conflicting_sources` | `2019–present` | `active` | Bowling style varies across sources (right-arm leg break vs occasional spin/off-break); omitted from proposed fields pending human review. |
| `ind_w_ekta_bisht` | Ekta Bisht | `partially_verified` | `2011–present` | `active` | Last ODI Feb 2022 / T20I Mar 2019; no formal international retirement announced; active in WPL/domestic. |
| `ind_w_shikha_pandey` | Shikha Pandey | `partially_verified` | `2014–present` | `active` | Wikipedia lists international span `2014–2023`; no formal retirement announced; active in WPL (Delhi Capitals). |
| `ind_w_poonam_yadav` | Poonam Yadav | `partially_verified` | `2013–present` | `active` | Out of regular India XI; no formal retirement announced; WPL/domestic affiliation noted. |
| `ind_w_rajeshwari_gayakwad` | Rajeshwari Gayakwad | `verified` | `2014–present` | `active` | Slow left-arm orthodox; UP Warriorz / Gujarat Giants WPL; Karnataka & Railways domestic. |
| `ind_w_radha_yadav` | Radha Yadav | `verified` | `2018–present` | `active` | Full name `Radha Prakash Yadav`; Mumbai/Baroda domestic; Delhi Capitals/RCB WPL. |
| `ind_w_taniya_bhatia` | Taniya Bhatia | `verified` | `2018–present` | `active` | Wicketkeeper-batter; Test (2), ODI (19), T20I (53) per BCCI; Punjab & Delhi Capitals WPL. |

---

## 5. Research Breakdown Across All 299 Unverified Existing Players

| Category | Count |
|---|---:|
| Total existing `metadata_status: unverified` records | `299` |
| Researched in Phase 2.4 (`metadata_proposals.json`) | **`27`** (`15` women, `12` men) |
| — `verified` (pending human approval) | `21` |
| — `partially_verified` (pending human approval) | `3` |
| — `conflicting_sources` (pending human approval) | `3` (`Harleen Deol`, `Veda Krishnamurthy`, `Ajinkya Rahane`) |
| — `unverified` (within researched batch) | `0` |
| — `insufficient_evidence` (within researched batch) | `0` |
| Remaining unresearched (kept explicitly `unverified`) | **`272`** |
| Proposals auto-applied to `data/registry/players.json` | **`0`** |

**Verified participation coverage in proposals:**
- **Additional women researched (8):** `Sneh Rana`, `Pooja Vastrakar` *(note: image duplicate conflict remains blocked)*, `Yastika Bhatia` *(note: cross-gender duplicate conflict `dup_6e5598dcd0c1` remains blocked)*, `Poonam Raut` *(alias `Punam Raut`; retired Oct 2026)*, `Veda Krishnamurthy` *(retired July 2025; minor T20I debut date conflict June 11 vs June 23, 2011; cross-gender duplicate conflict `dup_5b56fad9c4ca`)*, `Mansi Joshi`, `Sabbhineni Meghana`, `Priya Punia`.
- **Additional men researched (12):** `Ravichandran Ashwin` *(retired Dec 18, 2024)*, `Ravindra Jadeja` *(T20I retirement June 30, 2024; active Test/ODI)*, `KL Rahul`, `Suryakumar Yadav`, `Rishabh Pant`, `Shreyas Iyer`, `Mohammed Shami`, `Mohammed Siraj`, `Kuldeep Yadav`, `Yuzvendra Chahal`, `Cheteshwar Pujara` *(retired Aug 24, 2025)*, `Ajinkya Rahane` *(July 30, 2026 retirement date reported by Tier 3 NDTV/CREX; flagged for Tier 1 BCCI confirmation)*.

**Proposed field updates across the 27 proposals:**
- `full_name`: `27` | `level`: `27` | `participation_categories`: `27` | `career_status`: `27` | `career_span`: `27` | `playing_role`: `27` | `teams`: `27` | `competitions`: `27` | `batting_style`: `19` | `bowling_style`: `15` | `notes`: `17` | `aliases`: `1` (`Punam Raut`).
- **Important distinction maintained:** IPL and WPL participation adds `"domestic"` to `participation_categories` only when franchise/domestic participation is documented; IPL/WPL participation is **never** equated with international participation.

---

## 6. Human Approval Workflow Implemented

**New module:** `src/metadata_review.py`  
**New FastAPI endpoints** (`backend/app/api/registry_routes.py`):
- `GET /api/registry/metadata-proposals` (filters: `verification_status`, `decision`, `gender`)
- `POST /api/registry/metadata-proposals/{player_id}/review` (explicit human `reviewer`, `decision`, optional `selected_fields`, `notes`)
- `GET /api/registry/candidates` (filters: `gender`, `approval_status`)

**Enforced safeguards in code:**
1. Requires non-empty explicit `reviewer` for all 6 decisions (`approve_all`, `approve_selected`, `partially_verified`, `conflicting_sources`, `reject`, `unresolved`).
2. Strictly blocks modifying `image_review_status`, `dataset_eligibility_status`, `index_status`, `evaluation_status`, `raw_image_count`, `provenance`, or `license_status`.
3. Refuses to overwrite `metadata_verified` records using strictly weaker source tiers (e.g., Tier 3 cannot overwrite Tier 1/2).
4. Validates `career_span` chronological bounds (`1900..2100`, `end_year >= start_year`) and `metadata_sources[]` (`source_tier in {1,2,3}`, non-empty `source_name` & `retrieval_date`, `null` or `http(s)` URL).
5. Increments `record_version` **only** when fields actually change; appends immutable `human_metadata_verification` event to `audit_history`.
6. Uses atomic JSON writes (`tempfile` + `fsync` + `os.replace`).

---

## 7. Files Created / Modified in Phase 2.4

- **Created:**
  - `src/metadata_review.py`
  - `data/registry/metadata_proposals.json`
  - `data/registry/new_player_candidates.json`
  - `tests/test_phase2_4_metadata.py`
  - `backend/tests/test_phase2_4_api.py`
  - `reports/PHASE_2_4_VERIFIED_REGISTRY_EXPANSION_REPORT.md`
  - `reports/PHASE_2_4_NEW_PLAYER_CANDIDATES.md`
- **Modified:**
  - `backend/app/api/registry_routes.py` (added 3 lightweight `/api/registry/*` endpoints; existing routes untouched)
- **Untouched:**
  - `data/registry/players.json`, `data/registry/backups/players_v1_0_0_backup.json`, `data/metadata/review_audit_log.jsonl`, `models/*`, `src/player_registry.py`, `src/registry_schema.py`, `frontend/*`.

---

## 8. Remaining Coverage Gaps & Recommended Next Phase

- `272` existing unverified men's (`216`) and women's (`56`) players still need authoritative BCCI/ICC/ESPNcricinfo metadata verification in future batches.
- Pre-existing schema discrepancy: `71` women's records have `level: "international"` with `metadata_status: "unverified"` from Phase 2.1/1.0.0 seeding; human review should confirm each record's `level` directly against official records.
- Homonym policy note confirmed by tests: adding a disambiguated record sharing a name with an existing *undisambiguated* record (e.g., `ind_m_amit_mishra` with `homonym_disambiguator: null`) is conservatively blocked until both records receive explicit disambiguators.
- **Recommended next step:** Human reviewer approves/rejects the `27` proposals (starting with the `7` priority women's alternates) and decides which of the `26` new candidates to insert before moving into **Phase 2.5 (Authorized Image Sourcing & Provenance Infrastructure)** and **Phase 2.6 (Human Image Review & Duplicate Resolution)**.
