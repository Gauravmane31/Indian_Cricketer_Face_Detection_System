# Phase 2.4 — New Indian Cricketer Candidates Proposal

**Date:** 2026-12-23  
**Data file:** `data/registry/new_player_candidates.json`  
**Status:** **`0` inserted into `data/registry/players.json`** — all `26` proposals are `pending_human_approval`.

> **Important:** These records are candidate proposals, **not** registered players. Every candidate was verified absent from all `329` existing player IDs, display names, and aliases via `check_candidate_collisions()`. No images were downloaded and no licenses were assumed.

---

## Summary

- **Total candidates proposed:** `26` (`16` men, `10` women)
- **Men's recent internationals:** `10`
- **Men's domestic-only (Ranji Trophy / India A):** `1` (`Abhimanyu Easwaran` — explicitly demonstrates non-international eligibility under Phase 2.3 inclusion policy)
- **Men's historical legends:** `5`
- **Women's recent internationals:** `5`
- **Women's historical pioneers:** `2`
- **Women's queued for primary-source debut/role check:** `3` (intentionally left with empty `sources[]` and `career_span: null`)

---

## 1. Men's Candidates (`16`)

| Candidate Key | Proposed Name | Level / Participation | Career Span | Role | Evidence Summary | Unresolved Questions / Notes |
|---|---|---|---|---|---|---|
| `cand_m_abhishek_sharma` | Abhishek Sharma | `international` (`international`, `domestic`) | `2024–present` | `all_rounder` | T20I debut 2024-07-06 vs Zimbabwe; 2026 T20 WC squad | Check domestic homonyms; verify state team & bowling style on BCCI. |
| `cand_m_arshdeep_singh` | Arshdeep Singh | `international` (`international`) | `2022–present` | `bowler` | T20I 2022-07-07, ODI 2022-11-25; 2024/2026 T20 WC | Confirm Punjab/IPL team entries from BCCI/IPL official profiles. |
| `cand_m_nitish_kumar_reddy` | Nitish Kumar Reddy | `international` (`international`) | `2024–present` | `all_rounder` | T20I 2024-10-06, Test 2024-11-22, ODI 2025-10-19 | Confirm domestic state and IPL franchise metadata. |
| `cand_m_harshit_rana` | Harshit Rana | `international` (`international`, `domestic`) | `2024–present` | `bowler` | Test 2024-11-22, T20I 2025-01-31, ODI 2025-02-06 | Confirm domestic state association from BCCI records. |
| `cand_m_sai_sudharsan` | Sai Sudharsan *(alias: `B Sai Sudharsan`)* | `international` (`international`) | `2023–present` | `batter` | ODI 2023-12-17, T20I 2024-07-07, Test 2025-06-20 | Verify full legal name and domestic/IPL team list. |
| `cand_m_sarfaraz_khan` | Sarfaraz Khan | `international` (`international`, `domestic`) | `2024–present` | `batter` | India Test Cap `#311` (Feb 2024 vs England); Ranji Trophy | Verify exact debut date and Mumbai team directly from BCCI scorecard. |
| `cand_m_dhruv_jurel` | Dhruv Jurel | `international` (`international`, `domestic`) | `2024–present` | `wicketkeeper_batter` | India Test Cap `#312` (Feb 2024 vs England); UP | Confirm white-ball debuts and IPL franchise history. |
| `cand_m_akash_deep` | Akash Deep | `international` (`international`, `domestic`) | `2024–present` | `bowler` | India Test Cap `#313` (Feb 2024 vs England); Bengal | Confirm bowling style and IPL teams. |
| `cand_m_rajat_patidar` | Rajat Patidar | `international` (`international`, `domestic`) | `2024–present` | `batter` | Test debut Visakhapatnam (Feb 2024); MP Ranji | Confirm ODI debut date and IPL franchise entry (Tier 3 source used). |
| `cand_m_tilak_varma` | Tilak Varma | `international` (`international`, `domestic`) | `null` *(unverified)* | `batter` | White-ball India international & MI IPL batter | Verify exact T20I/ODI debut dates from BCCI before setting `career_span`. |
| `cand_m_abhimanyu_easwaran` | Abhimanyu Easwaran | `domestic` (`domestic`) | `null` *(unverified)* | `batter` | Bengal Ranji Trophy & India A opener (uncapped in search pass) | Confirm first-class debut year from BCCI domestic archive. |
| `cand_m_ck_nayudu` | C. K. Nayudu (`Cottari Kanakaiya Nayudu`) | `international` (`international`, `historical`) | `1932–1936` | `all_rounder` | India's inaugural Test captain (1932) | Authorized historical archive photos required. |
| `cand_m_lala_amarnath` | Lala Amarnath (`Nanik Amarnath Bhardwaj`) | `international` (`international`, `historical`) | `1933–1952` | `all_rounder` | First Indian Test century (1933); distinct from sons Mohinder/Surinder | Authorized historical archive photos required. |
| `cand_m_vijay_merchant` | Vijay Merchant (`Vijay Madhavji Merchant`) | `international` (`international`, `historical`) | `1933–1951` | `batter` | 10 Tests; landmark first-class record | Authorized historical archive photos required. |
| `cand_m_polly_umrigar` | Polly Umrigar (`Pahlan Ratanji Umrigar`) | `international` (`international`, `historical`) | `1948–1962` | `all_rounder` | First Indian Test double-centurion | Authorized historical archive photos required. |
| `cand_m_erapalli_prasanna` | Erapalli Prasanna *(alias: `E. A. S. Prasanna`)* | `international` (`international`, `historical`) | `null` *(unverified)* | `bowler` | Spin quartet member; complements existing Bedi/Chandrasekhar entries | Fetch exact Test span & bowling style before approval (`sources: []`). |

---

## 2. Women's Candidates (`10`)

| Candidate Key | Proposed Name | Level / Participation | Career Span | Role | Evidence Summary | Unresolved Questions / Notes |
|---|---|---|---|---|---|---|
| `cand_w_amanjot_kaur` | Amanjot Kaur | `international` (`international`) | `2023–present` | `all_rounder` | T20I 2023-01-19, ODI 2023-07-16 | Confirm domestic state and WPL franchise. |
| `cand_w_saika_ishaque` | Saika Ishaque | `international` (`international`) | `2023–present` | `bowler` | T20I 2023-12-06, ODI 2023-12-28 | Confirm Bengal domestic and WPL team history. |
| `cand_w_uma_chetry` | Uma Chetry | `international` (`international`) | `2024–present` | `wicketkeeper_batter` | T20I 2024-07-07, ODI 2025-10-26; first Assam/NE India woman cap | Confirm Assam domestic and WPL team details. |
| `cand_w_pratika_rawal` | Pratika Rawal | `international` (`international`) | `2024–present` | `batter` | ODI 2024-12-22, Test 2026-03-06, T20I 2026-08-30 | Confirm domestic state team. |
| `cand_w_kranti_goud` | Kranti Goud *(alias: `Kranti Gaud`)* | `international` (`international`) | `2025–present` | `bowler` | ODI 2025-05-11, T20I 2025-07-12, Test 2026-03-06 | Standardize official BCCI spelling (`Goud` vs `Gaud`). |
| `cand_w_shantha_rangaswamy` | Shantha Rangaswamy | `international` (`international`, `historical`) | `1976–1986` | `all_rounder` | India's first women's Test captain (16 Tests, 19 ODIs) | Authorized historical archive photos required. |
| `cand_w_diana_edulji` | Diana Edulji | `international` (`international`, `historical`) | `1976–1993` | `bowler` | India's first women's ODI captain (20 Tests, 34 ODIs) | Authorized historical archive photos required. |
| `cand_w_anjum_chopra` | Anjum Chopra | `international` (`international`) | `null` *(unverified)* | `unverified` | Queued for primary-source career verification | `sources: []` — fetch official BCCI/ESPNcricinfo span before approval. |
| `cand_w_neetu_david` | Neetu David | `international` (`international`) | `null` *(unverified)* | `unverified` | Queued for primary-source career verification | `sources: []` — fetch official BCCI/ICC span before approval. |
| `cand_w_titas_sadhu` | Titas Sadhu | `international` (`international`) | `null` *(unverified)* | `unverified` | Queued for primary-source career verification | `sources: []` — fetch official BCCI/WPL debuts before approval. |

---

## 3. Approval Procedure

To approve a candidate explicitly (never automatic):
1. Verify any open `unresolved_questions` against Tier 1 BCCI/ICC/IPL/WPL records.
2. Call `approve_new_player_candidate(candidate_key=..., reviewer="<real_name>", notes=...)`.
3. Approved candidates enter `data/registry/players.json` as `metadata_status: "candidate"`, `image_review_status: "awaiting_images"`, `dataset_eligibility_status: "not_eligible"` (requiring authorized images and human image review before training).
