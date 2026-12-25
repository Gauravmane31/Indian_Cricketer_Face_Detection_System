# FIRST COHORT CANDIDATE REPORT

**Date:** 2026-12-23  
**Machine Report:** [data/metadata/first_cohort.json](../data/metadata/first_cohort.json)  
**Selection Rule:** `metadata_verified == True`, `valid_unique_images >= 15`, `duplicate_conflict == False`. No player identities or approvals were fabricated.

---

## 1. Men's First-Cohort Candidates (`15` selected — target 10–15 met)

All **15** have **25 total / 25 valid unique images**, `0` integrity issues, `0` duplicate conflicts, `0` approved yet (`25` pending each — **`375` total**).

| Player ID | Display Name | Career Status | Total | Valid Unique | Dup Conflict | Integrity Issues | Approved | Suitable |
|---|---|---|---:|---:|---|---|---:|---|
| `ind_m_virat_kohli` | Virat Kohli | active (`v1`) | 25 | 25 | No | None | 0 | Yes |
| `ind_m_rohit_sharma` | Rohit Sharma | active (`v1`) | 25 | 25 | No | None | 0 | Yes |
| `ind_m_jasprit_bumrah` | Jasprit Bumrah | active (`v1`) | 25 | 25 | No | None | 0 | Yes |
| `ind_m_shubman_gill` | Shubman Gill | active (`v1`) | 25 | 25 | No | None | 0 | Yes |
| `ind_m_hardik_pandya` | Hardik Pandya | active (`v1`) | 25 | 25 | No | None | 0 | Yes |
| `ind_m_ms_dhoni` | MS Dhoni | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_rahul_dravid` | Rahul Dravid | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_sourav_ganguly` | Sourav Ganguly | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_anil_kumble` | Anil Kumble | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_yuvraj_singh` | Yuvraj Singh | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_zaheer_khan` | Zaheer Khan | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_virender_sehwag` | Virender Sehwag | retired | 25 | 25 | No | None | 0 | Yes |
| `ind_m_sachin_tendulkar` | Sachin Tendulkar | historical | 25 | 25 | No | None | 0 | Yes |
| `ind_m_kapil_dev` | Kapil Dev | historical | 25 | 25 | No | None | 0 | Yes |
| `ind_m_sunil_gavaskar` | Sunil Gavaskar | historical | 25 | 25 | No | None | 0 | Yes |

*(2 additional verified clean men's alternates exist: `ind_m_ashish_nehra`, `ind_m_harbhajan_singh`.)*

---

## 2. Women's First-Cohort Candidates (`8` verified — honestly 2 short of 10)

Only **8** women's players currently have `metadata_verified == True` + `>=15` valid unique images + `0` duplicate conflicts (**`160` total / `159` valid unique / `0` approved**).

| Player ID | Display Name | Career Status | Total | Valid Unique | Dup Conflict | Integrity Issues | Approved | Suitable |
|---|---|---|---:|---:|---|---|---:|---|
| `ind_w_smriti_mandhana` | Smriti Mandhana | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_harmanpreet_kaur` | Harmanpreet Kaur | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_jemimah_rodrigues` | Jemimah Rodrigues | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_deepti_sharma` | Deepti Sharma | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_shafali_verma` | Shafali Verma | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_richa_ghosh` | Richa Ghosh | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_renuka_singh` | Renuka Singh | active | 20 | 20 | No | None | 0 | Yes |
| `ind_w_jhulan_goswami` | Jhulan Goswami | retired | 20 | 19 | No | `1 unsupported (.gif)` | 0 | Yes |

### Clean Women's Alternates Awaiting Metadata Verification (`7` players)
All 7 have **`20/20` valid unique images** and **`0` duplicate conflicts**, but remain excluded from the verified cohort until career metadata is manually confirmed:
- `ind_w_harleen_deol` (*Harleen Deol*)
- `ind_w_ekta_bisht` (*Ekta Bisht*)
- `ind_w_shikha_pandey` (*Shikha Pandey*)
- `ind_w_poonam_yadav` (*Poonam Yadav*)
- `ind_w_rajeshwari_gayakwad` (*Rajeshwari Gayakwad*)
- `ind_w_radha_yadav` (*Radha Yadav*)
- `ind_w_taniya_bhatia` (*Taniya Bhatia*)

---

## 3. Prioritized Duplicate-Resolution Queue

Because all 23 selected cohort players (plus 7 alternates) were chosen conflict-free, **Priority 2 = `0` conflicts directly affecting the selected cohort**. Globally across the dataset, **`19` unresolved cross-identity conflicts** remain queued:

- **P1 — Cross-gender collisions (`2` groups, resolve first):**
  1. `dup_5b56fad9c4ca`: `Pochiah Krishnamurthy` (`men`) ↔ `Veda Krishnamurthy` (`women`)
  2. `dup_6e5598dcd0c1`: `Rashid Patel` (`men`) ↔ `Vivek Razdan` (`men`) ↔ `Yastika Bhatia` (`women`)
- **P2 — Selected cohort/alternate conflicts:** **`0`**
- **P3 — Other cross-identity conflicts:** **`17`** remaining groups (see [DUPLICATE_RESOLUTION_REPORT.md](DUPLICATE_RESOLUTION_REPORT.md)).
