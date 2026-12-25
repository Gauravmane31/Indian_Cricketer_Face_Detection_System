# PLAYER COVERAGE REPORT

**Date:** 2026-12-23  
**Registry Source:** [data/registry/players.json](../data/registry/players.json)  
**Duplicate Identity Checks:** **Passed (`0` ID, name, or alias collisions)**

---

## 1. Overall Coverage Breakdown

| Category | Men's Cricket | Women's Cricket | Total |
|---|---:|---:|---:|
| **Registered players (stable IDs)** | **247** | **82** | **329** |
| **With local dataset images** | 245 | 79 | 324 |
| **Awaiting authorized images (`0` images)** | 2 | 3 | 5 |
| **Below min raw threshold (`<10` images)** | 1 (`Ravi Shastri`, 9 imgs) | 0 | 1 |
| **Included in preserved `v1` trained model** | **5** | **0** | **5** |
| **Reserved for `v1` unknown calibration** | 5 | 0 | 5 |
| **Reserved for `v1` unknown test** | 5 | 0 | 5 |
| **Registered, not yet trained (`>=10` raw imgs)** | 229 | 79 | 308 |
| **Pending human label review** | 247 (100%) | 82 (100%) | 329 (100%) |

> **Honest disclosure:** We do **not** claim coverage of all Indian cricketers. Only **5 men's identities** are trained inside the preserved `v1` FaceNet+SVM model (`0` women's identities trained yet). The registry and architecture are ready to incorporate all 324 locally present folders—and additional domestic/state/WPL/emerging players—once labels are human-reviewed and FaceNet embeddings are extracted.

## 2. Categories Covered in Registry

- **Career status counts:** `active` (`13`), `retired` (`11`), `historical` (`3`), `emerging` (`3`), `unverified` (`299`).
- **Level counts:** `international` (`101`, including all 79 women's folders + 22 verified men's profiles + 5 awaiting-image entries), `unverified` (`228`).
- **Awaiting authorized images (`0` images):**
  - Men's: `Yashasvi Jaiswal` (`ind_m_yashasvi_jaiswal`), `Rinku Singh` (`ind_m_rinku_singh`)
  - Women's: `Shreyanka Patil` (`ind_w_shreyanka_patil`), `Arundhati Reddy` (`ind_w_arundhati_reddy`), `Mithali Raj` (`ind_w_mithali_raj`)
- **Folder-name normalization examples:** `M.S. Dhoni1` → `MS Dhoni` (aliases: `M.S. Dhoni1`, `M.S. Dhoni`, `Mahendra Singh Dhoni`, `M S Dhoni`), `Rahul Dravid2` → `Rahul Dravid`, `Sourav Ganguly1` → `Sourav Ganguly`, `Anil Kumble1` → `Anil Kumble`, `Virender Sehwag2` → `Virender Sehwag`, `Yuvraj Singh1` → `Yuvraj Singh`, `Zaheer Khan1` → `Zaheer Khan`, `Harbhajan Singh1` → `Harbhajan Singh`, `Ashish Nehra1` → `Ashish Nehra`.

## 3. Extensibility

New players can be added at any time via `POST /api/players` or `src.player_registry.register_new_player(...)` with automatic duplicate detection across canonicalized names, initials, and aliases.
