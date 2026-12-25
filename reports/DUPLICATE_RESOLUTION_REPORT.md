# DUPLICATE RESOLUTION REPORT

**Date:** 2026-12-23  
**Data Artifact:** [data/metadata/duplicate_groups.json](../data/metadata/duplicate_groups.json)  
**Resolution Log:** `data/metadata/duplicate_review_decisions.json` + append-only `data/metadata/review_audit_log.jsonl`

---

## 1. Duplicate Summary

| Category | Count |
|---|---:|
| Total exact SHA-256 duplicate groups | **22** |
| **Cross-identity groups (block training until resolved)** | **19** |
| **Cross-gender collision groups (priority 0)** | **2** |
| Intra-identity groups | **3** |
| Resolved groups | **0** |
| Unresolved groups | **22** |
| Player IDs currently blocked from training | **30** (`16` men, `14` women) |

## 2. All 19 Cross-Identity Groups Queued for Human Review

1. **Cross-gender:** `Pochiah Krishnamurthy` (`ind_m_pochiah_krishnamurthy`) ↔ `Veda Krishnamurthy` (`ind_w_veda_krishnamurthy`)
2. **Cross-gender (3-way):** `Rashid Patel` ↔ `Vivek Razdan` ↔ `Yastika Bhatia`
3. `Bindeshwari Goyal` ↔ `Rajeshwari Goyal`
4. `Dayalan Hemalatha` ↔ `Swagatika Rath`
5. `Devika Vaidya` ↔ `Pooja Vastrakar`
6. `Gagan Khoda` ↔ `Jatin Paranjpe` (**4 separate duplicate groups**)
7. `Gouher Sultana` ↔ `Reema Malhotra`
8. `Gundappa Viswanath` (2 files) ↔ `Sadanand Viswanath`
9. `Meghna Singh` ↔ `Yastika Bhatia`
10. `Mohinder Amarnath` ↔ `Surinder Amarnath`
11. `Monica Sumra` ↔ `Shubhlakshmi Sharma`
12. `Reema Malhotra` ↔ `Simran Bahadur`
13. `Sameer Dighe` ↔ `Syed Abid Ali`
14. `Shahbaz Ahmed` ↔ `Shivam Dube`
15. `Sujith Somasunder` ↔ `Venkatesh Prasad`
16. `Surinder Amarnath` ↔ `Surinder Khanna`

## 3. Supported Human Decisions

Available via the **Dataset Manager → Duplicate Groups** tab or `POST /api/dataset/duplicates/resolve`:
- `same_photo` — Confirm same underlying photograph
- `different_photos` — Confirm different photographs
- `correct_identity` — Reassign a specific `target_item_id` to a valid registry `corrected_player_id`
- `exclude` — Exclude the image(s) from training
- `unresolved` — Keep marked unresolved (continues to block training)

Original source files in `data/downloads/` are **never** altered, deleted, or silently merged.
