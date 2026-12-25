# GENDER GROUP EVALUATION REPORT

**Date:** 2026-12-23  
**JSON Artifact:** [gender_group_evaluation.json](evaluation_extended/gender_group_evaluation.json)  
**Gender Used as Model Feature:** **`False`** (never used as a shortcut or substitute for identity)

---

## 1. Side-by-Side Representation & Evaluation

| Metric | Men's Cricket | Women's Cricket |
|---|---:|---:|
| Registered players | **247** | **82** |
| Folders with local images | 245 | 79 |
| Awaiting authorized images | 2 | 3 |
| Insufficient data (`<10` raw) | 1 (`Ravi Shastri`, 9) | 0 |
| Total raw images | 6,107 | 1,580 |
| Globally unique valid images | 6,067 | 1,566 |
| Haar single-face yield (`n=120` sample each) | **66.7%** (80/120) | **56.7%** (68/120) |
| Haar no-face drop rate (`n=120` sample each) | 8.3% (10/120) | **15.8%** (19/120) |
| **Trained identities in preserved `v1` model** | **5** | **0** |
| Known test accuracy (`v1`) | `100.0%` (`13/13`, CI `77.2%–100.0%`) | **NOT YET EVALUATED** |
| Unknown rejection (`v1`) | `91.4%` (`74/81`, CI `83.2%–95.8%`) | **NOT YET EVALUATED** |
| Pending human review | 247 (100%) | 82 (100%) |

## 2. Key Equity Findings

1. **Zero women's recognition coverage in `v1`:** All 5 trained classes and all 10 unknown evaluation identities in the preserved `v1` baseline are men's players. Do **not** assume men's metrics generalize to women's cricket.
2. **20% fewer raw images per player:** Women's folders contain `20` images each versus `25` for men's folders.
3. **10 percentage-point detector yield gap:** OpenCV Haar Cascade detected a single clean face in only **56.7%** of sampled women's photos vs **66.7%** of men's photos (`15.8%` vs `8.3%` no-face drops).
4. **Cross-gender duplicate contamination:** Our SHA-256 audit caught identical image files placed inside BOTH men's and women's folders (e.g., `Pochiah Krishnamurthy` / `Veda Krishnamurthy`; `Rashid Patel` / `Vivek Razdan` / `Yastika Bhatia`).

## 3. Remediation Path

The **Player Registry**, **Dataset Manager UI**, **Incremental Prototype Retriever**, and **Gender Evaluation JSON/API** are now fully wired for both men's and women's cricket. Once human review clears duplicates and FaceNet weights are run locally, re-evaluating both groups side-by-side is a single command (`src.gender_evaluation`).
