# FINAL ML EVALUATION REPORT

**Date:** 2026-12-21  
**Primary Artifacts:** [evaluation_summary.json](evaluation/evaluation_summary.json) (preserved historical), [extended_evaluation.json](evaluation_extended/extended_evaluation.json) (new statistical analysis)

---

## 1. Dataset Summary

- **Source:** Kaggle `aviratgupta/indian-cricketers-dataset` (7,687 total files across 324 folders; ~810 MB).
- **Selected subset:** 15 folders × 25 images = **375 organized raw images** (5 target players = 125; 10 non-target Indian cricketers for `unknown` = 250).
- **Validation outcomes** (`src/dataset_validator.py`):
  - **242 valid** (81 known, 161 unknown)
  - 51 `no_face`, 82 `multiple_faces`, 0 `invalid`, 0 `low_quality`, 0 exact duplicates.
- **Known valid crops per player:** Virat Kohli `15`, Rohit Sharma `17`, Jasprit Bumrah `17`, Shubman Gill `15`, Hardik Pandya `17` (total `81`).
- **Face quality distribution across 81 known valid crops:**
  - Width/height: `49–1444 px` (mean `241.1 px`)
  - Blur (Laplacian variance): `6.82–4861.57` (mean `840.18`; 3 images `< 30`)
  - Brightness mean: `59.12–178.26` (mean `104.35`)
  - Contrast stddev: `21.71–80.23` (mean `54.99`)
  - Small-face heuristic flags: `5`
- **Human review status:** **81/81 `Pending`** (`all_verified: false`).

## 2. Leakage-Safe Split Methodology

- Target ratios: **70% train / 15% validation / 15% test** (`seed=42`).
- Grouping: 64-bit DCT perceptual hash (`32×32` grayscale, top-left `8×8` DCT, Hamming distance `≤ 4`).
- Unknowns split strictly by player identity into disjoint `calibration` (5 players, 80 images) and `test` (5 players, 81 images).
- **Verified leakage audit** (`src/evaluate_extended.py::audit_existing_splits` across all **242** split images):
  - `train`: `55` (11 per player)
  - `validation`: `13` (VK 2, RS 3, JB 3, SG 2, HP 3)
  - `test`: `13` (VK 2, RS 3, JB 3, SG 2, HP 3)
  - `unknown_calibration`: `80` (Ajinkya Rahane, Gautam Gambhir, Ravindra Jadeja, Shikhar Dhawan, Suryakumar Yadav)
  - `unknown_test`: `81` (Dinesh Karthik, Ishan Kishan, KL Rahul, Rishabh Pant, Suresh Raina)
  - Exact cross-partition duplicates: **`0`**
  - Cross-partition near-duplicate groups: **`0`**
  - Source-group cross-partition overlaps: **`0`**
  - Unknown identity overlap: **`[]`**

## 3. Model Comparison (Same Splits & Evaluation Rules)

| Metric | MobileNetV2 (Baseline) | FaceNet 512-D + Linear SVM (Selected) |
|---|---:|---:|
| Validation Accuracy (`n=13`) | 61.5% (`0.6154`) | **100.0%** (`1.0000`) |
| Validation Macro F1 (`n=13`) | 52.7% (`0.5267`) | **100.0%** (`1.0000`) |
| Test Accuracy (`n=13`) | 46.2% (`6/13`) — 95% CI `23.2%–70.9%` | **100.0%** (`13/13`) — 95% CI `77.2%–100.0%` |
| Test Balanced Accuracy | 50.0% | **100.0%** |
| Test Top-2 Accuracy | 53.8% | **100.0%** |
| Test Macro F1 | 41.3% | **100.0%** |
| Rejection Threshold (calibrated on val) | `0.812203` | **`0.490851`** (`0.490850749562907`) |
| Known Acceptance (`n=13`) | 0/13 (0.0%) — CI `0.0%–22.8%` | **13/13 (100.0%)** — CI `77.2%–100.0%` |
| Known False Rejection Rate | 100.0% (`13/13`) | **0.0%** (`0/13`) — CI `0.0%–22.8%` |
| Unknown Rejection (`n=81`) | 80/81 (98.8%) — CI `93.3%–99.8%` | **74/81 (91.4%)** — CI `83.2%–95.8%` |
| Unknown False Acceptance Rate | 1.2% (`1/81`) — CI `0.2%–6.7%` | **8.6%** (`7/81`) — CI `4.2%–16.8%` |
| Overall Coverage (`n=94`) | 1/94 (1.1%) — CI `0.2%–5.8%` | **20/94 (21.3%)** — CI `14.2%–30.6%` |
| Accuracy Among Accepted | 0/1 (0.0%) — CI `0.0%–79.3%` | **13/20 (65.0%)** — CI `43.3%–81.9%` |
| Validation ECE / Brier (`n=13`) | `0.1693` / `0.5656` | `0.2582` / `0.0951` |
| Model Artifact Size | `11.02 MB` (`11,559,086` bytes) | **`176.9 KB`** (`181,168` bytes) |

**Selection rationale:** Pretrained FaceNet embeddings capture domain-specific facial geometry far better than generic ImageNet MobileNetV2 features when only 11 training crops per player are available. MobileNetV2 failed to separate classes cleanly and produced a high threshold (`0.8122`) that rejected 100% of known test images.

## 4. Open-Set Rejection & Uncertainty Policy

- **Rejected (`unknown`):** `top1_score < 0.490850749562907` (unchanged validation-calibrated threshold).
- **Uncertain (`uncertain`):** `top1_score >= threshold` AND any of:
  - `(top1 - top2) < 0.15` (configurable via `UNCERTAIN_MARGIN_THRESHOLD`)
  - `top1 < threshold + 0.08` (configurable via `UNCERTAIN_SCORE_BAND`)
  - Laplacian blur variance `< 15.0`
- **Accepted (`accepted`):** passes threshold and all uncertainty checks.

## 5. Honest Interpretation & Limitations

1. **Statistical power is very low.** Even at `13/13` accuracy, the Wilson 95% lower bound is **77.2%**.
2. **Real-world unknown rejection is likely worse than 91.4%.** Unknowns were drawn from 5 other Indian cricketers in the same Kaggle dataset, not arbitrary non-cricketers or diverse lighting/demographics.
3. **Uncalibrated scores.** SVM internal Platt scaling yields `ECE = 0.2582` on `n=13`; no post-hoc calibration was fitted because the validation set is too small. Scores are labeled *uncalibrated SVM decision scores* throughout the UI and API.
4. **No fabricated synthetic accuracy.** Synthetic image-degradation stress tests against live FaceNet were not run inside this sandbox because `~/.keras-facenet` is unavailable here.
