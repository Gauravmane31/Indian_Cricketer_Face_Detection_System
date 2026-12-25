# MODEL EVALUATION REPORT

**Date:** 2026-12-23  
**Baseline Snapshot:** [reports/baseline_before_large_scale_upgrade/](baseline_before_large_scale_upgrade/)  
**Extended Statistical JSON:** [extended_evaluation.json](evaluation_extended/extended_evaluation.json)

---

## 1. Preserved `v1` Held-Out Evaluation (Leakage-Safe Splits)

Split audit passed across all **242** `v1` split images (`55` train / `13` val / `13` test / `80` unknown calibration / `81` unknown test): `0` exact duplicates, `0` near-duplicates, `0` source-group overlaps, `0` unknown-identity overlaps.

| Metric | MobileNetV2 Baseline | FaceNet + Linear SVM (Active `v1`) |
|---|---:|---:|
| Validation Accuracy (`n=13`) | 61.5% | **100.0%** |
| Validation Macro F1 (`n=13`) | 52.7% | **100.0%** |
| Held-out Test Accuracy (`n=13`) | 46.2% (`6/13`, CI `23.2%–70.9%`) | **100.0%** (`13/13`, CI `77.2%–100.0%`) |
| Held-out Top-2 / Balanced Acc | 53.8% / 50.0% | **100.0% / 100.0%** |
| Held-out Macro F1 | 41.3% | **100.0%** |
| Rejection Threshold (val-calibrated) | `0.812203` | **`0.490851`** (`0.490850749562907`) |
| Known Accepted (`n=13`) | 0/13 (0.0%) | **13/13 (100.0%)** |
| Unknown Rejected (`n=81`) | 80/81 (98.8%, CI `93.3%–99.8%`) | **74/81 (91.4%, CI `83.2%–95.8%`)** |
| False Acceptance Rate (`n=81`) | 1.2% (`1/81`, CI `0.2%–6.7%`) | **8.6%** (`7/81`, CI `4.2%–16.8%`) |
| Coverage (`n=94`) | 1/94 (1.1%) | **20/94 (21.3%, CI `14.2%–30.6%`)** |
| Accuracy Among Accepted | 0/1 (0.0%) | **13/20 (65.0%, CI `43.3%–81.9%`)** |
| Validation ECE / Brier (`n=13`) | `0.1693` / `0.5656` | `0.2582` / `0.0951` |
| Artifact Size | `11.02 MB` | **`176.9 KB`** |

## 2. Why Large-Scale 324-Player Accuracy Is NOT Claimed Yet

1. **No FaceNet weights in sandbox:** `~/.keras-facenet` is inaccessible inside this sandbox, so live FaceNet embeddings could not be extracted for the remaining 319 folders (`python -m src.benchmark_architectures --mode live-facenet` is ready for local execution).
2. **Unreviewed labels & 19 cross-identity duplicates:** All 7,687 local files are `Pending` human review, and 19 exact duplicate collisions span different player folders (including cross-gender collisions).
3. **Exploratory `n=13` test set:** Every per-player held-out metric (`n=2–3`) is strictly exploratory. No metrics are fabricated or extrapolated to 324 identities.
