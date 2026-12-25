# MODEL ARCHITECTURE REPORT

**Date:** 2026-12-23

---

## 1. Original vs. Upgraded Architecture

| Stage | Preserved `v1` Baseline | Upgraded Scalable Architecture (`src/recognition_engine.py`) |
|---|---|---|
| Face Detection | OpenCV Haar Cascade | OpenCV Haar Cascade with bounds clipping + deterministic left-to-right ordering |
| Alignment & Preprocessing | Unaligned `224×224` RGB crop | EXIF-aware PIL decode, RGBA/grayscale normalization, optional `FaceAligner` (eye-landmark horizontal alignment with safe fallback) |
| Embedding Extraction | Pretrained `keras-facenet` 512-D | Pluggable 512-D embedding provider with `FACENET_CACHE_DIR` & finiteness/shape validation |
| Identity Retrieval | Single `Linear SVC` (`probability=True`) — full retrain required to add any player | **3 interchangeable retrievers:** preserved `Linear SVM`, `CosineNNRetriever`, and **`PrototypeRetriever`** (L2-normalized centroids, **O(1) incremental player add/remove**) |
| Open-Set Rejection | Binary threshold (`0.490851`) | Explicit **4-state `OpenSetRejector`**: `recognized`, `uncertain` (margin/band/severe blur), `unknown`, `invalid_image` |
| Storage Scaling | `38.1 MB` at 324 classes | **`630 KB`** at 324 classes (**60.5× smaller**) |

## 2. Measured Scalability Comparison (SYNTHETIC System Benchmark — Compute & Storage ONLY)

> **Warning:** Measured using synthetic unit-normalized 512-D embeddings (`12` per identity, `seed=42`) to benchmark **compute, incremental update speed, and storage**—**NOT** real-world recognition accuracy. Full JSON: [architecture_scale_benchmark.json](evaluation_extended/architecture_scale_benchmark.json).

| Identities | Train Vectors | SVM Fit | Prototype Fit | Prototype Inc. Add | SVM Query | Prototype Query | SVM Size | Prototype Size |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 60 | 173.60 ms | 1.47 ms | 0.184 ms | 0.313 ms | 0.064 ms | 252 KB | **10.2 KB** |
| 50 | 600 | 650.35 ms | 6.06 ms | 0.277 ms | 0.411 ms | 0.067 ms | 2.98 MB | **99.3 KB** |
| 100 | 1,200 | 2,593.78 ms | 6.86 ms | 0.166 ms | 0.754 ms | 0.124 ms | 7.02 MB | **196.3 KB** |
| **324** | **3,888** | **25,985.43 ms** | **28.92 ms** | **0.204 ms** | **5.867 ms** | **0.083 ms** | **38.14 MB** | **630.3 KB** |

**Key findings:**
1. At 324 identities, **Prototype Cosine Retrieval** fits **898× faster**, queries **71× faster**, uses **60.5× less disk/RAM**, and supports incremental player onboarding in **0.204 ms** without touching any existing player's embeddings.
2. `scikit-learn 1.10.0` emitted a `FutureWarning` that `SVC(probability=True)` is deprecated in 1.9 and will be removed in 1.11 (use `CalibratedClassifierCV(SVC(), ensemble=False)` for future SVM retraining).
3. The preserved `v1` `face_embedding_svm.joblib` remains active in runtime serving until live FaceNet comparison (`python -m src.benchmark_architectures --mode live-facenet`) demonstrates comparable or superior accuracy/rejection on reviewed real splits.
