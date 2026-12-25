# FINAL PERFORMANCE REPORT

**Date:** 2026-12-21  
**Environment:** Python `3.12.16`, TensorFlow `2.16.2`, OpenCV `4.11.0`, Node `v24.18.0`, CPU-only local execution.

---

## 1. Freshly Measured Stages (2026-12-21, Sandbox CPU, Real Virat Kohli Test Image)

20 warmed iterations on `data/splits/test/virat_kohli/*` + FastAPI `TestClient`:

| Stage / Endpoint | Median | p95 | Notes |
|---|---:|---:|---|
| `ModelService` startup load (`joblib` SVM) | **1.23 ms** | — | `embedder_loaded: false` (FaceNet loads lazily on first inference) |
| Image decode (EXIF-aware PIL → BGR) | **0.394 ms** | **0.426 ms** | Includes `ImageOps.exif_transpose` & RGB/RGBA normalization |
| Haar Cascade detection (clipped & sorted) | **3.599 ms** | **4.846 ms** | Deterministic left-to-right ordering |
| `GET /api/analytics` (incl. extended JSON) | **4.66 ms** | — | Serves historical + Wilson CI extended JSON |
| `GET /api/model-info` | **1.72 ms** | — | Returns class, threshold, uncertainty, & lifecycle metadata |

## 2. Historical Live FaceNet Inference Benchmarks (Preserved from [performance_benchmark.md](final_optimization/performance_benchmark.md))

Live FaceNet inference could not be re-run inside this sandbox because `/home/gaurav/.keras-facenet` is inaccessible here. Previous measured values on the same machine and model artifacts:

| Workload | Median | Mean | p95 |
|---|---:|---:|---:|
| Cold first-use request (observed) | ~8.93 s total (~8.85 s embedding) | — | — |
| Warm single image — FaceNet embedding | **115.04 ms** | 120.29 ms | 157.91 ms |
| Warm single image — SVM classify | **0.75 ms** | 0.72 ms | 1.01 ms |
| Warm single image — HTTP wall time | **131.62 ms** | 137.14 ms | 180.11 ms |
| 10-image sequential single requests | **1,387.17 ms** | 1,383.24 ms | 1,450.79 ms |
| 10-image single batch request | **353.18 ms** (**3.93× faster**) | 349.86 ms | 381.64 ms |

**Note:** Single-image multi-face requests now also batch all detected faces into one `model.predict(batch)` call rather than looping per face, avoiding redundant TensorFlow dispatch overhead.

## 3. Production Frontend Bundle (`vite build`, 2026-12-21)

Built in **960 ms** (`2,884` modules transformed):

| Asset | Uncompressed | Gzip | Comparison |
|---|---:|---:|---|
| `dist/index.html` | `0.79 kB` | `0.46 kB` | — |
| `dist/assets/index-*.css` | `23.83 kB` | `5.92 kB` | Design tokens, uncertainty states, a11y styles |
| `dist/assets/index-*.js` (initial route) | **`358.13 kB`** | **`115.21 kB`** | **53.1% smaller** than prior `763.28 kB` monolith |
| `dist/assets/Performance-*.js` (deferred) | **`425.54 kB`** | **`120.79 kB`** | Lazy-loaded Recharts + Wilson CIs + confusion matrix |

## 4. Resource & Artifact Footprint

- `models/face_embedding_svm.joblib`: **`181,168` bytes (`176.9 KB`)**
- `models/best_model.keras` (preserved baseline): **`11,559,086` bytes (`11.02 MB`)**
- Memory/retention: Zero unbounded caches; uploaded images and embeddings are discarded immediately after each request.
