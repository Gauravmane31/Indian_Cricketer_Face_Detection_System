# PERFORMANCE REPORT

**Date:** 2026-12-23

---

## 1. Large-Scale Dataset Audit Runtime

- Full read-only scan of **`7,687` real images across `324` folders** (`8`-thread pool) + SHA-256 deduplication + PIL decode + stratified Haar detection (`240` images): **`37.82 s`**.

## 2. Retrieval Scalability Benchmark (`512`-D Synthetic Embeddings — Compute & Storage ONLY)

| Identities | Train Vectors | SVM Fit | Prototype Fit | Prototype Inc. Add | SVM Query | Prototype Query | SVM Size | Prototype Size |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 60 | 173.6 ms | 1.47 ms | 0.184 ms | 0.313 ms | 0.064 ms | 252 KB | **10.2 KB** |
| 50 | 600 | 650.4 ms | 6.06 ms | 0.277 ms | 0.411 ms | 0.067 ms | 2.98 MB | **99.3 KB** |
| 100 | 1,200 | 2,593.8 ms | 6.86 ms | 0.166 ms | 0.754 ms | 0.124 ms | 7.02 MB | **196.3 KB** |
| **324** | **3,888** | **25,985.4 ms** | **28.92 ms** | **0.204 ms** | **5.867 ms** | **0.083 ms** | **38.14 MB** | **630.3 KB** |

## 3. Inference Latency & API Endpoints

- **Freshly measured CPU (2026-12-21, 20 warmed runs):** `ModelService` init `1.23 ms`, EXIF-aware decode `0.394 ms` median, deterministic Haar detection `3.599 ms` median, `/api/analytics` `4.66 ms`, `/api/model-info` `1.72 ms`.
- **Preserved live FaceNet benchmarks:** Cold first-use ~`8.93 s`, warm single HTTP median `131.62 ms` (`115.04 ms` FaceNet), 10-image batch `353.18 ms` vs `1,387.17 ms` serial (**3.93× speedup**).

## 4. Production Frontend Bundle (`vite build`, 2026-12-23)

Built in **`2.21 s`** (`2,886` modules):

| Asset | Uncompressed | Gzip |
|---|---:|---:|
| `dist/index.html` | `0.79 kB` | `0.46 kB` |
| `dist/assets/index-*.css` | `25.40 kB` | `6.23 kB` |
| `dist/assets/index-*.js` (initial shell) | **`358.98 kB`** | **`115.51 kB`** |
| `dist/assets/Players-*.js` (lazy) | **`12.38 kB`** | **`3.15 kB`** |
| `dist/assets/DatasetManager-*.js` (lazy) | **`10.17 kB`** | **`2.75 kB`** |
| `dist/assets/Performance-*.js` (lazy) | **`429.11 kB`** | **`121.44 kB`** |

Adding both **Player Explorer** and **Dataset Manager** increased the initial JS payload by only **`0.85 kB`** thanks to route-level code splitting.
