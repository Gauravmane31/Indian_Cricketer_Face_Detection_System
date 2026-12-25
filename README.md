# Indian Cricketer Recognition Platform — Men's & Women's Cricket

An experimental, local computer-vision platform and ML engineering portfolio project covering **329 registered Indian cricketers** (**247 men's**, **82 women's**) with a scalable FaceNet + Prototype/Cosine/SVM recognition architecture, full dataset-integrity auditing (`7,687` real local images), human-in-the-loop review tooling, and a React + FastAPI web workspace.

> **Responsible-use & honesty disclosure:** This is a local academic computer-vision demonstration—**not** an identity-verification, surveillance, access-control, or consequential decision system. The preserved **`v1` trained model** currently includes **5 men's players** (`0` women's players trained yet), and all local dataset labels remain **`Pending`** human review. Uploaded images are processed strictly in memory and never stored, logged, or used for training.

---

## Architecture

```text
React 19 + TypeScript + Vite (lazy-loaded Player Explorer, Dataset Manager & Analytics)
  -> Axios multipart/form-data + AbortController
  -> FastAPI (SecurityHeadersMiddleware, magic-byte & decompression-bomb guards,
     /api/health/live & /api/health/ready, Registry & Review APIs)
  -> Modular src/ pipeline:
       1. FaceDetector (OpenCV Haar Cascade, clipped & deterministically sorted)
       2. FaceAligner (EXIF-aware PIL + optional eye-landmark horizontal alignment)
       3. EmbeddingProvider (pretrained 512-D FaceNet, configurable FACENET_CACHE_DIR)
       4. IdentityRetriever (preserved Linear SVM | Cosine-NN | incremental Prototype Cosine)
       5. OpenSetRejector (4-state: recognized / uncertain / unknown / invalid_image)
```

---

## Quick Start (Fedora / Linux)

```bash
# Terminal 1 — FastAPI backend
cd backend
../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002

# Terminal 2 — React frontend
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173` · Swagger/OpenAPI: `http://127.0.0.1:8002/docs`.

---

## Dataset Coverage & Quality (Verified on Disk)

| Metric | Men's Cricket | Women's Cricket | Total |
|---|---:|---:|---:|
| Registered players (stable IDs, 0 dupes) | **247** | **82** | **329** |
| Folders with local images | 245 | 79 | 324 |
| Awaiting authorized images (`0` imgs) | 2 | 3 | 5 |
| Total raw image files scanned | 6,107 | 1,580 | **7,687** |
| Globally unique valid images | 6,067 | 1,566 | **7,633** |
| Exact duplicate extra files | 15 | 9 | **24** (**19 cross-identity groups**) |
| Corrupt / oversized (`>25 MP`) | 13 | 0 | **13** |
| Unsupported format (`.gif`) | 12 | 5 | **17** |
| Haar single-face rate (`n=120` sample each) | **66.7%** | **56.7%** | — |
| **Trained in preserved `v1` model** | **5** | **0** | **5** |

## Scalability Benchmark (`512`-D Synthetic Compute/Storage Benchmark Only)

At **324 identities** (`3,888` train embeddings):
- **Linear SVM (Platt):** `25,985 ms` fit · `5.867 ms` query · `38.14 MB` · no incremental add
- **Cosine-NN:** `6.51 ms` fit · `1.557 ms` query · `7.96 MB` · O(1) append
- **Prototype Cosine:** **`28.92 ms` fit (~898× faster)** · **`0.083 ms` query (~71× faster)** · **`630 KB` (~60.5× smaller)** · **`0.204 ms` incremental player add**

---

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health`, `/api/health/live`, `/api/health/ready` | Liveness, readiness (`503` if unready), `embedder_loaded` |
| `GET` | `/api/model-info` | Architecture, supported classes, threshold, uncertainty policy |
| `POST` | `/api/predict`, `/api/predict/batch` | Single or batched (≤10 images, ≤50 MB total) in-memory inference |
| `GET` | `/api/analytics` | Preserved evaluation + Wilson 95% CIs + confusion matrix |
| `GET` / `POST` | `/api/players`, `/api/players/{id}` | Searchable/filterable registry + duplicate-checked registration |
| `GET` | `/api/coverage` | Men's/women's coverage summary |
| `GET` | `/api/dataset/summary`, `/api/dataset/review-queue` | 7,687-image audit, cross-identity dupes, review queue |
| `POST` | `/api/dataset/review` | Record auditable human review decision (never mutates raw images) |
| `GET` | `/api/evaluation/gender` | Gender-aware evaluation + architecture scaling benchmark |

---

## CLI Pipeline & Testing Commands

```bash
# Build registry, run full 7,687-image audit, gender eval & synthetic scale benchmark
.venv/bin/python -m src.player_registry
.venv/bin/python -m src.dataset_ingestion --workers 8 --face-sample-per-gender 120
.venv/bin/python -m src.gender_evaluation
.venv/bin/python -m src.benchmark_architectures --mode synthetic-scale

# Live FaceNet comparison (requires local ~/.keras-facenet or FACENET_CACHE_DIR)
.venv/bin/python -m src.benchmark_architectures --mode live-facenet

# Tests & build
.venv/bin/python -m pytest -q tests
.venv/bin/python -m pytest -q backend/tests -k "not test_real_"
cd frontend && npm test && npm run lint && npx tsc -b --pretty false && npm run build
```

## Reports

- Baseline Snapshot: [reports/baseline_before_large_scale_upgrade/](reports/baseline_before_large_scale_upgrade/)
- [BASELINE_AUDIT_REPORT.md](reports/BASELINE_AUDIT_REPORT.md)
- [PLAYER_COVERAGE_REPORT.md](reports/PLAYER_COVERAGE_REPORT.md)
- [DATASET_QUALITY_REPORT.md](reports/DATASET_QUALITY_REPORT.md)
- [DATASET_LICENSE_AND_PROVENANCE_REPORT.md](reports/DATASET_LICENSE_AND_PROVENANCE_REPORT.md)
- [MODEL_ARCHITECTURE_REPORT.md](reports/MODEL_ARCHITECTURE_REPORT.md)
- [MODEL_EVALUATION_REPORT.md](reports/MODEL_EVALUATION_REPORT.md)
- [GENDER_GROUP_EVALUATION_REPORT.md](reports/GENDER_GROUP_EVALUATION_REPORT.md)
- [SECURITY_AND_PRIVACY_AUDIT.md](reports/SECURITY_AND_PRIVACY_AUDIT.md)
- [PERFORMANCE_REPORT.md](reports/PERFORMANCE_REPORT.md)
- [FINAL_E2E_REPORT.md](reports/FINAL_E2E_REPORT.md)
- [FINAL_DEPLOYMENT_VERIFICATION.md](reports/FINAL_DEPLOYMENT_VERIFICATION.md)
- [FINAL_MANUAL_ACTIONS.md](reports/FINAL_MANUAL_ACTIONS.md)
