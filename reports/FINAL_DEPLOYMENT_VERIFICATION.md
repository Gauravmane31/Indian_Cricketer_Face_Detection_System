# FINAL DEPLOYMENT VERIFICATION

**Date:** 2026-12-23

---

## 1. Local Startup (Fedora / Linux)

```bash
# Terminal 1 — FastAPI backend
cd backend
../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002

# Terminal 2 — React frontend
cd frontend
npm ci
npm run dev
```
- UI: `http://localhost:5173` (or `5174` fallback)
- OpenAPI docs: `http://127.0.0.1:8002/docs`
- Liveness: `GET /api/health/live` · Readiness: `GET /api/health/ready`

## 2. Verified Checks

| Check | Status |
|---|---|
| Baseline snapshot under `reports/baseline_before_large_scale_upgrade/` | **Preserved** |
| Player registry (`data/registry/players.json`, 329 players, 0 duplicates) | **Generated & Verified** |
| Full 7,687-image read-only audit (`data/metadata/large_scale_manifest.csv`) | **Generated & Verified (37.82 s)** |
| Gender evaluation & 5→324 architecture scale benchmarks | **Generated & Verified** |
| Offline Python tests (`42` ML + `21` API = `63` total) | **Passed** |
| Frontend Vitest (`18`), `tsc -b`, `vite build` | **Passed** |
| Docker Compose build/up | **NOT VERIFIED** (Docker daemon socket absent in sandbox) |

## 3. Environment & Container Notes

- Optional container files present: `.dockerignore`, `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` (bound to `127.0.0.1`).
- Optional env vars: `CORS_ORIGINS`, `MAX_UPLOAD_BYTES`, `MAX_BATCH_FILES`, `MAX_BATCH_TOTAL_BYTES`, `UNCERTAIN_MARGIN_THRESHOLD`, `UNCERTAIN_SCORE_BAND`, `FACENET_CACHE_DIR`, `VITE_API_BASE_URL`.
- **Academic loopback demo only** — do not expose publicly without TLS, authentication, rate limiting, and legal review.
