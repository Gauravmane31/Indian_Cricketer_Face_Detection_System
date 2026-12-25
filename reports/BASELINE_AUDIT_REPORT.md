# Baseline Repository Audit Report

**Date:** 2026-12-21  
**Workspace:** `/run/media/gaurav/New Volume/Edufyi/Cricketer_Name_Identifier`  
**Git HEAD:** `3e3c449` (`Completely developed this project-10-12-26`) with uncommitted migration/optimization changes (`archive/`, `backend/`, `frontend/`, `reports/final_optimization/`, `reports/migration/`).

---

## 1. Environment Snapshot

- **Python:** `3.12.16` (`.venv/bin/python`)
- **Libraries:** TensorFlow `2.16.2`, Keras `3.3.3`, OpenCV `4.11.0`, scikit-learn `1.10.0`, NumPy `1.26.4`, FastAPI `0.167.0`, `keras-facenet` `0.3.2`
- **Node:** `v24.18.0` (`frontend/node_modules` not currently installed; `frontend/dist` exists from prior build)
- **Tools:** `/usr/local/bin/docker` present; `playwright` CLI not on `PATH`
- **FaceNet Cache:** `/home/gaurav/.keras-facenet` is not accessible in the sandbox environment (`Errno 30: Read-only file system` when `keras-facenet` tries to create it)

## 2. Baseline Test Results

- `.venv/bin/python -m pytest -q`: **39 passed, 3 failed, 3 deprecation warnings** (12.13 s)
  - Failing tests: `test_real_prediction_smoke`, `test_real_unknown_sample_uses_preserved_rejection_threshold`, `test_real_batch_matches_single_prediction_and_keeps_invalid_item_isolated`
  - Root cause: All 3 returned HTTP `503` with `{"detail": "Could not process detected face: [Errno 30] Read-only file system: '/home/gaurav/.keras-facenet'"}` because `keras-facenet` attempts to write to `~/.keras-facenet`.
- Frontend tests/lint: could not run at baseline because `frontend/node_modules` is absent (`sh: line 1: vitest: command not found`).

## 3. Defects & Gaps Identified

### Security & Privacy
1. **Filesystem path leakage in API errors:** `routes.py` / `inference_service.py` return raw exception strings in HTTP `400`/`503` responses (observed leaking `/home/gaurav/.keras-facenet`).
2. **File validation relies only on extension:** Server checks filename extension only, without verifying magic-byte signatures (`JPEG`/`PNG`) or rejecting mismatched MIME/content.
3. **Missing HTTP security headers:** No `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, or `Cache-Control: no-store` headers on API responses.
4. **CSV formula injection risk:** `frontend/src/utils/batchCsv.ts` escapes quotes but does not neutralize leading `=`, `+`, `-`, `@`, `\t`, or `\r` in filenames.
5. **No automated no-persistence test:** No test verifies that uploaded image bytes are not written to disk or logged.

### Backend Architecture & Reliability
6. **Off-by-one `PROJECT_ROOT`:** `backend/app/core/config.py` uses `parents[3]` (points *above* repo root) instead of `parents[2]`.
7. **Dead configuration:** `embedding_cache_size: int = 128` in `backend/app/core/config.py` is never connected to any cache.
8. **Misleading readiness reporting:** `/api/health` sets `model_ready: true` when only the SVM `joblib` is loaded, before `FaceNet` weights are initialized or verified. No separate liveness vs. readiness endpoint.
9. **Timing loss on multi-face single predictions:** `InferenceService.predict()` only records `embedding_extraction_ms` and `classification_ms` for the first detected face.
10. **Stray file:** `backend/package-lock.json` is an empty Node lockfile inside the Python backend directory.
11. **Hardcoded paths & inconsistent `keras-facenet` cache:** `src/embedding_svm.py` does not expose a configurable `FACENET_CACHE_DIR`.

### ML Pipeline & Evaluation
12. **CLI vs. API inconsistency on multi-face images:** `src/predict.py` rejects `len(faces) > 1` with an error, whereas `InferenceService.predict()` classifies all detected faces.
13. **EXIF orientation & edge-case decoding:** `src/preprocessing.py` uses `cv2.imdecode` / `cv2.imread` without applying EXIF orientation tags or normalizing grayscale/RGBA images cleanly.
14. **Arbitrary face ordering:** `src/face_detector.py` returns OpenCV's raw detection order without deterministic sorting or explicit bounding-box clipping/validation.
15. **No uncertain band / confidence margin logic:** Open-set decision is strictly binary (`accepted` vs `rejected` at `0.490850749562907`), without distinguishing low-margin or low-quality uncertain cases.
16. **Missing statistical uncertainty in reports:** Existing evaluation reports lack Wilson 95% confidence intervals, threshold sensitivity curves, class-margin analysis, and synthetic degradation stress tests.
17. **Unverified human labels:** All 81 known images in `data/metadata/human_review.csv` remain `Pending`. All claims must preserve this fact.
18. **Split leakage assertions:** `src/dataset_loader.py` checks pHash near-duplicates, but does not assert exact SHA-256 non-overlap or source-stem/group non-overlap across all 5 partitions (`train`, `validation`, `test`, `unknown_calibration`, `unknown_test`).
19. **Dataset governance status mapping:** `human_review.csv` lacks an explicit unified status reference matching `Pending`, `Approved`, `Rejected`, `Uncertain`, `Duplicate`, `Invalid`.

### Frontend & UX
20. **Unused starter CSS:** `frontend/src/App.css` contains 184 lines of leftover Vite template CSS.
21. **Monolithic `App.tsx`:** All shell, dashboard, identify, batch, and about pages live in a single 425-line file with no reusable design-system components.
22. **Uncalibrated score wording:** UI renders `decision_score * 100` as `%` without clearly distinguishing uncalibrated SVM decision scores from calibrated probabilities.
23. **Missing session dashboard metrics:** Dashboard lacks current-session counts (processed, accepted, uncertain, rejected, average latency, recent activity metadata with zero image retention).
24. **Missing evaluation visualizations:** `Performance.tsx` shows only 8 cards, a per-class F1 bar chart, and a classification table—missing confusion matrix heatmap, MobileNetV2 vs. FaceNet+SVM comparison, threshold sensitivity, Wilson CIs, and explicit sample denominators on every metric.
25. **Missing UX safeguards:** No `AbortController` request cancellation, no stale-result guard, no per-stage timing breakdown UI, no batch drag-and-drop or summary stats, no skip-to-content / `focus-visible` / `prefers-reduced-motion` accessibility styles.
26. **Mime-only client validation:** `imageValidation.ts` checks `file.type` only, failing on valid files with blank browser MIME types.

## 4. Preservation Constraints

- Existing trained artifacts in `models/` and the preserved rejection threshold (`0.490850749562907`) remain intact and unmodified.
- Historical reports in `reports/evaluation/`, `reports/final_optimization/`, and `reports/migration/` remain preserved.
- Raw/processed/split datasets and `data/metadata/human_review.csv` pending statuses remain untouched (never fabricated).
