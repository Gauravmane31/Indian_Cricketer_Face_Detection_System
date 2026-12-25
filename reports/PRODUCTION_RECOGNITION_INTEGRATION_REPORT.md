# PRODUCTION RECOGNITION INTEGRATION REPORT

**Date:** 2026-12-23  
**Project:** `/run/media/gaurav/New Volume/Edufyi/Cricketer_Name_Identifier`

---

## 1. Root Cause of the Five-Player Limitation

Why the live UI was still returning only the 5 legacy players and displaying `"Uncalibrated SVM score"`:

1. **`models/model_selection.json`** still points exclusively to `facenet_svm` (`models/face_embedding_svm.joblib`, trained on 5 men's classes with threshold `0.490850749562907`).
2. **No verified prototype index exists on disk** (`models/prototype_index/` does not exist) because **Phase 2 human review is not yet complete**:
   - `0` approved images, `7,687` pending human review
   - `19` unresolved cross-identity duplicate groups blocking `30` players (`16` men, `14` women)
   - `0` men's training-ready, `0` women's training-ready (`min_approved = 10`)
   - Therefore, building a 329-player index now would violate dataset-readiness safeguards.
3. **`backend/app/services/model_service.py`** previously rejected every backend other than `"facenet_svm"` and had zero wiring for `PrototypeRetriever` or `data/registry/players.json`.
4. **`backend/app/services/inference_service.py`** previously assumed output shape `(N, 5)`, hardcoded SVM Platt-scaling semantics, did not resolve `player_id` to registry metadata, and omitted `recognition_backend` / `model_version` from API responses.
5. **`frontend/src/App.tsx`** previously hardcoded `"Uncalibrated SVM score"` on every prediction card regardless of backend.

---

## 2. Production Prediction Flow — Before vs. After

### Before
```text
React Identify -> POST /api/predict -> ModelService (ONLY facenet_svm, 5 classes)
  -> InferenceService (hardcoded shape (N,5) + SVM Platt semantics)
  -> UI card (hardcoded "Uncalibrated SVM score")
```

### After
```text
React Identify -> POST /api/predict -> ModelService (RECOGNITION_BACKEND env selector)
  ├── "facenet_svm" (default, preserved v1.0.0-svm-5class, threshold 0.490850749562907)
  └── "prototype_cosine" (v2.0.0-prototype-cosine, loads models/prototype_index/,
        maps player_id via 329-player registry, OpenSetRejector 4-state logic,
        STRICT NO silent fallback to SVM if index is missing/invalid!)
  -> PredictionResponse includes recognition_backend, model_version, supported_identity_count
  -> FacePrediction includes player_id, gender_category (display only), score_label, score_semantics
  -> UI card renders actual backend badge, version, Recognized/Accepted/Uncertain/Rejected,
     and dynamic score_label (NO SVM wording for Prototype Cosine)
```

---

## 3. Files Modified & Added

- **Backend:** [config.py](../backend/app/core/config.py), [prediction.py](../backend/app/schemas/prediction.py), [model_service.py](../backend/app/services/model_service.py), [inference_service.py](../backend/app/services/inference_service.py), [routes.py](../backend/app/api/routes.py), [.env.example](../backend/.env.example)
- **ML safeguard:** [training_readiness.py](../src/training_readiness.py) (`get_training_eligible_player_ids()`)
- **Frontend:** [api.ts](../frontend/src/types/api.ts), [App.tsx](../frontend/src/App.tsx)
- **Tests:** [test_production_integration.py](../backend/tests/test_production_integration.py), [App.test.tsx](../frontend/src/App.test.tsx)

Preserved untouched: `models/*` (including `face_embedding_svm.joblib` & threshold `0.490850749562907`), `data/downloads/*`, `data/raw/*`, `data/processed/*`, `data/splits/*`, `reports/evaluation_extended/live_architecture_comparison.json`, and all review statuses (`Pending`).

---

## 4. Current Status Across Subsystems

- **Selected production backend (default):** `facenet_svm` (`v1.0.0-svm-5class`, `5` active classes).
- **Selectable expanded backend:** **`prototype_cosine` (`v2.0.0-prototype-cosine`) — fully wired & tested** in code, **refusing silent fallback to SVM** when `models/prototype_index/` is absent.
- **Registry integration:** **Operational** — `ModelService` loads all `329` registered players (`247` men, `82` women) to map `player_id` → `display_name` & `gender_category`.
- **Verified prototype index status:** **NOT CREATED** (`0` approved images; `19` unresolved cross-identity duplicate groups).
- **Is 329-player recognition operational end-to-end today?** **NO.** The *architecture* and *pipeline integration* are operational and tested, while live 329-player *recognition* remains intentionally gated on human review & duplicate resolution before building `models/prototype_index/`.

---

## 5. Test & Build Results

| Suite | Result |
|---|---|
| `pytest -q tests` | **45 passed, 0 failed** (2 upstream protobuf warnings) |
| `pytest -q backend/tests -k "not test_real_"` | **31 passed, 0 failed** (1 upstream Starlette warning) |
| Live FaceNet tests (`-k "test_real_"`) | Not run inside sandbox (`~/.keras-facenet` inaccessible; previously verified passing on Fedora) |
| `frontend` `vitest run` | **19 passed, 0 failed** (5 files) |
| `frontend` `oxlint` | **0 errors, 1 warning** (17 files) |
| `frontend` `tsc -b --pretty false` | **Passed** (`0` errors) |
| `frontend` `vite build` | **Passed** in `1.07 s` (`index-*.js`: `359.76 kB` / `115.73 kB` gzip) |

**Clearly separated test types:** Prototype Cosine production tests in `test_production_integration.py` use deterministic synthetic centroid indices in `tmp_path` to prove routing, registry lookup, open-set rejection, blur uncertainty, multi-face handling, and no-fallback safety. They do **not** represent real-world recognition accuracy.

---

## 6. Exact Commands to Run

### Default Preserved `v1` Backend (`facenet_svm`, 5 players)
```bash
# Terminal 1 — Backend
cd backend
../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002

# Terminal 2 — Frontend
cd frontend
npm run dev
```

### Selecting `prototype_cosine` (Only AFTER Human Review & Verified Index Creation)
```bash
cd backend
RECOGNITION_BACKEND=prototype_cosine \
PROTOTYPE_INDEX_DIR=../models/prototype_index \
../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002
```
*(Without a valid index in `PROTOTYPE_INDEX_DIR`, `/api/health/ready` returns `503` and **never** silently falls back to SVM.)*

## 7. Remaining Limitations

1. `7,687` local images remain `Pending` human review; `19` cross-identity duplicate groups block `30` players (`16` men, `14` women).
2. `0` women's identities are currently trained in the active `v1` model.
3. Kaggle uploader's `CC0` claim does not independently verify third-party photo rights.
4. Expanded training must remain disabled until reviewed images clear `get_training_eligible_player_ids()`.
