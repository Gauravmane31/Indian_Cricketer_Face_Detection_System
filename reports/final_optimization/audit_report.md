# Final optimization audit

## Scope and safeguards

Reviewed the existing React/TypeScript application, routes, upload and preview flows, API client and error states, image detection and overlay mapping, FastAPI routes and lifecycle, model/inference services, tests, existing benchmark report, and dependency manifests. This work preserves the React + FastAPI architecture. It does not replace FaceNet or the linear SVM, and does not change model artifacts, datasets, preprocessing order, evaluation reports, or the rejection threshold (`0.490850749562907`).

## Findings and changes

### Backend and inference

- FastAPI creates one `ModelService` and one `InferenceService` in its lifespan. `ModelService.initialize()` is guarded against repeat initialization and loads the SVM predictor once. FaceNet is lazily cached by the existing embedding module; it is not reconstructed for each API request.
- The startup health timing measures predictor/classifier initialization, not the lazy first FaceNet invocation. In the verified running process, health reported `model_load_seconds: 0.002`; this is not a measure of cold FaceNet initialization.
- The dominant warm inference stage remains FaceNet embedding generation. Image decoding, Haar Cascade detection, and SVM classification are materially smaller; see the benchmark report for measured stage distributions.
- The batch endpoint previously incurred repeated model calls. Valid images are now preprocessed and passed to one predictor call, while input ordering and per-file validation errors are preserved. A real-image test verifies single and batch prediction/rejection parity.
- No TensorFlow thread changes, model conversion, eager invocation, resolution reduction, or forced startup warm-up were introduced. The tested direct eager invocation was slower than the existing predictor path, and moving first-use work to startup would not remove it.

### Frontend

- The Performance route is lazy-loaded so Recharts is not part of the initial JavaScript chunk. This is a route-load optimization, not a reduction in total bundled JavaScript.
- The performance chart now reads the report's `f1-score` key instead of `f1`.
- Bounding-box display now maps source-image coordinates through `object-fit: contain` letterboxing.
- Mixed batches retain supported images while reporting invalid selections individually instead of discarding the valid files.
- Removed the 320px body minimum width after responsive browser checks exposed horizontal overflow on the narrow phone viewport.
- Theme initialization runs before the app renders, avoiding a light-theme flash when a saved dark theme is present.

### Dependencies and artifacts

- `npm ls --depth=0` resolved all declared frontend dependencies. No duplicate direct dependency entries were identified; dependency versions were not changed. Recharts remains used by the deferred Performance page.
- Verified runtime versions include Python 3.12.16, TensorFlow 2.16.2, OpenCV 4.11.0, `keras-facenet` 0.3.2, scikit-learn 1.10.0, NumPy 1.26.4, and FastAPI 0.167.0. The Python virtual environment does not contain the `pip` module, so `pip check` could not run; no packages were installed to work around that.
- Git status confirms no changes to `src/`, `models/`, `data/`, or `reports/evaluation/`. The preserved threshold was read back as `0.490850749562907`.

## Remaining constraints

The first FaceNet invocation still has substantial cold-start cost. CPU thread tuning and additional model/runtime changes were not applied without controlled evidence that they preserve output and improve performance. This system remains experimental and retains the dataset and identity-generalization limitations described in the README.
