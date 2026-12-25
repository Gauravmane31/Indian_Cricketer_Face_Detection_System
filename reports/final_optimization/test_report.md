# Test report

## Final automated results

| Command | Result |
|---|---|
| `./.venv/bin/python -m pytest -q tests` | 29 passed |
| `./.venv/bin/python -m pytest -q backend/tests` | 12 passed |
| `./.venv/bin/python -m pytest -q` | 41 passed |
| `cd frontend && npm test` | 13 passed |
| `cd frontend && npm run build` | Passed; production chunks generated |
| `cd frontend && npx tsc -b --pretty false` | Passed (also run as part of the production build) |

The Python test suite emitted three deprecation warnings in the combined run: Starlette's `TestClient` warning about its `httpx` integration, plus two protobuf deprecations concerning Python 3.14 compatibility. There were no test failures in the final run.

## Coverage added or exercised

- Backend request validation for empty, oversized, unsupported, corrupt, and no-face uploads.
- Multiple detected faces, known-player output, unknown rejection, and one-time model initialization.
- Mixed-validity batch behavior and an actual known-image single-vs-batch response comparison; item order and per-item errors are retained.
- Frontend invalid type/size handling, API error display, unavailable backend/model states, mixed batches, and accepted drag/drop events.
- Bounding-box mapping through contain-fit layout, theme persistence, CSV generation, and download-helper invocation.
- Browser smoke checks for responsive layout/navigation, theme persistence, a known-player result, an unknown rejection, and mixed batch processing.

## Editor diagnostics

Pylance returned no diagnostics for `backend/app/services/inference_service.py` or `backend/app/api/routes.py`. The test file had only five severity-4 unused-parameter warnings for intentionally unused pytest fixture parameters; no type or syntax errors were reported.

## Not covered as end-to-end browser assertions

The actual saved CSV download event, live backend failure, live model-not-ready response, physical drag-and-drop, and multi-face browser visualization remain manual checks. See [`ui_verification.md`](ui_verification.md) for precise status.
