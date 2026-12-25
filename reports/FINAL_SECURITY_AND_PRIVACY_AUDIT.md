# FINAL SECURITY AND PRIVACY AUDIT

**Date:** 2026-12-21

---

## 1. Findings Fixed During Transformation

| Issue (Baseline) | Fix Applied | Verification |
|---|---|---|
| Raw filesystem path leakage in HTTP `503`/`400` responses (observed `/home/gaurav/.keras-facenet`) | Sanitized all exception messages in `model_service.py`, `inference_service.py`, and `routes.py`; internal exception types logged server-side only | `test_inference_error_does_not_leak_filesystem_paths`, `test_spoofed_magic_bytes_and_no_path_leakage` |
| Extension-only upload check | Added binary magic-byte verification (`JPEG`/`PNG` headers) in `src/preprocessing.py` and enforced in `/api/predict` & `/api/predict/batch` | `test_detect_image_magic_bytes_and_exif_and_grayscale`, `test_spoofed_magic_bytes_and_no_path_leakage` |
| Missing HTTP security & privacy headers | Added `SecurityHeadersMiddleware` (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Cache-Control: no-store, private` on `/api/predict*`) | `test_liveness_readiness_and_security_headers`, `test_spoofed_magic_bytes_and_no_path_leakage` |
| Path traversal / control chars in batch filenames | Added `sanitize_filename()` stripping POSIX/Windows directories and control chars, capped at 120 chars | `test_filename_sanitization_blocks_path_traversal` |
| No combined batch payload limit | Added `max_batch_total_bytes` (`50 MB` default) returning HTTP `413` | `test_batch_total_size_limit` |
| Decompression bomb exposure on PIL decode | Set `Image.MAX_IMAGE_PIXELS = 25_000_000` | Enforced globally in `src/preprocessing.py` |
| Unused `embedding_cache_size` config | Removed dead setting to enforce zero retention of biometric-derived embeddings | Verified in `backend/app/core/config.py` |
| Spreadsheet formula injection in CSV export | Prefixed leading `=`, `+`, `-`, `@`, `\t`, `\r` with `'` in `frontend/src/utils/batchCsv.ts` | `batchCsv.test.ts` (`neutralizes spreadsheet formula injection`) |
| Stray `backend/package-lock.json` | Deleted | Confirmed removed |

## 2. Privacy & Data-Retention Controls

- **In-memory processing:** Uploads are read directly via `await file.read(...)` into memory, decoded with `BytesIO`, passed to FaceNet/SVM, and garbage-collected after the request.
- **No persistence:** `test_uploaded_images_are_not_persisted_to_disk` verifies zero `.png`/`.jpg` artifacts are written to repo or backend directories and probes are absent from response payloads.
- **No logging of image content or filenames:** Application logger statements record exception class names only.
- **No telemetry / external calls:** Inference uses zero cloud APIs or analytics scripts.
- **No training on user uploads:** Read-only inference lifecycle.
- **Restricted CORS:** Explicitly restricted to local origins (`127.0.0.1` / `localhost` on `5173`/`5174`) with `allow_credentials=False` and `allow_methods=["GET", "POST"]`.

## 3. Remaining Security Considerations

- **No authentication / rate limiting:** Acceptable for local loopback academic demonstration; **do not** expose publicly to the internet without adding TLS, rate limiting, reverse-proxy request caps, and access controls.
- **Dependency supply-chain:** `npm ci --offline` reported `0` vulnerabilities across 187 packages. Python `.venv` lacks `pip` module (per prior audit), so `pip check` / CVE scanning should be run outside this environment if deploying.
- **Third-party model weights:** `keras-facenet` downloads weights from its upstream source on first uncached run unless pre-populated via `FACENET_CACHE_DIR`.
