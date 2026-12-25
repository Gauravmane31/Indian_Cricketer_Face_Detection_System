# SECURITY AND PRIVACY AUDIT

**Date:** 2026-12-23  
**Related Earlier Audit:** [FINAL_SECURITY_AND_PRIVACY_AUDIT.md](FINAL_SECURITY_AND_PRIVACY_AUDIT.md)

---

## 1. Security Controls Active Across Original & Expanded Endpoints

- **Upload validation:** Extension + binary JPEG/PNG magic-byte verification + `Image.MAX_IMAGE_PIXELS = 25_000_000` decompression-bomb cap (confirmed blocking two real `30.1 MP` and `36.2 MP` files in the Kaggle download).
- **Resource caps:** `10 MB` per upload, `10` images max per batch, `50 MB` combined batch limit, paginated registry/review endpoints (`limit <= 500` players, `limit <= 200` review items).
- **Sanitization:** `sanitize_filename()` strips directory traversal & control chars; CSV export neutralizes formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`); all API exceptions sanitized so filesystem paths are never exposed.
- **HTTP security & privacy headers:** `SecurityHeadersMiddleware` applies `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and `Cache-Control: no-store, private` on `/api/predict*`.
- **Input validation on new write endpoints:**
  - `POST /api/players`: strict Pydantic field lengths/enums + duplicate identity/alias collision rejection (`409 Conflict`).
  - `POST /api/dataset/review`: strict allowed decision enum (`Pending`, `Approved`, `Rejected`, `Uncertain`, `Duplicate`, `Invalid`), required reviewer identifier, auditable separate JSON file (never mutates raw source images!).
- **Zero arbitrary code execution:** No `eval`, `exec`, dynamic imports of user input, or shell invocation.

## 2. Privacy & Data-Retention Controls

- Uploaded user photos stay strictly in memory, are never persisted to disk, never logged, never cached as biometric embeddings, and never used for training.
- Frontend session metrics hold only anonymized counts/timestamps/latencies in ephemeral browser memory.
- CORS restricted to local origins (`localhost`/`127.0.0.1` on ports `5173`/`5174`), `allow_credentials=False`, `allow_methods=["GET", "POST"]`.

## 3. Known Limitations

- Local academic demonstration only—no auth, TLS, or rate limiting. Do **not** expose directly to the public internet.
- `scikit-learn` / Python `.venv` lacks `pip`, so run CVE checks outside this environment if deploying.
