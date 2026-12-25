# DATASET REVIEW PROGRESS

**Date:** 2026-12-23  
**Live Fedora Environment Baseline:** Verified (`3/3` real FaceNet API tests passed; `FaceNet Prototype Cosine` achieved `100%` top-1, `100%` known acceptance, `100%` unknown rejection, `0%` FAR on the small `v1` held-out benchmark at threshold `0.753474` — see [live_architecture_comparison.json](evaluation_extended/live_architecture_comparison.json)).  
**Original `v1` Model & Threshold:** Unchanged (`0.490850749562907`). Expanded model **NOT** trained yet.

---

## 1. Current Review Totals (Zero Automatic Approvals)

| Metric | Men's Cricket | Women's Cricket | Total |
|---|---:|---:|---:|
| Registered players | 247 | 82 | **329** |
| Players with local images | 245 | 79 | **324** |
| Total image files | 6,107 | 1,580 | **7,687** |
| **Pending human review** | **6,107 (100%)** | **1,580 (100%)** | **7,687 (100%)** |
| Approved images | 0 | 0 | **0** |
| Rejected images | 0 | 0 | **0** |
| Uncertain images | 0 | 0 | **0** |
| Unresolved cross-identity duplicate groups | — | — | **19** (`2` cross-gender) |
| Blocked players due to duplicate conflict | **16** | **14** | **30** |

## 2. Quality & Detector Audit Snapshot

- **Integrity counts (`n=7,687`):** `7,633` globally unique valid, `24` exact duplicate extra files, `17` unsupported `.gif`, `13` corrupt/oversized (`>25 MP`).
- **Haar Cascade limitation (stratified `n=240` sample):** Men's single-face yield `66.7%` (`10` no-face, `30` multi-face); Women's single-face yield `56.7%` (`19` no-face, `33` multi-face). Detector failures are logged separately and **never** auto-delete photographs or silently mark identities invalid.
- **Audit Log:** Every future human decision (single review, same-player batch review, duplicate resolution) appends immutably to `data/metadata/review_audit_log.jsonl`.
