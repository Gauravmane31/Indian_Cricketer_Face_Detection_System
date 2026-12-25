# TRAINING READINESS REPORT

**Date:** 2026-12-23  
**Threshold:** `min_approved_images = 10` (configurable via CLI `--min-approved` or `/api/dataset/readiness?min_approved=N`)  
**Machine Report:** [data/metadata/training_readiness.json](../data/metadata/training_readiness.json)

---

## 1. Gender-Aware Readiness Summary

| Metric | Men's Cricket | Women's Cricket | Total |
|---|---:|---:|---:|
| Registered players | 247 | 82 | **329** |
| Players with local images | 245 | 79 | **324** |
| Approved images | 0 | 0 | **0** |
| Pending images | 6,107 | 1,580 | **7,687** |
| Rejected images | 0 | 0 | **0** |
| Uncertain images | 0 | 0 | **0** |
| **`ready_for_training`** | **0** | **0** | **0** |
| **`duplicate_conflict`** (blocked by unresolved cross-ID dupe) | **16** | **14** | **30** |
| `pending_human_review` | 228 | 65 | **293** |
| `insufficient_approved_images` | 1 (`Ravi Shastri`, 9 imgs) | 0 | **1** |
| `missing_authorized_images` | 2 | 3 | **5** |
| `excluded` | 0 | 0 | **0** |

## 2. Eligibility Rules Enforced

1. **Unresolved cross-identity duplicate groups strictly block ALL involved players** (`duplicate_conflict`) regardless of approved count.
2. **Pending, uncertain, rejected, duplicate, and invalid images never count** toward `min_approved_images`.
3. **No duplication inflation:** Sample counts are never padded by duplicating images.
4. **Awaiting-image entries** (`Yashasvi Jaiswal`, `Rinku Singh`, `Shreyanka Patil`, `Arundhati Reddy`, `Mithali Raj`) stay explicitly marked `missing_authorized_images`.

## 3. Licensing Blocker

All `7,687` local files carry Kaggle's uploader-declared `CC0: Public Domain` notice, which does **not** independently verify third-party photo copyright or publicity rights. Licensing status is displayed directly inside both the thumbnail preview modal and duplicate review cards.
