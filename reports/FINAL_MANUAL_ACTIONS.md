# FINAL MANUAL ACTIONS

Only tasks requiring your direct local environment, FaceNet weights, Docker daemon, human label review, or legal/data decisions are listed here.

---

## 1. Run Live FaceNet Tests & Architecture Comparison (Outside Sandbox)

```bash
# Run the 3 live FaceNet API tests (requires ~/.keras-facenet or FACENET_CACHE_DIR)
.venv/bin/python -m pytest -v backend/tests/test_api.py -k "test_real_"

# Compare preserved Linear SVM vs Cosine-NN vs Prototype Cosine on real held-out splits
.venv/bin/python -m src.benchmark_architectures --mode live-facenet
```

## 2. Human Label & Duplicate Review (Critical Before Large-Scale Retraining)

1. **Resolve the 19 cross-identity exact duplicate groups** listed in `data/metadata/large_scale_quality_summary.json` (especially cross-gender collisions like `Pochiah Krishnamurthy` / `Veda Krishnamurthy` and `Rashid Patel` / `Vivek Razdan` / `Yastika Bhatia`).
2. **Review `81` pending `v1` crops** (`reports/dataset_review/contact_sheets/` → `data/metadata/human_review.csv`).
3. **Review women's & expanded men's folders** in the **Dataset Manager** UI (`/dataset`) before including them in a trained multi-hundred-class index (`data/metadata/dataset_review_decisions.json`).
4. **Confirm photo copyright/reuse rights** before redistributing or publishing images beyond local academic evaluation.

## 3. Acquire Authorized Photos for Awaiting-Image Players

Register or add openly licensed (e.g., Wikimedia Commons CC-BY / CC-BY-SA) images for:
- `Yashasvi Jaiswal` (`ind_m_yashasvi_jaiswal`)
- `Rinku Singh` (`ind_m_rinku_singh`)
- `Shreyanka Patil` (`ind_w_shreyanka_patil`)
- `Arundhati Reddy` (`ind_w_arundhati_reddy`)
- `Mithali Raj` (`ind_w_mithali_raj`)
- Optional extra images for `Ravi Shastri` (`9` raw images, currently flagged `insufficient_data`).

## 4. Expand Recognition Model to Men's + Women's Cricket

Once reviewed & FaceNet weights are cached locally:
- Extract 512-D embeddings for approved single-face crops only.
- Build a leakage-safe train/val/test split across both men's and women's players + disjoint unknown calibration/test identities.
- Fit and compare `PrototypeRetriever` (recommended for 324+ players: `630 KB`, `0.204 ms` incremental add) vs `CosineNNRetriever` vs `CalibratedClassifierCV(SVC())`.
- Update `models/` only after beating/matching the preserved `v1` baseline on comparable held-out splits.

## 5. Manual Browser E2E & Optional Docker Verification

- Open `/players`, `/dataset`, `/performance`, `/identify`, `/batch`, and `/about` against the live backend.
- Verify real CSV download file contents, multi-face bounding-box overlay alignment, physical drag-and-drop, and outage/model-not-ready UI states.
- Run `docker compose build && docker compose up -d` once Docker daemon is running locally.
