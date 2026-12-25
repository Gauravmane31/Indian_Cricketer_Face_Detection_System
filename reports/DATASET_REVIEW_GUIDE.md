# DATASET REVIEW GUIDE

How to efficiently review the 329-player dataset using **Dataset Manager** (`/dataset`) and CLI tools.

---

## 1. Start the Review Workspace

```bash
# Terminal 1 — Backend
cd backend && ../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002

# Terminal 2 — Frontend
cd frontend && npm run dev
```
Open `http://localhost:5173/dataset` and enter your reviewer identifier in the top-right input.

## 2. Recommended Review Order

### Step A — Resolve the 19 Cross-Identity Duplicate Groups First
1. Open the **Duplicate Groups** tab (2 cross-gender collisions appear first!).
2. Inspect both side-by-side thumbnails, player IDs, genders, dimensions, and license status.
3. Click **Same Photo**, **Different**, **Exclude**, or leave **Unresolved**.
4. For identity corrections (assigning a specific photo to a verified `corrected_player_id`), call `POST /api/dataset/duplicates/resolve` with `"decision": "correct_identity"`, `"target_item_id"`, and `"corrected_player_id"`.

### Step B — Player-by-Player Thumbnail Review
1. Switch to **Image Review**.
2. Filter by **gender** (`women` / `men`), search a specific player (e.g., `Smriti Mandhana`), and filter `Pending`.
3. Click any thumbnail to open the high-res preview modal (`thumb=0` served read-only).
4. Use keyboard shortcuts for speed:
   - `A` → Approve
   - `U` → Uncertain
   - `R` → Reject
   - `←` / `K` → Previous image
   - `→` / `J` → Next image
   - `Esc` → Close modal
5. **Batch review:** Check multiple thumbnails belonging to the **same player only** and click **Batch Approve / Uncertain / Reject**. Mixed-player batches are blocked both in the UI and on the server (`400 Bad Request`).

### Step C — Verify Training Readiness
1. Open the **Training Readiness** tab (or run `.venv/bin/python -m src.training_readiness --min-approved 10`).
2. Confirm counts separately for **Men's** and **Women's** cricket before scheduling any expanded FaceNet + Prototype Cosine training run.

## 3. Audit Trail & Safety

- Every action writes immutably to `data/metadata/review_audit_log.jsonl` (viewable at `GET /api/dataset/audit-log`).
- Raw source files in `data/downloads/` are **never** modified or deleted.
- Keep Haar Cascade detection failures distinct from wrong-identity rejections.
