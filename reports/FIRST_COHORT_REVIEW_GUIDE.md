# FIRST COHORT REVIEW GUIDE

Step-by-step workflow to manually review the **23-player first cohort (`535` total images: `375` men + `160` women)**.

---

## 1. Start the Review Workspace

```bash
# Terminal 1 — FastAPI backend
cd backend
../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002

# Terminal 2 — React frontend
cd frontend
npm run dev
```
Open **`http://localhost:5173/dataset`** and enter your real reviewer identifier (top right).

## 2. Review Order

1. **Resolve the 2 P1 cross-gender duplicate groups** in the **Duplicate Groups** tab (`dup_5b56fad9c4ca` and `dup_6e5598dcd0c1`).
2. Switch to **Image Review**. The **First Cohort (23)** checkbox is **enabled by default** (`535` images).
3. Use the **player dropdown** to review **one player completely** before moving to the next:
   - Start with the **8 women's cohort players** (`160` images, ~5–8 minutes) so women's cricket reaches parity first.
   - Continue with the **15 men's cohort players** (`375` images, ~10–15 minutes).
4. Click any thumbnail to open the high-res preview modal showing dimensions, integrity, and license status.
5. Keyboard shortcuts inside the preview modal:
   - `A` → Approve
   - `U` → Uncertain
   - `R` → Reject
   - `←` / `K` → Previous image
   - `→` / `J` → Next image
   - `Esc` → Close preview
6. **Batch actions:** Select multiple verified images of the **same player only** and confirm the dialog. Mixed-player selections are blocked in both UI and server (`400 Bad Request`).
7. *(Optional)* Verify career metadata for at least 2 of the 7 clean women's alternates (*Harleen Deol*, *Ekta Bisht*, *Shikha Pandey*, *Poonam Yadav*, *Rajeshwari Gayakwad*, *Radha Yadav*, *Taniya Bhatia*) to bring the women's cohort from `8` to `10+`.

## 3. Check Readiness

Open the **Training Readiness** tab or run:
```bash
.venv/bin/python -m src.first_cohort
```
Only players with **`>= 10` human-approved unique images** and **`0` unresolved duplicate conflicts** qualify for Phase 3 Prototype Cosine training.
