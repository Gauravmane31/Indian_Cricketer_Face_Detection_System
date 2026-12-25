# FINAL DATASET AND MODEL CARD

**Model Version:** `facenet_svm` (`1.0.0`, trained `2026-12-10T17:48:58Z`)  
**Dataset Manifest SHA-256:** `f24d3e29d62b57da40e43ed7a92d12bbc0679538736d1fc8d20609e4428e2e91`

---

## 1. Model Details

- **Architecture:** Pretrained `keras-facenet` (512-D embeddings, key `20180402-114759`) + `scikit-learn` `SVC(C=1.0, kernel="linear", probability=True, class_weight="balanced", random_state=42)`.
- **Detector & Preprocessing:** OpenCV `haarcascade_frontalface_default.xml` (`scaleFactor=1.1`, `minNeighbors=5`, `minSize=(30, 30)`), EXIF orientation normalized, deterministic left-to-right ordering, bounding-box crop resized to `224 × 224` RGB `[0, 255]`, no landmark alignment.
- **Preserved Artifacts:** `models/face_embedding_svm.joblib` (`181,168` bytes), `models/class_mapping.json`, `models/rejection_threshold.json` (`0.490850749562907`).
- **Supported Classes (5):** Virat Kohli, Rohit Sharma, Jasprit Bumrah, Shubman Gill, Hardik Pandya.

## 2. Intended & Prohibited Uses

- **Intended:** Local, offline academic computer-vision demonstration and software-engineering portfolio project illustrating face detection, embedding extraction, SVM classification, open-set rejection, and full-stack ML engineering.
- **Prohibited:** Surveillance, webcam monitoring, multi-camera tracking, law enforcement, access control, employee screening, identity verification, tracking private individuals, or any consequential legal, financial, medical, or safety decision.

## 3. Dataset Provenance, Rights & Governance

- **Source:** Kaggle dataset `aviratgupta/indian-cricketers-dataset`.
- **Uploader-declared license:** `CC0: Public Domain`.
- **Rights verification status:** **UNVERIFIED.** The uploader's Kaggle declaration does not independently verify copyright, publicity, or consent rights for third-party photographs.
- **Human label review status:** **81/81 known crops remain `Pending`** in [human_review.csv](../data/metadata/human_review.csv). Folder names were used as provided; no labels were fabricated or silently marked verified.
- **Governance statuses supported:** `Pending`, `Approved`, `Rejected`, `Uncertain`, `Duplicate`, `Invalid` (mapped cleanly from legacy review statuses in [src/config.py](../src/config.py)).

## 4. Evaluation Methodology & Known Limitations

- **Split counts:** `55` train / `13` val / `13` test (known); `80` calibration / `81` test (unknown cricketers). Zero exact, near-duplicate, source-group, or identity leakage across partitions.
- **Headline held-out results:** Known test accuracy `13/13` (Wilson 95% CI `77.2%–100.0%`); unknown rejection `74/81` (`91.4%`, CI `83.2%–95.8%`); FAR `7/81` (`8.6%`, CI `4.2%–16.8%`).
- **Bias & representation limits:** Trained strictly on 5 male Indian public-figure cricketers. Performance across demographics, ages, facial hair/glasses, profile poses, heavy occlusion, or non-cricketer populations is **unknown and untested**.
- **Rejection & uncertainty behavior:** Scores `< 0.490851` return `unknown`; borderline scores (`< threshold + 0.08`), narrow top-1/top-2 margins (`< 0.15`), or severely blurred crops (`Laplacian < 15.0`) return `uncertain`.

## 5. Privacy Practices

- All inference runs locally in memory.
- Uploaded images are never persisted to disk, logged, cached as embeddings, transmitted to external APIs, or used for retraining.
- Session activity counters in the React UI are strictly ephemeral browser-memory counts without filenames or image data.
