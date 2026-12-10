# Indian Cricket Player Face Identification System

An educational computer-vision application that classifies a single detected face as one of five selected Indian cricket players, or rejects the class prediction as `Unknown Player`. This is a small academic experiment, not a general-purpose identity system, production service, or surveillance tool.

## Problem and objectives

The project explores whether transfer learning or pretrained face embeddings can distinguish five player classes from a small, existing image collection. It also demonstrates preprocessing, leakage-aware splitting, threshold-based rejection, an auditable human-review workflow, and a Streamlit interface. Dataset size and provenance limit what can be inferred from its scores.

## Features

- OpenCV Haar Cascade face detection; no face alignment is performed.
- Explicit no-face and multiple-face outcomes; the app never selects an arbitrary face.
- Face-quality warnings for small, blurred, unusually bright/dark, or low-contrast crops.
- FaceNet embedding + linear SVM and MobileNetV2 model comparison.
- Identity-separated unknown calibration and test partitions, based only on other cricketers in the source dataset.
- Validation-derived rejection threshold and evaluation reports with actual sample denominators.
- Contact sheets, pending human-review CSV, image-quality statistics, and dataset integrity report.
- Streamlit upload, detected-crop preview, score chart, quality details, and prediction timing.

## Architecture

```text
Image upload
  -> input decode and validation
  -> OpenCV Haar Cascade
  -> require exactly one face
  -> crop and resize to 224 x 224 RGB
  -> selected backend (FaceNet embeddings + linear SVM or MobileNetV2)
  -> validation-derived rejection threshold
  -> player result / Unknown Player + score details
```

For an unknown image, the model still produces five known-class scores. The separate rejection threshold determines whether the top score is accepted; it does not make the model a general unknown-person detector.

## Technology

Python 3.12, TensorFlow/Keras, OpenCV, `keras-facenet`, scikit-learn, NumPy, pandas, Matplotlib/Seaborn, Pillow, KaggleHub, Streamlit, and pytest. Training and prediction were run on CPU; no GPU acceleration is claimed.

## Dataset and provenance

Source: [Avirat Gupta's Indian Cricketers Dataset on Kaggle](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset). The Kaggle page declares **CC0: Public Domain**. That is the uploader's declaration and does not independently establish rights to every third-party photograph.

The original download is preserved under `data/downloads/` and is not modified by the preparation workflow. The inspected archive contains 324 identity folders and 7,687 image files. The organized selection contains 25 source files for each of the five target classes and 250 files from ten other cricketer identities. The latter are used only as a limited unknown-player challenge set.

The archive's image extensions are JPG (7,079), JPEG (351), PNG (236), GIF (17), BMP (1), and JFIF (3). The selected images were organized under `data/raw/<class>/`; unsupported selected image count was zero.

The source manifest is `data/metadata/dataset_manifest.csv`; dataset inventory and provenance are in `data/metadata/dataset_sources.json`. Source directory labels have not been independently human-verified.

The latest integrity audit found 375 organized source files, 81 accepted target-player face crops (15–17 per class), and 161 accepted other-cricketer crops. No images were undecodable, and no exact duplicates were found. Three near-duplicate groups (six images) were detected among the unknown crops; none crossed calibration/test partitions. The known classes had no reported cross-partition near-duplicate groups.

An additional Roboflow project was investigated: [Cricket Dataset Computer Vision Dataset](https://universe.roboflow.com/sampad/cricket-dataset-cgymp). Its page declares CC BY 4.0 and describes an object-detection dataset, but the per-photograph rights were not independently verified. It was not downloaded or mixed into this experiment. No suitable non-cricketer unknown set with independently verified image permissions was added.

## Preprocessing and dataset review

The current validator decodes the organized source images, detects faces, and produces 224 x 224 RGB crops for accepted single-face images. No source image is automatically deleted; rejected source images remain in `data/raw/`. The audit's blur/brightness/contrast flags are review heuristics, not identity or image-quality ground truth.

Generate or refresh review material:

```bash
.venv/bin/python -m src.dataset_review
```

This creates:

- `data/metadata/human_review.csv`: 81 target crops, all initially `Pending`; includes image ID, original filename, assignment, detector status, crop dimensions, optional corrected player, reviewer, timestamp, and notes.
- `reports/dataset_review/contact_sheets/`: large, class-organized contact sheets with filename and image ID below each crop.
- `reports/dataset_review/face_quality_report.csv`: original resolution, detected face size and area fraction, crop size, Laplacian-variance blur score, grayscale brightness/contrast, and non-destructive heuristic flags.
- `reports/dataset_review/dataset_integrity_report.json`: missing manifest references, missing/corrupt crops, duplicate counts, class counts, and near-duplicate leakage checks.

**Human review is pending.** Contact sheets and generated audit data do not verify labels. To apply a human correction, edit `human_review.csv`, set `review_status` to `Incorrect label`, enter `corrected_player`, `reviewer`, and an ISO-8601 `reviewed_at`, then run:

```bash
.venv/bin/python -m src.dataset_review --apply-corrections
.venv/bin/python -m src.dataset_loader
```

The correction workflow writes a separate `data/metadata/applied_label_corrections.csv` and rebuilds split copies using those overrides. It does not alter the original download, raw organized images, or source manifest.

## Splitting and leakage prevention

Known-player images are grouped by perceptual similarity across classes before assignment to fixed-seed 70/15/15 train/validation/test splits. The current split has 55/13/13 known images (11/2/2 Virat Kohli, 11/3/3 Rohit Sharma, 11/3/3 Jasprit Bumrah, 11/2/2 Shubman Gill, and 11/3/3 Hardik Pandya). Unknown images are split by identity: 80 calibration images from five identities and 81 test images from five disjoint identities. The report records zero cross-partition near-duplicate groups. See `data/metadata/split_report.json`.

The known split is small and cannot reliably approximate variation by match, camera, photographic session, or source. The data does not provide sufficient source-event metadata to perform those stronger group splits.

## Model comparison and evaluation

Both backends use the same known-player train/validation/test image partitions:

1. ImageNet-pretrained MobileNetV2 with a five-class softmax head.
2. Pretrained 512-dimensional FaceNet embeddings with a class-balanced linear SVM.

Selection is based on validation macro-F1, then validation accuracy. The test set is not used for model selection or threshold tuning. Run evaluation with:

```bash
.venv/bin/python -m src.evaluate
```

The known test set has 13 images total (2–3 per player). Current results from the fixed held-out split are:

| Backend | Validation accuracy / macro-F1 (n=13) | Test accuracy / balanced accuracy / top-2 / macro-F1 (n=13) | Known test images accepted |
|---|---:|---:|---:|
| MobileNetV2 | 61.5% / 52.7% | 46.2% / 50.0% / 53.8% / 41.3% | 0/13 |
| FaceNet embeddings + linear SVM | 100% / 100% | 100% / 100% / 100% / 100% | 13/13 |

FaceNet-SVM was selected by validation macro-F1, then validation accuracy. Its perfect scores are from only 13 held-out images and do not establish reliable generalization. Per-class metrics and the confusion matrix are saved in `reports/evaluation/classification_report.csv` and `reports/evaluation/confusion_matrix.csv`; the detailed machine-readable record is `reports/evaluation/evaluation_summary.json`. The text report includes denominators, per-class metrics, rejection results, and calibration diagnostics.

Reliability diagrams, expected calibration error, and multiclass Brier score are validation diagnostics only. With just 13 known validation samples, they are too sparse to establish reliable calibration; no new post-hoc calibration transform is fitted. For FaceNet-SVM, validation ECE was 0.258 and multiclass Brier score was 0.095; for MobileNetV2, they were 0.169 and 0.566. The SVM's `predict_proba` values use its internal Platt scaling and are not independently validated as calibrated probabilities. MobileNetV2 scores are raw softmax scores.

## Unknown rejection

The current FaceNet-SVM threshold (0.49085) is estimated using known validation scores and separate unknown calibration identities; it is not tuned on the test set. On the 81 other-cricketer test images, it rejected 74 (91.4%) and falsely accepted 7 (8.6%). It falsely rejected 0/13 known test images. Combined coverage was 20/94 (21.3%); 13/20 (65.0%) of accepted images were correctly classified known players. This low coverage and false-accept rate matter alongside the perfect known-class result. MobileNetV2 rejected 80/81 unknown test images (98.8%) but also rejected all 13 known test images, giving only 1/94 (1.1%) combined coverage.

One separate live Streamlit check used a Dinesh Karthik image from the unknown test identity partition. The app returned `Unknown Player` at a 31.1% top-class score. This is a single UI smoke test, not additional independent evaluation evidence.

This is not a test of arbitrary people: all unknowns are other cricketers from this same dataset. No non-cricketer unknown set with sufficiently verified usage rights was added, so universal or demographic performance claims are unsupported.

## Install, prepare, train, and evaluate

Create and install the isolated Python environment:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Activate it when desired:

```bash
source .venv/bin/activate
```

Prepare data (the public Kaggle endpoint was downloadable without Kaggle credentials in this environment):

```bash
.venv/bin/python -m src.dataset_downloader
.venv/bin/python -m src.dataset_validator
.venv/bin/python -m src.dataset_loader
.venv/bin/python -m src.dataset_review
```

Train both backends and select using validation metrics:

```bash
.venv/bin/python -m src.train --epochs 20 --batch-size 8
```

The latest CPU MobileNetV2 run completed 14 of 20 requested epochs (11.59 seconds) and reached 61.5% validation accuracy / 52.7% validation macro-F1. FaceNet-SVM used pretrained 512-dimensional embeddings and 55 training images; its validation accuracy and macro-F1 were both 100% (13 validation images). These very small validation results are exploratory.

Evaluate both backends and calibrate the rejection threshold:

```bash
.venv/bin/python -m src.evaluate
```

Pretrained weights may be downloaded on first use and cached by their libraries. Training metadata records the actual training date, device, configuration, dependency versions, label mapping, preprocessing configuration, and dataset-manifest hash.

## Run the application and tests

```bash
.venv/bin/streamlit run app.py --server.headless true
.venv/bin/python -m pytest -v
```

The app loads the backend recorded in `models/model_selection.json`. Evaluation must run after training to write the rejection threshold. Class scores are model outputs, not independently calibrated probabilities. A one-face image may still be misclassified; unknown rejection is not guaranteed.

## Application screenshots

No application screenshot containing a real-person image is committed. The face images are not included in the repository; if adding a screenshot for a public portfolio, use an image whose permissions are clear and label the screenshot as a demonstration rather than evidence of model accuracy.

## Project structure

```text
app.py
src/
  dataset_downloader.py
  dataset_validator.py
  dataset_loader.py
  dataset_review.py
  face_detector.py
  preprocessing.py
  embedding_svm.py
  model.py
  train.py
  evaluate.py
  predict.py
tests/
data/
  downloads/        # ignored; original source archive
  raw/              # ignored; organized source images
  processed/        # ignored; generated face crops
  splits/           # ignored; generated split copies
  metadata/         # provenance, validation, split, and review records
models/             # generated model files are ignored
reports/
  dataset_review/
  evaluation/
  figures/
  PROJECT_RESUME_BULLETS.md
```

## GitHub hygiene and licensing

`.gitignore` excludes the virtual environment, original download, raw/processed/split images, trained model files, evaluation plots, caches, and Streamlit secrets. The trained MobileNetV2 artifact is approximately 12 MB and the SVM artifact approximately 180 KB; model artifacts are ignored rather than committed. Recreate them by following the training steps above. Do not upload source photographs or model artifacts without checking applicable rights and repository limits.

The repository does not currently declare a license for its own source code. Choose and add one before presenting the project as open-source. Third-party dependencies and pretrained weights retain their own licenses and notices.

## Limitations and future work

- Only 15–17 face crops per target player passed preprocessing; each known test class has only two or three images.
- No human label audit has been completed yet. The review CSV and contact sheets are pending human input.
- The source collection and extra Roboflow candidate do not establish independently verified rights to each photograph.
- Similarity hashes cannot guarantee that all alternate crops or photographs from the same event are grouped.
- Haar Cascade is not a robust face detector and does not align faces.
- Unknown rejection has been evaluated only on other cricketers from this dataset; arbitrary-person and non-cricketer evaluation remains unavailable.
- Calibration diagnostics are highly uncertain due to the small validation set.
- The project has no application screenshot committed and no source-code license selected.
- Future improvements: obtain a larger consented or clearly licensed dataset, conduct and record human review, split by match/session/source when reliable metadata exists, evaluate non-cricketer unknowns, and remeasure on a larger untouched test set.
