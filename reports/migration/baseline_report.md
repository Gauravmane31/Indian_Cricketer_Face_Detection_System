# Migration Baseline Report

## Audit date

2026-12-11

## Repository state

The audit began with a clean Git working tree. The original application was `app.py` using Streamlit. The ML implementation was in `src/`.

## Original test result

- Original test suite: 29 passed
- Warnings: 2
- Python: 3.12.16
- TensorFlow: 2.16.2
- OpenCV: 4.11.0.86

## Existing architecture

- Streamlit upload UI
- OpenCV Haar Cascade detection
- Optional exactly-one-face restriction
- 224 x 224 RGB cropping
- FaceNet 512-dimensional embeddings
- Linear SVM / preselected FaceNet-SVM
- Validation-derived rejection threshold

## Preserved artifacts

- `models/face_embedding_svm.joblib`
- `models/class_mapping.json`
- `models/rejection_threshold.json`
- `models/model_selection.json`
- `models/model_metadata.json`
- `reports/evaluation/evaluation_summary.json`

## Actual evaluation

The held-out known test set has 13 images:

- FaceNet-SVM accuracy: 100%
- Balanced accuracy: 100%
- Top-2 accuracy: 100%
- Macro F1: 100%
- Known accepted: 13/13
- Known false rejection: 0/13

Unknown-person challenge set:

- 81 other-cricketer test images
- Rejected: 74/81
- False acceptance: 7/81
- Rejection threshold: `0.490850749562907`
- Overall coverage: 20/94

These are exploratory results. The known test set is extremely small, and unknown evaluation is not a general-person or non-cricketer population.

## Representative real inference benchmark

One representative Virat Kohli test image produced:

- Detected faces: 1
- Image decode: 9.4 ms
- Face detection: 22.1 ms
- FaceNet embedding extraction: 6509.1 ms
- SVM classification: 14.2 ms
- API total: 6565.0 ms

This is a cold/warm-limited local CPU observation. FaceNet cold initialization and library state can materially affect repeated measurements.

## Bottlenecks

- FaceNet embedding extraction is the dominant inference cost.
- The original Streamlit process also handles ML and UI in one application.
- Repeated model loading must be avoided.
- The 13-image known test set makes measured 100% accuracy unreliable as generalization evidence.
