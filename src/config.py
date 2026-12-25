from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
METADATA_DIR = DATA_DIR / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
EVALUATION_DIR = REPORTS_DIR / "evaluation"
FIGURES_DIR = REPORTS_DIR / "figures"

CLASS_NAMES = (
    "virat_kohli",
    "rohit_sharma",
    "jasprit_bumrah",
    "shubman_gill",
    "hardik_pandya",
)
PLAYER_NAMES = {
    "virat_kohli": "Virat Kohli",
    "rohit_sharma": "Rohit Sharma",
    "jasprit_bumrah": "Jasprit Bumrah",
    "shubman_gill": "Shubman Gill",
    "hardik_pandya": "Hardik Pandya",
}
UNKNOWN_CLASS = "unknown"
IMAGE_SIZE = (224, 224)
RANDOM_SEED = 42
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3
DROPOUT = 0.3
MIN_IMAGES_PER_CLASS = 5
MODEL_PATH = MODELS_DIR / "best_model.keras"
CLASS_MAPPING_PATH = MODELS_DIR / "class_mapping.json"
THRESHOLD_PATH = MODELS_DIR / "rejection_threshold.json"
MODEL_SELECTION_PATH = MODELS_DIR / "model_selection.json"

# Conservative uncertainty band layered on top of the preserved rejection threshold.
# Values below the calibrated threshold are rejected as "unknown".
# Values above the threshold with a narrow margin or within the borderline band
# are flagged as "uncertain" rather than presented as confident classifications.
UNCERTAIN_MARGIN_THRESHOLD = float(os.getenv("UNCERTAIN_MARGIN_THRESHOLD", "0.15"))
UNCERTAIN_SCORE_BAND = float(os.getenv("UNCERTAIN_SCORE_BAND", "0.08"))
SEVERE_BLUR_LAPLACIAN_THRESHOLD = 15.0

# Optional override for keras-facenet weight cache directory.
FACENET_CACHE_DIR: str | None = os.getenv("FACENET_CACHE_DIR") or None

# Unified dataset governance statuses.
GOVERNANCE_REVIEW_STATUSES = (
    "Pending",
    "Approved",
    "Rejected",
    "Uncertain",
    "Duplicate",
    "Invalid",
)
LEGACY_TO_GOVERNANCE_STATUS = {
    "Pending": "Pending",
    "Verified": "Approved",
    "Incorrect label": "Rejected",
    "Ambiguous": "Uncertain",
    "Poor quality": "Rejected",
    "Approved": "Approved",
    "Rejected": "Rejected",
    "Uncertain": "Uncertain",
    "Duplicate": "Duplicate",
    "Invalid": "Invalid",
}
