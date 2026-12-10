from pathlib import Path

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
