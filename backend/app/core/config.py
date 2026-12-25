import os
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings:
    app_name: str = "Indian Cricketer Face Identification API"
    cors_origins: tuple[str, ...] = (
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    )
    max_upload_bytes: int = 10 * 1024 * 1024
    max_batch_files: int = 10
    max_batch_total_bytes: int = 50 * 1024 * 1024
    # Selectable recognition backend: "facenet_svm" (preserved v1 default) or "prototype_cosine".
    recognition_backend: str = "facenet_svm"
    prototype_index_dir: Path = PROJECT_ROOT / "models" / "prototype_index"
    prototype_reject_threshold: float = 0.7534741163253784

    def __init__(self) -> None:
        origins = os.getenv("CORS_ORIGINS")
        if origins:
            self.cors_origins = tuple(
                origin.strip() for origin in origins.split(",") if origin.strip()
            )
        self.max_upload_bytes = int(
            os.getenv("MAX_UPLOAD_BYTES", str(self.max_upload_bytes))
        )
        self.max_batch_files = int(
            os.getenv("MAX_BATCH_FILES", str(self.max_batch_files))
        )
        self.max_batch_total_bytes = int(
            os.getenv("MAX_BATCH_TOTAL_BYTES", str(self.max_batch_total_bytes))
        )
        self.recognition_backend = os.getenv(
            "RECOGNITION_BACKEND", self.recognition_backend
        ).strip()
        proto_dir = os.getenv("PROTOTYPE_INDEX_DIR")
        if proto_dir:
            self.prototype_index_dir = Path(proto_dir)
        proto_thr = os.getenv("PROTOTYPE_REJECT_THRESHOLD")
        if proto_thr:
            self.prototype_reject_threshold = float(proto_thr)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
