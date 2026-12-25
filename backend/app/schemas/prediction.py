from pydantic import BaseModel, Field


class Box(BaseModel):
    x: int
    y: int
    width: int
    height: int


class FaceQuality(BaseModel):
    face_width: int
    face_height: int
    face_area_fraction: float
    blur_laplacian_variance: float | None = None
    brightness_mean: float | None = None
    contrast_stddev: float | None = None
    warnings: list[str] = Field(default_factory=list)


class Alternative(BaseModel):
    player: str
    score: float


class FacePrediction(BaseModel):
    box: Box
    player_id: str | None = None
    predicted_class: str
    predicted_player: str
    gender_category: str | None = None
    decision_state: str = "accepted"
    rejected: bool
    uncertain: bool = False
    uncertainty_reasons: list[str] = Field(default_factory=list)
    decision_score: float
    score_margin: float = 0.0
    score_label: str = "Uncalibrated SVM score"
    score_semantics: str
    alternatives: list[Alternative]
    quality: FaceQuality | None = None


class Timings(BaseModel):
    image_decode_ms: float
    face_detection_ms: float
    embedding_extraction_ms: float | None = None
    classification_ms: float | None = None
    total_ms: float


class PredictionResponse(BaseModel):
    prediction_id: str
    recognition_backend: str = "facenet_svm"
    model_version: str = "v1.0.0-svm-5class"
    supported_identity_count: int = 5
    detected_faces: int
    faces: list[FacePrediction]
    processing_status: str
    error: str | None = None
    timings_ms: Timings
