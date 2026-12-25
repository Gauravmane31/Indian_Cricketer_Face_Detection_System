from pydantic import BaseModel
from typing import Any


class AnalyticsResponse(BaseModel):
    status: str
    selected_backend: str
    metrics: dict[str, Any]
    validation_calibration: dict[str, Any]
    per_class: dict[str, Any]
    confusion_matrix: list[list[int]]
    confusion_matrix_labels: list[str]
    extended: dict[str, Any] | None = None
