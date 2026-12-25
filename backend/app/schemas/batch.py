from pydantic import BaseModel

from .prediction import PredictionResponse


class BatchItem(BaseModel):
    filename: str
    status: str
    prediction: PredictionResponse | None = None
    error: str | None = None
