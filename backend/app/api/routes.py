import csv
import json

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.security import sanitize_filename
from app.schemas.batch import BatchItem
from app.schemas.prediction import PredictionResponse
from src.config import CLASS_NAMES, EVALUATION_DIR, REPORTS_DIR
from src.preprocessing import detect_image_magic

router = APIRouter(prefix="/api")

_SUPPORTED_SUFFIXES = {"jpg", "jpeg", "png"}


def image_service(request: Request):
    return request.app.state.inference


@router.get("/health")
def health(request: Request):
    model = request.app.state.model
    info = model.model_info()
    return {
        "status": "ok",
        "model_ready": model.ready,
        "model_state": model.model_state,
        "recognition_backend": info["recognition_backend"],
        "model_version": info["model_version"],
        "supported_identity_count": info["supported_identity_count"],
        "embedder_loaded": model.embedder_loaded,
        "model_error": model.load_error,
        "model_load_seconds": info["load_seconds"],
    }


@router.get("/health/live")
def health_live():
    return {"status": "alive"}


@router.get("/health/ready")
def health_ready(request: Request):
    model = request.app.state.model
    info = model.model_info() if hasattr(model, "model_info") else {}
    backend = info.get("recognition_backend", getattr(model, "backend", None))
    version = info.get("model_version", getattr(model, "model_version", None))
    if not model.ready:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "model_ready": False,
                "model_state": model.model_state,
                "recognition_backend": backend,
                "model_version": version,
                "model_error": model.load_error,
            },
        )
    return {
        "status": "ready",
        "model_ready": True,
        "model_state": model.model_state,
        "recognition_backend": backend,
        "model_version": version,
        "supported_identity_count": info.get("supported_identity_count"),
        "embedder_loaded": model.embedder_loaded,
    }


@router.get("/model-info")
def model_info(request: Request):
    return request.app.state.model.model_info()


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    settings = get_settings()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    safe_name = sanitize_filename(file.filename)
    suffix = safe_name.lower().rsplit(".", 1)[-1] if "." in safe_name else ""
    if suffix not in _SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=415, detail="Only JPG, JPEG, and PNG images are supported."
        )
    content = await file.read(settings.max_upload_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413, detail="Uploaded image exceeds the configured size limit."
        )
    magic = detect_image_magic(content)
    if magic is None:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid JPEG or PNG image."
        )
    result = image_service(request).predict(content)
    if result["processing_status"] == "error":
        if "No face" in result["error"]:
            raise HTTPException(status_code=422, detail=result["error"])
        if "decode" in result["error"].lower():
            raise HTTPException(status_code=400, detail=result["error"])
        raise HTTPException(status_code=503, detail=result["error"])
    return result


@router.post("/predict/batch")
async def batch(request: Request, files: list[UploadFile] = File(...)):
    settings = get_settings()
    if len(files) > settings.max_batch_files:
        raise HTTPException(
            status_code=413, detail=f"Maximum batch size is {settings.max_batch_files}."
        )
    items: list[BatchItem | None] = []
    image_contents: list[bytes] = []
    content_item_indexes: list[int] = []
    inference = image_service(request)
    total_bytes = 0

    for file in files:
        safe_name = sanitize_filename(file.filename)
        content = await file.read(settings.max_upload_bytes + 1)
        if not content:
            items.append(
                BatchItem(filename=safe_name, status="error", error="Uploaded file is empty.")
            )
            continue
        if len(content) > settings.max_upload_bytes:
            items.append(
                BatchItem(
                    filename=safe_name, status="error", error="Image exceeds the size limit."
                )
            )
            continue
        total_bytes += len(content)
        if total_bytes > settings.max_batch_total_bytes:
            raise HTTPException(
                status_code=413, detail="Combined batch upload size exceeds the limit."
            )
        suffix = safe_name.lower().rsplit(".", 1)[-1] if "." in safe_name else ""
        if suffix not in _SUPPORTED_SUFFIXES:
            items.append(
                BatchItem(filename=safe_name, status="error", error="Unsupported image format.")
            )
            continue
        if detect_image_magic(content) is None:
            items.append(
                BatchItem(
                    filename=safe_name,
                    status="error",
                    error="File is not a valid JPEG or PNG image.",
                )
            )
            continue
        content_item_indexes.append(len(items))
        image_contents.append(content)
        items.append(None)

    batch_timings: dict[str, float | None] = {
        "embedding_extraction_ms": None,
        "classification_ms": None,
        "total_ms": 0.0,
    }
    if image_contents:
        predictions, batch_timings = inference.predict_batch(image_contents)
        for item_index, prediction in zip(content_item_indexes, predictions, strict=True):
            items[item_index] = BatchItem(
                filename=sanitize_filename(files[item_index].filename),
                status="completed" if prediction["processing_status"] == "completed" else "error",
                prediction=prediction if prediction["processing_status"] == "completed" else None,
                error=prediction["error"] if prediction["processing_status"] == "error" else None,
            )
    return {
        "items": [item.model_dump() for item in items if item is not None],
        "count": len(items),
        "batch_timings_ms": batch_timings,
    }


@router.get("/analytics")
def analytics(request: Request):
    del request
    summary_path = EVALUATION_DIR / "evaluation_summary.json"
    if not summary_path.is_file():
        raise HTTPException(status_code=404, detail="Evaluation report is unavailable.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary.get("metrics", {})
    labels = list(CLASS_NAMES)
    matrix = []
    matrix_path = EVALUATION_DIR / "confusion_matrix_facenet_svm.csv"
    if matrix_path.is_file():
        with matrix_path.open("r", newline="", encoding="utf-8") as file:
            matrix = [[int(value) for value in row] for row in csv.reader(file)]
    extended_path = REPORTS_DIR / "evaluation_extended" / "extended_evaluation.json"
    extended = (
        json.loads(extended_path.read_text(encoding="utf-8"))
        if extended_path.is_file()
        else None
    )
    return {
        "status": summary.get("status", "unavailable"),
        "selected_backend": summary.get("selected_backend", "facenet_svm"),
        "metrics": metrics,
        "validation_calibration": metrics.get("validation_calibration", {}),
        "per_class": metrics.get("per_class", {}),
        "confusion_matrix": matrix,
        "confusion_matrix_labels": labels,
        "extended": extended,
    }
