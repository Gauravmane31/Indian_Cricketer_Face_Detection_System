import sys
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError

from app.core.config import get_settings
from app.core.exceptions import validation_exception_handler
from app.core.logging import configure_logging
from app.core.security import SecurityHeadersMiddleware
from app.api.routes import router
from app.api.registry_routes import router as registry_router
from app.services.image_service import ImageService
from app.services.inference_service import InferenceService
from app.services.model_service import ModelService


configure_logging()


@asynccontextmanager
async def lifespan(application: FastAPI):
    model = ModelService()
    model.initialize()
    application.state.model = model
    application.state.inference = InferenceService(model, ImageService())
    yield


app = FastAPI(
    title="Indian Cricketer Face Identification API",
    version="1.0.0",
    description="Local experimental FaceNet-SVM face identification API.",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.include_router(router)
app.include_router(registry_router)
