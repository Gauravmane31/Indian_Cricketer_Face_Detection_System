from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import IMAGE_SIZE

# Guard against decompression bombs on untrusted image uploads.
Image.MAX_IMAGE_PIXELS = 25_000_000

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def detect_image_magic(raw_bytes: bytes) -> str | None:
    """Return 'jpeg', 'png', or None based on binary header signatures."""
    if not raw_bytes:
        return None
    if raw_bytes.startswith(JPEG_MAGIC):
        return "jpeg"
    if raw_bytes.startswith(PNG_MAGIC):
        return "png"
    return None


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Apply EXIF orientation and normalize grayscale/RGBA images to 3-channel BGR."""
    transposed = ImageOps.exif_transpose(pil_image)
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        rgb = np.asarray(background, dtype=np.uint8)
    else:
        rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image(source: str | Path | bytes):
    """Decode an image file or bytes into a 3-channel BGR uint8 array with EXIF orientation."""
    if isinstance(source, bytes):
        if not source:
            raise ValueError("Image could not be decoded.")
        try:
            with Image.open(BytesIO(source)) as pil_image:
                image = _pil_to_bgr(pil_image)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            image = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        try:
            with Image.open(source) as pil_image:
                image = _pil_to_bgr(pil_image)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Image could not be decoded.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def crop_face(image, box: tuple[int, int, int, int]):
    x, y, width, height = box
    image_height, image_width = image.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(image_width, int(x) + int(width)), min(image_height, int(y) + int(height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Detected face box is outside the image.")
    return image[y1:y2, x1:x2]


def preprocess_face(face):
    if face is None or face.size == 0:
        raise ValueError("Face crop is empty.")
    if face.ndim == 2:
        face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
    elif face.shape[2] == 4:
        face = cv2.cvtColor(face, cv2.COLOR_BGRA2BGR)
    resized = cv2.resize(face, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
