from pathlib import Path

import cv2

from src.config import IMAGE_SIZE


def load_image(source: str | Path | bytes):
    if isinstance(source, bytes):
        import numpy as np

        image = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Image could not be decoded.")
    return image


def crop_face(image, box: tuple[int, int, int, int]):
    x, y, width, height = box
    image_height, image_width = image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(image_width, x + width), min(image_height, y + height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Detected face box is outside the image.")
    return image[y1:y2, x1:x2]


def preprocess_face(face):
    if face is None or face.size == 0:
        raise ValueError("Face crop is empty.")
    resized = cv2.resize(face, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
