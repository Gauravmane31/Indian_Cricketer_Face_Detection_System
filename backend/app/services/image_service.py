import time

from src.face_detector import FaceDetector
from src.preprocessing import crop_face, load_image, preprocess_face
from src.predict import _face_quality


class ImageService:
    def __init__(self) -> None:
        self.detector = FaceDetector()

    def decode(self, content: bytes):
        return load_image(content)

    def detect(self, image) -> tuple[list[tuple[int, int, int, int]], float]:
        started = time.perf_counter()
        faces = self.detector.detect_faces(image)
        return faces, (time.perf_counter() - started) * 1000

    def preprocess(self, image, box):
        quality = _face_quality(image, box)
        crop = crop_face(image, box)
        face = preprocess_face(crop)
        return face, quality
