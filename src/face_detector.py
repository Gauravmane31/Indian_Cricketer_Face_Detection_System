from pathlib import Path

import cv2


class FaceDetector:
    """OpenCV Haar Cascade baseline detector."""

    def __init__(self, cascade_path: str | Path | None = None) -> None:
        path = Path(cascade_path) if cascade_path else Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load OpenCV face cascade: {path}")

    def detect_faces(self, image) -> list[tuple[int, int, int, int]]:
        if image is None or getattr(image, "size", 0) == 0:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return [tuple(int(value) for value in face) for face in faces]
