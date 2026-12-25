from pathlib import Path

import cv2


class FaceDetector:
    """OpenCV Haar Cascade baseline detector with bounded, deterministic output."""

    def __init__(self, cascade_path: str | Path | None = None) -> None:
        path = (
            Path(cascade_path)
            if cascade_path
            else Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load OpenCV face cascade: {path}")

    def detect_faces(self, image) -> list[tuple[int, int, int, int]]:
        if image is None or getattr(image, "size", 0) == 0:
            return []
        if image.ndim == 2:
            gray = image
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_height, image_width = gray.shape[:2]
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        validated: list[tuple[int, int, int, int]] = []
        for raw_face in faces:
            x, y, width, height = (int(value) for value in raw_face)
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(image_width, x + width)
            y2 = min(image_height, y + height)
            if x2 > x1 and y2 > y1:
                validated.append((x1, y1, x2 - x1, y2 - y1))
        # Deterministic left-to-right, top-to-bottom ordering for stable UI/API indexing.
        validated.sort(key=lambda box: (box[0], box[1], -box[2] * box[3]))
        return validated
