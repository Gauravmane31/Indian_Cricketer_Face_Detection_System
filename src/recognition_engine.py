"""Scalable, modular face-recognition architecture supporting incremental expansion.

Separates:
1. Face detection (src.face_detector.FaceDetector)
2. Face alignment & preprocessing (FaceAligner + src.preprocessing)
3. Embedding normalization (l2_normalize)
4. Identity retrieval:
   - CosineNNRetriever (L2-normalized cosine similarity over stored embeddings)
   - PrototypeRetriever (per-identity L2-normalized centroid; O(1) incremental add/remove)
   - Existing Linear SVM baseline (src.embedding_svm.load_svm_predictor)
5. Open-set rejection & uncertainty estimation (OpenSetRejector)
6. Persistent incremental index (IncrementalEmbeddingIndex)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.config import IMAGE_SIZE


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1-D or 2-D array of embedding vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("Expected non-empty 1-D or 2-D embedding array.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    normalized = arr / np.maximum(norms, eps)
    if not np.all(np.isfinite(normalized)):
        raise ValueError("Normalized embeddings contain non-finite values.")
    return normalized[0] if single else normalized


class FaceAligner:
    """Lightweight optional eye-landmark horizontal aligner using OpenCV Haar eye cascade.

    Safely falls back to the unaligned RGB crop whenever two plausible eyes are not
    detected in the upper region of the face box.
    """

    def __init__(self, output_size: tuple[int, int] = IMAGE_SIZE) -> None:
        self.output_size = output_size
        eye_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
        self._eye_cascade = cv2.CascadeClassifier(str(eye_path))

    def align_crop(self, face_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (rgb_224x224_crop, was_aligned)."""
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Face crop is empty.")
        if face_bgr.ndim == 2:
            face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_GRAY2BGR)
        elif face_bgr.shape[2] == 4:
            face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_BGRA2BGR)

        h, w = face_bgr.shape[:2]
        aligned = False
        candidate = face_bgr
        if not self._eye_cascade.empty() and min(h, w) >= 60:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            upper = gray[: int(h * 0.65), :]
            eyes = self._eye_cascade.detectMultiScale(
                upper, scaleFactor=1.1, minNeighbors=6, minSize=(max(10, w // 10), max(10, h // 10))
            )
            if len(eyes) >= 2:
                # Pick two widest/largest detections separated horizontally.
                sorted_eyes = sorted(eyes, key=lambda e: -(int(e[2]) * int(e[3])))[:2]
                centers = sorted(
                    [(int(x + ew / 2), int(y + eh / 2)) for x, y, ew, eh in sorted_eyes],
                    key=lambda pt: pt[0],
                )
                (lx, ly), (rx, ry) = centers
                dx, dy = rx - lx, ry - ly
                if dx > w * 0.2:
                    angle = math.degrees(math.atan2(dy, dx))
                    if abs(angle) <= 25.0:
                        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
                        candidate = cv2.warpAffine(
                            face_bgr,
                            matrix,
                            (w, h),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        aligned = True

        resized = cv2.resize(candidate, self.output_size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), aligned


class OpenSetRejector:
    """Explicit 4-state open-set decision rule over bounded similarity/confidence scores."""

    def __init__(
        self,
        reject_threshold: float,
        uncertain_margin: float = 0.08,
        uncertain_band: float = 0.05,
        severe_blur_threshold: float = 15.0,
    ) -> None:
        self.reject_threshold = float(reject_threshold)
        self.uncertain_margin = float(uncertain_margin)
        self.uncertain_band = float(uncertain_band)
        self.severe_blur_threshold = float(severe_blur_threshold)

    def decide(
        self,
        ranked_candidates: Sequence[tuple[str, float]],
        *,
        blur_laplacian_variance: float | None = None,
    ) -> dict:
        if not ranked_candidates:
            return {
                "status": "unknown",
                "player_id": None,
                "score": 0.0,
                "margin": 0.0,
                "reasons": ["No registered identities available."],
            }
        top1_id, top1_score = ranked_candidates[0][0], float(ranked_candidates[0][1])
        top2_score = float(ranked_candidates[1][1]) if len(ranked_candidates) > 1 else 0.0
        margin = top1_score - top2_score
        reasons: list[str] = []

        if top1_score < self.reject_threshold:
            return {
                "status": "unknown",
                "player_id": None,
                "score": top1_score,
                "margin": margin,
                "reasons": [
                    f"Top similarity ({top1_score:.3f}) is below rejection threshold ({self.reject_threshold:.3f})."
                ],
            }
        if margin < self.uncertain_margin:
            reasons.append(f"Narrow top-1/top-2 margin ({margin:.3f} < {self.uncertain_margin:.3f}).")
        if top1_score < self.reject_threshold + self.uncertain_band:
            reasons.append(
                f"Score ({top1_score:.3f}) is close to rejection threshold ({self.reject_threshold:.3f})."
            )
        if blur_laplacian_variance is not None and blur_laplacian_variance < self.severe_blur_threshold:
            reasons.append("Severe blur detected in face crop.")

        return {
            "status": "uncertain" if reasons else "recognized",
            "player_id": top1_id,
            "score": top1_score,
            "margin": margin,
            "reasons": reasons,
        }


class PrototypeRetriever:
    """Centroid-based cosine recognizer supporting O(1) incremental player updates."""

    def __init__(self, embedding_dim: int = 512) -> None:
        self.embedding_dim = embedding_dim
        self._player_ids: list[str] = []
        self._centroids: np.ndarray = np.empty((0, embedding_dim), dtype=np.float32)
        self._sample_counts: dict[str, int] = {}

    @property
    def player_count(self) -> int:
        return len(self._player_ids)

    @property
    def player_ids(self) -> list[str]:
        return list(self._player_ids)

    def add_or_update_identity(self, player_id: str, embeddings: np.ndarray) -> None:
        normed = l2_normalize(embeddings)
        if normed.ndim == 1:
            normed = normed[np.newaxis, :]
        if normed.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected dim {self.embedding_dim}, got {normed.shape[1]}.")
        centroid = l2_normalize(np.mean(normed, axis=0))
        if player_id in self._player_ids:
            idx = self._player_ids.index(player_id)
            self._centroids[idx] = centroid
        else:
            self._player_ids.append(player_id)
            self._centroids = (
                centroid[np.newaxis, :]
                if self._centroids.shape[0] == 0
                else np.vstack([self._centroids, centroid[np.newaxis, :]])
            )
        self._sample_counts[player_id] = int(normed.shape[0])

    def remove_identity(self, player_id: str) -> bool:
        if player_id not in self._player_ids:
            return False
        idx = self._player_ids.index(player_id)
        self._player_ids.pop(idx)
        self._centroids = np.delete(self._centroids, idx, axis=0)
        self._sample_counts.pop(player_id, None)
        return True

    def fit(self, embeddings: np.ndarray, player_ids: Sequence[str]) -> None:
        if len(embeddings) != len(player_ids):
            raise ValueError("embeddings and player_ids length mismatch.")
        grouped: dict[str, list[np.ndarray]] = {}
        for vec, pid in zip(embeddings, player_ids, strict=True):
            grouped.setdefault(pid, []).append(vec)
        self._player_ids = []
        self._centroids = np.empty((0, self.embedding_dim), dtype=np.float32)
        self._sample_counts = {}
        for pid in sorted(grouped):
            self.add_or_update_identity(pid, np.stack(grouped[pid], axis=0))

    def query(self, embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if self._centroids.shape[0] == 0:
            return []
        q = l2_normalize(embedding)
        # Cosine similarity in [-1, 1] over L2-normalized vectors.
        scores = self._centroids @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [(self._player_ids[int(i)], float(scores[int(i)])) for i in order]

    def query_batch(self, embeddings: np.ndarray, top_k: int = 5) -> list[list[tuple[str, float]]]:
        if self._centroids.shape[0] == 0:
            return [[] for _ in range(len(embeddings))]
        q = l2_normalize(embeddings)
        sim_matrix = q @ self._centroids.T
        results = []
        for row in sim_matrix:
            order = np.argsort(row)[::-1][:top_k]
            results.append([(self._player_ids[int(i)], float(row[int(i)])) for i in order])
        return results

    def save(self, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        np_path = directory / "prototype_centroids.npz"
        meta_path = directory / "prototype_meta.json"
        np.savez_compressed(np_path, centroids=self._centroids)
        meta = {
            "embedding_dim": self.embedding_dim,
            "player_ids": self._player_ids,
            "sample_counts": self._sample_counts,
            "score_semantics": "Cosine similarity in [-1, 1] to L2-normalized identity centroids (NOT a probability).",
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return {
            "centroids_bytes": np_path.stat().st_size,
            "meta_bytes": meta_path.stat().st_size,
            "player_count": self.player_count,
        }

    @classmethod
    def load(cls, directory: Path) -> "PrototypeRetriever":
        meta = json.loads((directory / "prototype_meta.json").read_text(encoding="utf-8"))
        centroids = np.load(directory / "prototype_centroids.npz")["centroids"]
        instance = cls(embedding_dim=int(meta["embedding_dim"]))
        instance._player_ids = list(meta["player_ids"])
        instance._centroids = np.asarray(centroids, dtype=np.float32)
        instance._sample_counts = dict(meta.get("sample_counts", {}))
        return instance


class CosineNNRetriever:
    """Exact cosine-similarity nearest-neighbor retriever (max-per-identity scoring)."""

    def __init__(self, embedding_dim: int = 512) -> None:
        self.embedding_dim = embedding_dim
        self._embeddings: np.ndarray = np.empty((0, embedding_dim), dtype=np.float32)
        self._labels: list[str] = []

    def add_identity(self, player_id: str, embeddings: np.ndarray) -> None:
        normed = l2_normalize(embeddings)
        if normed.ndim == 1:
            normed = normed[np.newaxis, :]
        if normed.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected dim {self.embedding_dim}, got {normed.shape[1]}.")
        self._embeddings = (
            normed
            if self._embeddings.shape[0] == 0
            else np.vstack([self._embeddings, normed])
        )
        self._labels.extend([player_id] * normed.shape[0])

    def fit(self, embeddings: np.ndarray, player_ids: Sequence[str]) -> None:
        self._embeddings = l2_normalize(embeddings)
        self._labels = list(player_ids)

    def query(self, embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if self._embeddings.shape[0] == 0:
            return []
        q = l2_normalize(embedding)
        scores = self._embeddings @ q
        best_by_id: dict[str, float] = {}
        for label, score in zip(self._labels, scores, strict=True):
            s = float(score)
            if label not in best_by_id or s > best_by_id[label]:
                best_by_id[label] = s
        ranked = sorted(best_by_id.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]
