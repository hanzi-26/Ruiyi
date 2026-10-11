from __future__ import annotations

import hashlib
import math
from pathlib import Path

from .embedding_service import EMBEDDING_DIM, fuse_vectors


def _normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(float(x or 0.0) ** 2 for x in values)) or 1.0
    return [float(x or 0.0) / norm for x in values]


def _fit_dim(values: list[float], dim: int = EMBEDDING_DIM) -> list[float]:
    arr = [float(x or 0.0) for x in values]
    if len(arr) < dim:
        arr.extend([0.0] * (dim - len(arr)))
    return arr[:dim]


def deterministic_file_embedding(path: str, dim: int = EMBEDDING_DIM) -> list[float]:
    file_path = Path(path)
    if file_path.exists():
        digest = hashlib.sha256(file_path.read_bytes()).digest()
    else:
        digest = hashlib.sha256(str(path or "missing-media").encode("utf-8")).digest()
    values: list[float] = []
    counter = 0
    while len(values) < dim:
        block = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        values.extend(((b / 127.5) - 1.0) for b in block)
        counter += 1
    return _normalize(values[:dim])


def valid_embedding_vector(vector: list[float] | None, dim: int = EMBEDDING_DIM) -> bool:
    if not isinstance(vector, list) or len(vector) != dim:
        return False
    try:
        return all(math.isfinite(float(x)) for x in vector)
    except Exception:
        return False


class MultimodalEmbeddingService:
    def embed_video(self, video_path: str) -> tuple[list[float], str]:
        # TODO: replace deterministic placeholder with a real video embedding backend.
        return deterministic_file_embedding(video_path), "deterministic-video-file-hash"

    def embed_audio(self, audio_path: str) -> tuple[list[float], str]:
        # TODO: replace deterministic placeholder with a real audio embedding backend.
        return deterministic_file_embedding(audio_path), "deterministic-audio-file-hash"

    def fuse_multimodal_vectors(
        self,
        image_vector: list[float] | None = None,
        text_vector: list[float] | None = None,
        audio_vector: list[float] | None = None,
        video_vector: list[float] | None = None,
    ) -> tuple[list[float], dict[str, object]]:
        candidates = {
            "image_vector": image_vector,
            "text_vector": text_vector,
            "audio_vector": audio_vector,
            "video_vector": video_vector,
        }
        vectors: list[list[float]] = []
        used: list[str] = []
        skipped: list[dict[str, object]] = []
        for name, vector in candidates.items():
            if vector in (None, []):
                continue
            if valid_embedding_vector(vector):
                vectors.append([float(x or 0.0) for x in vector])
                used.append(name)
            else:
                skipped.append({
                    "field": name,
                    "reason": "dimension_mismatch_or_invalid_values",
                    "dimension": len(vector) if isinstance(vector, list) else None,
                    "expected_dimension": EMBEDDING_DIM,
                })
        if not vectors:
            return [], {
                "used_modalities": [],
                "skipped_modalities": skipped,
                "warning": "No valid modality vectors available to fuse.",
            }
        return fuse_vectors(vectors), {
            "used_modalities": used,
            "skipped_modalities": skipped,
            "warning": None,
        }


multimodal_embedding_service = MultimodalEmbeddingService()
