from __future__ import annotations

from typing import Any

from .embedding_service import embed_query
from .schemas import SearchPlan


class MultimodalEmbeddingRouter:
    def _field_fallbacks(self, field: str) -> list[str]:
        if field == "image_vector":
            return ["image_vector", "multimodal_vector", "vector"]
        if field == "text_vector":
            return ["text_vector", "multimodal_vector", "vector"]
        if field == "audio_vector":
            return ["audio_vector"]
        if field == "video_vector":
            return ["video_vector"]
        return [field, "multimodal_vector", "vector"]

    def get_query_vectors(self, plan: SearchPlan, anchor_record: dict[str, Any] | None = None) -> dict[str, list[float]]:
        fields = plan.vector_fields or ["multimodal_vector"]
        vectors: dict[str, list[float]] = {}
        if plan.use_anchor_vector:
            if not anchor_record:
                raise ValueError("Anchor record is required for query-by-example search.")
            for field in fields:
                vector: list[float] = []
                for candidate in self._field_fallbacks(field):
                    raw = anchor_record.get(candidate)
                    if isinstance(raw, list) and raw:
                        vector = [float(x or 0.0) for x in raw]
                        break
                if not vector:
                    if plan.target_modality == "multimodal":
                        continue
                    if field == "audio_vector":
                        raise ValueError("This case does not have an audio vector yet. Please upload an audio file first.")
                    if field == "video_vector":
                        raise ValueError("This case does not have a video vector yet. Please upload a video first.")
                    raise ValueError(f"{field} is not available for anchor {plan.anchor.raw_value if plan.anchor else ''}.")
                vectors[field] = vector
            if not vectors:
                raise ValueError("This case does not have usable multimodal vectors yet. Please upload media first.")
            return vectors

        text = plan.rewritten_query or plan.original_query or "smart multimodal search"
        for field in fields:
            vector, _model = embed_query(text, target_modality=plan.target_modality or "multimodal")
            vectors[field] = vector
        return vectors


multimodal_embedding_router = MultimodalEmbeddingRouter()
