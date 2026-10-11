from __future__ import annotations

from typing import Any
import json

from .lancedb_service import lancedb_service
from .schemas import AnchorRef


def normalize_metadata(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row or {})
    try:
        meta = json.loads(str(item.get("meta_json") or "{}"))
    except Exception:
        meta = {}
    modal_vectors = meta.get("modal_vectors") if isinstance(meta, dict) else {}
    if not isinstance(modal_vectors, dict):
        modal_vectors = {}
    if not item.get("diagnosis_label") and item.get("dx"):
        item["diagnosis_label"] = item.get("dx")
    if not item.get("dx") and item.get("diagnosis_label"):
        item["dx"] = item.get("diagnosis_label")
    if not item.get("modality") and item.get("data_type"):
        item["modality"] = item.get("data_type")
    if not item.get("data_type") and item.get("modality"):
        item["data_type"] = item.get("modality")
    if not item.get("file_name") and item.get("original_filename"):
        item["file_name"] = item.get("original_filename")
    if item.get("sex"):
        sex = str(item.get("sex")).lower()
        item["sex"] = sex if sex in {"female", "male"} else "unknown"
    try:
        if item.get("age") not in (None, ""):
            item["age"] = int(float(item.get("age")))
    except Exception:
        item["age"] = 0
    vector = item.get("vector") or []
    for field in ["image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"]:
        if not item.get(field) and isinstance(modal_vectors.get(field), list):
            item[field] = modal_vectors.get(field)
    modality = str(item.get("modality") or "").lower()
    item.setdefault("multimodal_vector", vector)
    if modality == "image" or item.get("image_path"):
        item.setdefault("image_vector", vector)
    if modality in {"text", "report", "structured"}:
        item.setdefault("text_vector", vector)
    if modality == "audio" or item.get("audio_path"):
        item.setdefault("audio_vector", vector)
    if modality == "video" or item.get("video_path"):
        item.setdefault("video_vector", vector)
    item.setdefault("metadata", {})
    return item


class AnchorResolverService:
    def _rows(self) -> list[dict[str, Any]]:
        total = lancedb_service.count_assets(include_multimodal_inputs=False)
        rows: list[dict[str, Any]] = []
        for offset in range(0, total, 500):
            rows.extend(lancedb_service.list_assets(limit=500, offset=offset, include_multimodal_inputs=False))
        return [normalize_metadata(row) for row in rows]

    def resolve_anchor(self, anchor: AnchorRef) -> dict[str, Any] | None:
        raw = str(anchor.raw_value or "").strip()
        if not raw:
            return None
        raw_lower = raw.lower()
        fields = [anchor.ref_type]
        if anchor.ref_type == "unknown":
            fields = ["patient_id", "image_id", "lesion_id", "file_name", "record_id"]
        matched: list[dict[str, Any]] = []
        for row in self._rows():
            for field in fields:
                if field == "record_id":
                    values = [row.get("id"), row.get("short_id")]
                elif field == "file_name":
                    values = [row.get("file_name"), row.get("original_filename")]
                else:
                    values = [row.get(field)]
                if any(str(value or "").lower() == raw_lower for value in values):
                    matched.append(row)
                    break
        if not matched:
            return None

        hint = anchor.modality_hint
        def rank(row: dict[str, Any]) -> tuple[int, int, int]:
            modality = str(row.get("modality") or row.get("data_type") or "").lower()
            hint_score = 5 if hint != "unknown" and modality == hint else 0
            if hint == "video" and row.get("video_path"):
                hint_score = 6
            if hint == "audio" and row.get("audio_path"):
                hint_score = 6
            image_score = 3 if row.get("image_path") or modality == "image" else 0
            vector_score = 2 if row.get(f"{hint}_vector") or row.get("vector") else 0
            return (hint_score, image_score, vector_score)

        matched.sort(key=rank, reverse=True)
        return matched[0]


anchor_resolver_service = AnchorResolverService()
