from __future__ import annotations

import json
import math
import re
from typing import Any

from .config import settings

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - optional in lightweight demos
    np = None


VECTOR_FIELDS = {"vector", "image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"}
EMBEDDING_DIM = int(settings.embedding_dim or 512)
MEDIA_EXT_RE = re.compile(r"\.(jpg|jpeg|png|mp4|mov|avi|webm|mp3|wav|m4a|aac|ogg)$", re.I)


def normalize_embedding_id(value: Any) -> str:
    return MEDIA_EXT_RE.sub("", str(value or "").strip().lower())


def embedding_key_for(row: dict[str, Any]) -> str:
    record_id = normalize_embedding_id(row.get("record_id") or row.get("id"))
    if record_id:
        return f"record:{record_id}"
    image_id = normalize_embedding_id(row.get("image_id"))
    if image_id:
        return f"image:{image_id}"
    patient_id = normalize_embedding_id(row.get("patient_id"))
    file_name = normalize_embedding_id(row.get("file_name") or row.get("original_filename") or row.get("image_path") or row.get("file_path"))
    if patient_id and file_name:
        return f"patient_file:{patient_id}:{file_name}"
    if patient_id:
        return f"patient:{patient_id}"
    return ""


def _modal_vectors(row: dict[str, Any]) -> dict[str, list[float]]:
    try:
        meta = json.loads(str(row.get("meta_json") or "{}"))
    except Exception:
        meta = {}
    vectors = meta.get("modal_vectors") if isinstance(meta, dict) else {}
    if not isinstance(vectors, dict):
        return {}
    out: dict[str, list[float]] = {}
    for key, value in vectors.items():
        if isinstance(value, list):
            try:
                out[str(key)] = [float(x or 0.0) for x in value]
            except Exception:
                continue
    return out


def validate_vector(vec: Any, expected_dim: int = EMBEDDING_DIM) -> tuple[bool, str | None, list[float]]:
    if vec is None:
        return False, "missing_vector", []
    if not isinstance(vec, list):
        return False, "invalid_vector", []
    if len(vec) == 0:
        return False, "invalid_vector", []
    if expected_dim and len(vec) != int(expected_dim):
        return False, "dimension_mismatch", []
    out: list[float] = []
    try:
        for value in vec:
            if value is None:
                return False, "invalid_vector", []
            number = float(value)
            if math.isnan(number) or math.isinf(number):
                return False, "invalid_vector", []
            out.append(number)
    except Exception:
        return False, "invalid_vector", []
    if not any(x != 0.0 for x in out):
        return False, "missing_vector", []
    return True, None, out


def is_valid_vector(vec: Any, expected_dim: int = EMBEDDING_DIM) -> bool:
    return validate_vector(vec, expected_dim)[0]


def row_vector_with_field(
    row: dict[str, Any],
    vector_field: str,
    fallback_vector_fields: list[str] | None = None,
) -> tuple[list[float], str, bool, str | None]:
    vector_field = vector_field if vector_field in VECTOR_FIELDS else "image_vector"
    candidates = [vector_field]
    for field in fallback_vector_fields or []:
        if field in VECTOR_FIELDS and field not in candidates:
            candidates.append(field)
    modal = _modal_vectors(row)
    first_reason: str | None = None
    for field in candidates:
        values: list[tuple[str, Any]] = [(field, row.get(field))]
        if field in modal:
            values.append((field, modal.get(field)))
        if field in {"image_vector", "multimodal_vector", "vector"}:
            values.append(("vector", row.get("vector")))
        for actual_field, value in values:
            ok, reason, vector = validate_vector(value)
            if ok:
                return vector, actual_field, actual_field != vector_field, None
            if reason == "invalid_vector" or not first_reason:
                first_reason = reason
    return [], vector_field, False, first_reason or "missing_vector"


def row_vector(row: dict[str, Any], vector_field: str) -> list[float]:
    return row_vector_with_field(row, vector_field)[0]


def row_vector_status(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for field in ["image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector", "vector"]:
        vector, actual_field, used_fallback, reason = row_vector_with_field(row, field)
        status[field] = {
            "available": bool(vector),
            "dim": len(vector),
            "actual_field": actual_field,
            "used_fallback": used_fallback,
            "reason": reason,
        }
    return status


class EmbeddingMapService:
    def __init__(self, lancedb_service: Any) -> None:
        self.lancedb_service = lancedb_service

    def _pca2(self, vectors: list[list[float]]) -> list[tuple[float, float]]:
        if not vectors:
            return []
        try:
            from sklearn.decomposition import PCA  # type: ignore
            if len(vectors) == 1:
                return [(0.0, 0.0)]
            coords = PCA(n_components=2, random_state=42).fit_transform(vectors)
            return [(float(x), float(y)) for x, y in coords[:, :2]]
        except Exception:
            pass
        if np is None:
            return self._deterministic_fallback(vectors)
        arr = np.array(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return []
        if arr.shape[0] == 1:
            return [(0.0, 0.0)]
        arr = arr - arr.mean(axis=0, keepdims=True)
        try:
            _, _, vh = np.linalg.svd(arr, full_matrices=False)
            comps = vh[:2].T
            coords = arr @ comps
            if coords.shape[1] == 1:
                coords = np.concatenate([coords, np.zeros((coords.shape[0], 1), dtype=np.float32)], axis=1)
            return [(float(x), float(y)) for x, y in coords[:, :2]]
        except Exception:
            return self._deterministic_fallback(vectors)

    def _deterministic_fallback(self, vectors: list[list[float]]) -> list[tuple[float, float]]:
        coords = []
        for vector in vectors:
            left = sum(float(x or 0.0) for x in vector[::2])
            right = sum(float(x or 0.0) for x in vector[1::2])
            coords.append((float(left), float(right)))
        return coords

    def build_table_embedding_map(
        self,
        vector_field: str = "image_vector",
        limit: int = 500,
        method: str = "pca",
        current_rows: list[dict[str, Any]] | None = None,
        fallback_vector_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            return self._build_table_embedding_map(
                vector_field=vector_field,
                limit=limit,
                method=method,
                current_rows=current_rows,
                fallback_vector_fields=fallback_vector_fields,
            )
        except Exception as exc:
            return {
                "success": False,
                "vector_field": vector_field if vector_field in VECTOR_FIELDS else "image_vector",
                "method": method if method in {"pca", "svd"} else "pca",
                "points": [],
                "stats": {
                    "total_rows": 0,
                    "vector_available_count": 0,
                    "invalid_vector_count": 0,
                    "sampled_count": 0,
                    "points_count": 0,
                    "skipped_reasons": {},
                },
                "error": f"Embedding map failed, fallback required: {type(exc).__name__}",
            }

    def _build_table_embedding_map(
        self,
        vector_field: str = "image_vector",
        limit: int = 500,
        method: str = "pca",
        current_rows: list[dict[str, Any]] | None = None,
        fallback_vector_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        vector_field = vector_field if vector_field in VECTOR_FIELDS else "image_vector"
        limit = max(1, min(int(limit or 500), 500))
        rows = self.lancedb_service._load_query_rows(max_rows=20000)
        rows.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        current_keys = {embedding_key_for(x) for x in (current_rows or []) if embedding_key_for(x)}
        current_ids = {normalize_embedding_id(x.get("record_id") or x.get("id")) for x in (current_rows or [])}
        current_image_ids = {normalize_embedding_id(x.get("image_id")) for x in (current_rows or [])}
        current_patient_files = {
            (normalize_embedding_id(x.get("patient_id")), normalize_embedding_id(x.get("file_name") or x.get("original_filename") or x.get("image_path") or x.get("file_path")))
            for x in (current_rows or [])
        }
        current_patient_ids = {normalize_embedding_id(x.get("patient_id")) for x in (current_rows or [])}
        current_ids.discard("")
        current_image_ids.discard("")
        current_patient_ids.discard("")
        current_patient_files.discard(("", ""))

        skipped_reasons = {"missing_vector": 0, "invalid_vector": 0, "dimension_mismatch": 0}
        invalid_vector_count = 0
        vector_available_count = 0
        pending_count = sum(1 for r in rows if str(r.get("embedding_status") or "").lower() in {"pending", "queued", "metadata_only"})
        embedding_failed_count = sum(1 for r in rows if str(r.get("embedding_status") or "").lower() == "embedding_failed")
        missing_file_count = sum(1 for r in rows if str(r.get("embedding_status") or "").lower() == "missing_file")
        selected: list[tuple[dict[str, Any], list[float], str, bool]] = []
        selected_keys: set[str] = set()
        expected_dim: int | None = None

        def current_match(row: dict[str, Any]) -> bool:
            key = embedding_key_for(row)
            if key and key in current_keys:
                return True
            record_id = normalize_embedding_id(row.get("id") or row.get("record_id"))
            image_id = normalize_embedding_id(row.get("image_id"))
            patient_id = normalize_embedding_id(row.get("patient_id"))
            file_name = normalize_embedding_id(row.get("original_filename") or row.get("file_name") or row.get("image_path") or row.get("file_path"))
            return (
                bool(record_id and record_id in current_ids)
                or bool(image_id and image_id in current_image_ids)
                or bool(patient_id and file_name and (patient_id, file_name) in current_patient_files)
                or bool(patient_id and patient_id in current_patient_ids)
            )

        def add_row(row: dict[str, Any], vector: list[float], actual_field: str, used_fallback: bool) -> None:
            key = embedding_key_for(row) or f"record:{normalize_embedding_id(row.get('id'))}"
            if key in selected_keys:
                return
            selected.append((row, vector, actual_field, used_fallback))
            selected_keys.add(key)

        for row in rows:
            vector, actual_field, used_fallback, reason = row_vector_with_field(row, vector_field, fallback_vector_fields)
            if not vector:
                if reason in skipped_reasons:
                    skipped_reasons[reason] += 1
                if reason == "invalid_vector":
                    invalid_vector_count += 1
                continue
            vector_available_count += 1
            if expected_dim is None:
                expected_dim = len(vector)
            if len(vector) != expected_dim:
                skipped_reasons["dimension_mismatch"] += 1
                invalid_vector_count += 1
                continue
            if len(selected) < limit:
                add_row(row, vector, actual_field, used_fallback)
        sampled_count = len(selected)
        for row in rows:
            if not current_match(row):
                continue
            vector, actual_field, used_fallback, reason = row_vector_with_field(row, vector_field, fallback_vector_fields)
            if not vector:
                continue
            if expected_dim is not None and len(vector) != expected_dim:
                continue
            if expected_dim is None:
                expected_dim = len(vector)
            add_row(row, vector, actual_field, used_fallback)
        coords = self._pca2([vector for _, vector, _, _ in selected])
        points = []
        for (row, vector, actual_field, used_fallback), (x, y) in zip(selected, coords):
            patient_id = row.get("patient_id")
            image_id = row.get("image_id")
            file_name = row.get("original_filename")
            embedding_key = embedding_key_for(row)
            points.append({
                "record_id": row.get("id"),
                "patient_id": patient_id,
                "patient_id_norm": normalize_embedding_id(patient_id),
                "image_id": image_id,
                "image_id_norm": normalize_embedding_id(image_id),
                "file_name": file_name,
                "file_name_norm": normalize_embedding_id(file_name),
                "embedding_key": embedding_key,
                "vector_field": actual_field,
                "requested_vector_field": vector_field,
                "actual_vector_field": actual_field,
                "used_fallback": used_fallback,
                "vector_dim": len(vector),
                "x": x,
                "y": y,
                "dx": row.get("diagnosis_label"),
                "diagnosis_label": row.get("diagnosis_label"),
                "age": row.get("age"),
                "sex": row.get("sex"),
                "localization": row.get("localization"),
                "modality": row.get("data_type"),
                "dim": len(vector),
            })
        stats = {
            "total_rows": len(rows),
            "vector_available_count": vector_available_count,
            "invalid_vector_count": invalid_vector_count,
            "sampled_count": sampled_count,
            "points_count": len(points),
            "skipped_reasons": skipped_reasons,
            "no_vector_count": skipped_reasons.get("missing_vector", 0),
            "pending_count": pending_count,
            "embedding_failed_count": embedding_failed_count,
            "missing_file_count": missing_file_count,
        }
        return {
            "success": True,
            "vector_field": vector_field,
            "method": method if method in {"pca", "svd"} else "pca",
            "total_rows": len(rows),
            "vector_available_count": vector_available_count,
            "invalid_vector_count": invalid_vector_count,
            "sampled_count": sampled_count,
            "points_count": len(points),
            "skipped_reasons": skipped_reasons,
            "no_vector_count": skipped_reasons.get("missing_vector", 0),
            "pending_count": pending_count,
            "embedding_failed_count": embedding_failed_count,
            "missing_file_count": missing_file_count,
            "stats": stats,
            "error": None,
            "count": len(points),
            "points": points,
        }
