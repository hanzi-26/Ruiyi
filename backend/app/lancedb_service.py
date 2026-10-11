from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings
from .embedding_map_service import is_valid_vector

try:
    import lancedb  # type: ignore
    import pyarrow as pa  # type: ignore
except Exception:  # pragma: no cover - optional dependency in demo installs
    lancedb = None
    pa = None


LANCEDB_PATH = Path(settings.lancedb_path)
TABLE_NAME = "patient_multimodal_assets"
FALLBACK_PATH = LANCEDB_PATH / "fallback_assets.json"
VECTOR_DIM = int(settings.embedding_dim or 512)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_float_list(value: Any, limit: int | None = None) -> list[float]:
    if not isinstance(value, list):
        return []
    arr = [float(x or 0.0) for x in value]
    return arr[:limit] if limit else arr


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value in [None, "", "nan", "NaN"]:
            return default
        return int(float(value))
    except Exception:
        return default


def _meta_metadata(row: dict[str, Any]) -> dict[str, Any]:
    try:
        meta = json.loads(str(row.get("meta_json") or "{}"))
    except Exception:
        return {}
    if isinstance(meta, dict) and isinstance(meta.get("metadata"), dict):
        return meta["metadata"]
    return {}




def _name_from_meta(row: dict[str, Any]) -> str:
    try:
        meta = json.loads(str(row.get("meta_json") or "{}"))
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        return ""
    for source in (meta.get("row"), meta.get("metadata"), meta.get("raw"), meta.get("raw_metadata"), meta):
        if not isinstance(source, dict):
            continue
        normalized = {str(k).strip().lower().replace(" ", "_"): v for k, v in source.items()}
        for key in ("name", "patient_name", "patientname", "姓名"):
            value = source.get(key) or normalized.get(key)
            if value not in (None, "", "-", "unknown"):
                v = str(value).strip()
                if len(v) >= 8 and any(ch.isdigit() for ch in v) and any(ch.isalpha() for ch in v):
                    continue
                return v
    return ""

def _merge_modal_vectors(meta_json: str, data_type: str, vector: list[float]) -> str:
    try:
        meta = json.loads(str(meta_json or "{}"))
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    modal_vectors = meta.get("modal_vectors") if isinstance(meta.get("modal_vectors"), dict) else {}
    if is_valid_vector(vector, VECTOR_DIM):
        if data_type == "image":
            modal_vectors.setdefault("image_vector", vector)
        elif data_type in {"text", "report", "structured"}:
            modal_vectors.setdefault("text_vector", vector)
        modal_vectors.setdefault("multimodal_vector", vector)
    meta["modal_vectors"] = modal_vectors
    return json.dumps(meta, ensure_ascii=False)


class LanceDBService:
    def __init__(self) -> None:
        self.enabled = bool(lancedb and pa)
        self.status = "enabled" if self.enabled else "disabled_optional_dependency_missing"
        self._fallback_rows: list[dict[str, Any]] = self._load_fallback_rows()
        if not self.enabled:
            self.db = None
            self.table = None
            return
        try:
            LANCEDB_PATH.mkdir(parents=True, exist_ok=True)
            self.db = lancedb.connect(str(LANCEDB_PATH))
            self.table = self._get_or_create_table()
            if self._fallback_rows and self.table.count_rows() == 0:
                for start in range(0, len(self._fallback_rows), 256):
                    self.table.add(self._fallback_rows[start:start + 256])
                self.status = f"enabled_migrated_fallback:{len(self._fallback_rows)}"
        except Exception as exc:  # old LanceDB files or optional deps can fail in local demos
            self.enabled = False
            self.status = f"fallback_after_lancedb_error:{type(exc).__name__}"
            self.db = None
            self.table = None

    def _get_or_create_table(self):
        assert self.db is not None and pa is not None
        if TABLE_NAME in self.db.table_names():
            return self.db.open_table(TABLE_NAME)
        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("short_id", pa.string()),
            pa.field("patient_id", pa.string()),
            pa.field("owner_user_id", pa.string()),
            pa.field("source_role", pa.string()),
            pa.field("date", pa.string()),
            pa.field("description", pa.string()),
            pa.field("data_type", pa.string()),
            pa.field("title", pa.string()),
            pa.field("content", pa.string()),
            pa.field("file_path", pa.string()),
            pa.field("image_path", pa.string()),
            pa.field("video_path", pa.string()),
            pa.field("audio_path", pa.string()),
            pa.field("title_frame_path", pa.string()),
            pa.field("thumbnail_path", pa.string()),
            pa.field("original_filename", pa.string()),
            pa.field("parse_status", pa.string()),
            pa.field("parsed_text", pa.string()),
            pa.field("risk_level", pa.string()),
            pa.field("risk_score", pa.int32()),
            pa.field("diagnosis_label", pa.string()),
            pa.field("lesion_id", pa.string()),
            pa.field("image_id", pa.string()),
            pa.field("dx_type", pa.string()),
            pa.field("age", pa.int32()),
            pa.field("sex", pa.string()),
            pa.field("localization", pa.string()),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("source", pa.string()),
            pa.field("embedding_status", pa.string()),
            pa.field("embedding_model", pa.string()),
            pa.field("embedding_preview", pa.list_(pa.float32())),
            pa.field("audio_wave", pa.list_(pa.float32())),
            pa.field("jag_last_score", pa.float32()),
            pa.field("jag_last_decision", pa.string()),
            pa.field("jag_last_run_at", pa.string()),
            pa.field("import_job_id", pa.string()),
            pa.field("modality_confidence", pa.float32()),
            pa.field("meta_json", pa.string()),
            pa.field("created_at", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM)),
        ])
        return self.db.create_table(TABLE_NAME, schema=schema)

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "status": self.status, "path": str(LANCEDB_PATH), "table": TABLE_NAME}

    def vector_schema_dim(self) -> int | None:
        if not self.enabled or self.table is None:
            return VECTOR_DIM
        try:
            schema = self.table.schema
            field = schema.field("vector") if hasattr(schema, "field") else None
            vector_type = getattr(field, "type", None)
            dim = getattr(vector_type, "list_size", None)
            return int(dim) if dim else None
        except Exception:
            return None

    def vector_schema_status(self) -> dict[str, Any]:
        actual_dim = self.vector_schema_dim()
        ok = actual_dim in (None, VECTOR_DIM)
        return {
            "ok": ok,
            "expected_dim": VECTOR_DIM,
            "actual_dim": actual_dim,
            "message": None if ok else f"Vector dimension mismatch: expected {actual_dim}, got {VECTOR_DIM}. Rebuild LanceDB before generating embeddings.",
        }

    def _load_fallback_rows(self) -> list[dict[str, Any]]:
        try:
            if FALLBACK_PATH.exists():
                data = json.loads(FALLBACK_PATH.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [self._normalize_row(x) for x in data if isinstance(x, dict)]
        except Exception:
            return []
        return []

    def _save_fallback_rows(self) -> None:
        LANCEDB_PATH.mkdir(parents=True, exist_ok=True)
        FALLBACK_PATH.write_text(json.dumps(self._fallback_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def _make_embedding_preview(self, vector: list[float]) -> list[float]:
        if not vector:
            return []
        return [max(-1.0, min(1.0, float(x or 0.0))) for x in vector[:64]]

    def _make_audio_wave_preview(self, audio_path: str) -> list[float]:
        if not audio_path:
            return []
        return [0.0, 0.24, 0.45, 0.72, 0.32, -0.18, -0.50, -0.12, 0.28, 0.62, 0.22, 0.0]

    def _normalize_row(self, row: dict[str, Any]) -> dict[str, Any]:
        ham_meta = _meta_metadata(row)
        vector = _as_float_list(row.get("vector")) or [0.0] * VECTOR_DIM
        if len(vector) < VECTOR_DIM:
            vector = vector + [0.0] * (VECTOR_DIM - len(vector))
        vector = vector[:VECTOR_DIM]
        asset_id = str(row.get("id") or uuid.uuid4())
        data_type = str(row.get("data_type") or row.get("input_type") or "text")
        file_path = str(row.get("file_path") or "")
        image_path = str(row.get("image_path") or (file_path if data_type == "image" else ""))
        video_path = str(row.get("video_path") or (file_path if data_type == "video" else ""))
        audio_path = str(row.get("audio_path") or (file_path if data_type == "audio" else ""))
        thumbnail_path = str(row.get("thumbnail_path") or "")
        title_frame_path = str(row.get("title_frame_path") or thumbnail_path or image_path or "")
        description = str(row.get("description") or row.get("title") or row.get("content") or row.get("parsed_text") or row.get("original_filename") or "")
        created_at = str(row.get("created_at") or _utc_now())
        tags = row.get("tags") or []
        if isinstance(tags, str):
            tags = [x.strip() for x in tags.split(",") if x.strip()]
        meta_json = _merge_modal_vectors(str(row.get("meta_json") or "{}"), data_type, vector)
        return {
            "id": asset_id,
            "short_id": str(row.get("short_id") or asset_id[:8]),
            "patient_id": str(row.get("patient_id") or ""),
            "owner_user_id": str(row.get("owner_user_id") or ""),
            "source_role": str(row.get("source_role") or ""),
            "date": str(row.get("date") or created_at[:10]),
            "description": description,
            "data_type": data_type,
            "title": str(row.get("title") or description),
            "content": str(row.get("content") or ""),
            "file_path": file_path or image_path or video_path or audio_path,
            "image_path": image_path,
            "video_path": video_path,
            "audio_path": audio_path,
            "title_frame_path": title_frame_path,
            "thumbnail_path": thumbnail_path,
            "original_filename": str(row.get("original_filename") or ""),
            "parse_status": str(row.get("parse_status") or "parsed"),
            "parsed_text": str(row.get("parsed_text") or ""),
            "risk_level": str(row.get("risk_level") or "unknown"),
            "risk_score": int(float(row.get("risk_score") or 0)),
            "diagnosis_label": str(row.get("diagnosis_label") or ham_meta.get("dx") or ham_meta.get("diagnosis_label") or ""),
            "lesion_id": str(row.get("lesion_id") or ham_meta.get("lesion_id") or ""),
            "image_id": str(row.get("image_id") or ham_meta.get("image_id") or ""),
            "dx_type": str(row.get("dx_type") or ham_meta.get("dx_type") or ""),
            "age": _as_int(row.get("age") or ham_meta.get("age"), 0),
            "sex": str(row.get("sex") or ham_meta.get("sex") or ""),
            "localization": str(row.get("localization") or ham_meta.get("localization") or ""),
            "tags": list(tags),
            "source": str(row.get("source") or "manual"),
            "embedding_status": str(row.get("embedding_status") or ("ready" if is_valid_vector(vector, VECTOR_DIM) else "pending")),
            "embedding_model": str(row.get("embedding_model") or ""),
            "embedding_preview": _as_float_list(row.get("embedding_preview"), 64) or self._make_embedding_preview(vector),
            "audio_wave": _as_float_list(row.get("audio_wave")) or self._make_audio_wave_preview(audio_path),
            "jag_last_score": float(row.get("jag_last_score") or 0.0),
            "jag_last_decision": str(row.get("jag_last_decision") or ""),
            "jag_last_run_at": str(row.get("jag_last_run_at") or ""),
            "import_job_id": str(row.get("import_job_id") or ""),
            "modality_confidence": float(row.get("modality_confidence") or 0.5),
            "meta_json": meta_json,
            "created_at": created_at,
            "vector": vector,
        }

    def _append_fallback(self, rows: list[dict[str, Any]]) -> None:
        self._fallback_rows.extend(self._normalize_row(row) for row in rows)
        self._save_fallback_rows()

    def add_asset(
        self,
        patient_id: str,
        owner_user_id: str = "",
        source_role: str = "",
        data_type: str = "text",
        title: str = "",
        content: str = "",
        file_path: str = "",
        description: str = "",
        image_path: str = "",
        video_path: str = "",
        audio_path: str = "",
        title_frame_path: str = "",
        thumbnail_path: str = "",
        original_filename: str = "",
        parse_status: str = "pending",
        parsed_text: str = "",
        risk_level: str = "unknown",
        risk_score: int = 0,
        diagnosis_label: str = "",
        lesion_id: str = "",
        image_id: str = "",
        dx_type: str = "",
        age: int = 0,
        sex: str = "",
        localization: str = "",
        tags: list[str] | None = None,
        source: str = "manual",
        embedding_status: str = "pending",
        embedding_model: str = "",
        embedding_preview: list[float] | None = None,
        audio_wave: list[float] | None = None,
        jag_last_score: float = 0.0,
        jag_last_decision: str = "",
        jag_last_run_at: str = "",
        import_job_id: str = "",
        modality_confidence: float = 0.5,
        meta_json: str = "{}",
        vector: list[float] | None = None,
    ) -> dict[str, Any]:
        asset_id = str(uuid.uuid4())
        vector = vector or [0.0] * VECTOR_DIM
        if not description:
            description = title or content or parsed_text or original_filename
        if not image_path and data_type == "image":
            image_path = file_path
        if not video_path and data_type == "video":
            video_path = file_path
        if not audio_path and data_type == "audio":
            audio_path = file_path
        if not title_frame_path:
            title_frame_path = thumbnail_path or image_path
        row = self._normalize_row({
            "id": asset_id,
            "short_id": asset_id[:8],
            "patient_id": patient_id,
            "owner_user_id": owner_user_id,
            "source_role": source_role,
            "date": datetime.now(timezone.utc).date().isoformat(),
            "description": description or "",
            "data_type": data_type,
            "title": title or description or original_filename or asset_id[:8],
            "content": content or "",
            "file_path": file_path or image_path or video_path or audio_path or "",
            "image_path": image_path or "",
            "video_path": video_path or "",
            "audio_path": audio_path or "",
            "title_frame_path": title_frame_path or "",
            "thumbnail_path": thumbnail_path or "",
            "original_filename": original_filename or "",
            "parse_status": parse_status or "pending",
            "parsed_text": parsed_text or "",
            "risk_level": risk_level or "unknown",
            "risk_score": risk_score,
            "diagnosis_label": diagnosis_label or "",
            "lesion_id": lesion_id or "",
            "image_id": image_id or "",
            "dx_type": dx_type or "",
            "age": age or 0,
            "sex": sex or "",
            "localization": localization or "",
            "tags": tags or [],
            "source": source,
            "embedding_status": embedding_status,
            "embedding_model": embedding_model,
            "embedding_preview": embedding_preview or self._make_embedding_preview(vector),
            "audio_wave": audio_wave or self._make_audio_wave_preview(audio_path),
            "jag_last_score": jag_last_score,
            "jag_last_decision": jag_last_decision,
            "jag_last_run_at": jag_last_run_at,
            "import_job_id": import_job_id,
            "modality_confidence": modality_confidence,
            "meta_json": meta_json or "{}",
            "created_at": _utc_now(),
            "vector": vector,
        })
        self.bulk_add_assets([row], batch_size=1)
        return row

    def bulk_add_assets(self, rows: list[dict[str, Any]], batch_size: int = 128) -> int:
        normalized = [self._normalize_row(row) for row in rows]
        if not normalized:
            return 0
        if self.enabled and self.table is not None:
            try:
                for idx in range(0, len(normalized), max(1, batch_size)):
                    self.table.add(normalized[idx:idx + batch_size])
                return len(normalized)
            except Exception as exc:
                self.enabled = False
                self.status = f"fallback_after_lancedb_write_error:{type(exc).__name__}"
                self.table = None
        self._append_fallback(normalized)
        return len(normalized)

    @staticmethod
    def _asset_key(row: dict[str, Any]) -> tuple[str, str]:
        source = str(row.get("source") or "").strip().lower()
        image_id = str(row.get("image_id") or row.get("original_filename") or "").strip().lower()
        return source, image_id

    def _delete_table_ids(self, asset_ids: list[str], chunk_size: int = 200) -> None:
        if not self.enabled or self.table is None:
            return
        unique_ids = list(dict.fromkeys(str(value) for value in asset_ids if value))
        for start in range(0, len(unique_ids), max(1, chunk_size)):
            chunk = unique_ids[start:start + chunk_size]
            quoted = ",".join("'" + value.replace("'", "''") + "'" for value in chunk)
            self.table.delete(f"id IN ({quoted})")

    def bulk_upsert_assets(self, incoming_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Upsert a batch with one index scan and one fallback persistence write."""
        normalized = [self._normalize_row(dict(row or {})) for row in incoming_rows]
        if not normalized:
            return {"created": 0, "updated": 0, "items": []}

        current = self._load_query_rows(max_rows=20000)
        positions: dict[tuple[str, str], int] = {}
        for idx, row in enumerate(current):
            key = self._asset_key(row)
            if all(key):
                positions.setdefault(key, idx)

        created = 0
        updated = 0
        changed: list[dict[str, Any]] = []
        for row in normalized:
            key = self._asset_key(row)
            idx = positions.get(key) if all(key) else None
            if idx is None:
                positions[key] = len(current)
                current.append(row)
                changed.append(row)
                created += 1
                continue
            existing = dict(current[idx])
            for field, value in row.items():
                if field in {"id", "short_id", "created_at"}:
                    continue
                if value not in (None, "", [], {}):
                    existing[field] = value
            existing["id"] = current[idx].get("id")
            existing["short_id"] = current[idx].get("short_id")
            existing["created_at"] = current[idx].get("created_at")
            current[idx] = self._normalize_row(existing)
            changed.append(current[idx])
            updated += 1

        if self.enabled and self.table is not None:
            try:
                update_ids = [str(row.get("id") or "") for row in changed if row.get("id")]
                self._delete_table_ids(update_ids)
                for start in range(0, len(changed), 256):
                    self.table.add(changed[start:start + 256])
            except Exception as exc:
                self.enabled = False
                self.status = f"fallback_after_lancedb_bulk_upsert_error:{type(exc).__name__}"
                self.table = None
                self._fallback_rows = current
                self._save_fallback_rows()
        else:
            self._fallback_rows = current
            self._save_fallback_rows()
        return {"created": created, "updated": updated, "items": changed}

    def bulk_update_embeddings(self, patches: list[dict[str, Any]]) -> int:
        """Apply embedding patches with a single fallback JSON rewrite."""
        if not patches:
            return 0
        by_id = {str(p.get("id") or ""): p for p in patches if p.get("id")}
        rows = self._load_query_rows(max_rows=20000)
        changed: list[dict[str, Any]] = []
        for row in rows:
            patch = by_id.get(str(row.get("id") or ""))
            if not patch:
                continue
            row["vector"] = patch.get("vector") or row.get("vector")
            row["embedding_preview"] = patch.get("embedding_preview") or row.get("embedding_preview")
            row["embedding_model"] = str(patch.get("embedding_model") or row.get("embedding_model") or "")
            row["embedding_status"] = str(patch.get("embedding_status") or row.get("embedding_status") or "pending")
            if patch.get("meta_json") is not None:
                row["meta_json"] = str(patch.get("meta_json") or "{}")
            changed.append(self._normalize_row(row))
        if not changed:
            return 0
        if self.enabled and self.table is not None:
            try:
                self._delete_table_ids([str(row.get("id") or "") for row in changed])
                for start in range(0, len(changed), 256):
                    self.table.add(changed[start:start + 256])
            except Exception:
                self._fallback_rows = rows
                self._save_fallback_rows()
        else:
            self._fallback_rows = rows
            self._save_fallback_rows()
        return len(changed)

    def _metadata_matched(self, row: dict[str, Any]) -> bool:
        try:
            meta = json.loads(str(row.get("meta_json") or "{}"))
        except Exception:
            meta = {}
        explicit = bool(meta.get("metadata_matched")) if isinstance(meta, dict) else False
        return explicit or any(row.get(k) for k in ["lesion_id", "image_id", "sex", "localization"])

    def _metadata_missing(self, row: dict[str, Any]) -> bool:
        return (
            row.get("data_type") == "image"
            and row.get("source") == "kaggle_ham10000_augmented"
            and not any(row.get(k) for k in ["lesion_id", "sex", "localization"])
        )

    def _load_query_rows(self, max_rows: int = 20000) -> list[dict[str, Any]]:
        max_rows = max(1, min(int(max_rows or 20000), 20000))
        if self.enabled and self.table is not None:
            try:
                return [self._normalize_row(x) for x in self.table.search().limit(max_rows).to_list()]
            except Exception:
                pass
        return [dict(x) for x in self._fallback_rows[:max_rows]]

    def _filtered_rows(
        self,
        patient_id: str | None = None,
        data_type: str | None = None,
        risk_level: str | None = None,
        diagnosis_label: str | None = None,
        source: str | None = None,
        embedding_status: str | None = None,
        jag_decision: str | None = None,
        keyword: str | None = None,
        sex: str | None = None,
        localization: str | None = None,
        age_min: int | None = None,
        age_max: int | None = None,
        include_multimodal_inputs: bool = True,
        max_rows: int = 20000,
    ) -> list[dict[str, Any]]:
        rows = self._load_query_rows(max_rows=max_rows)
        filters = {
            "patient_id": patient_id,
            "data_type": data_type,
            "risk_level": risk_level,
            "diagnosis_label": diagnosis_label,
            "source": source,
            "embedding_status": embedding_status,
            "jag_last_decision": jag_decision,
        }
        for key, value in filters.items():
            if value:
                rows = [x for x in rows if str(x.get(key) or "") == str(value)]
        if sex:
            sex_value = str(sex).strip().lower()
            if sex_value == "unknown":
                rows = [x for x in rows if str(x.get("sex") or "").strip().lower() in {"", "-", "unknown"}]
            else:
                rows = [x for x in rows if str(x.get("sex") or "").strip().lower() == sex_value]
        if localization:
            loc_value = str(localization).strip().lower()
            if loc_value == "unknown":
                rows = [x for x in rows if str(x.get("localization") or "").strip().lower() in {"", "-", "unknown"}]
            else:
                rows = [x for x in rows if str(x.get("localization") or "").strip().lower() == loc_value]
        if age_min is not None or age_max is not None:
            def row_age(row: dict[str, Any]) -> float | None:
                try:
                    value = float(row.get("age"))
                    return value if value > 0 else None
                except (TypeError, ValueError):
                    return None

            if age_min is not None:
                rows = [x for x in rows if (row_age(x) is not None and row_age(x) >= age_min)]
            if age_max is not None:
                rows = [x for x in rows if (row_age(x) is not None and row_age(x) <= age_max)]
        if not include_multimodal_inputs:
            rows = [x for x in rows if x.get("source") != "multimodal_inputs"]
        if keyword:
            kw = keyword.lower()
            rows = [
                x for x in rows
                if kw in (x.get("description") or "").lower()
                or kw in (x.get("title") or "").lower()
                or kw in (x.get("content") or "").lower()
                or kw in (x.get("parsed_text") or "").lower()
                or kw in (x.get("original_filename") or "").lower()
                or kw in (_name_from_meta(x) or "").lower()
                or kw in (x.get("diagnosis_label") or "").lower()
                or kw in (x.get("lesion_id") or "").lower()
                or kw in (x.get("image_id") or "").lower()
                or kw in (x.get("localization") or "").lower()
                or kw in ",".join(x.get("tags") or []).lower()
            ]
        rows.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return rows

    def list_assets(
        self,
        patient_id: str | None = None,
        data_type: str | None = None,
        risk_level: str | None = None,
        diagnosis_label: str | None = None,
        source: str | None = None,
        embedding_status: str | None = None,
        jag_decision: str | None = None,
        keyword: str | None = None,
        sex: str | None = None,
        localization: str | None = None,
        age_min: int | None = None,
        age_max: int | None = None,
        limit: int = 50,
        offset: int = 0,
        include_multimodal_inputs: bool = True,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 50), 500))
        offset = max(0, int(offset or 0))
        has_filter = any([patient_id, data_type, risk_level, diagnosis_label, source, embedding_status, jag_decision, keyword, sex, localization, age_min is not None, age_max is not None, not include_multimodal_inputs])
        rows = self._filtered_rows(
            patient_id=patient_id,
            data_type=data_type,
            risk_level=risk_level,
            diagnosis_label=diagnosis_label,
            source=source,
            embedding_status=embedding_status,
            jag_decision=jag_decision,
            keyword=keyword,
            sex=sex,
            localization=localization,
            age_min=age_min,
            age_max=age_max,
            include_multimodal_inputs=include_multimodal_inputs,
            max_rows=20000 if has_filter else max(offset + limit, 500),
        )
        return rows[offset:offset + limit]

    def count_assets(
        self,
        patient_id: str | None = None,
        data_type: str | None = None,
        risk_level: str | None = None,
        diagnosis_label: str | None = None,
        source: str | None = None,
        embedding_status: str | None = None,
        jag_decision: str | None = None,
        keyword: str | None = None,
        sex: str | None = None,
        localization: str | None = None,
        age_min: int | None = None,
        age_max: int | None = None,
        include_multimodal_inputs: bool = True,
    ) -> int:
        return len(self._filtered_rows(
            patient_id=patient_id,
            data_type=data_type,
            risk_level=risk_level,
            diagnosis_label=diagnosis_label,
            source=source,
            embedding_status=embedding_status,
            jag_decision=jag_decision,
            keyword=keyword,
            sex=sex,
            localization=localization,
            age_min=age_min,
            age_max=age_max,
            include_multimodal_inputs=include_multimodal_inputs,
            max_rows=20000,
        ))

    def stats_assets(
        self,
        patient_id: str | None = None,
        data_type: str | None = None,
        risk_level: str | None = None,
        diagnosis_label: str | None = None,
        source: str | None = None,
        embedding_status: str | None = None,
        jag_decision: str | None = None,
        keyword: str | None = None,
        sex: str | None = None,
        localization: str | None = None,
        age_min: int | None = None,
        age_max: int | None = None,
        include_multimodal_inputs: bool = True,
    ) -> dict[str, Any]:
        rows = self._filtered_rows(
            patient_id=patient_id,
            data_type=data_type,
            risk_level=risk_level,
            diagnosis_label=diagnosis_label,
            source=source,
            embedding_status=embedding_status,
            jag_decision=jag_decision,
            keyword=keyword,
            sex=sex,
            localization=localization,
            age_min=age_min,
            age_max=age_max,
            include_multimodal_inputs=include_multimodal_inputs,
            max_rows=20000,
        )
        labels: dict[str, int] = {}
        sources: dict[str, int] = {}
        for row in rows:
            label = str(row.get("diagnosis_label") or "unknown")
            src = str(row.get("source") or "unknown")
            labels[label] = labels.get(label, 0) + 1
            sources[src] = sources.get(src, 0) + 1
        return {
            "total": len(rows),
            "image": sum(1 for x in rows if x.get("data_type") == "image"),
            "video": sum(1 for x in rows if x.get("data_type") == "video"),
            "audio": sum(1 for x in rows if x.get("data_type") == "audio"),
            "text": sum(1 for x in rows if x.get("data_type") in {"text", "report"}),
            "structured": sum(1 for x in rows if x.get("data_type") == "structured"),
            "embedding_ready": sum(1 for x in rows if str(x.get("embedding_status") or "").endswith("ready")),
            "jag_pass": sum(1 for x in rows if x.get("jag_last_decision") == "pass_threshold"),
            "high_risk": sum(1 for x in rows if x.get("risk_level") in {"二级重要", "一级紧急", "high"}),
            "labels": labels,
            "sources": sources,
            "metadata_matched": sum(1 for x in rows if self._metadata_matched(x)),
            "metadata_missing": sum(1 for x in rows if self._metadata_missing(x)),
        }

    def stats_from_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        labels: dict[str, int] = {}
        sources: dict[str, int] = {}
        for row in rows:
            label = str(row.get("diagnosis_label") or "unknown")
            src = str(row.get("source") or "unknown")
            labels[label] = labels.get(label, 0) + 1
            sources[src] = sources.get(src, 0) + 1
        return {
            "total": len(rows),
            "image": sum(1 for x in rows if x.get("data_type") == "image"),
            "video": sum(1 for x in rows if x.get("data_type") == "video"),
            "audio": sum(1 for x in rows if x.get("data_type") == "audio"),
            "text": sum(1 for x in rows if x.get("data_type") in {"text", "report"}),
            "structured": sum(1 for x in rows if x.get("data_type") == "structured"),
            "embedding_ready": sum(1 for x in rows if str(x.get("embedding_status") or "").endswith("ready") or str(x.get("embedding_status") or "") == "completed"),
            "jag_pass": sum(1 for x in rows if x.get("jag_last_decision") == "pass_threshold"),
            "high_risk": sum(1 for x in rows if x.get("risk_level") in {"二级重要", "一级紧急", "high"}),
            "labels": labels,
            "sources": sources,
            "metadata_matched": sum(1 for x in rows if self._metadata_matched(x)),
            "metadata_missing": sum(1 for x in rows if self._metadata_missing(x)),
        }

    def search_assets(self, query_vector: list[float], patient_id: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        if self.enabled and self.table is not None:
            try:
                query = self.table.search(query_vector).limit(limit)
                if patient_id:
                    safe_patient_id = patient_id.replace("'", "''")
                    query = query.where(f"patient_id = '{safe_patient_id}'")
                return [self._normalize_row(x) for x in query.to_list()]
            except Exception:
                pass
        return self.list_assets(patient_id=patient_id, limit=limit)

    def update_asset_jag_result(self, asset_id: str, score: float, decision: str, run_at: str) -> dict[str, Any]:
        updated = False
        rows = self._load_query_rows(max_rows=20000)
        for row in rows:
            if row.get("id") == asset_id:
                row["jag_last_score"] = float(score)
                row["jag_last_decision"] = decision
                row["jag_last_run_at"] = run_at
                updated = True
        if updated:
            if self.enabled and self.table is not None:
                try:
                    safe_id = asset_id.replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                    self.table.add([row for row in rows if row.get("id") == asset_id])
                except Exception:
                    self._fallback_rows = [x for x in self._fallback_rows if x.get("id") != asset_id]
                    self._fallback_rows.extend([row for row in rows if row.get("id") == asset_id])
                    self._save_fallback_rows()
            else:
                self._fallback_rows = rows
                self._save_fallback_rows()
        return {"updated": updated, "id": asset_id, "score": score, "decision": decision}

    def update_asset_embedding(self, asset_id: str, vector: list[float], embedding_preview: list[float], embedding_model: str, embedding_status: str) -> dict[str, Any]:
        rows = self._load_query_rows(max_rows=20000)
        updated = False
        for row in rows:
            if row.get("id") == asset_id:
                row["vector"] = vector
                row["embedding_preview"] = embedding_preview
                row["embedding_model"] = embedding_model
                row["embedding_status"] = embedding_status
                updated = True
        if updated:
            if self.enabled and self.table is not None:
                try:
                    safe_id = asset_id.replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                    self.table.add([row for row in rows if row.get("id") == asset_id])
                except Exception:
                    self._fallback_rows = rows
                    self._save_fallback_rows()
            else:
                self._fallback_rows = rows
                self._save_fallback_rows()
        return {"updated": updated, "id": asset_id}

    def update_asset_fields(self, asset_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        allowed = {"description", "title", "content", "parsed_text"}
        patch = {k: v for k, v in (fields or {}).items() if k in allowed}
        rows = self._load_query_rows(max_rows=20000)
        updated = False
        item: dict[str, Any] | None = None
        for row in rows:
            if row.get("id") == asset_id:
                row.update(patch)
                item = row
                updated = True
                break
        if updated:
            if self.enabled and self.table is not None:
                try:
                    safe_id = asset_id.replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                    self.table.add([item])
                except Exception:
                    self._fallback_rows = rows
                    self._save_fallback_rows()
            else:
                self._fallback_rows = rows
                self._save_fallback_rows()
        return {"updated": updated, "id": asset_id, "item": item}

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        for row in self._load_query_rows(max_rows=20000):
            if str(row.get("id") or "") == str(asset_id):
                return row
        return None

    def update_asset_media(self, asset_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "video_path", "audio_path", "title_frame_path", "thumbnail_path",
            "audio_wave", "vector", "embedding_preview", "embedding_model",
            "embedding_status", "meta_json", "modality_confidence",
        }
        patch = {k: v for k, v in (fields or {}).items() if k in allowed}
        rows = self._load_query_rows(max_rows=20000)
        updated = False
        item: dict[str, Any] | None = None
        for row in rows:
            if str(row.get("id") or "") == str(asset_id):
                row.update(patch)
                item = self._normalize_row(row)
                row.update(item)
                updated = True
                break
        if updated:
            if self.enabled and self.table is not None:
                try:
                    safe_id = asset_id.replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                    self.table.add([item])
                except Exception:
                    self._fallback_rows = rows
                    self._save_fallback_rows()
            else:
                self._fallback_rows = rows
                self._save_fallback_rows()
        return {"updated": updated, "id": asset_id, "item": item}

    def delete_asset(self, asset_id: str) -> dict[str, str]:
        if self.enabled and self.table is not None:
            try:
                safe_id = asset_id.replace("'", "''")
                self.table.delete(f"id = '{safe_id}'")
            except Exception:
                pass
        self._fallback_rows = [x for x in self._fallback_rows if x.get("id") != asset_id]
        self._save_fallback_rows()
        return {"message": "deleted", "id": asset_id}

    def find_assets_for_delete(
        self,
        patient_id_prefix: str = "",
        patient_ids: list[str] | None = None,
        source: str | None = None,
        diagnosis_label: str | None = None,
        import_job_id: str | None = None,
        limit: int = 20000,
    ) -> list[dict[str, Any]]:
        wanted_ids = {str(x) for x in (patient_ids or []) if str(x).strip()}
        prefix = str(patient_id_prefix or "").strip()
        source = str(source or "").strip()
        diagnosis_label = str(diagnosis_label or "").strip()
        import_job_id = str(import_job_id or "").strip()
        rows = self._load_query_rows(max_rows=limit)

        def matches(row: dict[str, Any]) -> bool:
            pid = str(row.get("patient_id") or "")
            if wanted_ids and pid not in wanted_ids:
                return False
            if prefix and not pid.startswith(prefix):
                return False
            if source and str(row.get("source") or "") != source:
                return False
            if diagnosis_label and str(row.get("diagnosis_label") or "") != diagnosis_label:
                return False
            if import_job_id and str(row.get("import_job_id") or "") != import_job_id:
                return False
            return True

        return [row for row in rows if matches(row)]

    def delete_assets_by_filters(
        self,
        patient_id_prefix: str = "",
        patient_ids: list[str] | None = None,
        source: str | None = None,
        diagnosis_label: str | None = None,
        import_job_id: str | None = None,
        dry_run: bool = True,
        limit: int = 20000,
    ) -> dict[str, Any]:
        rows = self.find_assets_for_delete(
            patient_id_prefix=patient_id_prefix,
            patient_ids=patient_ids,
            source=source,
            diagnosis_label=diagnosis_label,
            import_job_id=import_job_id,
            limit=limit,
        )
        asset_ids = [str(row.get("id")) for row in rows if row.get("id")]
        unique_ids = set(asset_ids)
        sample_items = [
            {
                "id": row.get("id"),
                "short_id": row.get("short_id"),
                "patient_id": row.get("patient_id"),
                "source": row.get("source"),
                "diagnosis_label": row.get("diagnosis_label"),
                "description": row.get("description"),
            }
            for row in rows[:20]
        ]

        if dry_run:
            return {"matched": len(rows), "deleted": 0, "sample_items": sample_items}

        if self.enabled and self.table is not None:
            for asset_id in unique_ids:
                try:
                    safe_id = asset_id.replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                except Exception:
                    pass

        if unique_ids:
            self._fallback_rows = [row for row in self._fallback_rows if str(row.get("id")) not in unique_ids]
            self._save_fallback_rows()

        return {"matched": len(rows), "deleted": len(unique_ids), "sample_items": sample_items}


    def upsert_asset(self, row: dict[str, Any], key_fields: list[str] | None = None) -> dict[str, Any]:
        key_fields = key_fields or ["source", "image_id"]
        incoming = self._normalize_row(dict(row or {}))
        rows = self._load_query_rows(max_rows=20000)

        def norm(value: Any) -> str:
            return str(value or "").strip().lower()

        def matches(existing: dict[str, Any], fields: list[str]) -> bool:
            return bool(fields) and all(norm(incoming.get(field)) and norm(existing.get(field)) == norm(incoming.get(field)) for field in fields)

        match_index: int | None = None
        strategies = [
            key_fields,
            ["source", "image_id"],
            ["image_id"],
            ["lesion_id", "image_id"],
            ["patient_id", "image_id"],
            ["original_filename"],
        ]
        seen_strategies: list[list[str]] = []
        for fields in strategies:
            if fields in seen_strategies:
                continue
            seen_strategies.append(fields)
            for idx, existing in enumerate(rows):
                if matches(existing, fields):
                    match_index = idx
                    break
            if match_index is not None:
                break

        def looks_like_hash_value(value: Any) -> bool:
            v = str(value or "").strip()
            return len(v) >= 8 and any(ch.isdigit() for ch in v) and any(ch.isalpha() for ch in v)

        def better_value(new_value: Any, old_value: Any) -> Any:
            if old_value not in (None, "", [], {}):
                if new_value in (None, "", [], {}):
                    return old_value
                vector_keys = {"vector", "image_vector", "text_vector", "multimodal_vector", "embedding_preview", "meta_json"}
                if key in vector_keys:
                    return new_value
                if key in {"name", "patient_name"} and looks_like_hash_value(old_value) and not looks_like_hash_value(new_value):
                    return new_value
                return old_value
            return new_value

        if match_index is not None:
            existing = dict(rows[match_index])
            merged = dict(existing)
            for key, value in incoming.items():
                if key == "id":
                    continue
                if key in {"image_path", "thumbnail_path", "title_frame_path", "file_path"} and value:
                    if merged.get(key) in (None, "", [], {}):
                        merged[key] = value
                        if key == "image_path" and not str(incoming.get("embedding_status") or "").endswith("ready"):
                            merged["embedding_status"] = incoming.get("embedding_status") or "pending"
                    continue
                if value not in (None, "", [], {}):
                    merged[key] = better_value(value, merged.get(key))
            merged["id"] = existing.get("id")
            merged["short_id"] = existing.get("short_id") or str(existing.get("id") or "")[:8]
            normalized = self._normalize_row(merged)
            rows[match_index] = normalized
            if self.enabled and self.table is not None:
                try:
                    safe_id = str(normalized.get("id") or "").replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                    self.table.add([normalized])
                except Exception:
                    self._fallback_rows = rows
                    self._save_fallback_rows()
            else:
                self._fallback_rows = rows
                self._save_fallback_rows()
            return {"action": "updated", "id": normalized.get("id"), "item": normalized}

        normalized = self._normalize_row(incoming)
        if self.enabled and self.table is not None:
            try:
                self.table.add([normalized])
            except Exception:
                self._fallback_rows.append(normalized)
                self._save_fallback_rows()
        else:
            self._fallback_rows.append(normalized)
            self._save_fallback_rows()
        return {"action": "created", "id": normalized.get("id"), "item": normalized}

    def delete_assets_by_patient_ids(self, patient_ids: list[str]) -> dict[str, Any]:
        return self.delete_assets_by_filters(patient_ids=patient_ids, dry_run=False)

    def find_duplicate_assets(self, strategy: str = "image_id", source: str | None = None) -> list[dict[str, Any]]:
        strategy = strategy if strategy in {"image_id", "patient_id", "lesion_id", "original_filename"} else "image_id"
        rows = self._load_query_rows(max_rows=20000)
        if source:
            rows = [row for row in rows if str(row.get("source") or "") == str(source)]
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            key = str(row.get(strategy) or "").strip().lower()
            if not key:
                continue
            groups.setdefault(key, []).append(row)
        return [
            {"key": key, "items": items}
            for key, items in groups.items()
            if len({str(item.get("id") or "") for item in items}) > 1
        ]

    def _duplicate_quality_score(self, row: dict[str, Any]) -> int:
        score = 0
        for key, weight in {
            "image_path": 12,
            "thumbnail_path": 6,
            "diagnosis_label": 8,
            "age": 4,
            "sex": 4,
            "localization": 4,
            "description": 2,
            "vector": 10,
            "embedding_preview": 4,
            "meta_json": 1,
        }.items():
            value = row.get(key)
            if value not in (None, "", [], {}):
                score += weight
        if str(row.get("embedding_status") or "").endswith("ready"):
            score += 10
        return score

    def merge_duplicate_assets(self, strategy: str = "image_id", source: str | None = None, dry_run: bool = True) -> dict[str, Any]:
        duplicate_groups = self.find_duplicate_assets(strategy=strategy, source=source)
        samples: list[dict[str, Any]] = []
        delete_ids: set[str] = set()
        updates: list[dict[str, Any]] = []
        for group in duplicate_groups:
            items = [dict(x) for x in group["items"]]
            keeper = max(items, key=self._duplicate_quality_score)
            merged = dict(keeper)
            for item in sorted(items, key=self._duplicate_quality_score, reverse=True):
                for key, value in item.items():
                    if key == "id":
                        continue
                    if merged.get(key) in (None, "", [], {}) and value not in (None, "", [], {}):
                        merged[key] = value
            remove = [str(item.get("id")) for item in items if str(item.get("id")) != str(keeper.get("id"))]
            delete_ids.update(remove)
            updates.append(self._normalize_row(merged))
            samples.append({
                "key": group["key"],
                "keep_id": keeper.get("id"),
                "delete_ids": remove[:10],
                "count": len(items),
                "patient_ids": sorted({str(x.get("patient_id") or "") for x in items if x.get("patient_id")})[:8],
            })
        if dry_run:
            return {
                "duplicates_found": len(duplicate_groups),
                "assets_to_delete": len(delete_ids),
                "samples": samples[:20],
            }
        rows = self._load_query_rows(max_rows=20000)
        update_by_id = {str(row.get("id")): row for row in updates}
        rows = [row for row in rows if str(row.get("id")) not in delete_ids]
        rows = [update_by_id.get(str(row.get("id")), row) for row in rows]
        if self.enabled and self.table is not None:
            for asset_id in delete_ids | set(update_by_id):
                try:
                    safe_id = str(asset_id).replace("'", "''")
                    self.table.delete(f"id = '{safe_id}'")
                except Exception:
                    pass
            try:
                self.table.add(list(update_by_id.values()))
            except Exception:
                self._fallback_rows = rows
                self._save_fallback_rows()
        else:
            self._fallback_rows = rows
            self._save_fallback_rows()
        return {
            "duplicates_found": len(duplicate_groups),
            "assets_to_delete": len(delete_ids),
            "deleted_assets": len(delete_ids),
            "samples": samples[:20],
        }


    def seed_from_multimodal(self, items: list[Any]) -> int:
        existing = {x.get("meta_json", "") for x in self.list_assets(limit=500)}
        count = 0
        for item in items:
            meta = json.dumps({"source": "multimodal_inputs", "input_id": item.id}, ensure_ascii=False)
            if meta in existing:
                continue
            self.add_asset(
                patient_id=item.patient_id,
                owner_user_id=item.created_by or "system",
                source_role="system",
                data_type=item.input_type,
                title=item.original_filename or f"{item.input_type} #{item.id}",
                content=(item.parsed_text or item.text_content or "")[:4000],
                parsed_text=item.parsed_text or "",
                file_path=item.stored_path or "",
                original_filename=item.original_filename or "",
                parse_status=item.parse_status,
                risk_level="unknown",
                tags=["multimodal"],
                source="multimodal_inputs",
                meta_json=meta,
            )
            count += 1
        return count


lancedb_service = LanceDBService()
