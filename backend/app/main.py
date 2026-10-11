from __future__ import annotations
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy import delete, or_, select, text
from sqlalchemy.orm import Session

from .ai_service import assess_patient_chat, doctor_analysis as ai_doctor_analysis, rag_answer, rule_assess
from .config import settings
from .db import Base, engine, get_db, SessionLocal
from .models import (
    ActionLog, AppUser, ChatMessage, DoctorNote, KnowledgeChunk, KnowledgeText,
    McpTool, McpToolCall, MultimodalInput, Patient, UserRole, ImportJob, ImportJobError, MedicalReport
)
from .schemas import *
from .seed import create_chunks_for_knowledge, hash_password, seed_demo_data
from .lancedb_service import lancedb_service
from .embedding_service import (
    EMBEDDING_DIM,
    deterministic_vector,
    embed_text,
    embed_image,
    embed_image_text_batch,
    embed_multimodal,
    embedding_runtime_info,
    fuse_vectors,
    make_embedding_preview,
    make_thumbnail,
    make_audio_wave_preview,
    extract_video_frame,
)
from .search_planner_service import _strip_top_k, fallback_plan, search_planner_service
from .anchor_resolver_service import anchor_resolver_service, normalize_metadata
from .multimodal_embedding_router import multimodal_embedding_router
from .multimodal_embedding_service import multimodal_embedding_service
from .embedding_map_service import EmbeddingMapService, is_valid_vector, row_vector_status, row_vector_with_field
from .jag_service import compute_jag_score, dynamic_jag_threshold, final_rank_score, normalize_localization
from .report_service import compile_latex_to_pdf, create_ai_asset_report, create_medical_report, get_medical_report, get_report_options, list_medical_reports, report_file_path, report_to_dict

logger = logging.getLogger("ry.smart_multimodal_search")
SMART_INTERNAL_CANDIDATE_K = 200
STABLE_SEARCH_CACHE: dict[str, list[dict[str, Any]]] = {}
STABLE_SEARCH_CACHE_META: dict[str, dict[str, Any]] = {}
embedding_map_service = EmbeddingMapService(lancedb_service)

app = FastAPI(title="睿医助手 Agent Demo API - Step5 UI + GPT Proxy + Role Console", version="0.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(settings.upload_dir)
IMAGE_DIR = UPLOAD_DIR / "images"
IMPORTED_IMAGE_DIR = UPLOAD_DIR / "imported_images"
VIDEO_DIR = UPLOAD_DIR / "videos"
AUDIO_DIR = UPLOAD_DIR / "audio"
FRAME_DIR = UPLOAD_DIR / "frames"
LEGACY_FRAME_DIR = UPLOAD_DIR / "frams"
CSV_IMPORT_DIR = UPLOAD_DIR / "csv_imports"
ZIP_IMPORT_DIR = UPLOAD_DIR / "zip_imports"
HAM_METADATA_CACHE = CSV_IMPORT_DIR / "ham10000_metadata_latest.json"
ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
ALLOWED_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".ogg"}
MEDIA_UPLOAD_VIDEO_EXT = {".mp4", ".mov", ".avi", ".webm"}
MEDIA_UPLOAD_AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
ZIP_IMPORT_MAX_FILES = 30000
ZIP_IMPORT_MAX_UNCOMPRESSED_BYTES = 12 * 1024 * 1024 * 1024
ZIP_IMPORT_MAX_ARCHIVE_BYTES = 4 * 1024 * 1024 * 1024
DATASET_MAX_ZIP_ENTRIES_SCAN = 200000
DATASET_MAX_IMPORT_MATCHED_IMAGES = 50000
DATASET_MAX_UNMATCHED_IMAGES = 5000
# IMAGE_DIR can be a symlink to a managed legacy image library. Mount it
# separately so StaticFiles validates files against that image root.
app.mount("/uploads/images", StaticFiles(directory=str(IMAGE_DIR), check_dir=False), name="upload-images")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR), check_dir=False), name="uploads")
app.mount("/reports", StaticFiles(directory="reports", check_dir=False), name="reports")

@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)
    migrate_role_columns()
    migrate_import_job_columns()
    embedding_info = embedding_runtime_info(load_model=False)
    logger.warning("[Embedding] enable_real_embedding = %s", embedding_info["enable_real_embedding"])
    logger.warning("[Embedding] image_embedding_model = %s", embedding_info["image_embedding_model"])
    logger.warning("[Embedding] text_embedding_model = %s", embedding_info["text_embedding_model"])
    logger.warning("[Embedding] embedding_dim = %s", embedding_info["embedding_dim"])
    logger.warning("[Embedding] device = %s", embedding_info["device"])
    for d in [UPLOAD_DIR, IMAGE_DIR, IMPORTED_IMAGE_DIR, VIDEO_DIR, AUDIO_DIR, FRAME_DIR, LEGACY_FRAME_DIR, CSV_IMPORT_DIR, ZIP_IMPORT_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    if settings.seed_demo_data:
        db = SessionLocal()
        try:
            seed_demo_data(db)
        finally:
            db.close()


def migrate_role_columns() -> None:
    """Demo migration for existing PostgreSQL databases created before multi-role auth."""
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE app_users ADD COLUMN IF NOT EXISTS active_role VARCHAR(32)"))
        conn.execute(text("ALTER TABLE app_users ADD COLUMN IF NOT EXISTS hospital_id INTEGER"))
        conn.execute(text("UPDATE app_users SET role = 'admin' WHERE role = 'hospital_admin'"))
        conn.execute(text("UPDATE app_users SET active_role = 'admin' WHERE active_role = 'hospital_admin'"))
        conn.execute(text("UPDATE app_users SET active_role = role WHERE active_role IS NULL"))
        conn.execute(text("""
            INSERT INTO user_roles (user_id, role)
            SELECT id, role FROM app_users
            WHERE role IS NOT NULL
            ON CONFLICT ON CONSTRAINT uq_user_roles_user_role DO NOTHING
        """))


def migrate_import_job_columns() -> None:
    """Keep old import_jobs rows compatible with the richer progress model."""
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS total_records INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS processed_records INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS created_patients INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS updated_patients INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS created_assets INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS updated_assets INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS skipped INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS failed INTEGER DEFAULT 0"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMP WITH TIME ZONE"))
        conn.execute(text("ALTER TABLE import_jobs ADD COLUMN IF NOT EXISTS started_at TIMESTAMP WITH TIME ZONE"))
        conn.execute(text("UPDATE import_jobs SET total_records = total_count WHERE COALESCE(total_records, 0) = 0 AND COALESCE(total_count, 0) > 0"))
        conn.execute(text("UPDATE import_jobs SET processed_records = success_count + failed_count + skipped_count WHERE COALESCE(processed_records, 0) = 0"))
        conn.execute(text("UPDATE import_jobs SET created_assets = success_count WHERE COALESCE(created_assets, 0) = 0 AND COALESCE(success_count, 0) > 0"))
        conn.execute(text("UPDATE import_jobs SET skipped = skipped_count WHERE COALESCE(skipped, 0) = 0 AND COALESCE(skipped_count, 0) > 0"))
        conn.execute(text("UPDATE import_jobs SET failed = failed_count WHERE COALESCE(failed, 0) = 0 AND COALESCE(failed_count, 0) > 0"))
        conn.execute(text("UPDATE import_jobs SET heartbeat_at = updated_at WHERE heartbeat_at IS NULL"))
        conn.execute(text("UPDATE import_jobs SET started_at = created_at WHERE started_at IS NULL"))


def make_safe_filename(filename: str) -> str:
    base = os.path.basename((filename or "upload.bin").replace("\\", "/"))
    return re.sub(r"[^\w\-.（）()\u4e00-\u9fff]", "_", base) or "upload.bin"


def infer_patient_id(filename: str) -> str | None:
    normalized = (filename or "").replace("\\", "/")
    parts = [x for x in normalized.split("/") if x]
    if len(parts) >= 2:
        parent = parts[-2]
        if parent.lower() not in {"images", "image", "imgs", "videos", "video", "audio", "audios", "frames"}:
            return parent
    base = os.path.basename(normalized)
    match = re.match(r"^([A-Za-z0-9_-]+)[_\-]{1,2}", base)
    if match:
        return match.group(1)
    return None


def public_upload_path(path: Path) -> str:
    try:
        rel = path.relative_to(UPLOAD_DIR)
    except ValueError:
        rel = path
    return "/uploads/" + str(rel).replace("\\", "/")


def write_demo_svg(path: Path, title: str, palette: tuple[str, str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="640" height="640" viewBox="0 0 640 640">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{palette[0]}"/><stop offset="0.55" stop-color="{palette[1]}"/><stop offset="1" stop-color="{palette[2]}"/></linearGradient></defs>
<rect width="640" height="640" fill="url(#g)"/>
<circle cx="128" cy="126" r="82" fill="rgba(255,255,255,.22)"/>
<circle cx="520" cy="148" r="58" fill="rgba(255,255,255,.18)"/>
<path d="M80 450 C170 330, 250 410, 335 300 S500 270, 580 420 L580 640 L80 640 Z" fill="rgba(255,255,255,.24)"/>
<path d="M120 465 C215 365, 282 430, 382 326 S510 346, 592 492" fill="none" stroke="rgba(255,255,255,.42)" stroke-width="16" stroke-linecap="round"/>
<rect x="70" y="70" width="500" height="500" rx="34" fill="rgba(255,255,255,.10)" stroke="rgba(255,255,255,.34)" stroke-width="3"/>
<text x="88" y="548" fill="white" font-family="Arial, sans-serif" font-size="34" font-weight="800">{safe_title}</text>
</svg>"""
    path.write_text(svg, encoding="utf-8")


def is_unsafe_zip_path(path: str) -> bool:
    normalized = os.path.normpath(path)
    return normalized.startswith("..") or os.path.isabs(normalized) or ".." + os.sep in normalized


def find_file_by_name(root_dir: Path, target_name: str) -> Path | None:
    for root, _, files in os.walk(root_dir):
        for filename in files:
            if filename.lower() == target_name.lower():
                return Path(root) / filename
    return None


def pick(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in [None, "", "nan", "NaN"]:
            return row[key]
    return default


def norm_image_key(value: str) -> str:
    name = str(value or "").strip().replace("\\", "/").split("/")[-1]
    return Path(name).stem.lower()


def normalize_ham_metadata_row(row: dict[str, Any]) -> dict[str, Any]:
    label = str(pick(row, "dx", "diagnosis_label", "label", "class", default="")).strip().lower()
    return {
        "patient_id": str(pick(row, "patient_id", "id", "pid", default="")).strip(),
        "name": str(pick(row, "name", "patient_name", default="")).strip(),
        "lesion_id": str(pick(row, "lesion_id", "lesion", "lesionID", default="")).strip(),
        "image_id": str(pick(row, "image_id", "image", "img_id", "filename", "file_name", "original_filename", default="")).strip(),
        "dx": label,
        "dx_type": str(pick(row, "dx_type", "diagnosis_type", default="")).strip(),
        "age": pick(row, "age", default=""),
        "sex": str(pick(row, "sex", "gender", default="")).strip(),
        "localization": str(pick(row, "localization", "location", "body_site", "site", default="")).strip(),
        "_raw": row,
    }


def save_latest_ham_metadata_rows(rows: list[dict[str, Any]]) -> None:
    CSV_IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    normalized = [normalize_ham_metadata_row(row) for row in rows]
    HAM_METADATA_CACHE.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")


def load_latest_ham_metadata_rows() -> list[dict[str, Any]]:
    if not HAM_METADATA_CACHE.exists():
        return []
    try:
        data = json.loads(HAM_METADATA_CACHE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
    except Exception:
        return []
    return []


def find_ham_metadata_csv(root_dir: Path) -> Path | None:
    preferred = find_file_by_name(root_dir, "HAM10000_metadata.csv") or find_file_by_name(root_dir, "metadata.csv")
    if preferred:
        return preferred
    required = {"lesion_id", "image_id", "dx", "age", "sex", "localization"}
    for root, _, files in os.walk(root_dir):
        for filename in files:
            if not filename.lower().endswith(".csv"):
                continue
            path = Path(root) / filename
            try:
                rows = decode_csv_bytes(path.read_bytes())
                if rows and required.issubset(set(rows[0].keys())):
                    return path
            except Exception:
                continue
    return None


def is_ignored_import_file(path: Path | str) -> bool:
    parts = Path(str(path).replace("\\", "/")).parts
    return any(part.startswith("._") or part in {".DS_Store", "__MACOSX"} for part in parts)


def decode_csv_bytes(content: bytes) -> list[dict[str, str]]:
    for encoding in ["utf-8-sig", "utf-8", "gb18030"]:
        try:
            text = content.decode(encoding)
            return list(csv.DictReader(text.splitlines()))
        except UnicodeDecodeError:
            continue
    raise HTTPException(status_code=400, detail="CSV 编码无法识别，请使用 UTF-8 或 GB18030")


def asset_stats(items: list[dict[str, Any]]) -> dict[str, int]:
    labels: dict[str, int] = {}
    sources: dict[str, int] = {}
    metadata_matched = 0
    metadata_missing = 0
    for x in items:
        label = str(x.get("diagnosis_label") or "unknown")
        source = str(x.get("source") or "unknown")
        labels[label] = labels.get(label, 0) + 1
        sources[source] = sources.get(source, 0) + 1
        meta = {}
        try:
            meta = json.loads(str(x.get("meta_json") or "{}"))
        except Exception:
            meta = {}
        matched = bool(meta.get("metadata_matched")) if isinstance(meta, dict) else False
        matched = matched or any(x.get(k) for k in ["lesion_id", "image_id", "sex", "localization"])
        if matched:
            metadata_matched += 1
        if (
            x.get("data_type") == "image"
            and x.get("source") == "kaggle_ham10000_augmented"
            and not any(x.get(k) for k in ["lesion_id", "sex", "localization"])
        ):
            metadata_missing += 1
    return {
        "total": len(items),
        "image": sum(1 for x in items if x.get("data_type") == "image"),
        "video": sum(1 for x in items if x.get("data_type") == "video"),
        "audio": sum(1 for x in items if x.get("data_type") == "audio"),
        "text": sum(1 for x in items if x.get("data_type") in {"text", "report"}),
        "structured": sum(1 for x in items if x.get("data_type") == "structured"),
        "embedding_ready": sum(1 for x in items if str(x.get("embedding_status") or "").endswith("ready")),
        "jag_pass": sum(1 for x in items if x.get("jag_last_decision") == "pass_threshold"),
        "high_risk": sum(1 for x in items if x.get("risk_level") in {"二级重要", "一级紧急", "high"}),
        "labels": labels,
        "sources": sources,
        "metadata_matched": metadata_matched,
        "metadata_missing": metadata_missing,
    }


def risk_for_patient_csv(value: str | None) -> str:
    mapping = {"low": "稳定", "medium": "三级关注", "high": "二级重要", "unknown": "稳定"}
    return mapping.get((value or "").strip().lower(), value or "稳定")


HAM_DIAGNOSIS_CN = {
    "nv": "黑色素细胞痣",
    "mel": "黑色素瘤",
    "bcc": "基底细胞癌",
    "akiec": "光化性角化/原位癌",
    "bkl": "良性角化样病变",
    "df": "皮肤纤维瘤",
    "vasc": "血管性病变",
}


def ham10000_risk_map(label: str | None) -> tuple[str, int]:
    mapping = {
        "mel": ("二级重要", 75),
        "bcc": ("二级重要", 68),
        "akiec": ("二级重要", 72),
        "bkl": ("三级关注", 42),
        "df": ("三级关注", 35),
        "vasc": ("三级关注", 38),
        "nv": ("稳定", 15),
    }
    return mapping.get((label or "").lower(), ("unknown", 0))


def diagnosis_cn(label: str | None) -> str:
    return HAM_DIAGNOSIS_CN.get((label or "").lower(), "未知标签")


def ham_age_value(value: Any) -> int:
    try:
        if value in [None, "", "nan", "NaN"]:
            return 0
        return int(float(value))
    except Exception:
        return 0


def modality_confidence_for(data_type: str | None) -> float:
    return {"image": 0.9, "video": 0.85, "audio": 0.75, "report": 0.7, "text": 0.7, "structured": 0.7}.get((data_type or "").lower(), 0.5)


def create_import_job(db: Session, job_type: str, created_by: str | None, payload: dict[str, Any] | None = None) -> ImportJob:
    job = ImportJob(id=str(uuid.uuid4()), job_type=job_type, status="running", created_by=created_by, payload=payload or {}, message="")
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def update_import_job(
    db: Session,
    job_id: str,
    status: str | None = None,
    total_count: int | None = None,
    success_count: int | None = None,
    failed_count: int | None = None,
    skipped_count: int | None = None,
    message: str | None = None,
    finished: bool = False,
) -> None:
    job = db.get(ImportJob, job_id)
    if not job:
        return
    if status is not None:
        job.status = status
    if total_count is not None:
        job.total_count = total_count
    if success_count is not None:
        job.success_count = success_count
    if failed_count is not None:
        job.failed_count = failed_count
    if skipped_count is not None:
        job.skipped_count = skipped_count
    if message is not None:
        job.message = message
    now = datetime.now(timezone.utc)
    job.updated_at = now
    if hasattr(job, "heartbeat_at"):
        job.heartbeat_at = now
    if hasattr(job, "started_at") and status in {"parsing", "matching", "importing", "embedding", "running"} and not job.started_at:
        job.started_at = now
    if hasattr(job, "total_records") and total_count is not None:
        job.total_records = total_count
    if hasattr(job, "failed") and failed_count is not None:
        job.failed = failed_count
    if hasattr(job, "skipped") and skipped_count is not None:
        job.skipped = skipped_count
    if finished:
        job.finished_at = now
    db.commit()


def add_import_error(db: Session, job_id: str, filename: str | None, error: str, row_index: int | None = None, payload: dict[str, Any] | None = None) -> None:
    db.add(ImportJobError(job_id=job_id, filename=filename, error=error, row_index=row_index, payload=payload or {}))
    db.commit()


def import_job_to_dict(db: Session, job: ImportJob) -> dict[str, Any]:
    error_count = db.execute(select(ImportJobError.id).where(ImportJobError.job_id == job.id)).all()
    payload = dict(job.payload or {})
    total_records = int(payload.get("total_records") or payload.get("total") or getattr(job, "total_records", 0) or job.total_count or 0)
    processed_records = int(payload.get("processed_records") or payload.get("processed") or getattr(job, "processed_records", 0) or (job.success_count + job.failed_count + job.skipped_count))
    created_patients = int(payload.get("created_patients") or getattr(job, "created_patients", 0) or 0)
    updated_patients = int(payload.get("updated_patients") or getattr(job, "updated_patients", 0) or 0)
    created_assets = int(payload.get("created_assets") or payload.get("created") or getattr(job, "created_assets", 0) or job.success_count or 0)
    updated_assets = int(payload.get("updated_assets") or payload.get("updated") or getattr(job, "updated_assets", 0) or 0)
    skipped = int(payload.get("skipped") or getattr(job, "skipped", 0) or job.skipped_count or 0)
    failed = int(payload.get("failed") or getattr(job, "failed", 0) or job.failed_count or 0)
    progress = payload.get("progress_percent")
    if progress is None:
        progress = round((processed_records / total_records) * 100, 1) if total_records else 0
    return {
        "id": job.id,
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "total_count": job.total_count,
        "success_count": job.success_count,
        "failed_count": job.failed_count,
        "skipped_count": job.skipped_count,
        "total_records": total_records,
        "processed_records": processed_records,
        "created_patients": created_patients,
        "updated_patients": updated_patients,
        "created_assets": created_assets,
        "updated_assets": updated_assets,
        "skipped": skipped,
        "failed": failed,
        "total": total_records,
        "processed": processed_records,
        "created": created_assets,
        "updated": updated_assets,
        "progress_percent": progress,
        "heartbeat_at": payload.get("heartbeat_at") or getattr(job, "heartbeat_at", None) or job.updated_at,
        "started_at": payload.get("started_at") or getattr(job, "started_at", None) or job.created_at,
        "message": job.message,
        "created_by": job.created_by,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "finished_at": job.finished_at,
        "payload": payload,
        "error_count": len(error_count),
    }


def local_upload_path(public_path: str) -> Path:
    path = (public_path or "").replace("\\", "/")
    if path.startswith("/uploads/"):
        return UPLOAD_DIR / path[len("/uploads/"):]
    return Path(path)


def metadata_by_image_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = normalize_ham_metadata_row(raw) if "_raw" not in raw else raw
        image_id = str(row.get("image_id") or "").strip()
        if not image_id:
            continue
        key = norm_image_key(image_id)
        result[key] = row
        result[f"{key}.jpg"] = row
        result[f"{key}.jpeg"] = row
        result[f"{key}.png"] = row
    return result


def looks_like_ham_metadata_csv(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    fields = {str(k or "").strip().lower() for k in rows[0].keys()}
    required = {"lesion_id", "image_id", "dx", "age", "sex", "localization"}
    return required.issubset(fields)


def infer_ham_label(path: Path, metadata: dict[str, Any] | None = None) -> str:
    dx = str((metadata or {}).get("dx") or "").strip().lower()
    if dx:
        return dx if dx in HAM_DIAGNOSIS_CN else "unknown"
    for part in reversed(path.parts):
        p = part.lower()
        if p in HAM_DIAGNOSIS_CN:
            return p
    return "unknown"


def compact_item(item: dict[str, Any]) -> dict[str, Any]:
    keys = ["id", "short_id", "patient_id", "name", "date", "description", "data_type", "image_path", "thumbnail_path", "title_frame_path", "diagnosis_label", "lesion_id", "image_id", "age", "sex", "localization", "risk_level", "risk_score", "embedding_status", "embedding_model", "source"]
    return {k: item.get(k) for k in keys}


def public_asset(item: dict[str, Any]) -> dict[str, Any]:
    data = dict(item)
    vector = data.get("vector") or []
    data["embedding_count"] = len(vector) if isinstance(vector, list) else len(data.get("embedding_preview") or [])
    data["vector_status"] = row_vector_status(data)
    for vector_key in ("vector", "embedding", "embedding_preview", "image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"):
        data.pop(vector_key, None)
    for media_key in ("video_path", "video_url", "audio_path", "audio_url", "audio_wave", "audio_preview", "video_thumbnail_url", "video_cover_url"):
        data.pop(media_key, None)
    try:
        meta = json.loads(str(data.get("meta_json") or "{}"))
        if isinstance(meta, dict):
            data["name"] = data.get("name") or metadata_name_from_meta(meta, str(data.get("patient_id") or ""))
            if "modal_vectors" in meta:
                meta = dict(meta)
                meta["modal_vectors"] = {k: f"{len(v)} dims" for k, v in meta.get("modal_vectors", {}).items() if isinstance(v, list)}
                data["meta_json"] = json.dumps(meta, ensure_ascii=False)
    except Exception:
        pass
    return data


def find_media_files(root_dir: Path) -> list[Path]:
    result: list[Path] = []
    for root, _, files in os.walk(root_dir):
        for filename in files:
            path = Path(root) / filename
            if is_ignored_import_file(path):
                continue
            if path.suffix.lower() in (ALLOWED_IMAGE_EXT | ALLOWED_VIDEO_EXT | ALLOWED_AUDIO_EXT):
                result.append(path)
    return result


def create_ham_patient(db: Session, patient_id: str, idx: int, label: str, metadata: dict[str, Any], risk_level: str, create_patients: bool) -> None:
    if not create_patients or db.get(Patient, patient_id):
        return
    age = ham_age_value(metadata.get("age"))
    db.add(Patient(
        id=patient_id,
        name=str(metadata.get("name") or f"HAM10000模拟患者{idx}"),
        age=age,
        department="皮肤科",
        diagnosis=diagnosis_cn(label),
        stage="皮肤镜图像筛查",
        risk_level=risk_level,
        symptoms=[],
        medications=[],
    ))
    db.commit()


def build_ham_image_asset_row(
    db: Session,
    path: Path,
    idx: int,
    job_id: str,
    operator_id: str,
    metadata: dict[str, Any] | None = None,
    default_source: str = "kaggle_ham10000_augmented",
    create_patients: bool = True,
    generate_thumbnails: bool = True,
    embedding_mode: str = "fast",
) -> dict[str, Any]:
    metadata = metadata if metadata and "_raw" in metadata else (normalize_ham_metadata_row(metadata) if metadata else {})
    metadata_matched = bool(metadata)
    label = infer_ham_label(path, metadata)
    risk_level, risk_score = ham10000_risk_map(label)
    image_id = str(metadata.get("image_id") or path.stem)
    metadata_patient_id = str(metadata.get("patient_id") or "").strip()
    if metadata_patient_id:
        patient_id = metadata_patient_id
    elif metadata.get("image_id"):
        patient_id = f"ham_{label}_{image_id}"
    else:
        patient_id = f"ham_{label}_{idx:06d}"
    patient_id = re.sub(r"[^A-Za-z0-9_-]", "_", patient_id)[:32]
    create_ham_patient(db, patient_id, idx, label, metadata, risk_level, create_patients)
    target_dir = IMAGE_DIR / patient_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / make_safe_filename(path.name)
    if path.resolve() != target_path.resolve():
        shutil.copy2(path, target_path)
    public_path = public_upload_path(target_path)
    thumb = make_thumbnail(target_path, FRAME_DIR / patient_id) if generate_thumbnails else public_path
    cn = diagnosis_cn(label)
    lesion_id = str(metadata.get("lesion_id") or "")
    dx_type = str(metadata.get("dx_type") or "")
    sex = str(metadata.get("sex") or "")
    localization = str(metadata.get("localization") or "")
    age = ham_age_value(metadata.get("age"))
    description = (
        f"皮肤镜图像；HAM10000标签：{label}；诊断：{cn}；"
        f"部位：{localization or '未知'}；年龄：{metadata.get('age', '') or '未知'}；"
        f"性别：{sex or '未知'}；来源：{default_source}。"
        "该标签来源于公开数据集，仅用于系统演示和科研数据管理，不作为真实诊断。"
    )
    if embedding_mode == "real":
        image_vector, image_model = embed_image(str(target_path))
        text_vector, text_model = embed_text(description)
        vector = fuse_vectors([image_vector, text_vector])
        model = f"{image_model}+{text_model}"
        modal_vectors = {"image_vector": image_vector, "text_vector": text_vector, "multimodal_vector": vector}
    else:
        vector = deterministic_vector(json.dumps({
            "path": str(target_path),
            "image_id": image_id,
            "label": label,
            "metadata": metadata,
        }, ensure_ascii=False))
        model = "deterministic-fallback"
        modal_vectors = {}
    asset_id = str(uuid.uuid4())
    return {
        "id": asset_id,
        "short_id": asset_id[:8],
        "patient_id": patient_id,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "description": description,
        "data_type": "image",
        "image_path": public_path,
        "thumbnail_path": thumb,
        "title_frame_path": thumb or public_path,
        "original_filename": path.name,
        "diagnosis_label": label,
        "lesion_id": lesion_id,
        "image_id": image_id,
        "dx_type": dx_type,
        "age": age,
        "sex": sex,
        "localization": localization,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "tags": ["ham10000", label, "skin", "dermoscopy"],
        "source": default_source,
        "meta_json": json.dumps({
            "metadata": metadata,
            "raw_metadata": metadata.get("_raw", {}) if isinstance(metadata, dict) else {},
            "metadata_matched": metadata_matched,
            "job_id": job_id,
            "label": label,
            "source": default_source,
            "operator": operator_id,
            "modal_vectors": modal_vectors,
        }, ensure_ascii=False),
        "vector": vector,
        "embedding_preview": make_embedding_preview(vector),
        "embedding_model": model,
        "embedding_status": "ready" if model != "deterministic-fallback" else "fallback_ready",
        "import_job_id": job_id,
        "modality_confidence": modality_confidence_for("image"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def add_ham_image_asset(
    db: Session,
    path: Path,
    idx: int,
    job_id: str,
    operator_id: str,
    metadata: dict[str, Any] | None = None,
    default_source: str = "kaggle_ham10000_augmented",
    create_patients: bool = True,
    generate_thumbnails: bool = True,
    embedding_mode: str = "fast",
) -> dict[str, Any]:
    row = build_ham_image_asset_row(
        db,
        path,
        idx,
        job_id,
        operator_id,
        metadata,
        default_source,
        create_patients,
        generate_thumbnails,
        embedding_mode,
    )
    lancedb_service.bulk_add_assets([row], batch_size=1)
    return row


def import_ham10000_metadata_rows(db: Session, rows: list[dict[str, Any]], job_id: str, operator_id: str) -> dict[str, Any]:
    result: dict[str, Any] = {"job_id": job_id, "import_type": "ham10000_metadata", "total_count": len(rows), "success_count": 0, "failed_count": 0, "skipped_count": 0, "label_distribution": {}, "errors": [], "sample_items": []}
    for idx, raw_row in enumerate(rows, start=1):
        try:
            row = normalize_ham_metadata_row(raw_row)
            label = infer_ham_label(Path(str(row.get("image_id") or f"row_{idx}")), row)
            risk_level, risk_score = ham10000_risk_map(label)
            patient_id = str(row.get("patient_id") or f"ham_{label}_{str(row.get('image_id') or idx)}")
            patient_id = re.sub(r"[^A-Za-z0-9_-]", "_", patient_id)[:32]
            create_ham_patient(db, patient_id, idx, label, row, risk_level, True)
            text = json.dumps(row, ensure_ascii=False)
            vector, model = embed_text(text)
            item = lancedb_service.add_asset(
                patient_id=patient_id,
                data_type="structured",
                description=f"HAM10000 metadata；标签：{label}；诊断：{diagnosis_cn(label)}。该标签来源于公开数据集，仅用于系统演示和科研数据管理，不作为真实诊断。",
                content=text,
                diagnosis_label=label,
                lesion_id=str(row.get("lesion_id") or ""),
                image_id=str(row.get("image_id") or ""),
                dx_type=str(row.get("dx_type") or ""),
                age=ham_age_value(row.get("age")),
                sex=str(row.get("sex") or ""),
                localization=str(row.get("localization") or ""),
                risk_level=risk_level,
                risk_score=risk_score,
                tags=["ham10000", label, "metadata"],
                source="kaggle_ham10000_augmented",
                meta_json=json.dumps({"metadata": row, "raw_metadata": row.get("_raw", {}), "metadata_matched": True, "job_id": job_id, "operator": operator_id}, ensure_ascii=False),
                vector=vector,
                embedding_preview=make_embedding_preview(vector),
                embedding_model=model,
                embedding_status="ready" if model != "deterministic-fallback" else "fallback_ready",
                import_job_id=job_id,
                modality_confidence=modality_confidence_for("structured"),
            )
            result["success_count"] += 1
            result["label_distribution"][label] = result["label_distribution"].get(label, 0) + 1
            if len(result["sample_items"]) < 20:
                result["sample_items"].append(compact_item(item))
        except Exception as e:
            result["failed_count"] += 1
            if len(result["errors"]) < 50:
                result["errors"].append({"row": idx + 1, "error": str(e)})
            add_import_error(db, job_id, None, str(e), row_index=idx + 1, payload=raw_row)
    return result


def import_ham10000_from_dir(
    db: Session,
    root_dir: Path,
    job_id: str,
    operator_id: str,
    default_source: str,
    create_patients: bool,
    max_items: int,
    batch_size: int,
    generate_thumbnails: bool = True,
    embedding_mode: str = "fast",
) -> dict[str, Any]:
    metadata_path = find_ham_metadata_csv(root_dir)
    if metadata_path:
        metadata_rows = decode_csv_bytes(metadata_path.read_bytes())
        save_latest_ham_metadata_rows(metadata_rows)
    else:
        metadata_rows = load_latest_ham_metadata_rows()
    meta_map = metadata_by_image_id(metadata_rows)
    files = [x for x in find_media_files(root_dir) if x.suffix.lower() in ALLOWED_IMAGE_EXT]
    if max_items and max_items > 0:
        files = files[:max_items]
    result: dict[str, Any] = {
        "job_id": job_id,
        "import_type": "ham10000",
        "total_count": len(files),
        "success_count": 0,
        "failed_count": 0,
        "skipped_count": 0,
        "metadata_count": len(metadata_rows),
        "metadata_missing": 0,
        "label_distribution": {},
        "errors": [],
        "sample_items": [],
    }
    batch: list[dict[str, Any]] = []
    for idx, path in enumerate(files, start=1):
        try:
            key = norm_image_key(path.name)
            metadata = meta_map.get(key) or meta_map.get(f"{key}{path.suffix.lower()}") or {}
            if not metadata:
                result["metadata_missing"] += 1
            item = build_ham_image_asset_row(
                db,
                path,
                idx,
                job_id,
                operator_id,
                metadata,
                default_source,
                create_patients,
                generate_thumbnails,
                embedding_mode,
            )
            batch.append(item)
            label = item.get("diagnosis_label") or "unknown"
            result["success_count"] += 1
            result["label_distribution"][label] = result["label_distribution"].get(label, 0) + 1
            if len(result["sample_items"]) < 20:
                result["sample_items"].append(compact_item(item))
            if len(batch) >= batch_size:
                lancedb_service.bulk_add_assets(batch, batch_size=batch_size)
                batch.clear()
        except Exception as e:
            result["failed_count"] += 1
            err = {"file": str(path.relative_to(root_dir)), "error": str(e)}
            if len(result["errors"]) < 50:
                result["errors"].append(err)
            add_import_error(db, job_id, str(path), str(e), payload={"relative_path": str(path.relative_to(root_dir))})
        if idx % 100 == 0:
            update_import_job(db, job_id, total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], skipped_count=result["skipped_count"], message=f"处理中 {idx}/{len(files)}")
    if batch:
        lancedb_service.bulk_add_assets(batch, batch_size=batch_size)
        batch.clear()
    return result


class CsvStageTimer:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.timings: dict[str, float] = {}

    def mark(self, stage: str, started_at: float) -> None:
        elapsed = round(time.perf_counter() - started_at, 4)
        self.timings[stage] = elapsed
        logger.warning("[CSV Import:%s] %s %.4fs", self.job_id, stage, elapsed)


def update_import_job_payload(db: Session, job_id: str, patch: dict[str, Any]) -> None:
    job = db.get(ImportJob, job_id)
    if not job:
        return
    payload = dict(job.payload or {})
    payload.update(patch)
    job.payload = payload
    job.updated_at = datetime.now(timezone.utc)
    db.commit()


def add_import_errors_batch(db: Session, job_id: str, errors: list[dict[str, Any]]) -> None:
    if not errors:
        return
    db.add_all([
        ImportJobError(
            job_id=job_id,
            filename=err.get("filename"),
            row_index=err.get("row_index"),
            error=str(err.get("reason") or err.get("error") or "unknown error"),
            payload=err.get("payload") or {},
        )
        for err in errors
    ])
    db.commit()


def scan_image_dir_once(val_dir: str | None) -> dict[str, str]:
    root = Path(str(val_dir or "").strip()).expanduser()
    if not str(val_dir or "").strip() or not root.exists() or not root.is_dir():
        return {}
    image_map: dict[str, str] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_EXT:
            key = norm_image_key(path.stem)
            image_map.setdefault(key, str(path))
            image_map.setdefault(norm_image_key(path.name), str(path))
    return image_map


def csv_first_value(row: dict[str, Any], keys: list[str], default: str = "") -> str:
    if not isinstance(row, dict):
        return default
    normalized = {str(k).strip().lower().replace(" ", "_"): v for k, v in row.items()}
    compact = {str(k).strip().lower().replace(" ", "").replace("_", ""): v for k, v in row.items()}
    for key in keys:
        variants = [key, key.lower(), key.replace("_", " "), key.replace("_", "")]
        for variant in variants:
            value = row.get(variant)
            if value not in (None, ""):
                return str(value).strip()
        norm_key = key.strip().lower().replace(" ", "_")
        value = normalized.get(norm_key)
        if value not in (None, ""):
            return str(value).strip()
        compact_key = key.strip().lower().replace(" ", "").replace("_", "")
        value = compact.get(compact_key)
        if value not in (None, ""):
            return str(value).strip()
    return default


def metadata_name_from_meta(meta_json: Any, patient_id: str = "") -> str:
    try:
        meta = json.loads(str(meta_json or "{}")) if not isinstance(meta_json, dict) else meta_json
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        return ""
    row_meta = meta.get("row") if isinstance(meta.get("row"), dict) else {}
    metadata = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
    raw = meta.get("raw") if isinstance(meta.get("raw"), dict) else {}
    patient = str(patient_id or "").strip()
    for source in (row_meta, metadata, raw, meta):
        value = csv_first_value(source, ["name", "patient_name", "姓名", "patientName"], "") if isinstance(source, dict) else ""
        if value and value.strip() and value.strip() not in {"-", "unknown"}:
            return generate_friendly_name(patient) if looks_like_hash(value.strip()) else value.strip()
    return ""


def csv_public_or_raw_path(path_value: str) -> str:
    value = str(path_value or "").strip()
    if not value:
        return ""
    path = Path(value)
    if path.exists():
        try:
            return public_upload_path(path)
        except Exception:
            return str(path)
    return value


def build_csv_metadata_row(row: dict[str, Any], row_index: int, job_id: str, image_map: dict[str, str], operator_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        image_id = csv_first_value(row, ["image_id", "isic_id", "image", "filename", "file_name"])
        lesion_id = csv_first_value(row, ["lesion_id", "lesion"])
        patient_id = csv_first_value(row, ["patient_id", "patient", "patientId"]) or (f"csv_{lesion_id}" if lesion_id else "")
        if not patient_id:
            patient_id = f"csv_{norm_image_key(image_id) or row_index}"
        dx = csv_first_value(row, ["dx", "diagnosis_label", "diagnosis"])
        diagnosis_label = csv_first_value(row, ["diagnosis_label"], dx)
        age = ham_age_value(row.get("age"))
        sex = csv_first_value(row, ["sex"])
        localization = csv_first_value(row, ["localization", "anatom_site_general", "site"])
        name = csv_first_value(row, ["name", "patient_name", "姓名", "patientName"], "")
        source = csv_first_value(row, ["source"], "csv_import")
        explicit_path = csv_first_value(row, ["image_path", "file_path", "path"])
        lookup_key = norm_image_key(image_id)
        image_path = csv_public_or_raw_path(explicit_path or image_map.get(lookup_key, ""))
        original_filename = Path(image_path).name if image_path else csv_first_value(row, ["original_filename", "filename", "file_name"], image_id)
        description = csv_first_value(
            row,
            ["description", "title", "content"],
            " ".join(x for x in [diagnosis_label or dx, localization, image_id] if x),
        )
        data_type = csv_first_value(row, ["data_type", "modality"], "image" if image_path or image_id else "structured")
        risk_level = csv_first_value(row, ["risk_level"], "unknown")
        risk_score = int(float(row.get("risk_score") or 0))
        tags = [x.strip() for x in str(row.get("tags") or "").split(",") if x.strip()]
        item = {
            "id": str(uuid.uuid4()),
            "short_id": "",
            "patient_id": patient_id,
            "name": name,
            "date": str(row.get("date") or datetime.now(timezone.utc).date().isoformat()),
            "description": description,
            "data_type": data_type,
            "title": description or original_filename or image_id,
            "content": "",
            "file_path": image_path,
            "image_path": image_path,
            "thumbnail_path": image_path,
            "title_frame_path": image_path,
            "original_filename": original_filename,
            "parse_status": "parsed",
            "risk_level": risk_level,
            "risk_score": risk_score,
            "diagnosis_label": diagnosis_label or dx,
            "lesion_id": lesion_id,
            "image_id": image_id,
            "dx_type": csv_first_value(row, ["dx_type"]),
            "age": age,
            "sex": sex,
            "localization": localization,
            "tags": tags or ["csv_import"],
            "source": source,
            "embedding_status": "pending",
            "embedding_model": "",
            "embedding_preview": [],
            "import_job_id": job_id,
            "modality_confidence": modality_confidence_for(data_type),
            "meta_json": json.dumps({"job_id": job_id, "row_index": row_index, "name": name, "row": row, "operator": operator_id}, ensure_ascii=False),
            "vector": [0.0] * EMBEDDING_DIM,
        }
        item["short_id"] = str(item["id"])[:8]
        return item, None
    except Exception as exc:
        return None, {"row_index": row_index, "image_id": row.get("image_id") or row.get("image"), "reason": str(exc), "payload": row}


def write_csv_postgres_metadata(db: Session, rows: list[dict[str, Any]], batch_size: int = 200) -> dict[str, int]:
    patient_written = 0
    asset_written = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        patient_ids = sorted({str(row.get("patient_id") or "") for row in batch if row.get("patient_id")})
        existing = set(db.execute(select(Patient.id).where(Patient.id.in_(patient_ids))).scalars().all()) if patient_ids else set()
        for row in batch:
            patient_id = str(row.get("patient_id") or "")
            if patient_id and patient_id not in existing:
                db.add(Patient(
                    id=patient_id,
                    name=str(row.get("name") or patient_id),
                    age=int(row.get("age") or 0),
                    department="CSV导入",
                    diagnosis=str(row.get("diagnosis_label") or "待补充诊断"),
                    stage="CSV导入待确认",
                    risk_level=str(row.get("risk_level") or "unknown"),
                    symptoms=[],
                    medications=[],
                ))
                existing.add(patient_id)
                patient_written += 1
            db.add(MultimodalInput(
                patient_id=patient_id,
                input_type=str(row.get("data_type") or "image"),
                original_filename=str(row.get("original_filename") or ""),
                stored_path=str(row.get("image_path") or row.get("file_path") or ""),
                mime_type="image/*" if row.get("image_path") else None,
                text_content=str(row.get("description") or ""),
                parsed_text=str(row.get("description") or ""),
                parse_status="metadata_only",
                meta={
                    "source": row.get("source"),
                    "job_id": row.get("import_job_id"),
                    "lesion_id": row.get("lesion_id"),
                    "image_id": row.get("image_id"),
                    "dx": row.get("diagnosis_label"),
                    "embedding_status": "pending",
                },
            ))
            asset_written += 1
        db.commit()
    return {"patients_written": patient_written, "assets_written": asset_written}


def import_multimodal_csv_metadata_rows(
    rows: list[dict[str, Any]],
    job_id: str,
    operator_id: str,
    val_dir: str | None,
    db: Session,
    batch_size: int = 200,
) -> dict[str, Any]:
    timer = CsvStageTimer(job_id)
    required_any = {"patient_id", "lesion_id", "image_id", "dx", "diagnosis_label", "age", "sex", "localization", "image_path"}
    stage_started = time.perf_counter()
    if rows and not (set(rows[0]) & required_any):
        raise ValueError("CSV 缺少可识别字段：至少需要 patient_id / image_id / dx / diagnosis_label / image_path 等字段之一")
    timer.mark("validate_columns", stage_started)

    stage_started = time.perf_counter()
    image_map = scan_image_dir_once(val_dir)
    timer.mark("scan_image_dir", stage_started)

    stage_started = time.perf_counter()
    items: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=2):
        item, error = build_csv_metadata_row(row, idx, job_id, image_map, operator_id)
        if item:
            items.append(item)
        elif error:
            failed_rows.append(error)
    timer.mark("match_image_paths", stage_started)

    stage_started = time.perf_counter()
    pg_stats = write_csv_postgres_metadata(db, items, batch_size=batch_size)
    timer.mark("write_postgres", stage_started)

    schema_status = lancedb_service.vector_schema_status()
    if not schema_status.get("ok"):
        raise RuntimeError(str(schema_status.get("message") or "LanceDB vector schema mismatch"))

    stage_started = time.perf_counter()
    written = lancedb_service.bulk_add_assets(items, batch_size=batch_size) if items else 0
    timer.mark("write_lancedb_metadata", stage_started)

    add_import_errors_batch(db, job_id, failed_rows[:500])
    result = {
        "success": True,
        "job_id": job_id,
        "import_type": "multimodal_csv_metadata",
        "total_count": len(rows),
        "imported": len(items),
        "success_count": len(items),
        "failed_count": len(failed_rows),
        "embedding_status": "pending",
        "lancedb_metadata_written": written,
        "postgres": pg_stats,
        "failed_rows": failed_rows[:50],
        "stage_timings": timer.timings,
        "image_map_size": len(image_map),
    }
    update_import_job_payload(db, job_id, {"stage_timings": timer.timings, "embedding_status": "pending", "image_map_size": len(image_map)})
    return result



def normalize_image_id(value: str) -> str:
    raw = os.path.basename(str(value or "").replace("\\", "/")).strip()
    if "." in raw:
        raw = os.path.splitext(raw)[0]
    return raw.strip().lower()


def normalize_patient_id(value: str) -> str:
    return str(value or "").strip().lower()


def normalize_lesion_id(value: str) -> str:
    return str(value or "").strip().lower()


def extract_image_id_from_filename(filename: str) -> str:
    return normalize_image_id(os.path.basename(str(filename or "").replace("\\", "/")))


def looks_like_hash(value: Any) -> bool:
    v = str(value or "").strip()
    if len(v) < 8:
        return False
    return any(ch.isdigit() for ch in v) and any(ch.isalpha() for ch in v) and bool(re.fullmatch(r"[A-Za-z0-9_\-]+", v))


def generate_friendly_name(patient_id: str) -> str:
    pid = str(patient_id or "").strip()
    return f"患者{pid}" if pid else "未命名患者"


class DatasetImportStopped(Exception):
    pass


def dataset_job_status(db: Session, job_id: str) -> str:
    db.expire_all()
    job = db.get(ImportJob, job_id)
    return str(job.status if job else "cancelled")


def dataset_wait_if_paused_or_cancelled(db: Session, job_id: str) -> bool:
    while True:
        status = dataset_job_status(db, job_id)
        if status == "cancelled":
            return False
        if status != "paused":
            return True
        dataset_update_job_payload(db, job_id, {"phase": "paused", "stage": "paused"})
        time.sleep(2)


def dataset_csv_value(row: dict[str, Any], *keys: str) -> str:
    aliases = {k.lower().strip(): v for k, v in row.items()}
    for key in keys:
        value = aliases.get(key.lower())
        if value not in (None, ""):
            return str(value).strip()
    return ""


def dataset_existing_patient_for_image(image_id: str) -> str:
    key = normalize_image_id(image_id)
    if not key:
        return ""
    for row in lancedb_service._load_query_rows(max_rows=20000):
        if normalize_image_id(str(row.get("image_id") or row.get("original_filename") or "")) == key:
            return normalize_patient_id(str(row.get("patient_id") or ""))
    return ""


def dataset_count_csv_records(csv_path: Path | str | None) -> int:
    if not csv_path:
        return 0
    try:
        with Path(csv_path).open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            return sum(1 for _ in csv.DictReader(fh))
    except Exception:
        return 0


def dataset_collect_wanted_image_ids(csv_path: Path | str | None, batch_size: int = 1000) -> set[str]:
    wanted: set[str] = set()
    for batch in dataset_iter_csv_batches(csv_path, batch_size) or []:
        for row in batch:
            image_id = normalize_image_id(dataset_csv_value(row, "image_id"))
            if not image_id:
                image_id = normalize_image_id(dataset_csv_value(row, "filename", "file", "image"))
            if image_id:
                wanted.add(image_id)
    return wanted


def dataset_iter_csv_batches(csv_path: Path | str | None, batch_size: int) -> Any:
    if not csv_path:
        return
    with Path(csv_path).open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        batch: list[dict[str, Any]] = []
        for idx, row in enumerate(reader, start=1):
            row = dict(row or {})
            row["_row_index"] = idx
            batch.append(row)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def dataset_iter_filtered_csv_batches(
    csv_path: Path | str | None,
    batch_size: int,
    allowed_image_ids: set[str],
) -> Any:
    if not csv_path:
        return
    with Path(csv_path).open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        batch: list[dict[str, Any]] = []
        for idx, row in enumerate(reader, start=1):
            item = dict(row or {})
            image_id = normalize_image_id(dataset_csv_value(item, "image_id", "filename", "file", "image"))
            if image_id not in allowed_image_ids:
                continue
            item["_row_index"] = idx
            batch.append(item)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def dataset_build_metadata_index(
    rows: list[dict[str, Any]],
    existing_by_image: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    existing_by_image = existing_by_image or {}
    result: dict[str, dict[str, Any]] = {}
    for idx, raw in enumerate(rows, start=1):
        row_index = int(raw.get("_row_index") or idx)
        image_id = normalize_image_id(dataset_csv_value(raw, "image_id"))
        if not image_id:
            image_id = normalize_image_id(dataset_csv_value(raw, "filename", "file", "image"))
        lesion_id = normalize_lesion_id(dataset_csv_value(raw, "lesion_id"))
        dx_type = dataset_csv_value(raw, "dx_type")
        patient_id = normalize_patient_id(dataset_csv_value(raw, "patient_id", "patient", "pid"))
        if not patient_id and image_id:
            patient_id = existing_by_image.get(image_id, "")
        if not patient_id:
            patient_id = f"p{row_index:05d}"
        dx = dataset_csv_value(raw, "dx", "diagnosis_label", "label", "diagnosis")
        age_raw = dataset_csv_value(raw, "age")
        try:
            age = int(float(age_raw)) if age_raw else 0
        except ValueError:
            age = 0
        meta = {
            "row_index": row_index,
            "patient_id": patient_id,
            "name": (generate_friendly_name(patient_id) if looks_like_hash(dataset_csv_value(raw, "name")) else (dataset_csv_value(raw, "name") or generate_friendly_name(patient_id))),
            "lesion_id": lesion_id,
            "image_id": image_id,
            "diagnosis_label": dx.strip().lower() or "unknown",
            "dx": dx.strip().lower() or "unknown",
            "dx_type": dx_type,
            "age": age,
            "sex": dataset_csv_value(raw, "sex", "gender").lower() or "unknown",
            "localization": dataset_csv_value(raw, "localization", "location", "site").lower() or "unknown",
            "image_path_hint": dataset_csv_value(raw, "image_path", "path", "file_path"),
            "_raw": raw,
        }
        key = image_id or f"row_{row_index}"
        result[key] = meta
    return result


def dataset_is_augmented_zip_entry(filename: str) -> bool:
    lowered = str(filename or "").replace("\\", "/").lower()
    stem = Path(lowered).stem
    parts = lowered.split("/")
    if any(part in {"augmented", "augmentation", "augment", "aug"} for part in parts):
        return True
    if "_aug" in stem or "-aug" in stem:
        return True
    return bool(re.search(r"_(?:\d+_\d+|aug\d*)$", stem))


def dataset_zip_choice_score(info: zipfile.ZipInfo, image_id: str) -> tuple[int, int, int, str]:
    path = str(info.filename or "").replace("\\", "/").lower()
    stem = normalize_image_id(Path(path).name)
    exact = 1 if stem == image_id else 0
    if "val_dir" in path or "/val/" in path or "/images/" in path or "original" in path or "ham10000_images_part" in path:
        priority = 4
    elif "train_dir" in path or "/train/" in path:
        priority = 2
    elif "augmented" in path or "augment" in path:
        priority = 0
    else:
        priority = 3
    return (exact, priority, -len(path), path)


def dataset_safe_extract_one(zf: zipfile.ZipFile, info: zipfile.ZipInfo, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    base_name = make_safe_filename(Path(info.filename).name)
    target = extract_dir / base_name
    if target.exists():
        stem, suffix = target.stem, target.suffix
        idx = 1
        while target.exists():
            target = extract_dir / f"{stem}_{idx}{suffix}"
            idx += 1
    resolved = target.resolve()
    if not str(resolved).startswith(str(extract_dir.resolve())):
        raise ValueError(f"ZIP 包含不安全路径: {info.filename}")
    with zf.open(info, "r") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    return target


async def save_upload_file_stream(upload: UploadFile, target_path: Path, chunk_size: int = 1024 * 1024) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as out:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)


def dataset_scan_and_extract_zip(
    zip_path: Path,
    job_id: str,
    wanted_image_ids: set[str],
    allow_unmatched_images: bool,
    allow_augmented_images: bool,
    matched_only: bool,
    db: Session | None = None,
    batch_size: int = 500,
) -> tuple[dict[str, Path], dict[str, int]]:
    try:
        archive_bytes = zip_path.stat().st_size
    except Exception:
        archive_bytes = 0
    if archive_bytes > ZIP_IMPORT_MAX_ARCHIVE_BYTES:
        raise ValueError(f"ZIP 文件过大：{archive_bytes} bytes，最大允许 {ZIP_IMPORT_MAX_ARCHIVE_BYTES} bytes")
    extract_dir = ZIP_IMPORT_DIR / f"{job_id}_dataset"
    extract_dir.mkdir(parents=True, exist_ok=True)
    best: dict[str, zipfile.ZipInfo] = {}
    unmatched_best: dict[str, zipfile.ZipInfo] = {}
    stats = {
        "zip_total_entries": 0,
        "zip_scanned_entries": 0,
        "zip_image_entries": 0,
        "wanted_image_count": len(wanted_image_ids),
        "matched_image_count": 0,
        "skipped_extra_images": 0,
        "skipped_augmented_images": 0,
        "skipped_non_image": 0,
        "missing_images": 0,
        "extracted_images": 0,
        "zip_archive_bytes": archive_bytes,
    }
    csv_exists = bool(wanted_image_ids)
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        stats["zip_total_entries"] = len(infos)
        if len(infos) > DATASET_MAX_ZIP_ENTRIES_SCAN:
            raise ValueError(f"ZIP entry 过多：{len(infos)}，最大允许扫描 {DATASET_MAX_ZIP_ENTRIES_SCAN}")
        for info in infos:
            if db is not None and not dataset_wait_if_paused_or_cancelled(db, job_id):
                raise DatasetImportStopped()
            stats["zip_scanned_entries"] += 1
            filename = str(info.filename or "")
            if info.is_dir() or is_unsafe_zip_path(filename) or is_ignored_import_file(filename):
                stats["skipped_non_image"] += 1
                continue
            suffix = Path(filename).suffix.lower()
            if suffix not in ALLOWED_IMAGE_EXT:
                stats["skipped_non_image"] += 1
                continue
            stats["zip_image_entries"] += 1
            image_id = extract_image_id_from_filename(Path(filename).name)
            if not image_id:
                stats["skipped_extra_images"] += 1
                continue
            augmented = dataset_is_augmented_zip_entry(filename)
            if augmented and not allow_augmented_images:
                stats["skipped_augmented_images"] += 1
                continue
            if csv_exists and image_id in wanted_image_ids:
                current = best.get(image_id)
                if current is None or dataset_zip_choice_score(info, image_id) > dataset_zip_choice_score(current, image_id):
                    best[image_id] = info
            elif csv_exists and (matched_only or not allow_unmatched_images):
                stats["skipped_extra_images"] += 1
            elif allow_unmatched_images:
                if len(unmatched_best) < DATASET_MAX_UNMATCHED_IMAGES:
                    current = unmatched_best.get(image_id)
                    if current is None or dataset_zip_choice_score(info, image_id) > dataset_zip_choice_score(current, image_id):
                        unmatched_best[image_id] = info
                else:
                    stats["skipped_extra_images"] += 1
            else:
                stats["skipped_extra_images"] += 1
            if db is not None and (stats["zip_scanned_entries"] % max(1, batch_size) == 0 or stats["zip_scanned_entries"] == stats["zip_total_entries"]):
                current_matched = len(best)
                current_missing = max(0, len(wanted_image_ids) - current_matched) if csv_exists else 0
                dataset_update_job_payload(db, job_id, stats | {
                    "phase": "scanning_zip",
                    "phase_total": stats["zip_total_entries"],
                    "phase_processed": stats["zip_scanned_entries"],
                    "matched_image_count": current_matched,
                    "missing_images": current_missing,
                    "progress_percent": min(35, round(stats["zip_scanned_entries"] / max(1, stats["zip_total_entries"]) * 35, 1)),
                    "stage": "matching",
                })
                update_import_job(db, job_id, status="matching", message=f"扫描 ZIP：{stats['zip_scanned_entries']}/{stats['zip_total_entries']}，已匹配 {current_matched} 张，跳过非 CSV 图片 {stats['skipped_extra_images']} 张")
        if len(best) > DATASET_MAX_IMPORT_MATCHED_IMAGES:
            raise ValueError(f"CSV 匹配图片过多：{len(best)}，最大允许 {DATASET_MAX_IMPORT_MATCHED_IMAGES}")
        selected = dict(best)
        selected.update({k: v for k, v in unmatched_best.items() if k not in selected})
        print("CSV keys sample:", list(wanted_image_ids)[:10])
        print("ZIP keys sample:", list(selected.keys())[:10])
        print("MATCH COUNT:", len(best))
        image_index: dict[str, Path] = {}
        extracted = 0
        for image_id, info in selected.items():
            if db is not None and not dataset_wait_if_paused_or_cancelled(db, job_id):
                raise DatasetImportStopped()
            image_index[image_id] = dataset_safe_extract_one(zf, info, extract_dir)
            extracted += 1
            if db is not None and (extracted % max(1, batch_size) == 0 or extracted == len(selected)):
                dataset_update_job_payload(db, job_id, {"extracted_images": extracted, "phase": "scanning_zip", "phase_total": len(selected), "phase_processed": extracted})
    stats["matched_image_count"] = len(best)
    stats["missing_images"] = max(0, len(wanted_image_ids) - len(best)) if csv_exists else 0
    stats["extracted_images"] = len(image_index)
    if db is not None:
        dataset_update_job_payload(db, job_id, stats | {
            "phase": "scanning_zip",
            "phase_total": stats["zip_total_entries"],
            "phase_processed": stats["zip_scanned_entries"],
            "stage": "matching",
        })
    return image_index, stats


def dataset_image_index(root_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in find_media_files(root_dir):
        if path.suffix.lower() not in ALLOWED_IMAGE_EXT:
            continue
        key = extract_image_id_from_filename(path.name)
        if key and key not in index:
            index[key] = path
    return index


def dataset_local_image_index(
    root_dir: Path,
    wanted_image_ids: set[str],
    allow_unmatched_images: bool,
    allow_augmented_images: bool,
) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [name for name in dirs if not is_ignored_import_file(name)]
        for filename in files:
            path = Path(root) / filename
            if is_ignored_import_file(path) or path.suffix.lower() not in ALLOWED_IMAGE_EXT:
                continue
            if not allow_augmented_images and dataset_is_augmented_zip_entry(str(path)):
                continue
            key = extract_image_id_from_filename(filename)
            if not key or (wanted_image_ids and key not in wanted_image_ids and not allow_unmatched_images):
                continue
            index.setdefault(key, path)
    return index


def dataset_copy_image(path: Path, patient_id: str) -> str:
    target_dir = IMPORTED_IMAGE_DIR / make_safe_filename(patient_id or "unknown")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / make_safe_filename(path.name)
    if target.exists() and target.stat().st_size > 0:
        return public_upload_path(target)
    if path.resolve() != target.resolve():
        shutil.copy2(path, target)
    return public_upload_path(target)


def dataset_upsert_patient(db: Session, meta: dict[str, Any], source: str) -> str:
    patient_id = normalize_patient_id(str(meta.get("patient_id") or ""))
    if not patient_id:
        return "skipped"
    diagnosis_label = str(meta.get("diagnosis_label") or "unknown")
    risk_level, _ = ham10000_risk_map(diagnosis_label)
    patient = db.get(Patient, patient_id)
    if patient:
        if meta.get("name") and patient.name in {"", patient.id}:
            patient.name = str(meta.get("name"))
        if int(meta.get("age") or 0) and not int(patient.age or 0):
            patient.age = int(meta.get("age") or 0)
        if diagnosis_label and patient.diagnosis in {"", "unknown"}:
            patient.diagnosis = diagnosis_cn(diagnosis_label)
        if risk_level and patient.risk_level in {"", "unknown", "稳定"}:
            patient.risk_level = risk_level
        return "updated"
    db.add(Patient(
        id=patient_id,
        name=str(meta.get("name") or patient_id),
        age=int(meta.get("age") or 0),
        department="皮肤科",
        diagnosis=diagnosis_cn(diagnosis_label),
        stage=f"{source} 导入",
        risk_level=risk_level,
        symptoms=[],
        medications=[],
    ))
    return "created"


def dataset_asset_row(meta: dict[str, Any], source: str, job_id: str, image_path: str = "", generate_embeddings: bool = True, unmatched: bool = False) -> dict[str, Any]:
    diagnosis_label = str(meta.get("diagnosis_label") or "unknown")
    risk_level, risk_score = ham10000_risk_map(diagnosis_label)
    status = "pending" if image_path and generate_embeddings else ("not_generated" if image_path else "missing_image")
    return {
        "patient_id": normalize_patient_id(str(meta.get("patient_id") or "")),
        "name": str(meta.get("name") or generate_friendly_name(str(meta.get("patient_id") or ""))),
        "owner_user_id": "",
        "source_role": "system",
        "data_type": "image",
        "title": str(meta.get("image_id") or meta.get("lesion_id") or "metadata image"),
        "description": " / ".join(str(x) for x in [diagnosis_label, meta.get("localization"), meta.get("sex"), meta.get("age")] if x not in (None, "", "unknown")),
        "content": "",
        "parsed_text": "",
        "file_path": image_path,
        "image_path": image_path,
        "thumbnail_path": image_path,
        "title_frame_path": image_path,
        "original_filename": Path(image_path).name if image_path else str(meta.get("image_path_hint") or meta.get("image_id") or ""),
        "parse_status": "parsed" if image_path else "metadata_only",
        "risk_level": risk_level,
        "risk_score": risk_score,
        "diagnosis_label": diagnosis_label,
        "age": int(meta.get("age") or 0),
        "sex": str(meta.get("sex") or "unknown"),
        "localization": str(meta.get("localization") or "unknown"),
        "lesion_id": normalize_lesion_id(str(meta.get("lesion_id") or "")),
        "image_id": normalize_image_id(str(meta.get("image_id") or meta.get("original_filename") or "")),
        "tags": ["dataset_import", diagnosis_label],
        "source": source + ("_unmatched" if unmatched else ""),
        "meta_json": json.dumps({"source": source, "import_job_id": job_id, "raw": meta.get("_raw") or {}}, ensure_ascii=False),
        "embedding_status": status,
        "import_job_id": job_id,
        "modality_confidence": 0.9 if image_path else 0.55,
    }


def dataset_update_job_payload(db: Session, job_id: str, patch: dict[str, Any]) -> None:
    job = db.get(ImportJob, job_id)
    if not job:
        return
    payload = dict(job.payload or {})
    now = datetime.now(timezone.utc)
    payload.update(patch)
    payload["heartbeat_at"] = now.isoformat()
    job.payload = payload
    for key in [
        "total_records", "processed_records", "created_patients", "updated_patients",
        "created_assets", "updated_assets", "skipped", "failed",
    ]:
        if key in patch and hasattr(job, key):
            setattr(job, key, int(patch.get(key) or 0))
    if "total" in patch and hasattr(job, "total_records"):
        job.total_records = int(patch.get("total") or 0)
    if "processed" in patch and hasattr(job, "processed_records"):
        job.processed_records = int(patch.get("processed") or 0)
    if "created" in patch and hasattr(job, "created_assets"):
        job.created_assets = int(patch.get("created") or 0)
    if "updated" in patch and hasattr(job, "updated_assets"):
        job.updated_assets = int(patch.get("updated") or 0)
    if hasattr(job, "heartbeat_at"):
        job.heartbeat_at = now
    if hasattr(job, "started_at") and not job.started_at:
        job.started_at = now
    job.updated_at = now
    db.commit()


def dataset_generate_embeddings_background(job_id: str, batch_size: int = 50) -> None:
    db = SessionLocal()
    try:
        update_import_job(db, job_id, status="embedding", message="embedding 后台生成中")
        rows = [
            row for row in lancedb_service._load_query_rows(max_rows=20000)
            if str(row.get("import_job_id") or "") == str(job_id)
            and not str(row.get("embedding_status") or "").endswith("ready")
            and local_upload_path(str(row.get("image_path") or row.get("file_path") or "")).exists()
        ]
        total = len(rows)
        updated = failed = processed = 0
        job_snapshot = db.get(ImportJob, job_id)
        snapshot_payload = job_snapshot.payload or {}
        base_processed = int(snapshot_payload.get("import_processed_records") or getattr(job_snapshot, "processed_records", 0) or 0)
        base_total = int(snapshot_payload.get("import_total_records") or getattr(job_snapshot, "total_records", 0) or total)
        base_failed = int(snapshot_payload.get("import_failed") or 0)
        combined_total = base_total + total
        inference_batch_size = max(1, min(int(batch_size or 32), 64))
        for start in range(0, total, inference_batch_size):
            if not dataset_wait_if_paused_or_cancelled(db, job_id):
                raise DatasetImportStopped()
            current_batch = rows[start:start + inference_batch_size]
            embedding_patches: list[dict[str, Any]] = []
            error_batch: list[dict[str, Any]] = []
            valid_rows: list[tuple[dict[str, Any], Path]] = []
            for row in current_batch:
                image_path = local_upload_path(str(row.get("image_path") or row.get("file_path") or ""))
                if image_path.exists():
                    valid_rows.append((row, image_path))
                    continue
                failed += 1
                meta_json = _asset_meta_with_vectors(row, [], [], [], "image file not found")
                embedding_patches.append({
                    "id": row.get("id"),
                    "vector": [], "embedding_preview": [], "embedding_model": "",
                    "embedding_status": "missing_file", "meta_json": meta_json,
                })
                error_batch.append({"image_id": row.get("image_id"), "reason": "image file not found", "payload": {"asset_id": row.get("id"), "filename": row.get("original_filename")}})
            if valid_rows:
                try:
                    results = embed_image_text_batch([(str(path), _asset_embedding_text(row)) for row, path in valid_rows])
                    for (row, _), (vector, model) in zip(valid_rows, results):
                        meta_json = _asset_meta_with_vectors(row, vector, [], vector, "")
                        embedding_patches.append({
                            "id": row.get("id"), "vector": vector,
                            "embedding_preview": make_embedding_preview(vector),
                            "embedding_model": model, "embedding_status": "ready",
                            "meta_json": meta_json,
                        })
                        updated += 1
                except Exception:
                    for row, _ in valid_rows:
                        status, updated_row, error = repair_image_asset_embedding(row, force=False, persist=False)
                        if status in {"updated", "skipped_ready"}:
                            updated += 1
                        else:
                            failed += 1
                            error_batch.append({"image_id": row.get("image_id"), "reason": error or status, "payload": {"asset_id": row.get("id"), "filename": row.get("original_filename")}})
                        if status != "skipped_ready":
                            embedding_patches.append({
                                "id": row.get("id"), "vector": updated_row.get("vector"),
                                "embedding_preview": updated_row.get("embedding_preview"),
                                "embedding_model": updated_row.get("embedding_model"),
                                "embedding_status": updated_row.get("embedding_status"),
                                "meta_json": updated_row.get("meta_json"),
                            })
            processed += len(current_batch)
            lancedb_service.bulk_update_embeddings(embedding_patches)
            add_import_errors_batch(db, job_id, error_batch)
            combined_processed = base_processed + processed
            dataset_update_job_payload(db, job_id, {
                "processed_records": combined_processed,
                "total_records": combined_total,
                "embedding_processed": processed,
                "embedding_total": total,
                "embedding_updated": updated,
                "embedding_failed": failed,
                "failed": base_failed + failed,
                "embedding_batch_size": inference_batch_size,
                "phase": "embedding",
                "phase_total": total,
                "phase_processed": processed,
                "progress_percent": round(combined_processed / max(1, combined_total) * 100, 1),
                "stage": "embedding",
            })
            update_import_job(db, job_id, total_count=combined_total, success_count=updated, failed_count=failed, message=f"正在批量生成图片 embedding {processed}/{total}")
        total_failed = base_failed + failed
        final_status = "completed" if total_failed == 0 else "partial_failed"
        dataset_update_job_payload(db, job_id, {"processed_records": combined_total, "total_records": combined_total, "failed": total_failed, "progress_percent": 100, "stage": final_status})
        update_import_job(db, job_id, status=final_status, total_count=combined_total, success_count=updated, failed_count=total_failed, message=f"导入完成。embedding 成功 {updated} / 失败 {failed}", finished=True)
    except DatasetImportStopped:
        return
    except Exception as exc:
        add_import_error(db, job_id, None, str(exc), payload={"stage": "embedding"})
        update_import_job(db, job_id, status="failed", message=f"embedding failed: {exc}", finished=True)
    finally:
        db.close()


def run_dataset_import_job(job_id: str, csv_path: str | None, zip_path: str | None, options: dict[str, Any]) -> None:
    db = SessionLocal()
    source = str(options.get("source") or "dataset_import").strip() or "dataset_import"
    allow_unmatched = bool(options.get("allow_unmatched_images"))
    allow_augmented = bool(options.get("allow_augmented_images"))
    matched_only = bool(options.get("matched_only", True))
    generate_embeddings = bool(options.get("generate_embeddings", True))
    batch_size = max(1, min(int(options.get("batch_size") or 200), 1000))
    try:
        started_at = datetime.now(timezone.utc).isoformat()
        dataset_update_job_payload(db, job_id, {
            "started_at": started_at,
            "processed_records": 0,
            "total_records": 0,
            "created_patients": 0,
            "updated_patients": 0,
            "created_assets": 0,
            "updated_assets": 0,
            "skipped": 0,
            "failed": 0,
            "stage": "parsing",
            "phase": "parsing_csv",
        })
        if not dataset_wait_if_paused_or_cancelled(db, job_id):
            raise DatasetImportStopped()
        update_import_job(db, job_id, status="parsing", message="正在解析 CSV...")
        csv_record_count = dataset_count_csv_records(csv_path)
        wanted_image_ids = dataset_collect_wanted_image_ids(csv_path, batch_size=batch_size)
        dataset_update_job_payload(db, job_id, {
            "csv_total_rows": csv_record_count,
            "csv_processed_rows": csv_record_count,
            "wanted_image_count": len(wanted_image_ids),
            "phase": "parsing_csv",
            "phase_total": csv_record_count,
            "phase_processed": csv_record_count,
            "progress_percent": 5 if csv_record_count else 0,
        })
        image_index: dict[str, Path] = {}
        zip_stats: dict[str, int] = {}
        image_dir = str(options.get("image_dir") or "").strip()
        if zip_path:
            update_import_job(db, job_id, status="matching", message="正在扫描 ZIP 并匹配 CSV 图片...")
            image_index, zip_stats = dataset_scan_and_extract_zip(
                Path(zip_path),
                job_id,
                wanted_image_ids,
                allow_unmatched_images=allow_unmatched,
                allow_augmented_images=allow_augmented,
                matched_only=matched_only,
                db=db,
                batch_size=batch_size,
            )
        elif image_dir:
            update_import_job(db, job_id, status="matching", message="正在扫描本地图片目录并匹配 CSV...")
            image_index = dataset_local_image_index(
                Path(image_dir),
                wanted_image_ids,
                allow_unmatched_images=allow_unmatched,
                allow_augmented_images=allow_augmented,
            )
            zip_stats = {
                "local_image_count": len(image_index),
                "matched_image_count": sum(1 for key in image_index if key in wanted_image_ids),
                "missing_images": max(0, len(wanted_image_ids) - len(image_index)),
            }

        has_image_source = bool(zip_path or image_dir)
        if has_image_source and matched_only and wanted_image_ids:
            total = len(set(image_index) & wanted_image_ids)
        else:
            total = csv_record_count + (len(image_index) if allow_unmatched and not wanted_image_ids else 0)
        created_patients = updated_patients = created_assets = updated_assets = skipped = failed = processed = 0
        matched_image_keys: set[str] = set()
        seen_metadata_keys: set[str] = set()
        existing_by_image = {
            normalize_image_id(str(row.get("image_id") or row.get("original_filename") or "")): normalize_patient_id(str(row.get("patient_id") or ""))
            for row in lancedb_service._load_query_rows(max_rows=20000)
            if row.get("image_id") or row.get("original_filename")
        }
        dataset_update_job_payload(db, job_id, zip_stats | {"total_records": total, "import_total_records": total, "stage": "importing", "phase": "importing", "phase_total": total, "phase_processed": 0})
        update_import_job(db, job_id, status="importing", total_count=total, message="正在写入病例与多模态资产...")
        csv_batches = (
            dataset_iter_filtered_csv_batches(csv_path, batch_size, set(image_index))
            if has_image_source and matched_only
            else dataset_iter_csv_batches(csv_path, batch_size)
        )
        for raw_batch in csv_batches or []:
            if not dataset_wait_if_paused_or_cancelled(db, job_id):
                raise DatasetImportStopped()
            metadata_index = dataset_build_metadata_index(raw_batch, existing_by_image)
            asset_batch: list[dict[str, Any]] = []
            error_batch: list[dict[str, Any]] = []
            for key, meta in metadata_index.items():
                if has_image_source and matched_only and key not in image_index:
                    continue
                processed += 1
                if key in seen_metadata_keys:
                    skipped += 1
                    continue
                seen_metadata_keys.add(key)
                try:
                    image_path = ""
                    image_file = image_index.get(key)
                    if image_file:
                        matched_image_keys.add(key)
                        image_path = dataset_copy_image(image_file, str(meta.get("patient_id") or "unknown"))
                    patient_action = dataset_upsert_patient(db, meta, source)
                    if patient_action == "created":
                        created_patients += 1
                    elif patient_action == "updated":
                        updated_patients += 1
                    else:
                        skipped += 1
                    asset_batch.append(dataset_asset_row(meta, source, job_id, image_path, generate_embeddings))
                    existing_by_image[key] = str(meta.get("patient_id") or "")
                except Exception as exc:
                    failed += 1
                    error_batch.append({"row_index": int(meta.get("row_index") or 0), "image_id": meta.get("image_id") or key, "reason": str(exc), "payload": {"meta": meta}})
            upsert_stats = lancedb_service.bulk_upsert_assets(asset_batch)
            created_assets += int(upsert_stats.get("created") or 0)
            updated_assets += int(upsert_stats.get("updated") or 0)
            add_import_errors_batch(db, job_id, error_batch)
            db.commit()
            dataset_update_job_payload(db, job_id, {
                "total_records": total,
                "processed_records": processed,
                "created_patients": created_patients,
                "updated_patients": updated_patients,
                "created_assets": created_assets,
                "updated_assets": updated_assets,
                "skipped": skipped,
                "failed": failed,
                "unmatched_images": max(0, len(image_index) - len(matched_image_keys)),
                "imported_records": processed,
                "phase": "importing",
                "phase_total": total,
                "phase_processed": processed,
                "progress_percent": 35 + round(processed / max(1, total) * 50, 1),
                "stage": "importing",
            })
            update_import_job(db, job_id, total_count=total, success_count=created_assets + updated_assets, failed_count=failed, skipped_count=skipped, message=f"正在写入病例与多模态资产 {processed}/{total}")

        unmatched = [item for item in image_index.items() if item[0] not in matched_image_keys]
        for key, image_file in unmatched:
            if not dataset_wait_if_paused_or_cancelled(db, job_id):
                raise DatasetImportStopped()
            if not allow_unmatched:
                skipped += 1
                continue
            processed += 1
            try:
                patient_id = f"unmatched_{key}"[:32]
                meta = {"patient_id": patient_id, "name": patient_id, "image_id": key, "diagnosis_label": "unknown", "age": 0, "sex": "unknown", "localization": "unknown", "lesion_id": ""}
                image_path = dataset_copy_image(image_file, patient_id)
                patient_action = dataset_upsert_patient(db, meta, source)
                if patient_action == "created":
                    created_patients += 1
                elif patient_action == "updated":
                    updated_patients += 1
                result = lancedb_service.upsert_asset(dataset_asset_row(meta, source, job_id, image_path, generate_embeddings, unmatched=True), key_fields=["source", "image_id"])
                if result.get("action") == "created":
                    created_assets += 1
                else:
                    updated_assets += 1
            except Exception as exc:
                failed += 1
                add_import_error(db, job_id, image_file.name, str(exc), payload={"image_id": key})
            if processed % batch_size == 0:
                db.commit()
                dataset_update_job_payload(db, job_id, {
                    "total_records": total,
                    "processed_records": processed,
                    "created_patients": created_patients,
                    "updated_patients": updated_patients,
                    "created_assets": created_assets,
                    "updated_assets": updated_assets,
                    "skipped": skipped,
                    "failed": failed,
                    "unmatched_images": max(0, len(unmatched) - (processed - csv_record_count)),
                    "imported_records": processed,
                    "phase": "importing",
                    "phase_total": total,
                    "phase_processed": processed,
                    "progress_percent": 35 + round(processed / max(1, total) * 50, 1),
                    "stage": "importing",
                })
        db.commit()
        dataset_update_job_payload(db, job_id, {
            "total_records": total,
            "processed_records": processed,
            "import_total_records": total,
            "import_processed_records": processed,
            "created_patients": created_patients,
            "updated_patients": updated_patients,
            "created_assets": created_assets,
            "updated_assets": updated_assets,
            "skipped": skipped,
            "failed": failed,
            "unmatched_images": len(unmatched) if not allow_unmatched else 0,
            "imported_records": processed,
            "embedding_pending": created_assets + updated_assets,
            "phase": "embedding" if generate_embeddings else "completed",
            "phase_total": created_assets + updated_assets if generate_embeddings else total,
            "phase_processed": 0 if generate_embeddings else processed,
            "progress_percent": 90 if generate_embeddings else 100,
            "stage": "embedding" if generate_embeddings else "completed",
        })
        if generate_embeddings:
            update_import_job(db, job_id, status="embedding", total_count=total, success_count=created_assets + updated_assets, failed_count=failed, skipped_count=skipped, message="正在生成图片 embedding...")
            dataset_generate_embeddings_background(job_id, batch_size=50)
        else:
            final_status = "completed" if failed == 0 else "partial_failed"
            update_import_job(db, job_id, status=final_status, total_count=total, success_count=created_assets + updated_assets, failed_count=failed, skipped_count=skipped, message=f"统一数据集导入完成：患者新建 {created_patients}，患者更新 {updated_patients}，资产新建 {created_assets}，资产更新 {updated_assets}，跳过 {skipped}，失败 {failed}", finished=True)
    except DatasetImportStopped:
        return
    except Exception as exc:
        add_import_error(db, job_id, None, str(exc), payload={"stage": "dataset_import"})
        update_import_job(db, job_id, status="failed", message=f"统一数据集导入失败：{exc}", finished=True)
    finally:
        db.close()


def generate_csv_embeddings_background(job_id: str, limit: int = 20000, batch_size: int = 50) -> None:
    db = SessionLocal()
    timer = CsvStageTimer(job_id)
    stage_started = time.perf_counter()
    try:
        update_import_job(db, job_id, status="running", message="导入完成，embedding 后台生成中")
        schema_status = lancedb_service.vector_schema_status()
        if not schema_status.get("ok"):
            raise RuntimeError(str(schema_status.get("message") or "LanceDB vector schema mismatch"))
        rows = [
            row for row in lancedb_service._load_query_rows(max_rows=min(limit, 20000))
            if str(row.get("import_job_id") or "") == str(job_id)
            and str(row.get("embedding_status") or "") == "pending"
        ]
        updated = 0
        failed: list[dict[str, Any]] = []
        for row in rows:
            status, _, error = repair_image_asset_embedding(row, force=False) if _query_image_is_candidate(row) else ("failed", row, "no image input available for embedding")
            if status in {"updated", "skipped_ready"}:
                updated += 1
            elif status == "skipped_no_file":
                failed.append({"row_index": None, "image_id": row.get("image_id"), "reason": error or "image file not found", "payload": {"id": row.get("id"), "patient_id": row.get("patient_id"), "embedding_status": "missing_file"}})
            else:
                failed.append({"row_index": None, "image_id": row.get("image_id"), "reason": error or "embedding failed", "payload": {"id": row.get("id"), "patient_id": row.get("patient_id"), "embedding_status": "embedding_failed"}})
            if updated and updated % batch_size == 0:
                update_import_job_payload(db, job_id, {"embedding_updated": updated, "embedding_failed_count": len(failed)})
                update_import_job(db, job_id, message=f"embedding 后台生成中 {updated}/{len(rows)}")
        if failed:
            add_import_errors_batch(db, job_id, failed[:500])
        timer.mark("generate_embeddings", stage_started)
        update_import_job_payload(db, job_id, {"generate_embeddings_seconds": timer.timings.get("generate_embeddings"), "embedding_updated": updated, "embedding_failed_count": len(failed), "embedding_failed_rows": failed[:50]})
        update_import_job(db, job_id, status="completed" if not failed else "partial_failed", message=f"embedding 后台完成：成功 {updated} / 失败 {len(failed)}", finished=True)
    except Exception as exc:
        timer.mark("generate_embeddings", stage_started)
        update_import_job_payload(db, job_id, {"generate_embeddings_seconds": timer.timings.get("generate_embeddings"), "embedding_error": str(exc)})
        add_import_error(db, job_id, None, str(exc), payload={"stage": "generate_embeddings"})
        update_import_job(db, job_id, status="failed", message=f"generate_embeddings failed: {exc}", finished=True)
    finally:
        db.close()


def import_patients_csv_rows(db: Session, rows: list[dict[str, Any]], job_id: str) -> dict[str, Any]:
    result = {"job_id": job_id, "import_type": "patients_csv", "total_count": len(rows), "success_count": 0, "failed_count": 0, "errors": []}
    for idx, row in enumerate(rows):
        try:
            patient_id = str(row.get("patient_id") or row.get("id") or "").strip()
            if not patient_id:
                raise ValueError("patient_id 不能为空")
            patient = db.get(Patient, patient_id) or Patient(id=patient_id)
            patient.name = str(row.get("name") or patient.name or patient_id)
            patient.age = int(float(row.get("age") or patient.age or 0))
            patient.department = str(row.get("department") or patient.department or "未分配科室")
            patient.diagnosis = str(row.get("diagnosis") or patient.diagnosis or "待补充诊断")
            patient.stage = str(row.get("stage") or patient.stage or "导入待确认")
            patient.risk_level = risk_for_patient_csv(str(row.get("risk_level") or patient.risk_level or "稳定"))
            patient.symptoms = patient.symptoms or []
            patient.medications = patient.medications or []
            db.add(patient)
            result["success_count"] += 1
        except Exception as e:
            result["failed_count"] += 1
            result["errors"].append({"row": idx + 2, "error": str(e)})
        if (idx + 1) % 200 == 0:
            db.commit()
            update_import_job(db, job_id, total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], message=f"患者 CSV 写入中 {idx + 1}/{len(rows)}")
    db.commit()
    return result


def zip_media_target(media_type: str) -> Path:
    return {"image": IMAGE_DIR, "video": VIDEO_DIR, "audio": AUDIO_DIR}.get(media_type, UPLOAD_DIR)


def inspect_zip_import(zip_path: Path) -> dict[str, Any]:
    try:
        archive_bytes = zip_path.stat().st_size
    except Exception:
        archive_bytes = 0
    if archive_bytes > ZIP_IMPORT_MAX_ARCHIVE_BYTES:
        raise ValueError(f"ZIP 文件过大：{archive_bytes} bytes，最大允许 {ZIP_IMPORT_MAX_ARCHIVE_BYTES} bytes")
    with zipfile.ZipFile(zip_path, "r") as z:
        infos = z.infolist()
        if len(infos) > ZIP_IMPORT_MAX_FILES:
            raise ValueError(f"ZIP 文件数量过多：{len(infos)}，最大允许 {ZIP_IMPORT_MAX_FILES}")
        total_uncompressed = sum(max(0, int(info.file_size or 0)) for info in infos)
        if total_uncompressed > ZIP_IMPORT_MAX_UNCOMPRESSED_BYTES:
            raise ValueError(f"ZIP 解压后过大：{total_uncompressed} bytes，最大允许 {ZIP_IMPORT_MAX_UNCOMPRESSED_BYTES} bytes")
        media_count = 0
        csv_count = 0
        ignored_count = 0
        unsafe: list[str] = []
        for info in infos:
            member = info.filename
            if is_unsafe_zip_path(member):
                unsafe.append(member)
                continue
            if is_ignored_import_file(member):
                ignored_count += 1
                continue
            ext = Path(member).suffix.lower()
            if ext == ".csv":
                csv_count += 1
            elif ext in ALLOWED_IMAGE_EXT or ext in ALLOWED_VIDEO_EXT or ext in ALLOWED_AUDIO_EXT:
                media_count += 1
        if unsafe:
            raise ValueError(f"ZIP 包含不安全路径: {unsafe[0]}")
        if media_count == 0 and csv_count == 0:
            raise ValueError("ZIP 中没有可导入的图片/视频/音频或 metadata.csv/patients.csv")
        return {
            "archive_bytes": archive_bytes,
            "file_count": len(infos),
            "uncompressed_bytes": total_uncompressed,
            "media_count": media_count,
            "csv_count": csv_count,
            "ignored_count": ignored_count,
        }


def import_media_file_from_zip(path: Path, root_dir: Path, media_type: str, default_patient_id: str, default_risk_level: str, job_id: str) -> dict[str, Any]:
    relative_path = str(path.relative_to(root_dir)).replace("\\", "/")
    patient_id = infer_patient_id(relative_path) or default_patient_id
    if not patient_id:
        raise ValueError("无法识别 patient_id")
    patient_dir = zip_media_target(media_type) / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)
    target_path = patient_dir / make_safe_filename(path.name)
    shutil.copy2(path, target_path)
    public_path = public_upload_path(target_path)
    thumbnail_path = public_path if media_type == "image" else ""
    title_frame_path = public_path if media_type == "image" else ""
    audio_wave = make_audio_wave_preview(str(target_path)) if media_type == "audio" else []
    return lancedb_service.add_asset(
        patient_id=patient_id,
        description=path.stem,
        data_type=media_type,
        image_path=public_path if media_type == "image" else "",
        video_path=public_path if media_type == "video" else "",
        audio_path=public_path if media_type == "audio" else "",
        title_frame_path=title_frame_path or (public_path if media_type == "image" else ""),
        thumbnail_path=thumbnail_path,
        original_filename=path.name,
        risk_level=default_risk_level or "unknown",
        tags=[media_type, "zip_import"],
        source="zip",
        meta_json=json.dumps({"job_id": job_id, "relative_path": relative_path}, ensure_ascii=False),
        vector=[0.0] * EMBEDDING_DIM,
        embedding_preview=[],
        embedding_model="",
        embedding_status="pending",
        audio_wave=audio_wave,
        import_job_id=job_id,
        modality_confidence=modality_confidence_for(media_type),
    )


def deterministic_query_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    return deterministic_vector(text, dim)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    size = min(len(a), len(b))
    if not size:
        return 0.0
    dot = sum(float(a[i] or 0.0) * float(b[i] or 0.0) for i in range(size))
    na = sum(float(a[i] or 0.0) ** 2 for i in range(size)) ** 0.5
    nb = sum(float(b[i] or 0.0) ** 2 for i in range(size)) ** 0.5
    if not na or not nb:
        return 0.0
    return max(0.0, min(1.0, (dot / (na * nb) + 1.0) / 2.0))


def keyword_signal(query: str, item: dict[str, Any]) -> float:
    text = " ".join([
        str(item.get("name") or metadata_name_from_meta(item.get("meta_json"), str(item.get("patient_id") or "")) or ""),
        str(item.get("description") or ""),
        str(item.get("title") or ""),
        str(item.get("content") or ""),
        str(item.get("original_filename") or ""),
        str(item.get("diagnosis_label") or ""),
        str(item.get("parsed_text") or ""),
        " ".join(item.get("tags") or []),
    ]).lower()
    tokens = [x for x in re.split(r"[\s,，。；;、]+", (query or "").lower()) if x]
    for word in ["术后", "伤口", "红肿", "疼痛", "发热", "复查", "图片", "视频", "音频", "报告"]:
        if word in (query or ""):
            tokens.append(word)
    tokens = list(dict.fromkeys(tokens))
    if not tokens:
        return 0.0
    hits = sum(1 for token in tokens if token and token in text)
    return min(1.0, hits / max(len(tokens), 1))


def risk_prior_score(level: str | None) -> float:
    return {"一级紧急": 1.0, "二级重要": 0.8, "high": 0.8, "三级关注": 0.5, "medium": 0.5, "稳定": 0.15, "low": 0.15, "unknown": 0.0}.get(str(level or "unknown"), 0.0)


def freshness_score(item: dict[str, Any]) -> float:
    raw = item.get("date") or item.get("created_at")
    if not raw:
        return 0.3
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        days = (datetime.now(timezone.utc) - dt).days
        if days <= 30:
            return 1.0
        if days <= 90:
            return 0.7
        if days <= 180:
            return 0.4
        return 0.2
    except Exception:
        return 0.3


def get_patient_or_404(db: Session, patient_id: str) -> Patient:
    patient = db.get(Patient, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail=f"patient_id={patient_id} 不存在")
    return patient


def dynamic_stage(p: Patient) -> str:
    """演示版动态阶段：从种子数据的“术后第 N 天/出院后第 N 天”提取 N，并按创建日期自动递增。"""
    import re
    stage = p.stage or ""
    match = re.search(r"(术后|出院后)第\s*(\d+)\s*天", stage)
    if not match or not p.created_at:
        return stage
    base = int(match.group(2))
    created = p.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    days = max(0, (datetime.now(timezone.utc).date() - created.date()).days)
    return f"{match.group(1)}第 {base + days} 天"


def patient_to_out(p: Patient) -> PatientOut:
    return PatientOut(id=p.id, name=p.name, age=p.age, department=p.department, diagnosis=p.diagnosis, stage=dynamic_stage(p), risk_level=p.risk_level, symptoms=p.symptoms or [], medications=p.medications or [])


def risk_rank(level: str | None) -> int:
    return {"一级紧急": 5, "二级重要": 4, "三级关注": 3, "诊前准备": 2, "稳定": 1}.get(level or "稳定", 0)


def canonical_role(role: str | None) -> str:
    return {"hospital_admin": "admin"}.get(role or "", role or "")


def get_user_roles(db: Session, user: AppUser) -> list[str]:
    rows = db.execute(select(UserRole).where(UserRole.user_id == user.id).order_by(UserRole.id.asc())).scalars().all()
    roles = [canonical_role(r.role) for r in rows if r.role]
    fallback = canonical_role(user.role)
    if fallback and fallback not in roles:
        roles.insert(0, fallback)
    return list(dict.fromkeys(roles))


def normalize_role_list(raw_roles: Any, fallback: str | None = None) -> list[str]:
    if isinstance(raw_roles, str):
        items = [x.strip() for x in raw_roles.replace("，", ",").split(",")]
    elif isinstance(raw_roles, list):
        items = [str(x).strip() for x in raw_roles]
    else:
        items = []
    if fallback:
        items.append(fallback)
    roles = [canonical_role(x) for x in items if canonical_role(x)]
    allowed = {"patient", "doctor", "hospital", "admin", "researcher"}
    roles = [x for x in roles if x in allowed]
    return list(dict.fromkeys(roles)) or ["patient"]


def active_role(user: AppUser) -> str:
    return canonical_role(user.active_role or user.role)


def user_to_out(u: AppUser) -> UserOut:
    roles = [canonical_role(r.role) for r in (u.roles or []) if r.role]
    fallback = canonical_role(u.role)
    if fallback and fallback not in roles:
        roles.insert(0, fallback)
    roles = list(dict.fromkeys(roles))
    active = canonical_role(u.active_role or (roles[0] if roles else u.role))
    return UserOut(id=u.id, username=u.username, role=active, roles=roles, active_role=active, display_name=u.display_name, patient_id=u.patient_id, department=u.department, hospital_id=u.hospital_id)


def log_out(x: ActionLog) -> dict:
    return ActionLogOut(id=x.id, time=x.created_at.strftime("%H:%M") if x.created_at else "--:--", title=x.title, content=x.content, created_at=x.created_at).model_dump()


def get_current_user(x_user_id: str | None = Header(default=None), db: Session = Depends(get_db)) -> AppUser:
    # 本地 demo：没有 header 时默认医生，方便旧前端直接运行。正式系统应使用 JWT/OAuth。
    user_id = x_user_id or "u_doctor_demo"
    user = db.get(AppUser, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="未登录或用户不可用。请先调用 /api/auth/login，前端请求带 X-User-Id。")
    if not user.active_role:
        user.active_role = canonical_role(user.role)
        db.commit()
    return user


def require_roles(*roles: str):
    def dep(user: AppUser = Depends(get_current_user)) -> AppUser:
        allowed = {canonical_role(r) for r in roles}
        current = active_role(user)
        if current not in allowed:
            raise HTTPException(status_code=403, detail=f"权限不足：需要 {sorted(allowed)}，当前为 {current}")
        return user
    return dep


def user_role_set(db: Session, user: AppUser) -> set[str]:
    roles = set(get_user_roles(db, user))
    current = active_role(user)
    if current:
        roles.add(current)
    return {canonical_role(r) for r in roles if canonical_role(r)}


def report_permission_detail(db: Session, user: AppUser, allowed: set[str] | None = None) -> str:
    return "权限不足，无法访问该范围报告。"


def has_any_role(user: AppUser, allowed: set[str], db: Session | None = None) -> bool:
    allowed_roles = {canonical_role(r) for r in allowed}
    current = canonical_role(active_role(user))
    if current in allowed_roles:
        return True
    roles: list[str] = []
    try:
        roles = get_user_roles(db, user) if db is not None else []
    except Exception:
        roles = []
    roles = [canonical_role(r) for r in roles]
    return any(r in allowed_roles for r in roles)


def ensure_user_has_any_role(db: Session, user: AppUser, roles: set[str]) -> set[str]:
    owned = user_role_set(db, user)
    allowed = {canonical_role(r) for r in roles}
    if not owned.intersection(allowed):
        raise HTTPException(status_code=403, detail=report_permission_detail(db, user, allowed))
    return owned


def user_has_report_permission(user: AppUser, db: Session, report_scope: str) -> bool:
    role = canonical_role(active_role(user))
    roles = user_role_set(db, user)
    scope = str(report_scope or "").strip().lower()
    if "admin" in roles or role == "admin":
        return True
    if scope in {"hospital", "research"}:
        return role in {"hospital", "researcher"} or bool(roles.intersection({"hospital", "researcher"}))
    if scope == "department":
        return bool(roles.intersection({"hospital", "researcher", "doctor"}))
    if scope == "doctor":
        return role == "doctor" or "doctor" in roles
    if scope == "patient":
        return role == "patient" or bool(roles.intersection({"doctor", "hospital", "researcher"}))
    return False


def can_access_medical_report(db: Session, user: AppUser, report: MedicalReport) -> bool:
    roles = user_role_set(db, user)
    if not user_has_report_permission(user, db, report.scope):
        return False
    if roles.intersection({"admin", "hospital", "researcher"}):
        return True
    if report.scope == "department":
        return bool(report.department and user.department and report.department == user.department)
    if report.scope == "patient":
        if user.patient_id and report.patient_id == user.patient_id:
            return True
        patient = db.get(Patient, report.patient_id) if report.patient_id else None
        return bool(patient and user.department and patient.department == user.department)
    if report.scope == "doctor":
        return "doctor" in roles
    return False


def report_to_user_dict(db: Session, user: AppUser, report: MedicalReport) -> dict[str, Any]:
    item = report_to_dict(report)
    allowed = can_access_medical_report(db, user, report)
    item["can_download_pdf"] = bool(allowed and report.pdf_path)
    return item


def assert_patient_scope(user: AppUser, patient_id: str) -> None:
    if active_role(user) == "patient" and user.patient_id != patient_id:
        raise HTTPException(status_code=403, detail="患者账号只能访问自己的档案。")


def recent_messages(db: Session, patient_id: str, limit: int = 20) -> list[ChatMessage]:
    rows = db.execute(select(ChatMessage).where(ChatMessage.patient_id == patient_id).order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc()).limit(limit)).scalars().all()
    return list(reversed(rows))


def _tokenize(q: str) -> list[str]:
    q = (q or "").strip()
    parts = [x for x in q.replace("，", " ").replace("。", " ").replace(",", " ").split() if x]
    if len(parts) <= 1 and len(q) > 2:
        # 中文无空格时，保留整体，并抽取部分常见关键词
        keys = [q]
        for word in ["发热", "红肿", "伤口", "疼痛", "胸痛", "呼吸困难", "停药", "漏服", "用药", "渗液", "术后", "随访"]:
            if word in q:
                keys.append(word)
        return list(dict.fromkeys(keys))
    return parts or [q]


def rag_search_db(db: Session, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    tokens = _tokenize(query)
    stmt = select(KnowledgeChunk).order_by(KnowledgeChunk.id.asc())
    if tokens:
        conditions = []
        for t in tokens:
            like = f"%{t}%"
            conditions += [KnowledgeChunk.title.ilike(like), KnowledgeChunk.content.ilike(like), KnowledgeChunk.source.ilike(like)]
        stmt = select(KnowledgeChunk).where(or_(*conditions)).order_by(KnowledgeChunk.id.asc())
    rows = db.execute(stmt.limit(max(top_k * 4, 12))).scalars().all()
    scored = []
    for r in rows:
        text = f"{r.title} {r.content} {' '.join(r.tags or [])}".lower()
        score = 0.0
        for t in tokens:
            tl = t.lower()
            if tl in text:
                score += 2.0 if tl in (r.title or "").lower() else 1.0
                score += min(text.count(tl), 5) * 0.2
        if score <= 0:
            score = 0.1
        scored.append({"id": r.id, "title": r.title, "content": r.content, "source": r.source, "tags": r.tags or [], "score": round(score, 3)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def mcp_log(db: Session, tool_name: str, patient_id: str | None, req: dict, resp: dict, status: str = "success") -> McpToolCall:
    call = McpToolCall(patient_id=patient_id, tool_name=tool_name, request_payload=req, response_payload=resp, status=status)
    db.add(call)
    db.flush()
    return call


@app.get("/api/health")
def health(db: Session = Depends(get_db)):
    db.execute(select(Patient.id).limit(1)).first()
    return {
        "status": "ok",
        "service": "睿医助手 Agent Demo API Step5",
        "database": "postgresql",
        "modules": ["text_rag", "mcp_tool_registry", "multimodal_inputs", "multi_role_auth", "hospital_agent_hub", "lancedb_assets", "threshold_jag_reserved"],
        "ai_enabled": settings.ai_enabled,
        "openai_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "openai_key_configured": bool(settings.openai_api_key and not settings.openai_api_key.startswith("sk-your")),
    }



def online_counts(db: Session) -> dict[str, int]:
    # Demo 版没有真实 WebSocket 会话表；这里用 active demo users 作为在线人数占位。生产版可替换为 Redis heartbeat。
    rows = db.execute(select(AppUser).where(AppUser.is_active == True)).scalars().all()
    result = {"patient": 0, "doctor": 0, "hospital": 0, "admin": 0, "researcher": 0, "total": 0}
    for u in rows:
        role = active_role(u)
        result[role] = result.get(role, 0) + 1
        result["total"] += 1
    return result


@app.get("/api/online")
def online(db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return online_counts(db)



@app.get("/api/hospital/overview")
def hospital_overview(db: Session = Depends(get_db), user: AppUser = Depends(require_roles("hospital", "admin"))):
    patients = db.execute(select(Patient)).scalars().all()
    users = db.execute(select(AppUser).order_by(AppUser.role, AppUser.username)).scalars().all()
    tools = db.execute(select(McpTool).order_by(McpTool.category, McpTool.name)).scalars().all()
    multimodal_count = db.execute(select(MultimodalInput.id)).all()
    knowledge_count = db.execute(select(KnowledgeText.id)).all()
    log_count = db.execute(select(ActionLog.id)).all()
    risk_counts: dict[str, int] = {}
    for p in patients:
        risk_counts[p.risk_level or "稳定"] = risk_counts.get(p.risk_level or "稳定", 0) + 1
    focus_count = sum(risk_counts.get(x, 0) for x in ["三级关注", "二级重要", "一级紧急"])
    enabled_tools = [t for t in tools if t.enabled]
    doctor_count = len([u for u in users if "doctor" in [canonical_role(r.role) for r in (u.roles or [])] and u.is_active])
    patient_count = len(patients)
    return {
        "online": online_counts(db),
        "agent_instances": {
            "total": max(4, doctor_count + 4),
            "items": [
                {"name": "诊后随访 Agent", "owner": "患者服务中心", "scope": f"{patient_count} 名患者", "tool_policy": "RAG / 风险评估 / 通知", "status": "运行中"},
                {"name": "医生预警 Agent", "owner": "医务部", "scope": f"{focus_count} 个重点风险", "tool_policy": "AI 分析 / 处置闭环", "status": "运行中"},
                {"name": "纠纷预防 Agent", "owner": "院办风控", "scope": "投诉与高风险信号", "tool_policy": "态势监控 / 干预建议", "status": "运行中"},
                {"name": "数据资产 Agent", "owner": "科研与信息科", "scope": f"{len(knowledge_count)} 份知识文本", "tool_policy": "结构化 / 检索 / 统计", "status": "运行中"},
            ],
        },
        "dispute_risk": {
            "focus_count": focus_count,
            "dimensions": [
                {"name": "一级紧急", "value": risk_counts.get("一级紧急", 0)},
                {"name": "二级重要", "value": risk_counts.get("二级重要", 0)},
                {"name": "三级关注", "value": risk_counts.get("三级关注", 0)},
                {"name": "预防性干预覆盖", "value": f"{round((focus_count / max(patient_count, 1)) * 100)}%"},
            ],
            "intervention": "优先复核一级紧急与二级重要患者，要求医生在处置日志中形成闭环，并对反复升级病例触发人工回访。",
        },
        "finance": {
            "commission_total": patient_count * 860 + len(enabled_tools) * 320,
            "items": [
                {"name": "收入明细估算", "value": f"¥{patient_count * 1200:,}"},
                {"name": "医院抽成汇总", "value": f"¥{patient_count * 860:,}"},
                {"name": "MCP 工具调用成本", "value": f"¥{len(enabled_tools) * 320:,}"},
                {"name": "启用工具数", "value": len(enabled_tools)},
            ],
            "cost_note": "当前 demo 基于患者量与启用工具数估算，生产环境可替换为真实调用账单、科室分摊和结算周期。",
        },
        "data_assets": {
            "total_items": len(multimodal_count) + len(knowledge_count) + len(log_count),
            "items": [
                {"name": "结构化病例", "value": patient_count},
                {"name": "科研知识文本", "value": len(knowledge_count)},
                {"name": "多模态资料", "value": len(multimodal_count)},
                {"name": "论文引用统计", "value": max(12, len(knowledge_count) * 3)},
            ],
            "research_note": "支持按科室、病种、风险等级沉淀结构化样本，供科研数据集管理与论文引用统计使用。",
        },
    }


@app.get("/api/admin/overview")
def admin_overview(db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    patients = db.execute(select(Patient)).scalars().all()
    users = db.execute(select(AppUser).order_by(AppUser.role, AppUser.username)).scalars().all()
    logs = db.execute(select(ActionLog).order_by(ActionLog.created_at.desc(), ActionLog.id.desc()).limit(80)).scalars().all()
    return {
        "online": online_counts(db),
        "patients": [patient_to_out(p).model_dump() for p in patients],
        "users": [user_to_out(u).model_dump() | {"is_active": u.is_active} for u in users],
        "logs": [{"id": l.id, "patient_id": l.patient_id, "title": l.title, "content": l.content, "trace_type": l.trace_type, "created_at": l.created_at} for l in logs],
    }


@app.delete("/api/admin/patients/{patient_id}")
def admin_delete_patient(patient_id: str, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    p = get_patient_or_404(db, patient_id)
    db.delete(p); db.commit()
    return {"status": "ok", "deleted_patient_id": patient_id}


@app.post("/api/admin/patients/bulk-delete")
def admin_bulk_delete_patients(payload: dict[str, Any], db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    raw_ids = payload.get("patient_ids") or []
    if isinstance(raw_ids, str):
        raw_ids = [x.strip() for x in re.split(r"[,，\n]", raw_ids) if x.strip()]
    patient_ids = sorted({str(x).strip() for x in raw_ids if str(x).strip()})
    patient_id_prefix = str(payload.get("patient_id_prefix") or "").strip()
    source = str(payload.get("source") or "").strip()
    diagnosis_label = str(payload.get("diagnosis_label") or "").strip()
    import_job_id = str(payload.get("import_job_id") or "").strip()
    delete_patients = bool(payload.get("delete_patients", True))
    delete_assets = bool(payload.get("delete_assets", True))
    dry_run = bool(payload.get("dry_run", True))

    if not any([patient_ids, patient_id_prefix, source, diagnosis_label, import_job_id]):
        raise HTTPException(status_code=400, detail="请至少提供 patient_ids、patient_id_prefix、source、diagnosis_label 或 import_job_id 中的一项")
    if not dry_run and payload.get("confirm_text") != "DELETE":
        raise HTTPException(status_code=400, detail="批量删除必须传入 confirm_text=DELETE")

    asset_rows: list[dict[str, Any]] = []
    if delete_assets or source or diagnosis_label or import_job_id:
        asset_rows = lancedb_service.find_assets_for_delete(
            patient_id_prefix=patient_id_prefix,
            patient_ids=patient_ids,
            source=source,
            diagnosis_label=diagnosis_label,
            import_job_id=import_job_id,
        )
    asset_patient_ids = sorted({str(x.get("patient_id") or "").strip() for x in asset_rows if str(x.get("patient_id") or "").strip()})

    patient_clauses = []
    if patient_id_prefix:
        patient_clauses.append(Patient.id.ilike(f"{patient_id_prefix}%"))
    lookup_ids = sorted(set(patient_ids) | set(asset_patient_ids))
    if lookup_ids:
        patient_clauses.append(Patient.id.in_(lookup_ids))

    patients = []
    if patient_clauses:
        patients = db.execute(select(Patient).where(or_(*patient_clauses)).order_by(Patient.id)).scalars().all()
    patient_ids_to_delete = [p.id for p in patients]

    response = {
        "dry_run": dry_run,
        "criteria": {
            "patient_id_prefix": patient_id_prefix,
            "patient_ids": patient_ids,
            "source": source,
            "diagnosis_label": diagnosis_label,
            "import_job_id": import_job_id,
            "delete_patients": delete_patients,
            "delete_assets": delete_assets,
        },
        "matched_patients": len(patients),
        "matched_assets": len(asset_rows),
        "sample_patient_ids": patient_ids_to_delete[:30],
        "sample_assets": [
            {
                "id": x.get("id"),
                "short_id": x.get("short_id"),
                "patient_id": x.get("patient_id"),
                "source": x.get("source"),
                "diagnosis_label": x.get("diagnosis_label"),
                "description": x.get("description"),
            }
            for x in asset_rows[:20]
        ],
    }
    if dry_run:
        return response

    delete_files = bool(payload.get("delete_files", False))
    file_delete_result = {"deleted_files": 0, "failed_files": 0, "errors": []}
    if delete_files and asset_rows:
        seen_paths: set[str] = set()
        for asset in asset_rows:
            for key in ("image_path", "thumbnail_path", "file_path"):
                raw_path = str(asset.get(key) or "").strip()
                if not raw_path:
                    continue
                path = raw_path
                if path.startswith("/uploads/"):
                    path = str(UPLOAD_DIR / path.removeprefix("/uploads/"))
                file_path = Path(path)
                try:
                    resolved = file_path.resolve()
                    if resolved in seen_paths:
                        continue
                    seen_paths.add(resolved)
                    if not str(resolved).startswith(str(UPLOAD_DIR.resolve())):
                        continue
                    if resolved.exists() and resolved.is_file():
                        resolved.unlink()
                        file_delete_result["deleted_files"] += 1
                except Exception as exc:
                    file_delete_result["failed_files"] += 1
                    if len(file_delete_result["errors"]) < 10:
                        file_delete_result["errors"].append({"path": raw_path, "error": str(exc)})

    asset_result = {"deleted": 0, "matched": len(asset_rows), "sample_items": response["sample_assets"]}
    if delete_assets:
        asset_result = lancedb_service.delete_assets_by_filters(
            patient_id_prefix=patient_id_prefix,
            patient_ids=patient_ids,
            source=source,
            diagnosis_label=diagnosis_label,
            import_job_id=import_job_id,
            dry_run=False,
        )

    deleted_patients = 0
    if delete_patients and patient_ids_to_delete:
        db.execute(delete(MultimodalInput).where(MultimodalInput.patient_id.in_(patient_ids_to_delete)))
        db.execute(delete(DoctorNote).where(DoctorNote.patient_id.in_(patient_ids_to_delete)))
        db.execute(delete(ChatMessage).where(ChatMessage.patient_id.in_(patient_ids_to_delete)))
        db.execute(delete(ActionLog).where(ActionLog.patient_id.in_(patient_ids_to_delete)))
        linked_users = db.execute(select(AppUser).where(AppUser.patient_id.in_(patient_ids_to_delete))).scalars().all()
        for linked_user in linked_users:
            linked_user.patient_id = None
        db.execute(delete(Patient).where(Patient.id.in_(patient_ids_to_delete)))
        db.commit()
        deleted_patients = len(patient_ids_to_delete)

    return response | {
        "dry_run": False,
        "deleted_patients": deleted_patients,
        "deleted_assets": asset_result.get("deleted", 0),
        "deleted_files": file_delete_result.get("deleted_files", 0),
        "failed_files": file_delete_result.get("failed_files", 0),
        "file_delete_result": file_delete_result,
        "asset_delete_result": asset_result,
    }


@app.patch("/api/admin/patients/{patient_id}")
def admin_update_patient(patient_id: str, payload: dict[str, Any], db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    p = get_patient_or_404(db, patient_id)
    allowed = {"name", "age", "department", "diagnosis", "stage", "risk_level", "symptoms", "medications"}
    for k, v in payload.items():
        if k in allowed:
            setattr(p, k, v)
    db.add(ActionLog(patient_id=patient_id, title="管理员修改患者信息", content=f"{user.display_name} 更新患者档案字段：{', '.join([k for k in payload if k in allowed])}", trace_type="admin_patient_update", payload=payload))
    db.commit(); db.refresh(p)
    return patient_to_out(p)


@app.post("/api/admin/users")
def admin_create_user(payload: dict[str, Any], db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    username = payload.get("username")
    if not username:
        raise HTTPException(status_code=400, detail="username 必填")
    if db.execute(select(AppUser).where(AppUser.username == username)).scalar_one_or_none():
        raise HTTPException(status_code=409, detail="用户名已存在")
    roles = normalize_role_list(payload.get("roles"), payload.get("role"))
    active = canonical_role(payload.get("active_role")) if payload.get("active_role") else roles[0]
    if active not in roles:
        active = roles[0]
    uid = payload.get("id") or f"u_{roles[0]}_{int(time.time())}"
    u = AppUser(id=uid, username=username, password_hash=hash_password(payload.get("password", "123456")), role=roles[0], active_role=active, hospital_id=payload.get("hospital_id"), display_name=payload.get("display_name", username), patient_id=payload.get("patient_id"), department=payload.get("department"), is_active=bool(payload.get("is_active", True)))
    db.add(u)
    db.flush()
    for role in roles:
        db.add(UserRole(user_id=u.id, role=role))
    db.commit(); db.refresh(u)
    return user_to_out(u).model_dump() | {"is_active": u.is_active}


@app.patch("/api/admin/users/{user_id}")
def admin_update_user(user_id: str, payload: dict[str, Any], db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    u = db.get(AppUser, user_id)
    if not u:
        raise HTTPException(status_code=404, detail="用户不存在")
    for k in ["username", "display_name", "patient_id", "department", "hospital_id", "is_active"]:
        if k in payload:
            setattr(u, k, payload[k])
    if "roles" in payload or "role" in payload:
        roles = normalize_role_list(payload.get("roles"), payload.get("role"))
        db.execute(delete(UserRole).where(UserRole.user_id == u.id))
        for role in roles:
            db.add(UserRole(user_id=u.id, role=role))
        u.role = roles[0]
        requested_active = canonical_role(payload.get("active_role")) if payload.get("active_role") else active_role(u)
        u.active_role = requested_active if requested_active in roles else roles[0]
    elif "active_role" in payload:
        roles = get_user_roles(db, u)
        requested_active = canonical_role(payload.get("active_role"))
        if requested_active not in roles:
            raise HTTPException(status_code=400, detail="active_role 不在该用户 roles 中")
        u.active_role = requested_active
    if payload.get("password"):
        u.password_hash = hash_password(payload["password"])
    db.commit(); db.refresh(u)
    return user_to_out(u).model_dump() | {"is_active": u.is_active}


@app.delete("/api/admin/users/{user_id}")
def admin_delete_user(user_id: str, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    u = db.get(AppUser, user_id)
    if not u:
        raise HTTPException(status_code=404, detail="用户不存在")
    db.delete(u); db.commit()
    return {"status": "ok", "deleted_user_id": user_id}


@app.get("/api/admin/lancedb/assets")
def admin_list_lancedb_assets(patient_id: str | None = None, limit: int = 50, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    multimodal_items = db.execute(select(MultimodalInput).order_by(MultimodalInput.id.desc()).limit(200)).scalars().all()
    seeded = lancedb_service.seed_from_multimodal(multimodal_items)
    items = lancedb_service.list_assets(patient_id=patient_id, limit=limit)
    return {"items": items, "seeded": seeded, "lancedb": lancedb_service.info()}


@app.post("/api/admin/lancedb/assets")
def admin_add_lancedb_asset(payload: LanceAssetCreate, current_user: AppUser = Depends(require_roles("admin", "hospital", "doctor", "researcher"))):
    item = lancedb_service.add_asset(
        patient_id=payload.patient_id,
        owner_user_id=str(current_user.id),
        source_role=active_role(current_user),
        data_type=payload.data_type,
        title=payload.title,
        content=payload.content or "",
        file_path=payload.file_path or "",
        original_filename=payload.original_filename or "",
        parse_status=payload.parse_status or "parsed",
        risk_level=payload.risk_level or "unknown",
        tags=payload.tags or [],
        meta_json=payload.meta_json or "{}",
    )
    return {"item": item, "lancedb": lancedb_service.info()}


@app.delete("/api/admin/lancedb/assets/{asset_id}")
def admin_delete_lancedb_asset(asset_id: str, user: AppUser = Depends(require_roles("admin", "hospital"))):
    return lancedb_service.delete_asset(asset_id)


@app.get("/api/admin/embedding-map/table")
def admin_table_embedding_map(
    vector_field: str = "image_vector",
    limit: int = 500,
    scope: str = "table",
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    return embedding_map_service.build_table_embedding_map(
        vector_field=vector_field,
        limit=limit,
        current_rows=None,
        fallback_vector_fields=["multimodal_vector", "vector"],
    )


@app.post("/api/admin/embedding-map/table")
def admin_table_embedding_map_post(
    payload: dict[str, Any],
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    return embedding_map_service.build_table_embedding_map(
        vector_field=str(payload.get("vector_field") or "image_vector"),
        limit=int(payload.get("limit") or 500),
        current_rows=payload.get("current_rows") or None,
        fallback_vector_fields=["multimodal_vector", "vector"],
    )


def _asset_embedding_text(row: dict[str, Any]) -> str:
    keys = ("description", "content", "parsed_text", "diagnosis_label", "risk_level", "localization", "original_filename", "lesion_id", "image_id")
    return " ".join(str(row.get(k) or "") for k in keys).strip()


def _asset_meta_with_vectors(
    row: dict[str, Any],
    image_vector: list[float],
    text_vector: list[float],
    multimodal_vector: list[float],
    error: str = "",
) -> str:
    try:
        meta = json.loads(str(row.get("meta_json") or "{}"))
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    modal_vectors = meta.get("modal_vectors") if isinstance(meta.get("modal_vectors"), dict) else {}
    if image_vector:
        modal_vectors["image_vector"] = image_vector
    if text_vector:
        modal_vectors["text_vector"] = text_vector
    if multimodal_vector:
        modal_vectors["multimodal_vector"] = multimodal_vector
    meta["modal_vectors"] = modal_vectors
    if error:
        meta["embedding_error"] = error
    else:
        meta.pop("embedding_error", None)
    return json.dumps(meta, ensure_ascii=False)


def _update_asset_embedding_patch(
    row: dict[str, Any],
    status: str,
    vector: list[float] | None = None,
    model: str = "",
    meta_json: str | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    patch: dict[str, Any] = {"embedding_status": status}
    if vector is not None:
        patch["vector"] = vector
        patch["embedding_preview"] = make_embedding_preview(vector) if vector else []
    if model:
        patch["embedding_model"] = model
    if meta_json is not None:
        patch["meta_json"] = meta_json
    if not persist:
        return dict(row) | patch
    result = lancedb_service.update_asset_media(str(row.get("id")), patch)
    return result.get("item") or row


def repair_image_asset_embedding(row: dict[str, Any], force: bool = False, persist: bool = True) -> tuple[str, dict[str, Any], str]:
    current_vector, _, _, _ = row_vector_with_field(row, "image_vector", fallback_vector_fields=["multimodal_vector", "vector"])
    if current_vector and not force:
        return "skipped_ready", row, ""
    image_path = local_upload_path(str(row.get("image_path") or row.get("file_path") or ""))
    if not image_path or not image_path.exists():
        meta_json = _asset_meta_with_vectors(row, [], [], [], "image file not found")
        updated = _update_asset_embedding_patch(row, "missing_file", [], "", meta_json, persist=persist)
        return "skipped_no_file", updated, "image file not found"
    try:
        image_vector, image_model = embed_image(str(image_path))
        text = _asset_embedding_text(row)
        text_vector: list[float] = []
        text_model = ""
        if text:
            text_vector, text_model = embed_text(text)
        multimodal_vector = fuse_vectors([image_vector, text_vector]) if text_vector else image_vector
        vector = multimodal_vector or image_vector
        if not is_valid_vector(vector):
            raise ValueError("generated vector is invalid")
        model = "+".join(x for x in [image_model, text_model] if x)
        meta_json = _asset_meta_with_vectors(row, image_vector, text_vector, multimodal_vector, "")
        updated = _update_asset_embedding_patch(row, "ready" if model != "deterministic-fallback" else "fallback_ready", vector, model, meta_json, persist=persist)
        return "updated", updated, ""
    except Exception as exc:
        meta_json = _asset_meta_with_vectors(row, [], [], [], str(exc))
        updated = _update_asset_embedding_patch(row, "embedding_failed", [], "", meta_json, persist=persist)
        return "failed", updated, str(exc)


@app.get("/api/admin/multimodal/assets")
def list_admin_multimodal_assets(
    page: int = 1,
    page_size: int = 50,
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
    department: str | None = None,
    include_multimodal_inputs: bool = False,
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    page = max(1, int(page or 1))
    page_size = max(1, min(int(page_size or 50), 500))
    offset = (page - 1) * page_size
    seeded = 0
    if include_multimodal_inputs:
        multimodal_items = db.execute(select(MultimodalInput).order_by(MultimodalInput.id.desc()).limit(200)).scalars().all()
        seeded = lancedb_service.seed_from_multimodal(multimodal_items)
    filters = {
        "patient_id": patient_id,
        "data_type": data_type,
        "risk_level": risk_level,
        "diagnosis_label": diagnosis_label,
        "source": source,
        "embedding_status": embedding_status,
        "jag_decision": jag_decision,
        "keyword": keyword,
        "sex": sex,
        "localization": localization,
        "age_min": age_min,
        "age_max": age_max,
        "department": department,
        "include_multimodal_inputs": include_multimodal_inputs,
    }
    rows = lancedb_service._filtered_rows(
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
    if department:
        dept_patient_ids = set(db.execute(select(Patient.id).where(Patient.department == department)).scalars().all())
        rows = [row for row in rows if str(row.get("patient_id") or "") in dept_patient_ids]
    total = len(rows)
    items = rows[offset:offset + page_size]
    stats = lancedb_service.stats_from_rows(rows)
    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "items": [public_asset(x) for x in items],
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "stats": stats,
        "seeded": seeded,
    }


@app.post("/api/admin/multimodal/fix-missing-embeddings")
def fix_missing_embeddings(
    patient_id: str | None = None,
    diagnosis_label: str | None = None,
    source: str | None = None,
    import_job_id: str | None = None,
    limit: int = 500,
    force: bool = False,
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    rows = lancedb_service._filtered_rows(
        patient_id=patient_id,
        diagnosis_label=diagnosis_label,
        source=source,
        max_rows=20000,
        include_multimodal_inputs=False,
    )
    if import_job_id:
        rows = [row for row in rows if str(row.get("import_job_id") or "") == str(import_job_id)]
    image_rows = [row for row in rows if _query_image_is_candidate(row)]
    image_rows = image_rows[: max(1, min(int(limit or 500), 2000))]
    stats = {
        "success": True,
        "matched": len(image_rows),
        "updated": 0,
        "skipped_ready": 0,
        "skipped_no_file": 0,
        "failed": 0,
        "errors": [],
    }
    for row in image_rows:
        status, _, error = repair_image_asset_embedding(row, force=force)
        if status == "updated":
            stats["updated"] += 1
        elif status == "skipped_ready":
            stats["skipped_ready"] += 1
        elif status == "skipped_no_file":
            stats["skipped_no_file"] += 1
            stats["errors"].append({"id": row.get("id"), "patient_id": row.get("patient_id"), "lesion_id": row.get("lesion_id"), "diagnosis_label": row.get("diagnosis_label"), "reason": error})
        else:
            stats["failed"] += 1
            stats["errors"].append({"id": row.get("id"), "patient_id": row.get("patient_id"), "lesion_id": row.get("lesion_id"), "diagnosis_label": row.get("diagnosis_label"), "reason": error})
    return stats


@app.delete("/api/admin/multimodal/assets/{asset_id}")
def delete_admin_multimodal_asset(asset_id: str, user: AppUser = Depends(require_roles("admin", "hospital"))):
    return lancedb_service.delete_asset(asset_id)


@app.patch("/api/admin/multimodal/assets/{asset_id}")
def update_admin_multimodal_asset(asset_id: str, payload: dict[str, Any], user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    description = str(payload.get("description") or "").strip()
    if not description:
        raise HTTPException(status_code=400, detail="description 不能为空")
    result = lancedb_service.update_asset_fields(asset_id, {"description": description, "title": description})
    if not result.get("updated"):
        raise HTTPException(status_code=404, detail="资产不存在")
    return {"updated": True, "item": public_asset(result.get("item") or {})}


def _modal_vectors_from_asset(asset: dict[str, Any]) -> dict[str, list[float]]:
    try:
        meta = json.loads(str(asset.get("meta_json") or "{}"))
    except Exception:
        meta = {}
    modal_vectors = meta.get("modal_vectors") if isinstance(meta, dict) else {}
    return modal_vectors if isinstance(modal_vectors, dict) else {}


def _merge_asset_meta(asset: dict[str, Any], modal_vectors: dict[str, list[float]]) -> str:
    try:
        meta = json.loads(str(asset.get("meta_json") or "{}"))
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta["modal_vectors"] = modal_vectors
    return json.dumps(meta, ensure_ascii=False)


def _asset_modal_vectors(asset: dict[str, Any], media_type: str, new_vector: list[float]) -> tuple[dict[str, list[float]], list[float], dict[str, object]]:
    normalized = normalize_metadata(asset)
    modal_vectors = _modal_vectors_from_asset(asset)
    for field in ["image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"]:
        value = normalized.get(field)
        if isinstance(value, list) and value:
            modal_vectors.setdefault(field, [float(x or 0.0) for x in value])
    modal_vectors[f"{media_type}_vector"] = [float(x or 0.0) for x in new_vector]
    fused, fusion_info = multimodal_embedding_service.fuse_multimodal_vectors(
        image_vector=modal_vectors.get("image_vector"),
        text_vector=modal_vectors.get("text_vector"),
        audio_vector=modal_vectors.get("audio_vector"),
        video_vector=modal_vectors.get("video_vector"),
    )
    if fused:
        modal_vectors["multimodal_vector"] = fused
    else:
        fused = modal_vectors.get("multimodal_vector") or modal_vectors[f"{media_type}_vector"]
        if fused:
            modal_vectors["multimodal_vector"] = fused
    return modal_vectors, fused, fusion_info


def _save_asset_media_file(asset: dict[str, Any], media_type: str, upload: UploadFile) -> tuple[Path, str]:
    ext = Path(upload.filename or "").suffix.lower()
    allowed = MEDIA_UPLOAD_VIDEO_EXT if media_type == "video" else MEDIA_UPLOAD_AUDIO_EXT
    if ext not in allowed:
        raise HTTPException(status_code=400, detail="上传失败，请检查文件格式和大小。")
    target_dir = (VIDEO_DIR if media_type == "video" else AUDIO_DIR) / make_safe_filename(str(asset.get("patient_id") or "unknown"))
    target_dir.mkdir(parents=True, exist_ok=True)
    image_id = make_safe_filename(str(asset.get("image_id") or asset.get("short_id") or asset.get("id") or "asset"))
    target = target_dir / f"{image_id}_{media_type}_{int(time.time())}{ext}"
    with target.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return target, public_upload_path(target)


def upload_asset_media(asset_id: str, media_type: str, file: UploadFile) -> dict[str, Any]:
    asset = lancedb_service.get_asset(asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="资产不存在")
    target, public_path = _save_asset_media_file(asset, media_type, file)
    if media_type == "video":
        vector, model = multimodal_embedding_service.embed_video(str(target))
        title_frame_path = extract_video_frame(target, FRAME_DIR / make_safe_filename(str(asset.get("patient_id") or "unknown")))
        media_fields = {"video_path": public_path, "title_frame_path": title_frame_path or asset.get("title_frame_path") or ""}
    else:
        vector, model = multimodal_embedding_service.embed_audio(str(target))
        media_fields = {"audio_path": public_path, "audio_wave": make_audio_wave_preview(str(target))}
    modal_vectors, fused, warning = _asset_modal_vectors(asset, media_type, vector)
    patch = {
        **media_fields,
        "vector": fused,
        "embedding_preview": make_embedding_preview(fused),
        "embedding_model": model,
        "embedding_status": "fallback_ready" if model.startswith("deterministic") else "ready",
        "meta_json": _merge_asset_meta(asset, modal_vectors),
        "modality_confidence": max(float(asset.get("modality_confidence") or 0.5), modality_confidence_for(media_type)),
    }
    result = lancedb_service.update_asset_media(asset_id, patch)
    if not result.get("updated"):
        raise HTTPException(status_code=404, detail="资产不存在")
    STABLE_SEARCH_CACHE.clear()
    STABLE_SEARCH_CACHE_META.clear()
    item = normalize_metadata(result.get("item") or {})
    return {"updated": True, "media_type": media_type, "path": public_path, "warning": warning, "item": public_asset(item)}


@app.post("/api/admin/multimodal-assets/{record_id}/video")
def upload_admin_asset_video(record_id: str, file: UploadFile = File(...), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    return upload_asset_media(record_id, "video", file)


@app.post("/api/admin/multimodal-assets/{record_id}/audio")
def upload_admin_asset_audio(record_id: str, file: UploadFile = File(...), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    return upload_asset_media(record_id, "audio", file)


QUERY_IMAGE_ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _query_image_is_candidate(row: dict[str, Any]) -> bool:
    dtype = str(row.get("data_type") or row.get("modality") or "").strip().lower()
    return dtype == "image" or bool(row.get("image_path") or row.get("thumbnail_path") or row.get("title_frame_path"))


def asset_embedding_ready_for_retrieval(row: dict[str, Any]) -> bool:
    status = str(row.get("embedding_status") or "").strip().lower()
    return status in {"ready", "fallback_ready", "completed"}


def row_display_name(row: dict[str, Any]) -> str:
    return str(row.get("name") or metadata_name_from_meta(row.get("meta_json"), str(row.get("patient_id") or "")) or "").strip()


def normalize_person_name(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip()).lower()


def detect_name_filter(rows: list[dict[str, Any]], query: str) -> str:
    raw = str(query or "").strip()
    normalized_query = normalize_person_name(raw)
    if not normalized_query:
        return ""
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        name = row_display_name(row)
        key = normalize_person_name(name)
        if len(key) < 2 or key in seen:
            continue
        seen.add(key)
        names.append(name)
    for name in names:
        if normalize_person_name(name) == normalized_query:
            return name
    for name in names:
        key = normalize_person_name(name)
        if key and key in normalized_query:
            return name
    return ""


def _query_image_matches_filters(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    if filters.get("sex"):
        expected = str(filters.get("sex") or "").strip().lower()
        actual = str(row.get("sex") or "").strip().lower()
        if expected == "unknown":
            if actual not in {"", "-", "unknown"}:
                return False
        elif actual != expected:
            return False
    age = _threshold_jag_int(row.get("age"))
    if filters.get("age_gte") is not None and (age is None or age < int(filters["age_gte"])):
        return False
    if filters.get("age_lte") is not None and (age is None or age > int(filters["age_lte"])):
        return False
    if filters.get("localization"):
        if normalize_localization(row.get("localization")) != normalize_localization(filters.get("localization")):
            return False
    if filters.get("diagnosis_label"):
        if str(row.get("diagnosis_label") or "").strip().lower() != str(filters.get("diagnosis_label") or "").strip().lower():
            return False
    if filters.get("risk_level"):
        if str(row.get("risk_level") or "").strip().lower() != str(filters.get("risk_level") or "").strip().lower():
            return False
    if filters.get("name"):
        expected_name = normalize_person_name(filters.get("name"))
        actual_name = normalize_person_name(row_display_name(row))
        if actual_name != expected_name:
            return False
    return True


def _query_image_anchor_diagnosis(rows: list[dict[str, Any]], anchor_patient_id: str | None) -> tuple[str | None, str | None]:
    anchor = str(anchor_patient_id or "").strip()
    if not anchor:
        return None, None
    for row in rows:
        if str(row.get("patient_id") or "").strip().lower() == anchor.lower():
            label = str(row.get("diagnosis_label") or "").strip()
            if label:
                return label, None
    return None, f"anchor_patient_id={anchor} 未找到可继承的 diagnosis_label，未强制同诊断过滤。"


def _query_image_result_item(row: dict[str, Any], similarity_score: float, jag_score: float, final_score: float, jag_decision: str, jag_detail: dict[str, Any], vector_field_used: str, used_vector_fallback: bool) -> dict[str, Any]:
    item = public_asset(row)
    return {
        "id": item.get("id"),
        "short_id": item.get("short_id"),
        "patient_id": item.get("patient_id"),
        "name": item.get("name"),
        "lesion_id": item.get("lesion_id"),
        "image_id": item.get("image_id"),
        "diagnosis_label": item.get("diagnosis_label"),
        "age": item.get("age"),
        "sex": item.get("sex"),
        "localization": item.get("localization"),
        "risk_level": item.get("risk_level"),
        "risk_score": item.get("risk_score"),
        "data_type": item.get("data_type"),
        "image_path": item.get("image_path"),
        "thumbnail_path": item.get("thumbnail_path"),
        "title_frame_path": item.get("title_frame_path"),
        "original_filename": item.get("original_filename"),
        "description": item.get("description") or item.get("title"),
        "source": item.get("source"),
        "embedding_status": item.get("embedding_status"),
        "similarity_score": round(float(similarity_score), 6),
        "jag_score": round(float(jag_score), 6),
        "final_score": round(float(final_score), 6),
        "score": round(float(final_score), 6),
        "jag_decision": jag_decision,
        "jag_passed": jag_decision == "pass_threshold",
        "matched_conditions": jag_detail.get("matched_conditions") or [],
        "failed_conditions": jag_detail.get("failed_conditions") or [],
        "missing_conditions": jag_detail.get("missing_conditions") or [],
        "vector_field_used": vector_field_used,
        "used_vector_fallback": used_vector_fallback,
    }


@app.post("/api/admin/multimodal/query-image-only")
async def admin_query_image_only(
    file: UploadFile = File(...),
    top_k: int = Form(5),
    embedding_model: str | None = Form(None),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher", "doctor")),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in QUERY_IMAGE_ALLOWED_EXT:
        raise HTTPException(status_code=400, detail="仅支持 jpg/jpeg/png/webp/bmp/tif/tiff 图片")
    tmp_path: Path | None = None
    try:
        suffix = ext or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)
        try:
            query_vector, used_model = embed_image(str(tmp_path))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"查询图片 embedding 生成失败：{exc}")
        if not is_valid_vector(query_vector):
            raise HTTPException(status_code=400, detail="查询图片 embedding 无效")

        top = max(1, min(int(top_k or 5), 50))
        raw_rows = [normalize_metadata(row) for row in lancedb_service._load_query_rows(max_rows=20000)]
        image_rows = [row for row in raw_rows if _query_image_is_candidate(row) and asset_embedding_ready_for_retrieval(row)]

        scored: list[dict[str, Any]] = []
        skipped_no_vector = 0
        skipped_invalid_vector = 0
        for row in image_rows:
            try:
                candidate_vector, actual_field, used_fallback, reason = row_vector_with_field(
                    row,
                    "image_vector",
                    fallback_vector_fields=[],
                )
                if not candidate_vector:
                    if reason == "missing_vector":
                        skipped_no_vector += 1
                    else:
                        skipped_invalid_vector += 1
                    continue
                if len(candidate_vector) != len(query_vector):
                    skipped_invalid_vector += 1
                    continue
                similarity_score = cosine_similarity(query_vector, candidate_vector)
                item = public_asset(row)
                scored.append({
                    "id": item.get("id"),
                    "short_id": item.get("short_id"),
                    "name": item.get("name"),
                    "patient_id": item.get("patient_id"),
                    "lesion_id": item.get("lesion_id"),
                    "image_id": item.get("image_id"),
                    "diagnosis_label": item.get("diagnosis_label"),
                    "age": item.get("age"),
                    "sex": item.get("sex"),
                    "localization": item.get("localization"),
                    "risk_level": item.get("risk_level"),
                    "risk_score": item.get("risk_score"),
                    "data_type": item.get("data_type") or "image",
                    "image_path": item.get("image_path"),
                    "thumbnail_path": item.get("thumbnail_path"),
                    "title_frame_path": item.get("title_frame_path"),
                    "original_filename": item.get("original_filename"),
                    "description": item.get("description") or item.get("title"),
                    "embedding_status": item.get("embedding_status") or "ready",
                    "vector_field_used": actual_field or "image_vector",
                    "used_vector_fallback": bool(used_fallback),
                    "similarity_score": round(float(similarity_score), 6),
                    "score": round(float(similarity_score), 6),
                    "query_mode": "image_only",
                    "image_only": True,
                })
            except Exception:
                skipped_invalid_vector += 1
                continue

        scored.sort(key=lambda item: float(item.get("similarity_score") or 0.0), reverse=True)
        results = scored[:top]
        high_risk = sum(1 for item in results if item.get("risk_level") in {"high", "二级重要", "一级紧急"})
        return {
            "success": True,
            "query_mode": "image_only",
            "stored": False,
            "embedding_model": embedding_model or used_model,
            "candidate_count": len(image_rows),
            "scored_count": len(scored),
            "returned_count": len(results),
            "top_k": top,
            "results": results,
            "stats": {
                "total": len(results),
                "image": len(results),
                "embedding_ready": len(scored),
                "jag_pass": 0,
                "high_risk": high_risk,
                "skipped_no_vector": skipped_no_vector,
                "skipped_invalid_vector": skipped_invalid_vector,
            },
            "skipped_no_vector": skipped_no_vector,
            "skipped_invalid_vector": skipped_invalid_vector,
            "warning": "没有可用 image_vector，建议先运行“修复 no vector”。" if not scored else None,
        }
    finally:
        try:
            file.file.close()
        except Exception:
            pass
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


@app.post("/api/admin/multimodal/query-image-vector")
async def admin_query_image_vector(
    file: UploadFile = File(...),
    top_k: int = Form(3),
    sex: str | None = Form(None),
    age_min: int | None = Form(None),
    age_max: int | None = Form(None),
    localization: str | None = Form(None),
    diagnosis_label: str | None = Form(None),
    risk_level: str | None = Form(None),
    jag_threshold: float = Form(0.55),
    anchor_patient_id: str | None = Form(None),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in QUERY_IMAGE_ALLOWED_EXT:
        raise HTTPException(status_code=400, detail="仅支持 jpg/jpeg/png/webp/bmp/tif/tiff 图片")
    tmp_path: Path | None = None
    try:
        suffix = ext or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)
        try:
            query_vector, embedding_model = embed_image(str(tmp_path))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"查询图片 embedding 生成失败：{exc}")

        top = max(1, min(int(top_k or 3), 50))
        threshold = min(max(float(jag_threshold or 0.55), 0.0), 1.0)
        raw_rows = [normalize_metadata(row) for row in lancedb_service._load_query_rows(max_rows=20000)]
        image_rows = [row for row in raw_rows if _query_image_is_candidate(row) and asset_embedding_ready_for_retrieval(row)]
        anchor_label, warning = _query_image_anchor_diagnosis(image_rows, anchor_patient_id)
        effective_diagnosis = (diagnosis_label or "").strip() or (anchor_label or "")
        filters = {
            "sex": (sex or "").strip() or None,
            "age_gte": age_min,
            "age_lte": age_max,
            "localization": (localization or "").strip() or None,
            "diagnosis_label": effective_diagnosis or None,
            "risk_level": (risk_level or "").strip() or None,
        }
        filters = {k: v for k, v in filters.items() if v not in (None, "")}
        filtered_rows = [row for row in image_rows if _query_image_matches_filters(row, filters)]
        scored: list[dict[str, Any]] = []
        skipped_no_vector = 0
        skipped_invalid_vector = 0
        for row in filtered_rows:
            try:
                candidate_vector, actual_field, used_fallback, reason = row_vector_with_field(row, "image_vector", fallback_vector_fields=["multimodal_vector", "vector"])
                if not candidate_vector:
                    if reason == "missing_vector":
                        skipped_no_vector += 1
                    else:
                        skipped_invalid_vector += 1
                    continue
                if len(candidate_vector) != len(query_vector):
                    skipped_invalid_vector += 1
                    continue
                similarity_score = cosine_similarity(query_vector, candidate_vector)
                jag_detail = compute_jag_score(row, filters)
                jag_score = float(jag_detail.get("jag_score") or 0.0)
                final_score = 0.75 * similarity_score + 0.25 * jag_score
                jag_decision = "pass_threshold" if jag_score >= threshold else "below_threshold"
                scored.append(_query_image_result_item(row, similarity_score, jag_score, final_score, jag_decision, jag_detail, actual_field, used_fallback))
            except Exception:
                continue
        scored.sort(key=lambda item: (
            1 if item.get("jag_decision") == "pass_threshold" else 0,
            float(item.get("final_score") or 0.0),
            float(item.get("similarity_score") or 0.0),
        ), reverse=True)
        results = scored[:top]
        jag_pass = sum(1 for item in scored if item.get("jag_decision") == "pass_threshold")
        high_risk = sum(1 for item in results if item.get("risk_level") in {"high", "二级重要", "一级紧急"})
        return {
            "success": True,
            "query_mode": "ephemeral_image_vector_query",
            "stored": False,
            "embedding_model": embedding_model,
            "filters": filters,
            "anchor_patient_id": (anchor_patient_id or "").strip() or None,
            "anchor_diagnosis_label": anchor_label,
            "candidate_count": len(image_rows),
            "filtered_count": len(filtered_rows),
            "scored_count": len(scored),
            "returned_count": len(results),
            "warning": warning,
            "results": results,
            "stats": {
                "total": len(results),
                "image": len(results),
                "embedding_ready": len(scored),
                "jag_pass": jag_pass,
                "high_risk": high_risk,
                "skipped_no_vector": skipped_no_vector,
                "skipped_invalid_vector": skipped_invalid_vector,
            },
            "skipped_no_vector": skipped_no_vector,
            "skipped_invalid_vector": skipped_invalid_vector,
            "warning": warning or ("没有可用向量，建议先运行“修复 no vector”。" if not scored else None),
        }
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


CHAT_VECTOR_DEFAULT_QUERY = "根据上传图片查找最相似病例"


def _chat_vector_plan_dict(plan: SearchPlan, query: str, top_k_fallback: int = 5) -> dict[str, Any]:
    data = plan.dict() if hasattr(plan, "dict") else dict(plan)
    data["intent"] = "similar_case_search" if re.search(r"相似|最像|similar|为例", query or "", re.I) else data.get("intent", "semantic_search")
    data["top_k"] = max(1, min(int(data.get("top_k") or top_k_fallback or 5), 50))
    data["use_threshold_jag"] = True
    return data


def parse_chat_vector_query(query: str, top_k_fallback: int = 5) -> dict[str, Any]:
    raw_query = (query or "").strip()
    try:
        plan = fallback_plan(raw_query, top_k_fallback or 5)
        data = _chat_vector_plan_dict(plan, raw_query, top_k_fallback)
    except Exception:
        data = {
            "intent": "similar_case_search",
            "original_query": raw_query,
            "rewritten_query": _strip_top_k(raw_query) or raw_query,
            "anchor": None,
            "filters": {},
            "top_k": top_k_fallback or 5,
            "use_threshold_jag": True,
        }
    filters = dict(data.get("filters") or {})
    if "age_min" in filters and "age_gte" not in filters:
        filters["age_gte"] = filters.pop("age_min")
    if "age_max" in filters and "age_lte" not in filters:
        filters["age_lte"] = filters.pop("age_max")
    text_lower = raw_query.lower()
    risk_aliases = [
        ("一级紧急", ["一级紧急", "紧急"]),
        ("二级重要", ["二级重要"]),
        ("三级关注", ["三级关注"]),
        ("稳定", ["稳定", "低风险", "low risk"]),
        ("high", ["高风险", "high-risk", "high risk"]),
        ("medium", ["中风险", "medium risk"]),
    ]
    for canonical, words in risk_aliases:
        if any(word in text_lower for word in words):
            filters["risk_level"] = canonical
            break
    data["filters"] = {k: v for k, v in filters.items() if v not in (None, "")}
    data["rewritten_query"] = data.get("rewritten_query") or _strip_top_k(raw_query) or raw_query
    data["explanation"] = data.get("explanation") or "自然语言已解析为医学过滤条件，并结合 Threshold JAG 与相似度排序。"
    return data


def _chat_vector_anchor_ref(plan: dict[str, Any]) -> dict[str, Any] | None:
    anchor = plan.get("anchor")
    if not anchor:
        return None
    if hasattr(anchor, "dict"):
        return anchor.dict()
    if isinstance(anchor, dict):
        return anchor
    return None


def _chat_vector_anchor_patient_id(plan: dict[str, Any]) -> str | None:
    anchor = _chat_vector_anchor_ref(plan)
    if anchor and anchor.get("ref_type") == "patient_id":
        return str(anchor.get("raw_value") or "").strip() or None
    return None


def _chat_vector_find_anchor(rows: list[dict[str, Any]], anchor_patient_id: str | None) -> dict[str, Any] | None:
    anchor = str(anchor_patient_id or "").strip().lower()
    if not anchor:
        return None
    matches = [row for row in rows if str(row.get("patient_id") or "").strip().lower() == anchor]
    image_matches = [row for row in matches if _query_image_is_candidate(row)]
    with_label = [row for row in image_matches if str(row.get("diagnosis_label") or "").strip()]
    return (with_label or image_matches or matches or [None])[0]


def _chat_vector_missing_counts(rows: list[dict[str, Any]], filters: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    field_map = {"age_gte": "age", "age_lte": "age", "sex": "sex", "localization": "localization", "diagnosis_label": "diagnosis_label", "risk_level": "risk_level"}
    for key, field in field_map.items():
        if key not in filters:
            continue
        counts[field] = sum(1 for row in rows if row.get(field) in (None, "", "-", "unknown"))
    return counts


def _chat_vector_query_text(original_query: str, rewritten_query: str, has_file: bool) -> str:
    text = (rewritten_query or original_query or "").strip()
    if has_file and text == CHAT_VECTOR_DEFAULT_QUERY:
        return ""
    return text


@app.post("/api/admin/multimodal/chat-vector-search")
async def admin_chat_vector_search(
    query: str = Form(...),
    file: UploadFile | None = File(None),
    top_k: int | None = Form(None),
    jag_threshold: float | None = Form(None),
    vector_weight: float = Form(0.75),
    jag_weight: float = Form(0.25),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher", "doctor")),
):
    original_query = (query or "").strip()
    if not original_query and not file:
        raise HTTPException(status_code=400, detail="无法生成检索向量，请输入自然语言、上传图片或提供有效 anchor 病例。")
    plan = parse_chat_vector_query(original_query, top_k or 5)
    parsed_top_k = max(1, min(int(plan.get("top_k") or top_k or 5), 50))
    raw_rows = [normalize_metadata(row) for row in lancedb_service._load_query_rows(max_rows=20000)]
    image_rows = [row for row in raw_rows if _query_image_is_candidate(row) and asset_embedding_ready_for_retrieval(row)]
    anchor_patient_id = _chat_vector_anchor_patient_id(plan)
    anchor_record = _chat_vector_find_anchor(image_rows, anchor_patient_id)
    filters = dict(plan.get("filters") or {})
    name_filter = detect_name_filter(image_rows, original_query)
    if name_filter and not filters.get("name"):
        filters["name"] = name_filter
        plan["filters"] = filters
        plan["intent"] = "name_lookup"
        plan["explanation"] = ((plan.get("explanation") or "") + " 已识别为姓名精确检索。").strip()
    anchor_diagnosis_label = str((anchor_record or {}).get("diagnosis_label") or "").strip() or None
    warning = None
    if anchor_patient_id and not filters.get("diagnosis_label"):
        if anchor_diagnosis_label:
            filters["diagnosis_label"] = anchor_diagnosis_label
            plan["filters"] = filters
            plan["explanation"] = ((plan.get("explanation") or "") + " 已根据 anchor_patient_id 自动继承诊断过滤条件。").strip()
        else:
            warning = "未找到 anchor 的诊断标签，已按其他条件检索。"
    has_file = file is not None and bool(file.filename)
    query_text = _chat_vector_query_text(original_query, str(plan.get("rewritten_query") or ""), has_file)
    query_vector: list[float] = []
    embedding_model = ""
    tmp_path: Path | None = None
    try:
        if has_file:
            ext = Path(file.filename or "").suffix.lower()
            if ext not in QUERY_IMAGE_ALLOWED_EXT:
                raise HTTPException(status_code=400, detail="仅支持 jpg/jpeg/png/webp/bmp/tif/tiff 图片")
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext or ".jpg") as tmp:
                shutil.copyfileobj(file.file, tmp)
                tmp_path = Path(tmp.name)
            image_vector, image_model = embed_image(str(tmp_path))
            if query_text:
                text_vector, text_model = embed_text(query_text)
                query_vector = fuse_vectors([image_vector, text_vector])
                query_mode = "text_image_hybrid"
                embedding_model = f"{image_model}+{text_model}"
            else:
                query_vector = image_vector
                query_mode = "image_only"
                embedding_model = image_model
        elif anchor_record:
            query_vector, anchor_field, _, _ = row_vector_with_field(anchor_record, "image_vector", fallback_vector_fields=["multimodal_vector", "vector"])
            query_mode = "anchor_vector"
            embedding_model = str(anchor_record.get("embedding_model") or anchor_field or "anchor_vector")
        elif query_text or original_query:
            query_vector, text_model = embed_text(query_text or original_query)
            query_mode = "text_only"
            embedding_model = text_model
        else:
            query_mode = "text_only"
        if not query_vector:
            raise HTTPException(status_code=400, detail="无法生成检索向量，请输入自然语言、上传图片或提供有效 anchor 病例。")
        hard_filters = {k: filters.get(k) for k in ["sex", "age_gte", "age_lte", "localization", "diagnosis_label", "risk_level", "name"] if filters.get(k) not in (None, "")}
        missing_counts = _chat_vector_missing_counts(image_rows, hard_filters)
        filtered_rows = [row for row in image_rows if _query_image_matches_filters(row, hard_filters)]
        threshold = dynamic_jag_threshold(hard_filters, jag_threshold)
        vw = max(0.0, float(vector_weight or 0.75))
        jw = max(0.0, float(jag_weight or 0.25))
        weight_sum = vw + jw
        if weight_sum <= 0:
            vw, jw, weight_sum = 0.75, 0.25, 1.0
        scored: list[dict[str, Any]] = []
        skipped_no_vector = 0
        skipped_invalid_vector = 0
        for row in filtered_rows:
            if anchor_record and row.get("id") == anchor_record.get("id"):
                continue
            try:
                candidate_vector, actual_field, used_fallback, reason = row_vector_with_field(row, "image_vector", fallback_vector_fields=["multimodal_vector", "vector"])
                if not candidate_vector:
                    if reason == "missing_vector":
                        skipped_no_vector += 1
                    else:
                        skipped_invalid_vector += 1
                    continue
                if len(candidate_vector) != len(query_vector):
                    skipped_invalid_vector += 1
                    continue
                similarity_score = cosine_similarity(query_vector, candidate_vector)
                jag_detail = compute_jag_score(row, hard_filters)
                jag_score = float(jag_detail.get("jag_score") or 0.0)
                final_score = (vw * similarity_score + jw * jag_score) / weight_sum
                jag_decision = "pass_threshold" if jag_score >= threshold else "below_threshold"
                scored.append(_query_image_result_item(row, similarity_score, jag_score, final_score, jag_decision, jag_detail, actual_field, used_fallback))
            except Exception:
                continue
        scored.sort(key=lambda item: (
            1 if item.get("jag_decision") == "pass_threshold" else 0,
            float(item.get("final_score") or 0.0),
            float(item.get("similarity_score") or 0.0),
        ), reverse=True)
        results = scored[:parsed_top_k]
        jag_pass = sum(1 for item in scored if item.get("jag_decision") == "pass_threshold")
        stats = {
            "total": len(results),
            "image": len(results),
            "embedding_ready": len(scored),
            "jag_pass": jag_pass,
            "high_risk": sum(1 for item in results if item.get("risk_level") in {"high", "二级重要", "一级紧急"}),
            "skipped_no_vector": skipped_no_vector,
            "skipped_invalid_vector": skipped_invalid_vector,
        }
        if missing_counts:
            plan["missing_counts"] = missing_counts
        return {
            "success": True,
            "mode": "chat_vector_search",
            "query_mode": query_mode,
            "stored": False,
            "original_query": original_query,
            "rewritten_query": plan.get("rewritten_query") or query_text or original_query,
            "plan": {**plan, "query_mode": query_mode, "top_k": parsed_top_k, "anchor_patient_id": anchor_patient_id, "anchor_diagnosis_label": anchor_diagnosis_label},
            "filters": hard_filters,
            "anchor": {"patient_id": anchor_patient_id, "record_id": (anchor_record or {}).get("id"), "image_id": (anchor_record or {}).get("image_id")} if anchor_patient_id else None,
            "anchor_diagnosis_label": anchor_diagnosis_label,
            "embedding_model": embedding_model,
            "candidate_count": len(image_rows),
            "filtered_count": len(filtered_rows),
            "scored_count": len(scored),
            "returned_count": len(results),
            "skipped_no_vector": skipped_no_vector,
            "skipped_invalid_vector": skipped_invalid_vector,
            "warning": warning or ("没有可用向量，建议先运行“修复 no vector”。" if not scored else None),
            "results": results,
            "stats": stats,
        }
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


MULTIMODAL_SQL_FIELDS = {
    "id", "patient_id", "name", "patient_name", "lesion_id", "date", "age", "sex", "localization",
    "description", "title", "diagnosis_label", "risk_level", "data_type",
    "modality", "source", "import_job_id", "job_id", "original_filename",
    "file_name", "embedding_status", "jag_last_decision", "jag_decision",
}
MULTIMODAL_SQL_ALIASES = {
    "modality": "data_type",
    "patient_name": "name",
    "file_name": "original_filename",
    "job_id": "import_job_id",
    "jag_decision": "jag_last_decision",
}
BILINGUAL_SEARCH_TERMS = [
    ("mel", "melanoma", "黑色素瘤"),
    ("nv", "nevus", "melanocytic nevus", "黑色素细胞痣", "色素痣"),
    ("bcc", "basal cell carcinoma", "基底细胞癌"),
    ("akiec", "actinic keratoses", "bowen", "光化性角化", "原位癌"),
    ("bkl", "benign keratosis", "良性角化", "脂溢性角化"),
    ("df", "dermatofibroma", "皮肤纤维瘤"),
    ("vasc", "vascular lesion", "血管性病变"),
    ("upper extremity", "arm", "hand", "上肢", "手臂", "手"),
    ("lower extremity", "leg", "foot", "下肢", "腿", "足"),
    ("face", "facial", "脸", "面部"),
    ("back", "背部", "背"),
    ("chest", "胸部", "胸"),
    ("abdomen", "腹部", "腹"),
    ("scalp", "头皮"),
    ("neck", "颈部", "脖子"),
    ("trunk", "躯干"),
    ("high", "二级重要", "一级紧急", "高风险", "危险"),
    ("medium", "三级关注", "中风险", "关注"),
    ("low", "稳定", "低风险"),
]


def multimodal_row_value(row: dict[str, Any], field: str) -> Any:
    key = MULTIMODAL_SQL_ALIASES.get(str(field or "").strip(), str(field or "").strip())
    if key == "description":
        return row.get("description") or row.get("title") or row.get("content")
    if key == "name":
        return row.get("name") or metadata_name_from_meta(row.get("meta_json"), str(row.get("patient_id") or ""))
    return row.get(key)


def normalized_multimodal_rows(limit: int = 20000) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit or 20000), 20000))
    total = min(limit, lancedb_service.count_assets(include_multimodal_inputs=False))
    rows: list[dict[str, Any]] = []
    for offset in range(0, total, 500):
        rows.extend(lancedb_service.list_assets(limit=500, offset=offset, include_multimodal_inputs=False))
        if len(rows) >= total:
            break
    return rows[:total]


def multimodal_global_stats() -> dict[str, Any]:
    return lancedb_service.stats_assets(include_multimodal_inputs=False)


def expand_bilingual_query(query: str) -> str:
    raw = str(query or "").strip()
    text = raw.lower()
    parts = [raw] if raw else []
    for group in BILINGUAL_SEARCH_TERMS:
        if any(term and term.lower() in text for term in group):
            parts.extend(group)
    return " ".join(dict.fromkeys([p for p in parts if p]))


def row_bilingual_text(row: dict[str, Any]) -> str:
    label = str(row.get("diagnosis_label") or "").lower()
    location = str(row.get("localization") or "").lower()
    risk = str(row.get("risk_level") or "").lower()
    extras: list[str] = []
    for group in BILINGUAL_SEARCH_TERMS:
        lowered = [x.lower() for x in group]
        if label in lowered or any(x and x in location for x in lowered) or any(x and x in risk for x in lowered):
            extras.extend(group)
    if label:
        extras.append(diagnosis_cn(label))
    return " ".join([
        str(multimodal_row_value(row, "name") or ""),
        str(row.get("patient_id") or ""),
        str(row.get("id") or ""),
        str(row.get("lesion_id") or ""),
        str(row.get("image_id") or ""),
        str(row.get("diagnosis_label") or ""),
        str(row.get("localization") or ""),
        str(row.get("risk_level") or ""),
        str(row.get("original_filename") or ""),
        str(row.get("description") or ""),
        str(row.get("title") or ""),
        " ".join(row.get("tags") or []),
        " ".join(extras),
    ]).lower()


def bilingual_token_in_text(token: str, text: str) -> bool:
    token = str(token or "").lower().strip()
    if not token:
        return False
    if re.fullmatch(r"[a-z0-9_+-]{1,4}", token):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text))
    return token in text


def bilingual_text_signal(query: str, row: dict[str, Any]) -> float:
    text = row_bilingual_text(row)
    tokens = [x for x in re.split(r"[\s,，。；;、]+", str(query or "").lower()) if x]
    tokens = list(dict.fromkeys(tokens))
    if not tokens:
        return 0.0
    hits = sum(1 for token in tokens if bilingual_token_in_text(token, text))
    return min(1.0, hits / max(len(tokens), 1))


def multimodal_result(row: dict[str, Any], score: float | None = None, distance: float | None = None, jag: dict[str, Any] | None = None) -> dict[str, Any]:
    item = public_asset(row)
    for vector_key in ("vector", "embedding", "image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"):
        item.pop(vector_key, None)
    item["modality"] = item.get("data_type")
    item["file_name"] = item.get("original_filename")
    item["job_id"] = item.get("import_job_id")
    if score is not None:
        item["score"] = round(float(score), 6)
    if distance is not None:
        item["distance"] = round(float(distance), 6)
    if jag:
        item.update(jag)
    return item


def apply_multimodal_filters(rows: list[dict[str, Any]], filters: dict[str, Any]) -> list[dict[str, Any]]:
    cleaned = {str(k): str(v).strip() for k, v in (filters or {}).items() if v not in (None, "")}
    if not cleaned:
        return rows
    out = []
    for row in rows:
        ok = True
        for field, expected in cleaned.items():
            if field not in MULTIMODAL_SQL_FIELDS:
                ok = False
                break
            actual = multimodal_row_value(row, field)
            if str(actual or "").lower() != expected.lower():
                ok = False
                break
        if ok:
            out.append(row)
    return out


def apply_multimodal_where(rows: list[dict[str, Any]], expr: str | None) -> list[dict[str, Any]]:
    expr = str(expr or "").strip()
    if not expr:
        return rows
    if re.search(r"\b(or|drop|delete|update|insert|alter|create|truncate|pragma)\b|;", expr, re.I):
        raise ValueError("WHERE 仅支持安全的 AND 等值条件")
    filters: dict[str, str] = {}
    for part in re.split(r"\s+and\s+", expr, flags=re.I):
        m = re.fullmatch(r"\s*([a-zA-Z_][\w]*)\s*=\s*'?(.*?)'?\s*", part)
        if not m:
            raise ValueError("WHERE 仅支持 field = 'value' AND field = 'value'")
        field, value = m.group(1), m.group(2)
        if field not in MULTIMODAL_SQL_FIELDS:
            raise ValueError(f"字段不允许用于检索: {field}")
        filters[field] = value
    return apply_multimodal_filters(rows, filters)


def run_keyword_multimodal_search(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    query = str(payload.get("query") or payload.get("keyword") or "").strip()
    query_expanded = expand_bilingual_query(query)
    top_k = max(1, min(int(payload.get("top_k") or 50), 100))
    filters = payload.get("filters") or {}
    rows = apply_multimodal_filters(normalized_multimodal_rows(), filters)
    tokens = [x for x in re.split(r"[\s,，。；;、]+", query_expanded.lower()) if x]
    scored = []
    for row in rows:
        haystack = row_bilingual_text(row)
        if tokens and not any(bilingual_token_in_text(token, haystack) for token in tokens):
            continue
        score = bilingual_text_signal(query_expanded, row) if query_expanded else 1.0
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [multimodal_result(row, score=score) for score, row in scored[:top_k]], {
        "candidate_count": len(rows),
        "matched_count": len(scored),
        "query_expanded": query_expanded,
    }


def run_vector_multimodal_search(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    query = str(payload.get("query") or "").strip()
    query_expanded = expand_bilingual_query(query)
    top_k = max(1, min(int(payload.get("top_k") or 10), 100))
    threshold = float(payload.get("threshold") or 0.65)
    jag_enabled = bool(payload.get("threshold_jag") or payload.get("jag_enabled"))
    rows = apply_multimodal_where(normalized_multimodal_rows(), payload.get("filter") or payload.get("where"))
    query_vector = deterministic_query_vector(query_expanded or "multimodal search")
    scored = []
    for row in rows:
        vector = row.get("vector") or row.get("embedding") or []
        if not vector:
            vector = deterministic_query_vector(" ".join(str(row.get(k) or "") for k in ("patient_id", "description", "diagnosis_label", "original_filename")))
        vector_score = cosine_similarity(query_vector, vector)
        text_score = bilingual_text_signal(query_expanded, row) if query_expanded else 0.0
        score = min(1.0, vector_score * 0.72 + text_score * 0.28)
        scored.append((score, row, vector_score, text_score))
    scored.sort(key=lambda x: x[0], reverse=True)
    if jag_enabled:
        scored = [(score, row, vector_score, text_score) for score, row, vector_score, text_score in scored if score >= threshold]
    jag = {
        "jag_enabled": jag_enabled,
        "jag_algorithm": "threshold-jag",
        "jag_threshold": threshold,
    }
    results = []
    for score, row, vector_score, text_score in scored[:top_k]:
        item = multimodal_result(row, score=score, distance=1 - score, jag=jag)
        item["vector_score"] = round(float(vector_score), 6)
        item["text_score"] = round(float(text_score), 6)
        results.append(item)
    return results, {
        "candidate_count": len(rows),
        "matched_count": len(scored),
        "embedding_field": payload.get("embedding_field") or "multimodal_vector",
        "threshold_jag": jag_enabled,
        "threshold": threshold,
        "query_expanded": query_expanded,
    }


def run_sql_multimodal_search(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sql = str(payload.get("sql") or "").strip()
    if not sql:
        raise ValueError("SQL 不能为空")
    if sql.endswith(";"):
        sql = sql[:-1].strip()
    if ";" in sql or re.search(r"\b(drop|delete|update|insert|alter|create|truncate|pragma|attach|detach)\b", sql, re.I):
        raise ValueError("仅允许单条 SELECT 查询")
    m = re.fullmatch(
        r"select\s+([\w\s,\*]+)\s+from\s+multimodal_records(?:\s+where\s+(.+?))?(?:\s+limit\s+(\d+))?",
        sql,
        flags=re.I | re.S,
    )
    if not m:
        raise ValueError("SQL 格式需为 SELECT ... FROM multimodal_records WHERE ... LIMIT ...")
    fields = [x.strip() for x in m.group(1).split(",")] if m.group(1).strip() != "*" else ["*"]
    for field in fields:
        if field != "*" and field not in MULTIMODAL_SQL_FIELDS:
            raise ValueError(f"字段不允许查询: {field}")
    limit = max(1, min(int(m.group(3) or payload.get("top_k") or 100), 200))
    rows = apply_multimodal_where(normalized_multimodal_rows(), m.group(2))
    return [multimodal_result(row, score=1.0) for row in rows[:limit]], {
        "candidate_count": len(rows),
        "matched_count": len(rows),
        "selected_fields": fields,
    }


def smart_plan_dict(plan: SearchPlan) -> dict[str, Any]:
    if hasattr(plan, "model_dump"):
        return plan.model_dump()
    return plan.dict()


def smart_filter_matches(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    row = normalize_metadata(row)
    for key, value in (filters or {}).items():
        if value in (None, ""):
            continue
        if key == "name":
            if normalize_person_name(multimodal_row_value(row, "name")) != normalize_person_name(value):
                return False
        elif key in {"modality", "data_type"}:
            if str(row.get("modality") or row.get("data_type") or "").lower() != str(value).lower():
                return False
        elif key == "risk_level":
            expected = str(value).lower()
            actual = str(row.get("risk_level") or "").lower()
            if expected in {"high", "高风险"}:
                if actual not in {"high", "二级重要", "一级紧急"}:
                    return False
            elif expected in {"medium", "中风险"}:
                if actual not in {"medium", "三级关注"}:
                    return False
            elif expected in {"low", "低风险"}:
                if actual not in {"low", "稳定"}:
                    return False
            elif actual != expected:
                return False
        elif key in {"age_gte", "age_min"}:
            try:
                if int(float(row.get("age") or 0)) < int(float(value)):
                    return False
            except Exception:
                return False
        elif key in {"age_lte", "age_max"}:
            try:
                if int(float(row.get("age") or 0)) > int(float(value)):
                    return False
            except Exception:
                return False
        elif key == "diagnosis_label":
            expected = str(value).lower()
            aliases = {"melanoma": "mel", "nevus": "nv", "basal cell carcinoma": "bcc"}
            expected = aliases.get(expected, expected)
            if str(row.get("diagnosis_label") or "").lower() != expected:
                return False
        elif key == "file_name":
            if str(value).lower() not in str(row.get("original_filename") or "").lower():
                return False
        elif key == "localization":
            if canonical_localization(row.get("localization")) != canonical_localization(value):
                return False
        else:
            actual = multimodal_row_value(row, key)
            if str(actual or "").lower() != str(value).lower():
                return False
    return True


def canonical_localization(value: Any) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "face": {"face", "facial", "脸", "脸部", "面部", "头面部"},
        "upper extremity": {"upper extremity", "arm", "hand", "上肢", "手臂", "手"},
        "lower extremity": {"lower extremity", "leg", "foot", "下肢", "腿", "足", "脚"},
        "back": {"back", "背部", "背"},
        "chest": {"chest", "胸部", "胸"},
        "abdomen": {"abdomen", "腹部", "腹"},
        "scalp": {"scalp", "头皮"},
        "neck": {"neck", "颈部", "脖子"},
        "trunk": {"trunk", "躯干"},
    }
    for canonical, words in aliases.items():
        if text in words:
            return canonical
    return text


def smart_result_key(row: dict[str, Any]) -> str:
    if row.get("image_id"):
        return f"image:{row.get('image_id')}"
    if row.get("patient_id") and row.get("original_filename"):
        return f"{row.get('patient_id')}:{row.get('original_filename')}"
    return str(row.get("id") or row.get("short_id") or row.get("patient_id") or row.get("original_filename") or row.get("description") or "")


def smart_stable_row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("patient_id") or "").lower(),
        str(row.get("image_id") or "").lower(),
        str(row.get("id") or row.get("short_id") or "").lower(),
    )


def smart_candidate_sort_key(item: tuple[float, dict[str, Any], float, float, float]) -> tuple[float, float, str, str, str]:
    score, row, vector_score, _keyword_score, jag_score = item
    similarity = vector_score if vector_score is not None else score
    patient_id, image_id, row_id = smart_stable_row_key(row)
    return (-float(similarity or 0.0), -float(jag_score or 0.0), patient_id, image_id, row_id)


def smart_row_has_vector(row: dict[str, Any], vector_fields: list[str]) -> bool:
    for field in vector_fields or ["multimodal_vector"]:
        vector = row.get(field) or row.get("multimodal_vector") or row.get("vector") or []
        if isinstance(vector, list) and any(float(x or 0.0) != 0.0 for x in vector):
            return True
    return False


def smart_target_modality_matches(row: dict[str, Any], target_modality: str) -> bool:
    target = str(target_modality or "multimodal").lower()
    if target in {"", "all", "multimodal"}:
        return True
    if target == "video" and row.get("video_path"):
        return True
    if target == "audio" and row.get("audio_path"):
        return True
    if target == "image" and row.get("image_path"):
        return True
    return str(row.get("modality") or row.get("data_type") or "").lower() == target


def smart_stable_query_key(plan: SearchPlan) -> dict[str, Any]:
    return {
        "intent": plan.intent,
        "anchor": plan.anchor.raw_value if plan.anchor else None,
        "anchor_type": plan.anchor.ref_type if plan.anchor else None,
        "target_modality": plan.target_modality,
        "vector_field": ",".join(plan.vector_fields or [plan.embedding_field]),
        "where": plan.where,
        "filters": plan.filters,
        "use_threshold_jag": plan.use_threshold_jag,
        "jag_threshold": plan.jag_threshold,
        "fusion_strategy": plan.fusion_strategy,
    }


def smart_stable_query_cache_key(plan: SearchPlan) -> str:
    return json.dumps(smart_stable_query_key(plan), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_final_sort(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def to_float(value: Any, default: float | None) -> float | None:
        try:
            if value is None:
                return default
            return float(value)
        except Exception:
            return default

    def key(row: dict[str, Any]) -> tuple[float, float, str, str, str]:
        distance = to_float(row.get("_distance", row.get("distance")), 999999.0)
        similarity = row.get("score", row.get("similarity_score"))
        similarity = None if similarity is None else to_float(similarity, None)
        jag_score = to_float(row.get("jag_score"), 0.0) or 0.0
        primary = -similarity if similarity is not None else float(distance or 999999.0)
        return (
            float(primary),
            -float(jag_score),
            str(row.get("patient_id") or "").lower(),
            str(row.get("image_id") or "").lower(),
            str(row.get("file_name") or row.get("original_filename") or row.get("id") or "").lower(),
        )

    return sorted(rows, key=key)


def smart_result_id(row: dict[str, Any]) -> str:
    return f"{row.get('patient_id') or ''}/{row.get('image_id') or row.get('id') or row.get('file_name') or ''}"


def smart_plan_summary(plan: SearchPlan) -> str:
    bits = [plan.intent, ",".join(plan.vector_fields or [plan.embedding_field])]
    if plan.anchor:
        bits.append(f"anchor={plan.anchor.raw_value}")
    if plan.filters:
        bits.extend(f"{k}={v}" for k, v in plan.filters.items())
    bits.append("Threshold-JAG enabled" if plan.use_threshold_jag else "Threshold-JAG disabled")
    return " · ".join(str(x) for x in bits if x)


def build_stable_ranked_results(plan: SearchPlan) -> list[dict[str, Any]]:
    """
    Build one deterministic full ranked result list for the query.
    This function MUST NOT use plan.top_k for LanceDB limit, JAG input,
    JAG output, sorting, or final slicing.
    """
    internal_candidate_k = SMART_INTERNAL_CANDIDATE_K
    rewritten = plan.rewritten_query or plan.original_query
    expanded_query = expand_bilingual_query(rewritten)
    anchor_record = None
    if plan.use_anchor_vector and plan.anchor:
        anchor_record = anchor_resolver_service.resolve_anchor(plan.anchor)
        if not anchor_record:
            raise ValueError(f"Anchor case {plan.anchor.raw_value} was not found in LanceDB.")
    query_vectors = multimodal_embedding_router.get_query_vectors(plan, anchor_record) if plan.use_vector else {}
    all_rows = [normalize_metadata(row) for row in normalized_multimodal_rows()]

    vector_fields = plan.vector_fields or [plan.embedding_field or "multimodal_vector"]
    metadata_filter = {k: v for k, v in (plan.filters or {}).items() if k in {"localization", "age_gte", "age_lte", "sex", "risk_level", "diagnosis_label"}}
    soft_jag_fields = set(metadata_filter) if plan.use_threshold_jag else set()
    hard_filters = {k: v for k, v in (plan.filters or {}).items() if k not in soft_jag_fields}
    total_assets = len(all_rows)
    vector_available = sum(1 for row in all_rows if smart_row_has_vector(row, vector_fields))
    modality_rows = [row for row in all_rows if smart_target_modality_matches(row, plan.target_modality)]
    metadata_rows = [row for row in modality_rows if smart_filter_matches(row, hard_filters)] if hard_filters else modality_rows
    metadata_matched_before_vector = len(metadata_rows)
    vector_rows = [row for row in metadata_rows if smart_row_has_vector(row, vector_fields)] if plan.use_vector else metadata_rows
    metadata_matched_with_vector = len(vector_rows)

    if anchor_record:
        vector_rows = [
            row for row in vector_rows
            if not (
                (anchor_record.get("patient_id") and row.get("patient_id") == anchor_record.get("patient_id"))
                or (anchor_record.get("image_id") and row.get("image_id") == anchor_record.get("image_id"))
                or (anchor_record.get("id") and row.get("id") == anchor_record.get("id"))
            )
        ]
    after_excluding_anchor = len(vector_rows)

    scored: dict[str, tuple[float, dict[str, Any], float, float, float]] = {}
    if plan.use_vector:
        for field, query_vector in query_vectors.items():
            ranking: list[tuple[float, dict[str, Any]]] = []
            for row in vector_rows:
                vector = row.get(field) or row.get("multimodal_vector") or row.get("vector") or []
                if not vector:
                    vector = deterministic_query_vector(" ".join(str(row.get(k) or "") for k in ("patient_id", "description", "diagnosis_label", "original_filename")))
                ranking.append((cosine_similarity(query_vector, vector), row))
            ranking.sort(key=lambda x: (-float(x[0] or 0.0), *smart_stable_row_key(x[1])))
            ranking = ranking[:internal_candidate_k]

            if len(query_vectors) > 1:
                for rank, (vector_score, row) in enumerate(ranking, start=1):
                    existing = scored.get(smart_result_key(row))
                    rrf = 1.0 / (60 + rank)
                    keyword_score = bilingual_text_signal(expanded_query, row) if plan.use_keyword else 0.0
                    previous_score = existing[0] if existing else 0.0
                    score = min(1.0, previous_score + rrf + keyword_score * 0.01)
                    jag_score = min(1.0, score + risk_prior_score(row.get("risk_level")) * 0.04)
                    vector_best = max(float(vector_score or 0.0), float(existing[2] if existing else 0.0))
                    scored[smart_result_key(row)] = (score, row, vector_best, keyword_score, jag_score)
            else:
                for vector_score, row in ranking:
                    keyword_score = bilingual_text_signal(expanded_query, row) if plan.use_keyword else 0.0
                    if plan.use_vector and plan.use_keyword:
                        score = min(1.0, float(vector_score or 0.0) * 0.72 + keyword_score * 0.28)
                    elif plan.use_vector:
                        score = float(vector_score or 0.0)
                    else:
                        score = keyword_score
                    jag_score = score if plan.use_anchor_vector else min(1.0, score + risk_prior_score(row.get("risk_level")) * 0.04)
                    key = smart_result_key(row)
                    if key not in scored or smart_candidate_sort_key((score, row, float(vector_score or 0.0), keyword_score, jag_score)) < smart_candidate_sort_key(scored[key]):
                        scored[key] = (score, row, float(vector_score or 0.0), keyword_score, jag_score)
    else:
        for row in vector_rows:
            if plan.use_keyword:
                keyword_score = bilingual_text_signal(expanded_query, row) if plan.use_keyword else 0.0
            else:
                keyword_score = 1.0
            scored[smart_result_key(row)] = (keyword_score, row, keyword_score, keyword_score, keyword_score)

    lancedb_candidate_count = len(scored)
    threshold = dynamic_jag_threshold(metadata_filter, None if plan.jag_threshold in (None, 0.65) else plan.jag_threshold)
    jag_input_count = lancedb_candidate_count
    ranked = sorted(scored.values(), key=smart_candidate_sort_key)

    jag_enabled = bool(plan.use_threshold_jag)
    jag = {
        "jag_enabled": jag_enabled,
        "jag_algorithm": "threshold_jag" if jag_enabled else None,
        "jag_threshold": threshold if jag_enabled else None,
    }
    ranked_results: list[dict[str, Any]] = []
    for score, row, vector_score, keyword_score, _jag_score in ranked:
        vector_similarity = float(vector_score if vector_score is not None else score or 0.0)
        jag_detail = compute_jag_score(row, metadata_filter) if jag_enabled else {
            "jag_score": 1.0,
            "matched_conditions": [],
            "failed_conditions": [],
            "missing_conditions": [],
        }
        jag_score = float(jag_detail.get("jag_score") or 0.0)
        final_score = final_rank_score(vector_similarity, jag_score)
        item = multimodal_result(row, score=final_score, distance=1 - final_score, jag=jag)
        item["final_score"] = round(float(final_score), 6)
        item["vector_similarity"] = round(float(vector_similarity), 6)
        item["vector_score"] = round(float(vector_similarity), 6)
        item["keyword_score"] = round(float(keyword_score), 6)
        item["jag_score"] = round(float(jag_score), 6) if jag_enabled else None
        item["jag_passed"] = bool(jag_score >= threshold) if jag_enabled else None
        item["jag_decision"] = ("pass_threshold" if item["jag_passed"] else "below_threshold") if jag_enabled else None
        item["matched_conditions"] = jag_detail.get("matched_conditions") if jag_enabled else []
        item["failed_conditions"] = jag_detail.get("failed_conditions") if jag_enabled else []
        item["missing_conditions"] = jag_detail.get("missing_conditions") if jag_enabled else []
        item["jag_last_score"] = item["jag_score"]
        item["jag_last_decision"] = item["jag_decision"]
        ranked_results.append(item)
    ranked_results = sorted(
        ranked_results,
        key=lambda item: (
            -float(item.get("final_score") or item.get("score") or 0.0),
            -float(item.get("vector_similarity") or item.get("vector_score") or 0.0),
            -float(item.get("jag_score") or 0.0),
            str(item.get("patient_id") or "").lower(),
            str(item.get("image_id") or "").lower(),
            str(item.get("file_name") or item.get("original_filename") or item.get("id") or "").lower(),
        ),
    )
    jag_passed_count = sum(1 for item in ranked_results if item.get("jag_passed")) if jag_enabled else 0
    jag_failed_count = jag_input_count - jag_passed_count if jag_enabled else 0
    debug_stats = {
        "total_assets": total_assets,
        "vector_available": vector_available,
        "anchor_found": bool(anchor_record),
        "anchor_patient_id": anchor_record.get("patient_id") if anchor_record else None,
        "anchor_image_id": anchor_record.get("image_id") if anchor_record else None,
        "metadata_filter": metadata_filter,
        "hard_filters": hard_filters,
        "soft_jag_fields": sorted(soft_jag_fields),
        "metadata_matched_before_vector": metadata_matched_before_vector,
        "metadata_matched_with_vector": metadata_matched_with_vector,
        "after_excluding_anchor": after_excluding_anchor,
        "internal_candidate_k": internal_candidate_k,
        "lancedb_candidate_count": lancedb_candidate_count,
        "jag_input_count": jag_input_count,
        "jag_passed_count": jag_passed_count,
        "jag_failed_count": jag_failed_count,
        "jag_threshold": threshold if jag_enabled else None,
        "returned": len(ranked_results),
        "requested_top_k": None,
    }
    cache_key = smart_stable_query_cache_key(plan)
    STABLE_SEARCH_CACHE_META[cache_key] = {
        "debug_stats": debug_stats,
        "stable_query_key": smart_stable_query_key(plan),
        "anchor_record": {
            "id": anchor_record.get("id") if anchor_record else None,
            "patient_id": anchor_record.get("patient_id") if anchor_record else None,
            "image_id": anchor_record.get("image_id") if anchor_record else None,
        },
        "vector_field": ",".join(plan.vector_fields or [plan.embedding_field]),
        "where_filter": plan.where,
        "internal_candidate_k": internal_candidate_k,
        "lancedb_candidate_count": lancedb_candidate_count,
        "jag_input_count": jag_input_count,
        "jag_passed_count": jag_passed_count,
        "jag_failed_count": jag_failed_count,
        "ranked_result_ids_full": [smart_result_id(item) for item in ranked_results],
    }
    return ranked_results


def execute_smart_multimodal_search(plan: SearchPlan, query: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    user_top_k = max(1, min(int(plan.top_k or 20), 100))
    raw_query = query or plan.original_query or ""
    planning_query_without_top_k = _strip_top_k(raw_query)
    stable_query_key = smart_stable_query_key(plan)
    cache_key = smart_stable_query_cache_key(plan)
    if cache_key in STABLE_SEARCH_CACHE:
        ranked_results = STABLE_SEARCH_CACHE[cache_key]
    else:
        ranked_results = build_stable_ranked_results(plan)
        STABLE_SEARCH_CACHE[cache_key] = ranked_results
    results = ranked_results[:user_top_k]
    meta_base = STABLE_SEARCH_CACHE_META.get(cache_key, {})
    base_debug_stats = dict(meta_base.get("debug_stats") or {})
    warning = None
    if int(base_debug_stats.get("after_excluding_anchor") or 0) < user_top_k:
        warning = (
            f"Only {base_debug_stats.get('after_excluding_anchor') or 0} cases matched localization={plan.filters.get('localization')}, "
            f"age {plan.filters.get('age_gte')}-{plan.filters.get('age_lte')}, "
            f"sex={plan.filters.get('sex')} with available {','.join(plan.vector_fields or [plan.embedding_field])}. "
            "Returned all available candidates."
        )
    debug_stats = {
        **base_debug_stats,
        "returned": len(results),
        "requested_top_k": user_top_k,
    }
    ranked_result_ids_full = list(meta_base.get("ranked_result_ids_full") or [smart_result_id(item) for item in ranked_results])
    final_result_ids = [smart_result_id(item) for item in results]
    debug = {
        "debug_stats": debug_stats,
        "stable_query_key": stable_query_key,
        "parsed_search_plan": smart_plan_dict(plan),
        "anchor_record": meta_base.get("anchor_record") or {},
        "vector_field": meta_base.get("vector_field") or ",".join(plan.vector_fields or [plan.embedding_field]),
        "where_filter": plan.where,
        "internal_candidate_k": SMART_INTERNAL_CANDIDATE_K,
        "lancedb_candidate_count": debug_stats.get("lancedb_candidate_count", 0),
        "jag_input_count": debug_stats.get("jag_input_count", 0),
        "jag_passed_count": debug_stats.get("jag_passed_count", 0),
        "jag_failed_count": debug_stats.get("jag_failed_count", 0),
        "final_top_k": user_top_k,
        "ranked_result_ids_full": ranked_result_ids_full,
        "final_result_ids": final_result_ids,
        "final_returned": [
            {
                "patient_id": item.get("patient_id"),
                "image_id": item.get("image_id"),
                "score": item.get("score"),
                "final_score": item.get("final_score"),
                "vector_score": item.get("vector_score"),
                "jag_score": item.get("jag_score"),
            }
            for item in results
        ],
    }
    logger.warning("[SmartSearch] raw_query = %s", raw_query)
    logger.warning("[SmartSearch] extracted_top_k = %s", user_top_k)
    logger.warning("[SmartSearch] planning_query_without_top_k = %s", planning_query_without_top_k)
    logger.warning("[SmartSearch] stable_query_key = %s", json.dumps(stable_query_key, ensure_ascii=False, sort_keys=True))
    logger.warning("[SmartSearch] user_top_k = %s", user_top_k)
    logger.warning("[SmartSearch] internal_candidate_k = %s", SMART_INTERNAL_CANDIDATE_K)
    logger.warning("[SmartSearch] anchor_patient_id = %s", (meta_base.get("anchor_record") or {}).get("patient_id"))
    logger.warning("[SmartSearch] vector_field = %s", debug["vector_field"])
    logger.warning("[SmartSearch] where = %s", plan.where)
    logger.warning("[SmartSearch] lancedb_candidate_count = %s", debug_stats.get("lancedb_candidate_count", 0))
    logger.warning("[SmartSearch] ranked_result_ids_full = %s", ranked_result_ids_full)
    logger.warning("[SmartSearch] final_result_ids = %s", final_result_ids)
    logger.warning("Smart Multimodal Search debug: %s", json.dumps(debug, ensure_ascii=False, default=str))
    return results, {
        "candidate_count": debug_stats.get("lancedb_candidate_count", 0),
        "matched_count": debug_stats.get("lancedb_candidate_count", 0),
        "embedding_field": ",".join(plan.vector_fields or [plan.embedding_field]),
        "threshold_jag": plan.use_threshold_jag,
        "threshold": debug_stats.get("jag_threshold", float(plan.jag_threshold or 0.5)),
        "query_expanded": expand_bilingual_query(plan.rewritten_query or planning_query_without_top_k),
        "plan_summary": smart_plan_summary(plan),
        "anchor": smart_plan_dict(plan).get("anchor"),
        "internal_candidate_k": SMART_INTERNAL_CANDIDATE_K,
        "lancedb_candidate_count": debug_stats.get("lancedb_candidate_count", 0),
        "jag_input_count": debug_stats.get("jag_input_count", 0),
        "jag_passed_count": debug_stats.get("jag_passed_count", 0),
        "jag_failed_count": debug_stats.get("jag_failed_count", 0),
        "warning": warning,
        "debug_stats": debug_stats,
        "debug": debug,
    }


@app.post("/api/admin/multimodal-search")
def admin_multimodal_search(payload: dict[str, Any], user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    mode = str(payload.get("mode") or "keyword").strip().lower()
    try:
        if mode == "keyword":
            results, meta = run_keyword_multimodal_search(payload)
        elif mode == "vector":
            results, meta = run_vector_multimodal_search(payload)
        elif mode == "sql":
            results, meta = run_sql_multimodal_search(payload)
        else:
            raise ValueError("mode 仅支持 keyword / vector / sql")
    except ValueError as exc:
        return {"success": False, "mode": mode, "error": str(exc), "results": [], "count": 0, "stats": multimodal_global_stats()}
    stats = multimodal_global_stats()
    return {
        "success": True,
        "mode": mode,
        "results": results,
        "count": len(results),
        "stats": stats,
        "total_assets": stats.get("total", 0),
        "meta": meta,
        "lancedb": lancedb_service.info(),
    }


@app.post("/api/admin/smart-multimodal-search")
def admin_smart_multimodal_search(payload: SmartSearchRequest, user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    query = (payload.query or "").strip()
    if not query:
        return {"success": False, "mode": "smart_multimodal", "query": query, "plan": None, "count": 0, "results": [], "error": "请输入检索内容", "stats": multimodal_global_stats()}
    try:
        req = ThresholdJAGRequest(query=query, top_k=payload.top_k or 20, mode="dry_run")
        jag = threshold_jag_evaluate(req, user)
        evidence = jag.evidence if hasattr(jag, "evidence") else jag.get("evidence", [])
        stats = multimodal_global_stats()
        return {
            "success": True,
            "mode": "threshold_jag",
            "query": query,
            "plan_summary": "Threshold-JAG only",
            "plan": {"intent": "threshold_jag", "use_threshold_jag": True, "filters": {}},
            "count": len(evidence),
            "results": evidence,
            "stats": stats,
            "total_assets": stats.get("total", 0),
            "meta": {"threshold_jag": True, "threshold": getattr(jag, "score", 0.0), "matched_count": len(evidence), "candidate_count": len(evidence)},
            "debug_stats": {"jag_input_count": len(evidence), "jag_passed_count": len([x for x in evidence if x.get("jag_passed")])},
            "warning": "Compatibility endpoint delegated to /api/threshold-jag/evaluate; raw vector search is disabled.",
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "mode": "threshold_jag",
            "query": query,
            "plan": None,
            "count": 0,
            "results": [],
            "stats": multimodal_global_stats(),
            "error": str(exc),
        }


@app.post("/api/admin/multimodal/demo-assets")
def create_demo_multimodal_assets(user: AppUser = Depends(require_roles("admin", "hospital"))):
    for old in lancedb_service.list_assets(keyword="threshold_jag", limit=500):
        if old.get("source") == "demo_seed":
            lancedb_service.delete_asset(str(old.get("id")))
    demo_rows = [
        ("p001", "2025-04-08", "术后伤口随访图片，患者反馈轻微红肿与疼痛。", "wound_followup", ("#2f80ed", "#56ccf2", "#1f3a93"), "medium"),
        ("p001", "2025-04-10", "复查报告配图，切口边缘颜色较前稳定。", "review_report", ("#16a085", "#7ed6a7", "#0b6b4f"), "low"),
        ("p002", "2025-02-07", "慢病随访饮食记录图片，配合音频描述。", "diet_followup", ("#f2994a", "#f2c94c", "#b7791f"), "low"),
        ("p003", "2025-03-14", "眼底筛查示例图，用于多模态向量检索演示。", "retina_screening", ("#6a5acd", "#00b4d8", "#102a43"), "unknown"),
        ("p004", "2025-02-06", "呼吸道症状随访影像资料，需结合文本记录复核。", "respiratory_case", ("#eb5757", "#9b51e0", "#2d1b69"), "medium"),
    ]
    created = []
    for patient_id, date, description, slug, palette, risk_level in demo_rows:
        image_path = IMAGE_DIR / patient_id / f"{slug}.svg"
        write_demo_svg(image_path, slug.replace("_", " ").title(), palette)
        public_path = public_upload_path(image_path)
        vector = deterministic_query_vector(f"{patient_id} {date} {description} {slug}")
        item = lancedb_service.add_asset(
            patient_id=patient_id,
            description=description,
            data_type="image",
            image_path=public_path,
            thumbnail_path=public_path,
            title_frame_path=public_path,
            original_filename=image_path.name,
            risk_level=risk_level,
            risk_score=45 if risk_level == "medium" else 15,
            diagnosis_label="demo_followup",
            tags=["demo", "image", "lancedb", "threshold_jag"],
            source="demo_seed",
            meta_json=json.dumps({"operator": user.id, "demo_date": date}, ensure_ascii=False),
            vector=vector,
            embedding_preview=make_embedding_preview(vector),
            embedding_model="deterministic-fallback",
            embedding_status="fallback_ready",
            modality_confidence=modality_confidence_for("image"),
        )
        item["date"] = date
        created.append({
            "id": item.get("id"),
            "short_id": item.get("short_id"),
            "patient_id": item.get("patient_id"),
            "date": date,
            "description": item.get("description"),
            "image_path": item.get("image_path"),
            "embedding_status": item.get("embedding_status"),
            "risk_level": item.get("risk_level"),
        })
    return {"status": "ok", "created_count": len(created), "items": created}



@app.get("/api/admin/reports/options")
def admin_report_options(db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher", "doctor"})
    return get_report_options(db, lancedb_service)


@app.post("/api/admin/reports/medical-analysis")
def admin_generate_medical_report(req: MedicalReportRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher"})
    if not user_has_report_permission(user, db, req.scope):
        raise HTTPException(status_code=403, detail=report_permission_detail(db, user, {"admin", "hospital", "researcher"}))
    return create_medical_report(db, lancedb_service, req, user.id)


@app.post("/api/reports/generate")
def generate_medical_report(req: MedicalReportRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher", "doctor"})
    if not user_has_report_permission(user, db, req.scope):
        raise HTTPException(status_code=403, detail=report_permission_detail(db, user, {"admin", "hospital", "researcher", "doctor"}))
    return create_medical_report(db, lancedb_service, req, user.id)


@app.post("/api/admin/reports/generate-ai")
@app.post("/api/admin/reports/generate-ai-from-assets")
def admin_generate_ai_asset_report(req: AiAssetReportRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher"})
    return create_ai_asset_report(db, lancedb_service, req.asset_ids, req.report_type, user.id)


@app.get("/api/admin/reports")
def admin_list_medical_reports(db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher", "doctor"})
    rows = db.execute(select(MedicalReport).order_by(MedicalReport.created_at.desc()).limit(50)).scalars().all()
    visible = [row for row in rows if can_access_medical_report(db, user, row)]
    return {"success": True, "items": [report_to_user_dict(db, user, row) for row in visible]}


@app.get("/api/admin/reports/{report_id}")
def admin_get_medical_report(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher", "doctor"})
    report = get_medical_report(db, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="报告不存在")
    if not can_access_medical_report(db, user, report):
        raise HTTPException(status_code=403, detail=report_permission_detail(db, user, {"admin", "hospital", "researcher", "doctor"}))
    return {"success": True, "item": report_to_user_dict(db, user, report)}


def _download_medical_report(report_id: str, kind: str, db: Session, user: AppUser):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher", "doctor"})
    if kind != "pdf":
        raise HTTPException(status_code=404, detail="该报告文件不可下载，请下载 PDF 报告。")
    report = get_medical_report(db, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="报告不存在")
    if not can_access_medical_report(db, user, report):
        raise HTTPException(status_code=403, detail=report_permission_detail(db, user, {"admin", "hospital", "researcher", "doctor"}))
    path = report_file_path(report, "pdf")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF 报告尚未生成，请重新生成报告。")
    return FileResponse(str(path), filename=f"medical_report_{report_id}.pdf", media_type="application/pdf")


def _generate_medical_report_pdf(report_id: str, db: Session, user: AppUser):
    ensure_user_has_any_role(db, user, {"admin", "hospital", "researcher", "doctor"})
    report = get_medical_report(db, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="报告不存在")
    if not can_access_medical_report(db, user, report):
        raise HTTPException(status_code=403, detail=report_permission_detail(db, user, {"admin", "hospital", "researcher", "doctor"}))
    tex_path = Path(report.tex_path or "")
    if not tex_path.exists():
        report.status = "pdf_failed"
        report.error = "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。"
        db.commit()
        return {"success": True, "status": "pdf_failed", "pdf_available": False, "report_id": report_id, "message": report.error}
    output_dir = Path("reports") / "pdf" / report_id
    result = compile_latex_to_pdf(tex_path, output_dir)
    pdf_path = Path(str(result.get("pdf_path") or ""))
    if result.get("success") and pdf_path.exists():
        report.pdf_path = str(pdf_path)
        report.status = "pdf_ready"
        report.error = ""
        payload = dict(report.payload or {})
        payload["internal_compile"] = {"engine": result.get("engine"), "error": None, "log_tail": None}
        report.payload = payload
        db.commit()
        return {"success": True, "status": "pdf_ready", "pdf_available": True, "report_id": report_id, "message": "PDF 报告已生成", "pdf_download_url": f"/api/reports/{report_id}/download-pdf"}
    report.status = "pdf_failed"
    report.error = "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。"
    payload = dict(report.payload or {})
    payload["internal_compile"] = {"engine": result.get("engine"), "error": result.get("error"), "log_tail": result.get("log_tail")}
    report.payload = payload
    db.commit()
    return {"success": True, "status": "pdf_failed", "pdf_available": False, "report_id": report_id, "message": "PDF 报告生成失败，请联系管理员检查服务器 PDF 生成环境。"}


@app.post("/api/admin/reports/{report_id}/generate-pdf")
def admin_generate_medical_report_pdf(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _generate_medical_report_pdf(report_id, db, user)


@app.post("/api/reports/{report_id}/generate-pdf")
def generate_medical_report_pdf(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _generate_medical_report_pdf(report_id, db, user)


@app.get("/api/admin/reports/{report_id}/download-pdf")
def admin_download_medical_report_pdf(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _download_medical_report(report_id, "pdf", db, user)


@app.get("/api/reports/{report_id}/download-pdf")
def download_medical_report_pdf(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _download_medical_report(report_id, "pdf", db, user)


@app.get("/api/reports/{report_id}/download")
def download_medical_report(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _download_medical_report(report_id, "pdf", db, user)


@app.get("/api/reports/download-pdf")
def download_medical_report_pdf_by_query(report_id: str = Query(...), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _download_medical_report(report_id, "pdf", db, user)


@app.get("/api/reports/download")
def download_medical_report_by_query(report_id: str = Query(...), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    return _download_medical_report(report_id, "pdf", db, user)


@app.get("/api/admin/reports/{report_id}/download-tex")
@app.get("/api/admin/reports/{report_id}/download-latex")
@app.get("/api/reports/{report_id}/download-tex")
@app.get("/api/reports/{report_id}/download-latex")
def disabled_medical_report_source_download(report_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    raise HTTPException(status_code=404, detail="该报告文件不可下载，请下载 PDF 报告。")


@app.get("/api/admin/import/jobs")
def list_import_jobs(db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    jobs = db.execute(select(ImportJob).order_by(ImportJob.created_at.desc()).limit(50)).scalars().all()
    return {"items": [import_job_to_dict(db, job) for job in jobs]}


@app.get("/api/admin/import-jobs/{job_id}")
@app.get("/api/admin/import/jobs/{job_id}")
def get_import_job(job_id: str, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    job = db.get(ImportJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="导入任务不存在")
    errors = db.execute(select(ImportJobError).where(ImportJobError.job_id == job_id).order_by(ImportJobError.id.desc()).limit(200)).scalars().all()
    return {
        "job": import_job_to_dict(db, job),
        "errors": [
            {"id": e.id, "job_id": e.job_id, "row_index": e.row_index, "filename": e.filename, "error": e.error, "created_at": e.created_at, "payload": e.payload or {}}
            for e in errors
        ],
    }


@app.post("/api/admin/multimodal/reembed")
def reembed_multimodal_assets(
    patient_id: str | None = None,
    data_type: str | None = None,
    limit: int = 500,
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    items = lancedb_service.list_assets(patient_id=patient_id, data_type=data_type, limit=min(max(limit, 1), 1000))
    updated = 0
    for item in items:
        local_image = local_upload_path(item.get("image_path") or "")
        local_frame = local_upload_path(item.get("title_frame_path") or "")
        vector, model = embed_multimodal(
            item.get("data_type") or "text",
            " ".join([str(item.get("description") or ""), str(item.get("content") or ""), str(item.get("parsed_text") or "")]),
            str(local_image) if local_image.exists() else "",
            "",
            "",
            str(local_frame) if local_frame.exists() else "",
        )
        status = "ready" if model != "deterministic-fallback" else "fallback_ready"
        result = lancedb_service.update_asset_embedding(str(item.get("id")), vector, make_embedding_preview(vector), model, status)
        updated += 1 if result.get("updated") else 0
    return {"status": "ok", "matched": len(items), "updated": updated, "display_only": True}



@app.post("/api/admin/imports/dataset")
async def create_dataset_import_job(
    background_tasks: BackgroundTasks,
    csv_file: UploadFile | None = File(None),
    image_zip: UploadFile | None = File(None),
    dataset_type: str = Form("generic"),
    source: str = Form("dataset_import"),
    allow_unmatched_images: bool = Form(False),
    allow_augmented_images: bool = Form(False),
    matched_only: bool = Form(True),
    generate_embeddings: bool = Form(True),
    batch_size: int = Form(200),
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    if not csv_file and not image_zip:
        raise HTTPException(status_code=400, detail="请至少上传 CSV 文件或图片 ZIP")
    if image_zip and not csv_file and not allow_unmatched_images:
        raise HTTPException(status_code=400, detail="请同时上传 CSV，或开启允许未匹配图片导入。为避免重复患者，系统默认不单独导入大型图片包。")
    job = create_import_job(db, "dataset_import", user.id, {
        "dataset_type": dataset_type,
        "source": source,
        "allow_unmatched_images": allow_unmatched_images,
        "allow_augmented_images": allow_augmented_images,
        "matched_only": matched_only,
        "generate_embeddings": generate_embeddings,
        "batch_size": batch_size,
    })
    job.status = "queued"
    db.commit()
    csv_path = None
    zip_path = None
    if csv_file:
        csv_path_obj = CSV_IMPORT_DIR / f"{job.id}_{make_safe_filename(csv_file.filename or 'metadata.csv')}"
        await save_upload_file_stream(csv_file, csv_path_obj)
        csv_path = str(csv_path_obj)
    if image_zip:
        zip_path_obj = ZIP_IMPORT_DIR / f"{job.id}_{make_safe_filename(image_zip.filename or 'images.zip')}"
        await save_upload_file_stream(image_zip, zip_path_obj)
        zip_path = str(zip_path_obj)
    dataset_update_job_payload(db, job.id, {
        "csv_path": csv_path,
        "zip_path": zip_path,
        "csv_file_received": bool(csv_file),
        "image_zip_received": bool(image_zip),
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
    })
    background_tasks.add_task(run_dataset_import_job, job.id, csv_path, zip_path, {
        "dataset_type": dataset_type,
        "source": source,
        "allow_unmatched_images": allow_unmatched_images,
        "allow_augmented_images": allow_augmented_images,
        "matched_only": matched_only,
        "generate_embeddings": generate_embeddings,
        "batch_size": batch_size,
    })
    return {
        "success": True,
        "job_id": job.id,
        "message": "统一数据集导入任务已创建，正在后台处理。",
        "summary": {
            "csv_file_received": bool(csv_file),
            "image_zip_received": bool(image_zip),
            "dataset_type": dataset_type,
            "source": source,
        },
    }


def resolve_local_import_path(raw_path: str, expect_dir: bool) -> Path:
    value = str(raw_path or "").strip()
    if not value:
        raise HTTPException(status_code=400, detail="本地导入路径不能为空")
    path = Path(value).expanduser().resolve()
    roots = [Path(item).expanduser().resolve() for item in str(settings.local_import_roots or "").split(os.pathsep) if item.strip()]
    if not roots or not any(path == root or root in path.parents for root in roots):
        raise HTTPException(status_code=403, detail="路径不在 LOCAL_IMPORT_ROOTS 白名单内")
    if not path.exists() or (expect_dir and not path.is_dir()) or (not expect_dir and not path.is_file()):
        raise HTTPException(status_code=404, detail=f"导入路径不存在或类型不正确：{path}")
    return path


@app.post("/api/admin/imports/local-dataset")
def create_local_dataset_import_job(
    payload: dict[str, Any],
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    csv_path = resolve_local_import_path(str(payload.get("csv_path") or ""), expect_dir=False)
    image_dir = resolve_local_import_path(str(payload.get("image_dir") or ""), expect_dir=True)
    if csv_path.suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="csv_path 必须是 CSV 文件")
    batch_size = max(50, min(int(payload.get("batch_size") or 500), 2000))
    options = {
        "dataset_type": str(payload.get("dataset_type") or "ham10000"),
        "source": str(payload.get("source") or "local_dataset_import"),
        "allow_unmatched_images": bool(payload.get("allow_unmatched_images", False)),
        "allow_augmented_images": bool(payload.get("allow_augmented_images", False)),
        "matched_only": bool(payload.get("matched_only", True)),
        "generate_embeddings": bool(payload.get("generate_embeddings", True)),
        "batch_size": batch_size,
        "image_dir": str(image_dir),
    }
    job = create_import_job(db, "dataset_import", user.id, options | {"csv_path": str(csv_path)})
    job.status = "queued"
    db.commit()
    dataset_update_job_payload(db, job.id, {
        "csv_path": str(csv_path),
        "image_dir": str(image_dir),
        "local_path_import": True,
        "heartbeat_at": datetime.now(timezone.utc).isoformat(),
    })
    background_tasks.add_task(run_dataset_import_job, job.id, str(csv_path), None, options)
    return {"success": True, "job_id": job.id, "message": "本地数据集导入任务已创建，无需重复上传或解压。"}


@app.post("/api/admin/patients/bulk-delete/preview")
def admin_bulk_delete_patients_preview(payload: dict[str, Any], db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    preview_payload = dict(payload or {})
    preview_payload["dry_run"] = True
    result = admin_bulk_delete_patients(preview_payload, db, user)
    return {
        "success": True,
        "matched_patients": result.get("matched_patients", 0),
        "matched_assets": result.get("matched_assets", 0),
        "sample_patients": result.get("sample_patient_ids", []),
        "sample_assets": result.get("sample_assets", []),
        "will_delete_files": bool(payload.get("delete_files", False)),
    }


@app.post("/api/admin/patients/deduplicate")
def admin_deduplicate_patients(payload: dict[str, Any], db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    strategy = str(payload.get("strategy") or "image_id")
    source = str(payload.get("source") or "").strip() or None
    dry_run = bool(payload.get("dry_run", True))
    result = lancedb_service.merge_duplicate_assets(strategy=strategy, source=source, dry_run=dry_run)
    if not dry_run:
        # 资产表去重不绑定单个患者，避免写入不存在的虚拟 patient_id 触发外键错误。
        db.commit()
    return {
        "success": True,
        "dry_run": dry_run,
        "duplicates_found": result.get("duplicates_found", 0),
        "patients_to_merge": 0,
        "assets_to_delete": result.get("assets_to_delete", 0),
        "deleted_assets": result.get("deleted_assets", 0),
        "samples": result.get("samples", []),
    }


@app.post("/api/admin/import-jobs/{job_id}/pause")
def admin_pause_import_job(job_id: str, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    job = db.get(ImportJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="导入任务不存在")
    if job.status in {"completed", "failed", "partial_failed", "cancelled"}:
        return {"success": False, "job": import_job_to_dict(db, job), "message": "任务已结束，不能暂停"}
    update_import_job(db, job_id, status="paused", message="导入任务已暂停")
    return {"success": True, "job": import_job_to_dict(db, db.get(ImportJob, job_id))}


@app.post("/api/admin/import-jobs/{job_id}/resume")
def admin_resume_import_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    job = db.get(ImportJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="导入任务不存在")
    pending_embeddings = sum(
        1 for row in lancedb_service._load_query_rows(max_rows=20000)
        if str(row.get("import_job_id") or "") == job_id
        and not str(row.get("embedding_status") or "").endswith("ready")
        and local_upload_path(str(row.get("image_path") or row.get("file_path") or "")).exists()
    )
    if pending_embeddings:
        update_import_job(db, job_id, status="embedding", message=f"恢复 embedding，待处理 {pending_embeddings} 条")
        background_tasks.add_task(dataset_generate_embeddings_background, job_id, 100)
        return {"success": True, "job": import_job_to_dict(db, db.get(ImportJob, job_id)), "pending_embeddings": pending_embeddings}
    if job.status != "paused":
        return {"success": False, "job": import_job_to_dict(db, job), "message": "该任务没有可恢复的待处理数据"}
    update_import_job(db, job_id, status="running", message="导入任务已恢复")
    return {"success": True, "job": import_job_to_dict(db, db.get(ImportJob, job_id))}


@app.post("/api/admin/import-jobs/{job_id}/cancel")
def admin_cancel_import_job(job_id: str, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin", "hospital", "researcher"))):
    job = db.get(ImportJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="导入任务不存在")
    if job.status in {"completed", "failed", "partial_failed", "cancelled"}:
        return {"success": False, "job": import_job_to_dict(db, job), "message": "任务已结束"}
    update_import_job(db, job_id, status="cancelled", message="导入任务已取消", finished=True)
    return {"success": True, "job": import_job_to_dict(db, db.get(ImportJob, job_id))}


@app.post("/api/admin/import-jobs/{job_id}/mark-failed")
def admin_mark_import_job_failed(job_id: str, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    job = db.get(ImportJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="导入任务不存在")
    update_import_job(db, job_id, status="failed", message="管理员手动标记为 failed", finished=True)
    return {"success": True, "job_id": job_id, "status": "failed"}


@app.post("/api/admin/import/images")
async def import_images(
    files: list[UploadFile] = File(...),
    patient_id: str = Form(""),
    description: str = Form(""),
    data_type: str = Form("image"),
    default_risk_level: str = Form("unknown"),
    diagnosis_label: str = Form(""),
    source: str = Form("image_batch"),
    parent_asset_id: str = Form(""),
    risk_score: int = Form(0),
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital")),
):
    job = create_import_job(db, "images", user.id, {"patient_id": patient_id, "description": description, "diagnosis_label": diagnosis_label, "source": source, "parent_asset_id": parent_asset_id})
    job_id = job.id
    result: dict[str, Any] = {"job_id": job_id, "import_type": "images", "total_count": len(files), "success_count": 0, "failed_count": 0, "skipped_count": 0, "items": [], "errors": []}
    for file in files:
        try:
            original_name = file.filename or "upload.bin"
            if is_ignored_import_file(original_name):
                result["skipped_count"] += 1
                continue
            ext = Path(original_name).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXT:
                result["skipped_count"] += 1
                result["errors"].append({"file": original_name, "error": "不支持的图片格式"})
                add_import_error(db, job_id, original_name, "不支持的图片格式")
                continue
            inferred_patient_id = infer_patient_id(original_name) or patient_id
            if not inferred_patient_id:
                result["failed_count"] += 1
                result["errors"].append({"file": original_name, "error": "无法识别 patient_id"})
                add_import_error(db, job_id, original_name, "无法识别 patient_id")
                continue
            patient_dir = IMAGE_DIR / inferred_patient_id
            patient_dir.mkdir(parents=True, exist_ok=True)
            target_path = patient_dir / f"{int(time.time())}_{make_safe_filename(original_name)}"
            target_path.write_bytes(await file.read())
            public_path = public_upload_path(target_path)
            thumb = make_thumbnail(target_path, FRAME_DIR / inferred_patient_id)
            image_vector, image_model = embed_image(str(target_path))
            text_value = (description or "").strip() or Path(original_name).stem
            text_vector, text_model = embed_text(text_value) if text_value else ([], "")
            multimodal_vector = fuse_vectors([image_vector, text_vector]) if text_vector else image_vector
            vector = multimodal_vector or image_vector or text_vector
            model = image_model if not text_vector else f"{image_model}+{text_model}"
            modal_vectors = {"image_vector": image_vector, "multimodal_vector": vector}
            if text_vector:
                modal_vectors["text_vector"] = text_vector
            item = lancedb_service.add_asset(
                patient_id=inferred_patient_id,
                description=(description or "").strip() or Path(original_name).stem,
                data_type=data_type or "image",
                image_path=public_path,
                thumbnail_path=thumb,
                title_frame_path=thumb or public_path,
                original_filename=os.path.basename(original_name),
                risk_level=default_risk_level or "unknown",
                risk_score=risk_score,
                diagnosis_label=diagnosis_label,
                tags=["image", "batch_import"] + ([diagnosis_label] if diagnosis_label else []),
                source=source or "image_batch",
                meta_json=json.dumps({"job_id": job_id, "filename": original_name, "operator": user.id, "parent_asset_id": parent_asset_id or "", "modal_vectors": modal_vectors}, ensure_ascii=False),
                vector=vector,
                embedding_preview=make_embedding_preview(vector),
                embedding_model=model,
                embedding_status="ready" if model != "deterministic-fallback" else "fallback_ready",
                import_job_id=job_id,
                modality_confidence=modality_confidence_for("image"),
            )
            result["success_count"] += 1
            if len(result["items"]) < 20:
                result["items"].append(compact_item(item))
        except Exception as e:
            result["failed_count"] += 1
            result["errors"].append({"file": file.filename, "error": str(e)})
            add_import_error(db, job_id, file.filename, str(e))
        update_import_job(db, job_id, total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], skipped_count=result["skipped_count"])
    status = "completed" if result["failed_count"] == 0 else ("partial_failed" if result["success_count"] else "failed")
    update_import_job(db, job_id, status=status, message=f"成功 {result['success_count']} / 失败 {result['failed_count']} / 跳过 {result['skipped_count']}", finished=True)
    return result


@app.post("/api/admin/import/csv")
async def import_csv(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    import_type: str = Form(...),
    val_dir: str = Form(""),
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital")),
):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="仅支持 CSV 文件")
    job = create_import_job(db, f"csv:{import_type}", user.id, {"filename": file.filename, "val_dir": val_dir})
    job_id = job.id
    CSV_IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    timer = CsvStageTimer(job_id)
    stage = "read_csv"
    try:
        started = time.perf_counter()
        content = await file.read()
        (CSV_IMPORT_DIR / f"{job_id}_{make_safe_filename(file.filename or 'import.csv')}").write_bytes(content)
        rows = decode_csv_bytes(content)
        timer.mark("read_csv", started)
        if import_type == "patients" and looks_like_ham_metadata_csv(rows):
            stage = "write_lancedb_metadata"
            save_latest_ham_metadata_rows(rows)
            result = import_multimodal_csv_metadata_rows(rows, job_id, user.id, val_dir, db)
            merged_timings = {"read_csv": timer.timings.get("read_csv"), **(result.get("stage_timings") or {})}
            update_import_job_payload(db, job_id, {"stage_timings": merged_timings, "metadata_saved": True, "metadata_count": len(rows), "fields": list(rows[0].keys()) if rows else []})
            update_import_job(db, job_id, status="running", total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], message="自动识别 HAM10000 metadata CSV 导入完成，embedding 后台生成中", finished=False)
            background_tasks.add_task(generate_csv_embeddings_background, job_id)
            return {
                "success": True,
                "job_id": job_id,
                "imported": result["imported"],
                "total_count": result["total_count"],
                "failed_count": result["failed_count"],
                "embedding_status": "pending",
                "metadata_saved": True,
                "metadata_count": len(rows),
                "fields": list(rows[0].keys()) if rows else [],
                "note": "检测到 HAM10000 metadata 字段，已按 metadata-only 导入，embedding 后台生成。",
                "stage_timings": merged_timings,
                "failed_rows": result["failed_rows"],
            }
        if import_type in {"multimodal_index", "lancedb_metadata"}:
            stage = "write_lancedb_metadata"
            result = import_multimodal_csv_metadata_rows(rows, job_id, user.id, val_dir, db)
            merged_timings = {"read_csv": timer.timings.get("read_csv"), **(result.get("stage_timings") or {})}
            result["stage_timings"] = merged_timings
            update_import_job_payload(db, job_id, {"stage_timings": merged_timings})
            update_import_job(
                db,
                job_id,
                status="running",
                total_count=result["total_count"],
                success_count=result["success_count"],
                failed_count=result["failed_count"],
                message="导入完成，embedding 后台生成中",
                finished=False,
            )
            background_tasks.add_task(generate_csv_embeddings_background, job_id)
            return {
                "success": True,
                "job_id": job_id,
                "imported": result["imported"],
                "total_count": result["total_count"],
                "failed_count": result["failed_count"],
                "embedding_status": "pending",
                "stage_timings": merged_timings,
                "failed_rows": result["failed_rows"],
                "message": "导入完成，embedding 后台生成中",
            }
        if import_type == "patients":
            stage = "write_postgres"
            result = import_patients_csv_rows(db, rows, job_id)
            update_import_job(db, job_id, status="completed" if result["failed_count"] == 0 else "partial_failed", total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], message="患者 CSV 导入完成", finished=True)
            return result
        if import_type == "ham10000_metadata":
            stage = "write_lancedb_metadata"
            save_latest_ham_metadata_rows(rows)
            result = import_multimodal_csv_metadata_rows(rows, job_id, user.id, val_dir, db)
            merged_timings = {"read_csv": timer.timings.get("read_csv"), **(result.get("stage_timings") or {})}
            update_import_job_payload(db, job_id, {"stage_timings": merged_timings, "metadata_saved": True, "metadata_count": len(rows), "fields": list(rows[0].keys()) if rows else []})
            update_import_job(db, job_id, status="running", total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], message="HAM10000 metadata CSV 导入完成，embedding 后台生成中", finished=False)
            background_tasks.add_task(generate_csv_embeddings_background, job_id)
            return {
                "success": True,
                "job_id": job_id,
                "imported": result["imported"],
                "total_count": result["total_count"],
                "failed_count": result["failed_count"],
                "embedding_status": "pending",
                "metadata_saved": True,
                "metadata_count": len(rows),
                "fields": list(rows[0].keys()) if rows else [],
                "stage_timings": merged_timings,
                "failed_rows": result["failed_rows"],
            }
        if import_type != "lab_results":
            raise HTTPException(status_code=400, detail="未知 CSV 导入类型")
        stage = "write_lancedb_metadata"
        result: dict[str, Any] = {"job_id": job_id, "import_type": "lab_results_csv", "total_count": len(rows), "success_count": 0, "failed_count": 0, "errors": []}
        batch: list[dict[str, Any]] = []
        failed_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            try:
                patient_id = str(row.get("patient_id") or row.get("id") or "").strip()
                if not patient_id:
                    raise ValueError("patient_id 不能为空")
                content_text = json.dumps(row, ensure_ascii=False)
                batch.append({
                    "patient_id": patient_id,
                    "description": str(row.get("description") or row.get("item") or "检验指标 CSV 行"),
                    "data_type": "structured",
                    "content": content_text,
                    "risk_level": str(row.get("risk_level") or "unknown"),
                    "tags": ["lab_result", "csv"],
                    "source": str(row.get("source") or "csv_import"),
                    "meta_json": json.dumps({"job_id": job_id, "row": row, "operator": user.id}, ensure_ascii=False),
                    "vector": [0.0] * EMBEDDING_DIM,
                    "embedding_preview": [],
                    "embedding_model": "",
                    "embedding_status": "pending",
                    "import_job_id": job_id,
                    "modality_confidence": modality_confidence_for("structured"),
                })
                result["success_count"] += 1
            except Exception as e:
                result["failed_count"] += 1
                err = {"row_index": idx + 2, "image_id": row.get("image_id"), "reason": str(e), "payload": row}
                failed_rows.append(err)
                result["errors"].append({"row": idx + 2, "error": str(e)})
        schema_status = lancedb_service.vector_schema_status()
        if not schema_status.get("ok"):
            raise RuntimeError(str(schema_status.get("message") or "LanceDB vector schema mismatch"))
        written = lancedb_service.bulk_add_assets(batch, batch_size=200) if batch else 0
        add_import_errors_batch(db, job_id, failed_rows[:500])
        update_import_job(db, job_id, status="running", total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], message="检验指标 CSV metadata 导入完成，embedding 后台生成中", finished=False)
        background_tasks.add_task(generate_csv_embeddings_background, job_id)
        return result | {"success": True, "imported": written, "embedding_status": "pending", "failed_rows": failed_rows[:50]}
    except HTTPException:
        update_import_job(db, job_id, status="failed", message="CSV 导入失败", finished=True)
        raise
    except Exception as exc:
        logger.exception("[CSV Import:%s] failed at stage=%s", job_id, stage)
        add_import_error(db, job_id, file.filename, str(exc), payload={"stage": stage})
        update_import_job(db, job_id, status="failed", message=f"{stage}: {exc}", finished=True)
        return {"success": False, "job_id": job_id, "stage": stage, "error": str(exc), "stage_timings": timer.timings}


@app.post("/api/admin/import/zip")
async def import_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    default_patient_id: str = Form(""),
    default_risk_level: str = Form("unknown"),
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital")),
):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="仅支持 ZIP 压缩包")
    job = create_import_job(db, "zip", user.id, {"filename": file.filename, "default_patient_id": default_patient_id})
    job_id = job.id
    ZIP_IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = ZIP_IMPORT_DIR / f"{job_id}_{make_safe_filename(file.filename or 'dataset.zip')}"
    extract_dir = ZIP_IMPORT_DIR / job_id
    stage = "read_zip"
    zip_path.write_bytes(await file.read())
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        stage = "inspect_zip"
        manifest = inspect_zip_import(zip_path)
        update_import_job_payload(db, job_id, {"zip_manifest": manifest})
        update_import_job(db, job_id, message=f"ZIP 预检完成：{manifest['file_count']} files / media {manifest['media_count']} / csv {manifest['csv_count']}")
        stage = "extract_zip"
        with zipfile.ZipFile(zip_path, "r") as z:
            for member in z.namelist():
                if is_unsafe_zip_path(member):
                    raise HTTPException(status_code=400, detail="ZIP 包含不安全路径")
                if is_ignored_import_file(member):
                    continue
            z.extractall(extract_dir)
    except HTTPException:
        update_import_job(db, job_id, status="failed", message="ZIP 包含不安全路径", finished=True)
        raise
    except Exception as e:
        add_import_error(db, job_id, file.filename, str(e), payload={"stage": stage})
        update_import_job(db, job_id, status="failed", message=f"{stage}: {e}", finished=True)
        return {"success": False, "job_id": job_id, "stage": stage, "error": str(e)}
    media_files = find_media_files(extract_dir)
    ham_metadata = find_ham_metadata_csv(extract_dir)
    has_ham_dirs = any(part.lower() in HAM_DIAGNOSIS_CN for p in media_files for part in p.parts)
    cached_ham_map = metadata_by_image_id(load_latest_ham_metadata_rows())
    has_cached_ham_match = bool(cached_ham_map) and any(norm_image_key(p.name) in cached_ham_map for p in media_files)
    if ham_metadata or has_ham_dirs or has_cached_ham_match:
        result = import_ham10000_from_dir(db, extract_dir, job_id, user.id, "kaggle_ham10000_augmented", True, 0, 128, True, "fast")
        update_import_job(db, job_id, status="completed" if result["failed_count"] == 0 else "partial_failed", total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], skipped_count=result["skipped_count"], message="HAM10000 ZIP 自动识别导入完成", finished=True)
        return result
    result: dict[str, Any] = {"job_id": job_id, "import_type": "zip", "total_count": 0, "success_count": 0, "failed_count": 0, "skipped_count": 0, "items": [], "errors": []}
    metadata_path = find_file_by_name(extract_dir, "metadata.csv")
    if metadata_path:
        try:
            csv_result = import_multimodal_csv_metadata_rows(decode_csv_bytes(metadata_path.read_bytes()), job_id, user.id, str(extract_dir), db)
            result["items"].append({"metadata_csv": csv_result})
        except Exception as e:
            result["errors"].append({"file": "metadata.csv", "error": str(e)})
            add_import_error(db, job_id, "metadata.csv", str(e))
    patients_path = find_file_by_name(extract_dir, "patients.csv")
    if patients_path:
        try:
            result["items"].append({"patients_csv": import_patients_csv_rows(db, decode_csv_bytes(patients_path.read_bytes()), job_id)})
        except Exception as e:
            result["errors"].append({"file": "patients.csv", "error": str(e)})
    for path in media_files:
        filename = path.name
        if is_ignored_import_file(path):
            continue
        ext = path.suffix.lower()
        if ext == ".csv":
            continue
        result["total_count"] += 1
        try:
            media_type = ""
            if ext in ALLOWED_IMAGE_EXT:
                media_type = "image"
            elif ext in ALLOWED_VIDEO_EXT:
                media_type = "video"
            elif ext in ALLOWED_AUDIO_EXT:
                media_type = "audio"
            if not media_type:
                result["skipped_count"] += 1
                continue
            item = import_media_file_from_zip(path, extract_dir, media_type, default_patient_id, default_risk_level, job_id)
            result["success_count"] += 1
            if len(result["items"]) < 20:
                result["items"].append(compact_item(item))
        except Exception as e:
            result["failed_count"] += 1
            result["errors"].append({"file": filename, "error": str(e)})
            add_import_error(db, job_id, filename, str(e))
        if result["total_count"] % 100 == 0:
            update_import_job(db, job_id, total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], skipped_count=result["skipped_count"], message=f"ZIP metadata 写入中 {result['total_count']}/{len(media_files)}")
    status = "completed" if result["failed_count"] == 0 else ("partial_failed" if result["success_count"] else "failed")
    if result["success_count"] > 0 or metadata_path:
        update_import_job(db, job_id, status="running", total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], skipped_count=result["skipped_count"], message=f"ZIP metadata 导入完成，成功 {result['success_count']}，embedding 后台生成中", finished=False)
        background_tasks.add_task(generate_csv_embeddings_background, job_id)
    else:
        update_import_job(db, job_id, status=status, message=f"ZIP 导入完成，成功 {result['success_count']}，失败 {result['failed_count']}", finished=True)
    return result | {"success": status != "failed", "embedding_status": "pending" if result["success_count"] > 0 or metadata_path else "not_started"}


@app.post("/api/admin/import/ham10000")
async def import_ham10000(
    file: UploadFile = File(...),
    default_source: str = Form("kaggle_ham10000_augmented"),
    create_patients: bool = Form(True),
    max_items: int = Form(0),
    batch_size: int = Form(128),
    generate_thumbnails: bool = Form(True),
    embedding_mode: str = Form("fast"),
    db: Session = Depends(get_db),
    user: AppUser = Depends(require_roles("admin", "hospital", "researcher")),
):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="HAM10000 导入当前仅支持 ZIP")
    embedding_mode = "real" if embedding_mode == "real" else "fast"
    job = create_import_job(db, "ham10000", user.id, {"filename": file.filename, "source": default_source, "max_items": max_items, "create_patients": create_patients, "generate_thumbnails": generate_thumbnails, "embedding_mode": embedding_mode})
    job_id = job.id
    zip_path = ZIP_IMPORT_DIR / f"{job_id}_{make_safe_filename(file.filename or 'ham10000.zip')}"
    extract_dir = ZIP_IMPORT_DIR / job_id
    ZIP_IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(await file.read())
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            for member in z.namelist():
                if is_unsafe_zip_path(member):
                    raise HTTPException(status_code=400, detail="ZIP 包含不安全路径")
            z.extractall(extract_dir)
        result = import_ham10000_from_dir(db, extract_dir, job_id, user.id, default_source, create_patients, max_items, max(1, batch_size), generate_thumbnails, embedding_mode)
        status = "completed" if result["failed_count"] == 0 else ("partial_failed" if result["success_count"] else "failed")
        update_import_job(db, job_id, status=status, total_count=result["total_count"], success_count=result["success_count"], failed_count=result["failed_count"], skipped_count=result["skipped_count"], message="HAM10000 导入完成", finished=True)
        return result
    except HTTPException:
        update_import_job(db, job_id, status="failed", message="HAM10000 ZIP 导入失败", finished=True)
        raise
    except Exception as e:
        add_import_error(db, job_id, file.filename, str(e))
        update_import_job(db, job_id, status="failed", message=str(e), finished=True)
        raise HTTPException(status_code=400, detail=f"HAM10000 导入失败: {str(e)}")


def _threshold_jag_int(value: Any) -> int | None:
    try:
        if value in (None, "", "-", "unknown"):
            return None
        return int(float(value))
    except Exception:
        return None


def _threshold_jag_plan(payload: ThresholdJAGRequest) -> SearchPlan:
    raw_query = payload.query or ""
    plan = fallback_plan(raw_query, payload.top_k or 8)
    plan.original_query = raw_query
    plan.top_k = min(max(int(plan.top_k or payload.top_k or 8), 1), 50)
    return plan


def _threshold_jag_filters(payload: ThresholdJAGRequest, plan: SearchPlan) -> dict[str, Any]:
    filters = dict(plan.filters or {})
    if payload.risk_level:
        filters["risk_level"] = payload.risk_level
    if payload.diagnosis_label:
        filters["diagnosis_label"] = payload.diagnosis_label
    if payload.data_type:
        filters["data_type"] = payload.data_type
    query_name = detect_name_filter([normalize_metadata(row) for row in lancedb_service._load_query_rows(max_rows=20000)], payload.query or "")
    if query_name and not filters.get("name"):
        filters["name"] = query_name
    return {k: v for k, v in filters.items() if v not in (None, "")}


THRESHOLD_JAG_MAX_PREFILTER_ROWS = 20000


def _threshold_jag_candidate_limit(top_k: int, filters: dict[str, Any]) -> int:
    # Candidate pool is intentionally independent from top_k so top-1 is always the first item of top-2/top-N.
    return THRESHOLD_JAG_MAX_PREFILTER_ROWS


def _threshold_jag_vector(row: dict[str, Any] | None) -> list[float]:
    if not row:
        return []
    for key in ("multimodal_vector", "image_vector", "text_vector", "vector"):
        value = row.get(key)
        if isinstance(value, list) and any(value):
            return value
    return []


def _threshold_jag_query_text(payload: ThresholdJAGRequest, plan: SearchPlan) -> str:
    return plan.rewritten_query or _strip_top_k(payload.query or "") or payload.query or "threshold jag"


def _threshold_jag_query_vector(payload: ThresholdJAGRequest, plan: SearchPlan, anchor_record: dict[str, Any] | None) -> list[float]:
    anchor_vector = _threshold_jag_vector(anchor_record) if plan.use_anchor_vector else []
    if anchor_vector:
        return anchor_vector
    return deterministic_query_vector(_threshold_jag_query_text(payload, plan))


def _threshold_jag_prefiltered_items(payload: ThresholdJAGRequest, filters: dict[str, Any], patient_filter: str | None, candidate_limit: int) -> list[dict[str, Any]]:
    if hasattr(lancedb_service, "_filtered_rows"):
        return lancedb_service._filtered_rows(
            patient_id=patient_filter,
            data_type=filters.get("data_type") or None,
            risk_level=filters.get("risk_level") or None,
            diagnosis_label=filters.get("diagnosis_label") or None,
            source=payload.source or None,
            sex=filters.get("sex") or None,
            localization=filters.get("localization") or None,
            age_min=_threshold_jag_int(filters.get("age_gte") or filters.get("age_min")),
            age_max=_threshold_jag_int(filters.get("age_lte") or filters.get("age_max")),
            include_multimodal_inputs=False,
            max_rows=candidate_limit,
        )
    return lancedb_service.list_assets(
        patient_id=patient_filter,
        data_type=filters.get("data_type") or None,
        risk_level=filters.get("risk_level") or None,
        diagnosis_label=filters.get("diagnosis_label") or None,
        source=payload.source or None,
        sex=filters.get("sex") or None,
        localization=filters.get("localization") or None,
        age_min=_threshold_jag_int(filters.get("age_gte") or filters.get("age_min")),
        age_max=_threshold_jag_int(filters.get("age_lte") or filters.get("age_max")),
        keyword=None,
        limit=min(candidate_limit, 500),
        include_multimodal_inputs=False,
    )


def _threshold_jag_same_anchor(item: dict[str, Any], anchor_record: dict[str, Any] | None) -> bool:
    if not anchor_record:
        return False
    checks = ["id", "patient_id", "image_id", "lesion_id"]
    return any(anchor_record.get(k) and item.get(k) and str(anchor_record.get(k)).lower() == str(item.get(k)).lower() for k in checks)


def _threshold_jag_item_payload(item: dict[str, Any], score: float, retrieval_score: float, text_score: float, vector_score: float, jag_score: float, threshold: float, jag_detail: dict[str, Any], breakdown: dict[str, Any], decision: str) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "short_id": item.get("short_id"),
        "name": item.get("name") or metadata_name_from_meta(item.get("meta_json"), str(item.get("patient_id") or "")),
        "patient_id": item.get("patient_id"),
        "data_type": item.get("data_type"),
        "diagnosis_label": item.get("diagnosis_label"),
        "lesion_id": item.get("lesion_id"),
        "image_id": item.get("image_id"),
        "dx_type": item.get("dx_type"),
        "age": item.get("age"),
        "sex": item.get("sex"),
        "localization": item.get("localization"),
        "risk_level": item.get("risk_level"),
        "risk_score": item.get("risk_score"),
        "description": item.get("description") or item.get("title"),
        "content": item.get("content"),
        "parsed_text": item.get("parsed_text"),
        "image_path": item.get("image_path"),
        "thumbnail_path": item.get("thumbnail_path"),
        "title_frame_path": item.get("title_frame_path"),
        "original_filename": item.get("original_filename"),
        "source": item.get("source"),
        "tags": item.get("tags") or [],
        "embedding_status": item.get("embedding_status"),
        "embedding_model": item.get("embedding_model"),
        "embedding_count": len(item.get("vector") or []) if isinstance(item.get("vector"), list) else len(item.get("embedding_preview") or []),
        "vector_field_used": breakdown.get("vector_field_used"),
        "used_vector_fallback": breakdown.get("used_vector_fallback", False),
        "similarity": round(vector_score, 4),
        "final": round(score, 4),
        "jag": round(jag_score, 4),
        "score": round(score, 4),
        "final_score": round(score, 4),
        "vector_score": round(vector_score, 4),
        "vector_similarity": round(vector_score, 4),
        "retrieval_score": round(retrieval_score, 4),
        "keyword_score": round(text_score, 4),
        "jag_score": round(jag_score, 4),
        "jag_threshold": round(threshold, 4),
        "jag_passed": bool(jag_score >= threshold),
        "matched_conditions": jag_detail.get("matched_conditions") or [],
        "failed_conditions": jag_detail.get("failed_conditions") or [],
        "missing_conditions": jag_detail.get("missing_conditions") or [],
        "risk_bonus": breakdown.get("risk_bonus", 0.0),
        "media_bonus": breakdown.get("media_bonus", 0.0),
        "freshness_score": breakdown.get("freshness_score", 0.0),
        "modality_confidence": breakdown.get("modality_confidence", 0.0),
        "score_breakdown": breakdown,
        "jag_decision": decision,
    }


@app.post("/api/threshold-jag/evaluate", response_model=ThresholdJAGResponse)
def threshold_jag_evaluate(payload: ThresholdJAGRequest, user: AppUser = Depends(require_roles("admin", "hospital", "doctor"))):
    plan = _threshold_jag_plan(payload)
    filters = _threshold_jag_filters(payload, plan)
    jag_filters = {k: filters.get(k) for k in ["risk_level", "diagnosis_label", "sex", "age_gte", "age_lte", "localization"] if filters.get(k) not in (None, "")}
    threshold = dynamic_jag_threshold(jag_filters, payload.threshold)
    top_k = min(max(int(plan.top_k or payload.top_k or 8), 1), 50)
    anchor_record = None
    if plan.use_anchor_vector and plan.anchor:
        anchor_record = anchor_resolver_service.resolve_anchor(plan.anchor)
    if anchor_record and not payload.data_type and not filters.get("data_type"):
        anchor_type = str(anchor_record.get("data_type") or anchor_record.get("modality") or "").strip().lower()
        if anchor_type in {"image", "text", "report", "structured"}:
            filters["data_type"] = anchor_type
    candidate_limit = _threshold_jag_candidate_limit(top_k, filters)
    patient_filter = payload.patient_id or None
    if plan.use_anchor_vector and plan.anchor and str(plan.anchor.ref_type) == "patient_id" and not payload.patient_id:
        patient_filter = None
    items = _threshold_jag_prefiltered_items(payload, filters, patient_filter, candidate_limit)
    evidence: list[dict[str, Any]] = []
    query_text = _threshold_jag_query_text(payload, plan)
    query_vector = _threshold_jag_query_vector(payload, plan, anchor_record)
    skipped_no_vector = 0
    skipped_invalid_vector = 0
    for item in items:
        item = normalize_metadata(item)
        if _threshold_jag_same_anchor(item, anchor_record):
            continue
        if not smart_filter_matches(item, {k: v for k, v in filters.items() if k in {"sex", "age_gte", "age_lte", "age_min", "age_max", "localization", "risk_level", "diagnosis_label", "data_type", "name"}}):
            continue
        text_score = keyword_signal(query_text, item)
        if not asset_embedding_ready_for_retrieval(item):
            skipped_no_vector += 1
            continue
        asset_vector, actual_field, used_fallback, vector_reason = row_vector_with_field(item, "image_vector", fallback_vector_fields=["multimodal_vector", "vector"])
        if not asset_vector:
            if vector_reason == "missing_vector":
                skipped_no_vector += 1
            else:
                skipped_invalid_vector += 1
            continue
        if len(asset_vector) != len(query_vector):
            skipped_invalid_vector += 1
            continue
        vector_score = cosine_similarity(query_vector, asset_vector)
        risk_prior = risk_prior_score(item.get("risk_level"))
        modality_confidence = float(item.get("modality_confidence") or modality_confidence_for(item.get("data_type")))
        fresh = freshness_score(item)
        jag_detail = compute_jag_score(item, jag_filters)
        jag_score = float(jag_detail.get("jag_score") or 0.0)
        retrieval_score = min(1.0, 0.32 * vector_score + 0.28 * text_score + 0.28 * jag_score + 0.07 * risk_prior + 0.03 * modality_confidence + 0.02 * fresh)
        score = final_rank_score(retrieval_score, jag_score)
        decision = "pass_threshold" if jag_score >= threshold else "below_threshold"
        if payload.mode == "active":
            run_at = datetime.now(timezone.utc).isoformat()
            lancedb_service.update_asset_jag_result(str(item.get("id")), round(jag_score, 4), decision, run_at)
        breakdown = {
            "vector_score": round(vector_score, 4),
            "retrieval_score": round(retrieval_score, 4),
            "jag_score": round(jag_score, 4),
            "keyword_score": round(text_score, 4),
            "risk_bonus": round(risk_prior, 4),
            "media_bonus": round(modality_confidence, 4),
            "freshness_score": round(fresh, 4),
            "modality_confidence": round(modality_confidence, 4),
            "candidate_limit": candidate_limit,
            "query_text": query_text,
            "formula": "three_stage_threshold_jag: stable candidate pool -> anchor/query vector + JAG rerank -> post filter + top_k",
            "vector_field_used": actual_field,
            "used_vector_fallback": used_fallback,
        }
        evidence.append(_threshold_jag_item_payload(item, score, retrieval_score, text_score, vector_score, jag_score, threshold, jag_detail, breakdown, decision))
    evidence.sort(
        key=lambda x: (
            -float(x.get("final_score") or x.get("score") or 0.0),
            -float(x.get("jag_score") or 0.0),
            -float(x.get("vector_score") or 0.0),
            -float(x.get("keyword_score") or 0.0),
            str(x.get("patient_id") or "").lower(),
            str(x.get("image_id") or "").lower(),
        )
    )
    total_candidates = len(items)
    scored_count = len(evidence)
    evidence = evidence[:top_k]
    score = evidence[0]["score"] if evidence else 0.0
    passed = any(bool(item.get("jag_passed")) for item in evidence)
    decision = "pass_threshold" if passed else "below_threshold"
    return ThresholdJAGResponse(
        enabled=True,
        mode=payload.mode,
        score=score,
        passed=passed,
        decision=decision,
        evidence=evidence,
        message=(
            f"Threshold JAG completed: returned top {len(evidence)} assets from {total_candidates} prefiltered candidates. "
            f"Filters={filters or {}}; candidate_limit={candidate_limit}."
        ),
        candidate_count=total_candidates,
        total_candidates=total_candidates,
        filters=filters,
        plan=smart_plan_dict(plan),
        meta={
            "threshold_jag": True,
            "three_stage": True,
            "candidate_limit": candidate_limit,
            "requested_top_k": top_k,
            "anchor_found": bool(anchor_record),
            "anchor_patient_id": anchor_record.get("patient_id") if anchor_record else None,
            "query_text": query_text,
            "name_filter": filters.get("name"),
            "scored_count": scored_count,
            "skipped_no_vector": skipped_no_vector,
            "skipped_invalid_vector": skipped_invalid_vector,
            "warning": "没有可用向量，建议先运行“修复 no vector”。" if scored_count == 0 else None,
        },
    )

@app.post("/api/auth/login", response_model=LoginResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.execute(select(AppUser).where(AppUser.username == req.username)).scalar_one_or_none()
    if not user or user.password_hash != hash_password(req.password):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    return LoginResponse(status="ok", user=user_to_out(user), demo_token=user.id)


@app.post("/api/auth/register", response_model=LoginResponse)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    username = req.username.strip()
    password = req.password.strip()
    display_name = req.display_name.strip() or username
    role = canonical_role(req.role)
    if not username or not password:
        raise HTTPException(status_code=400, detail="用户名和密码不能为空")
    if role not in {"patient", "doctor", "hospital", "admin", "researcher"}:
        raise HTTPException(status_code=400, detail="角色无效")
    if db.execute(select(AppUser).where(AppUser.username == username)).scalar_one_or_none():
        raise HTTPException(status_code=409, detail="用户名已存在")
    patient_id = (req.patient_id or "").strip() or None
    if role == "patient":
        if not patient_id:
            patient_id = f"p{int(time.time())}"
        if not db.get(Patient, patient_id):
            db.add(Patient(
                id=patient_id,
                name=display_name,
                age=0,
                department=req.department or "待分配科室",
                diagnosis="注册待补充",
                stage="新注册患者",
                risk_level="稳定",
                symptoms=[],
                medications=[],
            ))
    uid = f"u_{role}_{uuid.uuid4().hex[:10]}"
    user = AppUser(
        id=uid,
        username=username,
        password_hash=hash_password(password),
        role=role,
        active_role=role,
        display_name=display_name,
        patient_id=patient_id if role == "patient" else None,
        department=req.department or None,
        is_active=True,
    )
    db.add(user)
    db.flush()
    db.add(UserRole(user_id=user.id, role=role))
    db.commit()
    db.refresh(user)
    return LoginResponse(status="ok", user=user_to_out(user), demo_token=user.id)


@app.get("/api/auth/me", response_model=UserOut)
def me(user: AppUser = Depends(get_current_user)):
    return user_to_out(user)


@app.post("/api/auth/switch-role")
def switch_role(req: SwitchRoleRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    roles = get_user_roles(db, user)
    requested = canonical_role(req.role)
    if requested not in roles:
        raise HTTPException(status_code=403, detail="当前账号没有该角色权限")
    user.active_role = requested
    db.commit()
    db.refresh(user)
    return {"message": "角色切换成功", "active_role": requested, "roles": roles, "user": user_to_out(user).model_dump()}


@app.get("/api/patients")
def list_patients(q: str | None = Query(default=None), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    if active_role(user) == "patient":
        p = get_patient_or_404(db, user.patient_id or "")
        return {"patients": [patient_to_out(p).model_dump()]}
    stmt = select(Patient)
    if q:
        like = f"%{q}%"
        stmt = select(Patient).where(or_(Patient.name.ilike(like), Patient.department.ilike(like), Patient.diagnosis.ilike(like), Patient.risk_level.ilike(like)))
    rows = db.execute(stmt).scalars().all()
    rows.sort(key=lambda p: (-risk_rank(p.risk_level), p.updated_at or p.created_at or datetime.min, p.id), reverse=False)
    return {"patients": [patient_to_out(p).model_dump() for p in rows], "online_count": online_counts(db).get("total", 0)}


@app.post("/api/patients")
def create_patient(req: PatientCreate, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("doctor", "admin", "hospital"))):
    if db.get(Patient, req.id):
        raise HTTPException(status_code=409, detail="该 patient id 已存在")
    patient = Patient(**req.model_dump())
    db.add(patient)
    db.add(ActionLog(patient_id=req.id, title="创建患者档案", content=f"{user.display_name} 创建 {req.name} 的文本随访档案。", trace_type="patient_create"))
    db.commit(); db.refresh(patient)
    return patient_to_out(patient)


@app.post("/api/patient-chat", response_model=PatientChatResponse)
def patient_chat(req: PatientChatRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    assert_patient_scope(user, req.patient_id)
    patient = get_patient_or_404(db, req.patient_id)
    contexts = rag_search_db(db, f"{patient.diagnosis} {patient.stage} {req.message}", top_k=5)
    msgs = recent_messages(db, req.patient_id)
    result = assess_patient_chat(patient, req.message, msgs, contexts)
    data = result.data
    new_status = data.get("patient_status") or data.get("risk_level") or patient.risk_level
    if new_status and new_status != patient.risk_level:
        db.add(ActionLog(patient_id=req.patient_id, title=f"患者状态自动调整：{patient.risk_level} → {new_status}", content=f"AI 根据最新文本和 RAG 上下文动态调整状态。风险评分：{data.get('risk_score')}。", trace_type="state_change", payload={"from": patient.risk_level, "to": new_status, "ai_used": result.ai_used, "model": result.model, "contexts": contexts}))
        patient.risk_level = new_status
    db.add(ChatMessage(patient_id=req.patient_id, role="user", content=req.message, risk_level=data.get("risk_level"), need_doctor=bool(data.get("need_doctor")), meta={"risk_score": data.get("risk_score"), "model": result.model, "ai_used": result.ai_used}))
    db.add(ChatMessage(patient_id=req.patient_id, role="assistant", content=data.get("reply", "已收到，我会继续记录并提醒医生端关注。"), risk_level=data.get("risk_level"), need_doctor=bool(data.get("need_doctor")), meta={"follow_up_questions": data.get("follow_up_questions", []), "follow_up_time": data.get("follow_up_time"), "patient_status": new_status, "model": result.model, "ai_used": result.ai_used, "retrieved_knowledge": contexts}))
    db.add(ActionLog(patient_id=req.patient_id, title=f"RAG+AI 文本评估：{data.get('risk_level')}", content=f"患者输入：{req.message}；状态：{new_status}；评分：{data.get('risk_score')}；建议：{data.get('follow_up_time')}。", trace_type="rag_ai_patient_chat", payload=data | {"ai_used": result.ai_used, "model": result.model, "contexts": contexts}))
    mcp_log(db, "rag.search", req.patient_id, {"query": req.message, "top_k": 5}, {"contexts": contexts})
    mcp_log(db, "risk.assess", req.patient_id, {"message": req.message, "patient_id": req.patient_id}, data, "success" if result.ai_used else "fallback")
    db.commit()
    return PatientChatResponse(reply=data.get("reply", "已收到。"), risk_level=data.get("risk_level", patient.risk_level), risk_score=int(data.get("risk_score", 0)), need_doctor=bool(data.get("need_doctor", False)), follow_up_time=data.get("follow_up_time", "按计划随访"), follow_up_questions=data.get("follow_up_questions", []), patient_status=new_status, model=result.model, ai_used=result.ai_used, retrieved_knowledge=contexts)


@app.post("/api/doctor-analysis", response_model=DoctorAnalysisResponse)
def doctor_analysis(req: DoctorAnalysisRequest, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("doctor", "admin"))):
    patient = get_patient_or_404(db, req.patient_id)
    contexts = rag_search_db(db, f"{patient.department} {patient.diagnosis} {patient.stage} {' '.join(patient.symptoms or [])}", top_k=5)
    result = ai_doctor_analysis(patient, recent_messages(db, req.patient_id), contexts)
    data = result.data
    suggested = data.get("suggested_state") or data.get("risk_level") or patient.risk_level
    # 医生端 AI 分析只给出“建议状态”，不自动改库；状态必须由医生确认预警/手动调整后才改变。
    db.add(ActionLog(patient_id=req.patient_id, title=f"医生端 AI 分析：建议 {suggested}", content=f"AI Console 已完成患者风险分析。评分：{data.get('risk_score')}；建议：{data.get('recommendation', '建议医生复核。')}", trace_type="ai_console_analysis", payload=data | {"model": result.model, "contexts": contexts}))
    db.commit()
    return DoctorAnalysisResponse(summary=data.get("summary", "暂无摘要"), risk_level=data.get("risk_level", patient.risk_level), risk_score=int(data.get("risk_score", 0)), risk_signals=data.get("risk_signals", []), risk_explanation=data.get("risk_explanation", "暂无解释"), recommendation=data.get("recommendation", "建议医生复核。"), suggested_state=suggested, next_actions=data.get("next_actions", []), model=result.model, ai_used=result.ai_used, retrieved_knowledge=contexts)


@app.get("/api/action-logs")
def action_logs(patient_id: str = Query(default="p001"), limit: int = Query(default=50), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    assert_patient_scope(user, patient_id); get_patient_or_404(db, patient_id)
    logs = db.execute(select(ActionLog).where(ActionLog.patient_id == patient_id).order_by(ActionLog.created_at.desc(), ActionLog.id.desc()).limit(limit)).scalars().all()
    return {"patient_id": patient_id, "logs": [log_out(x) for x in reversed(logs)]}


@app.get("/api/conversations")
def conversations(patient_id: str = Query(default="p001"), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    assert_patient_scope(user, patient_id); get_patient_or_404(db, patient_id)
    rows = db.execute(select(ChatMessage).where(ChatMessage.patient_id == patient_id).order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())).scalars().all()
    return {"patient_id": patient_id, "messages": [ChatMessageOut(id=x.id, role=x.role, content=x.content, risk_level=x.risk_level, need_doctor=x.need_doctor, meta=x.meta or {}, created_at=x.created_at).model_dump() for x in rows]}


@app.get("/api/realtime/patient/{patient_id}")
def realtime_patient(patient_id: str, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    assert_patient_scope(user, patient_id)
    patient = get_patient_or_404(db, patient_id)
    logs = db.execute(select(ActionLog).where(ActionLog.patient_id == patient_id).order_by(ActionLog.created_at.desc(), ActionLog.id.desc()).limit(8)).scalars().all()
    messages = db.execute(select(ChatMessage).where(ChatMessage.patient_id == patient_id).order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc()).limit(6)).scalars().all()
    latest_ai = next((m for m in messages if m.role == "assistant"), None)
    latest_user = next((m for m in messages if m.role == "user"), None)
    return {"patient": patient_to_out(patient).model_dump(), "latest_user_message": latest_user.content if latest_user else None, "latest_ai_reply": latest_ai.content if latest_ai else None, "latest_ai_meta": latest_ai.meta if latest_ai else {}, "logs": [log_out(x) for x in reversed(logs)]}


@app.post("/api/doctor-actions", response_model=DoctorActionResponse)
def doctor_action(req: DoctorActionRequest, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("doctor", "admin"))):
    patient = get_patient_or_404(db, req.patient_id)
    title_map = {"start_followup": "医生发起人工回访", "confirm_alert": "医生确认预警", "create_plan": "医生生成随访计划", "mark_stable": "医生标记患者稳定", "set_level": "医生手动调整患者状态"}
    content_map = {"start_followup": "已生成医生回访任务，并通知患者补充关键症状、体温、照片或用药信息。", "confirm_alert": "医生已确认当前预警，系统继续追踪后续对话、指标和处置结果。", "create_plan": "已生成连续随访计划：今日补充关键症状，明日复核趋势，异常时自动升级预警。", "mark_stable": "医生已判断当前风险可降级观察，系统将按常规随访继续记录。", "set_level": f"医生将患者状态调整为：{req.target_level or patient.risk_level}。"}
    old_level = patient.risk_level
    if req.action_type == "mark_stable":
        patient.risk_level = "稳定"
    elif req.action_type == "set_level" and req.target_level:
        patient.risk_level = req.target_level
    elif req.action_type == "confirm_alert" and req.target_level:
        # 确认预警时同步采用医生工作台当前选择的预警等级。
        patient.risk_level = req.target_level
    note = content_map[req.action_type]
    if patient.risk_level != old_level:
        note += f" 状态已由 {old_level} 调整为 {patient.risk_level}。"
    note += (f" 医生备注：{req.note}" if req.note else "")
    log = ActionLog(patient_id=req.patient_id, title=title_map[req.action_type], content=f"{user.display_name}：{note}", trace_type="doctor_action", payload=req.model_dump() | {"operator": user.id})
    db.add(log); db.add(DoctorNote(patient_id=req.patient_id, doctor_name=user.display_name, content=note)); db.commit(); db.refresh(log); db.refresh(patient)
    return DoctorActionResponse(status="ok", patient=patient_to_out(patient), log_id=log.id)


@app.post("/api/knowledge", response_model=KnowledgeOut)
def create_knowledge(req: KnowledgeCreate, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("doctor", "admin", "hospital", "researcher"))):
    item = KnowledgeText(**req.model_dump())
    db.add(item); db.flush(); create_chunks_for_knowledge(db, item)
    db.add(ActionLog(patient_id="p001", title="知识库新增", content=f"{user.display_name} 新增知识：{item.title}", trace_type="knowledge_create", payload={"knowledge_id": item.id}))
    db.commit(); db.refresh(item)
    return KnowledgeOut(id=item.id, title=item.title, content=item.content, source=item.source, tags=item.tags or [], created_at=item.created_at)


@app.get("/api/knowledge")
def search_knowledge(q: str | None = Query(default=None), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    stmt = select(KnowledgeText).order_by(KnowledgeText.id.asc())
    if q:
        like = f"%{q}%"
        stmt = select(KnowledgeText).where(or_(KnowledgeText.title.ilike(like), KnowledgeText.content.ilike(like), KnowledgeText.source.ilike(like))).order_by(KnowledgeText.id.asc())
    rows = db.execute(stmt).scalars().all()
    return {"items": [KnowledgeOut(id=x.id, title=x.title, content=x.content, source=x.source, tags=x.tags or [], created_at=x.created_at).model_dump() for x in rows]}


@app.post("/api/rag/search")
def rag_search(req: RagSearchRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    if req.patient_id: assert_patient_scope(user, req.patient_id)
    contexts = rag_search_db(db, req.query, req.top_k)
    call = mcp_log(db, "rag.search", req.patient_id, req.model_dump(), {"contexts": contexts})
    db.commit()
    return {"query": req.query, "contexts": contexts, "mcp_call_id": call.id}


@app.post("/api/rag/answer", response_model=RagAnswerResponse)
def rag_answer_api(req: RagAnswerRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    if req.patient_id: assert_patient_scope(user, req.patient_id)
    contexts = rag_search_db(db, req.query, req.top_k)
    result = rag_answer(req.query, contexts)
    call = mcp_log(db, "rag.answer", req.patient_id, req.model_dump(), result.data, "success" if result.ai_used else "fallback")
    db.commit()
    return RagAnswerResponse(answer=result.data.get("answer", ""), contexts=[RagSearchResult(**c) for c in contexts], model=result.model, ai_used=result.ai_used)


@app.get("/api/mcp/tools")
def list_mcp_tools(db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    rows = db.execute(select(McpTool).order_by(McpTool.category, McpTool.name)).scalars().all()
    return {"tools": [McpToolOut(id=t.id, name=t.name, display_name=t.display_name, version=t.version, category=t.category, description=t.description, input_schema=t.input_schema or {}, output_schema=t.output_schema or {}, required_role=t.required_role, enabled=t.enabled, endpoint=t.endpoint, created_at=t.created_at).model_dump() for t in rows]}


@app.post("/api/mcp/tools", response_model=McpToolOut)
def register_mcp_tool(req: McpToolCreate, db: Session = Depends(get_db), user: AppUser = Depends(require_roles("admin"))):
    if db.execute(select(McpTool).where(McpTool.name == req.name)).scalar_one_or_none():
        raise HTTPException(status_code=409, detail="工具名已存在")
    tool = McpTool(**req.model_dump())
    db.add(tool); db.commit(); db.refresh(tool)
    return McpToolOut(id=tool.id, name=tool.name, display_name=tool.display_name, version=tool.version, category=tool.category, description=tool.description, input_schema=tool.input_schema or {}, output_schema=tool.output_schema or {}, required_role=tool.required_role, enabled=tool.enabled, endpoint=tool.endpoint, created_at=tool.created_at)


def _role_rank(role: str) -> int:
    return {"patient": 1, "doctor": 2, "researcher": 2, "hospital": 3, "admin": 4}.get(canonical_role(role), 0)


@app.post("/api/mcp/execute", response_model=McpToolExecuteResponse)
def execute_mcp(req: McpToolExecuteRequest, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    tool = db.execute(select(McpTool).where(McpTool.name == req.tool_name)).scalar_one_or_none()
    if not tool or not tool.enabled:
        raise HTTPException(status_code=404, detail="工具不存在或已禁用")
    if _role_rank(active_role(user)) < _role_rank(tool.required_role):
        raise HTTPException(status_code=403, detail=f"调用该工具需要 {tool.required_role} 权限")
    if req.patient_id: assert_patient_scope(user, req.patient_id)
    started = time.time(); result: dict[str, Any]
    status = "success"
    try:
        if req.tool_name == "rag.search":
            result = {"contexts": rag_search_db(db, req.arguments.get("query", ""), int(req.arguments.get("top_k", 5)))}
        elif req.tool_name == "risk.assess":
            pid = req.patient_id or req.arguments.get("patient_id")
            patient = get_patient_or_404(db, pid)
            msg = req.arguments.get("message", "")
            result = rule_assess(msg) | {"patient_id": pid}
        elif req.tool_name == "multimodal.parse_text":
            input_id = int(req.arguments.get("input_id"))
            item = db.get(MultimodalInput, input_id)
            if not item: raise HTTPException(status_code=404, detail="input_id 不存在")
            parsed = item.text_content or item.parsed_text or "当前文件仅记录元数据，尚未接入 OCR/ASR。"
            item.parsed_text = parsed; item.parse_status = "parsed"
            result = {"input_id": input_id, "parsed_text": parsed, "parse_status": item.parse_status}
        elif req.tool_name == "notification.mock":
            result = {"sent": True, "channel": "demo_console", "message": req.arguments.get("message", "已生成预警通知")}
        else:
            result = {"message": "外部 MCP endpoint 已注册；当前 demo 未实际转发 HTTP。", "endpoint": tool.endpoint, "arguments": req.arguments}
    except Exception as e:
        status = "error"; result = {"error": str(e)}
    result["latency_ms"] = int((time.time() - started) * 1000)
    call = mcp_log(db, req.tool_name, req.patient_id, req.model_dump(), result, status)
    db.commit()
    if status == "error": raise HTTPException(status_code=500, detail=result)
    return McpToolExecuteResponse(status=status, tool_name=req.tool_name, result=result, call_id=call.id)


@app.get("/api/mcp/calls")
def list_mcp_calls(patient_id: str | None = None, limit: int = 30, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    if patient_id: assert_patient_scope(user, patient_id)
    stmt = select(McpToolCall).order_by(McpToolCall.created_at.desc(), McpToolCall.id.desc()).limit(limit)
    if patient_id:
        stmt = select(McpToolCall).where(McpToolCall.patient_id == patient_id).order_by(McpToolCall.created_at.desc(), McpToolCall.id.desc()).limit(limit)
    rows = db.execute(stmt).scalars().all()
    return {"calls": [{"id": x.id, "patient_id": x.patient_id, "tool_name": x.tool_name, "status": x.status, "request_payload": x.request_payload, "response_payload": x.response_payload, "created_at": x.created_at} for x in rows]}


@app.post("/api/multimodal/text", response_model=MultimodalInputOut)
def create_multimodal_text(req: MultimodalTextCreate, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    assert_patient_scope(user, req.patient_id); get_patient_or_404(db, req.patient_id)
    item = MultimodalInput(patient_id=req.patient_id, input_type=req.input_type, text_content=req.text_content, parsed_text=req.text_content, parse_status="parsed", meta=req.meta, created_by=user.id)
    db.add(item); db.flush()
    db.add(ActionLog(patient_id=req.patient_id, title="多模态文本输入入库", content=f"{user.display_name} 上传/录入 {req.input_type}，已写入多模态输入表。", trace_type="multimodal_input", payload={"input_id": item.id, "type": req.input_type}))
    mcp_log(db, "multimodal.parse_text", req.patient_id, {"input_id": item.id, "type": req.input_type}, {"parsed_text": req.text_content, "parse_status": "parsed"})
    db.commit(); db.refresh(item)
    return MultimodalInputOut(id=item.id, patient_id=item.patient_id, input_type=item.input_type, original_filename=item.original_filename, mime_type=item.mime_type, text_content=item.text_content, parsed_text=item.parsed_text, parse_status=item.parse_status, meta=item.meta or {}, created_by=item.created_by, created_at=item.created_at)


@app.post("/api/multimodal/upload", response_model=MultimodalInputOut)
async def upload_multimodal(patient_id: str, input_type: str = "image", file: UploadFile = File(...), db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    assert_patient_scope(user, patient_id); get_patient_or_404(db, patient_id)
    safe_name = f"{int(time.time())}_{hashlib.sha1((file.filename or 'file').encode()).hexdigest()[:8]}_{file.filename or 'upload.bin'}"
    stored_path = UPLOAD_DIR / safe_name
    content = await file.read()
    stored_path.write_bytes(content)
    parsed_text = None
    parse_status = "metadata_only"
    if (file.content_type or "").startswith("text/") or safe_name.lower().endswith((".txt", ".md", ".csv")):
        try:
            parsed_text = content.decode("utf-8")[:8000]
            parse_status = "parsed"
        except Exception:
            parsed_text = None
    item = MultimodalInput(patient_id=patient_id, input_type=input_type, original_filename=file.filename, stored_path=str(stored_path), mime_type=file.content_type, parsed_text=parsed_text, parse_status=parse_status, meta={"size_bytes": len(content)}, created_by=user.id)
    db.add(item); db.flush()
    db.add(ActionLog(patient_id=patient_id, title="多模态文件入库", content=f"{user.display_name} 上传文件 {file.filename}，类型 {input_type}，状态 {parse_status}。", trace_type="multimodal_upload", payload={"input_id": item.id, "filename": file.filename, "mime_type": file.content_type}))
    mcp_log(db, "multimodal.parse_text", patient_id, {"input_id": item.id, "filename": file.filename}, {"parse_status": parse_status, "parsed_text": parsed_text})
    db.commit(); db.refresh(item)
    return MultimodalInputOut(id=item.id, patient_id=item.patient_id, input_type=item.input_type, original_filename=item.original_filename, mime_type=item.mime_type, text_content=item.text_content, parsed_text=item.parsed_text, parse_status=item.parse_status, meta=item.meta or {}, created_by=item.created_by, created_at=item.created_at)


@app.get("/api/multimodal/inputs")
def list_multimodal_inputs(patient_id: str | None = None, limit: int = 50, db: Session = Depends(get_db), user: AppUser = Depends(get_current_user)):
    if patient_id: assert_patient_scope(user, patient_id)
    elif active_role(user) == "patient": patient_id = user.patient_id
    stmt = select(MultimodalInput).order_by(MultimodalInput.created_at.desc(), MultimodalInput.id.desc()).limit(limit)
    if patient_id:
        stmt = select(MultimodalInput).where(MultimodalInput.patient_id == patient_id).order_by(MultimodalInput.created_at.desc(), MultimodalInput.id.desc()).limit(limit)
    rows = db.execute(stmt).scalars().all()
    return {"items": [MultimodalInputOut(id=x.id, patient_id=x.patient_id, input_type=x.input_type, original_filename=x.original_filename, mime_type=x.mime_type, text_content=x.text_content, parsed_text=x.parsed_text, parse_status=x.parse_status, meta=x.meta or {}, created_by=x.created_by, created_at=x.created_at).model_dump() for x in rows]}
