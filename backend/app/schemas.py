from __future__ import annotations
from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field

Role = Literal["patient", "doctor", "hospital", "admin", "researcher"]
RiskLevel = Literal["稳定", "三级关注", "二级重要", "一级紧急", "诊前准备"]

class UserOut(BaseModel):
    id: str
    username: str
    role: str
    roles: list[str] = []
    active_role: str | None = None
    display_name: str
    patient_id: str | None = None
    department: str | None = None
    hospital_id: int | None = None

class LoginRequest(BaseModel):
    username: str
    password: str

class RegisterRequest(BaseModel):
    username: str
    password: str
    display_name: str
    role: Role = "patient"
    patient_id: str | None = None
    department: str | None = None

class LoginResponse(BaseModel):
    status: str
    user: UserOut
    demo_token: str

class SwitchRoleRequest(BaseModel):
    role: Role


class SmartSearchRequest(BaseModel):
    query: str
    mode: Literal["smart_vector"] = "smart_vector"
    top_k: int | None = 20


class AnchorRef(BaseModel):
    raw_value: str
    ref_type: Literal["patient_id", "image_id", "lesion_id", "file_name", "record_id", "unknown"] = "unknown"
    modality_hint: Literal["image", "text", "audio", "video", "multimodal", "unknown"] = "unknown"


class SearchPlan(BaseModel):
    intent: Literal[
        "semantic_search",
        "keyword_search",
        "sql_filter",
        "query_by_example",
        "filtered_query_by_example",
        "hybrid_multimodal_search",
        "semantic_vector",
        "keyword",
        "hybrid",
        "multimodal_filtered_vector",
    ] = "semantic_search"
    original_query: str = ""
    rewritten_query: str = Field(default="", description="Clean semantic query used for embedding and keyword search")
    anchor: AnchorRef | None = None
    query_source: Literal["text_query", "anchor_vector", "hybrid_text_anchor"] = "text_query"
    target_modality: Literal["all", "image", "text", "audio", "video", "multimodal"] = "multimodal"
    vector_fields: list[str] = Field(default_factory=lambda: ["multimodal_vector"])
    filters: dict[str, Any] = Field(default_factory=dict)
    where: str | None = None
    use_keyword: bool = False
    use_vector: bool = True
    use_anchor_vector: bool = False
    use_threshold_jag: bool = False
    fusion_strategy: Literal["single_vector", "weighted_sum", "late_fusion", "rrf"] = "single_vector"
    top_k: int = 20
    jag_threshold: float = 0.5
    explanation: str | None = None
    use_sql_filter: bool = False
    modality: Literal["all", "image", "text", "audio", "video"] = "all"
    embedding_field: Literal["vector", "image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"] = "multimodal_vector"

class PatientOut(BaseModel):
    id: str
    name: str
    age: int
    department: str
    diagnosis: str
    stage: str
    risk_level: str
    symptoms: list[str]
    medications: list[str]

class PatientCreate(BaseModel):
    id: str = Field(..., examples=["p005"])
    name: str
    age: int
    department: str
    diagnosis: str
    stage: str
    risk_level: str = "稳定"
    symptoms: list[str] = []
    medications: list[str] = []

class PatientChatRequest(BaseModel):
    patient_id: str
    message: str

class PatientChatResponse(BaseModel):
    reply: str
    risk_level: str
    risk_score: int
    need_doctor: bool
    follow_up_time: str
    follow_up_questions: list[str]
    patient_status: str
    model: str
    ai_used: bool
    retrieved_knowledge: list[dict[str, Any]] = []

class DoctorAnalysisRequest(BaseModel):
    patient_id: str

class DoctorAnalysisResponse(BaseModel):
    summary: str
    risk_level: str
    risk_score: int
    risk_signals: list[str]
    risk_explanation: str
    recommendation: str
    suggested_state: str
    next_actions: list[str]
    model: str
    ai_used: bool
    retrieved_knowledge: list[dict[str, Any]] = []

class ActionLogOut(BaseModel):
    id: int
    time: str
    title: str
    content: str
    created_at: datetime

class ChatMessageOut(BaseModel):
    id: int
    role: str
    content: str
    risk_level: str | None = None
    need_doctor: bool = False
    meta: dict[str, Any] = {}
    created_at: datetime

class DoctorNoteCreate(BaseModel):
    patient_id: str
    doctor_name: str = "演示医生"
    content: str

class DoctorActionRequest(BaseModel):
    patient_id: str
    action_type: Literal["start_followup", "confirm_alert", "create_plan", "mark_stable", "set_level"]
    doctor_name: str = "演示医生"
    note: str | None = None
    target_level: str | None = None

class DoctorActionResponse(BaseModel):
    status: str
    patient: PatientOut
    log_id: int

class KnowledgeCreate(BaseModel):
    title: str
    content: str
    source: str = "demo"
    tags: list[str] = []

class KnowledgeOut(BaseModel):
    id: int
    title: str
    content: str
    source: str
    tags: list[str]
    created_at: datetime

class RagSearchRequest(BaseModel):
    query: str
    patient_id: str | None = None
    top_k: int = 5

class RagSearchResult(BaseModel):
    id: int
    title: str
    content: str
    source: str
    tags: list[str]
    score: float

class RagAnswerRequest(BaseModel):
    query: str
    patient_id: str | None = None
    top_k: int = 5

class RagAnswerResponse(BaseModel):
    answer: str
    contexts: list[RagSearchResult]
    model: str
    ai_used: bool

class McpToolCreate(BaseModel):
    name: str
    display_name: str
    version: str = "0.1.0"
    category: str = "demo"
    description: str = ""
    input_schema: dict[str, Any] = {}
    output_schema: dict[str, Any] = {}
    required_role: str = "doctor"
    enabled: bool = True
    endpoint: str | None = None

class McpToolOut(McpToolCreate):
    id: int
    created_at: datetime

class McpToolExecuteRequest(BaseModel):
    tool_name: str
    patient_id: str | None = None
    arguments: dict[str, Any] = {}

class McpToolExecuteResponse(BaseModel):
    status: str
    tool_name: str
    result: dict[str, Any]
    call_id: int

class MultimodalTextCreate(BaseModel):
    patient_id: str
    input_type: Literal["text", "report_text", "image_note", "audio_note"] = "text"
    text_content: str
    meta: dict[str, Any] = {}

class MultimodalInputOut(BaseModel):
    id: int
    patient_id: str
    input_type: str
    original_filename: str | None = None
    mime_type: str | None = None
    text_content: str | None = None
    parsed_text: str | None = None
    parse_status: str
    meta: dict[str, Any]
    created_by: str | None = None
    created_at: datetime

class LanceAssetCreate(BaseModel):
    patient_id: str
    data_type: Literal["text", "image", "audio", "pdf", "report", "structured"]
    title: str
    content: str | None = ""
    file_path: str | None = ""
    original_filename: str | None = ""
    parse_status: str | None = "parsed"
    risk_level: str | None = "unknown"
    tags: list[str] = []
    meta_json: str | None = "{}"


class MedicalReportRequest(BaseModel):
    scope: Literal["hospital", "department", "patient"] = "hospital"
    department: str | None = ""
    patient_id: str | None = ""
    report_type: Literal[
        "comprehensive",
        "department_summary",
        "patient_case",
        "high_risk_summary",
        "multimodal_summary",
    ] = "comprehensive"
    language: Literal["zh", "en"] = "zh"
    include_ai_analysis: bool = True
    include_charts: bool = True


class AiAssetReportRequest(BaseModel):
    asset_ids: list[str] = Field(default_factory=list)
    report_type: str = "clinical_review"

class ThresholdJAGRequest(BaseModel):
    patient_id: str = ""
    query: str
    contexts: list[dict[str, Any]] = []
    data_type: str | None = None
    risk_level: str | None = None
    diagnosis_label: str | None = None
    source: str | None = None
    threshold: float = 0.5
    top_k: int = 8
    mode: Literal["dry_run", "active"] = "dry_run"

class ThresholdJAGResponse(BaseModel):
    enabled: bool
    mode: str
    score: float
    passed: bool
    decision: str
    evidence: list[dict[str, Any]]
    message: str
    candidate_count: int = 0
    total_candidates: int = 0
    filters: dict[str, Any] = Field(default_factory=dict)
    plan: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)

class ImportJobOut(BaseModel):
    id: str
    job_type: str
    status: str
    total_count: int = 0
    success_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    total_records: int = 0
    processed_records: int = 0
    created_patients: int = 0
    updated_patients: int = 0
    created_assets: int = 0
    updated_assets: int = 0
    skipped: int = 0
    failed: int = 0
    heartbeat_at: datetime | None = None
    started_at: datetime | None = None
    message: str = ""
    created_by: str | None = None
    created_at: datetime
    updated_at: datetime | None = None
    finished_at: datetime | None = None
    payload: dict[str, Any] = {}
    error_count: int = 0

class ImportJobErrorOut(BaseModel):
    id: int
    job_id: str
    row_index: int | None = None
    filename: str | None = None
    error: str
    created_at: datetime
    payload: dict[str, Any] = {}

class Ham10000ImportRequest(BaseModel):
    default_source: str = "kaggle_ham10000_augmented"
    create_patients: bool = True
    max_items: int = 0
    batch_size: int = 128
