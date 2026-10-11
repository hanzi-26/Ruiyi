from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .ai_service import _client, _extract_json
from .config import settings
from .models import ActionLog, ChatMessage, DoctorNote, MedicalReport, MultimodalInput, Patient


REPORT_ROOT = Path("reports")
SAFE_REPORT_TYPES = {
    "comprehensive": "综合统计报告",
    "department_summary": "科室病例分析报告",
    "patient_case": "单患者病例分析报告",
    "high_risk_summary": "重点风险病例辅助分析报告",
    "multimodal_summary": "多模态影像辅助分析报告",
}
SAFE_SCOPES = {"hospital", "department", "patient"}
SAFE_LANGUAGES = {"zh", "en"}
RISK_ORDER = ["稳定", "诊前准备", "三级关注", "二级重要", "一级紧急", "unknown"]
HIGH_RISK_LEVELS = {"二级重要", "一级紧急", "high"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_iso(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value or "")


def _safe_text(value: Any) -> str:
    return str(value or "").strip()



LATEX_CJK_FONT_FALLBACK = r"""\IfFontExistsTF{PingFang SC}{
\setCJKmainfont{PingFang SC}
\setCJKsansfont{PingFang SC}
\setCJKmonofont{PingFang SC}
}{
\IfFontExistsTF{Songti SC}{
\setCJKmainfont{Songti SC}
\setCJKsansfont{Heiti SC}
\setCJKmonofont{STFangsong}
}{
\IfFontExistsTF{Noto Serif CJK SC}{
\setCJKmainfont{Noto Serif CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\setCJKmonofont{Noto Sans Mono CJK SC}
}{
\IfFontExistsTF{FandolSong-Regular}{
\setCJKmainfont{FandolSong-Regular}
\setCJKsansfont{FandolHei-Regular}
\setCJKmonofont{FandolFang-Regular}
}{}
}
}
}"""


def latex_cjk_font_preamble() -> str:
    return LATEX_CJK_FONT_FALLBACK


def latex_escape(value: Any) -> str:
    text = str(value or "")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _pct(num: int, den: int) -> str:
    return "0.0%" if not den else f"{num / den * 100:.1f}%"


def _counter_dict(counter: Counter) -> dict[str, int]:
    return {str(k or "unknown"): int(v) for k, v in counter.items()}


def report_url(report_id: str, kind: str) -> str:
    if kind == "pdf":
        return f"/reports/pdf/{report_id}/report.pdf"
    return ""


def public_report_status(report: MedicalReport) -> str:
    if report.pdf_path and Path(report.pdf_path).exists():
        return "pdf_ready"
    if str(report.status or "") in {"pdf_ready", "completed"}:
        return "pdf_ready" if report.pdf_path else "pdf_failed"
    return "pdf_failed" if str(report.status or "") in {"pdf_failed", "latex_generated", "failed"} else str(report.status or "pdf_failed")


def report_to_dict(report: MedicalReport) -> dict[str, Any]:
    status = public_report_status(report)
    pdf_available = bool(report.pdf_path and Path(report.pdf_path).exists())
    payload = dict(report.payload or {})
    payload.pop("internal_compile", None)
    return {
        "report_id": report.id,
        "scope": report.scope,
        "department": report.department or "",
        "patient_id": report.patient_id or "",
        "report_type": report.report_type,
        "language": report.language,
        "status": status,
        "summary": report.summary or "",
        "pdf_available": pdf_available,
        "pdf_url": report_url(report.id, "pdf") if pdf_available else "",
        "created_at": _to_iso(report.created_at),
        "updated_at": _to_iso(report.updated_at),
        "error": "" if status == "pdf_ready" else "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。",
        "payload": payload,
    }


def _patient_query(db: Session, scope: str, department: str = "", patient_id: str = "") -> list[Patient]:
    stmt = select(Patient)
    if scope == "department" and department:
        stmt = stmt.where(Patient.department == department)
    if scope == "patient" and patient_id:
        stmt = stmt.where(Patient.id == patient_id)
    return list(db.execute(stmt.order_by(Patient.id)).scalars().all())


def _asset_rows_for_patients(lancedb_service: Any, patient_ids: set[str]) -> list[dict[str, Any]]:
    rows = lancedb_service._load_query_rows(max_rows=20000)
    if not patient_ids:
        return []
    return [row for row in rows if str(row.get("patient_id") or "") in patient_ids]


def _base_counts(db: Session, lancedb_service: Any) -> dict[str, Any]:
    patients = list(db.execute(select(Patient)).scalars().all())
    patient_ids = {p.id for p in patients}
    assets = _asset_rows_for_patients(lancedb_service, patient_ids)
    image_count = sum(1 for row in assets if str(row.get("data_type") or "").lower() == "image" or row.get("image_path"))
    high_risk = sum(1 for p in patients if p.risk_level in HIGH_RISK_LEVELS)
    ai_count = db.execute(select(ChatMessage).where(ChatMessage.role == "assistant")).scalars().all()
    latest = db.execute(select(MedicalReport).order_by(MedicalReport.created_at.desc()).limit(1)).scalar_one_or_none()
    return {
        "success": True,
        "departments": sorted({p.department for p in patients if p.department}),
        "patient_count": len(patients),
        "high_risk_count": high_risk,
        "multimodal_image_count": image_count,
        "ai_analysis_count": len(ai_count),
        "latest_report_time": _to_iso(latest.created_at) if latest else "",
    }


def get_report_options(db: Session, lancedb_service: Any) -> dict[str, Any]:
    return _base_counts(db, lancedb_service)


def _age_bucket(age: int) -> str:
    if age <= 0:
        return "unknown"
    if age <= 20:
        return "0-20"
    if age <= 40:
        return "21-40"
    if age <= 60:
        return "41-60"
    if age <= 79:
        return "61-79"
    return "80+"


def _latest_items(items: list[Any], limit: int = 5) -> list[dict[str, Any]]:
    out = []
    for item in sorted(items, key=lambda x: getattr(x, "created_at", None) or datetime.min, reverse=True)[:limit]:
        out.append({
            "created_at": _to_iso(getattr(item, "created_at", "")),
            "content": _safe_text(getattr(item, "content", "") or getattr(item, "title", ""))[:500],
            "role": _safe_text(getattr(item, "role", "")),
            "title": _safe_text(getattr(item, "title", "")),
        })
    return out


def collect_report_data(db: Session, lancedb_service: Any, payload: dict[str, Any]) -> dict[str, Any]:
    scope = payload.get("scope") if payload.get("scope") in SAFE_SCOPES else "hospital"
    department = _safe_text(payload.get("department"))
    patient_id = _safe_text(payload.get("patient_id"))
    patients = _patient_query(db, scope, department, patient_id)
    patient_ids = {p.id for p in patients}
    assets = _asset_rows_for_patients(lancedb_service, patient_ids)
    messages = list(db.execute(select(ChatMessage).where(ChatMessage.patient_id.in_(patient_ids))).scalars().all()) if patient_ids else []
    notes = list(db.execute(select(DoctorNote).where(DoctorNote.patient_id.in_(patient_ids))).scalars().all()) if patient_ids else []
    logs = list(db.execute(select(ActionLog).where(ActionLog.patient_id.in_(patient_ids))).scalars().all()) if patient_ids else []
    inputs = list(db.execute(select(MultimodalInput).where(MultimodalInput.patient_id.in_(patient_ids))).scalars().all()) if patient_ids else []

    age_distribution = Counter(_age_bucket(int(p.age or 0)) for p in patients)
    patient_asset_meta: dict[str, dict[str, Any]] = {}
    for row in assets:
        pid = str(row.get("patient_id") or "")
        if pid not in patient_asset_meta:
            patient_asset_meta[pid] = {"sex": row.get("sex"), "diagnosis_label": row.get("diagnosis_label"), "localization": row.get("localization")}
    sex_distribution = Counter(str(patient_asset_meta.get(p.id, {}).get("sex") or "unknown") for p in patients)
    diagnosis_distribution = Counter((str(patient_asset_meta.get(p.id, {}).get("diagnosis_label") or p.diagnosis or "unknown")) for p in patients)
    risk_distribution = Counter(p.risk_level or "unknown" for p in patients)
    department_distribution = Counter(p.department or "unknown" for p in patients)
    modality_distribution = Counter(str(row.get("data_type") or "unknown") for row in assets)
    for item in inputs:
        modality_distribution[str(item.input_type or "unknown")] += 1

    image_assets = [row for row in assets if str(row.get("data_type") or "").lower() == "image" or row.get("image_path")]
    high_risk_patients = [p for p in patients if p.risk_level in HIGH_RISK_LEVELS]
    patient_detail = None
    if scope == "patient" and patients:
        p = patients[0]
        patient_detail = {
            "id": p.id,
            "name": p.name,
            "age": p.age,
            "department": p.department,
            "diagnosis": p.diagnosis,
            "stage": p.stage,
            "risk_level": p.risk_level,
            "recent_messages": _latest_items([m for m in messages if m.patient_id == p.id], 6),
            "doctor_notes": _latest_items([n for n in notes if n.patient_id == p.id], 6),
            "action_logs": _latest_items([x for x in logs if x.patient_id == p.id], 6),
            "assets": [dict(row) for row in assets if str(row.get("patient_id") or "") == p.id][:12],
        }

    return {
        "scope": scope,
        "department": department,
        "patient_id": patient_id,
        "patients": patients,
        "patient_ids": list(patient_ids),
        "patient_count": len(patients),
        "department_count": len(department_distribution),
        "image_count": len(image_assets),
        "asset_count": len(assets) + len(inputs),
        "high_risk_count": len(high_risk_patients),
        "followup_count": len(messages),
        "doctor_note_count": len(notes),
        "action_log_count": len(logs),
        "age_distribution": _counter_dict(age_distribution),
        "sex_distribution": _counter_dict(sex_distribution),
        "diagnosis_distribution": _counter_dict(diagnosis_distribution),
        "risk_distribution": _counter_dict(risk_distribution),
        "department_distribution": _counter_dict(department_distribution),
        "multimodal_distribution": _counter_dict(modality_distribution),
        "high_risk_distribution": _counter_dict(Counter(p.department or "unknown" for p in high_risk_patients)),
        "high_risk_patients": [
            {"id": p.id, "name": p.name, "department": p.department, "diagnosis": p.diagnosis, "risk_level": p.risk_level}
            for p in high_risk_patients[:20]
        ],
        "patient_detail": patient_detail,
    }


def _chart_title(key: str, language: str) -> str:
    zh = {
        "age_distribution": "年龄分布",
        "sex_distribution": "性别分布",
        "diagnosis_distribution": "诊断类别分布",
        "risk_distribution": "风险等级分布",
        "department_distribution": "科室病例数量",
        "multimodal_distribution": "多模态资料类型分布",
        "high_risk_distribution": "高风险关注病例分布",
    }
    en = {
        "age_distribution": "Age Distribution",
        "sex_distribution": "Sex Distribution",
        "diagnosis_distribution": "Diagnosis Distribution",
        "risk_distribution": "Risk Level Distribution",
        "department_distribution": "Department Case Count",
        "multimodal_distribution": "Multimodal Asset Distribution",
        "high_risk_distribution": "High-Risk Case Distribution",
    }
    return (en if language == "en" else zh).get(key, key)


def generate_charts(data: dict[str, Any], figures_dir: Path, language: str = "zh") -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    chart_paths: dict[str, str] = {}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return chart_paths

    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["axes.facecolor"] = "#ffffff"
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    palette = ["#0A5794", "#2878B9", "#55A6C8", "#94A3B8", "#1D4E89", "#38A3A5", "#64748B"]

    for key in [
        "age_distribution",
        "sex_distribution",
        "diagnosis_distribution",
        "risk_distribution",
        "department_distribution",
        "multimodal_distribution",
        "high_risk_distribution",
    ]:
        values = data.get(key) or {}
        if not values:
            continue
        labels = list(values.keys())[:16]
        counts = [int(values[x]) for x in labels]
        fig_w = max(7.0, min(12.0, 0.55 * len(labels) + 4.5))
        fig, ax = plt.subplots(figsize=(fig_w, 4.2))
        ax.bar(labels, counts, color=[palette[i % len(palette)] for i in range(len(labels))])
        ax.set_title(_chart_title(key, language), fontsize=14, color="#143A5C", weight="bold")
        ax.set_ylabel("Count" if language == "en" else "数量")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        out = figures_dir / f"{key}.png"
        fig.savefig(out, facecolor="#ffffff", bbox_inches="tight")
        plt.close(fig)
        chart_paths[key] = str(out)
    return chart_paths


def _local_ai_analysis(data: dict[str, Any], language: str = "zh") -> dict[str, Any]:
    patient_count = data.get("patient_count", 0)
    high = data.get("high_risk_count", 0)
    image_count = data.get("image_count", 0)
    if language == "en":
        return {
            "executive_summary": f"This report summarizes {patient_count} recorded cases. {high} cases require focused risk attention, and {image_count} imaging assets support clinical review.",
            "key_findings": [
                "The case set supports risk-stratified follow-up and department-level workload review.",
                "Multimodal imaging assets provide additional context for clinical support and similar-case retrieval.",
            ],
            "risk_interpretation": "Risk levels should be used as internal management signals and must be interpreted by clinicians together with clinical examination and patient history.",
            "clinical_support_suggestions": ["Prioritize timely review for high-risk cases.", "Use imaging records and similar-case retrieval as auxiliary references."],
            "management_suggestions": ["Review department distribution periodically.", "Keep follow-up notes and imaging records complete for quality management."],
            "limitations": "The analysis is based only on recorded system data and does not replace clinical judgment.",
        }
    return {
        "executive_summary": f"本报告汇总 {patient_count} 例已记录病例，其中 {high} 例纳入重点风险关注，影像资料 {image_count} 份，可为临床复核、随访管理和科研统计提供辅助参考。",
        "key_findings": [
            "当前病例数据可支持按风险等级、科室和诊断类别进行分层管理。",
            "多模态影像资料为医生复核和医学相似病例检索提供了辅助依据。",
        ],
        "risk_interpretation": "风险等级用于院内管理提示，需结合医生临床判断、检查结果和患者实际情况综合解读。",
        "clinical_support_suggestions": ["优先关注重点风险病例的复核和随访闭环。", "结合影像资料和医学相似病例检索进行辅助研判。"],
        "management_suggestions": ["定期复盘科室病例分布和风险分层变化。", "持续完善随访记录、医生处置记录和影像资料归档。"],
        "limitations": "本分析仅基于系统已记录数据，不构成独立诊断意见，不替代医生临床决策。",
    }


def generate_ai_analysis(data: dict[str, Any], payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    language = payload.get("language", "zh")
    if not payload.get("include_ai_analysis", True):
        return _local_ai_analysis(data, language), False
    client = _client()
    if client is None:
        return _local_ai_analysis(data, language), False
    system = (
        "你是医院医学统计分析与诊后管理专家。请根据给定的真实统计数据生成专业、谨慎、可用于医院内部管理和医生辅助决策的医学分析报告文字。"
        "不得编造未提供的数据。不得下诊断结论。不得替代医生决策。语言专业、清晰、克制。只返回 JSON。"
    )
    prompt_data = {
        "scope": data.get("scope"),
        "patient_count": data.get("patient_count"),
        "age_distribution": data.get("age_distribution"),
        "sex_distribution": data.get("sex_distribution"),
        "department_distribution": data.get("department_distribution"),
        "diagnosis_distribution": data.get("diagnosis_distribution"),
        "risk_distribution": data.get("risk_distribution"),
        "multimodal_overview": {
            "image_count": data.get("image_count"),
            "asset_count": data.get("asset_count"),
            "distribution": data.get("multimodal_distribution"),
        },
        "high_risk_overview": {
            "count": data.get("high_risk_count"),
            "patients": data.get("high_risk_patients"),
        },
        "followup_and_actions": {
            "followup_count": data.get("followup_count"),
            "doctor_note_count": data.get("doctor_note_count"),
            "action_log_count": data.get("action_log_count"),
        },
        "patient_detail": data.get("patient_detail"),
        "language": language,
    }
    try:
        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(prompt_data, ensure_ascii=False)},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        parsed = _extract_json(resp.choices[0].message.content or "")
        base = _local_ai_analysis(data, language)
        base.update({k: parsed.get(k, base[k]) for k in base.keys()})
        return base, True
    except Exception:
        return _local_ai_analysis(data, language), False


def _latex_table_rows(counter: dict[str, int], total: int, limit: int = 20) -> str:
    rows = []
    for label, count in sorted(counter.items(), key=lambda x: (-int(x[1]), str(x[0])))[:limit]:
        rows.append(f"{latex_escape(label)} & {int(count)} & {latex_escape(_pct(int(count), total))} \\\\")
    return "\n".join(rows) or r"暂无 & 0 & 0.0\% \\"


def _include_graphics(chart_paths: dict[str, str], report_dir: Path, keys: list[str], language: str = "zh") -> str:
    chunks = []
    for key in keys:
        path = chart_paths.get(key)
        if not path:
            continue
        rel = Path(path).relative_to(report_dir).as_posix()
        chunks.append(rf"""\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.88\textwidth]{{\detokenize{{{rel}}}}}
\caption{{{latex_escape(_chart_title(key, language))}}}
\end{{figure}}""")
    return "\n".join(chunks)


def _scope_title(data: dict[str, Any], payload: dict[str, Any]) -> str:
    if data.get("scope") == "patient":
        return f"患者 {data.get('patient_id') or payload.get('patient_id')} 单病例辅助分析"
    if data.get("scope") == "department":
        return f"{data.get('department') or payload.get('department')}病例统计分析"
    return "全院患者综合分析"


def generate_latex(data: dict[str, Any], analysis: dict[str, Any], chart_paths: dict[str, str], payload: dict[str, Any], report_dir: Path) -> str:
    report_type = SAFE_REPORT_TYPES.get(payload.get("report_type"), "综合统计报告")
    scope_title = _scope_title(data, payload)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    disclaimer = "本报告基于系统内已记录的病例资料、随访记录和多模态数据生成，仅用于医院内部质量管理、科研统计和医生辅助决策参考。本报告不构成独立诊断意见，不替代医生的临床判断、检查和治疗决策。"
    high_rows = "\n".join(
        f"{latex_escape(x['id'])} & {latex_escape(x['name'])} & {latex_escape(x['department'])} & {latex_escape(x['diagnosis'])} & {latex_escape(x['risk_level'])} \\\\"
        for x in (data.get("high_risk_patients") or [])[:12]
    ) or r"暂无 & 暂无 & 暂无 & 暂无 & 暂无 \\"
    findings = "\n".join(rf"\item {latex_escape(x)}" for x in analysis.get("key_findings", []))
    clinical = "\n".join(rf"\item {latex_escape(x)}" for x in analysis.get("clinical_support_suggestions", []))
    management = "\n".join(rf"\item {latex_escape(x)}" for x in analysis.get("management_suggestions", []))
    patient_section = ""
    detail = data.get("patient_detail")
    if detail:
        recent = "\n".join(rf"\item {latex_escape(x.get('created_at'))}: {latex_escape(x.get('content'))}" for x in detail.get("recent_messages", [])[:5]) or r"\item 暂无近期随访摘要"
        notes = "\n".join(rf"\item {latex_escape(x.get('created_at'))}: {latex_escape(x.get('content'))}" for x in detail.get("doctor_notes", [])[:5]) or r"\item 暂无医生处置记录"
        patient_section = rf"""
\section{{单患者病例分析}}
\begin{{longtable}}{{p{{0.24\textwidth}}p{{0.68\textwidth}}}}
\toprule
患者ID & {latex_escape(detail.get('id'))} \\
姓名 & {latex_escape(detail.get('name'))} \\
年龄 & {latex_escape(detail.get('age'))} \\
科室 & {latex_escape(detail.get('department'))} \\
诊断与阶段 & {latex_escape(detail.get('diagnosis'))}；{latex_escape(detail.get('stage'))} \\
风险等级 & {latex_escape(detail.get('risk_level'))} \\
\bottomrule
\end{{longtable}}
\subsection{{最近随访摘要}}
\begin{{itemize}}{recent}\end{{itemize}}
\subsection{{医生处置记录}}
\begin{{itemize}}{notes}\end{{itemize}}
\subsection{{多模态资料摘要}}
该患者当前记录的多模态资料可用于临床复核、随访沟通和医学相似病例检索辅助参考。
"""

    return rf"""\documentclass[UTF8,fontset=none,a4paper,11pt]{{ctexart}}
\usepackage[margin=2.2cm]{{geometry}}
{latex_cjk_font_preamble()}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\usepackage{{fancyhdr}}
\usepackage{{enumitem}}
\definecolor{{medicalblue}}{{HTML}}{{143A5C}}
\definecolor{{medicalcyan}}{{HTML}}{{2878B9}}
\definecolor{{medicalgray}}{{HTML}}{{64748B}}
\hypersetup{{colorlinks=true, linkcolor=medicalblue, urlcolor=medicalcyan}}
\pagestyle{{fancy}}
\fancyhf{{}}
\lhead{{医学病例统计分析报告}}
\rhead{{{latex_escape(scope_title)}}}
\cfoot{{\thepage}}
\setlist{{itemsep=0.25em}}
\begin{{document}}
\begin{{titlepage}}
\centering
\vspace*{{2.2cm}}
{{\Huge\bfseries\color{{medicalblue}} 医学病例统计分析报告\par}}
\vspace{{0.8cm}}
{{\Large {latex_escape(scope_title)}\par}}
\vspace{{1.2cm}}
\begin{{tabular}}{{rl}}
生成时间： & {latex_escape(generated_at)}\\
报告范围： & {latex_escape(scope_title)}\\
报告类型： & {latex_escape(report_type)}\\
数据来源： & 医院多模态病例管理系统\\
\end{{tabular}}
\vfill
\begin{{minipage}}{{0.86\textwidth}}
\small\color{{medicalgray}} {latex_escape(disclaimer)}
\end{{minipage}}
\end{{titlepage}}

\section{{摘要 Executive Summary}}
{latex_escape(analysis.get('executive_summary'))}

\section{{数据概览 Data Overview}}
\begin{{longtable}}{{p{{0.35\textwidth}}p{{0.25\textwidth}}p{{0.30\textwidth}}}}
\toprule
指标 & 数值 & 说明 \\
\midrule
患者总数 & {int(data.get('patient_count') or 0)} & 当前报告范围内病例数量 \\
科室数量 & {int(data.get('department_count') or 0)} & 当前报告范围涉及科室 \\
影像资料数量 & {int(data.get('image_count') or 0)} & 已归档医学影像资料 \\
高风险关注病例数 & {int(data.get('high_risk_count') or 0)} & 需重点管理和复核的病例 \\
近期随访记录数量 & {int(data.get('followup_count') or 0)} & 患者沟通与随访记录 \\
\bottomrule
\end{{longtable}}

\section{{患者人口统计分析}}
{_include_graphics(chart_paths, report_dir, ['age_distribution', 'sex_distribution'], payload.get('language', 'zh'))}
\subsection{{年龄分布统计表}}
\begin{{longtable}}{{lrr}}\toprule
年龄段 & 数量 & 占比 \\\midrule
{_latex_table_rows(data.get('age_distribution') or {{}}, max(1, int(data.get('patient_count') or 0)))}
\bottomrule\end{{longtable}}

\section{{诊断与科室分布分析}}
{_include_graphics(chart_paths, report_dir, ['diagnosis_distribution', 'department_distribution'], payload.get('language', 'zh'))}
\subsection{{诊断类别表}}
\begin{{longtable}}{{lrr}}\toprule
诊断类别 & 数量 & 占比 \\\midrule
{_latex_table_rows(data.get('diagnosis_distribution') or {{}}, max(1, int(data.get('patient_count') or 0)))}
\bottomrule\end{{longtable}}

\section{{风险等级与临床关注分析}}
{_include_graphics(chart_paths, report_dir, ['risk_distribution', 'high_risk_distribution'], payload.get('language', 'zh'))}
{latex_escape(analysis.get('risk_interpretation'))}
\subsection{{高风险病例摘要表}}
\begin{{longtable}}{{lllll}}\toprule
患者ID & 姓名 & 科室 & 诊断 & 风险等级 \\\midrule
{high_rows}
\bottomrule\end{{longtable}}

\section{{多模态资料与影像辅助分析}}
{_include_graphics(chart_paths, report_dir, ['multimodal_distribution'], payload.get('language', 'zh'))}
多模态资料与影像记录可帮助医生在复核病情、随访沟通、科研统计和医学相似病例检索中获得更完整的病例上下文。医学相似病例检索模块用于临床辅助研判，不能替代医生诊断与治疗决策。

\section{{AI 综合研判}}
\subsection{{主要发现}}
\begin{{itemize}}{findings}\end{{itemize}}
\subsection{{临床辅助建议}}
\begin{{itemize}}{clinical}\end{{itemize}}
\subsection{{管理建议}}
\begin{{itemize}}{management}\end{{itemize}}
\subsection{{局限性}}
{latex_escape(analysis.get('limitations'))}

{patient_section}

\section{{结论与建议}}
建议结合本报告中的统计图表、病例分层和多模态资料概览，持续完善重点风险病例复核、随访闭环和科室质量管理流程。本报告不替代医生临床判断。

\appendix
\section{{附录：统计表与生成说明}}
\begin{{longtable}}{{lrr}}\toprule
风险等级 & 数量 & 占比 \\\midrule
{_latex_table_rows(data.get('risk_distribution') or {{}}, max(1, int(data.get('patient_count') or 0)))}
\bottomrule\end{{longtable}}
本报告由医院多模态病例管理系统基于已记录病例资料自动生成。{latex_escape(disclaimer)}
\end{{document}}
"""


COMMON_LATEX_BIN_DIRS = [
    Path("/Library/TeX/texbin"),
    Path("/usr/local/texlive/2024/bin/universal-darwin"),
    Path("/usr/local/texlive/2023/bin/universal-darwin"),
    Path("/usr/local/texlive/2022/bin/universal-darwin"),
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
]


def _latex_compiler_paths() -> dict[str, str | None]:
    paths: dict[str, str | None] = {}
    for name in ("latexmk", "xelatex", "pdflatex"):
        found = shutil.which(name)
        if not found:
            for bin_dir in COMMON_LATEX_BIN_DIRS:
                candidate = bin_dir / name
                if candidate.exists():
                    found = str(candidate)
                    break
        paths[name] = found
    return paths


def latex_compiler_status() -> dict[str, Any]:
    paths = _latex_compiler_paths()
    preferred = "xelatex" if paths.get("xelatex") else ("latexmk" if paths.get("latexmk") else ("pdflatex" if paths.get("pdflatex") else None))
    return {"available": bool(preferred), "preferred": preferred, "paths": paths}


def _tail_lines(path: Path, limit: int = 100) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="ignore").splitlines()[-limit:])
    except Exception:
        return ""


def compile_latex_to_pdf(tex_path: Path, output_dir: Path) -> dict[str, Any]:
    """Compile an internal LaTeX file to PDF. Do not return source content."""
    tex_path = Path(tex_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _latex_compiler_paths()
    engine = "xelatex" if paths.get("xelatex") else ("latexmk" if paths.get("latexmk") else ("pdflatex" if paths.get("pdflatex") else None))
    if not tex_path.exists():
        return {"success": False, "pdf_path": None, "engine": engine, "error": "source_missing", "log_tail": None}
    if not engine:
        return {"success": False, "pdf_path": None, "engine": None, "error": "compiler_missing", "log_tail": None}

    compiler = paths[engine] or engine
    if engine == "latexmk":
        command = [compiler, "-pdf", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={output_dir}", str(tex_path)]
        runs = 1
    else:
        command = [compiler, "-interaction=nonstopmode", "-halt-on-error", "-output-directory", str(output_dir), str(tex_path)]
        runs = 1

    output = ""
    env = os.environ.copy()
    compiler_dir = str(Path(compiler).resolve().parent) if Path(compiler).is_absolute() else ""
    existing_path = env.get("PATH", "")
    if compiler_dir and compiler_dir not in existing_path.split(":"):
        existing_path = f"{compiler_dir}:{existing_path}" if existing_path else compiler_dir
    env.update({
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "LC_CTYPE": "en_US.UTF-8",
        "PATH": existing_path,
    })
    try:
        for _ in range(runs):
            proc = subprocess.run(
                command,
                cwd=str(tex_path.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
                env=env,
            )
            output = (output + "\n" + (proc.stdout or ""))[-16000:]
            if proc.returncode != 0:
                log_tail = _tail_lines(output_dir / f"{tex_path.stem}.log") or output[-4000:]
                return {"success": False, "pdf_path": None, "engine": engine, "error": f"compile_failed:{proc.returncode}", "log_tail": log_tail}
    except Exception as exc:
        log_tail = _tail_lines(output_dir / f"{tex_path.stem}.log") or (output or str(exc))[-4000:]
        return {"success": False, "pdf_path": None, "engine": engine, "error": str(exc), "log_tail": log_tail}

    pdf_path = output_dir / f"{tex_path.stem}.pdf"
    if not pdf_path.exists():
        log_tail = _tail_lines(output_dir / f"{tex_path.stem}.log") or output[-4000:]
        return {"success": False, "pdf_path": None, "engine": engine, "error": "pdf_missing", "log_tail": log_tail}
    return {"success": True, "pdf_path": str(pdf_path), "engine": engine, "error": None, "log_tail": None}


def create_medical_report(db: Session, lancedb_service: Any, req: Any, user_id: str) -> dict[str, Any]:
    payload = req.model_dump() if hasattr(req, "model_dump") else dict(req)
    report_id = f"med_{uuid.uuid4().hex[:12]}"
    tex_dir = REPORT_ROOT / "internal_tex" / report_id
    pdf_dir = REPORT_ROOT / "pdf" / report_id
    figures_dir = tex_dir / "figures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    report = MedicalReport(
        id=report_id,
        scope=payload.get("scope") or "hospital",
        department=payload.get("department") or "",
        patient_id=payload.get("patient_id") or "",
        report_type=payload.get("report_type") or "comprehensive",
        language=payload.get("language") or "zh",
        status="running",
        created_by=user_id,
        payload={"request": payload, "events": ["正在汇总患者数据"]},
    )
    db.add(report)
    db.commit()
    try:
        data = collect_report_data(db, lancedb_service, payload)
        chart_paths = generate_charts(data, figures_dir, payload.get("language", "zh")) if payload.get("include_charts", True) else {}
        analysis, ai_used = generate_ai_analysis(data, payload)
        tex = generate_latex(data, analysis, chart_paths, payload, tex_dir)
        tex_path = tex_dir / "report.tex"
        tex_path.write_text(tex, encoding="utf-8")
        compile_result = compile_latex_to_pdf(tex_path, pdf_dir)
        pdf_path = Path(str(compile_result.get("pdf_path") or ""))
        pdf_available = bool(compile_result.get("success") and pdf_path.exists())
        report.status = "pdf_ready" if pdf_available else "pdf_failed"
        report.summary = str(analysis.get("executive_summary") or "")[:4000]
        report.tex_path = str(tex_path)
        report.pdf_path = str(pdf_path) if pdf_available else ""
        report.error = "" if pdf_available else "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。"
        report.payload = {
            "request": payload,
            "ai_used": ai_used,
            "stats": {
                "patient_count": data.get("patient_count"),
                "high_risk_count": data.get("high_risk_count"),
                "image_count": data.get("image_count"),
                "followup_count": data.get("followup_count"),
                "doctor_note_count": data.get("doctor_note_count"),
            },
            "analysis": analysis,
            "chart_count": len(chart_paths),
            "internal_compile": {
                "engine": compile_result.get("engine"),
                "error": compile_result.get("error"),
                "log_tail": compile_result.get("log_tail"),
            },
        }
        db.commit()
        return {
            "success": True,
            "report_id": report_id,
            "status": report.status,
            "pdf_available": pdf_available,
            "pdf_url": report_url(report_id, "pdf") if pdf_available else "",
            "summary": report.summary,
            "message": "PDF 报告已生成" if pdf_available else "PDF 报告生成失败，请联系管理员检查服务器 PDF 生成环境。",
        }
    except Exception:
        report.status = "pdf_failed"
        report.error = "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。"
        report.payload = {"request": payload, "error": report.error}
        db.commit()
        return {"success": True, "report_id": report_id, "status": "pdf_failed", "pdf_available": False, "message": report.error}


def list_medical_reports(db: Session, limit: int = 50) -> dict[str, Any]:
    rows = db.execute(select(MedicalReport).order_by(MedicalReport.created_at.desc()).limit(limit)).scalars().all()
    return {"success": True, "items": [report_to_dict(row) for row in rows]}


def get_medical_report(db: Session, report_id: str) -> MedicalReport | None:
    return db.get(MedicalReport, report_id)


def report_file_path(report: MedicalReport, kind: str) -> Path:
    if kind != "pdf":
        return Path("")
    return Path(report.pdf_path or "")

AI_ASSET_REPORT_TYPES = {
    "summary": "AI 检索结果摘要报告",
    "risk_analysis": "AI 风险分层分析报告",
    "clinical_review": "AI 临床复核辅助报告",
}


def _asset_value(row: dict[str, Any], *keys: str, default: str = "") -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return default


def _asset_age_bucket(value: Any) -> str:
    try:
        return _age_bucket(int(float(value)))
    except (TypeError, ValueError):
        return "unknown"


def _asset_vector_state(row: dict[str, Any]) -> str:
    if row.get("embedding_status"):
        return str(row.get("embedding_status"))
    vector = row.get("image_vector") or row.get("multimodal_vector") or row.get("vector") or row.get("embedding_preview") or []
    return "ready" if isinstance(vector, list) and vector else "missing"


def _resolve_asset_image_path(path_value: Any) -> Path | None:
    raw = str(path_value or "").strip()
    if not raw:
        return None
    candidates = []
    p = Path(raw)
    if p.is_absolute():
        candidates.append(p)
    stripped = raw.lstrip("/")
    candidates.extend([
        Path(stripped),
        Path(settings.upload_dir) / Path(stripped).name,
        Path(settings.upload_dir) / "images" / Path(stripped).name,
        Path("uploads") / "images" / Path(stripped).name,
    ])
    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return candidate
        except Exception:
            continue
    return None


def _copy_asset_example_images(asset_rows: list[dict[str, Any]], figures_dir: Path, limit: int = 6) -> list[dict[str, Any]]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    for idx, row in enumerate(asset_rows):
        if len(examples) >= limit:
            break
        source = _resolve_asset_image_path(row.get("thumbnail_path") or row.get("image_path") or row.get("file_path"))
        if not source:
            continue
        suffix = source.suffix.lower() if source.suffix else ".jpg"
        target = figures_dir / f"asset_example_{len(examples) + 1}{suffix}"
        try:
            shutil.copy2(source, target)
            examples.append({
                "path": target,
                "caption": " / ".join(str(x) for x in [
                    row.get("patient_id") or "-",
                    row.get("lesion_id") or row.get("image_id") or "-",
                    row.get("diagnosis_label") or "unknown",
                    row.get("risk_level") or "unknown",
                ]),
            })
        except Exception:
            continue
    return examples


def collect_asset_report_data(db: Session, lancedb_service: Any, asset_ids: list[str]) -> dict[str, Any]:
    wanted = []
    seen = set()
    for asset_id in asset_ids:
        value = str(asset_id or "").strip()
        if value and value not in seen:
            wanted.append(value)
            seen.add(value)
    if not wanted:
        raise ValueError("asset_ids is required")
    wanted = wanted[:1000]
    wanted_set = set(wanted)
    rows_by_id = {str(row.get("id") or ""): dict(row) for row in lancedb_service._load_query_rows(max_rows=20000)}
    rows = [rows_by_id[asset_id] for asset_id in wanted if asset_id in rows_by_id]
    if not rows:
        raise ValueError("no matching assets found")
    patient_ids = {str(row.get("patient_id") or "") for row in rows if row.get("patient_id")}
    patients = db.execute(select(Patient).where(Patient.id.in_(patient_ids))).scalars().all() if patient_ids else []
    patient_map = {p.id: p for p in patients}

    enriched = []
    for row in rows:
        p = patient_map.get(str(row.get("patient_id") or ""))
        enriched.append({
            "id": str(row.get("id") or ""),
            "short_id": str(row.get("short_id") or row.get("id") or "")[:12],
            "patient_id": str(row.get("patient_id") or ""),
            "name": _safe_text(row.get("name") or getattr(p, "name", "")),
            "lesion_id": _safe_text(row.get("lesion_id") or row.get("image_id")),
            "diagnosis_label": _safe_text(row.get("diagnosis_label") or getattr(p, "diagnosis", "") or "unknown"),
            "age": row.get("age") if row.get("age") not in (None, "") else getattr(p, "age", ""),
            "sex": _safe_text(row.get("sex") or "unknown"),
            "localization": _safe_text(row.get("localization") or "unknown"),
            "department": _safe_text(getattr(p, "department", "") or row.get("department") or "unknown"),
            "risk_level": _safe_text(row.get("risk_level") or getattr(p, "risk_level", "") or "unknown"),
            "description": _safe_text(row.get("description") or row.get("title") or row.get("content") or row.get("original_filename"))[:360],
            "data_type": _safe_text(row.get("data_type") or row.get("modality") or "unknown"),
            "embedding_status": _asset_vector_state(row),
            "image_path": row.get("image_path") or row.get("thumbnail_path") or row.get("file_path") or "",
        })

    age_distribution = Counter(_asset_age_bucket(row.get("age")) for row in enriched)
    sex_distribution = Counter(row.get("sex") or "unknown" for row in enriched)
    diagnosis_distribution = Counter(row.get("diagnosis_label") or "unknown" for row in enriched)
    risk_distribution = Counter(row.get("risk_level") or "unknown" for row in enriched)
    department_distribution = Counter(row.get("department") or "unknown" for row in enriched)
    modality_distribution = Counter(row.get("data_type") or "unknown" for row in enriched)
    high_risk_rows = [row for row in enriched if row.get("risk_level") in HIGH_RISK_LEVELS or str(row.get("risk_level") or "").lower() == "high"]

    return {
        "success": True,
        "scope": "hospital",
        "source": "current_multimodal_asset_cache",
        "asset_rows": enriched,
        "asset_count": len(enriched),
        "patient_count": len({row.get("patient_id") for row in enriched if row.get("patient_id")}),
        "department_count": len(department_distribution),
        "image_count": sum(1 for row in enriched if row.get("data_type") == "image" or row.get("image_path")),
        "high_risk_count": len(high_risk_rows),
        "followup_count": 0,
        "doctor_note_count": 0,
        "action_log_count": 0,
        "age_distribution": _counter_dict(age_distribution),
        "sex_distribution": _counter_dict(sex_distribution),
        "diagnosis_distribution": _counter_dict(diagnosis_distribution),
        "risk_distribution": _counter_dict(risk_distribution),
        "department_distribution": _counter_dict(department_distribution),
        "multimodal_distribution": _counter_dict(modality_distribution),
        "high_risk_distribution": _counter_dict(Counter(row.get("diagnosis_label") or "unknown" for row in high_risk_rows)),
        "high_risk_patients": [
            {
                "id": row.get("patient_id") or "-",
                "name": row.get("name") or "-",
                "department": row.get("department") or "-",
                "diagnosis": row.get("diagnosis_label") or "-",
                "risk_level": row.get("risk_level") or "-",
            }
            for row in high_risk_rows[:20]
        ],
    }


def _asset_report_local_analysis(data: dict[str, Any]) -> dict[str, Any]:
    total = int(data.get("asset_count") or 0)
    patients = int(data.get("patient_count") or 0)
    high = int(data.get("high_risk_count") or 0)
    top_dx = next(iter(data.get("diagnosis_distribution") or {"unknown": 0}), "unknown")
    return {
        "executive_summary": f"本报告基于当前检索结果中的 {total} 条多模态资产生成，覆盖 {patients} 名患者，其中 {high} 条记录提示需要重点风险关注。检索结果以 {top_dx} 等诊断类别为主要分布，可用于医生复核、相似病例对照和队列管理参考。",
        "key_findings": [
            "当前检索结果可按诊断类别、风险等级、年龄段、性别和部位进行结构化复核。",
            "高风险或疑似高风险记录应优先进入人工复核队列，并结合原始影像、病史和必要检查综合判断。",
            "Embedding 状态可作为相似病例检索可靠性的辅助质量指标；缺失表征的影像建议补全后再纳入精确向量分析。",
        ],
        "risk_interpretation": "风险分层反映系统内管理标签和检索上下文，不等同于最终临床诊断。对于高风险或诊断类别集中区域，应重点关注影像质量、病灶部位、年龄性别分布和既往记录的一致性。",
        "clinical_support_suggestions": [
            "优先复核高风险记录、诊断标签与影像表现不一致记录，以及描述信息不足但相似度较高的记录。",
            "将本报告作为病例会诊或科室质控的辅助材料，结合皮肤镜图像、病理结果和医生面诊信息形成最终判断。",
            "对当前检索命中的代表性影像进行二次标注，可提升后续 Threshold JAG 和多模态检索的稳定性。",
        ],
        "management_suggestions": [
            "持续监测不同诊断类别、部位和风险等级的数量变化，建立可追溯的复核闭环。",
            "对缺失 embedding、缺失年龄/性别/部位字段的病例进行数据质量补全。",
            "将相似病例检索结果与医生复核结论进行对照，逐步校准检索阈值和风险标签。",
        ],
        "limitations": "本报告仅基于当前检索结果和系统记录字段生成，可能受导入质量、表征缺失、标签偏差和样本量影响；不能替代医生诊断、病理检查或治疗决策。",
    }


def generate_asset_ai_analysis(data: dict[str, Any], report_type: str) -> tuple[dict[str, Any], bool]:
    client = _client()
    fallback = _asset_report_local_analysis(data)
    if client is None:
        return fallback, False
    prompt_data = {
        "report_type": report_type,
        "asset_count": data.get("asset_count"),
        "patient_count": data.get("patient_count"),
        "diagnosis_distribution": data.get("diagnosis_distribution"),
        "risk_distribution": data.get("risk_distribution"),
        "age_distribution": data.get("age_distribution"),
        "sex_distribution": data.get("sex_distribution"),
        "localization_distribution": Counter(row.get("localization") or "unknown" for row in data.get("asset_rows", [])),
        "department_distribution": data.get("department_distribution"),
        "modality_distribution": data.get("multimodal_distribution"),
        "high_risk_examples": data.get("high_risk_patients"),
        "sample_assets": (data.get("asset_rows") or [])[:20],
    }
    try:
        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是皮肤科多模态影像检索与医院质控分析专家。"
                        "请基于给定检索结果生成专业、深入但谨慎的临床辅助分析。"
                        "不得编造数据，不得给出最终诊断，不得替代医生决策。只返回 JSON。"
                    ),
                },
                {"role": "user", "content": json.dumps(prompt_data, ensure_ascii=False, default=str)},
            ],
            temperature=0.18,
            response_format={"type": "json_object"},
        )
        parsed = _extract_json(resp.choices[0].message.content or "")
        fallback.update({k: parsed.get(k, fallback[k]) for k in fallback.keys()})
        return fallback, True
    except Exception:
        return fallback, False


def _asset_rows_latex(rows: list[dict[str, Any]], limit: int = 18) -> str:
    out = []
    for row in rows[:limit]:
        out.append(
            f"{latex_escape(row.get('patient_id'))} & {latex_escape(row.get('lesion_id'))} & "
            f"{latex_escape(row.get('diagnosis_label'))} & {latex_escape(row.get('age'))} & "
            f"{latex_escape(row.get('sex'))} & {latex_escape(row.get('localization'))} & "
            f"{latex_escape(row.get('risk_level'))} & {latex_escape(row.get('embedding_status'))} \\\\"
        )
    return "\n".join(out) or r"暂无 & 暂无 & 暂无 & 暂无 & 暂无 & 暂无 & 暂无 & 暂无 \\"


def _asset_examples_latex(examples: list[dict[str, Any]], report_dir: Path) -> str:
    if not examples:
        return "当前检索结果未找到可嵌入 PDF 的本地影像示例。"
    chunks = []
    for item in examples:
        rel = Path(item["path"]).relative_to(report_dir).as_posix()
        chunks.append(rf"""\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.58\textwidth]{{\detokenize{{{rel}}}}}
\caption{{{latex_escape(item.get('caption'))}}}
\end{{figure}}""")
    return "\n".join(chunks)


def generate_asset_latex(data: dict[str, Any], analysis: dict[str, Any], chart_paths: dict[str, str], examples: list[dict[str, Any]], payload: dict[str, Any], report_dir: Path) -> str:
    report_type = AI_ASSET_REPORT_TYPES.get(str(payload.get("report_type") or ""), "AI 临床复核辅助报告")
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    findings = "\n".join(rf"\item {latex_escape(x)}" for x in analysis.get("key_findings", []))
    clinical = "\n".join(rf"\item {latex_escape(x)}" for x in analysis.get("clinical_support_suggestions", []))
    management = "\n".join(rf"\item {latex_escape(x)}" for x in analysis.get("management_suggestions", []))
    return rf"""\documentclass[UTF8,fontset=none,a4paper,11pt]{{ctexart}}
\usepackage[margin=2.1cm]{{geometry}}
{latex_cjk_font_preamble()}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\usepackage{{fancyhdr}}
\usepackage{{enumitem}}
\definecolor{{medicalblue}}{{HTML}}{{143A5C}}
\definecolor{{medicalcyan}}{{HTML}}{{2878B9}}
\definecolor{{medicalgray}}{{HTML}}{{64748B}}
\hypersetup{{colorlinks=true, linkcolor=medicalblue, urlcolor=medicalcyan}}
\pagestyle{{fancy}}
\fancyhf{{}}
\lhead{{AI 多模态检索报告}}
\rhead{{{latex_escape(report_type)}}}
\cfoot{{\thepage}}
\setlist{{itemsep=0.25em}}
\begin{{document}}
\begin{{titlepage}}
\centering
\vspace*{{2.0cm}}
{{\Huge\bfseries\color{{medicalblue}} AI 多模态检索结果临床分析报告\par}}
\vspace{{0.7cm}}
{{\Large {latex_escape(report_type)}\par}}
\vspace{{1.1cm}}
\begin{{tabular}}{{rl}}
生成时间： & {latex_escape(generated_at)}\\
资产数量： & {int(data.get('asset_count') or 0)}\\
患者数量： & {int(data.get('patient_count') or 0)}\\
影像数量： & {int(data.get('image_count') or 0)}\\
重点风险： & {int(data.get('high_risk_count') or 0)}\\
\end{{tabular}}
\vfill
\begin{{minipage}}{{0.88\textwidth}}
\small\color{{medicalgray}} 本报告基于当前检索结果自动生成，仅用于医生复核、病例管理和科研统计辅助参考，不构成独立诊断意见，不替代医生临床判断。
\end{{minipage}}
\end{{titlepage}}

\section{{报告摘要}}
{latex_escape(analysis.get('executive_summary'))}

\section{{检索结果统计汇总}}
\begin{{longtable}}{{p{{0.36\textwidth}}p{{0.22\textwidth}}p{{0.34\textwidth}}}}
\toprule
指标 & 数值 & 临床含义 \\
\midrule
检索资产数 & {int(data.get('asset_count') or 0)} & 当前用于分析的多模态记录数量 \\
覆盖患者数 & {int(data.get('patient_count') or 0)} & 当前结果涉及的不同患者数量 \\
影像资产数 & {int(data.get('image_count') or 0)} & 可用于视觉复核和相似病例对照的记录 \\
重点风险记录 & {int(data.get('high_risk_count') or 0)} & 建议优先进入人工复核队列 \\
\bottomrule
\end{{longtable}}

{_include_graphics(chart_paths, report_dir, ['diagnosis_distribution', 'risk_distribution', 'age_distribution', 'sex_distribution', 'multimodal_distribution'], 'zh')}

\section{{风险分层与诊断类别解读}}
{latex_escape(analysis.get('risk_interpretation'))}
\subsection{{诊断类别分布}}
\begin{{longtable}}{{lrr}}\toprule
诊断类别 & 数量 & 占比 \\\midrule
{_latex_table_rows(data.get('diagnosis_distribution') or {{}}, max(1, int(data.get('asset_count') or 0)))}
\bottomrule\end{{longtable}}
\subsection{{风险等级分布}}
\begin{{longtable}}{{lrr}}\toprule
风险等级 & 数量 & 占比 \\\midrule
{_latex_table_rows(data.get('risk_distribution') or {{}}, max(1, int(data.get('asset_count') or 0)))}
\bottomrule\end{{longtable}}

\section{{代表性多模态影像示例}}
{_asset_examples_latex(examples, report_dir)}

\section{{当前检索结果明细节选}}
\begin{{longtable}}{{llllllll}}\toprule
patient\_id & lesion & diagnosis & age & sex & localization & risk & embedding \\\midrule
{_asset_rows_latex(data.get('asset_rows') or [])}
\bottomrule\end{{longtable}}

\section{{AI 关键发现}}
\begin{{itemize}}{findings}\end{{itemize}}

\section{{临床辅助分析建议}}
\begin{{itemize}}{clinical}\end{{itemize}}

\section{{数据质量与管理建议}}
\begin{{itemize}}{management}\end{{itemize}}

\section{{局限性与使用边界}}
{latex_escape(analysis.get('limitations'))}

\section{{结论}}
建议将本报告作为当前检索结果的结构化复核材料，结合原始影像、病史、病理结果和医生面诊信息进行最终判断；对高风险、表征缺失或字段不完整的病例优先补充复核。
\end{{document}}
"""


def create_ai_asset_report(db: Session, lancedb_service: Any, asset_ids: list[str], report_type: str, user_id: str) -> dict[str, Any]:
    report_id = f"med_{uuid.uuid4().hex[:12]}"
    safe_report_type = str(report_type or "clinical_review").strip() or "clinical_review"
    tex_dir = REPORT_ROOT / "internal_tex" / report_id
    pdf_dir = REPORT_ROOT / "pdf" / report_id
    figures_dir = tex_dir / "figures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    payload = {"asset_ids": list(asset_ids or [])[:1000], "report_type": safe_report_type, "include_ai_analysis": True, "include_charts": True}
    report = MedicalReport(
        id=report_id,
        scope="hospital",
        department="",
        patient_id="",
        report_type=safe_report_type,
        language="zh",
        status="running",
        created_by=user_id,
        payload={"request": payload, "events": ["正在汇总当前检索资产"]},
    )
    db.add(report)
    db.commit()
    try:
        data = collect_asset_report_data(db, lancedb_service, payload["asset_ids"])
        chart_paths = generate_charts(data, figures_dir, "zh")
        examples = _copy_asset_example_images(data.get("asset_rows") or [], figures_dir, limit=6)
        analysis, ai_used = generate_asset_ai_analysis(data, safe_report_type)
        tex = generate_asset_latex(data, analysis, chart_paths, examples, payload, tex_dir)
        tex_path = tex_dir / "report.tex"
        tex_path.write_text(tex, encoding="utf-8")
        compile_result = compile_latex_to_pdf(tex_path, pdf_dir)
        pdf_path = Path(str(compile_result.get("pdf_path") or ""))
        pdf_available = bool(compile_result.get("success") and pdf_path.exists())
        report.status = "pdf_ready" if pdf_available else "pdf_failed"
        report.summary = str(analysis.get("executive_summary") or "")[:4000]
        report.tex_path = str(tex_path)
        report.pdf_path = str(pdf_path) if pdf_available else ""
        report.error = "" if pdf_available else "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。"
        report.payload = {
            "request": payload,
            "ai_used": ai_used,
            "stats": {
                "asset_count": data.get("asset_count"),
                "patient_count": data.get("patient_count"),
                "high_risk_count": data.get("high_risk_count"),
                "image_count": data.get("image_count"),
            },
            "analysis": analysis,
            "chart_count": len(chart_paths),
            "image_example_count": len(examples),
            "internal_compile": {
                "engine": compile_result.get("engine"),
                "error": compile_result.get("error"),
                "log_tail": compile_result.get("log_tail"),
            },
        }
        db.commit()
        if pdf_available:
            return {
                "success": True,
                "report_id": report_id,
                "status": "pdf_ready",
                "pdf_available": True,
                "pdf_url": report_url(report_id, "pdf"),
                "message": "AI PDF 报告已生成，可下载。",
            }
        return {
            "success": False,
            "report_id": report_id,
            "status": "pdf_failed",
            "pdf_available": False,
            "message": "报告生成失败，请联系管理员或重试。",
            "error": str(compile_result.get("error") or report.error),
        }
    except Exception as exc:
        report.status = "pdf_failed"
        report.error = "PDF 报告生成失败，请重新生成或联系管理员检查服务器报告生成环境。"
        report.payload = {"request": payload, "error": str(exc)}
        db.commit()
        return {
            "success": False,
            "report_id": report_id,
            "status": "pdf_failed",
            "pdf_available": False,
            "message": "报告生成失败，请联系管理员或重试。",
            "error": str(exc),
        }

