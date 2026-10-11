from __future__ import annotations

import re
from typing import Any

from .ai_service import _client, _extract_json
from .config import settings
from .schemas import AnchorRef, SearchPlan


PLANNER_PROMPT = """You are a medical multimodal retrieval planner.
Convert the user's natural language query into a JSON SearchPlan for LanceDB and Threshold-JAG.
Support semantic_search, keyword_search, query_by_example, filtered_query_by_example, and hybrid_multimodal_search.
Only output valid JSON. User query: {query}
"""


def _has_any(text: str, words: list[str]) -> bool:
    return any(word in text for word in words)


def _where_from_filters(filters: dict[str, Any]) -> str | None:
    parts: list[str] = []
    for key, value in filters.items():
        if value in (None, ""):
            continue
        if key == "age_gte":
            parts.append(f"age >= {int(float(value))}")
        elif key == "age_lte":
            parts.append(f"age <= {int(float(value))}")
        elif key in {"sex", "risk_level", "diagnosis_label", "localization"}:
            parts.append(f"{key} = '{value}'")
    return " AND ".join(parts) if parts else None


def _top_k(query: str, fallback: int) -> int:
    patterns = [
        r"最(?:相似|像)的?\s*(\d+)\s*(?:个|条|例|案例|病例)?",
        r"top\s*(\d+)",
        r"返回\s*(\d+)\s*(?:个|条|例|案例|病例)?",
        r"找\s*(\d+)\s*(?:个|条|例|案例|病例)",
        r"(\d+)\s*个(?:高风险|低风险|中风险)?(?:病例|案例|记录)",
        r"(\d+)\s*(?:cases|records|results)",
    ]
    for pattern in patterns:
        m = re.search(pattern, query, re.I)
        if m:
            return max(1, min(int(m.group(1)), 100))
    return max(1, min(int(fallback or 20), 100))


def _strip_top_k(query: str) -> str:
    text = str(query or "")
    replacements = [
        (r"最(?:相似|像)的?\s*\d+\s*(?:个病例|个案例|个记录|病例|案例|记录|条|例|个)?", "最相似的病例"),
        (r"top\s*\d+", "top results"),
        (r"返回\s*\d+\s*(?:个病例|个案例|个记录|病例|案例|记录|条|例|个)?", "返回病例"),
        (r"找\s*\d+\s*(?:个病例|个案例|个记录|病例|案例|记录|条|例|个)", "找病例"),
        (r"\d+\s*个(?:高风险|低风险|中风险)?(?:病例|案例|记录)", "病例"),
        (r"\d+\s*(?:cases|records|results)", "results"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _age_filters(query: str) -> dict[str, int]:
    patterns = [
        r"(\d{1,3})\s*[-~至到]\s*(\d{1,3})\s*岁",
        r"年(?:纪|龄)?(?:在|为)?\s*(\d{1,3})\s*(?:到|至|-|~)\s*(\d{1,3})",
        r"age(?:d)?\s*(?:between)?\s*(\d{1,3})\s*(?:and|-|to)\s*(\d{1,3})",
    ]
    for pattern in patterns:
        m = re.search(pattern, query, re.I)
        if m:
            a, b = sorted([int(m.group(1)), int(m.group(2))])
            return {"age_gte": a, "age_lte": b}
    text = query.lower()
    if _has_any(text, ["elderly", "older", "senior", "老年", "老人", "高龄"]):
        return {"age_gte": 60}
    return {}


def _detect_anchor(query: str, modality_hint: str) -> AnchorRef | None:
    text = query.strip()
    candidates = [
        (r"\b(patient_id|patient)\s*[:=为]?\s*(p\d{3,})\b", "patient_id"),
        (r"(p\d{3,})", "patient_id"),
        (r"\b(p\d{3,})\b", "patient_id"),
        (r"\b(image_id|image)\s*[:=为]?\s*(ISIC_\d+)\b", "image_id"),
        (r"\b(ISIC_\d+)\b", "image_id"),
        (r"\b(lesion_id|lesion)\s*[:=为]?\s*([A-Za-z0-9_-]*VAL[_-]\d+|HAM[_-]VAL[_-]\d+)\b", "lesion_id"),
        (r"\b([A-Za-z0-9_.-]+\.(?:jpg|jpeg|png|webp|mp4|mov|wav|mp3|m4a))\b", "file_name"),
    ]
    for pattern, ref_type in candidates:
        m = re.search(pattern, text, re.I)
        if m:
            raw = m.group(2) if len(m.groups()) >= 2 else m.group(1)
            return AnchorRef(raw_value=raw, ref_type=ref_type, modality_hint=modality_hint or "unknown")
    return None


def _modality(query: str) -> tuple[str, list[str], str]:
    text = query.lower()
    if _has_any(text, ["图片和文本", "图像和文本", "图片和视频", "图片和音频", "图文音视频", "多模态", "综合", "image and text", "multimodal"]):
        return "multimodal", ["image_vector", "text_vector", "audio_vector", "video_vector", "multimodal_vector"], "multimodal"
    if _has_any(text, ["视频", "录像", "video"]):
        return "video", ["video_vector"], "video"
    if _has_any(text, ["音频", "语音", "录音", "audio", "voice"]):
        return "audio", ["audio_vector"], "audio"
    if _has_any(text, ["文本", "病历", "描述", "记录", "报告", "note", "report", "text"]):
        return "text", ["text_vector"], "text"
    if _has_any(text, ["图片", "图像", "影像", "皮肤", "病灶", "皮损", "dermoscopy", "image", "photo", "lesion", "skin", "melanoma", "mole"]):
        return "image", ["image_vector"], "image"
    return "multimodal", ["multimodal_vector"], "unknown"


def _sex_filter(query: str) -> dict[str, str]:
    text = query.lower()
    if _has_any(text, ["女性", "女", "female", "woman", "women"]):
        return {"sex": "female"}
    if _has_any(text, ["男性", "男", "male", "man", "men"]):
        return {"sex": "male"}
    return {}


def _localization_filter(query: str) -> dict[str, str]:
    text = query.lower()
    localization_aliases = [
        ("face", ["脸部", "面部", "脸", "face", "facial"]),
        ("face", ["头面部"]),
        ("upper extremity", ["上肢", "手臂", "手", "upper extremity", "arm", "hand"]),
        ("lower extremity", ["下肢", "腿", "足", "脚", "lower extremity", "leg", "foot"]),
        ("back", ["背部", "背", "back"]),
        ("chest", ["胸部", "胸", "chest"]),
        ("abdomen", ["腹部", "腹", "abdomen"]),
        ("scalp", ["头皮", "scalp"]),
        ("neck", ["颈部", "脖子", "neck"]),
        ("trunk", ["躯干", "trunk"]),
    ]
    for canonical, words in localization_aliases:
        if _has_any(text, words):
            return {"localization": canonical}
    return {}


def _metadata_filters(query: str, target_modality: str) -> dict[str, Any]:
    text = query.lower()
    filters: dict[str, Any] = {}
    filters.update(_age_filters(query))
    filters.update(_sex_filter(query))
    filters.update(_localization_filter(query))
    if _has_any(text, ["high-risk", "high risk", "高风险", "危险", "二级重要", "一级紧急"]):
        filters["risk_level"] = "high"
    diagnosis_map = [
        ("mel", ["melanoma", "黑色素瘤"]),
        ("nv", ["nevus", "mole", "色素痣", "黑色素细胞痣"]),
        ("bcc", ["basal cell", "基底细胞癌"]),
        ("akiec", ["actinic", "bowen", "光化性角化", "原位癌"]),
        ("bkl", ["benign keratosis", "良性角化", "脂溢性角化"]),
        ("df", ["dermatofibroma", "皮肤纤维瘤"]),
        ("vasc", ["vascular", "血管性病变"]),
    ]
    for label, words in diagnosis_map:
        if _has_any(text, words) or re.search(rf"(?<![a-z0-9]){label}(?![a-z0-9])", text):
            filters["diagnosis_label"] = label
            break
    return filters


def fallback_plan(query: str, top_k: int = 20) -> SearchPlan:
    query = (query or "").strip()
    target_modality, vector_fields, modality_hint = _modality(query)
    anchor = _detect_anchor(query, modality_hint)
    filters = _metadata_filters(query, target_modality)
    top = _top_k(query, top_k)
    q_lower = query.lower()
    example_words = ["为例", "参考", "类似", "最像", "相似", "similar to", "based on", "according to", "和"]
    use_anchor = bool(anchor and _has_any(q_lower, example_words))
    exact_lookup = bool(anchor and not use_anchor and re.search(r"查找|查询|patient_id|image_id|病例|记录", query, re.I))

    if exact_lookup:
        filters = {anchor.ref_type: anchor.raw_value} if anchor else filters
        return SearchPlan(
            intent="keyword_search",
            original_query=query,
            rewritten_query=query,
            anchor=anchor,
            query_source="text_query",
            target_modality=target_modality,
            vector_fields=vector_fields,
            filters=filters,
            where=_where_from_filters(filters),
            use_keyword=True,
            use_vector=False,
            use_anchor_vector=False,
            use_threshold_jag=False,
            fusion_strategy="single_vector",
            top_k=top,
            explanation="Exact identifier lookup; Threshold-JAG is disabled.",
            use_sql_filter=bool(filters),
            modality=target_modality if target_modality != "multimodal" else "all",
            embedding_field=vector_fields[0] if vector_fields else "multimodal_vector",
        )

    use_vector = True
    use_keyword = not use_anchor
    intent = "filtered_query_by_example" if use_anchor and filters else ("query_by_example" if use_anchor else ("hybrid_multimodal_search" if len(vector_fields) > 1 else "semantic_search"))
    use_threshold_jag = bool(use_vector and filters)
    return SearchPlan(
        intent=intent,
        original_query=query,
        rewritten_query=query if not use_anchor else "similar case retrieval",
        anchor=anchor,
        query_source="anchor_vector" if use_anchor else "text_query",
        target_modality=target_modality,
        vector_fields=vector_fields,
        filters=filters,
        where=_where_from_filters(filters),
        use_keyword=use_keyword,
        use_vector=use_vector,
        use_anchor_vector=use_anchor,
        use_threshold_jag=use_threshold_jag,
        fusion_strategy="rrf" if len(vector_fields) > 1 else "single_vector",
        top_k=top,
        jag_threshold=0.5,
        explanation="Rule planner parsed anchor, modality, filters and top_k from natural language.",
        use_sql_filter=bool(filters),
        modality=target_modality if target_modality != "multimodal" else "all",
        embedding_field=vector_fields[0] if vector_fields else "multimodal_vector",
    )


def normalize_model_plan(plan: SearchPlan, query: str, top_k: int) -> SearchPlan:
    # Rules are authoritative for IDs, filters and top_k; LLM may add explanation/rewrite.
    rule_plan = fallback_plan(query, top_k)
    if plan.explanation:
        rule_plan.explanation = plan.explanation
    if plan.rewritten_query and not rule_plan.use_anchor_vector:
        rule_plan.rewritten_query = plan.rewritten_query
    return rule_plan


class SearchPlannerService:
    def build_plan(self, query: str, top_k: int = 20) -> SearchPlan:
        raw_query = (query or "").strip()
        requested_top_k = max(1, min(int(top_k or 20), 100))
        extracted_top_k = _top_k(raw_query, requested_top_k)
        planning_query = _strip_top_k(raw_query)
        fallback = fallback_plan(planning_query, extracted_top_k)
        fallback.original_query = raw_query
        fallback.top_k = extracted_top_k
        client = _client()
        if not client:
            return fallback
        try:
            response = client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": "Only output valid JSON for the SearchPlan schema."},
                    {"role": "user", "content": PLANNER_PROMPT.format(query=planning_query)},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            data: dict[str, Any] = _extract_json(response.choices[0].message.content or "{}")
            data.setdefault("original_query", raw_query)
            data.setdefault("rewritten_query", planning_query)
            plan = normalize_model_plan(SearchPlan(**data), planning_query, extracted_top_k)
            plan.original_query = raw_query
            plan.top_k = extracted_top_k
            return plan
        except Exception:
            return fallback


search_planner_service = SearchPlannerService()
