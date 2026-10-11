from __future__ import annotations

from typing import Any


def normalize_sex(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in {"female", "f", "woman", "women", "女", "女性"}:
        return "female"
    if v in {"male", "m", "man", "men", "男", "男性"}:
        return "male"
    return ""


def normalize_localization(value: Any) -> str:
    v = str(value or "").strip().lower()
    mapping = {
        "脸": "face",
        "脸部": "face",
        "面部": "face",
        "头面部": "face",
        "face": "face",
        "facial": "face",
        "head/neck": "head/neck",
        "head and neck": "head/neck",
        "head": "head",
        "neck": "neck",
        "ear": "ear",
        "scalp": "scalp",
        "背部": "back",
        "back": "back",
        "躯干": "trunk",
        "trunk": "trunk",
        "上肢": "upper extremity",
        "upper extremity": "upper extremity",
        "下肢": "lower extremity",
        "lower extremity": "lower extremity",
    }
    return mapping.get(v, v)


def safe_float(value: Any) -> float | None:
    try:
        if value in [None, "", "unknown", "nan", "NaN"]:
            return None
        return float(value)
    except Exception:
        return None


def dynamic_jag_threshold(filters: dict[str, Any] | None = None, fallback: float | None = None) -> float:
    if fallback is not None:
        return min(max(float(fallback), 0.0), 1.0)
    n = len({k: v for k, v in (filters or {}).items() if v not in [None, ""]})
    if n <= 1:
        return 0.4
    if n == 2:
        return 0.5
    return 0.55


def compute_jag_score(row: dict[str, Any], filters: dict[str, Any] | None = None) -> dict[str, Any]:
    matched: list[str] = []
    failed: list[str] = []
    missing: list[str] = []
    scores: list[float] = []
    filters = filters or {}

    if filters.get("sex"):
        row_sex = normalize_sex(row.get("sex"))
        target_sex = normalize_sex(filters.get("sex"))
        if not row_sex:
            missing.append("sex")
            scores.append(0.5)
        elif row_sex == target_sex:
            matched.append("sex")
            scores.append(1.0)
        else:
            failed.append("sex")
            scores.append(0.0)

    if filters.get("age_gte") is not None or filters.get("age_lte") is not None:
        age = safe_float(row.get("age"))
        low = safe_float(filters.get("age_gte"))
        high = safe_float(filters.get("age_lte"))
        low = -999.0 if low is None else low
        high = 999.0 if high is None else high
        if age is None:
            missing.append("age")
            scores.append(0.5)
        elif low <= age <= high:
            matched.append("age")
            scores.append(1.0)
        else:
            gap = low - age if age < low else age - high
            failed.append("age")
            scores.append(max(0.0, 1.0 - gap / 20.0))

    if filters.get("localization"):
        row_loc = normalize_localization(row.get("localization"))
        target_loc = normalize_localization(filters.get("localization"))
        relaxed = {"head/neck", "head", "neck", "ear", "scalp", "facial"}
        if not row_loc:
            missing.append("localization")
            scores.append(0.5)
        elif row_loc == target_loc:
            matched.append("localization")
            scores.append(1.0)
        elif target_loc == "face" and row_loc in relaxed:
            matched.append("localization_relaxed")
            scores.append(0.75)
        else:
            failed.append("localization")
            scores.append(0.0)

    if filters.get("risk_level"):
        row_risk = str(row.get("risk_level") or "").strip().lower()
        target_risk = str(filters.get("risk_level") or "").strip().lower()
        if not row_risk:
            missing.append("risk_level")
            scores.append(0.5)
        elif row_risk == target_risk:
            matched.append("risk_level")
            scores.append(1.0)
        else:
            failed.append("risk_level")
            scores.append(0.25)

    if filters.get("diagnosis_label"):
        row_dx = str(row.get("diagnosis_label") or "").strip().lower()
        target_dx = str(filters.get("diagnosis_label") or "").strip().lower()
        aliases = {"melanoma": "mel", "nevus": "nv", "basal cell carcinoma": "bcc"}
        target_dx = aliases.get(target_dx, target_dx)
        if not row_dx:
            missing.append("diagnosis_label")
            scores.append(0.5)
        elif row_dx == target_dx:
            matched.append("diagnosis_label")
            scores.append(1.0)
        else:
            failed.append("diagnosis_label")
            scores.append(0.0)

    jag_score = 1.0 if not scores else sum(scores) / len(scores)
    return {
        "jag_score": float(jag_score),
        "matched_conditions": matched,
        "failed_conditions": failed,
        "missing_conditions": missing,
    }


def final_rank_score(vector_similarity: float, jag_score: float) -> float:
    return 0.7 * float(vector_similarity or 0.0) + 0.3 * float(jag_score or 0.0)
