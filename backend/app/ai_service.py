from __future__ import annotations
import json
import re
from dataclasses import dataclass
from typing import Any
from openai import OpenAI
from .config import settings
from .models import ChatMessage, KnowledgeChunk, Patient

ALLOWED_LEVELS = ["稳定", "三级关注", "二级重要", "一级紧急", "诊前准备"]
RISK_LEVEL_RANK = {"稳定": 0, "三级关注": 1, "二级重要": 2, "一级紧急": 3, "诊前准备": 1}
DISPUTE_RISK_RULE_TEXT = (
    "医患纠纷防范体系：四维风险信号融合 = 医学风险40% + 沟通风险25% + "
    "依从性风险20% + 时间风险15%。三级预警闭环：一级紧急>80分；"
    "二级重要50-80分；三级关注20-50分；20分以下为稳定。"
)


@dataclass
class AIResult:
    data: dict[str, Any]
    ai_used: bool
    model: str


def _client() -> OpenAI | None:
    if not settings.ai_enabled or not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        return None
    return OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("模型未返回 JSON")
    return json.loads(match.group(0))


def _normalize_level(level: str | None, fallback: str = "稳定") -> str:
    if not level:
        return fallback
    for allowed in ALLOWED_LEVELS:
        if allowed in str(level):
            return allowed
    if "正常" in str(level) or "观察" in str(level):
        return "稳定"
    return fallback


def _clamp_score(value: Any, fallback: int = 0) -> int:
    try:
        score = int(float(value))
    except Exception:
        score = int(fallback)
    return max(0, min(100, score))


def _risk_level_from_score(score: int) -> str:
    if score > 80:
        return "一级紧急"
    if score >= 50:
        return "二级重要"
    if score >= 20:
        return "三级关注"
    return "稳定"


def _representative_score(level: str | None) -> int:
    return {"一级紧急": 90, "二级重要": 65, "三级关注": 35, "稳定": 12, "诊前准备": 35}.get(level or "稳定", 12)


def _normalize_risk_data(data: dict[str, Any], fallback: dict[str, Any], state_key: str) -> dict[str, Any]:
    raw_level = _normalize_level(data.get("risk_level"), fallback.get("risk_level", "稳定"))
    score = _clamp_score(data.get("risk_score"), _representative_score(raw_level))
    score_level = _risk_level_from_score(score)
    if RISK_LEVEL_RANK.get(raw_level, 0) > RISK_LEVEL_RANK.get(score_level, 0):
        score = _representative_score(raw_level)
        score_level = _risk_level_from_score(score)
    data["risk_score"] = score
    data["risk_level"] = score_level
    state = _normalize_level(data.get(state_key), score_level)
    data[state_key] = state if state == "诊前准备" else score_level
    return data


def _latest_patient_ai_assessment(messages: list[ChatMessage], patient: Patient) -> dict[str, Any] | None:
    user_messages = [m for m in messages if m.role == "user"]
    if not user_messages:
        return None
    latest_user = user_messages[-1]
    level = _normalize_level(latest_user.risk_level, patient.risk_level)
    meta = latest_user.meta or {}
    score = _clamp_score(meta.get("risk_score"), _representative_score(level))
    if level != _risk_level_from_score(score):
        score = _representative_score(level)
    return {
        "risk_level": level,
        "risk_score": score,
        "suggested_state": level,
        "source": "patient_chat_ai",
    }


def _normalize_bool(value: Any, fallback: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "是", "需要"}
    if isinstance(value, (int, float)):
        return bool(value)
    return fallback


def _normalize_questions(value: Any, fallback: list[str]) -> list[str]:
    if isinstance(value, list):
        out = [str(x).strip() for x in value if str(x).strip()]
        return out[:6] or fallback
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return fallback


def _normalize_string_list(value: Any, fallback: list[str], limit: int = 8) -> list[str]:
    if isinstance(value, list):
        out = [str(x).strip() for x in value if str(x).strip()]
        return out[:limit] or fallback
    if isinstance(value, dict):
        out = []
        for k, v in value.items():
            if isinstance(v, list):
                detail = "、".join(str(x).strip() for x in v if str(x).strip())
            else:
                detail = str(v).strip()
            label = str(k).strip()
            if label and detail:
                out.append(f"{label}：{detail}")
            elif label:
                out.append(label)
        return out[:limit] or fallback
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return fallback


def _temperature_value(text: str) -> float | None:
    text = text.replace("℃", "度").replace("°C", "度").replace(" ", "")
    m = re.search(r"(体温|发烧|发热)?(3[5-9]|4[0-2])(?:[\.点度](\d))?", text)
    if not m:
        return None
    base = float(m.group(2))
    if m.group(3):
        base += float("0." + m.group(3))
    return base


def _has_negation(text: str, keyword: str) -> bool:
    # 处理“没有渗液”“不疼了”“无发热”等简单否定，避免旧版本把否定症状误判为异常。
    patterns = [f"没有.{keyword}", f"无.{keyword}", f"不.{keyword}", f"未见.{keyword}", f"{keyword}没有", f"{keyword}不"]
    return any(re.search(p, text) for p in patterns)


def rule_assess(message: str) -> dict[str, Any]:
    text = (message or "").strip().replace(" ", "")
    temp = _temperature_value(text)
    signals: list[str] = []

    medical_score = 0
    communication_score = 0
    adherence_score = 0
    time_score = 0

    emergency = []
    if re.search(r"呼吸.{0,3}困难|喘不上气|憋气", text):
        emergency.append("呼吸困难")
        medical_score = max(medical_score, 40)
    if re.search(r"胸痛|胸口痛|胸闷|胸口闷", text):
        emergency.append("胸痛/胸闷")
        medical_score = max(medical_score, 38)
    if re.search(r"意识不清|昏迷|抽搐|休克|大出血|止不住血", text):
        emergency.append("危急症状")
        medical_score = max(medical_score, 40)
    if temp and temp >= 39 and emergency:
        emergency.append(f"高热{temp:.1f}℃伴胸闷/呼吸异常")
        time_score = max(time_score, 15)
    if re.search(r"马上|立刻|现在|刚刚|持续|一直|越来越|明显加重", text):
        time_score = max(time_score, 12)
    if re.search(r"不理解|没人回复|联系不上|投诉|纠纷|不满意|解释不清", text):
        communication_score = max(communication_score, 18)

    if emergency:
        score = max(86, min(100, medical_score + communication_score + adherence_score + time_score + 42))
        level = _risk_level_from_score(score)
        return {
            "risk_level": level, "risk_score": score, "need_doctor": True, "patient_status": level,
            "follow_up_time": "立即联系医生或急诊",
            "reply": "你描述的情况可能属于高风险信号。请立即联系医生或前往急诊；如果出现持续胸痛、呼吸困难、意识异常或明显出血，请优先拨打急救电话。AI不能替代医生诊断。",
            "follow_up_questions": ["症状从什么时候开始？", "目前是否仍有胸痛、胸闷或呼吸困难？", "身边是否有人可以陪同就医？"],
            "risk_signals": emergency,
            "risk_dimensions": {"医学风险": medical_score, "沟通风险": communication_score, "依从性风险": adherence_score, "时间风险": time_score},
            "risk_rule": DISPUTE_RISK_RULE_TEXT,
        }

    important_words = ["发热", "伤口红", "红肿", "渗液", "疼痛", "痛", "加重", "头晕", "头痛", "寒战"]
    for w in important_words:
        if w in text and not _has_negation(text, w):
            signals.append(w)
    if temp and temp >= 38.5:
        signals.append(f"体温{temp:.1f}℃")
        medical_score = max(medical_score, 32)
        time_score = max(time_score, 10)
    elif temp and temp >= 37.8:
        signals.append(f"体温{temp:.1f}℃")
        medical_score = max(medical_score, 20)
    if signals:
        medical_score = max(medical_score, 28)
        if any(x in text for x in ["加重", "越来越", "明显", "持续", "寒战", "渗液"]):
            time_score = max(time_score, 12)
        score = max(50, min(80, medical_score + communication_score + adherence_score + time_score + 18))
        level = _risk_level_from_score(score)
        return {
            "risk_level": level, "risk_score": score, "need_doctor": True, "patient_status": level,
            "follow_up_time": "建议 24 小时内医生复核",
            "reply": "你提供的信息提示存在需要进一步确认的异常信号。请记录体温、症状持续时间、疼痛评分，以及伤口是否红肿或渗液；如症状加重，请尽快联系医生。AI不能替代医生诊断。",
            "follow_up_questions": ["目前最高体温是多少？", "症状从什么时候开始，是否正在加重？", "疼痛评分 1-10 分是多少？", "伤口是否有渗液、异味或明显红肿？"],
            "risk_signals": signals[:6],
            "risk_dimensions": {"医学风险": medical_score, "沟通风险": communication_score, "依从性风险": adherence_score, "时间风险": time_score},
            "risk_rule": DISPUTE_RISK_RULE_TEXT,
        }

    med_words = ["漏服", "剂量不清", "停药", "换药", "副作用", "没吃", "忘记吃", "自行", "重复服药", "少吃", "多吃"]
    med_signals = [w for w in med_words if w in text]
    if med_signals:
        adherence_score = max(adherence_score, 20 if any(w in text for w in ["停药", "换药", "自行"]) else 14)
        communication_score = max(communication_score, 8)
        score = max(20, min(49, medical_score + communication_score + adherence_score + time_score + 8))
        level = _risk_level_from_score(score)
        return {
            "risk_level": level, "risk_score": score, "need_doctor": True, "patient_status": level,
            "follow_up_time": "先补充用药信息，必要时医生确认",
            "reply": "关于用药问题，我可以帮你整理信息，但不能直接修改剂量、停药或换药。请提供药名、剂量、服药时间、是否漏服以及是否出现不良反应。",
            "follow_up_questions": ["请补充药名和剂量。", "是否漏服或重复服药？", "是否出现皮疹、腹泻、头晕等不适？"],
            "risk_signals": med_signals,
            "risk_dimensions": {"医学风险": medical_score, "沟通风险": communication_score, "依从性风险": adherence_score, "时间风险": time_score},
            "risk_rule": DISPUTE_RISK_RULE_TEXT,
        }
    return {
        "risk_level": "稳定", "risk_score": 12, "need_doctor": False, "patient_status": "稳定",
        "follow_up_time": "按原计划随访",
        "reply": "目前信息未显示明显高风险信号。建议继续按随访计划记录症状、体温、用药情况。如出现发热、疼痛加重、呼吸困难、出血等情况，请及时联系医生。",
        "follow_up_questions": ["今天体温是否正常？", "症状相比昨天是否变化？", "是否按时服药？"],
        "risk_signals": [],
        "risk_dimensions": {"医学风险": 0, "沟通风险": 0, "依从性风险": 0, "时间风险": 0},
        "risk_rule": DISPUTE_RISK_RULE_TEXT,
    }


def _compact_messages(messages: list[ChatMessage], limit: int = 8) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content[:600]} for m in messages[-limit:]]


def _compact_context(chunks: list[dict[str, Any]], limit: int = 5) -> list[dict[str, str]]:
    return [{"title": c.get("title", ""), "content": c.get("content", "")[:700], "source": c.get("source", ""), "score": str(c.get("score", ""))} for c in chunks[:limit]]


def assess_patient_chat(patient: Patient, message: str, messages: list[ChatMessage], contexts: list[dict[str, Any]]) -> AIResult:
    """患者端 GPT 分流：整合用户提供的 gpt_api_server.py 设计，但保持本项目数据库/RAG结构。"""
    fallback = rule_assess(message)
    client = _client()
    if client is None:
        fallback["retrieved_knowledge"] = _compact_context(contexts)
        return AIResult(fallback, False, "local-rule-fallback")

    patient_summary = {
        "name": patient.name,
        "age": patient.age,
        "department": patient.department,
        "diagnosis": patient.diagnosis,
        "stage": patient.stage,
        "current_status_before_this_message": patient.risk_level,
        "symptoms_in_record": patient.symptoms or [],
        "medications": patient.medications or [],
    }
    input_payload = {
        "patient": patient_summary,
        "latest_patient_message": message,
        "recent_messages_for_trend_only": _compact_messages(messages, 8),
        "retrieved_knowledge_contexts": _compact_context(contexts),
    }

    system_prompt = (
        "你是‘睿医助手’患者随访智能体。你必须遵守：\n"
        "1) 只做医疗辅助信息、风险分层、追问和转人工建议，不做诊断、不开药、不调整剂量。\n"
        "2) 患者回复必须简短、清楚、可执行，语气像诊后随访助手，不要机械重复。\n"
        "3) latest_patient_message 是本轮判断的最高优先级；recent_messages 只能用于趋势参考。若患者本轮明确否认旧症状（如没有渗液、不疼、体温正常），不得把旧症状当作当前症状继续输出。\n"
        "4) 风险等级规则：" + DISPUTE_RISK_RULE_TEXT + "\n"
        "   医学风险包括红旗症状、发热、伤口异常、疼痛加重等；沟通风险包括投诉、联系不上、解释不清等；依从性风险包括漏服、自行停药换药；时间风险包括持续、立即、越来越重等趋势。\n"
        "5) 必须严格输出 JSON 对象，不要 Markdown，不要多余文字。JSON结构：\n"
        "{\"reply\": string, \"risk_level\": \"一级紧急\"|\"二级重要\"|\"三级关注\"|\"稳定\", \"risk_score\": number, \"need_doctor\": boolean, \"patient_status\": \"一级紧急\"|\"二级重要\"|\"三级关注\"|\"稳定\"|\"诊前准备\", \"follow_up_time\": string, \"follow_up_questions\": string[], \"risk_signals\": string[]}\n"
    )

    user_prompt = (
        "患者档案、最近趋势和RAG知识如下：\n"
        + json.dumps(input_payload, ensure_ascii=False)
        + "\n请只根据本轮患者消息与必要上下文输出JSON。"
    )

    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.35,
        )
        data = _extract_json(response.choices[0].message.content or "")
        data = _normalize_risk_data(data, fallback, "patient_status")
        data["need_doctor"] = _normalize_bool(data.get("need_doctor"), data["risk_level"] != "稳定")
        data["follow_up_questions"] = _normalize_questions(data.get("follow_up_questions"), fallback["follow_up_questions"])
        data["risk_signals"] = _normalize_string_list(data.get("risk_signals"), fallback["risk_signals"])
        data.setdefault("reply", fallback["reply"])
        data.setdefault("follow_up_time", fallback["follow_up_time"])
        data["retrieved_knowledge"] = _compact_context(contexts)
        return AIResult(data, True, settings.openai_model)
    except Exception as e:
        fallback["error"] = str(e)
        fallback["retrieved_knowledge"] = _compact_context(contexts)
        return AIResult(fallback, False, "local-rule-fallback")

def doctor_analysis(patient: Patient, messages: list[ChatMessage], contexts: list[dict[str, Any]]) -> AIResult:
    # 只取患者原始消息作为医生端分析主依据，避免把 AI 回复当成“最新病情”。
    user_messages = [m for m in messages if m.role == "user"]
    latest = user_messages[-1].content if user_messages else "暂无最新患者主动描述"
    fallback_assess = rule_assess(latest)
    patient_ai_anchor = _latest_patient_ai_assessment(messages, patient)
    if patient_ai_anchor:
        fallback_assess = fallback_assess | {
            "risk_level": patient_ai_anchor["risk_level"],
            "risk_score": patient_ai_anchor["risk_score"],
            "patient_status": patient_ai_anchor["suggested_state"],
        }
    fallback = {
        "summary": f"患者 {patient.name} 当前诊断为 {patient.diagnosis}，阶段：{patient.stage}。最新患者描述：{latest}",
        "risk_level": fallback_assess["risk_level"],
        "risk_score": fallback_assess["risk_score"],
        "risk_signals": fallback_assess["risk_signals"],
        "risk_explanation": "基于患者最新主动描述、历史随访记录和本地风险规则进行演示评估。",
        "recommendation": fallback_assess["follow_up_time"],
        "suggested_state": fallback_assess["patient_status"],
        "next_actions": ["查看患者最新主动描述", "必要时发起人工回访", "记录处置结果"],
        "retrieved_knowledge": _compact_context(contexts),
    }
    client = _client()
    if client is None:
        return AIResult(fallback, False, "local-rule-fallback")

    payload = {
        "patient": {
            "id": patient.id, "name": patient.name, "age": patient.age, "department": patient.department,
            "diagnosis": patient.diagnosis, "stage": patient.stage, "current_status_before_analysis": patient.risk_level,
            "symptoms_in_record": patient.symptoms or [], "medications": patient.medications or []
        },
        "latest_patient_message": latest,
        "recent_patient_messages": _compact_messages(user_messages, 10),
        "retrieved_knowledge_contexts": _compact_context(contexts),
        "allowed_patient_status": ALLOWED_LEVELS,
        "risk_rule": DISPUTE_RISK_RULE_TEXT,
        "authoritative_patient_ai_assessment": patient_ai_anchor,
    }
    instructions = (
        "你是医生端 Agent Console 的风险分析助手。你面向医生输出患者摘要、风险解释、状态建议和下一步处置建议。\n"
        "只做辅助分析，不能替代医生诊断、处方或最终治疗决策。\n"
        "latest_patient_message 是最新病情判断的最高优先级；历史消息用于趋势，不要把已经被患者否认的旧症状继续当成当前症状。\n"
        "风险评分必须遵守：" + DISPUTE_RISK_RULE_TEXT + "\n"
        "如果 authoritative_patient_ai_assessment 不为空，risk_level、risk_score、suggested_state 必须沿用该患者端本轮AI结果，不得另起等级或更严重；医生端只补充摘要、解释和处置建议。\n"
        "返回严格 JSON，不要 Markdown。字段：summary, risk_level, risk_score, risk_signals, risk_explanation, recommendation, suggested_state, next_actions。\n"
        "suggested_state 只能是：稳定、三级关注、二级重要、一级紧急、诊前准备。"
    )
    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.25,
        )
        data = _extract_json(response.choices[0].message.content or "")
        data = _normalize_risk_data(data, fallback, "suggested_state")
        if patient_ai_anchor:
            data["risk_level"] = patient_ai_anchor["risk_level"]
            data["risk_score"] = patient_ai_anchor["risk_score"]
            data["suggested_state"] = patient_ai_anchor["suggested_state"]
        data["risk_signals"] = _normalize_string_list(data.get("risk_signals"), fallback["risk_signals"])
        data["next_actions"] = _normalize_string_list(data.get("next_actions"), fallback["next_actions"])
        data.setdefault("summary", fallback["summary"])
        data.setdefault("risk_explanation", fallback["risk_explanation"])
        data.setdefault("recommendation", fallback["recommendation"])
        data["retrieved_knowledge"] = _compact_context(contexts)
        return AIResult(data, True, settings.openai_model)
    except Exception as e:
        fallback["error"] = str(e)
        return AIResult(fallback, False, "local-rule-fallback")


def rag_answer(query: str, contexts: list[dict[str, Any]]) -> AIResult:
    client = _client()
    fallback = {
        "answer": "已完成本地文本检索。当前未启用 OpenAI API，因此只返回相关知识片段；正式接入后可生成基于知识库的回答。",
        "contexts": _compact_context(contexts),
    }
    if client is None:
        return AIResult(fallback, False, "local-rule-fallback")
    payload = {"query": query, "contexts": _compact_context(contexts, 8)}
    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": "你是医疗知识库 RAG 助手。只能基于 contexts 回答；知识不足时说明不足。不得替代医生诊断或治疗决策。用中文简洁回答。"},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.2,
        )
        return AIResult({"answer": response.choices[0].message.content or "", "contexts": _compact_context(contexts)}, True, settings.openai_model)
    except Exception as e:
        fallback["error"] = str(e)
        return AIResult(fallback, False, "local-rule-fallback")
