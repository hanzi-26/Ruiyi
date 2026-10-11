from pathlib import Path
import re

root = Path("/Users/macbookpro/Desktop/中医数据集/睿医助手_agent_demo")
ai_path = root / "backend/app/ai_service.py"
html_path = root / "frontend/index.html"

ai = ai_path.read_text()

if "DISPUTE_RISK_RULE_TEXT" not in ai:
    ai = ai.replace(
        'ALLOWED_LEVELS = ["稳定", "三级关注", "二级重要", "一级紧急", "诊前准备"]\n',
        '''ALLOWED_LEVELS = ["稳定", "三级关注", "二级重要", "一级紧急", "诊前准备"]
RISK_LEVEL_RANK = {"稳定": 0, "三级关注": 1, "二级重要": 2, "一级紧急": 3, "诊前准备": 1}
DISPUTE_RISK_RULE_TEXT = (
    "医患纠纷防范体系：四维风险信号融合 = 医学风险40% + 沟通风险25% + "
    "依从性风险20% + 时间风险15%。三级预警闭环：一级紧急>80分；"
    "二级重要50-80分；三级关注20-50分；20分以下为稳定。"
)

''',
    )

helpers = '''def _clamp_score(value: Any, fallback: int = 0) -> int:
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
        "suggested_state": _normalize_level(patient.risk_level, level),
        "source": "patient_chat_ai",
    }


'''
if "def _risk_level_from_score" not in ai:
    ai = ai.replace("def _normalize_bool(value: Any, fallback: bool = True) -> bool:\n", helpers + "def _normalize_bool(value: Any, fallback: bool = True) -> bool:\n")

new_rule = '''def rule_assess(message: str) -> dict[str, Any]:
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

    med_words = ["药", "漏服", "剂量", "停药", "换药", "副作用", "没吃", "忘记吃", "自行"]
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

'''
ai = re.sub(r'def rule_assess\(message: str\) -> dict\[str, Any\]:\n.*?\n\ndef _compact_messages', new_rule + '\ndef _compact_messages', ai, flags=re.S)

ai = ai.replace(
    '''        "4) 风险等级规则：\\n"
        "   一级紧急：呼吸困难、持续胸痛/胸闷明显、意识改变、大出血、休克等红旗信号，建议立即联系医生/急诊。\\n"
        "   二级重要：术后发热>=38.5、伤口渗液/明显红肿、疼痛明显加重、寒战等，建议医生24小时内复核。\\n"
        "   三级关注：轻度症状、用药/依从性问题、需要继续观察或补充资料。\\n"
        "   稳定：常规随访，无明显异常。\\n"
''',
    '''        "4) 风险等级规则：" + DISPUTE_RISK_RULE_TEXT + "\\n"
        "   医学风险包括红旗症状、发热、伤口异常、疼痛加重等；沟通风险包括投诉、联系不上、解释不清等；依从性风险包括漏服、自行停药换药；时间风险包括持续、立即、越来越重等趋势。\\n"
''',
)
ai = ai.replace(
    '''        data["risk_level"] = _normalize_level(data.get("risk_level"), fallback["risk_level"])
        data["patient_status"] = _normalize_level(data.get("patient_status"), data["risk_level"])
        try:
            data["risk_score"] = int(data.get("risk_score", fallback["risk_score"]))
        except Exception:
            data["risk_score"] = fallback["risk_score"]
''',
    '''        data = _normalize_risk_data(data, fallback, "patient_status")
''',
)
ai = ai.replace(
    '''    fallback_assess = rule_assess(latest)
    fallback = {
''',
    '''    fallback_assess = rule_assess(latest)
    patient_ai_anchor = _latest_patient_ai_assessment(messages, patient)
    if patient_ai_anchor:
        fallback_assess = fallback_assess | {
            "risk_level": patient_ai_anchor["risk_level"],
            "risk_score": patient_ai_anchor["risk_score"],
            "patient_status": patient_ai_anchor["suggested_state"],
        }
    fallback = {
''',
)
ai = ai.replace(
    '''        "allowed_patient_status": ALLOWED_LEVELS,
    }
    instructions = (
''',
    '''        "allowed_patient_status": ALLOWED_LEVELS,
        "risk_rule": DISPUTE_RISK_RULE_TEXT,
        "authoritative_patient_ai_assessment": patient_ai_anchor,
    }
    instructions = (
''',
)
ai = ai.replace(
    '''        "latest_patient_message 是最新病情判断的最高优先级；历史消息用于趋势，不要把已经被患者否认的旧症状继续当成当前症状。\\n"
        "返回严格 JSON，不要 Markdown。字段：summary, risk_level, risk_score, risk_signals, risk_explanation, recommendation, suggested_state, next_actions。\\n"
        "suggested_state 只能是：稳定、三级关注、二级重要、一级紧急、诊前准备。"
''',
    '''        "latest_patient_message 是最新病情判断的最高优先级；历史消息用于趋势，不要把已经被患者否认的旧症状继续当成当前症状。\\n"
        "风险评分必须遵守：" + DISPUTE_RISK_RULE_TEXT + "\\n"
        "如果 authoritative_patient_ai_assessment 不为空，risk_level、risk_score、suggested_state 必须沿用该患者端本轮AI结果，不得另起等级或更严重；医生端只补充摘要、解释和处置建议。\\n"
        "返回严格 JSON，不要 Markdown。字段：summary, risk_level, risk_score, risk_signals, risk_explanation, recommendation, suggested_state, next_actions。\\n"
        "suggested_state 只能是：稳定、三级关注、二级重要、一级紧急、诊前准备。"
''',
)
ai = ai.replace(
    '''        data["risk_level"] = _normalize_level(data.get("risk_level"), fallback["risk_level"])
        data["suggested_state"] = _normalize_level(data.get("suggested_state"), data["risk_level"])
        try:
            data["risk_score"] = int(data.get("risk_score", fallback["risk_score"]))
        except Exception:
            data["risk_score"] = fallback["risk_score"]
''',
    '''        data = _normalize_risk_data(data, fallback, "suggested_state")
        if patient_ai_anchor:
            data["risk_level"] = patient_ai_anchor["risk_level"]
            data["risk_score"] = patient_ai_anchor["risk_score"]
            data["suggested_state"] = patient_ai_anchor["suggested_state"]
''',
)
ai_path.write_text(ai)

html = html_path.read_text()
css = '''
/* Step14: 风险分级可读性与医患纠纷评分规则 */
.doctor-kpi-grid .admin-kpi strong{color:#082f49;font-weight:950}.doctor-kpi-grid .admin-kpi span{color:#24384f;font-weight:850;font-size:14px}.patient-info-card h3{color:#082f49!important;font-weight:950}.patient-info-card .info-subtitle{color:#1f3b57!important}.risk-rule-note{margin-top:14px;padding:12px 14px;border:1px solid #cbd9e8;border-radius:8px;background:#f7fbff;color:#24384f;line-height:1.65;font-size:14px}.risk-rule-note b{color:#b42318}
'''
if "Step14: 风险分级可读性" not in html:
    html = html.replace("</style>", css + "\n</style>")

old = '''  $('doctorAnalysisCard').innerHTML=`<b>风险等级：</b><span class="badge ${cls(d.risk_level)}">${escapeHtml(d.risk_level)}</span>　<b>评分：</b>${escapeHtml(d.risk_score)}<br><b>建议状态：</b><span class="badge ${cls(d.suggested_state)}">${escapeHtml(d.suggested_state||d.risk_level)}</span><hr><b>摘要：</b><p>${escapeHtml(d.summary)}</p><b>风险解释：</b><p>${escapeHtml(d.risk_explanation)}</p><b>建议：</b><p>${escapeHtml(d.recommendation)}</p><b>下一步：</b><ul>${(d.next_actions||[]).map(x=>`<li>${escapeHtml(x)}</li>`).join('')}</ul><p class="small">提示：患者信息变化后此区域会自动更新；点击“确认预警”会把患者状态同步为上方“建议状态”或下拉框中选择的状态。</p>`;'''
new = '''  $('doctorAnalysisCard').innerHTML=`<b>风险等级：</b><span class="badge ${cls(d.risk_level)}">${escapeHtml(d.risk_level)}</span>　<b>评分：</b>${escapeHtml(d.risk_score)}<br><b>建议状态：</b><span class="badge ${cls(d.suggested_state)}">${escapeHtml(d.suggested_state||d.risk_level)}</span><div class="risk-rule-note"><b>医患纠纷防范体系</b>：医学风险40% + 沟通风险25% + 依从性风险20% + 时间风险15%。一级紧急 &gt;80分；二级重要 50-80分；三级关注 20-50分。</div><hr><b>摘要：</b><p>${escapeHtml(d.summary)}</p><b>风险解释：</b><p>${escapeHtml(d.risk_explanation)}</p><b>建议：</b><p>${escapeHtml(d.recommendation)}</p><b>下一步：</b><ul>${(d.next_actions||[]).map(x=>`<li>${escapeHtml(x)}</li>`).join('')}</ul><p class="small">提示：患者信息变化后此区域会自动更新；医生端沿用患者端本轮AI风险等级，只补充处置解释，避免重复分析导致等级偏高。</p>`;'''
if old not in html:
    raise SystemExit("doctor analysis render line not found")
html = html.replace(old, new)
html_path.write_text(html)
