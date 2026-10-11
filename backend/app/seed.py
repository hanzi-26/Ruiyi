from __future__ import annotations
import hashlib
from sqlalchemy import select
from sqlalchemy.orm import Session
from .models import AppUser, KnowledgeChunk, KnowledgeText, McpTool, Patient, ActionLog, UserRole


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _chunk_text(text: str, size: int = 520, overlap: int = 80) -> list[str]:
    text = " ".join((text or "").split())
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += max(1, size - overlap)
    return chunks


def create_chunks_for_knowledge(db: Session, item: KnowledgeText) -> None:
    existing = db.execute(select(KnowledgeChunk).where(KnowledgeChunk.knowledge_id == item.id)).first()
    if existing:
        return
    for idx, chunk in enumerate(_chunk_text(item.content)):
        db.add(KnowledgeChunk(
            knowledge_id=item.id,
            title=item.title,
            chunk_index=idx,
            content=chunk,
            source=item.source,
            tags=item.tags or [],
            meta={"auto_chunked": True},
        ))


def seed_demo_data(db: Session) -> None:
    if not db.get(Patient, "p001"):
        patients = [
            Patient(id="p001", name="李明", age=42, department="骨科", diagnosis="膝关节术后康复", stage="术后第 7 天", risk_level="稳定", symptoms=["轻微疼痛", "活动受限"], medications=["塞来昔布", "头孢克洛"]),
            Patient(id="p002", name="王芳", age=36, department="普外科", diagnosis="阑尾炎术后", stage="术后第 3 天", risk_level="三级关注", symptoms=["低热", "切口轻微红肿"], medications=["阿莫西林", "布洛芬"]),
            Patient(id="p003", name="赵强", age=58, department="心内科", diagnosis="冠心病支架术后", stage="出院后第 14 天", risk_level="二级重要", symptoms=["偶发胸闷", "焦虑"], medications=["阿司匹林", "氯吡格雷", "阿托伐他汀"]),
            Patient(id="p004", name="陈雅", age=29, department="产科", diagnosis="剖宫产术后", stage="术后第 5 天", risk_level="稳定", symptoms=["切口牵拉感"], medications=["对乙酰氨基酚"]),
        ]
        db.add_all(patients)
        db.flush()
        for p in patients:
            db.add(ActionLog(patient_id=p.id, title="初始化患者档案", content=f"已导入 {p.name} 的诊后文本随访档案。", trace_type="seed"))

    if not db.execute(select(KnowledgeText).limit(1)).first():
        items = [
            KnowledgeText(title="术后切口红肿随访规则", source="demo_guideline", tags=["术后", "切口", "风险"], content="术后患者如出现切口红肿、渗液、疼痛逐渐加重、发热或异味，应提示可能存在感染风险。轻微红肿可先记录体温、疼痛评分和照片；若伴随发热、渗液、明显加重，应升级为医生复核。"),
            KnowledgeText(title="用药依从性与停药边界", source="demo_guideline", tags=["用药", "依从性"], content="患者不得自行停药、换药或调整剂量。出现漏服、重复服药或疑似不良反应时，Agent 应收集药名、剂量、服药时间、症状表现，并建议医生确认。涉及抗凝药、抗血小板药、降压药、降糖药时应提高关注等级。"),
            KnowledgeText(title="胸痛和呼吸困难高风险信号", source="demo_guideline", tags=["心内科", "急症", "预警"], content="支架术后或心血管高风险患者如出现持续胸痛、呼吸困难、意识不清、大汗、晕厥等，应作为一级紧急预警处理。Agent 应建议立即联系医生或急诊，不应让患者等待观察。"),
            KnowledgeText(title="诊后随访状态定义", source="product_design", tags=["状态机", "ADS"], content="患者状态包括稳定、三级关注、二级重要、一级紧急、诊前准备。稳定代表无明显异常，按原计划随访；三级关注代表用药、依从性或轻微症状波动，需要补充信息；二级重要代表明显异常或症状加重，需要医生复核；一级紧急代表可能危及生命或急性恶化，应立即介入。"),
        ]
        db.add_all(items)
        db.flush()
        for item in items:
            create_chunks_for_knowledge(db, item)

    # 如果从 Step3 数据库升级，knowledge_texts 已存在但 knowledge_chunks 为空，这里自动补切片。
    if not db.execute(select(KnowledgeChunk).limit(1)).first():
        for item in db.execute(select(KnowledgeText).order_by(KnowledgeText.id.asc())).scalars().all():
            create_chunks_for_knowledge(db, item)

    demo_users = [
        (AppUser(id="u_patient_p001", username="patient001", password_hash=hash_password("123456"), role="patient", active_role="patient", display_name="李明本人", patient_id="p001", department="骨科"), ["patient"]),
        (AppUser(id="u_doctor_demo", username="doctor", password_hash=hash_password("123456"), role="doctor", active_role="doctor", display_name="演示医生", department="骨科/普外/心内"), ["doctor"]),
        (AppUser(id="u_hospital_demo", username="hospital", password_hash=hash_password("123456"), role="hospital", active_role="hospital", display_name="医院端运营"), ["hospital"]),
        (AppUser(id="u_admin_demo", username="admin", password_hash=hash_password("123456"), role="admin", active_role="admin", display_name="医院管理员", department="全院"), ["admin", "doctor", "hospital"]),
        (AppUser(id="u_researcher_demo", username="researcher", password_hash=hash_password("123456"), role="researcher", active_role="researcher", display_name="科研数据管理员", department="科研部"), ["researcher"]),
    ]
    for u, roles in demo_users:
        existing_user = db.get(AppUser, u.id)
        if not existing_user:
            db.add(u)
            db.flush()
            existing_user = u
        if not existing_user.active_role:
            existing_user.active_role = roles[0]
        for role in roles:
            if not db.execute(select(UserRole).where(UserRole.user_id == existing_user.id, UserRole.role == role)).scalar_one_or_none():
                db.add(UserRole(user_id=existing_user.id, role=role))

    tools = [
        McpTool(name="rag.search", display_name="文本知识库检索", version="0.1.0", category="knowledge", required_role="patient", description="从 PostgreSQL 文本知识库切片中检索与问题相关的上下文。", input_schema={"query": "string", "top_k": "number"}, output_schema={"contexts": "array"}),
        McpTool(name="risk.assess", display_name="文本风险分级", version="0.1.0", category="risk", required_role="patient", description="基于患者文本、档案和 RAG 上下文进行风险分级。", input_schema={"patient_id": "string", "message": "string"}, output_schema={"risk_level": "string", "risk_score": "number"}),
        McpTool(name="multimodal.parse_text", display_name="多模态文本解析", version="0.1.0", category="ingestion", required_role="patient", description="把上传文件或文本输入解析为结构化记录。当前 demo 支持文本和文件元数据。", input_schema={"input_id": "number"}, output_schema={"parsed_text": "string"}),
        McpTool(name="notification.mock", display_name="预警通知模拟", version="0.1.0", category="execution", required_role="doctor", description="模拟向医生端推送预警或回访任务。", input_schema={"patient_id": "string", "message": "string"}, output_schema={"sent": "boolean"}),
    ]
    for t in tools:
        if not db.execute(select(McpTool).where(McpTool.name == t.name)).scalar_one_or_none():
            db.add(t)

    db.commit()
