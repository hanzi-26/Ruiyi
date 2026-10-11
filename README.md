# 睿医助手 Agent Demo

本版本新增高级白色主题与独立医院端 Agent Hub：

- 前端改为高级白色主题，并整体放大界面字号；
- 医生端隐藏右侧重复 Action Log 栏，主区域扩展为完整医生工作台；
- 新增医生端顶部信息 Hero 与三项概览指标；
- 患者实时情况、AI 实时分析改为双卡片布局；
- 医生处置操作区独立为指令条；
- 多模态资料输入与文本知识库 RAG 仍嵌入同一工作区；
- 患者最近对话记录保持医生只读观察，不提供医生聊天输入框。
- 新增医院端 Agent Hub：Agent 实例管理、纠纷风险态势、财务与抽成结算、数据资产运营。
- 医院端使用独立页面与 `/api/hospital/overview` 后端接口，不复用管理员控制台展示。

## 使用方式

进入后端目录：

```bash
cd 睿医助手_agent_demo/backend
```

新建 `.env`：
DATABASE_URL=postgresql+psycopg://ry_agent:ry_agent_123@127.0.0.1:5432/ry_agent_demo
SEED_DEMO_DATA=true

OPENAI_API_KEY=sk-your-api-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.chatanywhere.tech/v1
AI_ENABLED=true

UPLOAD_DIR=uploads
DEMO_AUTH_ENABLED=true

```bash
cp .env.example .env
```

启动：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

打开：

```text
frontend/index.html
```

默认账号：

- 患者：patient001 / 123456
- 医生：doctor / 123456
- 医院端：hospital / 123456
- 管理员：admin / 123456

## 高性能数据导入

大型本地数据集优先使用 `/api/admin/imports/local-dataset`，避免浏览器重复上传和解压数 GB ZIP。
在后端 `.env` 中设置允许读取的根目录：

```text
LOCAL_IMPORT_ROOTS=/absolute/dataset/root
```

请求示例：

```json
{
  "csv_path": "/absolute/dataset/root/metadata.csv",
  "image_dir": "/absolute/dataset/root/images",
  "dataset_type": "HAM10000",
  "source": "local_dataset",
  "matched_only": true,
  "allow_unmatched_images": false,
  "allow_augmented_images": false,
  "generate_embeddings": true,
  "batch_size": 500
}
```

导入器会先按 `image_id` 过滤 CSV 与图片目录，批量 upsert 患者和资产，并使用本地 CLIP 模型批量生成 512 维向量。中断任务可调用：

```text
POST /api/admin/import-jobs/{job_id}/resume
```
