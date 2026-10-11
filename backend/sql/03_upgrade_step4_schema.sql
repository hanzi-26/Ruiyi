-- Step4 增量升级脚本：如果你已经使用 Step3 数据库，可执行本脚本创建新增表。
-- 后端启动时也会自动 Base.metadata.create_all 创建缺失表；本脚本用于 pgAdmin/psql 手动检查。
-- 执行：/Library/PostgreSQL/18/bin/psql -U ry_agent -d ry_agent_demo -f sql/03_upgrade_step4_schema.sql

CREATE TABLE IF NOT EXISTS knowledge_chunks (
  id SERIAL PRIMARY KEY,
  knowledge_id INTEGER,
  title VARCHAR(255) NOT NULL,
  chunk_index INTEGER DEFAULT 0,
  content TEXT NOT NULL,
  source VARCHAR(255) DEFAULT 'demo',
  tags JSONB DEFAULT '[]'::jsonb,
  meta JSONB DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_knowledge_chunks_title ON knowledge_chunks(title);
CREATE INDEX IF NOT EXISTS ix_knowledge_chunks_created_at ON knowledge_chunks(created_at);

CREATE TABLE IF NOT EXISTS mcp_tools (
  id SERIAL PRIMARY KEY,
  name VARCHAR(128) UNIQUE NOT NULL,
  display_name VARCHAR(128) NOT NULL,
  version VARCHAR(32) DEFAULT '0.1.0',
  category VARCHAR(64) DEFAULT 'demo',
  description TEXT DEFAULT '',
  input_schema JSONB DEFAULT '{}'::jsonb,
  output_schema JSONB DEFAULT '{}'::jsonb,
  required_role VARCHAR(32) DEFAULT 'doctor',
  enabled BOOLEAN DEFAULT TRUE,
  endpoint VARCHAR(255),
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_mcp_tools_name ON mcp_tools(name);
CREATE INDEX IF NOT EXISTS ix_mcp_tools_enabled ON mcp_tools(enabled);

CREATE TABLE IF NOT EXISTS multimodal_inputs (
  id SERIAL PRIMARY KEY,
  patient_id VARCHAR(32) REFERENCES patients(id) ON DELETE CASCADE,
  input_type VARCHAR(32) NOT NULL,
  original_filename VARCHAR(255),
  stored_path VARCHAR(500),
  mime_type VARCHAR(128),
  text_content TEXT,
  parsed_text TEXT,
  parse_status VARCHAR(32) DEFAULT 'pending',
  meta JSONB DEFAULT '{}'::jsonb,
  created_by VARCHAR(64),
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_multimodal_inputs_patient_id ON multimodal_inputs(patient_id);
CREATE INDEX IF NOT EXISTS ix_multimodal_inputs_input_type ON multimodal_inputs(input_type);
CREATE INDEX IF NOT EXISTS ix_multimodal_inputs_parse_status ON multimodal_inputs(parse_status);

CREATE TABLE IF NOT EXISTS app_users (
  id VARCHAR(64) PRIMARY KEY,
  username VARCHAR(64) UNIQUE NOT NULL,
  password_hash VARCHAR(128) NOT NULL,
  role VARCHAR(32) NOT NULL,
  display_name VARCHAR(64) NOT NULL,
  patient_id VARCHAR(32),
  department VARCHAR(64),
  is_active BOOLEAN DEFAULT TRUE,
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_app_users_username ON app_users(username);
CREATE INDEX IF NOT EXISTS ix_app_users_role ON app_users(role);

-- 旧表 mcp_tool_calls 已存在则保留；如果未创建则补建。
CREATE TABLE IF NOT EXISTS mcp_tool_calls (
  id SERIAL PRIMARY KEY,
  patient_id VARCHAR(32),
  tool_name VARCHAR(128) NOT NULL,
  request_payload JSONB DEFAULT '{}'::jsonb,
  response_payload JSONB DEFAULT '{}'::jsonb,
  status VARCHAR(32) DEFAULT 'success',
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_mcp_tool_calls_patient_id ON mcp_tool_calls(patient_id);
CREATE INDEX IF NOT EXISTS ix_mcp_tool_calls_tool_name ON mcp_tool_calls(tool_name);
