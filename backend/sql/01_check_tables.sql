-- 后端第一次启动会自动建表；启动后可用这个命令检查：
-- psql -U ry_agent -d ry_agent_demo -f sql/01_check_tables.sql

\dt
SELECT id, name, department, diagnosis, stage, risk_level FROM patients ORDER BY id;
SELECT patient_id, role, content, risk_level, created_at FROM chat_messages ORDER BY created_at DESC LIMIT 10;
SELECT patient_id, title, content, created_at FROM action_logs ORDER BY created_at DESC LIMIT 10;
