SELECT id, name, department, diagnosis, stage, risk_level FROM patients ORDER BY id;
SELECT patient_id, role, risk_level, need_doctor, left(content, 80) AS content, meta, created_at FROM chat_messages ORDER BY created_at DESC LIMIT 10;
SELECT patient_id, title, left(content, 120) AS content, trace_type, created_at FROM action_logs ORDER BY created_at DESC LIMIT 10;
SELECT patient_id, tool_name, status, response_payload, created_at FROM mcp_tool_calls ORDER BY created_at DESC LIMIT 10;
