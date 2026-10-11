\dt
SELECT id, username, role, display_name, patient_id FROM app_users ORDER BY id;
SELECT id, name, display_name, category, required_role, enabled FROM mcp_tools ORDER BY category, name;
SELECT id, title, source, left(content, 80) AS chunk FROM knowledge_chunks ORDER BY id LIMIT 10;
SELECT id, patient_id, input_type, original_filename, parse_status, created_at FROM multimodal_inputs ORDER BY id DESC LIMIT 10;
SELECT id, patient_id, tool_name, status, created_at FROM mcp_tool_calls ORDER BY id DESC LIMIT 10;
