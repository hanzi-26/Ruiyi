-- 用 psql 连接到默认 postgres 数据库后执行：
-- psql -U postgres -d postgres -f sql/00_create_database.sql

CREATE USER ry_agent WITH PASSWORD 'ry_agent_123';
CREATE DATABASE ry_agent_demo OWNER ry_agent ENCODING 'UTF8' TEMPLATE template0;
GRANT ALL PRIVILEGES ON DATABASE ry_agent_demo TO ry_agent;
