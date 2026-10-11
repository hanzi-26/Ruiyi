from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://ry_agent:ry_agent_123@127.0.0.1:5432/ry_agent_demo"
    seed_demo_data: bool = True
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.chatanywhere.tech/v1"
    ai_enabled: bool = True
    upload_dir: str = "uploads"
    demo_auth_enabled: bool = True
    lancedb_path: str = "./data/lancedb"
    text_embedding_model: str = "openai/clip-vit-base-patch32"
    image_embedding_model: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 512
    enable_real_embedding: bool = True
    local_import_roots: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
