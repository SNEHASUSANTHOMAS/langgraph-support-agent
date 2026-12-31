from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/support_agent"

    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"

    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    docs_base_url: str = "https://docs.astral.sh/uv/"
    crawl_delay_seconds: float = 0.5
    max_pages: int = 40

    confidence_threshold: float = 0.45
    max_agent_steps: int = 10

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


settings = Settings()

