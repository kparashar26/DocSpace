
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # PostgreSQL database connection.
    DATABASE_URL: str

    # JWT authentication configuration.
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Shared Redis storage for JWT token revocation.
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_KEY_PREFIX: str = "docspace:revoked"

    # Supabase private document storage.
    SUPABASE_URL: str
    SUPABASE_SECRET_KEY: str
    SUPABASE_STORAGE_BUCKET: str = "docspace-documents"

    # Qdrant vector database configuration.
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION_NAME: str = "docspace_chunks"

    # Ollama local LLM configuration.
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3:4b"
    OLLAMA_TIMEOUT_SECONDS: int = 180
    OLLAMA_NUM_CTX: int = 8192
    OLLAMA_TEMPERATURE: float = 0.2

    # Dedicated BGE-M3 embedding service configuration.

    # URL of the separate embedding service.
    EMBEDDING_SERVICE_URL: str = "http://127.0.0.1:8001"

    # Shared secret used to authenticate embedding requests.
    EMBEDDING_SERVICE_API_KEY: str

    # Maximum time allowed for embedding generation.
    EMBEDDING_SERVICE_TIMEOUT_SECONDS: int = 300

    # Load configuration from the project's .env file.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Create one shared application settings instance.
settings = Settings()
