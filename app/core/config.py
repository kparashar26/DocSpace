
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

    # CloudAMQP broker for Celery background jobs.
    CELERY_BROKER_URL: str | None = None
    CELERY_RESULT_BACKEND: str | None = None

    # Supabase private document storage.
    SUPABASE_URL: str
    SUPABASE_SECRET_KEY: str
    SUPABASE_STORAGE_BUCKET: str = "docspace-documents"

    # Qdrant vector database configuration.
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION_NAME: str = "docspace_chunks"

    # Supported providers: local, ollama_cloud, cloudflare.
    LLM_PROVIDER: str = "local"

    # Local Ollama configuration.
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Ollama Cloud configuration.
    OLLAMA_CLOUD_BASE_URL: str = "https://ollama.com"
    OLLAMA_API_KEY: str | None = None

    # Ollama model configuration.
    OLLAMA_MODEL: str = "qwen3:4b"
    OLLAMA_TIMEOUT_SECONDS: int = 180
    OLLAMA_NUM_CTX: int = 8192

    # Cloudflare Workers AI configuration.
    CLOUDFLARE_ACCOUNT_ID: str | None = None
    CLOUDFLARE_API_TOKEN: str | None = None
    CLOUDFLARE_MODEL: str = "@cf/qwen/qwen3.8-27b"
    CLOUDFLARE_TIMEOUT_SECONDS: int = 180
    CLOUDFLARE_REASONING_EFFORT: str = "low"

    # Shared generation temperature.
    OLLAMA_TEMPERATURE: float = 0.2

    # Dedicated BGE-M3 embedding service configuration.
    EMBEDDING_SERVICE_URL: str = "http://127.0.0.1:8001"
    EMBEDDING_SERVICE_API_KEY: str
    EMBEDDING_SERVICE_TIMEOUT_SECONDS: int = 300




    # Cross-encoder reranking configuration.
    RERANKING_ENABLED: bool = True

    # Retrieve at least 20 candidates before reranking.
    RERANKING_CANDIDATE_MULTIPLIER: int = 4

    # Limit candidate count to control CPU and memory usage.
    RERANKING_MAX_CANDIDATES: int = 80


    # Load configuration from the project's .env file.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Create one shared application settings instance.
settings = Settings()
