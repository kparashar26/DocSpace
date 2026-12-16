
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from redis import Redis

from app.api.routes.auth import router as auth_router
from app.api.routes.documents import router as documents_router
from app.api.routes.chat import router as chat_router
from app.api.routes.workspaces import router as workspaces_router
from app.api.routes.admin import router as admin_router

from app.core.config import settings
from app.db.session import engine
from app.core.observability import (
    configure_observability,
    shutdown_observability,
)
from app.services.token_revocation_service import TokenRevocationService
from app.services.embedding_service import embedding_service
from app.services.llm_service import ollama_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage shared service connections during the API lifecycle.

    Each Gunicorn worker creates its own Redis connection and HTTP clients.

    All workers communicate with the same Redis server, dedicated
    BGE-M3 embedding service, and configured LLM provider.
    """

    redis_client = Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
        health_check_interval=30,
    )

    try:
        # Verify Redis is reachable before accepting API requests.
        redis_client.ping()

        app.state.token_revocation_service = TokenRevocationService(
            redis_client=redis_client,
            key_prefix=settings.REDIS_KEY_PREFIX,
        )

        # Verify that the dedicated BGE-M3 service is ready.
        embedding_service.health_check()

        yield

    finally:
        # Close service connections before shutting down telemetry.
        ollama_service.close()
        embedding_service.close()
        redis_client.close()

        # Flush pending traces and metrics before worker shutdown.
        shutdown_observability()


# Create the main DocSpace API application.
app = FastAPI(
    title="DocSpace API",
    description=(
        "Backend API for DocSpace document management, "
        "authentication and document processing."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# Configure telemetry before the API starts receiving requests.
configure_observability(
    app=app,
    sqlalchemy_engine=engine,
)


# Allow the local React frontend to communicate with this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register the existing API routers.
app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(workspaces_router)
app.include_router(admin_router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Check whether the main DocSpace API is running."""

    return {"status": "ok"}
