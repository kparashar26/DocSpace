
from contextlib import asynccontextmanager

from fastapi import FastAPI
# Handle cross-origin requests from the React frontend.
from fastapi.middleware.cors import CORSMiddleware

from redis import Redis

from app.api.routes.auth import router as auth_router
from app.api.routes.documents import router as documents_router
from app.api.routes.chat import router as chat_router
# Import the workspace management API.
from app.api.routes.workspaces import router as workspaces_router

# Admin APIs for users, roles, permissions, and dashboard data.
from app.api.routes.admin import router as admin_router

from app.core.config import settings
from app.services.token_revocation_service import TokenRevocationService
from app.services.embedding_service import embedding_service




@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage shared service connections during the API lifecycle.

    Each API worker creates its own Redis connection and HTTP client.

    All API workers communicate with the same Redis server and
    the same dedicated BGE-M3 embedding service.
    """

    # Create a Redis client using the configured connection URL.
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

        # Create the token revocation service for this worker.
        app.state.token_revocation_service = TokenRevocationService(
            redis_client=redis_client,
            key_prefix=settings.REDIS_KEY_PREFIX,
        )

        # Verify that the separate BGE-M3 embedding service is ready.
        # This also confirms that its model has already been loaded.
        embedding_service.health_check()

        # Start accepting API requests after both dependencies are ready.
        yield

    finally:
        # Close the embedding service HTTP client for this API worker.
        embedding_service.close()

        # Close the Redis connection when this worker shuts down.
        redis_client.close()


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
# Allow the local React frontend to communicate with this API.
app.add_middleware(
    CORSMiddleware,

    # Explicit frontend origins are safer than allowing every origin.
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],

    # Allow standard API operations.
    allow_credentials=True,
    allow_methods=["*"],

    # Allow headers such as Authorization and Content-Type.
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
