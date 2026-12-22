
import logging
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.otel_runtime import (
    configure_service_telemetry,
    shutdown_service_telemetry,
)
from app.services.bge_model_service import bge_model_service


logger = logging.getLogger(__name__)


class EmbeddingRequest(BaseModel):
    """Request received from the main DocSpace API."""

    texts: list[str]
    include_sparse: bool = False


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class EmbeddingResponse(BaseModel):
    dense_vectors: list[list[float]]
    sparse_vectors: list[SparseVector] | None = None


class RerankRequest(BaseModel):
    """Question and candidate passages to be reranked."""

    query: str = Field(min_length=1, max_length=10000)
    passages: list[str] = Field(min_length=1, max_length=80)


class RerankResponse(BaseModel):
    scores: list[float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize telemetry and load BGE-M3 before accepting requests."""

    logger.info("Starting DocSpace embedding service.")

    tracer_provider, meter_provider = configure_service_telemetry(
        service_name="docspace-embedding",
        app=app,
    )

    try:
        bge_model_service.load_model()

        logger.info("Embedding service is ready.")

        yield

    finally:
        logger.info("Shutting down DocSpace embedding service.")

        shutdown_service_telemetry(
            tracer_provider,
            meter_provider,
        )


app = FastAPI(
    title="DocSpace Embedding Service",
    description="BGE-M3 embeddings and cross-encoder reranking.",
    version="1.1.0",
    lifespan=lifespan,
)


def verify_api_key(api_key: str | None) -> None:
    """Authenticate internal API requests."""

    expected_api_key = settings.EMBEDDING_SERVICE_API_KEY

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing embedding service API key.",
        )

    if not expected_api_key or not secrets.compare_digest(
        api_key,
        expected_api_key,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid embedding service API key.",
        )


@app.get("/health", tags=["Health"])
def health_check() -> dict:
    """Return model readiness information."""

    return {
        "status": "ok",
        "model_loaded": bge_model_service.is_loaded,
        "reranker_loaded": bge_model_service.is_reranker_loaded,
    }


@app.post(
    "/embeddings",
    response_model=EmbeddingResponse,
    tags=["Embeddings"],
)
def generate_embeddings(
    request: EmbeddingRequest,
    x_api_key: str | None = Header(
        default=None,
        alias="X-API-Key",
    ),
) -> EmbeddingResponse:
    """Generate dense and optional sparse document embeddings."""

    verify_api_key(x_api_key)

    started_at = time.perf_counter()
    outcome = "failed"

    try:
        bge_model_service._validate_texts(request.texts)

        if request.include_sparse:
            embeddings = (
                bge_model_service.embed_documents_with_sparse(
                    request.texts
                )
            )

            response = EmbeddingResponse(
                dense_vectors=[
                    item["dense"] for item in embeddings
                ],
                sparse_vectors=[
                    SparseVector(**item["sparse"])
                    for item in embeddings
                ],
            )

        else:
            response = EmbeddingResponse(
                dense_vectors=bge_model_service.embed_documents(
                    request.texts
                ),
                sparse_vectors=None,
            )

        outcome = "success"
        return response

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Embedding generation failed.")

        raise HTTPException(
            status_code=500,
            detail="Embedding generation failed.",
        ) from exc

    finally:
        logger.info(
            "Embedding server metrics: operation=embeddings "
            "outcome=%s elapsed_ms=%.2f input_count=%d "
            "include_sparse=%s",
            outcome,
            (time.perf_counter() - started_at) * 1000,
            len(request.texts),
            request.include_sparse,
        )


@app.post(
    "/rerank",
    response_model=RerankResponse,
    tags=["Reranking"],
)
def rerank_passages(
    request: RerankRequest,
    x_api_key: str | None = Header(
        default=None,
        alias="X-API-Key",
    ),
) -> RerankResponse:
    """Calculate cross-encoder relevance scores."""

    verify_api_key(x_api_key)

    started_at = time.perf_counter()
    outcome = "failed"

    try:
        scores = bge_model_service.rerank(
            query=request.query,
            passages=request.passages,
        )

        outcome = "success"
        return RerankResponse(scores=scores)

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Reranking request failed.")

        raise HTTPException(
            status_code=500,
            detail="Reranking failed.",
        ) from exc

    finally:
        logger.info(
            "Embedding server metrics: operation=rerank "
            "outcome=%s elapsed_ms=%.2f passage_count=%d",
            outcome,
            (time.perf_counter() - started_at) * 1000,
            len(request.passages),
        )
