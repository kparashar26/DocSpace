
import logging
import time
from threading import Lock

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    HTTP client for the dedicated DocSpace BGE-M3 embedding service.

    Main API workers send embedding requests to the dedicated service
    instead of loading BGE-M3 independently.
    """

    def __init__(self):
        self.base_url = settings.EMBEDDING_SERVICE_URL.rstrip("/")
        self.api_key = settings.EMBEDDING_SERVICE_API_KEY
        self.timeout = settings.EMBEDDING_SERVICE_TIMEOUT_SECONDS

        self._client = None
        self._client_lock = Lock()

    def _get_client(self) -> httpx.Client:
        """Create and reuse one HTTP client per API worker."""

        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = httpx.Client(
                        base_url=self.base_url,
                        timeout=httpx.Timeout(self.timeout),
                        headers={"X-API-Key": self.api_key},
                    )

        return self._client

    def health_check(self) -> None:
        """Verify that the embedding service and BGE-M3 are ready."""

        try:
            response = self._get_client().get("/health")
            response.raise_for_status()

            health_data = response.json()

            if (
                health_data.get("status") != "ok"
                or health_data.get("model_loaded") is not True
            ):
                raise RuntimeError(
                    "Embedding service is running but BGE-M3 "
                    "is not ready."
                )

            logger.info("Embedding service health check successful.")

        except httpx.HTTPError as exc:
            logger.exception(
                "Could not connect to the embedding service."
            )

            raise RuntimeError(
                "Embedding service is unavailable."
            ) from exc

    def _generate_embeddings(
        self,
        texts: list[str],
        include_sparse: bool = False,
    ) -> dict:
        """Request and validate embeddings from the dedicated service."""

        if not texts:
            return {
                "dense_vectors": [],
                "sparse_vectors": [] if include_sparse else None,
            }

        started_at = time.perf_counter()
        outcome = "failed"

        try:
            response = self._get_client().post(
                "/embeddings",
                json={
                    "texts": texts,
                    "include_sparse": include_sparse,
                },
            )

            response.raise_for_status()
            result = response.json()

            dense_vectors = result.get("dense_vectors")

            if (
                not isinstance(dense_vectors, list)
                or len(dense_vectors) != len(texts)
            ):
                raise RuntimeError(
                    "Embedding service returned an invalid "
                    "number of dense vectors."
                )

            for vector in dense_vectors:
                if (
                    not isinstance(vector, list)
                    or len(vector) != 1024
                ):
                    raise RuntimeError(
                        "Embedding service returned a dense vector "
                        "with an invalid dimension."
                    )

            sparse_vectors = result.get("sparse_vectors")

            if include_sparse:
                if (
                    not isinstance(sparse_vectors, list)
                    or len(sparse_vectors) != len(texts)
                ):
                    raise RuntimeError(
                        "Embedding service returned an invalid "
                        "number of sparse vectors."
                    )

                for sparse_vector in sparse_vectors:
                    if (
                        not isinstance(sparse_vector, dict)
                        or not isinstance(
                            sparse_vector.get("indices"), list
                        )
                        or not isinstance(
                            sparse_vector.get("values"), list
                        )
                        or len(sparse_vector["indices"])
                        != len(sparse_vector["values"])
                    ):
                        raise RuntimeError(
                            "Embedding service returned an invalid "
                            "sparse vector."
                        )

            outcome = "success"

            return {
                "dense_vectors": dense_vectors,
                "sparse_vectors": sparse_vectors,
            }

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Embedding service returned HTTP status %s.",
                exc.response.status_code,
            )

            raise RuntimeError(
                "Embedding service rejected the embedding request."
            ) from exc

        except httpx.RequestError as exc:
            logger.exception(
                "Could not complete the embedding service request."
            )

            raise RuntimeError(
                "Could not communicate with the embedding service."
            ) from exc

        finally:
            logger.info(
                "Embedding client metrics: operation=embeddings "
                "outcome=%s elapsed_ms=%.2f input_count=%d "
                "include_sparse=%s",
                outcome,
                (time.perf_counter() - started_at) * 1000,
                len(texts),
                include_sparse,
            )

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate dense embeddings for document chunks."""

        result = self._generate_embeddings(
            texts,
            include_sparse=False,
        )

        return result["dense_vectors"]

    def embed_query(self, text: str) -> list[float]:
        """Generate a dense embedding for a search question."""

        embeddings = self.embed_documents([text])
        return embeddings[0]

    def embed_documents_with_sparse(
        self,
        texts: list[str],
    ) -> list[dict]:
        """Generate dense and sparse embeddings for document chunks."""

        result = self._generate_embeddings(
            texts,
            include_sparse=True,
        )

        dense_vectors = result["dense_vectors"]
        sparse_vectors = result["sparse_vectors"]

        return [
            {
                "dense": dense_vector,
                "sparse": sparse_vector,
            }
            for dense_vector, sparse_vector in zip(
                dense_vectors,
                sparse_vectors,
            )
        ]

    def embed_query_with_sparse(self, text: str) -> dict:
        """Generate dense and sparse embeddings for a search question."""

        embeddings = self.embed_documents_with_sparse([text])
        return embeddings[0]

    def rerank(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        """Request cross-encoder reranking from the embedding service."""

        if not passages:
            return []

        started_at = time.perf_counter()
        outcome = "failed"

        try:
            response = self._get_client().post(
                "/rerank",
                json={
                    "query": query,
                    "passages": passages,
                },
            )

            response.raise_for_status()

            result = response.json()
            scores = result.get("scores")

            if (
                not isinstance(scores, list)
                or len(scores) != len(passages)
            ):
                raise RuntimeError(
                    "Reranking service returned an invalid score count."
                )

            validated_scores = []

            for score in scores:
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                ):
                    raise RuntimeError(
                        "Reranking service returned an invalid score."
                    )

                validated_scores.append(float(score))

            outcome = "success"
            return validated_scores

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Reranking service returned HTTP status %s.",
                exc.response.status_code,
            )

            raise RuntimeError(
                "Reranking service rejected the request."
            ) from exc

        except httpx.RequestError as exc:
            logger.exception(
                "Could not communicate with the reranking service."
            )

            raise RuntimeError(
                "Reranking service is unavailable."
            ) from exc

        finally:
            logger.info(
                "Embedding client metrics: operation=rerank "
                "outcome=%s elapsed_ms=%.2f passage_count=%d",
                outcome,
                (time.perf_counter() - started_at) * 1000,
                len(passages),
            )

    def close(self) -> None:
        """Close the HTTP client when an API worker shuts down."""

        if self._client is not None:
            with self._client_lock:
                if self._client is not None:
                    self._client.close()
                    self._client = None


# One lightweight HTTP client instance per API process.
embedding_service = EmbeddingService()
