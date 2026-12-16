
import logging
from threading import Lock

import httpx

from app.core.config import settings


# Create a logger for communication with the embedding service.
logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    HTTP client for the dedicated DocSpace BGE-M3 embedding service.

    The main API workers do not load BGE-M3 themselves.

    Instead, they send embedding requests to the dedicated
    embedding service and receive the generated vectors.
    """

    def __init__(self):
        # Remove a trailing slash to build consistent endpoint URLs.
        self.base_url = settings.EMBEDDING_SERVICE_URL.rstrip("/")

        # Internal API key used to authenticate embedding requests.
        self.api_key = settings.EMBEDDING_SERVICE_API_KEY

        # Maximum time allowed for an embedding request.
        self.timeout = settings.EMBEDDING_SERVICE_TIMEOUT_SECONDS

        # HTTP client is created lazily.
        # This avoids opening network connections before Gunicorn forks.
        self._client = None

        # Protect lazy client creation if multiple API threads call it.
        self._client_lock = Lock()

    def _get_client(self) -> httpx.Client:
        """Create and reuse one HTTP client per API worker."""

        if self._client is None:

            with self._client_lock:

                # Check again after acquiring the lock.
                if self._client is None:

                    self._client = httpx.Client(
                        base_url=self.base_url,
                        timeout=httpx.Timeout(self.timeout),
                        headers={
                            "X-API-Key": self.api_key,
                        },
                    )

        return self._client

    def health_check(self) -> None:
        """
        Verify that the dedicated embedding service is reachable
        and that its BGE-M3 model has loaded successfully.
        """

        try:
            # Request the embedding service health endpoint.
            response = self._get_client().get("/health")

            # Raise an exception for unsuccessful HTTP responses.
            response.raise_for_status()

            health_data = response.json()

            # Confirm that the service and model are both ready.
            if (
                health_data.get("status") != "ok"
                or health_data.get("model_loaded") is not True
            ):
                raise RuntimeError(
                    "Embedding service is running but BGE-M3 "
                    "is not ready."
                )

            logger.info(
                "Embedding service health check successful."
            )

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
        """
        Send an embedding request to the dedicated service.

        The response is validated before being returned to
        the existing DocSpace services.
        """

        # Avoid an unnecessary HTTP request for empty input.
        if not texts:
            return {
                "dense_vectors": [],
                "sparse_vectors": [] if include_sparse else None,
            }

        try:
            # Send the text and requested embedding type.
            response = self._get_client().post(
                "/embeddings",
                json={
                    "texts": texts,
                    "include_sparse": include_sparse,
                },
            )

            # Raise an exception if the embedding service returns an error.
            response.raise_for_status()

            # Convert the JSON response into a Python dictionary.
            result = response.json()

            # Read the returned dense vectors.
            dense_vectors = result.get("dense_vectors")

            # Ensure one dense vector exists for every input text.
            if (
                not isinstance(dense_vectors, list)
                or len(dense_vectors) != len(texts)
            ):
                raise RuntimeError(
                    "Embedding service returned an invalid "
                    "number of dense vectors."
                )

            # Validate dense vector dimensions.
            for vector in dense_vectors:

                if (
                    not isinstance(vector, list)
                    or len(vector) != 1024
                ):
                    raise RuntimeError(
                        "Embedding service returned a dense vector "
                        "with an invalid dimension."
                    )

            # Read sparse vectors when they were requested.
            sparse_vectors = result.get("sparse_vectors")

            if include_sparse:

                # Ensure one sparse vector exists for every input text.
                if (
                    not isinstance(sparse_vectors, list)
                    or len(sparse_vectors) != len(texts)
                ):
                    raise RuntimeError(
                        "Embedding service returned an invalid "
                        "number of sparse vectors."
                    )

                # Validate the sparse vector structure.
                for sparse_vector in sparse_vectors:

                    if (
                        not isinstance(sparse_vector, dict)
                        or not isinstance(
                            sparse_vector.get("indices"),
                            list,
                        )
                        or not isinstance(
                            sparse_vector.get("values"),
                            list,
                        )
                        or len(sparse_vector["indices"])
                        != len(sparse_vector["values"])
                    ):
                        raise RuntimeError(
                            "Embedding service returned an invalid "
                            "sparse vector."
                        )

            return {
                "dense_vectors": dense_vectors,
                "sparse_vectors": sparse_vectors,
            }

        except httpx.HTTPStatusError as exc:
            # Include the remote service's response detail in server logs.
            logger.error(
                "Embedding service returned HTTP %s: %s",
                exc.response.status_code,
                exc.response.text,
            )

            raise RuntimeError(
                "Embedding service rejected the embedding request."
            ) from exc

        except httpx.RequestError as exc:
            # This includes connection errors and request timeouts.
            logger.exception(
                "Could not complete the embedding service request."
            )

            raise RuntimeError(
                "Could not communicate with the embedding service."
            ) from exc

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
        """
        Generate dense and sparse embeddings for document chunks.

        The returned structure remains compatible with the existing
        document and vector-indexing services.
        """

        result = self._generate_embeddings(
            texts,
            include_sparse=True,
        )

        dense_vectors = result["dense_vectors"]
        sparse_vectors = result["sparse_vectors"]

        # Combine the dense and sparse representations for each text.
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
        """
        Ask the dedicated embedding service to rerank passages.

        The API workers do not load the reranker model themselves.
        """

        if not passages:
            return []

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

            return validated_scores

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Reranking service returned HTTP %s: %s",
                exc.response.status_code,
                exc.response.text,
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


    def close(self) -> None:
        """
        Close the HTTP client when an API worker shuts down.

        The actual BGE-M3 model is managed by the separate
        embedding service process.
        """

        if self._client is not None:

            with self._client_lock:

                if self._client is not None:
                    self._client.close()
                    self._client = None


# Create one lightweight HTTP client service instance per API process.
# This does not load BGE-M3.
embedding_service = EmbeddingService()
