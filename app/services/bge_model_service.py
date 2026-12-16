
import logging
from threading import Lock

import numpy as np
from FlagEmbedding import BGEM3FlagModel, FlagReranker


logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Manage BGE-M3 embeddings and cross-encoder reranking.

    Both models run inside the dedicated embedding service process.
    The reranker loads lazily, only when a reranking request arrives.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 1,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.reranker_model_name = reranker_model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        self._model = None
        self._reranker = None

        self.vector_size = 1024

        # Protect model initialization from concurrent requests.
        self._model_load_lock = Lock()
        self._reranker_load_lock = Lock()

        # Serialize CPU inference to control memory and CPU usage.
        self._inference_lock = Lock()

    def _load_model(self) -> None:
        """Load the BGE-M3 embedding model once."""

        if self._model is not None:
            return

        with self._model_load_lock:
            if self._model is not None:
                return

            try:
                logger.info(
                    "Loading embedding model: %s",
                    self.model_name,
                )

                self._model = BGEM3FlagModel(
                    self.model_name,
                    use_fp16=False,
                    devices=[self.device],
                )

                logger.info("BGE-M3 model loaded successfully.")

            except Exception:
                logger.exception(
                    "Failed to load the BGE-M3 model."
                )
                raise

    def _load_reranker(self) -> None:
        """Load the cross-encoder reranker only when needed."""

        if self._reranker is not None:
            return

        with self._reranker_load_lock:
            if self._reranker is not None:
                return

            try:
                logger.info(
                    "Loading reranker model: %s",
                    self.reranker_model_name,
                )

                self._reranker = FlagReranker(
                    self.reranker_model_name,
                    query_max_length=256,
                    passage_max_length=512,
                    use_fp16=False,
                    devices=[self.device],
                )

                logger.info(
                    "Cross-encoder reranker loaded successfully."
                )

            except Exception:
                logger.exception(
                    "Failed to load the cross-encoder reranker."
                )
                raise

    def load_model(self) -> None:
        """Load the embedding model during service startup."""

        self._load_model()

    @property
    def is_loaded(self) -> bool:
        """Check whether the embedding model is loaded."""

        return self._model is not None

    @property
    def is_reranker_loaded(self) -> bool:
        """Check whether the reranker has been loaded."""

        return self._reranker is not None

    def _validate_texts(self, texts: list[str]) -> None:
        """Validate embedding inputs."""

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Every input must be a non-empty string."
            )

    def _encode(
        self,
        texts: list[str],
        include_sparse: bool = False,
    ) -> tuple[list[list[float]], list[dict] | None]:
        """Generate dense and optional sparse BGE-M3 vectors."""

        if not texts:
            return [], [] if include_sparse else None

        self._validate_texts(texts)
        self._load_model()

        try:
            with self._inference_lock:
                result = self._model.encode(
                    texts,
                    batch_size=self.batch_size,
                    max_length=self.max_length,
                    return_dense=True,
                    return_sparse=include_sparse,
                    return_colbert_vecs=False,
                )

            dense_vectors = np.asarray(
                result["dense_vecs"],
                dtype=np.float32,
            )

            if (
                dense_vectors.ndim != 2
                or dense_vectors.shape[1] != self.vector_size
            ):
                raise ValueError(
                    f"Expected dense embeddings with "
                    f"{self.vector_size} dimensions; "
                    f"received {dense_vectors.shape}."
                )

            if not np.isfinite(dense_vectors).all():
                raise ValueError(
                    "Dense embeddings contain invalid values."
                )

            dense_output = dense_vectors.tolist()

            if not include_sparse:
                return dense_output, None

            lexical_weights = result["lexical_weights"]

            if len(lexical_weights) != len(texts):
                raise ValueError(
                    "Sparse embedding count does not match input count."
                )

            sparse_output = []

            for weights in lexical_weights:
                sorted_weights = sorted(
                    (
                        (int(token_id), float(weight))
                        for token_id, weight in weights.items()
                        if float(weight) != 0.0
                    ),
                    key=lambda item: item[0],
                )

                indices = [
                    item[0] for item in sorted_weights
                ]

                values = [
                    item[1] for item in sorted_weights
                ]

                if not indices:
                    raise ValueError(
                        "BGE-M3 generated an empty sparse embedding."
                    )

                if not np.isfinite(values).all():
                    raise ValueError(
                        "Sparse embeddings contain invalid values."
                    )

                sparse_output.append(
                    {
                        "indices": indices,
                        "values": values,
                    }
                )

            return dense_output, sparse_output

        except Exception:
            logger.exception(
                "Failed to generate BGE-M3 embeddings."
            )
            raise

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate dense embeddings for document chunks."""

        dense_vectors, _ = self._encode(
            texts,
            include_sparse=False,
        )

        return dense_vectors

    def embed_query(self, text: str) -> list[float]:
        """Generate a dense embedding for a search question."""

        embeddings = self.embed_documents([text])
        return embeddings[0]

    def embed_documents_with_sparse(
        self,
        texts: list[str],
    ) -> list[dict]:
        """Generate dense and sparse document embeddings."""

        dense_vectors, sparse_vectors = self._encode(
            texts,
            include_sparse=True,
        )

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
        """Generate dense and sparse vectors for a query."""

        embeddings = self.embed_documents_with_sparse([text])
        return embeddings[0]

    def rerank(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        """
        Score each passage against the user's question.

        Higher scores indicate greater relevance.
        The returned scores follow the original passage order.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Reranking query cannot be empty.")

        if not passages:
            return []

        self._validate_texts(passages)

        self._load_reranker()

        pairs = [
            [query.strip(), passage]
            for passage in passages
        ]

        try:
            with self._inference_lock:
                scores = self._reranker.compute_score(
                    pairs,
                    normalize=False,
                )

            scores = np.asarray(
                scores,
                dtype=np.float32,
            ).reshape(-1)

            if len(scores) != len(passages):
                raise RuntimeError(
                    "Reranker returned an unexpected number of scores."
                )

            if not np.isfinite(scores).all():
                raise RuntimeError(
                    "Reranker returned invalid relevance scores."
                )

            return scores.tolist()

        except Exception:
            logger.exception(
                "Cross-encoder reranking failed."
            )
            raise


# One shared embedding and reranking service instance.
bge_model_service = EmbeddingService()
