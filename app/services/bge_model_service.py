
import logging
import os
import time
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from FlagEmbedding import BGEM3FlagModel
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    rerank_log_handler = logging.StreamHandler()
    rerank_log_handler.setLevel(logging.INFO)
    logger.addHandler(rerank_log_handler)

logger.propagate = False


class EmbeddingService:
    """
    Manage BGE-M3 embeddings and ONNX cross-encoder reranking.

    BGE-M3 continues to use FlagEmbedding/PyTorch.
    The reranker uses ONNX Runtime CPU with the INT8 model.
    Both models run inside the dedicated embedding service.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = (
            "woxpas-ai/bge-reranker-v2-m3-onnx"
        ),
        device: str = "cpu",
        batch_size: int = 1,
        max_length: int = 512,
        reranker_batch_size: int = 128,
        reranker_max_length: int = 512,
    ):
        self.model_name = model_name
        self.reranker_model_name = reranker_model_name
        self.device = device

        # BGE-M3 embedding configuration.
        self.batch_size = batch_size
        self.max_length = max_length

        # ONNX reranking configuration.
        self.reranker_batch_size = reranker_batch_size
        self.reranker_max_length = reranker_max_length

        self._model = None

        # ONNX reranker components.
        self._reranker = None
        self._reranker_tokenizer = None
        self._reranker_model_directory = None

        self.vector_size = 1024

        # Protect model initialization from concurrent requests.
        self._model_load_lock = Lock()
        self._reranker_load_lock = Lock()

        # Serialize CPU inference to control CPU and memory usage.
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
        """Download and load the ONNX INT8 reranker once."""

        if self._reranker is not None:
            return

        with self._reranker_load_lock:
            if self._reranker is not None:
                return

            try:
                logger.info(
                    "Preparing ONNX reranker: %s",
                    self.reranker_model_name,
                )

                model_directory = snapshot_download(
                    repo_id=self.reranker_model_name,
                    allow_patterns=[
                        "onnx/model_quantized.onnx",
                        "*.json",
                        "*.txt",
                        "sentencepiece.bpe.model",
                    ],
                )

                model_directory = Path(model_directory)

                onnx_model_path = (
                    model_directory
                    / "onnx"
                    / "model_quantized.onnx"
                )

                if not onnx_model_path.is_file():
                    raise FileNotFoundError(
                        "ONNX INT8 model was not found at "
                        f"{onnx_model_path}"
                    )

                logger.info(
                    "Loading reranker tokenizer from: %s",
                    model_directory,
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_directory),
                    use_fast=True,
                    trust_remote_code=False,
                )

                if tokenizer.pad_token_id is None:
                    raise RuntimeError(
                        "ONNX reranker tokenizer has no pad token."
                    )

                # ONNX Runtime CPU execution configuration.
                session_options = ort.SessionOptions()

                session_options.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )

                session_options.execution_mode = (
                    ort.ExecutionMode.ORT_SEQUENTIAL
                )

                # Default to six intra-op threads on this CPU.
                # Override with RERANKER_ONNX_INTRA_OP_THREADS.
                intra_op_threads = int(
                    os.getenv(
                        "RERANKER_ONNX_INTRA_OP_THREADS",
                        "6",
                    )
                )

                if intra_op_threads < 0:
                    raise ValueError(
                        "RERANKER_ONNX_INTRA_OP_THREADS "
                        "must be zero or greater."
                    )

                if intra_op_threads > 0:
                    session_options.intra_op_num_threads = (
                        intra_op_threads
                    )

                session_options.inter_op_num_threads = 1

                logger.info(
                    "Creating ONNX Runtime CPU session: "
                    "intra_op_threads=%d inter_op_threads=1",
                    intra_op_threads,
                )

                session = ort.InferenceSession(
                    str(onnx_model_path),
                    sess_options=session_options,
                    providers=["CPUExecutionProvider"],
                )

                providers = session.get_providers()

                if "CPUExecutionProvider" not in providers:
                    raise RuntimeError(
                        "ONNX Runtime CPUExecutionProvider "
                        "is not available."
                    )

                input_names = {
                    model_input.name
                    for model_input in session.get_inputs()
                }

                if not {"input_ids", "attention_mask"}.issubset(
                    input_names
                ):
                    raise RuntimeError(
                        "Unexpected ONNX model inputs: "
                        f"{sorted(input_names)}"
                    )

                if not session.get_outputs():
                    raise RuntimeError(
                        "ONNX reranker has no output tensors."
                    )

                # Assign only after every component loads successfully.
                self._reranker_tokenizer = tokenizer
                self._reranker_model_directory = str(
                    model_directory
                )
                self._reranker = session

                logger.info(
                    "ONNX INT8 reranker loaded successfully. "
                    "model=%s providers=%s inputs=%s max_length=%d "
                    "batch_size=%d",
                    onnx_model_path,
                    providers,
                    sorted(input_names),
                    self.reranker_max_length,
                    self.reranker_batch_size,
                )

            except Exception:
                self._reranker = None
                self._reranker_tokenizer = None
                self._reranker_model_directory = None

                logger.exception(
                    "Failed to load the ONNX INT8 reranker."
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
        """Check whether the ONNX reranker is loaded."""

        return (
            self._reranker is not None
            and self._reranker_tokenizer is not None
        )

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

    def _run_onnx_batch(
        self,
        queries: list[str],
        passages: list[str],
    ) -> list[float]:
        """Tokenize query-passage pairs and run ONNX inference."""

        if len(queries) != len(passages):
            raise ValueError(
                "Query and passage batch sizes do not match."
            )

        if not queries:
            return []

        encoded = self._reranker_tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=self.reranker_max_length,
            return_tensors="np",
        )

        model_input_names = {
            model_input.name
            for model_input in self._reranker.get_inputs()
        }

        feed = {
            name: np.asarray(value)
            for name, value in encoded.items()
            if name in model_input_names
        }

        missing_inputs = model_input_names - set(feed)

        if missing_inputs:
            raise RuntimeError(
                "Tokenizer did not provide required ONNX inputs: "
                f"{sorted(missing_inputs)}"
            )

        outputs = self._reranker.run(
            None,
            feed,
        )

        if not outputs:
            raise RuntimeError(
                "ONNX reranker returned no outputs."
            )

        scores = np.asarray(
            outputs[0],
            dtype=np.float32,
        ).reshape(-1)

        if len(scores) != len(passages):
            raise RuntimeError(
                "ONNX reranker returned an unexpected number "
                "of scores."
            )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "ONNX reranker returned invalid relevance scores."
            )

        return scores.tolist()

    def rerank(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        """
        Score each passage against the user's question.

        Higher raw logits indicate greater relevance.
        Scores follow the original passage order.
        """

        total_started = time.perf_counter()
        lock_wait_ms = 0.0
        inference_ms = 0.0
        outcome = "success"

        try:
            if not isinstance(query, str) or not query.strip():
                raise ValueError(
                    "Reranking query cannot be empty."
                )

            if not passages:
                return []

            self._validate_texts(passages)
            self._load_reranker()

            clean_query = query.strip()

            queries = [
                clean_query
                for _ in passages
            ]

            lock_started = time.perf_counter()

            with self._inference_lock:
                lock_wait_ms = (
                    time.perf_counter() - lock_started
                ) * 1000

                inference_started = time.perf_counter()

                try:
                    scores = []

                    for start in range(
                        0,
                        len(passages),
                        self.reranker_batch_size,
                    ):
                        end = (
                            start + self.reranker_batch_size
                        )

                        batch_scores = self._run_onnx_batch(
                            queries[start:end],
                            passages[start:end],
                        )

                        scores.extend(batch_scores)

                finally:
                    inference_ms = (
                        time.perf_counter() - inference_started
                    ) * 1000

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
            outcome = "error"

            logger.exception(
                "ONNX cross-encoder reranking failed."
            )
            raise

        finally:
            total_ms = (
                time.perf_counter() - total_started
            ) * 1000

            logger.info(
                "RERANK_PERF engine=onnx_int8 outcome=%s "
                "passages=%d lock_wait_ms=%.2f "
                "inference_ms=%.2f total_ms=%.2f",
                outcome,
                len(passages) if isinstance(passages, list) else 0,
                lock_wait_ms,
                inference_ms,
                total_ms,
            )


# One shared embedding and reranking service instance.
bge_model_service = EmbeddingService()
