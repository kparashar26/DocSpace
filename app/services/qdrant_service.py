
import logging
from typing import Any
from uuid import UUID

from qdrant_client import models

from app.core.config import settings
from app.core.qdrant import qdrant_client


logger = logging.getLogger(__name__)


class QdrantService:
    """
    Manages dense and sparse vector storage and retrieval.

    PostgreSQL remains the source of truth for document chunks.
    Qdrant stores searchable vector representations and metadata.

    IMPORTANT:
    The document library is shared across users.
    Therefore, uploader user_id must not be used as a search filter.
    """

    def __init__(self):
        self.client = qdrant_client
        self.collection_name = settings.QDRANT_COLLECTION_NAME

        # BGE-M3 dense vectors have 1024 dimensions.
        self.vector_size = 1024

        # Named sparse vector used for lexical retrieval.
        self.sparse_vector_name = "sparse"

    def ensure_collection(self) -> None:
        """
        Ensure the collection supports dense and sparse vectors.

        Existing collections are upgraded without deleting points.
        """

        if not self.client.collection_exists(self.collection_name):
            logger.info(
                "Creating hybrid Qdrant collection: %s",
                self.collection_name,
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
                sparse_vectors_config={
                    self.sparse_vector_name: models.SparseVectorParams()
                },
            )

            logger.info("Hybrid Qdrant collection created.")

        else:
            collection_info = self.client.get_collection(
                self.collection_name
            )

            dense_config = collection_info.config.params.vectors

            if (
                not isinstance(dense_config, models.VectorParams)
                or dense_config.size != self.vector_size
            ):
                raise RuntimeError(
                    "The existing Qdrant dense vector configuration "
                    "does not match the expected 1024-dimensional "
                    "unnamed vector."
                )

            sparse_configs = (
                collection_info.config.params.sparse_vectors or {}
            )

            if self.sparse_vector_name not in sparse_configs:
                logger.info(
                    "Adding sparse vector '%s' to existing collection.",
                    self.sparse_vector_name,
                )

                self.client.create_vector_name(
                    collection_name=self.collection_name,
                    vector_name=self.sparse_vector_name,
                    vector_name_config=models.SparseVectorNameConfig(
                        sparse=models.SparseVectorConfig()
                    ),
                    wait=True,
                )

                logger.info("Sparse vector schema added successfully.")

        self._create_payload_indexes()

    def _create_payload_indexes(self) -> None:
        """
        Create indexes used for document and workspace filtering.

        Keep the user_id index for compatibility with existing payloads.
        It is no longer used as a mandatory access filter.
        """

        indexed_fields = [
            "user_id",
            "document_id",
            "workspace_id",
        ]

        for field_name in indexed_fields:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

        logger.info("Qdrant payload indexes verified.")

    def _build_sparse_vector(
        self,
        sparse_data: dict[str, list],
    ) -> models.SparseVector:
        """Convert BGE-M3 sparse output into a Qdrant SparseVector."""

        indices = sparse_data["indices"]
        values = sparse_data["values"]

        if not indices or len(indices) != len(values):
            raise ValueError("Invalid sparse vector representation.")

        return models.SparseVector(
            indices=indices,
            values=values,
        )

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """
        Insert or update chunks with dense and sparse embeddings.

        Each item contains:
        - chunk_id
        - dense_vector
        - sparse_vector
        - payload
        """

        if not chunks:
            return

        points = []

        for chunk in chunks:
            chunk_id = str(chunk["chunk_id"])

            dense_vector = chunk["dense_vector"]
            sparse_vector = self._build_sparse_vector(
                chunk["sparse_vector"]
            )

            payload = chunk["payload"]

            if len(dense_vector) != self.vector_size:
                raise ValueError(
                    f"Chunk {chunk_id} has {len(dense_vector)} dense "
                    f"dimensions; expected {self.vector_size}."
                )

            points.append(
                models.PointStruct(
                    id=chunk_id,
                    vector={
                        "": dense_vector,
                        self.sparse_vector_name: sparse_vector,
                    },
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        logger.info(
            "Upserted %s dense and sparse document chunks.",
            len(points),
        )

    def delete_document_chunks(self, document_id: UUID) -> None:
        """Delete all Qdrant vectors belonging to a document."""

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(
                                value=str(document_id)
                            ),
                        )
                    ]
                )
            ),
            wait=True,
        )

        logger.info(
            "Deleted Qdrant vectors for document %s.",
            document_id,
        )

    def _build_access_filter(
        self,
        user_id: UUID | None = None,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
    ) -> models.Filter | None:
        """
        Build optional document/workspace filters.

        user_id is intentionally NOT added to this filter.

        All authenticated users search the same shared document library.
        PostgreSQL verifies the retrieved chunk and document records.
        """

        conditions = []

        # Restrict search to one selected document when requested.
        if document_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=str(document_id)
                    ),
                )
            )

        # Restrict search to one workspace when requested.
        if workspace_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="workspace_id",
                    match=models.MatchValue(
                        value=str(workspace_id)
                    ),
                )
            )

        # No filters means search the entire shared library.
        if not conditions:
            return None

        return models.Filter(must=conditions)

    def search_dense(
        self,
        query_vector: list[float],
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        """Perform dense-only semantic retrieval."""

        if len(query_vector) != self.vector_size:
            raise ValueError("Invalid dense query vector dimensions.")

        if limit < 1:
            raise ValueError("Search limit must be at least 1.")

        access_filter = self._build_access_filter(
            user_id=user_id,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=access_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return response.points

    def search_sparse(
        self,
        sparse_vector: dict[str, list],
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        """Perform sparse-only lexical retrieval."""

        if limit < 1:
            raise ValueError("Search limit must be at least 1.")

        query_sparse_vector = self._build_sparse_vector(
            sparse_vector
        )

        access_filter = self._build_access_filter(
            user_id=user_id,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_sparse_vector,
            using=self.sparse_vector_name,
            query_filter=access_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return response.points

    def search_hybrid(
        self,
        dense_query_vector: list[float],
        sparse_query_vector: dict[str, list],
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
        limit: int = 5,
        candidate_limit: int = 20,
    ) -> list[models.ScoredPoint]:
        """
        Perform hybrid retrieval using dense and sparse prefetches.

        Qdrant combines the rankings using Reciprocal Rank Fusion.
        Search is shared across all users.
        """

        if len(dense_query_vector) != self.vector_size:
            raise ValueError("Invalid dense query vector dimensions.")

        if limit < 1 or candidate_limit < limit:
            raise ValueError("Invalid hybrid search limits.")

        sparse_vector = self._build_sparse_vector(
            sparse_query_vector
        )

        access_filter = self._build_access_filter(
            user_id=user_id,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        prefetch_queries = [
            models.Prefetch(
                query=dense_query_vector,
                limit=candidate_limit,
                filter=access_filter,
            ),
            models.Prefetch(
                query=sparse_vector,
                using=self.sparse_vector_name,
                limit=candidate_limit,
                filter=access_filter,
            ),
        ]

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch_queries,
            query=models.FusionQuery(
                fusion=models.Fusion.RRF
            ),
            query_filter=access_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return response.points

    def search(
        self,
        query_vector: list[float],
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        """Preserve the original dense-search method for compatibility."""

        return self.search_dense(
            query_vector=query_vector,
            user_id=user_id,
            document_id=document_id,
            workspace_id=workspace_id,
            limit=limit,
        )


# Create one reusable Qdrant service instance.
qdrant_service = QdrantService()
