import logging
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace

from app.services.embedding_service import embedding_service
from app.services.qdrant_service import qdrant_service


logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Represents one verified document chunk retrieved from PostgreSQL."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    text: str
    score: float


class RetrievalService:
    """
    Retrieve document chunks using hybrid search or complete library scans.

    Qdrant handles semantic and lexical retrieval.
    PostgreSQL remains the authoritative source for document content.

    IMPORTANT:
    The document library is shared. Uploader identity is not an access
    restriction for reading or retrieving document chunks.
    """

    def __init__(self):
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service

    @staticmethod
    def _validate_user(user_id: UUID) -> None:
        """Validate the authenticated user ID without using it as a filter."""

        if not isinstance(user_id, UUID):
            raise ValueError("A valid authenticated user ID is required.")

    @staticmethod
    def _validate_question(question: str) -> str:
        """Validate and normalize a retrieval question."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        return question.strip()

    @staticmethod
    def _validate_scope(
        db: Session,
        document_id: UUID | None,
        workspace_id: UUID | None,
    ) -> None:
        """Verify optional document and workspace filters exist."""

        if document_id is not None:
            document_exists = db.execute(
                select(Document.id).where(
                    Document.id == document_id,
                )
            ).scalar_one_or_none()

            if document_exists is None:
                raise ValueError("Document not found.")

        if workspace_id is not None:
            workspace = db.get(Workspace, workspace_id)

            if workspace is None:
                raise ValueError("Workspace not found.")

    def retrieve(
        self,
        db: Session,
        question: str,
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ) -> list[RetrievalResult]:
        """
        Retrieve the most relevant chunks using BGE-M3 hybrid search.

        This is the normal retrieval path for specific questions.
        It searches the shared library unless a document or workspace
        filter is supplied.
        """

        self._validate_user(user_id)
        question = self._validate_question(question)

        if not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("Retrieval limit must be between 1 and 20.")

        self._validate_scope(
            db=db,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        # Generate dense and sparse query embeddings.
        query_embeddings = (
            self.embedding_service.embed_query_with_sparse(question)
        )

        # Retrieve additional candidates before Qdrant's RRF ranking.
        candidate_limit = min(max(limit * 4, 20), 100)

        # Search the shared Qdrant collection.
        # user_id is retained for compatibility, not access filtering.
        points = self.qdrant_service.search_hybrid(
            dense_query_vector=query_embeddings["dense"],
            sparse_query_vector=query_embeddings["sparse"],
            user_id=user_id,
            document_id=document_id,
            workspace_id=workspace_id,
            limit=limit,
            candidate_limit=candidate_limit,
        )

        if not points:
            return []

        ranked_chunk_ids = []

        for point in points:
            payload = point.payload or {}

            try:
                chunk_id = UUID(str(payload["chunk_id"]))
                payload_document_id = UUID(
                    str(payload["document_id"])
                )
                score = float(point.score)

            except (KeyError, ValueError, TypeError):
                logger.warning(
                    "Ignoring a Qdrant result with invalid metadata."
                )
                continue

            ranked_chunk_ids.append(
                (chunk_id, payload_document_id, score)
            )

        if not ranked_chunk_ids:
            return []

        # Retrieve authoritative content from PostgreSQL.
        chunk_ids = list({
            item[0] for item in ranked_chunk_ids
        })

        statement = (
            select(DocumentChunk, Document)
            .join(
                Document,
                Document.id == DocumentChunk.document_id,
            )
            .where(
                DocumentChunk.id.in_(chunk_ids),
                Document.status == "ready",
            )
        )

        if document_id is not None:
            statement = statement.where(
                Document.id == document_id
            )

        if workspace_id is not None:
            statement = statement.where(
                Document.workspace_id == workspace_id
            )

        # Deliberately no Document.user_id filter:
        # every authorized user can retrieve from the shared library.
        database_rows = db.execute(statement).all()

        verified_chunks = {
            chunk.id: (chunk, document)
            for chunk, document in database_rows
        }

        results = []

        # Preserve Qdrant's ranking order.
        for chunk_id, payload_document_id, score in ranked_chunk_ids:
            database_record = verified_chunks.get(chunk_id)

            if database_record is None:
                continue

            chunk, document = database_record

            # Verify the Qdrant document reference against PostgreSQL.
            if chunk.document_id != payload_document_id:
                continue

            if (
                not isinstance(chunk.content, str)
                or not chunk.content.strip()
            ):
                continue

            results.append(
                RetrievalResult(
                    chunk_id=str(chunk.id),
                    document_id=str(document.id),
                    filename=document.filename,
                    chunk_index=chunk.chunk_index,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    text=chunk.content,
                    score=score,
                )
            )

        return results

    def retrieve_document_chunks(
        self,
        db: Session,
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve every ready chunk within the requested library scope.

        This method is intended for document-wide questions, such as:
        - List all topics covered in this document.
        - Give me a complete chapter-wise overview.
        - Summarize the entire document.
        - What subjects are discussed across these documents?

        Unlike semantic retrieval, this method does not use top-k ranking.
        It reads all matching chunks from PostgreSQL in document order.

        If document_id is None, it scans all ready documents in the shared
        library, optionally restricted to a workspace.

        Uploader identity is intentionally not an access filter.
        """

        self._validate_user(user_id)

        self._validate_scope(
            db=db,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        statement = (
            select(DocumentChunk, Document)
            .join(
                Document,
                Document.id == DocumentChunk.document_id,
            )
            .where(
                Document.status == "ready",
            )
        )

        if document_id is not None:
            statement = statement.where(
                Document.id == document_id
            )

        if workspace_id is not None:
            statement = statement.where(
                Document.workspace_id == workspace_id
            )

        # Stable ordering makes document-wide processing predictable.
        statement = statement.order_by(
            Document.filename.asc(),
            Document.id.asc(),
            DocumentChunk.chunk_index.asc(),
        )

        # No uploader filter: the library is shared.
        database_rows = db.execute(statement).all()

        results = []

        for chunk, document in database_rows:
            if (
                not isinstance(chunk.content, str)
                or not chunk.content.strip()
            ):
                continue

            results.append(
                RetrievalResult(
                    chunk_id=str(chunk.id),
                    document_id=str(document.id),
                    filename=document.filename,
                    chunk_index=chunk.chunk_index,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    text=chunk.content,
                    # This is an ordered document scan, not a relevance score.
                    score=1.0,
                )
            )

        logger.info(
            "Retrieved %s complete document chunks for document_id=%s "
            "workspace_id=%s",
            len(results),
            document_id,
            workspace_id,
        )

        return results


# Reuse one retrieval service instance throughout the application.
retrieval_service = RetrievalService()