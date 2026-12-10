
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace

from app.services.embedding_service import embedding_service
from app.services.qdrant_service import qdrant_service


@dataclass
class RetrievalResult:
    """Represents one relevant chunk retrieved from PostgreSQL."""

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
    Retrieves relevant document chunks using BGE-M3 hybrid search.

    Qdrant handles vector retrieval and ranking.
    PostgreSQL verifies chunk/document relationships and supplies
    authoritative text.

    The document library is shared:
    uploader identity is not an access filter for retrieval.
    """

    def __init__(self):
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service

    def retrieve(
        self,
        db: Session,
        question: str,
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ) -> list[RetrievalResult]:

        # Keep the authenticated user ID for request validation and
        # compatibility with the existing chat service interface.
        if not isinstance(user_id, UUID):
            raise ValueError(
                "A valid authenticated user ID is required."
            )

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()

        if not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError(
                "Retrieval limit must be between 1 and 20."
            )

        # A selected document can belong to any uploader.
        # Verify only that the document exists in the shared library.
        if document_id is not None:
            selected_document = db.execute(
                select(Document.id).where(
                    Document.id == document_id,
                )
            ).scalar_one_or_none()

            if selected_document is None:
                raise ValueError("Document not found.")

        # Workspaces are global classifications, not ownership boundaries.
        if workspace_id is not None:
            selected_workspace = db.get(
                Workspace,
                workspace_id,
            )

            if selected_workspace is None:
                raise ValueError("Workspace not found.")

        # Generate dense and sparse embeddings for the question.
        query_embeddings = (
            self.embedding_service.embed_query_with_sparse(
                question
            )
        )

        # Retrieve extra candidates before final RRF ranking.
        candidate_limit = min(
            max(limit * 4, 20),
            100,
        )

        # Search the shared Qdrant collection.
        # user_id is retained in the call for compatibility, but
        # QdrantService no longer filters by uploader identity.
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

        # Collect chunk IDs and their claimed document IDs from Qdrant.
        # Do not reject points based on payload["user_id"]:
        # the library is shared across uploaders.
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
                # Ignore malformed or incomplete Qdrant payloads.
                continue

            ranked_chunk_ids.append(
                (
                    chunk_id,
                    payload_document_id,
                    score,
                )
            )

        if not ranked_chunk_ids:
            return []

        # Fetch the authoritative chunk and document records.
        # IMPORTANT: no Document.user_id filter is applied here.
        chunk_ids = list({
            item[0]
            for item in ranked_chunk_ids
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

        # Apply the optional document filter in PostgreSQL as well.
        if document_id is not None:
            statement = statement.where(
                Document.id == document_id
            )

        # Apply the optional workspace filter in PostgreSQL as well.
        if workspace_id is not None:
            statement = statement.where(
                Document.workspace_id == workspace_id
            )

        database_rows = db.execute(statement).all()

        # Index verified records by their PostgreSQL chunk IDs.
        verified_chunks = {
            chunk.id: (chunk, document)
            for chunk, document in database_rows
        }

        results = []

        # Preserve Qdrant's RRF ranking.
        for chunk_id, payload_document_id, score in ranked_chunk_ids:
            database_record = verified_chunks.get(chunk_id)

            if database_record is None:
                continue

            chunk, document = database_record

            # Verify that Qdrant's document ID matches PostgreSQL.
            if chunk.document_id != payload_document_id:
                continue

            # Use PostgreSQL's actual chunk content.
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


# Create one reusable retrieval service instance.
retrieval_service = RetrievalService()
