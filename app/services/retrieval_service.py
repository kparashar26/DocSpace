import logging
import sys
import time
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
logger.setLevel(logging.INFO)
logger.propagate = False

# Send retrieval performance metrics directly to Docker stdout.
if not logger.handlers:
    retrieval_log_handler = logging.StreamHandler(sys.stdout)
    retrieval_log_handler.setLevel(logging.INFO)
    retrieval_log_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
    )
    logger.addHandler(retrieval_log_handler)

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

    The document library is shared. Uploader identity is not an access
    restriction for reading or retrieving document chunks.
    """

    def __init__(self):
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service

    @staticmethod
    def _log_timing(
        stage: str,
        started_at: float,
        outcome: str = "success",
        **metadata,
    ) -> None:
        """Log performance metadata without logging sensitive content."""

        elapsed_ms = round(
            (time.perf_counter() - started_at) * 1000,
            2,
        )

        logger.info(
            "RAG_METRIC stage=%s duration_ms=%.2f outcome=%s metadata=%s",
            stage,
            elapsed_ms,
            outcome,
            metadata,
        )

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
        Retrieve hybrid-search candidates, verify them in PostgreSQL,
        and rerank them before returning the final top-k passages.

        Each major retrieval stage is timed independently.
        """

        from app.core.config import settings

        total_started = time.perf_counter()

        self._validate_user(user_id)
        question = self._validate_question(question)

        if not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("Retrieval limit must be between 1 and 20.")

        # ---------------------------------------------------------
        # Stage 1: Validate document/workspace scope.
        # ---------------------------------------------------------

        stage_started = time.perf_counter()
        outcome = "success"

        try:
            self._validate_scope(
                db=db,
                document_id=document_id,
                workspace_id=workspace_id,
            )
        except Exception:
            outcome = "failed"
            raise
        finally:
            self._log_timing(
                "scope_validation",
                stage_started,
                outcome,
            )

        # ---------------------------------------------------------
        # Stage 2: Generate BGE-M3 dense and sparse query vectors.
        # ---------------------------------------------------------

        stage_started = time.perf_counter()
        outcome = "success"

        try:
            query_embeddings = (
                self.embedding_service.embed_query_with_sparse(
                    question
                )
            )
        except Exception:
            outcome = "failed"
            raise
        finally:
            self._log_timing(
                "query_embedding",
                stage_started,
                outcome,
            )

        # ---------------------------------------------------------
        # Stage 3: Calculate the candidate pool size.
        # ---------------------------------------------------------

        candidate_limit = min(
            max(
                limit * settings.RERANKING_CANDIDATE_MULTIPLIER,
                20,
            ),
            settings.RERANKING_MAX_CANDIDATES,
        )

        if not settings.RERANKING_ENABLED:
            candidate_limit = limit

        # ---------------------------------------------------------
        # Stage 4: Qdrant hybrid dense + sparse RRF search.
        # ---------------------------------------------------------

        stage_started = time.perf_counter()
        outcome = "success"
        points = []

        try:
            points = self.qdrant_service.search_hybrid(
                dense_query_vector=query_embeddings["dense"],
                sparse_query_vector=query_embeddings["sparse"],
                user_id=user_id,
                document_id=document_id,
                workspace_id=workspace_id,
                limit=candidate_limit,
                candidate_limit=candidate_limit,
            )
        except Exception:
            outcome = "failed"
            raise
        finally:
            self._log_timing(
                "qdrant_hybrid_search",
                stage_started,
                outcome,
                candidate_limit=candidate_limit,
                returned_points=len(points),
            )

        if not points:
            self._log_timing(
                "total_retrieval",
                total_started,
                "success",
                candidate_count=0,
                verified_count=0,
                final_count=0,
            )
            return []

        # ---------------------------------------------------------
        # Stage 5: Validate Qdrant metadata.
        # ---------------------------------------------------------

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
            self._log_timing(
                "total_retrieval",
                total_started,
                "success",
                candidate_count=len(points),
                verified_count=0,
                final_count=0,
            )
            return []

        # ---------------------------------------------------------
        # Stage 6: Verify candidate chunks against PostgreSQL.
        # ---------------------------------------------------------

        stage_started = time.perf_counter()
        outcome = "success"
        results = []

        try:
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

            # Preserve shared-library behavior:
            # do not filter documents by uploader.
            database_rows = db.execute(statement).all()

            verified_chunks = {
                chunk.id: (chunk, document)
                for chunk, document in database_rows
            }

            # Preserve Qdrant order before reranking.
            for chunk_id, payload_document_id, score in ranked_chunk_ids:
                database_record = verified_chunks.get(chunk_id)

                if database_record is None:
                    continue

                chunk, document = database_record

                # Verify document identity against PostgreSQL.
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

        except Exception:
            outcome = "failed"
            raise
        finally:
            self._log_timing(
                "postgresql_chunk_verification",
                stage_started,
                outcome,
                candidate_count=len(ranked_chunk_ids),
                verified_count=len(results),
            )

        if not results:
            self._log_timing(
                "total_retrieval",
                total_started,
                "success",
                candidate_count=len(ranked_chunk_ids),
                verified_count=0,
                final_count=0,
            )
            return []

        # ---------------------------------------------------------
        # Stage 7: Cross-encoder reranking.
        # ---------------------------------------------------------

        if settings.RERANKING_ENABLED:
            stage_started = time.perf_counter()
            outcome = "success"

            try:
                rerank_scores = self.embedding_service.rerank(
                    query=question,
                    passages=[
                        chunk.text for chunk in results
                    ],
                )

                if len(rerank_scores) != len(results):
                    raise RuntimeError(
                        "Reranker score count does not match candidates."
                    )

                # Replace hybrid scores with reranker scores.
                for chunk, rerank_score in zip(
                    results,
                    rerank_scores,
                ):
                    chunk.score = rerank_score

                # Highest relevance score first.
                results.sort(
                    key=lambda chunk: chunk.score,
                    reverse=True,
                )

                logger.info(
                    "Reranked %s candidates and selected top %s.",
                    len(results),
                    limit,
                )

            except Exception:
                outcome = "fallback"

                logger.exception(
                    "Reranking failed. Falling back to hybrid RRF ranking."
                )

                # Restore original Qdrant ranking.
                results_by_id = {
                    chunk.chunk_id: chunk
                    for chunk in results
                }

                results = [
                    results_by_id[str(chunk_id)]
                    for chunk_id, _, _ in ranked_chunk_ids
                    if str(chunk_id) in results_by_id
                ]

            finally:
                self._log_timing(
                    "cross_encoder_reranking",
                    stage_started,
                    outcome,
                    candidate_count=len(results),
                )

        # ---------------------------------------------------------
        # Stage 8: Return final top-k passages.
        # ---------------------------------------------------------

        final_results = results[:limit]

        self._log_timing(
            "total_retrieval",
            total_started,
            "success",
            candidate_count=len(ranked_chunk_ids),
            verified_count=len(results),
            final_count=len(final_results),
            reranking_enabled=settings.RERANKING_ENABLED,
        )

        return final_results

    def retrieve_document_chunks(
        self,
        db: Session,
        user_id: UUID,
        document_id: UUID | None = None,
        workspace_id: UUID | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve every ready chunk within the requested library scope.

        Unlike semantic retrieval, this method reads all matching chunks
        from PostgreSQL in document order.

        Uploader identity is intentionally not an access filter.
        """

        total_started = time.perf_counter()

        self._validate_user(user_id)

        # ---------------------------------------------------------
        # Stage 1: Validate requested scope.
        # ---------------------------------------------------------

        stage_started = time.perf_counter()
        outcome = "success"

        try:
            self._validate_scope(
                db=db,
                document_id=document_id,
                workspace_id=workspace_id,
            )
        except Exception:
            outcome = "failed"
            raise
        finally:
            self._log_timing(
                "document_scope_validation",
                stage_started,
                outcome,
            )

        # ---------------------------------------------------------
        # Stage 2: Read all ready chunks from PostgreSQL.
        # ---------------------------------------------------------

        stage_started = time.perf_counter()
        outcome = "success"
        results = []

        try:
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
                        score=1.0,
                    )
                )

        except Exception:
            outcome = "failed"
            raise
        finally:
            self._log_timing(
                "document_wide_postgresql_scan",
                stage_started,
                outcome,
                returned_chunks=len(results),
            )

        self._log_timing(
            "total_document_retrieval",
            total_started,
            "success",
            returned_chunks=len(results),
        )

        logger.info(
            "Retrieved %s complete document chunks.",
            len(results),
        )

        return results


# Reuse one retrieval service instance throughout the application.
retrieval_service = RetrievalService()