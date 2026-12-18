
import logging
from pathlib import Path
from uuid import UUID

import pymupdf
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.models.user import User

from app.services.document_processing_service import (
    ExtractedSegment,
    extract_document,
    chunk_extracted_segments,
)

from app.services.pii_service import get_pii_service
from app.services.storage_service import (
    save_document_file,
    delete_document_file,
    download_document_file,
)
from app.services.embedding_service import embedding_service
from app.services.qdrant_service import qdrant_service


logger = logging.getLogger(__name__)


def create_uploaded_document(
    db: Session,
    current_user: User,
    file_bytes: bytes,
    filename: str,
    mime_type: str,
    workspace_id: UUID | None = None,
) -> Document:
    """
    Store the original file and create a pending PostgreSQL record.

    Document processing is intentionally not performed here.
    Celery will process the document asynchronously.
    """

    if workspace_id is not None:
        workspace = db.get(Workspace, workspace_id)

        if workspace is None:
            raise ValueError("Selected workspace does not exist.")

    extension = Path(filename).suffix.lower()

    storage_key = save_document_file(
        file_bytes=file_bytes,
        extension=extension,
        mime_type=mime_type,
    )

    document = Document(
        user_id=current_user.id,
        workspace_id=workspace_id,
        filename=filename,
        source_type="upload",
        source_file_id=None,
        storage_key=storage_key,
        mime_type=mime_type,
        file_size_bytes=len(file_bytes),
        status="pending",
    )

    try:
        db.add(document)
        db.commit()
        db.refresh(document)

        return document

    except Exception:
        db.rollback()

        try:
            delete_document_file(storage_key)
        except Exception:
            logger.warning(
                "Could not clean up uploaded file from storage.",
                exc_info=False,
            )

        raise


def process_document_by_id(document_id: UUID) -> Document:
    """
    Open a worker-owned database session and process one document.

    The task receives only a document UUID, never the file bytes.
    """

    with SessionLocal() as db:
        document = db.get(Document, document_id)

        if document is None:
            raise ValueError(
                f"Document {document_id} does not exist."
            )

        # Avoid processing a document that is already complete.
        if document.status == "ready":
            logger.info(
                "Document %s is already ready.",
                document_id,
            )
            return document

        if not document.storage_key:
            raise ValueError(
                "Document does not have an original storage file."
            )

        # Download the original file from private Supabase Storage.
        file_bytes = download_document_file(
            document.storage_key
        )

        # Mark processing before beginning extraction and indexing.
        document.status = "processing"
        db.commit()

        return _process_document_content(
            db=db,
            document=document,
            file_bytes=file_bytes,
        )


def _process_document_content(
    db: Session,
    document: Document,
    file_bytes: bytes,
) -> Document:
    """
    Extract, chunk, embed and index an existing document.

    PostgreSQL stores the extracted chunks.
    Supabase Storage retains the original document.
    Qdrant stores the dense and sparse vectors.
    """

    extension = Path(document.filename).suffix.lower()
    qdrant_upsert_attempted = False

    try:
        # Ensure that retrying a task cannot leave duplicate chunks.
        qdrant_service.ensure_collection()

        qdrant_service.delete_document_chunks(document.id)

        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document.id
            )
        )
        db.commit()

        # Extract document text and page information.
        segments = extract_document(
            file_bytes,
            document.filename,
        )

        if not segments:
            raise ValueError(
                "No readable text was found in the document."
            )
        # ---------------------------------------------------------
# PII PROTECTION
# Sanitize extracted text before chunking or persistence.
# Preserve the original page information.
# ---------------------------------------------------------

        pii_service = get_pii_service()

        sanitized_segments = [
            ExtractedSegment(
                content=pii_service.sanitize_text(segment.content),
                page_start=segment.page_start,
                page_end=segment.page_end,
            )
            for segment in segments
]

# Use sanitized text for all subsequent processing.
        segments = sanitized_segments

# Chunk only sanitized content.
        chunks = chunk_extracted_segments(segments)

       

        if not chunks:
            raise ValueError(
                "Document processing did not produce any text chunks."
            )

        # Determine the PDF page count where applicable.
        page_count = None

        if extension == ".pdf":
            with pymupdf.open(
                stream=file_bytes,
                filetype="pdf",
            ) as pdf:
                page_count = pdf.page_count

        # Save extracted chunks in PostgreSQL.
        database_chunks = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk.chunk_index,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                content=chunk.content,
            )
            for chunk in chunks
        ]

        db.add_all(database_chunks)
        document.page_count = page_count
        db.commit()

        # Refresh records to obtain database-generated UUIDs.
        db.refresh(document)

        for database_chunk in database_chunks:
            db.refresh(database_chunk)

        logger.info(
            "Saved %s chunks for document %s.",
            len(database_chunks),
            document.id,
        )

        # Generate dense and sparse BGE-M3 embeddings.
        chunk_texts = [
            database_chunk.content
            for database_chunk in database_chunks
        ]

        embeddings = embedding_service.embed_documents_with_sparse(
            chunk_texts
        )

        if len(embeddings) != len(database_chunks):
            raise RuntimeError(
                "Embedding count does not match document chunk count."
            )

        # Prepare hybrid vector records for Qdrant.
        qdrant_chunks = []

        for database_chunk, embedding in zip(
            database_chunks,
            embeddings,
        ):
            payload = {
                "user_id": str(document.user_id),
                "document_id": str(document.id),
                "chunk_id": str(database_chunk.id),
                "filename": document.filename,
                "chunk_index": database_chunk.chunk_index,
                "page_start": database_chunk.page_start,
                "page_end": database_chunk.page_end,
                "text": database_chunk.content,
            }

            if document.workspace_id is not None:
                payload["workspace_id"] = str(
                    document.workspace_id
                )

            qdrant_chunks.append(
                {
                    "chunk_id": database_chunk.id,
                    "dense_vector": embedding["dense"],
                    "sparse_vector": embedding["sparse"],
                    "payload": payload,
                }
            )

        # Mark the attempt before sending points to Qdrant.
        qdrant_upsert_attempted = True

        qdrant_service.upsert_chunks(qdrant_chunks)

        logger.info(
            "Indexed %s dense and sparse chunks for document %s.",
            len(qdrant_chunks),
            document.id,
        )

        # A document is ready only after successful indexing.
        document.status = "ready"
        db.commit()
        db.refresh(document)

        logger.info(
            "Document %s is ready.",
            document.id,
        )

        return document

    except Exception as exc:
        db.rollback()

        # Remove partial Qdrant vectors after a failed indexing attempt.
        if qdrant_upsert_attempted:
            try:
                qdrant_service.delete_document_chunks(
                    document.id
                )
            except Exception:
                logger.exception(
                    "Could not clean up Qdrant points for %s.",
                    document.id,
                )

        # Preserve the original document and storage file for retry.
        try:
            failed_document = db.get(
                Document,
                document.id,
            )

            if failed_document is not None:
                failed_document.status = "failed"
                db.commit()

        except Exception:
            db.rollback()
            logger.exception(
                "Could not mark document %s as failed.",
                document.id,
            )

        if isinstance(exc, ValueError):
            raise

        logger.exception(
            "Document processing failed for %s.",
            document.id,
        )

        raise RuntimeError(
            "Document processing or vector indexing failed."
        ) from exc
