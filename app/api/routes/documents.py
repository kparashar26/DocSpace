
from io import BytesIO
from pathlib import Path
from typing import Annotated
from urllib.parse import quote
from uuid import UUID
import zipfile
import logging

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require_permission
from app.db.session import get_db
from app.models.document import Document
from app.models.user import User
from app.services.document_service import create_uploaded_document
from app.worker.tasks import process_document_task
from app.services.storage_service import (
    StorageError,
    delete_document_file,
    download_document_file,
)
from app.services.qdrant_service import qdrant_service
from opentelemetry.propagate import inject

logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

# Maximum upload size: 25 MB.
MAX_FILE_SIZE = 25 * 1024 * 1024

# Supported document extensions and their MIME types.
ALLOWED_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    ),
    ".txt": "text/plain",
}


def validate_file_content(
    file_bytes: bytes,
    extension: str,
) -> None:
    """Check that the uploaded file content matches its extension."""

    if extension == ".pdf":
        if b"%PDF-" not in file_bytes[:1024]:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid PDF.",
            )

    elif extension == ".docx":
        try:
            with zipfile.ZipFile(BytesIO(file_bytes)) as archive:
                names = set(archive.namelist())

                if (
                    "[Content_Types].xml" not in names
                    or "word/document.xml" not in names
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="The uploaded file is not a valid DOCX.",
                    )

        except zipfile.BadZipFile as exc:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid DOCX.",
            ) from exc

    elif extension == ".txt":
        try:
            file_bytes.decode("utf-8-sig")

        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="TXT files must use UTF-8 encoding.",
            ) from exc


def serialize_document(document: Document) -> dict:
    """
    Convert a document database record into the frontend API format.

    The response structure remains compatible with the existing frontend.
    """

    return {
        "id": str(document.id),
        "filename": document.filename,
        "workspace_id": (
            str(document.workspace_id)
            if document.workspace_id
            else None
        ),
        "source_type": document.source_type,
        "mime_type": document.mime_type,
        "file_size_bytes": document.file_size_bytes,
        "page_count": document.page_count,
        "status": document.status,
        "created_at": document.created_at,
    }


def get_document(
    db: Session,
    document_id: UUID,
) -> Document:
    """
    Retrieve any document in the shared library.

    Document visibility is global for authenticated users.
    Workspace assignment and uploader identity do not restrict reading.
    """

    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
        )
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document


def get_owned_document(
    db: Session,
    document_id: UUID,
    user_id: UUID,
) -> Document:
    """
    Retrieve a document only when it belongs to the authenticated user.

    This helper is deliberately reserved for deletion.
    """

    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or you cannot delete this document.",
        )

    return document


# ---------------------------------------------------------------------
# 1. Upload a document
# ---------------------------------------------------------------------


@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    file: UploadFile = File(...),
    workspace_id: UUID | None = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("documents.upload")
    ),
):
    """Upload a document and queue its processing."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    # Remove directory components to prevent path traversal.
    filename = (
        file.filename.replace("\\", "/")
        .split("/")[-1]
        .strip()
    )

    if not filename or filename in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    if len(filename) > 255:
        raise HTTPException(
            status_code=400,
            detail="Filename cannot exceed 255 characters.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only PDF, DOCX and TXT files are supported.",
        )

    # Read one byte beyond the limit to detect oversized files.
    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 25 MB.",
        )

    validate_file_content(file_bytes, extension)

    # The broker must be configured before accepting background jobs.
    from app.core.config import settings

    if not settings.CELERY_BROKER_URL:
        raise HTTPException(
            status_code=503,
            detail="Document processing queue is not configured.",
        )
    try:
        # Save the original file and create a pending database record.
        document = create_uploaded_document(
            db=db,
            current_user=current_user,
            file_bytes=file_bytes,
            filename=filename,
            mime_type=ALLOWED_MIME_TYPES[extension],
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    # Inject the active API request's trace context into
    # the Celery message for distributed tracing.
    trace_headers = {}
    inject(trace_headers)

    try:
        # Publish the document-processing task to Celery.
        process_document_task.apply_async(
            args=[str(document.id)],
            headers=trace_headers,
        )
    except Exception as exc:
        # Keep the uploaded document record for diagnosis.
        db.rollback()

        failed_document = db.get(
            Document,
            document.id,
        )

        if failed_document is not None:
            failed_document.status = "failed"
            db.commit()
            db.refresh(failed_document)

        logger.exception(
            "Failed to queue document-processing task for document %s.",
            document.id,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Document was uploaded, but its processing job "
                "could not be queued. Please contact an administrator."
            ),
        ) from exc


    return {
        "message": "Document uploaded. Processing has been queued.",
        "document": serialize_document(document),
    }


    # Remove directory components to prevent path traversal.
    filename = (
        file.filename.replace("\\", "/")
        .split("/")[-1]
        .strip()
    )

    if not filename or filename in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    if len(filename) > 255:
        raise HTTPException(
            status_code=400,
            detail="Filename cannot exceed 255 characters.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only PDF, DOCX and TXT files are supported.",
        )

    # Read one byte beyond the limit to detect oversized files.
    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 25 MB.",
        )

    validate_file_content(file_bytes, extension)

    try:
        # The uploader remains the document owner in PostgreSQL.
        document = process_uploaded_document(
            db=db,
            current_user=current_user,
            file_bytes=file_bytes,
            filename=filename,
            mime_type=ALLOWED_MIME_TYPES[extension],
            workspace_id=workspace_id,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return {
        "message": "Document uploaded and processed successfully.",
        "document": serialize_document(document),
    }


# ---------------------------------------------------------------------
# 2. List the shared document library
# ---------------------------------------------------------------------

@router.get(
    "",
    status_code=status.HTTP_200_OK,
)
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("documents.view")
    ),
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 100,
    search: str | None = Query(
        default=None,
        max_length=255,
    ),
    document_status: str | None = Query(
        default=None,
        alias="status",
        pattern="^(pending|processing|ready|failed)$",
    ),
    workspace_id: UUID | None = None,
):
    """
    List documents in the globally shared library.

    All authenticated users with documents.view can see documents
    regardless of who uploaded them or which workspace they belong to.

    Workspace is a classification/filter, not an access boundary.
    """

    # IMPORTANT:
    # Do not filter by Document.user_id here.
    statement = select(Document)

    if search and search.strip():
        statement = statement.where(
            Document.filename.ilike(f"%{search.strip()}%")
        )

    if document_status:
        statement = statement.where(
            Document.status == document_status
        )

    if workspace_id is not None:
        statement = statement.where(
            Document.workspace_id == workspace_id
        )

    statement = (
        statement
        .order_by(
            Document.created_at.desc(),
            Document.id.desc(),
        )
        .offset((page - 1) * page_size)
        .limit(page_size)
    )

    documents = db.scalars(statement).all()

    return [
        serialize_document(document)
        for document in documents
    ]


# ---------------------------------------------------------------------
# 3. Get details of any shared document
# ---------------------------------------------------------------------

@router.get(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
)
def get_document_details(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("documents.view")
    ),
):
    """Get details of any document in the shared library."""

    document = get_document(
        db=db,
        document_id=document_id,
    )

    return serialize_document(document)


# ---------------------------------------------------------------------
# 4. Download any shared document
# ---------------------------------------------------------------------

@router.get(
    "/{document_id}/download",
)
def download_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("documents.view")
    ),
):
    """
    Download any document in the shared library.

    Reading and downloading are global library permissions.
    """

    document = get_document(
        db=db,
        document_id=document_id,
    )

    if not document.storage_key:
        raise HTTPException(
            status_code=404,
            detail="Original document file is unavailable.",
        )

    try:
        file_bytes = download_document_file(
            document.storage_key
        )

    except (StorageError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve the original document.",
        ) from exc

    safe_filename = quote(
        document.filename,
        safe="",
    )

    return StreamingResponse(
        iter([file_bytes]),
        media_type=document.mime_type,
        headers={
            "Content-Disposition": (
                f"attachment; filename*=UTF-8''{safe_filename}"
            ),
            "Content-Length": str(len(file_bytes)),
            "X-Content-Type-Options": "nosniff",
        },
    )


# ---------------------------------------------------------------------
# 5. Delete a document
# ---------------------------------------------------------------------

@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("documents.upload")
    ),
):
    """
    Delete only a document uploaded by the authenticated user.

    Shared visibility does not grant shared deletion rights.

    Cleanup order:
    1. Remove Qdrant vectors.
    2. Remove the original Supabase Storage file.
    3. Delete the PostgreSQL document record.
    """

    # IMPORTANT:
    # Deletion still checks ownership.
    document = get_owned_document(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    # Step 1: Remove searchable vectors from Qdrant.
    try:
        qdrant_service.delete_document_chunks(
            document.id
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to clean up document search data. "
                "Document record was retained."
            ),
        ) from exc

    # Step 2: Remove the original file from Supabase Storage.
    if document.storage_key:
        try:
            delete_document_file(
                document.storage_key
            )

        except (StorageError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    "Unable to remove the original document file. "
                    "Document record was retained."
                ),
            ) from exc

    # Step 3: Delete the authoritative PostgreSQL record.
    try:
        db.delete(document)
        db.commit()

    except Exception as exc:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=(
                "External cleanup completed, but the database "
                "record could not be deleted."
            ),
        ) from exc

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )
