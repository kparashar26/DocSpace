
import logging
from uuid import UUID

from app.worker.celery_app import celery_app
from app.services.document_service import process_document_by_id


logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    name="app.worker.tasks.process_document",
    autoretry_for=(Exception,),
    dont_autoretry_for=(ValueError,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
)
def process_document_task(
    self,
    document_id: str,
) -> dict:
    """
    Process one document asynchronously.

    The message contains only a document UUID.
    The worker retrieves the original file from Supabase.
    """

    logger.info(
        "Starting document-processing task for %s. Attempt %s.",
        document_id,
        self.request.retries + 1,
    )

    try:
        parsed_document_id = UUID(document_id)

        document = process_document_by_id(
            parsed_document_id
        )

        logger.info(
            "Document-processing task completed for %s. Status: %s.",
            document_id,
            document.status,
        )

        return {
            "document_id": str(document.id),
            "status": document.status,
        }

    except ValueError:
        # Invalid IDs and permanent document validation failures
        # should not be retried.
        logger.exception(
            "Permanent document-processing error for %s.",
            document_id,
        )
        raise

    except Exception:
        logger.exception(
            "Document-processing task failed for %s.",
            document_id,
        )
        raise
