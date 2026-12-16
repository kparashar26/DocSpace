
import logging
import time
from uuid import UUID

from opentelemetry.trace import Status, StatusCode

from app.worker.celery_app import celery_app
from app.services.document_service import process_document_by_id
from app.worker.observability import (
    record_task_result,
    start_document_task_span,
)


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

    The task message still contains only the document UUID.
    Trace context is carried separately in Celery message headers.
    """

    started_at = time.perf_counter()
    succeeded = False

    # Extract the trace context injected by the API.
    headers = self.request.headers or {}

    logger.info(
        "Starting document-processing task. Attempt %s.",
        self.request.retries + 1,
    )

    try:
        with start_document_task_span(headers) as span:
            try:
                parsed_document_id = UUID(document_id)

                document = process_document_by_id(
                    parsed_document_id
                )

                succeeded = True

                logger.info(
                    "Document-processing task completed. Status: %s.",
                    document.status,
                )

                return {
                    "document_id": str(document.id),
                    "status": document.status,
                }

            except ValueError as exc:
                span.record_exception(exc)
                span.set_status(
                    Status(StatusCode.ERROR, "Permanent task error")
                )

                logger.exception(
                    "Permanent document-processing error."
                )
                raise

            except Exception as exc:
                span.record_exception(exc)
                span.set_status(
                    Status(StatusCode.ERROR, "Document processing failed")
                )

                logger.exception(
                    "Document-processing task failed."
                )
                raise

    finally:
        record_task_result(
            duration_seconds=time.perf_counter() - started_at,
            succeeded=succeeded,
        )
