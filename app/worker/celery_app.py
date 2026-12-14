
from celery import Celery

from app.core.config import settings


# Create the Celery application using CloudAMQP as the message broker.
celery_app = Celery(
    "docspace",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND or None,
    include=["app.worker.tasks"],
)


# Configure reliable document-processing behaviour.
celery_app.conf.update(
    # Accept JSON messages only.
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",

    # Do not store task results; PostgreSQL holds document status.
    task_ignore_result=True,

    # Acknowledge a job only after successful task completion.
    task_acks_late=True,

    # Return interrupted jobs to the queue if a worker process dies.
    task_reject_on_worker_lost=True,

    # Process one task at a time per worker process.
    worker_prefetch_multiplier=1,

    # Retry broker connection during worker startup.
    broker_connection_retry_on_startup=True,

    # Use UTC for task timestamps.
    timezone="UTC",
    enable_utc=True,

    # Keep document-processing jobs in a dedicated queue.
    task_default_queue="docspace.documents",

    task_routes={
        "app.worker.tasks.process_document": {
            "queue": "docspace.documents",
        },
    },
)
