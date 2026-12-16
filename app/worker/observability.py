
"""
OpenTelemetry configuration and task metrics for the Celery worker.
"""

import logging
import time

from celery.signals import (
    worker_process_init,
    worker_process_shutdown,
)
from opentelemetry import metrics, trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from app.core.otel_runtime import (
    configure_service_telemetry,
    shutdown_service_telemetry,
)


logger = logging.getLogger(__name__)

_tracer_provider = None
_meter_provider = None


def configure_worker_telemetry(**kwargs) -> None:
    """Initialize telemetry in the actual Celery worker process."""

    global _tracer_provider
    global _meter_provider

    if _tracer_provider is not None:
        return

    _tracer_provider, _meter_provider = (
        configure_service_telemetry(
            service_name="docspace-worker",
        )
    )

    logger.info("Celery worker OpenTelemetry initialized.")


def shutdown_worker_telemetry(**kwargs) -> None:
    """Flush telemetry when the worker process shuts down."""

    global _tracer_provider
    global _meter_provider

    shutdown_service_telemetry(
        _tracer_provider,
        _meter_provider,
    )

    _tracer_provider = None
    _meter_provider = None


# Celery's prefork child process initializes its own SDK providers.
worker_process_init.connect(
    configure_worker_telemetry,
    weak=False,
)

worker_process_shutdown.connect(
    shutdown_worker_telemetry,
    weak=False,
)


def record_task_result(
    duration_seconds: float,
    succeeded: bool,
) -> None:
    """Record task execution duration and outcome."""

    meter = metrics.get_meter("docspace.worker")

    duration = meter.create_histogram(
        "docspace.worker.task.duration",
        unit="s",
        description="Document-processing task duration.",
    )

    completed = meter.create_counter(
        "docspace.worker.task.completed",
        description="Completed document-processing tasks.",
    )

    failed = meter.create_counter(
        "docspace.worker.task.failed",
        description="Failed document-processing tasks.",
    )

    duration.record(duration_seconds)

    if succeeded:
        completed.add(1)
    else:
        failed.add(1)


def start_document_task_span(headers: dict | None):
    """Extract the parent trace context and start a worker span."""

    from opentelemetry.propagate import extract

    parent_context = extract(headers or {})

    tracer = trace.get_tracer("docspace.worker")

    return tracer.start_as_current_span(
        "docspace.document.process",
        context=parent_context,
        kind=SpanKind.CONSUMER,
        attributes={
            "messaging.system": "celery",
            "messaging.destination.name": "docspace.documents",
            "messaging.operation.type": "process",
        },
    )
