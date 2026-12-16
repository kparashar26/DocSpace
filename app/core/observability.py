
"""
Central OpenTelemetry configuration for DocSpace.

This module exports traces and metrics to the OpenTelemetry Collector.
It deliberately does not export application log messages yet, because
we first need to establish safe PII redaction for existing log messages.
"""

import logging
import os

from fastapi import FastAPI
from sqlalchemy.engine import Engine

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
    OTLPMetricExporter,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


logger = logging.getLogger(__name__)

_tracer_provider = None
_meter_provider = None
_configured = False


def configure_observability(
    app: FastAPI,
    sqlalchemy_engine: Engine,
) -> None:
    """
    Configure OpenTelemetry once per API worker process.

    Each Gunicorn worker has its own SDK providers and exporters.
    All workers send telemetry to the shared Collector.
    """

    global _tracer_provider
    global _meter_provider
    global _configured

    if _configured:
        logger.warning("OpenTelemetry is already configured.")
        return

    # Identify this service in OpenObserve and other telemetry backends.
    resource = Resource.create(
        {
            "service.name": os.getenv(
                "OTEL_SERVICE_NAME",
                "docspace-api",
            ),
            "service.version": "1.0.0",
            "deployment.environment.name": os.getenv(
                "APP_ENV",
                "development",
            ),
        }
    )

    # -------------------------
    # Distributed tracing
    # -------------------------

    _tracer_provider = TracerProvider(resource=resource)

    # Batch spans before sending them to reduce network overhead.
    _tracer_provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(),
        )
    )

    trace.set_tracer_provider(_tracer_provider)

    # -------------------------
    # Application metrics
    # -------------------------

    metric_reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(),
        export_interval_millis=15000,
    )

    _meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[metric_reader],
    )

    metrics.set_meter_provider(_meter_provider)

    # -------------------------
    # FastAPI instrumentation
    # -------------------------

    # Exclude health and documentation endpoints from request traces.
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=_tracer_provider,
        meter_provider=_meter_provider,
        excluded_urls=(
            r".*/(health|docs|redoc|openapi\.json)$"
        ),
    )

    # -------------------------
    # PostgreSQL instrumentation
    # -------------------------

    # Instrument the existing SQLAlchemy engine.
    # SQL parameter capture is not enabled.
    SQLAlchemyInstrumentor().instrument(
        engine=sqlalchemy_engine,
        enable_commenter=False,
    )

    # -------------------------
    # HTTPX instrumentation
    # -------------------------

    # Capture outbound HTTP request spans, including calls to:
    # - the BGE-M3 embedding service
    # - the configured LLM provider
    #
    # Request and response bodies are not captured by this setup.
    HTTPXClientInstrumentor().instrument()

    _configured = True

    logger.info(
        "OpenTelemetry configured successfully for DocSpace API."
    )


def shutdown_observability() -> None:
    """Flush pending telemetry and shut down SDK providers."""

    global _tracer_provider
    global _meter_provider
    global _configured

    if _meter_provider is not None:
        _meter_provider.shutdown()
        _meter_provider = None

    if _tracer_provider is not None:
        _tracer_provider.shutdown()
        _tracer_provider = None

    # Restore HTTPX and SQLAlchemy instrumentation hooks.
    HTTPXClientInstrumentor().uninstrument()
    SQLAlchemyInstrumentor().uninstrument()

    _configured = False

    logger.info("OpenTelemetry shut down.")
