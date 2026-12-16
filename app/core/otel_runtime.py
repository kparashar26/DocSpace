
"""
Reusable OpenTelemetry setup for DocSpace services other than the main API.

The API keeps its existing observability.py configuration.
The embedding service and Celery worker use this module.
"""

import os

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
    OTLPMetricExporter,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def configure_service_telemetry(
    service_name: str,
    app=None,
) -> tuple[TracerProvider, MeterProvider]:
    """Configure OTLP traces and metrics for one service process."""

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": "1.0.0",
            "deployment.environment.name": os.getenv(
                "APP_ENV",
                "development",
            ),
        }
    )

    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter())
    )
    trace.set_tracer_provider(tracer_provider)

    metric_reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(),
        export_interval_millis=15000,
    )

    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[metric_reader],
    )
    metrics.set_meter_provider(meter_provider)

    # Instrument FastAPI only when an application is supplied.
    if app is not None:
        from opentelemetry.instrumentation.fastapi import (
            FastAPIInstrumentor,
        )

        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            excluded_urls=r".*/(health|docs|redoc|openapi\.json)$",
        )

    return tracer_provider, meter_provider


def shutdown_service_telemetry(
    tracer_provider: TracerProvider | None,
    meter_provider: MeterProvider | None,
) -> None:
    """Flush and shut down the service's telemetry providers."""

    if meter_provider is not None:
        meter_provider.shutdown()

    if tracer_provider is not None:
        tracer_provider.shutdown()
