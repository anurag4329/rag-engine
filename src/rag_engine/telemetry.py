"""OpenTelemetry setup: traces only, exported over OTLP/HTTP when an endpoint is configured.

Nothing runs unless `configure()` is called (the CLI does, when OTEL_EXPORTER_OTLP_ENDPOINT
is set) or a test passes its own exporter; otherwise every span is a no-op. Outbound requests
to the LLM and embedding endpoints carry a W3C `traceparent`, so when they go through
llm-gateway its spans join the same trace.
"""

from __future__ import annotations

import atexit
import os

from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.propagate import inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

tracer = trace.get_tracer("rag_engine")


def configure(
    service_name: str, *, exporter: SpanExporter | None = None, simple: bool = False
) -> TracerProvider | None:
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if exporter is None:
        if not endpoint:
            return None
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        name = os.environ.get("OTEL_SERVICE_NAME", service_name)
        provider = TracerProvider(resource=Resource.create({"service.name": name}))
        trace.set_tracer_provider(provider)
        atexit.register(provider.shutdown)
    provider.add_span_processor(SimpleSpanProcessor(exporter) if simple else BatchSpanProcessor(exporter))
    return provider


def trace_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    inject(headers)
    return headers


def instrument_app(app) -> None:
    FastAPIInstrumentor.instrument_app(app, excluded_urls="health", exclude_spans=["receive", "send"])


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
