import os
from contextlib import contextmanager

from fastmcp import settings as FastMCPSettings
from opentelemetry import context, propagate

import traces.common  # noqa


def _join_parent_trace() -> None:
    """Nest all spans of this process under the span that started it, if any."""
    carrier = {
        key: os.environ[key.upper()]
        for key in ("traceparent", "tracestate", "baggage") if key.upper() in os.environ
    }
    context.attach(propagate.extract(carrier))


@contextmanager
def setup_server_tracer():
    # FastMCP's own spans carry no input/output, and its per-request trace link points to
    # a client span that Langfuse doesn't show, which would leave the tools outside ask_docs.
    FastMCPSettings.telemetry_mode = "off"  # PROBABLY NOT NEEDED

    # The MCP client starts this FastMCP server and passes its span in the environment.
    # This call is needed to have information from MCP Server under one span initiated from MCP client.
    _join_parent_trace()

    yield
