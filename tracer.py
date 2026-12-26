import functools
import inspect
import os

from fastmcp import FastMCP, settings as FastMCPSettings
from fastmcp.client import PythonStdioTransport
from langchain.mcp import MCPAdapter
#from langchain.mcp.adapter import MCPAdapterTarget
from openinference.instrumentation import OITracer
from phoenix.otel import register
from langfuse import Langfuse, observe, propagate_attributes
from opentelemetry import context, propagate

from settings import Settings


def get_tracer(name: str, project_name: str, verbose: bool = True) -> OITracer:
    tracer_provider = register(
        project_name=project_name,  # project name shown in Phoenix
        endpoint=Settings.PHOENIX_TRACES_ENDPOINT,  # OTLP over HTTP
        auto_instrument=Settings.PHOENIX_AUTO_INSTRUMENT,  # picks up openinference-instrumentation-langchain
        batch=True,
        verbose=verbose,
    )
    return tracer_provider.get_tracer(name)


langfuse = Langfuse(
    public_key=Settings.LANGFUSE_PUBLIC_KEY,
    secret_key=Settings.LANGFUSE_SECRET_KEY,
    base_url=Settings.LANGFUSE_BASE_URL,
)


def langfuse_tracer(session_id: str, tags: list[str]):
    def decorator(func):
        observed_func = observe(func)

        def attributes():
            # as_baggage: also send the session and tags to MCP servers
            return propagate_attributes(session_id=session_id, tags=tags, as_baggage=True)

        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                try:
                    with attributes():
                        return await observed_func(*args, **kwargs)
                finally:
                    langfuse.flush()  # send buffered traces before the script exits
            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                with attributes():
                    return observed_func(*args, **kwargs)
            finally:
                langfuse.flush()  # send buffered traces before the script exits
        return wrapper
    return decorator


def trace_env() -> dict[str, str]:
    """Current span, session and tags as env variables for a subprocess."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return {key.upper(): value for key, value in carrier.items()}


def join_parent_trace() -> None:
    """Nest all spans of this process under the span that started it, if any."""
    carrier = {key: os.environ[key.upper()] for key in ("traceparent", "tracestate", "baggage")
               if key.upper() in os.environ}
    context.attach(propagate.extract(carrier))


class MCPAdapterWithTrace(MCPAdapter):
    def __init__(self, server_address: str) -> None:
        # Start the server with the current span, so its traces land inside client's span
        server = PythonStdioTransport(script_path=server_address, env=trace_env())
        super().__init__(target=server)


# FastMCP's own spans carry no input/output, and its per-request trace link points to
# a client span that Langfuse doesn't show, which would leave the tools outside ask_docs.
FastMCPSettings.telemetry_mode = "off"  # PROBABLY NOT NEEDED

# The MCP client starts this FastMCP server and passes its span in the environment.
# This call is needed to have information from MCP Server under one span initiated from MCP client.
join_parent_trace()


# defined here only to force call of join_parent_trace before creating of MCP client
class FastMCPWithTrace(FastMCP):
    ...

