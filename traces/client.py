import functools
import inspect
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator
from pathlib import Path

from fastmcp import Client, ClientGroup
from fastmcp.client import PythonStdioTransport
from langfuse import observe, propagate_attributes
from opentelemetry import propagate

from traces.common import langfuse


def _trace_env() -> dict[str, str]:
    """Current span, session and tags as env variables for a subprocess."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return {key.upper(): value for key, value in carrier.items()}


@asynccontextmanager
async def setup_tracer_target(
    target: str | Path | ClientGroup | None = None,
    clients_map: dict | None = None
) -> AsyncGenerator[ClientGroup | PythonStdioTransport, Any]:
    # Start the server with the current span, so its traces land inside client's span
    if clients_map:
        target = ClientGroup(
            clients={name: Client(transport=value) for name, value in clients_map.items()}
        )
        for client in target.clients.values():
            client_env = getattr(client.transport, "env", {})
            client.transport.env = {**client_env, **_trace_env()}
    else:
        target = PythonStdioTransport(script_path=target, env=_trace_env())
    yield target


def tracer(session_id: str, tags: list[str]):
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
