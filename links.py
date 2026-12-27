"""A second local MCP server. Extract a hostname without fetching the page."""

from urllib.parse import urlsplit

from fastmcp import FastMCP
from langfuse import observe

from traces.server import setup_server_tracer


with setup_server_tracer():
    server = FastMCP(name="links")


@server.tool()
@observe(as_type="tool")
def host(url: str) -> str:
    """Return the hostname of an absolute documentation URL."""
    if hostname := urlsplit(url=url).hostname:
        return hostname
    raise ValueError("Pass an absolute URL with a hostname.")


if __name__ == "__main__":
    server.run(transport="stdio")
