"""Two tools backed by a local copy of LangChain's documentation."""

import re
from pathlib import Path

#import fastmcp
import httpx
#from fastmcp import FastMCP
from langfuse import observe

from tracer import FastMCPWithTrace  # also creates the Langfuse client used by @observe
from traces.server import set_server_tracer
from utils import get_web_response



DOCS_URL = "https://docs.langchain.com/llms-full.txt"
_CACHE_FILE = Path(__file__).with_name(name="llms-full.txt")
DOWNLOAD_TIMEOUT_SECONDS = 60


server = FastMCPWithTrace(name="mydocs")


@observe(as_type="tool")
def _load_docs() -> dict[str, str]:
    """Download the export once and index each page by its source URL."""
    if _CACHE_FILE.exists():
        text = _CACHE_FILE.read_text(encoding="utf-8")
    else:
        response = httpx.get(url=DOCS_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
        text = response.text

    pages = {}
    for section in re.split(pattern=r"\n# .+\nSource: ", string=text)[1:]:
        url, _, content = section.partition("\n")
        pages[url.strip()] = content.strip()

    if not pages:
        raise ValueError("No documentation pages found. Check the export format.")
    if not _CACHE_FILE.exists():
        _CACHE_FILE.write_text(data=text, encoding="utf-8")
    return pages


docs = _load_docs()


#join_parent_trace()
#server = FastMCPWithTrace(name="mydocs")
#server = FastMCP(name="mydocs")
#server = FastMCP(name="mydocs")

@server.tool
@observe(as_type="tool")
def search_docs(query: str) -> list[str]:
    """Find URLs by keyword or path, such as 'python/langchain/mcp'."""
    return [url for url in docs if query.lower() in url.lower()]


@server.tool
@observe(as_type="tool")
def read_doc(url: str) -> str:
    """Read a page using an exact URL returned by search_docs."""
    return docs.get(url, "Page not found.")


@server.tool
@observe(as_type="tool")
def web_search(prompt: str) -> str:
    """Web search to get information from the web."""
    return get_web_response(prompt)


# alternative explicit way
#server.tool(name_or_fn=search_docs)
#server.tool(name_or_fn=read_doc)

if __name__ == "__main__":
    server.run(transport="stdio")
