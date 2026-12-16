from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from loguru import logger

from schemas import AnswerQuestion, ReviseAnswer
from utils import SearXNGClient

client = SearXNGClient()


def run_queries(search_queries: list[str], **kwargs):
    """Run the generated queries."""
    logger.info("Running execute tools ...")
    resp = client.search(search_queries)
    return resp

execute_tools = ToolNode(
    [
        StructuredTool.from_function(
            func=run_queries, name=AnswerQuestion.__name__, description="Getting answer question"),
        StructuredTool.from_function(
            func=run_queries, name=ReviseAnswer.__name__, description="Getting revise answer"),
    ]
)