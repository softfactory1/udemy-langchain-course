from langchain_ollama import ChatOllama
#from langchain_tavily import TavilySearch
from langchain.tools import tool
from loguru import logger
from utils import SearXNGClient

from settings import Settings


searxng_client = SearXNGClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result as a string
    """
    logger.info(f"Searching for query {query}")
    results = searxng_client.search(query)
    contents = [r.content for r in results.results[:Settings.SEARXNG_MAX_RESULTS]]
    return "\n".join(contents)


@tool
def triple(num:float) -> float:
    """
    param num: a number to triple
    returns: the triple of the input number
    """
    return float(num) * 3


tools = [search, triple]

llm = ChatOllama(model=Settings.OLLAMA_MODEL, temperature=0).bind_tools(tools)
# prompt= "How are you!"
# response = llm.invoke(prompt)
# logger.info(f"Response: {response}")
