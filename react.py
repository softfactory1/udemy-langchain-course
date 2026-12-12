from langchain_ollama import ChatOllama
#from langchain_tavily import TavilySearch
from langchain.tools import tool
from loguru import logger
from utils import SearXNGClient

from settings import Settings


searxng_client = SearXNGClient()

@tool
def search_over_internet(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result as a string
    """
    logger.info(f"Searching for query {query}")
    results = searxng_client.search(query)
    searxng_client.clear_history_search()
    return results


@tool
def triple_value(num: float | int | str) -> float | int:
    """
    Triple a number. Use this tool to triple a number; never calculate it yourself.
    Args:
        num: value
    Returns:
        The tripled value
    """
    return float(num) * 3


tools = [search_over_internet, triple_value]

llm = ChatOllama(model=Settings.OLLAMA_MODEL, temperature=0).bind_tools(tools)
# prompt= "How are you!"
# response = llm.invoke(prompt)
# logger.info(f"Response: {response}")
