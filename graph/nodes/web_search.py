from typing import Any

from langchain_core.documents import Document
from loguru import logger

from graph.state import GraphState
from utils import SearXNGClient

client = SearXNGClient()

def web_search(state: GraphState) -> dict[str, Any]:
    logger.info("---WEB SEARCH---")
    question = state["question"]
    # "documents" is not populated yet if the router sent us straight to web search
    documents = state["documents"] if "documents" in state else None

    joined_results = client.search(question, join_results=True)
    web_results = Document(page_content=joined_results)
    if documents is not None:
        documents.append(web_results)
    else:
        documents = [web_results]
    return {"documents": documents, "question": question}


if __name__ == "__main__":
    result = web_search(state={"question": "agent memory", "documents": None})
    logger.info(result)
