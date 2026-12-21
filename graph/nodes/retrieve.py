from typing import Any
from loguru import logger

from graph.state import GraphState
from retriever import get_retriever


def retrieve(state: GraphState) -> dict[str, Any]:
    logger.info("---RETRIEVING STARTED---")
    question = state["question"]
    number_of_docs = state.get("number_of_docs", None)

    documents = get_retriever(number_of_docs=number_of_docs).invoke(question)
    logger.info("---RETRIEVING FINISHED---")
    return {"documents": documents}
