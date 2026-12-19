from typing import Any
from loguru import logger

from graph.state import GraphState
from retriever import retriever


def retrieve(state: GraphState) -> dict[str, Any]:
    logger.info("---RETRIEVING STARTED---")
    question = state["question"]

    documents = retriever.invoke(question)
    logger.info("---RETRIEVING FINISHED---")
    return {"documents": documents}
