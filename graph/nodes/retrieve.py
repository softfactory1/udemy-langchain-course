from typing import Any

from graph.state import GraphState
from ingestion import retriever
from loguru import logger

from retriever import retriever


def retrieve(state: GraphState) -> dict[str, Any]:
    logger.info("---RETRIEVING STARTED---")
    question = state["question"]

    documents = retriever.invoke(question)
    logger.info("---RETRIEVING FINISHED---")
    return {"documents": documents}
