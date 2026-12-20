from typing import Any

from loguru import logger

from graph.chains.generation import generation_chain
from graph.state import GraphState


def generate(state: GraphState) -> dict[str, Any]:
    logger.info("---GENERATE STARTED---")
    question = state["question"]
    documents = state["documents"]

    generation = generation_chain.invoke({"context": documents, "question": question})
    logger.info("---GENERATE FINISHED---")
    return {"documents": documents, "question": question, "generation": generation}
