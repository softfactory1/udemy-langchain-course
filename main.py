from loguru import logger

from graph.graph import app
from settings import Settings
from tracer import get_tracer
import loguru_setup  # noqa

tracer = get_tracer(__name__, Settings.PHOENIX_AGENTIC_RAG_SYSTEM_PROJECT_NAME)

@tracer.chain
def main():
    logger.info("Hello from agentic-rag-agent-langgraph!")
    resp = app.invoke(input={"question": "What is agent memory?", "number_of_docs": 10})
    logger.info(
        f"Final response for question {resp["question"]}: {resp["generation"][:30]}..., "
        f"num of documents: {resp["number_of_docs"]}."
    )


if __name__ == "__main__":
    main()
