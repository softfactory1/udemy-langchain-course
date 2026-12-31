"""01 · One yes/no question. Jev returns a probability.

Needs TYPESAFE_API_KEY for managed Jev, or `ollama pull tev1` for local.
"""

import time
from loguru import logger

from langchain_typesafe import Noul
from langfuse.langchain import CallbackHandler

from llm import get_jev_llm
from traces.client import tracer


model = get_jev_llm()


@tracer(session_id="jev-01-session", tags=["course"])
def main():
    # The key ("urgent") is how you read the answer back.
    QUESTIONS = {
        "urgent": Noul(instructions="Does this message need attention right now?"),
    }

    STATE = "The deploy failed twice and customers are seeing 500s. Can someone look now?"

    start = time.perf_counter()
    response = model.invoke(
        {
            "state": STATE,
            "questions": QUESTIONS,
        },
        config = {"callbacks": [CallbackHandler()]},
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    urgency = response.nouls["urgent"].noul

    logger.info(f"model:    {response.model}")
    logger.info(f"urgent:   {urgency:.3f}  (probability the answer is yes)")
    logger.info(f"latency:  {elapsed_ms:.0f} ms")

    # Plain code branches on the number. No parsing.
    if urgency >= 0.8:
        logger.info("→ paging the on-call engineer")
    else:
        logger.info("→ Open regular Support ticket")


if __name__ == "__main__":
    main()
