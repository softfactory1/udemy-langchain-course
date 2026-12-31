"""01 · One yes/no question. Jev returns a probability.

Needs TYPESAFE_API_KEY for managed Jev, or `ollama pull tev1` for local.
"""

import time
from loguru import logger

from langfuse.langchain import CallbackHandler

from llm import get_jev_llm
from settings import Settings
from traces.client import tracer


model = get_jev_llm()


def dist(probs: dict) -> str:
    return "  ".join(f"{k}={v:.2f}" for k, v in probs.items())


@tracer(session_id="jev-example", tags=["course"])
def main():
    STATE = (
        "Stripe has failed to connect for three days and I can't take payments. "
        "I've emailed twice with no answer. Fix it now or I'm cancelling."
    )

    start = time.perf_counter()
    response = model.invoke(
        {
            "state": STATE,
            "questions": Settings.EXAMPLE_QUESTIONS,
        },
        config = {"callbacks": [CallbackHandler()]},
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    department = response.choices["department"]
    urgent = response.nouls["urgent"]
    frustration = response.scores["frustration"]

    logger.info(f"Choice  department   {department.choice}  conf={department.confidence:.2f}")
    logger.info(f"        {dist(department.probabilities)}")
    logger.info(f"Noul    urgent       {urgent.noul:.2f}  (P(yes))")
    logger.info(f"Score   frustration  {frustration.score:.2f}  conf={frustration.confidence:.2f}")
    logger.info(f"        {dist(frustration.probabilities)}  (levels 0-2)")
    logger.info(f"latency:  {elapsed_ms:.0f} ms")


if __name__ == "__main__":
    main()
