"""04 · ModelRouterMiddleware: Jev picks the fast or powerful model per request.

Needs TYPESAFE_API_KEY and OPENAI_API_KEY.
"""
from langchain.agents import create_agent
from langchain.agents.middleware import ModelChoice, ModelRouterMiddleware
from langfuse.langchain import CallbackHandler
from loguru import logger

from llm import get_jev_llm
from logger_utils import log_latency
from traces.client import tracer

jev_model = get_jev_llm()
fast_model = "ollama:tinyllama:latest"
powerful_model = "ollama:qwen3.5:35b-mlx"


@tracer(session_id="agent-router-middleware-session", tags=["course"])
def main():
    router = ModelRouterMiddleware(
        choices={
            "fast": ModelChoice(
                model=fast_model,
                criteria="Direct lookups, short factual answers, and small localized edits.",
            ),
            "powerful": ModelChoice(
                model=powerful_model,
                criteria="Multi-step reasoning, architecture, and high-stakes decisions.",
            ),
        },
        instructions="Choose the least costly model that can complete the task well.",
        classifier=jev_model,
    )

    # Placeholder model; the router picks the real one.
    agent = create_agent(
        fast_model,
        middleware=[router],
    )
    for task in [
        "What is the capital of Australia? Answer in one word.",
        "We're migrating a monolith with a 2TB Postgres database to microservices "
        "with zero downtime. Propose a phased plan and call out the two riskiest steps.",
    ]:
        with log_latency():
            result = agent.invoke(
                {"messages": [{"role": "user", "content": task}]},
                config={"callbacks": [CallbackHandler()]},  # required for applying langfuse
            )

            # The full ChoiceAnswer lives in state.
            route = result["model_route"]
            reply = result["messages"][-1]
            logger.info(f"task:   {task!r}")
            logger.info(f"jev:    {route.choice}  (confidence {route.confidence:.3f})")
            logger.info(f"model:  {reply.response_metadata.get('model_name')}")
            #logger.info(f"answer: {reply.text[:160]!r}{'…' if len(reply.text) > 160 else ''}")
            logger.info(f"answer: {reply.text}")
            logger.info("")


if __name__ == "__main__":
    main()
