"""Use Streamable HTTP for docs and stdio for links."""

import asyncio
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langfuse.langchain import CallbackHandler
from langchain.mcp import MCPAdapter
from loguru import logger

from llm import init_model
from traces.client import setup_tracer_target, tracer

DOCS_URL = "http://127.0.0.1:8086/mcp"
LINKS_SERVER_FILE = Path(__file__).with_name(name="links.py")
model = init_model()

@tracer(session_id="agent-6-mixed", tags=["course"])
async def main():
    clients_map = {"guide": DOCS_URL, "links": LINKS_SERVER_FILE}

    async with setup_tracer_target(clients_map=clients_map) as target:
        adapter = MCPAdapter(target=target)
        tools = await adapter.list_tools()
        logger.info(f"Available tools: {[tool.name for tool in tools]}")

        agent = create_agent(model=model, tools=tools)
        result = await agent.ainvoke(
            input={
                "messages": [
                    HumanMessage(
                        content=(
                            "Use guide_search_docs to find the Python MCP overview "
                            "with the query 'python/langchain/mcp/index'. "
                            "Pass the URL it returns to links_host. "
                            "Give me the URL and the hostname."
                        ),
                    ),
                ]
            },
            config={"callbacks": [CallbackHandler()]},  # required for applying langfuse
        )

    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []):
            logger.info(f"CALL {call["name"]} {call["args"]}")
        if message.type == "tool":
            logger.info(f"RESULT {message.name}, {message.content}")

    logger.info(result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main=main())
