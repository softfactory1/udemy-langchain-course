"""Give one LangChain agent tools from two local MCP servers."""

import asyncio
from pathlib import Path

from fastmcp import Client
from fastmcp.client.group import ClientGroup
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langfuse.langchain import CallbackHandler
from loguru import logger

from llm import init_model
from traces.client import setup_adapter_target_tracer, tracer

DOCS_SERVER_FILE = Path(__file__).with_name(name="docs.py")
LINKS_SERVER_FILE = Path(__file__).with_name(name="links.py")

model = init_model()

@tracer(session_id="agent-5-session", tags=["course"])
async def main():
    group = ClientGroup(
        clients={
            "guide": Client(transport=DOCS_SERVER_FILE),
            "links": Client(transport=LINKS_SERVER_FILE),
        }
    )

    async with setup_adapter_target_tracer(group) as adapter:
        tools = await adapter.list_tools()
        logger.info(f"Available tools: {[tool.name for tool in tools]}")

        agent = create_agent(model=model, tools=tools)
        result = await agent.ainvoke(
            input={
                "messages": [
                    HumanMessage(
                        "Use guide_search_docs to find the Python MCP overview "
                        "with the query 'python/langchain/mcp/index'. "
                        "Pass the URL it returns to links_host. "
                        "Give me the URL and the hostname."
                    ),
                ]
            },
            config={"callbacks": [CallbackHandler()]},  # required for applying langfuse
        )

    logger.info(result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main=main())
