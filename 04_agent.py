"""Lecture 07. Run from hands_on with uv run 04_agent.py."""

import asyncio
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langfuse.langchain import CallbackHandler
from loguru import logger

from llm import init_model
from tracer import langfuse_tracer, MCPAdapterWithTrace


SERVER_FILE = Path(__file__).with_name(name="docs.py")


@langfuse_tracer(session_id="agent-4-session", tags=["course"])
async def ask_docs(server_address):
    async with MCPAdapterWithTrace(server_address) as adapter:
        # # Start the server with the current span, so its traces land inside ask_docs
        # server = PythonStdioTransport(script_path=server_address, env=trace_env())
        # async with MCPAdapter(target=server) as adapter:
        logger.info(f"MCP client: {type(adapter.client).__name__}")
        tools = await adapter.list_tools()
        for tool in tools:
            logger.info(f"Available: {tool.name} - {tool.description}")
            logger.info(f"LangChain tool: {type(tool).__name__}, Inputs: {tool.args}")

        if not tools:
            raise RuntimeError("Check the available tool names.")

        model = init_model()
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt=(
                "Check the official documentation before answering.",
                #"If anything needs to be check in the web use web_search tool"
            )
        )
        result = await agent.ainvoke(
            input={
                "messages": [
                    HumanMessage(content=(
                        "Which import lets create_agent use MCP tools with "
                        "LangChain's built-in Python integration? Link the guide."
                    ))
                ]
            },
            config={"callbacks": [CallbackHandler()]},  # required for applying langfuse
        )

    for message in result["messages"]:
        if message.type == "ai":
            for call in message.tool_calls:
                logger.info(f"Requested: {call["name"]}, {call["args"]}")
        elif message.type == "tool":
            logger.info(f"Returned: {message.name} {message.status}")
    logger.info(result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=SERVER_FILE))