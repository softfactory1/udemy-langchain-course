from typing import Literal

from langchain_core.messages import ToolMessage, AIMessage, HumanMessage
from langgraph.graph import END, START
from langgraph.graph import MessagesState, StateGraph
from loguru import logger
from phoenix.otel import register

from chains import first_responder, reviser
from settings import Settings
from tool_executor import execute_tools

MAX_ITERATIONS = 2

tracer_provider = register(
    project_name=Settings.PHOENIX_REFLEXION_AGENT_PROJECT_NAME,     # project name shown in Phoenix
    endpoint=Settings.PHOENIX_TRACES_ENDPOINT,    # OTLP over HTTP
    auto_instrument=Settings.PHOENIX_AUTO_INSTRUMENT,  # picks up openinference-instrumentation-langchain
    batch=True,
)
tracer = tracer_provider.get_tracer(__name__)


def draft_node(state: MessagesState):
    """Draft the initial response."""
    resp = first_responder.invoke({"messages": state["messages"]})
    logger.info(f"Getting response from draft node")
    return {"messages": [resp]}


def revise_node(state: MessagesState):
    """Revise the answer based on tool result."""
    resp = reviser.invoke({"messages": state["messages"]})
    logger.info(f"Getting response from revise node")
    # if not resp.tool_calls:
    #     resp = AIMessage(content="end")
    return {"messages": [resp]}


def event_loop_condition(state: MessagesState) -> Literal["execute_tools", END]:
    """Determine whether to continue or end based on iteration count."""
    messages = state["messages"]
    last_message = messages[-1] if messages else None
    if isinstance(last_message, AIMessage) and not last_message.tool_calls:
        logger.info("Loop condition choose END (no tool calls)")
        return END
    count = sum(
        isinstance(item, ToolMessage) for item in messages
    )
    if count > MAX_ITERATIONS:
        logger.info("Loop condition choose END")
        return END
    logger.info("Loop condition choose execute_tools")
    return "execute_tools"


def main():
    logger.info("Hello from reflexion-agent! STARTED")
    builder = StateGraph(MessagesState)

    builder.add_node("draft", draft_node)
    builder.add_node("execute_tools", execute_tools)
    builder.add_node("revise", revise_node)

    builder.add_edge(START, "draft")
    builder.add_edge("draft", "execute_tools")
    builder.add_edge("execute_tools", "revise")
    builder.add_conditional_edges(
        "revise", event_loop_condition,
        {"execute_tools": "execute_tools", END: END}
    )

    graph = builder.compile()

    res = graph.invoke(
        {
            "messages": [
                HumanMessage(content=(
                    "Write about AI-Powered SOC / autonomous soc problem domain, "
                    "list startups that do that and raised capital."
                )),
            ]
        }
    )

    # Extract the final answer from the last message with tool calls
    #last_message = res["messages"][-1]
    # if isinstance(last_message, AIMessage) and last_message.tool_calls:
    #     logger.info(last_message.tool_calls[0]["args"]["answer"])
    logger.info(f"Messages count: {len(res["messages"])}")
    logger.info("Hello from reflexion-agent! FINISHED")
    #logger.info("\n" + graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
