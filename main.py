#import os
#import certifi
#import ssl

from langchain_core.messages import HumanMessage
from langgraph.constants import END
from langgraph.graph import MessagesState, StateGraph
from loguru import logger
from phoenix.otel import register


from nodes import run_agent_reasoning, tool_node
from settings import Settings


# Not required but left just in case
# Configure SSL context to use certifi certificates
# ssl_context = ssl.create_default_context(cafile=certifi.where())
# os.environ["SSL_CERT_FILE"] = certifi.where()
# os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


tracer_provider = register(
    project_name=Settings.PHOENIX_LANGGRAPH_PROJECT_NAME,     # project name shown in Phoenix
    endpoint=Settings.PHOENIX_TRACES_ENDPOINT,    # OTLP over HTTP
    auto_instrument=Settings.PHOENIX_AUTO_INSTRUMENT,  # picks up openinference-instrumentation-langchain
    batch=True,
)
tracer = tracer_provider.get_tracer(__name__)


AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1


def should_continue(state: MessagesState) -> str:
    if not getattr(state["messages"][LAST], "tool_calls"):
        return END
    return ACT


def get_app():
    flow = StateGraph(MessagesState)
    flow.add_node(AGENT_REASON, run_agent_reasoning)
    flow.set_entry_point(AGENT_REASON)
    flow.add_node(ACT, tool_node)

    flow.add_conditional_edges(AGENT_REASON, should_continue, {END: END, ACT: ACT})
    flow.add_edge(ACT, AGENT_REASON)

    app = flow.compile()
    return app
#app.get_graph().draw_mermaid_png(output_file_path="flow.png")

def main():
    logger.info("Hello from udemy-langchain-course!")
    content = (
        "Find the current temperature in Tokyo, using internet, "
        "then call triple_value tool with that number. "
        "Report both values and other information about weather."
        "In the final response report which tools were executed to help get the response."
    )
    app = get_app()
    res = app.invoke({"messages": [HumanMessage(content=content)]})
    logger.info(res["messages"][LAST].content)
    logger.info("*" * 80)


if __name__ == "__main__":
    main()
