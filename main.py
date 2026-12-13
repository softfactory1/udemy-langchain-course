from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from phoenix.otel import register

from chains import generate_chain, reflect_chain
from loguru import logger

from settings import Settings


tracer_provider = register(
    project_name=Settings.PHOENIX_LANGGRAPH_PROJECT_NAME,     # project name shown in Phoenix
    endpoint=Settings.PHOENIX_TRACES_ENDPOINT,    # OTLP over HTTP
    auto_instrument=Settings.PHOENIX_AUTO_INSTRUMENT,  # picks up openinference-instrumentation-langchain
    batch=True,
)
tracer = tracer_provider.get_tracer(__name__)

class MessageState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageState):
    logger.info("IN GENERATION")
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageState):
    logger.info("IN REFLECTION")
    res = reflect_chain.invoke({"messages": state["messages"]})
    if not res.content:
        raise ValueError("Empty reflection response!")
    return {"messages": [HumanMessage(content=res.content)]}


builder = StateGraph(state_schema=MessageState)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)


def should_continue(state: MessageState):
    if len(state["messages"]) > 6:
        return END
    return REFLECT


builder.add_conditional_edges(GENERATE, should_continue, {END: END, REFLECT: REFLECT})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
logger.info("\n" + graph.get_graph().draw_mermaid())
#graph.get_graph().print_ascii()

if __name__ == "__main__":
    logger.info("Hello LangGraph with reflection")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }
    response = graph.invoke(inputs)
    logger.info(response)
