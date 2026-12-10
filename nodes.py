from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm, tools


SYSTEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
"""

def run_agent_reasoning(state: MessagesState) -> dict:
    """
    Run the agent reasoning node.
    """
    response = llm.invoke([SystemMessage(content=SYSTEM_MESSAGE), *state["messages"]])
    return {"messages": [response]}

tool_node = ToolNode(tools)
