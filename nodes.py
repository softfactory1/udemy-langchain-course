from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm, tools


# SYSTEM_MESSAGE = """
# You are a helpful assistant that can use tools to answer questions.
# In order to create a response for a prompt, first try to use all available tools.
# """
SYSTEM_MESSAGE = """
You are a helpful assistant that answers questions using tools.
- Use search_over_internet to find current facts.
- Never do arithmetic yourself. To triple a number, you MUST call triple_value.
- Work step by step: search, read the number from the result, call triple_value with it, then answer.
"""

# SYSTEM_MESSAGE = """
# You are a helpful assistant that can use tools to answer questions.
# """

def run_agent_reasoning(state: MessagesState) -> dict:
    """
    Run the agent reasoning node.
    """
    response = llm.invoke([SystemMessage(content=SYSTEM_MESSAGE), *state["messages"]])
    return {"messages": [response]}

tool_node = ToolNode(tools)
