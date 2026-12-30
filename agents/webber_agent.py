import sys
import os
from pprint import pprint
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))

from langchain.tools import tool
from utils.web_utils import fetch_web_results
from utils.llm_utils import llm_picker
from models.agent_schemas import webber_agent_schema
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, START, END


@tool
def search_tool(query: str) -> str:
    """
    What it does: 
    Performs a web search using the provided query and returns the search results
    Parameters: 
    query (str): The search query string
    Returns:
    str: The search results as a string.
    """

    result= fetch_web_results(query)
    return result

tools_list = [search_tool]

# ------------------------------- LLM -------------------------------
llm_picker_obj = llm_picker()
llm_obj = llm_picker_obj.agentic_llm()
llm_bind = llm_obj.bind_tools(tools_list)

# ------------------------------ AGENT --------------------------------
def llm_node(state: webber_agent_schema):
    # messages_input = state.messages
    messages_input = [
                SystemMessage(content="You are a web research assistant. Use the search tool to retrieve information before answering questions."),
                *state.messages
                ]
    response = llm_bind.invoke(messages_input)
    
    state.messages = messages_input + [response]
    return state

def tool_node(state: webber_agent_schema) -> webber_agent_schema:
    messages_input = state.messages
    tool_results = []
    tools_by_name = {tool.name: tool for tool in tools_list}
    tool_calls = state.messages[-1].tool_calls

    for i in tool_calls:
        tool = tools_by_name[i['name']]
        observation= tool.invoke(i['args'])
        tool_results= tool_results + [ToolMessage(content=observation, tool_call_id= i['id'])]

    state.messages = messages_input + tool_results
    return state

webber_agent_graph = StateGraph(webber_agent_schema)
webber_agent_graph.add_node("llm_node", llm_node)
webber_agent_graph.add_node("tool_node", tool_node)
webber_agent_graph.add_edge(START, "llm_node")

def is_tool_call(state: webber_agent_schema) -> bool:
    tool_calls = state.messages[-1].tool_calls
    if tool_calls:
        return "tool_node"
    else:
        return "end"

webber_agent_graph.add_conditional_edges(
    "llm_node", is_tool_call,
    {
        'tool_node': 'tool_node',
        'end': END
    }
)

webber_agent_graph.add_edge('tool_node','llm_node')
webber_agent = webber_agent_graph.compile()


if __name__ == '__main__':

    query= 'What is the latest news about NVIDIA?'

    response= webber_agent.invoke(
        {
            'messages': [HumanMessage(content=query)]
        }
    )
    print(response)