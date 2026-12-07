import operator
import json
from typing import Annotated, Literal

import httpx
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver #add memory saver to keep conversation state for future runs
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict
from pydantic import ValidationError
from prompts import SYSTEM_PROMPT
from tools.hotel import search_hotels

load_dotenv()

search_tool = DuckDuckGoSearchRun()
tools = [search_tool, search_hotels]
tools_by_name = {tool.name: tool for tool in tools}

model = ChatOpenAI(model="gpt-4o", temperature=0)
model_with_tools = model.bind_tools(tools)


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def llm_call(state: MessagesState) -> dict:
    """Call the LLM with the current messages and available tools."""
    system_message = SystemMessage(content=SYSTEM_PROMPT)

    messages_for_model = [system_message] + state["messages"]

    assistant_message = model_with_tools.invoke(messages_for_model)

    return {"messages": [assistant_message]}


def tool_node(state: MessagesState) -> dict:
    """Execute tool calls from the last message."""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name.get(tool_call["name"])
        if tool is None:
            result.append(tool_error(tool_call["id"], "unknown_tool", "The requested tool is unavailable."))
            continue

        try:
            observation = tool.invoke(tool_call["args"])
        except ValidationError:
            result.append(tool_error(
                tool_call["id"], "invalid_arguments",
                "The tool arguments were invalid. Check the tool input requirements.",
            ))
            continue
        except (ToolException, DDGSException, httpx.HTTPError, TimeoutError):
            result.append(tool_error(tool_call["id"], "tool_unavailable", "The tool could not complete the request."))
            continue
        if isinstance(observation, dict):
            observation = json.dumps(observation)
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}


def tool_error(tool_call_id: str, error_code: str, message: str) -> ToolMessage:
    """Return an error linked to the tool request so the model can respond."""
    error = {"status": "tool_error", "error": error_code, "message": message}
    return ToolMessage(content=json.dumps(error), tool_call_id=tool_call_id, status="error")


def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
    """Determine whether to continue to tool execution or end."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    return END


def build_agent():
    graph_builder = StateGraph(MessagesState)

    graph_builder.add_node("llm_call", llm_call)
    graph_builder.add_node("tool_node", tool_node)

    graph_builder.add_edge(START, "llm_call")
    graph_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    graph_builder.add_edge("tool_node", "llm_call")

    agent = graph_builder.compile(checkpointer=MemorySaver()) #memorysaver add state
    return agent
