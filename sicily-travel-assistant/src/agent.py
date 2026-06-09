"""
LangGraph single-agent (track A baseline).

Flow:

    llm_node --[tools_condition]--> tools --> llm_node --> END

The LLM reasons over the conversation; if it requests the search tool, the
tools node executes it and feeds the result back; otherwise the graph ends and
the final answer is returned. This is the classic ReAct-style tool loop.

``build_agent()`` returns a compiled graph so callers (CLI, notebook, tests)
can construct it lazily after the vector store is ready.
"""

import operator
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import tools_condition

from . import config
from .tools import make_search_tool
from .vectorstore import get_vectorstore

load_dotenv()


class AgentState(TypedDict):
    """Conversation state. ``operator.add`` appends messages instead of replacing."""

    messages: Annotated[Sequence[BaseMessage], operator.add]


class ToolsExecutionNode:
    """Executes the tool calls requested in the most recent AI message."""

    def __init__(self, tools: Sequence):
        self._tools_by_name = {t.name: t for t in tools}

    def __call__(self, state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        tool_messages: list[ToolMessage] = []

        for call in getattr(last_msg, "tool_calls", []):
            tool = self._tools_by_name[call["name"]]
            result = tool.invoke(call["args"])
            tool_messages.append(
                ToolMessage(
                    content=result,
                    name=call["name"],
                    tool_call_id=call["id"],
                )
            )

        return {"messages": tool_messages}


def build_agent(vectorstore=None):
    """Wire up tools, the LLM and the LangGraph graph. Returns a compiled agent."""
    if vectorstore is None:
        vectorstore = get_vectorstore()

    retriever = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVER_K})
    tools = [make_search_tool(retriever)]

    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE
    )
    llm_with_tools = llm.bind_tools(tools)

    def llm_node(state: AgentState) -> dict:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("llm_node", llm_node)
    builder.add_node("tools", ToolsExecutionNode(tools))
    builder.add_conditional_edges("llm_node", tools_condition)
    builder.add_edge("tools", "llm_node")
    builder.set_entry_point("llm_node")

    return builder.compile()
