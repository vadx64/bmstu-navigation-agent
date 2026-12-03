from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph


class AgentState(TypedDict):
    question: str
    answer: NotRequired[str]


def _placeholder_reply(_state: AgentState) -> dict[str, str]:
    return {"answer": "Поиск по кампусу ещё в разработке."}


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("placeholder_reply", _placeholder_reply)
    graph.add_edge(START, "placeholder_reply")
    graph.add_edge("placeholder_reply", END)
    return graph.compile()
