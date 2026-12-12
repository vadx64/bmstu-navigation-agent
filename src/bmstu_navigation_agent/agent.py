from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from bmstu_navigation_agent.knowledge import KNOWLEDGE_BUILDING, search_knowledge
from bmstu_navigation_agent.openrouter import NO_KNOWLEDGE_ANSWER, answer_from_knowledge, classify_and_extract
from bmstu_navigation_agent.places import describe_place_search
from bmstu_navigation_agent.rooms import RoomQuery, describe_room_search


class AgentState(TypedDict):
    question: str
    category: NotRequired[str | None]
    knowledge: NotRequired[list[Document]]
    knowledge_found: NotRequired[bool]
    room: NotRequired[RoomQuery]
    building: NotRequired[str]
    answer: NotRequired[str]


def classify_request(state: AgentState) -> dict[str, str | RoomQuery | None]:
    classification = classify_and_extract(state["question"])
    if classification is None:
        return {"category": None}
    update: dict[str, str | RoomQuery | None] = {"category": classification.category}
    if classification.building:
        update["building"] = classification.building
    if classification.room is not None:
        update["room"] = classification.room
    return update


def route_request(state: AgentState) -> str:
    return "retrieve_knowledge" if state["category"] in ("location", "reference") else END


def retrieve_knowledge(state: AgentState) -> dict[str, list[Document]]:
    if state.get("building") not in (None, KNOWLEDGE_BUILDING):
        return {"knowledge": []}
    return {"knowledge": search_knowledge(state["question"])}


def answer_request(state: AgentState) -> dict[str, str | bool]:
    context = [document.page_content for document in state["knowledge"]]
    answer = answer_from_knowledge(state["question"], context)
    return {"answer": answer or NO_KNOWLEDGE_ANSWER, "knowledge_found": answer is not None}


def route_after_knowledge(state: AgentState) -> str:
    if state["knowledge_found"]:
        return END
    if "room" in state:
        return "lookup_room"
    return "lookup_place" if state["category"] == "location" else END


def lookup_room(state: AgentState) -> dict[str, str]:
    return {"answer": describe_room_search(state["room"])}


def lookup_place(state: AgentState) -> dict[str, str]:
    return {"answer": describe_place_search(state["question"], state.get("building"))}


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("classify_request", classify_request)
    graph.add_node("retrieve_knowledge", retrieve_knowledge)
    graph.add_node("answer_request", answer_request)
    graph.add_node("lookup_room", lookup_room)
    graph.add_node("lookup_place", lookup_place)
    graph.add_edge(START, "classify_request")
    graph.add_conditional_edges("classify_request", route_request, ["retrieve_knowledge", END])
    graph.add_edge("retrieve_knowledge", "answer_request")
    graph.add_conditional_edges("answer_request", route_after_knowledge, ["lookup_room", "lookup_place", END])
    graph.add_edge("lookup_room", END)
    graph.add_edge("lookup_place", END)
    return graph.compile()


agent_graph = build_graph()
agent_graph.debug = True
