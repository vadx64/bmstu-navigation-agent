from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from bmstu_navigation_agent.handoff import HANDOFF_REASONS, enqueue_handoff
from bmstu_navigation_agent.knowledge import KNOWLEDGE_BUILDING, search_knowledge
from bmstu_navigation_agent.openrouter import (
    NO_KNOWLEDGE_ANSWER,
    SourceConflict,
    answer_from_knowledge,
    classify_and_extract,
)
from bmstu_navigation_agent.places import NO_PLACE_ANSWER, describe_place_search
from bmstu_navigation_agent.rooms import RoomIndexError, RoomQuery, describe_room_search, find_rooms, has_room_source_conflict


class AgentState(TypedDict):
    question: str
    clarification: NotRequired[str]
    category: NotRequired[str | None]
    knowledge: NotRequired[list[Document]]
    knowledge_found: NotRequired[bool]
    room: NotRequired[RoomQuery]
    building: NotRequired[str]
    answer: NotRequired[str]
    needs_clarification: NotRequired[bool]
    handoff_reason: NotRequired[str]
    handoff_number: NotRequired[int]


def question_with_clarification(state: AgentState) -> str:
    question = state["question"]
    if clarification := state.get("clarification"):
        return f"{question}\nУточнение пользователя: {clarification}"
    return question


def classify_request(state: AgentState) -> dict[str, str | RoomQuery | None]:
    classification = classify_and_extract(question_with_clarification(state))
    if classification is None:
        return {"category": None}
    update: dict[str, str | RoomQuery | None] = {"category": classification.category}
    if classification.building:
        update["building"] = classification.building
    if classification.room is not None:
        update["room"] = classification.room
    return update


def route_request(state: AgentState) -> str:
    if state["category"] == "complaint":
        return "handoff_request"
    return "retrieve_knowledge" if state["category"] in ("location", "reference") else END


def retrieve_knowledge(state: AgentState) -> dict[str, list[Document]]:
    if state.get("building") not in (None, KNOWLEDGE_BUILDING):
        return {"knowledge": []}
    return {"knowledge": search_knowledge(question_with_clarification(state))}


def answer_request(state: AgentState) -> dict[str, str | bool]:
    context = [document.page_content for document in state["knowledge"]]
    try:
        answer = answer_from_knowledge(question_with_clarification(state), context)
    except SourceConflict:
        return {"handoff_reason": "conflict"}
    return {
        "answer": answer or NO_KNOWLEDGE_ANSWER,
        "knowledge_found": answer is not None,
        "needs_clarification": answer is None and state["category"] == "reference" and "room" not in state,
    }


def route_after_knowledge(state: AgentState) -> str:
    if state.get("handoff_reason"):
        return "handoff_request"
    if "room" in state:
        return "lookup_room"
    if not state["knowledge_found"] and state["category"] == "location":
        return "lookup_place"
    return route_after_lookup(state)


def lookup_room(state: AgentState) -> dict[str, str | bool]:
    query = state["room"]
    try:
        matches = find_rooms(query)
    except RoomIndexError:
        if state["knowledge_found"]:
            return {}
        raise
    if has_room_source_conflict(matches):
        return {"handoff_reason": "conflict"}
    if state["knowledge_found"]:
        return {}
    return {"answer": describe_room_search(query, matches), "needs_clarification": len(matches) != 1}


def lookup_place(state: AgentState) -> dict[str, str | bool]:
    try:
        answer = describe_place_search(question_with_clarification(state), state.get("building"))
    except SourceConflict:
        return {"handoff_reason": "conflict"}
    return {"answer": answer, "needs_clarification": answer == NO_PLACE_ANSWER}


def route_after_lookup(state: AgentState) -> str:
    if state.get("handoff_reason") or (state.get("needs_clarification") and state.get("clarification")):
        return "handoff_request"
    return END


def handoff_request(state: AgentState) -> dict[str, str | bool | int]:
    reason = state.get("handoff_reason") or ("complaint" if state["category"] == "complaint" else "unresolved")
    verified_location = None
    if query := state.get("room"):
        try:
            matches = find_rooms(query)
        except RoomIndexError:
            matches = []
        scopes = {(room.building, room.wing) for room in matches}
        if scopes:
            verified_location = f"Аудитория {query.number.casefold()}"
            if len(scopes) == 1:
                building, wing = scopes.pop()
                verified_location += f", {building}"
                if wing:
                    verified_location += f", {wing} крыло"
    number = enqueue_handoff(reason, verified_location)
    return {
        "handoff_reason": reason,
        "handoff_number": number,
        "needs_clarification": False,
        "answer": f"{HANDOFF_REASONS[reason]}. Обращение **№ {number}** добавлено в очередь дежурного.",
    }


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("classify_request", classify_request)
    graph.add_node("retrieve_knowledge", retrieve_knowledge)
    graph.add_node("answer_request", answer_request)
    graph.add_node("lookup_room", lookup_room)
    graph.add_node("lookup_place", lookup_place)
    graph.add_node("handoff_request", handoff_request)
    graph.add_edge(START, "classify_request")
    graph.add_conditional_edges("classify_request", route_request, ["retrieve_knowledge", "handoff_request", END])
    graph.add_edge("retrieve_knowledge", "answer_request")
    graph.add_conditional_edges("answer_request", route_after_knowledge, ["lookup_room", "lookup_place", "handoff_request", END])
    graph.add_conditional_edges("lookup_room", route_after_lookup, ["handoff_request", END])
    graph.add_conditional_edges("lookup_place", route_after_lookup, ["handoff_request", END])
    graph.add_edge("handoff_request", END)
    return graph.compile()


agent_graph = build_graph()
