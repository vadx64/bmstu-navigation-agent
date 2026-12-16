from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from bmstu_navigation_agent.handoff import HANDOFF_REASONS, HandoffQueueError, enqueue_handoff
from bmstu_navigation_agent.journal import UNKNOWN_CATEGORY, JournalError, RequestJournal, save_events
from bmstu_navigation_agent.knowledge import (
    KNOWLEDGE_BUILDING,
    KnowledgeBaseError,
    find_exact_knowledge_record,
    format_knowledge_answer,
    search_knowledge,
)
from bmstu_navigation_agent.model_budget import model_budget
from bmstu_navigation_agent.openrouter import (
    NO_KNOWLEDGE_ANSWER,
    QUESTION_TOKEN,
    ModelRequestError,
    SourceConflict,
    classify_and_extract,
    select_knowledge_records,
)
from bmstu_navigation_agent.places import NO_PLACE_ANSWER, PlaceIndexError, describe_place_search
from bmstu_navigation_agent.request_policy import POLICY_REFUSAL, redact_sensitive, violates_request_policy
from bmstu_navigation_agent.rooms import RoomIndexError, RoomQuery, describe_room_search, find_rooms, has_room_source_conflict


NODE_ACTIVITIES = {
    "classify_request": "classified",
    "retrieve_knowledge": "knowledge_retrieved",
    "answer_request": "knowledge_checked",
    "lookup_room": "room_checked",
    "lookup_place": "place_checked",
}
MODEL_UNAVAILABLE = "Навигатор временно недоступен. Попробуйте задать вопрос позже."
OFF_TOPIC_ANSWER = (
    "Этот вопрос выходит за рамки навигатора. Я помогаю искать аудитории, корпуса и другие места "
    "основного кампуса МГТУ в Москве, отвечаю на справочные вопросы и принимаю сообщения об ошибках карты. "
    "Например, спросите «Где аудитория 501 в УЛК?» или «Где столовая?»."
)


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
    model_failed: NotRequired[bool]


def question_with_clarification(state: AgentState) -> str:
    question = state["question"]
    if clarification := state.get("clarification"):
        return f"{question}\nУточнение пользователя: {clarification}"
    return question


def classify_request(state: AgentState) -> dict[str, str | RoomQuery | None]:
    question = question_with_clarification(state)
    if violates_request_policy(question):
        return {"category": "off_topic", "answer": POLICY_REFUSAL}
    classification = classify_and_extract(question)
    if classification is None:
        return {"category": None}
    if classification.category == "off_topic":
        return {"category": "off_topic", "answer": OFF_TOPIC_ANSWER}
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
    documents = state["knowledge"]
    if room := state.get("room"):
        number = room.number.casefold()
        documents = [
            document for document in documents
            if number in QUESTION_TOKEN.findall(document.page_content.partition("\nОтвет: ")[0].casefold())
        ]
    try:
        selected = select_knowledge_records(
            question_with_clarification(state), [document.page_content for document in documents],
        )
    except SourceConflict:
        return {"handoff_reason": "conflict"}
    answer = format_knowledge_answer([documents[index - 1] for index in sorted(selected)])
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


def handoff_request(state: AgentState, runtime: Runtime[RequestJournal]) -> dict[str, str | bool | int]:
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
    number = enqueue_handoff(reason, verified_location, request_journal=runtime.context)
    return {
        "handoff_reason": reason,
        "handoff_number": number,
        "needs_clarification": False,
        "answer": f"{HANDOFF_REASONS[reason]}. Обращение **№ {number}** добавлено в очередь дежурного.",
    }


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=RequestJournal)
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
agent_graph.debug = True


def model_fallback(result: AgentState, request_journal: RequestJournal) -> AgentState:
    request_journal.record("model_error")
    try:
        record = find_exact_knowledge_record(question_with_clarification(result))
    except KnowledgeBaseError:
        record = None
    answer = format_knowledge_answer([record]) if record else None
    if answer:
        request_journal.record("answered_model_error")
    save_events(request_journal.events)
    result.setdefault("category", None)
    result.update({
        "answer": answer or MODEL_UNAVAILABLE,
        "knowledge_found": answer is not None,
        "needs_clarification": False,
        "model_failed": True,
    })
    return result


def run_request(request: AgentState, case_id: str) -> AgentState:
    request = request.copy()
    request["question"] = redact_sensitive(request["question"])
    if "clarification" in request:
        request["clarification"] = redact_sensitive(request["clarification"])
    request_journal = RequestJournal(case_id)
    request_journal.record("clarification_received" if request.get("clarification") else "received")
    result = request.copy()
    try:
        with model_budget():
            for step in agent_graph.stream(request, context=request_journal, stream_mode="updates"):
                for node, update in step.items():
                    if update:
                        result.update(update)
                    if node == "classify_request":
                        request_journal.category = result["category"] or UNKNOWN_CATEGORY
                    if activity := NODE_ACTIVITIES.get(node):
                        request_journal.record(activity)
    except ModelRequestError:
        return model_fallback(result, request_journal)
    except (HandoffQueueError, KnowledgeBaseError, PlaceIndexError, RoomIndexError) as error:
        request_journal.record("error")
        try:
            save_events(request_journal.events)
        except JournalError as journal_error:
            raise error from journal_error
        raise

    if result["category"] is None:
        return model_fallback(result, request_journal)
    if "handoff_number" not in result:
        if result.get("needs_clarification"):
            activity = "clarification_requested"
        elif result["category"] != "off_topic" and result.get("answer"):
            activity = "answered"
        else:
            activity = "refused"
        request_journal.record(activity)
        save_events(request_journal.events)
    return result
