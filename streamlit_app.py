import streamlit as st

from bmstu_navigation_agent.agent import AgentState, agent_graph
from bmstu_navigation_agent.handoff import HandoffQueueError
from bmstu_navigation_agent.knowledge import KnowledgeBaseError
from bmstu_navigation_agent.openrouter import ModelRequestError, load_settings
from bmstu_navigation_agent.places import PlaceIndexError
from bmstu_navigation_agent.rooms import RoomIndexError


CATEGORY_LABELS = {
    "location": "Поиск места",
    "reference": "Справочный вопрос",
    "complaint": "Жалоба",
    "off_topic": "Вне темы",
}
SETUP_MESSAGE = "Для работы навигатора задайте ключ `OPENROUTER_API_KEY` в файле `.env`."


def reset_dialog() -> None:
    st.session_state.classification_messages = []
    st.session_state.pop("pending_question", None)
    st.session_state.pop("clarification_to_send", None)


def submit_clarification() -> None:
    st.session_state.clarification_to_send = st.session_state.clarification_text.strip()


def main() -> None:
    st.set_page_config(page_title="Навигатор по кампусу МГТУ", page_icon="🧭")
    st.title("Навигатор по кампусу МГТУ")
    st.caption("Ответы по базе знаний и поиск мест основного кампуса")
    configured = load_settings() is not None
    if not configured:
        st.info(SETUP_MESSAGE)

    history = st.session_state.setdefault("classification_messages", [])
    prompt = st.chat_input("Задайте вопрос о кампусе", max_chars=700, disabled=not configured)
    question = (prompt or "").strip()
    pending_question = st.session_state.get("pending_question")
    clarification = st.session_state.pop("clarification_to_send", "")
    request: AgentState | None = None
    if question:
        request = {"question": question}
        st.session_state.pop("pending_question", None)
    elif clarification and pending_question:
        request = {"question": pending_question, "clarification": clarification}

    if request is not None:
        try:
            result = agent_graph.invoke(request)
            category = result["category"]
            answer = result.get("answer") or CATEGORY_LABELS.get(category, SETUP_MESSAGE)
            if result.get("needs_clarification"):
                st.session_state.pending_question = request["question"]
            else:
                st.session_state.pop("pending_question", None)
        except (HandoffQueueError, KnowledgeBaseError, ModelRequestError, PlaceIndexError, RoomIndexError) as error:
            answer = str(error)
        history.extend([("user", request.get("clarification", request["question"])), ("assistant", answer)])

    st.button("Новый диалог", on_click=reset_dialog, disabled=not history)

    for role, message in history:
        with st.chat_message(role):
            if role == "user":
                st.text(message)
            else:
                st.markdown(message)

    if st.session_state.get("pending_question") and configured:
        with st.form("clarification", clear_on_submit=True):
            st.text_input("Добавьте детали к предыдущему вопросу", key="clarification_text", max_chars=700)
            st.form_submit_button("Отправить уточнение", on_click=submit_clarification)


if __name__ == "__main__":
    main()
