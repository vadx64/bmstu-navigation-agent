import streamlit as st

from bmstu_navigation_agent.agent import agent_graph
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


def main() -> None:
    st.set_page_config(page_title="Навигатор по кампусу МГТУ", page_icon="🧭")
    st.title("Навигатор по кампусу МГТУ")
    st.caption("Ответы по базе знаний и поиск мест основного кампуса")
    configured = load_settings() is not None
    if not configured:
        st.info(SETUP_MESSAGE)

    history = st.session_state.setdefault("classification_messages", [])
    prompt = st.chat_input("Задайте вопрос о кампусе", max_chars=700, disabled=not configured)
    if prompt and (question := prompt.strip()):
        try:
            result = agent_graph.invoke({"question": question})
            category = result["category"]
            answer = result.get("answer") or CATEGORY_LABELS.get(category, SETUP_MESSAGE)
        except (KnowledgeBaseError, ModelRequestError, PlaceIndexError, RoomIndexError) as error:
            answer = str(error)
        history.extend([("user", question), ("assistant", answer)])

    st.button("Новый диалог", on_click=reset_dialog, disabled=not history)

    for role, message in history:
        with st.chat_message(role):
            if role == "user":
                st.text(message)
            else:
                st.markdown(message)


if __name__ == "__main__":
    main()
