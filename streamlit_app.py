from uuid import uuid4

import streamlit as st

from bmstu_navigation_agent.agent import AgentState, run_request
from bmstu_navigation_agent.handoff import HandoffQueueError
from bmstu_navigation_agent.journal import (JournalError, JournalHasher,
                                            export_csv, read_events, summarize)
from bmstu_navigation_agent.knowledge import (KnowledgeBaseError,
                                              read_knowledge_source)
from bmstu_navigation_agent.openrouter import load_settings
from bmstu_navigation_agent.places import PlaceIndexError
from bmstu_navigation_agent.request_policy import redact_sensitive
from bmstu_navigation_agent.rooms import RoomIndexError

CATEGORY_LABELS = {
    "location": "Поиск места",
    "reference": "Справочный вопрос",
    "complaint": "Жалоба",
    "off_topic": "Вне темы",
}
ACTIVITY_LABELS = {
    "received": "Получение вопроса",
    "classified": "Классификация",
    "knowledge_retrieved": "Поиск в базе знаний",
    "knowledge_checked": "Проверка ответа по базе",
    "room_checked": "Проверка аудитории",
    "place_checked": "Проверка места",
    "clarification_requested": "Запрос уточнения",
    "clarification_received": "Получение уточнения",
    "answered": "Ответ",
    "refused": "Отказ",
    "handoff": "Передача дежурному",
    "model_error": "Сбой модели",
    "answered_model_error": "Ответ из базы при сбое модели",
    "error": "Ошибка обработки",
}
SETUP_MESSAGE = "Поиск через модель можно включить, задав `OPENROUTER_API_KEY` в файле `.env`."


def reset_dialog() -> None:
    st.session_state.classification_messages = []
    st.session_state.pop("pending_request", None)
    st.session_state.pop("clarification_to_send", None)
    st.session_state.pop("show_report", None)


def submit_clarification() -> None:
    settings = load_settings()
    st.session_state.clarification_to_send = redact_sensitive(
        st.session_state.clarification_text.strip(), settings.api_key if settings else "",
    )
    st.session_state.clarification_text = ""


def show_journal_report() -> None:
    st.subheader("Сводка по журналу")
    try:
        events = read_events()
    except JournalError as error:
        st.error(str(error))
        return
    if not events:
        st.info("В журнале пока нет обращений.")
        return

    report = summarize(events)
    st.markdown(f"Обращений **{report.cases_by_category.total()}**, передано дежурному **{report.handoffs_by_category.total()}**.")
    table = ["| Категория | Обращений | Передано |", "| --- | ---: | ---: |"]
    for category, count in sorted(report.cases_by_category.items()):
        label = CATEGORY_LABELS.get(category, "Не определена")
        table.append(f"| {label} | {count} | {report.handoffs_by_category[category]} |")
    st.markdown("\n".join(table))
    if transition := report.slowest_transition:
        before = ACTIVITY_LABELS.get(transition.previous, transition.previous)
        after = ACTIVITY_LABELS.get(transition.following, transition.following)
        st.markdown(f"Самый долгий переход в среднем — «{before} → {after}». "
                    f"Среднее время **{transition.average_seconds:.2f} с** по {transition.count} замерам.")
    st.download_button("Скачать журнал CSV", data=export_csv(events), file_name="journal.csv", mime="text/csv")


def show_knowledge_source(source_id: str, api_key: str) -> None:
    st.button("К чату", on_click=st.query_params.clear)
    try:
        entry = read_knowledge_source(source_id, api_key)
    except KnowledgeBaseError as error:
        st.error(str(error))
        return
    if entry is None:
        st.info("Запись базы знаний не найдена. Возможно, база была обновлена.")
        return
    st.subheader(entry.question)
    st.caption("База знаний навигатора · knowledge_base.md")
    st.markdown(entry.answer) 


def main() -> None:
    st.set_page_config(page_title="Навигатор по кампусу МГТУ", page_icon="🧭")
    st.title("Навигатор по кампусу МГТУ")
    settings = load_settings()
    api_key = settings.api_key if settings else ""
    if source_id := st.query_params.get("source"):
        show_knowledge_source(source_id, api_key)
        return

    st.caption("Ответы по базе знаний и поиск мест основного кампуса. Не указывайте личные данные.")
    if settings is None:
        st.info(SETUP_MESSAGE)

    history = st.session_state.setdefault("classification_messages", [])
    placeholder = "Задайте вопрос о кампусе или введите /report"
    prompt = st.chat_input(placeholder, max_chars=700)
    question = redact_sensitive((prompt or "").strip(), api_key)
    pending_request = st.session_state.get("pending_request")
    clarification = st.session_state.pop("clarification_to_send", "")
    request: AgentState | None = None
    if question.casefold() == "/report":
        st.session_state.show_report = True
    elif question:
        request = {"question": question}
        case_id = uuid4().hex
        st.session_state.pop("pending_request", None)
    elif clarification and pending_request:
        case_id, pending_question = pending_request
        request = {"question": pending_question, "clarification": clarification}

    if request is not None:
        try:
            result = run_request(request, case_id)
            category = result["category"]
            answer = result.get("answer") or CATEGORY_LABELS.get(category, SETUP_MESSAGE)
            if result.get("needs_clarification"):
                st.session_state.pending_request = (case_id, request["question"])
            elif not result.get("model_failed") or result.get("knowledge_found"):
                st.session_state.pop("pending_request", None)
        except (JournalError, HandoffQueueError, KnowledgeBaseError, PlaceIndexError, RoomIndexError) as error:
            answer = str(error)
        history.extend([
            ("user", request.get("clarification", request["question"])),
            ("assistant", redact_sensitive(answer, api_key)),
        ])

    st.button("Новый диалог", on_click=reset_dialog, disabled=not (history or st.session_state.get("show_report")))

    for role, message in history:
        with st.chat_message(role):
            if role == "user":
                st.text(message)
            else:
                st.markdown(message)

    if st.session_state.get("pending_request") and settings is not None:
        with st.form("clarification", clear_on_submit=True):
            st.text_input("Добавьте детали к предыдущему вопросу", key="clarification_text", max_chars=700)
            st.form_submit_button("Отправить уточнение", on_click=submit_clarification)

    if st.session_state.get("show_report"):
        show_journal_report()


if __name__ == "__main__":
    main()
