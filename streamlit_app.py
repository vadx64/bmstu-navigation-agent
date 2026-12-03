import streamlit as st

from bmstu_navigation_agent.agent import build_graph


def main() -> None:
    st.set_page_config(page_title="Навигатор по кампусу МГТУ", page_icon="🧭")
    st.title("Навигатор по кампусу МГТУ")
    st.caption("Московский кампус МГТУ им. Н. Э. Баумана")

    history = st.session_state.setdefault("messages", [])
    prompt = st.chat_input("Задайте вопрос о кампусе")
    if prompt and (question := prompt.strip()):
        answer = build_graph().invoke({"question": question})["answer"]
        history.extend([("user", question), ("assistant", answer)])

    st.button("Новый диалог", on_click=history.clear, disabled=not history)

    if not history:
        with st.chat_message("assistant"):
            st.markdown(
                "Чат работает в демонстрационном режиме. "
                "Попробуйте спросить: «Как найти библиотеку?»"
            )

    for role, message in history:
        with st.chat_message(role):
            if role == "user":
                st.text(message)
            else:
                st.markdown(message)


if __name__ == "__main__":
    main()
