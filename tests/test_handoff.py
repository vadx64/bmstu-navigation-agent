import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from bmstu_navigation_agent import handoff, journal
from bmstu_navigation_agent.agent import OFF_TOPIC_ANSWER, agent_graph
from bmstu_navigation_agent.openrouter import OpenRouterSettings
from bmstu_navigation_agent.rooms import Room


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def model_message(**payload):
    return AIMessage(content=json.dumps(payload))


class HandoffTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.queue_path = directory / "agent.sqlite3"
        self.enterContext(patch.object(journal, "DATABASE_PATH", self.queue_path))
        self.enterContext(patch("bmstu_navigation_agent.openrouter.load_settings", return_value=OpenRouterSettings("test")))
        self.model = self.enterContext(patch("bmstu_navigation_agent.openrouter.ChatOpenRouter")).return_value
        self.model.bind_tools.return_value = self.model
        self.knowledge = self.enterContext(patch("bmstu_navigation_agent.agent.search_knowledge", return_value=[]))

    def queue_records(self):
        if not self.queue_path.is_file():
            return []
        with closing(sqlite3.connect(self.queue_path)) as connection:
            table = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'handoff_queue'")
            if table.fetchone() is None:
                return []
            return connection.execute("SELECT id, reason, description FROM handoff_queue ORDER BY id").fetchall()

    def test_complaint_appends_to_existing_queue_without_personal_details(self):
        with closing(sqlite3.connect(self.queue_path)) as connection, connection:
            connection.execute("""
                CREATE TABLE handoff_queue (
                    id INTEGER PRIMARY KEY, case_id TEXT NOT NULL UNIQUE,
                    reason TEXT NOT NULL, description TEXT NOT NULL
                )
            """)
            connection.execute("INSERT INTO handoff_queue VALUES (12, 'old', 'unresolved', 'Предыдущее обращение')")
        self.model.invoke.return_value = model_message(category="complaint")
        app = AppTest.from_file(str(APP)).run()
        app.chat_input[0].set_value("На карте ошибка. Мой email student@example.com").run()
        app.run()

        self.assertFalse(app.exception)
        self.assertIn("№ 13", app.markdown[-1].value)
        self.assertEqual([
            (12, "unresolved", "Предыдущее обращение"),
            (13, "complaint", handoff.HANDOFF_REASONS["complaint"]),
        ], self.queue_records())

    def test_conflicting_floors_are_forwarded_even_with_a_knowledge_answer(self):
        self.knowledge.return_value = [Document(page_content="Вопрос: Где 323?\nОтвет: На третьем этаже.")]
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="323", building="ГУК"),
            model_message(status="answered", selected_records=[1]),
        ]
        matches = [Room("ГУК", None, "3", sources=["план PDF"]), Room("ГУК", None, "4", sources=["официальная схема"])]
        with patch("bmstu_navigation_agent.agent.find_rooms", return_value=matches):
            result = agent_graph.invoke({"question": "Где аудитория 323 в ГУК?"})

        self.assertEqual("conflict", result["handoff_reason"])
        self.assertIn("№ 1", result["answer"])
        self.assertEqual([(1, "conflict", f'{handoff.HANDOFF_REASONS["conflict"]}. Аудитория 323, ГУК')], self.queue_records())

    def test_knowledge_conflict_uses_retrieved_record_numbers(self):
        self.knowledge.return_value = [
            Document(page_content="Вопрос: Когда открывается библиотека?\nОтвет: В 9:00."),
            Document(page_content="Вопрос: Когда открывается библиотека?\nОтвет: В 10:00."),
        ]
        self.model.invoke.side_effect = [
            model_message(category="reference"),
            model_message(status="conflict", selected_records=[], conflicting_records=[1, 2]),
        ]
        result = agent_graph.invoke({"question": "Когда открывается библиотека?"})

        self.assertEqual("conflict", result["handoff_reason"])
        self.assertEqual([(1, "conflict", handoff.HANDOFF_REASONS["conflict"])], self.queue_records())

    def test_conflicting_place_records_are_forwarded(self):
        places = [
            Document(page_content="Столовая на втором этаже", metadata={"source": "план PDF"}),
            Document(page_content="Столовая на третьем этаже", metadata={"source": "официальная схема"}),
        ]
        self.model.invoke.side_effect = [
            model_message(category="location"),
            model_message(selected=[], conflicting_records=[1, 2]),
        ]
        with patch("bmstu_navigation_agent.places.search_places", return_value=places):
            result = agent_graph.invoke({"question": "Где столовая?"})

        self.assertEqual("conflict", result["handoff_reason"])
        self.assertIn("официальная схема", self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual([(1, "conflict", handoff.HANDOFF_REASONS["conflict"])], self.queue_records())

    def test_ambiguity_is_forwarded_only_after_an_unsuccessful_clarification(self):
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="501"),
            model_message(category="location", room_number="501"),
        ]
        app = AppTest.from_file(str(APP)).run()
        app.chat_input[0].set_value("Где аудитория 501?").run()

        self.assertEqual([], self.queue_records())
        self.assertIn("несколько совпадений", app.markdown[-1].value)
        app.text_input[0].set_value("Корпус не помню")
        app.button(key="FormSubmitter:clarification-Отправить уточнение").click().run()

        self.assertFalse(app.exception)
        self.assertIn("№ 1", app.markdown[-1].value)
        self.assertFalse(app.text_input)
        self.assertEqual([
            (1, "unresolved", f'{handoff.HANDOFF_REASONS["unresolved"]}. Аудитория 501'),
        ], self.queue_records())
        events = journal.read_events()
        self.assertEqual(1, len({event["case_id"] for event in events}))
        self.assertEqual([
            "received", "classified", "knowledge_retrieved", "knowledge_checked", "room_checked",
            "clarification_requested", "clarification_received", "classified", "knowledge_retrieved",
            "knowledge_checked", "room_checked", "handoff",
        ], [event["activity"] for event in events])
        with closing(sqlite3.connect(self.queue_path)) as connection:
            self.assertEqual((events[0]["case_id"],), connection.execute("SELECT case_id FROM handoff_queue").fetchone())

    def test_clarification_can_resolve_the_original_room_number(self):
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="501"),
            model_message(category="location", room_number="501", building="УЛК"),
        ]
        app = AppTest.from_file(str(APP)).run()
        app.chat_input[0].set_value("Где аудитория 501?").run()
        app.text_input[0].set_value("в УЛК")
        app.button(key="FormSubmitter:clarification-Отправить уточнение").click().run()

        self.assertFalse(app.exception)
        self.assertIn("Аудитория 501", app.markdown[-1].value)
        self.assertIn("УЛК, этаж 5", app.markdown[-1].value)
        self.assertEqual([], self.queue_records())

    def test_new_question_does_not_use_unresolved_context(self):
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="501"),
            model_message(category="off_topic"),
        ]
        app = AppTest.from_file(str(APP)).run()
        app.chat_input[0].set_value("Где аудитория 501?").run()
        app.chat_input[0].set_value("Какая столица у Франции?").run()

        self.assertFalse(app.exception)
        self.assertEqual(OFF_TOPIC_ANSWER, app.markdown[-1].value)
        self.assertFalse(app.text_input)
        self.assertEqual([], self.queue_records())
        self.assertEqual(("human", "Какая столица у Франции?"), self.model.invoke.call_args.args[0][-1])

    def test_queue_write_failure_does_not_confirm_handoff(self):
        self.queue_path.mkdir()
        self.model.invoke.return_value = model_message(category="complaint")
        app = AppTest.from_file(str(APP)).run()
        app.chat_input[0].set_value("На карте ошибка").run()

        self.assertFalse(app.exception)
        self.assertIn("Не удалось передать обращение", app.markdown[-1].value)
        self.assertNotIn("№", app.markdown[-1].value)
