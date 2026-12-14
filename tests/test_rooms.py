import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from bmstu_navigation_agent.agent import agent_graph
from bmstu_navigation_agent.openrouter import OpenRouterSettings
from bmstu_navigation_agent.rooms import RoomQuery, find_rooms


PROJECT = Path(__file__).resolve().parents[1]


def model_message(**payload):
    return AIMessage(content=json.dumps(payload))


class RoomSearchTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("bmstu_navigation_agent.journal.DATABASE_PATH", directory / "agent.sqlite3"))
        settings = OpenRouterSettings("offline-test-key")
        self.enterContext(patch("bmstu_navigation_agent.openrouter.load_settings", return_value=settings))
        self.model = self.enterContext(patch("bmstu_navigation_agent.openrouter.ChatOpenRouter")).return_value
        self.model.bind_tools.return_value = self.model
        self.knowledge = self.enterContext(patch("bmstu_navigation_agent.agent.search_knowledge", return_value=[
            Document(page_content="Вопрос: Как дойти до 501ю?\nОтвет: Поднимитесь на 5-й этаж южного крыла ГУК."),
        ]))

    def test_chat_falls_back_to_the_map_after_the_knowledge_base(self):
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="0504", building="ГУК", wing=None),
            model_message(status="not_found", answer=None),
        ]
        question = "Как пройти к аудитории 504?"
        app = AppTest.from_file(str(PROJECT / "streamlit_app.py")).run()
        app.chat_input[0].set_value(question).run()

        self.assertFalse(app.exception)
        self.assertIn("Аудитория 504", app.markdown[-1].value)
        self.assertIn("УЛК, этаж 5", app.markdown[-1].value)
        self.assertIn("план PDF, с. 7", app.markdown[-1].value)
        self.knowledge.assert_called_once_with(question)
        self.assertEqual(2, self.model.invoke.call_count)

    def test_chat_uses_explicit_building_and_ignores_null_wing(self):
        self.model.invoke.return_value = model_message(category="location", room_number="0504", building="УЛК", wing="none")
        app = AppTest.from_file(str(PROJECT / "streamlit_app.py")).run()
        app.chat_input[0].set_value("Как пройти к аудитории 504 в УЛК?").run()

        self.assertFalse(app.exception)
        self.assertIn("Аудитория 504", app.markdown[-1].value)
        self.assertIn("УЛК, этаж 5", app.markdown[-1].value)
        self.assertNotIn("none", app.markdown[-1].value)
        self.knowledge.assert_not_called()
        self.model.invoke.assert_called_once()

    def test_chat_preserves_leading_zeros_from_the_question(self):
        self.model.invoke.return_value = model_message(category="location", room_number=1, building="УЛК")

        result = agent_graph.invoke({"question": "Где аудитория 001 в учебно-лабораторном корпусе?"})

        self.assertEqual(RoomQuery("001", "УЛК"), result["room"])
        self.assertIn("Аудитория 001", result["answer"])
        self.assertIn("этаж 1а", result["answer"])
        self.model.invoke.assert_called_once()

    def test_ambiguous_room_and_explicit_building(self):
        self.knowledge.return_value = []
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="501", building=None, wing=None),
            model_message(category="location", room_number="501", building="УЛК", wing=None),
        ]

        ambiguous = agent_graph.invoke({"question": "Аудитория 501"})["answer"]
        specific = agent_graph.invoke({"question": "501 в УЛК"})["answer"]

        self.assertIn("ГУК, южное крыло, этаж 5", ambiguous)
        self.assertIn("УЛК, этаж 5", ambiguous)
        self.assertIn("Уточните", ambiguous)
        self.assertIn("УЛК, этаж 5", specific)
        self.assertNotIn("ГУК", specific)
        self.knowledge.assert_called_once_with("Аудитория 501")
        self.assertEqual(2, self.model.invoke.call_count)

    def test_confirmed_knowledge_answer_takes_priority(self):
        answer = "Поднимитесь на пятый этаж южного крыла ГУК."
        self.model.invoke.side_effect = [
            model_message(category="location", room_number="501ю", building="ГУК", wing=None),
            model_message(status="answered", answer=answer),
        ]

        with patch("bmstu_navigation_agent.agent.describe_room_search") as lookup:
            result = agent_graph.invoke({"question": "Как дойти до 501ю в ГУК?"})

        self.assertEqual(answer, result["answer"])
        self.knowledge.assert_called_once_with("Как дойти до 501ю в ГУК?")
        lookup.assert_not_called()

    def test_room_numbers_and_location_filters_are_exact(self):
        self.assertEqual("1а", find_rooms(RoomQuery("001", "УЛК"))[0].floor)
        self.assertEqual([], find_rooms(RoomQuery("1", "УЛК")))
        self.assertEqual([], find_rooms(RoomQuery("504", "ГУК")))
        self.assertEqual([], find_rooms(RoomQuery("504л", "УЛК")))
        self.assertEqual("5", find_rooms(RoomQuery("506А", "УЛК"))[0].floor)
        self.assertEqual("3", find_rooms(RoomQuery("341Г", "ГУК"))[0].floor)
        self.assertEqual(1, len(find_rooms(RoomQuery("501", "ГУК", "южное"))))
        self.assertEqual([], find_rooms(RoomQuery("501", "ГУК", "северное")))

    def test_merges_two_sources_for_the_same_room(self):
        matches = find_rooms(RoomQuery("323", "ГУК"))

        self.assertEqual(1, len(matches))
        self.assertIn("план PDF, с. 2", matches[0].sources)
        self.assertTrue(any("официальная схема" in source for source in matches[0].sources))
