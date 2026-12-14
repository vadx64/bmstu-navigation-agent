import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from bmstu_navigation_agent.agent import agent_graph
from bmstu_navigation_agent.openrouter import OpenRouterSettings
from bmstu_navigation_agent.places import NO_PLACE_ANSWER, search_places


PROJECT = Path(__file__).resolve().parents[1]


def model_message(name, **payload):
    return AIMessage(content="", tool_calls=[{"name": name, "args": payload, "id": "test"}])


class PlaceSearchTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("bmstu_navigation_agent.journal.DATABASE_PATH", directory / "agent.sqlite3"))
        self.enterContext(patch("bmstu_navigation_agent.places.INDEX_DIR", directory))
        self.knowledge = self.enterContext(patch("bmstu_navigation_agent.agent.search_knowledge", return_value=[]))
        settings = OpenRouterSettings("offline-test-key")
        self.enterContext(patch("bmstu_navigation_agent.openrouter.load_settings", return_value=settings))
        self.embedder = self.enterContext(
            patch("bmstu_navigation_agent.semantic_search.OpenAIEmbeddings"),
        ).return_value
        vectors = {"Столовая ГУК": [1.0, 0.0], "Буфет УЛК": [0.9, 0.1]}
        self.embedder.embed_documents.side_effect = (
            lambda texts: [vectors.get(text.splitlines()[0], [0.0, 1.0]) for text in texts]
        )
        self.embedder.embed_query.return_value = [1.0, 0.0]
        self.model = self.enterContext(patch("bmstu_navigation_agent.openrouter.ChatOpenRouter")).return_value
        self.model.bind_tools.return_value = self.model

    def test_chat_prefers_a_place_in_the_requested_building(self):
        question = "Где можно поесть в УЛК?"
        self.knowledge.return_value = [
            Document(page_content="Вопрос: Где находится столовая?\nОтвет: Столовая и кафе на втором этаже ГУК."),
        ]
        self.model.invoke.side_effect = [
            model_message("record_classification", category="location", room_number=None, building="улк"),
            model_message("record_place_selection", selected=[1]),
        ]
        app = AppTest.from_file(str(PROJECT / "streamlit_app.py")).run()
        app.chat_input[0].set_value(question).run()

        self.assertFalse(app.exception)
        self.assertIn("Буфет УЛК", app.markdown[-1].value)
        self.assertIn("253л", app.markdown[-1].value)
        self.assertIn("план PDF, с. 5", app.markdown[-1].value)
        self.assertNotIn("Столовая ГУК", self.model.invoke.call_args.args[0][-1].content)
        self.knowledge.assert_not_called()

        unfiltered = search_places("Где взять еды?")
        self.assertEqual("Столовая ГУК", unfiltered[0].metadata["title"])
        self.assertIn("[официальная схема]", unfiltered[0].metadata["source"])
        self.embedder.embed_documents.assert_called_once()

    def test_unrelated_places_can_be_rejected(self):
        self.model.invoke.side_effect = [
            model_message("record_classification", category="location", room_number=None, building=None),
            model_message("record_place_selection", selected=[]),
        ]

        result = agent_graph.invoke({"question": "Где здесь бассейн с дорожками?"})

        self.assertEqual(NO_PLACE_ANSWER, result["answer"])
