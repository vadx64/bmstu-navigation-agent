import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from bmstu_navigation_agent.agent import OFF_TOPIC_ANSWER, agent_graph
from bmstu_navigation_agent.openrouter import ModelRequestError, OpenRouterSettings, classify_question


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"
SETTINGS = OpenRouterSettings("offline-test-key")


class ClassificationTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("bmstu_navigation_agent.journal.DATABASE_PATH", directory / "agent.sqlite3"))
        self.settings = self.enterContext(patch("bmstu_navigation_agent.openrouter.load_settings", return_value=SETTINGS))
        self.client = self.enterContext(patch("bmstu_navigation_agent.openrouter.ChatOpenRouter"))
        self.model = self.client.return_value
        self.model.bind_tools.return_value = self.model
        self.search = self.enterContext(patch("bmstu_navigation_agent.agent.search_knowledge", return_value=[]))

    def test_classifies_only_the_current_question(self):
        self.model.invoke.return_value = AIMessage(content="", tool_calls=[
            {"name": "record_classification", "args": {"category": "location", "room_number": "504"}, "id": "test"},
        ])

        self.assertEqual("location", classify_question("  Где аудитория 504?  "))

        self.model.invoke.assert_called_once()
        self.assertEqual("record_classification", self.model.bind_tools.call_args.kwargs["tool_choice"])
        messages = self.model.invoke.call_args.args[0]
        self.assertEqual(2, len(messages))
        self.assertEqual(("human", "Где аудитория 504?"), messages[1])

    def test_paid_nemotron_disables_reasoning_for_classification(self):
        self.settings.return_value = OpenRouterSettings("offline-test-key", model="nvidia/nemotron-3.5-lightning")
        self.model.invoke.return_value = AIMessage(content='{"category":"location"}')

        self.assertEqual("location", classify_question("Где гардероб?"))
        self.assertEqual({"enabled": False}, self.client.call_args.kwargs["reasoning"])

    def test_does_not_call_model_without_a_key(self):
        self.settings.return_value = None

        self.assertIsNone(classify_question("Где туалеты?"))

        self.model.invoke.assert_not_called()

    def test_rejects_invalid_category(self):
        self.model.invoke.return_value = AIMessage(content='{"category":"invalid"}')

        with self.assertRaises(ModelRequestError):
            classify_question("Где туалеты?")

    def test_graph_skips_search_for_off_topic_questions(self):
        self.model.invoke.return_value = AIMessage(content='```json\n{"category":"off_topic"}\n```')
        question = "Какая столица у Франции?"

        result = agent_graph.invoke({"question": question})

        self.assertEqual({"question": question, "category": "off_topic", "answer": OFF_TOPIC_ANSWER}, result)
        self.search.assert_not_called()
        self.model.invoke.assert_called_once()

    def test_streamlit_displays_number_for_a_complaint(self):
        self.model.invoke.return_value = AIMessage(content='{"category":"complaint"}')
        app = AppTest.from_file(str(APP)).run()
        with patch("bmstu_navigation_agent.agent.enqueue_handoff", return_value=42) as enqueue:
            app.chat_input[0].set_value("На карте ошибка").run()

        self.assertFalse(app.exception)
        self.assertIn("№ 42", app.markdown[-1].value)
        self.assertEqual(("complaint", None), enqueue.call_args.args)
        self.assertEqual("complaint", enqueue.call_args.kwargs["request_journal"].category)
        self.search.assert_not_called()
        self.model.invoke.assert_called_once()

    def test_rejects_invalid_tool_arguments(self):
        self.model.invoke.return_value = AIMessage(content="", invalid_tool_calls=[
            {"name": "record_classification", "args": '{"category":', "id": "test", "error": "Invalid JSON"},
        ])

        with self.assertRaisesRegex(ModelRequestError, "некорректные аргументы"):
            classify_question("Где аудитория 504?")
        self.model.invoke.assert_called_once()
