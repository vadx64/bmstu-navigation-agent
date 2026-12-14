import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from bmstu_navigation_agent.agent import agent_graph
from bmstu_navigation_agent.knowledge import format_knowledge_answer, parse_knowledge, search_knowledge
from bmstu_navigation_agent.openrouter import NO_KNOWLEDGE_ANSWER, OpenRouterSettings


PROJECT = Path(__file__).resolve().parents[1]
QUESTION = "Где туалеты?"
TOILET_QUESTION = "Как найти туалеты?"
IRRELEVANT_RECORD = "Где находится музей университета?"


def example_vectors(texts):
    return [
        [1.0, 0.0] if TOILET_QUESTION in text else
        [-1.0, 0.0] if IRRELEVANT_RECORD in text else
        [0.0, 1.0]
        for text in texts
    ]


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        temporary_directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("bmstu_navigation_agent.journal.DATABASE_PATH", temporary_directory / "agent.sqlite3"))
        self.knowledge_path = temporary_directory / "knowledge_base.md"
        self.knowledge_path.write_bytes((PROJECT / "knowledge_base.md").read_bytes())

        self.enterContext(patch("bmstu_navigation_agent.knowledge.KNOWLEDGE_PATH", self.knowledge_path))
        self.enterContext(patch("bmstu_navigation_agent.knowledge.INDEX_DIR", temporary_directory / "index"))
        settings = OpenRouterSettings("offline-test-key")
        self.enterContext(patch("bmstu_navigation_agent.openrouter.load_settings", return_value=settings))
        self.embedder = self.enterContext(patch("bmstu_navigation_agent.semantic_search.OpenAIEmbeddings")).return_value
        self.embedder.embed_documents.side_effect = example_vectors
        self.embedder.embed_query.return_value = [1.0, 0.0]
        self.model = self.enterContext(patch("bmstu_navigation_agent.openrouter.ChatOpenRouter")).return_value
        self.model.bind_tools.return_value = self.model

    def test_parses_plain_labels_and_multiline_answers(self):
        text = "Вопрос: Где столовая?\nОтвет: На втором этаже.\n\nВход справа.\n\nВопрос: Где буфет?\nОтвет: Рядом."

        documents = parse_knowledge(text)

        self.assertEqual(2, len(documents))
        self.assertEqual("Вопрос: Где столовая?\nОтвет: На втором этаже.\n\nВход справа.", documents[0].page_content)

    def test_search_reuses_index_and_rebuilds_it_after_an_edit(self):
        first = search_knowledge(QUESTION)
        second = search_knowledge(QUESTION)

        self.assertEqual(3, len(first))
        self.assertIn(TOILET_QUESTION, first[0].page_content)
        self.assertEqual(first, second)
        self.embedder.embed_documents.assert_called_once()
        self.assertEqual(2, self.embedder.embed_query.call_count)

        with self.knowledge_path.open("a", encoding="utf-8") as knowledge_file:
            knowledge_file.write("\n\nВопрос: Где буфет?\nОтвет: На третьем этаже.\n")
        search_knowledge(QUESTION)

        self.assertEqual(2, self.embedder.embed_documents.call_count)

    def test_chat_sends_only_retrieved_records_to_the_answer_model(self):
        self.model.invoke.side_effect = [
            AIMessage(content='{"category":"location"}'),
            AIMessage(content="", tool_calls=[
                {"name": "record_knowledge_answer", "args": {"status": "answered", "selected_records": [1]}, "id": "test"},
            ]),
        ]
        app = AppTest.from_file(str(PROJECT / "streamlit_app.py")).run()
        app.chat_input[0].set_value(QUESTION).run()

        self.assertFalse(app.exception)
        self.assertIn("1. На 1-м этаже — по обе стороны от центральной лестницы.", app.markdown[-1].value)
        self.assertIn("Источник — база знаний навигатора.", app.markdown[-1].value)
        self.assertIn(f"[«{TOILET_QUESTION}»](?source=", app.markdown[-1].value)
        self.assertEqual(1, app.markdown[-1].value.count("?source="))
        self.assertEqual(2, self.model.invoke.call_count)
        prompt = self.model.invoke.call_args.args[0][-1].content
        self.assertIn(QUESTION, prompt)
        self.assertIn(TOILET_QUESTION, prompt)
        self.assertIn("по обе стороны от центральной лестницы", prompt)
        self.assertNotIn(IRRELEVANT_RECORD, prompt)
        self.assertEqual(3, prompt.count("\nОтвет: "))

        source_id = re.search(r"\?source=([0-9a-f]+)", app.markdown[-1].value)[1]
        app.query_params["source"] = source_id
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(TOILET_QUESTION, app.subheader[-1].value)
        self.assertIn("по обе стороны от центральной лестницы", app.markdown[-1].value)
        self.assertEqual(2, self.model.invoke.call_count)

        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("?source=", app.markdown[-1].value)

    def test_empty_knowledge_does_not_request_embeddings_or_an_answer(self):
        self.knowledge_path.write_text("", encoding="utf-8")
        self.model.invoke.return_value = AIMessage(content='{"category":"reference"}')

        result = agent_graph.invoke({"question": QUESTION})

        self.assertEqual(NO_KNOWLEDGE_ANSWER, result["answer"])
        self.embedder.embed_documents.assert_not_called()
        self.embedder.embed_query.assert_not_called()
        self.model.invoke.assert_called_once()

    def test_multiple_sources_preserve_order_and_escape_markdown_in_the_title(self):
        documents = parse_knowledge(
            "Вопрос: Где гардероб?\nОтвет: В вестибюле.\n\n"
            "Вопрос: Где вход [Б]?\nОтвет: Со двора."
        )

        answer = format_knowledge_answer([documents[1], documents[0], documents[1]])

        self.assertTrue(answer.startswith("Со двора.\n\nВ вестибюле."))
        self.assertIn("Источники — база знаний навигатора.", answer)
        self.assertIn(r"[«Где вход \[Б\]?»](?source=", answer)
        self.assertEqual(2, answer.count("?source="))
