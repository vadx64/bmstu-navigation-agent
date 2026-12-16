"""OpenRouter integration check, run explicitly with Python."""

import unittest

from bmstu_navigation_agent.agent import agent_graph
from bmstu_navigation_agent.openrouter import NO_KNOWLEDGE_ANSWER, load_settings


class OpenRouterIntegrationTest(unittest.TestCase):
    def test_answers_a_campus_question_from_knowledge(self):
        if load_settings() is None:
            self.skipTest("Set OPENROUTER_API_KEY to run the live integration test.")

        result = agent_graph.invoke({"question": "Где туалеты?"})

        self.assertIn(result["category"], {"location", "reference"})
        self.assertTrue(any("Как найти туалеты?" in document.page_content for document in result["knowledge"]))
        self.assertTrue(result["answer"])
        self.assertNotEqual(NO_KNOWLEDGE_ANSWER, result["answer"])

    def test_finds_coatroom_from_the_activity_in_the_question(self):
        if load_settings() is None:
            self.skipTest("Set OPENROUTER_API_KEY to run the live integration test.")

        result = agent_graph.invoke({"question": "Где я могу раздеться в главном здании?"})

        self.assertTrue(result.get("knowledge_found"), result.get("answer"))
        self.assertIn("на цокольный этаж", result["answer"])
        self.assertIn("Как пройти в гардероб?", result["answer"])


if __name__ == "__main__":
    unittest.main()
