import csv
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from bmstu_navigation_agent import journal
from bmstu_navigation_agent.agent import MODEL_UNAVAILABLE, run_request
from bmstu_navigation_agent.handoff import HandoffQueueError
from bmstu_navigation_agent.journal import Event
from bmstu_navigation_agent.openrouter import ModelRequestError, RequestClassification


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class JournalTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = directory / "agent.sqlite3"
        self.enterContext(patch.object(journal, "DATABASE_PATH", self.path))

    def test_success_refusal_and_model_failure_are_logged_without_user_text(self):
        with (
            patch("bmstu_navigation_agent.agent.classify_and_extract", side_effect=[
                RequestClassification("reference", None, None),
                RequestClassification("off_topic", None, None),
                ModelRequestError("Ошибка подключения к модели"),
            ]),
            patch("bmstu_navigation_agent.agent.search_knowledge", return_value=[
                Document(page_content="Вопрос: Где гардероб?\nОтвет: Гардероб в вестибюле.")
            ]),
            patch("bmstu_navigation_agent.agent.select_knowledge_records", return_value={1}),
        ):
            run_request({"question": "Справка. Мой email student@example.com"}, "answered")
            run_request({"question": "Какая столица у Франции?"}, "refused")
            failed = run_request({"question": "Где туалеты?"}, "failed")

        self.assertEqual(MODEL_UNAVAILABLE, failed["answer"])

        events = journal.read_events()
        self.assertEqual([
            "received", "classified", "knowledge_retrieved", "knowledge_checked", "answered",
            "received", "classified", "refused", "received", "model_error",
        ], [event.activity for event in events])
        self.assertEqual(["reference", "off_topic", "unknown"], [events[index].category for index in (4, 7, 9)])
        output = journal.export_csv(events).decode("utf-8-sig")
        self.assertNotIn("student@example.com", output)
        reader = csv.DictReader(StringIO(output))
        self.assertEqual(["case_id", "activity", "timestamp", "category"], reader.fieldnames)
        self.assertEqual(len(events), len(list(reader)))

    def test_handoff_and_journal_roll_back_together(self):
        append_events = journal.append_events

        def fail_handoff(connection, events):
            if events[-1].activity == "handoff":
                raise sqlite3.OperationalError("test")
            append_events(connection, events)

        with (
            patch.object(journal, "append_events", side_effect=fail_handoff),
            patch("bmstu_navigation_agent.agent.classify_and_extract", return_value=RequestClassification("complaint", None, None)),
        ):
            with self.assertRaises(HandoffQueueError):
                run_request({"question": "На карте ошибка"}, "complaint")

        self.assertEqual(["received", "classified", "error"], [event.activity for event in journal.read_events()])
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'handoff_queue'").fetchone())

    def test_concurrent_and_retried_handoffs_keep_distinct_cases(self):
        def complain(case_id):
            return run_request({"question": "На карте ошибка"}, case_id)["handoff_number"]

        with patch("bmstu_navigation_agent.agent.classify_and_extract", return_value=RequestClassification("complaint", None, None)):
            with ThreadPoolExecutor(max_workers=4) as workers:
                numbers = list(workers.map(complain, [f"case-{index}" for index in range(12)]))
            retry_number = complain("case-0")

        events = journal.read_events()
        self.assertEqual(12, len(set(numbers)))
        self.assertEqual(numbers[0], retry_number)
        self.assertEqual(36, len(events))
        self.assertEqual({"complaint": 12}, dict(journal.summarize(events).handoffs_by_category))

    def test_report_combines_legacy_events_and_counts_cases_instead_of_steps(self):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TABLE events (
                    case_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                    category TEXT NOT NULL, activity TEXT NOT NULL
                )
            """)
            connection.execute("INSERT INTO events VALUES ('old', '2026-12-01T10:00:00+00:00', 'location', 'handoff')")
        journal.save_events([
            Event("first", "received", "2026-12-14T10:00:00+00:00", "unknown"),
            Event("second", "received", "2026-12-14T10:00:01+00:00", "unknown"),
            Event("first", "classified", "2026-12-14T10:00:02+00:00", "location"),
            Event("second", "classified", "2026-12-14T10:00:05+00:00", "reference"),
            Event("second", "answered", "2026-12-14T10:00:06+00:00", "reference"),
            Event("first", "handoff", "2026-12-14T10:00:11+00:00", "location"),
        ])

        report = journal.summarize(journal.read_events())
        self.assertEqual({"location": 2, "reference": 1}, dict(report.cases_by_category))
        self.assertEqual({"location": 2}, dict(report.handoffs_by_category))
        self.assertEqual(journal.Transition("classified", "handoff", 9.0, 1), report.slowest_transition)

    def test_report_command_works_without_a_model_key_and_does_not_log_itself(self):
        journal.save_events([Event("old", "handoff", "2026-12-14T10:00:00+00:00", "complaint")])
        with patch("bmstu_navigation_agent.openrouter.load_settings", return_value=None):
            app = AppTest.from_file(str(APP)).run()
            app.chat_input[0].set_value("/report").run()

        self.assertFalse(app.exception)
        self.assertEqual("Сводка по журналу", app.subheader[0].value)
        self.assertIn("Обращений **1**, передано дежурному **1**.", [item.value for item in app.markdown])
        self.assertEqual(1, len(journal.read_events()))
