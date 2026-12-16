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
        ], [event["activity"] for event in events])
        self.assertEqual(["reference", "off_topic", "unknown"], [events[index]["category"] for index in (4, 7, 9)])
        output = journal.export_csv(events).decode("utf-8-sig")
        self.assertNotIn("student@example.com", output)
        reader = csv.DictReader(StringIO(output))
        self.assertEqual(["case_id", "activity", "timestamp", "category"], reader.fieldnames)
        self.assertEqual(events, list(reader))

    def test_handoff_rolls_back_if_staging_its_events_fails(self):
        with (
            patch.object(journal, "stage_handoff", side_effect=sqlite3.OperationalError("test")),
            patch("bmstu_navigation_agent.agent.classify_and_extract", return_value=RequestClassification("complaint", None, None)),
        ):
            with self.assertRaises(HandoffQueueError):
                run_request({"question": "На карте ошибка"}, "complaint")

        self.assertEqual(["received", "classified", "error"], [event["activity"] for event in journal.read_events()])
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'handoff_queue'").fetchone())

    def test_handoff_recovers_from_a_failed_file_write_and_can_be_retried(self):
        append_events = journal.append_events

        def fail_publication(path, events):
            if events and events[-1]["activity"] == "handoff":
                raise OSError("test")
            append_events(path, events)

        with patch("bmstu_navigation_agent.agent.classify_and_extract", return_value=RequestClassification("complaint", None, None)):
            with patch.object(journal, "append_events", side_effect=fail_publication):
                with self.assertRaises(journal.JournalError):
                    run_request({"question": "На карте ошибка"}, "complaint")

            self.assertEqual("", journal.journal_path().read_text(encoding="utf-8"))
            result = run_request({"question": "На карте ошибка"}, "complaint")

        self.assertEqual(1, result["handoff_number"])
        self.assertEqual(["received", "classified", "handoff"], [event["activity"] for event in journal.read_events()])

    def test_recovery_recognizes_an_already_published_handoff(self):
        request = journal.RequestJournal("complaint", "complaint")
        request.record("classified")
        journal.save_events([*request.events, request.event("handoff")])
        with journal.write_transaction() as connection:
            journal.stage_handoff(connection, request)

        self.assertEqual(["classified", "handoff"], [event["activity"] for event in journal.read_events()])
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(0, connection.execute("SELECT COUNT(*) FROM pending_handoff_events").fetchone()[0])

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
            connection.execute("""
                CREATE TABLE journal_events (
                    id INTEGER PRIMARY KEY, case_id TEXT, activity TEXT, timestamp TEXT, category TEXT
                )
            """)
            connection.execute("INSERT INTO journal_events VALUES (1, 'other', 'answered', '2026-12-02T10:00:00+00:00', 'reference')")
        journal.save_events([
            Event(case_id="first", activity="received", timestamp="2026-12-14T10:00:00+00:00", category="unknown"),
            Event(case_id="second", activity="received", timestamp="2026-12-14T10:00:01+00:00", category="unknown"),
            Event(case_id="first", activity="classified", timestamp="2026-12-14T10:00:02+00:00", category="location"),
            Event(case_id="second", activity="classified", timestamp="2026-12-14T10:00:05+00:00", category="reference"),
            Event(case_id="second", activity="answered", timestamp="2026-12-14T10:00:06+00:00", category="reference"),
            Event(case_id="first", activity="handoff", timestamp="2026-12-14T10:00:11+00:00", category="location"),
        ])

        report = journal.summarize(journal.read_events())
        self.assertEqual({"location": 2, "reference": 2}, dict(report.cases_by_category))
        self.assertEqual({"location": 2}, dict(report.handoffs_by_category))
        self.assertEqual(journal.Transition("classified", "handoff", 9.0, 1), report.slowest_transition)
        self.assertEqual(8, len(journal.journal_path().read_text(encoding="utf-8").splitlines()))

    def test_report_reads_a_manual_edit_and_appending_preserves_it(self):
        journal.save_events([
            Event(case_id="first", activity="answered", timestamp="2026-12-14T10:00:00+00:00", category="reference"),
        ])
        path = journal.journal_path()
        path.write_text(path.read_text(encoding="utf-8").replace('"answered"', '"handoff"'), encoding="utf-8")
        edited = path.read_bytes()
        journal.save_events([
            Event(case_id="second", activity="refused", timestamp="2026-12-14T10:00:02+00:00", category="off_topic"),
        ])

        self.assertTrue(path.read_bytes().startswith(edited))
        events = journal.read_events()
        self.assertEqual(["handoff", "refused"], [event["activity"] for event in events])
        self.assertEqual({"reference": 1}, dict(journal.summarize(events).handoffs_by_category))

    def test_malformed_json_reports_the_line_number(self):
        journal.save_events([
            Event(case_id="first", activity="answered", timestamp="2026-12-14T10:00:00+00:00", category="reference"),
        ])
        path = journal.journal_path()
        valid_line = path.read_text(encoding="utf-8")
        invalid_lines = ("{\n", valid_line.replace('"case_id"', '"unexpected"'), valid_line.replace('"first"', "42"))
        for invalid_line in invalid_lines:
            with self.subTest(invalid_line=invalid_line):
                path.write_text(valid_line + invalid_line, encoding="utf-8")
                with self.assertRaisesRegex(journal.JournalError, "в строке 2"):
                    journal.read_events()

    def test_missing_file_after_migration_is_reported(self):
        journal.save_events([
            Event(case_id="first", activity="answered", timestamp="2026-12-14T10:00:00+00:00", category="reference"),
        ])
        path = journal.journal_path()
        path.rename(path.with_name("backup.txt"))

        with self.assertRaisesRegex(journal.JournalError, r"Файл журнала journal\.txt отсутствует"):
            journal.read_events()

    def test_report_command_works_without_a_model_key_and_does_not_log_itself(self):
        journal.save_events([
            Event(case_id="old", activity="handoff", timestamp="2026-12-14T10:00:00+00:00", category="complaint"),
        ])
        with patch("bmstu_navigation_agent.openrouter.load_settings", return_value=None):
            app = AppTest.from_file(str(APP)).run()
            app.chat_input[0].set_value("/report").run()

        self.assertFalse(app.exception)
        self.assertEqual("Сводка по журналу", app.subheader[0].value)
        self.assertIn("Обращений **1**, передано дежурному **1**.", [item.value for item in app.markdown])
        self.assertEqual(1, len(journal.read_events()))
