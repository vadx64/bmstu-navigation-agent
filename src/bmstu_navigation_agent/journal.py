import csv
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import NamedTuple


DATABASE_PATH = Path(".runtime/agent.sqlite3")
UNKNOWN_CATEGORY = "unknown"


class JournalError(RuntimeError):
    """The event journal could not be read or written."""


class Event(NamedTuple):
    case_id: str
    activity: str
    timestamp: str
    category: str


@dataclass
class RequestJournal:
    case_id: str
    category: str = UNKNOWN_CATEGORY
    events: list[Event] = field(default_factory=list)

    def event(self, activity: str) -> Event:
        return Event(self.case_id, activity, datetime.now(UTC).isoformat(timespec="milliseconds"), self.category)

    def record(self, activity: str) -> None:
        self.events.append(self.event(activity))


def append_events(connection: sqlite3.Connection, events: list[Event]) -> None:
    """Append events inside the caller's transaction."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS journal_events (
            id INTEGER PRIMARY KEY,
            case_id TEXT NOT NULL,
            activity TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            category TEXT NOT NULL
        )
    """)
    # F6 (самостоятельная работа): подключить хэш-цепочку в точке записи журнала.
    connection.executemany(
        "INSERT INTO journal_events (case_id, activity, timestamp, category) VALUES (?, ?, ?, ?)",
        events,
    )


@contextmanager
def write_transaction() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE_PATH, autocommit=sqlite3.LEGACY_TRANSACTION_CONTROL)) as connection, connection:
        # Reserve the writer before checking tables or reading rows in this transaction.
        connection.execute("BEGIN IMMEDIATE")
        yield connection


def save_events(events: list[Event]) -> None:
    try:
        with write_transaction() as connection:
            append_events(connection, events)
    except (OSError, sqlite3.Error) as error:
        raise JournalError("Не удалось записать события в журнал.") from error


def read_events() -> list[Event]:
    try:
        uri = f"{DATABASE_PATH.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, autocommit=False)) as connection:
            tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            rows = []
            if "events" in tables:
                rows.extend(connection.execute("SELECT case_id, activity, timestamp, category FROM events ORDER BY rowid"))
            if "journal_events" in tables:
                rows.extend(connection.execute("SELECT case_id, activity, timestamp, category FROM journal_events ORDER BY id"))
            return [Event(*row) for row in rows]
    except (OSError, sqlite3.Error) as error:
        if not DATABASE_PATH.exists():
            return []
        raise JournalError("Не удалось прочитать журнал событий.") from error


@dataclass(frozen=True)
class Transition:
    previous: str
    following: str
    average_seconds: float
    count: int


@dataclass(frozen=True)
class JournalReport:
    cases_by_category: Counter[str]
    handoffs_by_category: Counter[str]
    slowest_transition: Transition | None


def summarize(events: list[Event]) -> JournalReport:
    categories: dict[str, str] = {}
    handoffs: set[str] = set()
    previous: dict[str, tuple[str, datetime]] = {}
    totals: defaultdict[tuple[str, str], float] = defaultdict(float)
    counts: Counter[tuple[str, str]] = Counter()
    for event in events:
        if event.category != UNKNOWN_CATEGORY or event.case_id not in categories:
            categories[event.case_id] = event.category
        if event.activity == "handoff":
            handoffs.add(event.case_id)
        timestamp = datetime.fromisoformat(event.timestamp)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        if event.case_id in previous:
            activity, start = previous[event.case_id]
            seconds = (timestamp - start).total_seconds()
            if seconds >= 0:
                pair = (activity, event.activity)
                totals[pair] += seconds
                counts[pair] += 1
        previous[event.case_id] = (event.activity, timestamp)

    transitions = (
        Transition(before, after, total / counts[before, after], counts[before, after])
        for (before, after), total in totals.items()
    )
    return JournalReport(
        Counter(categories.values()),
        Counter(categories[case_id] for case_id in handoffs),
        max(transitions, key=lambda transition: transition.average_seconds, default=None),
    )


def export_csv(events: list[Event]) -> bytes:
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(Event._fields)
    writer.writerows(events)
    return output.getvalue().encode("utf-8-sig")
