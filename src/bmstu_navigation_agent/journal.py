import csv
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple


DATABASE_PATH = Path(".runtime/agent.sqlite3")
TEXT_JOURNAL_VERSION = 1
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


def journal_path() -> Path:
    return DATABASE_PATH.with_name("journal.txt")


def _encode_events(events: list[Event]) -> str:
    return "".join(json.dumps(event._asdict(), ensure_ascii=False) + "\n" for event in events)


def _decode_events(text: str) -> list[Event]:
    events = []
    for number, line in enumerate(StringIO(text), start=1):
        try:
            record = json.loads(line)
            values = [record[field] for field in Event._fields]
            if not all(isinstance(value, str) for value in values):
                raise ValueError("Invalid event fields")
            event = Event(*values)
            datetime.fromisoformat(event.timestamp)
        except (KeyError, TypeError, ValueError) as error:
            raise JournalError(f"Неверный формат записи журнала в строке {number}.") from error
        events.append(event)
    return events


def append_events(path: Path, events: list[Event]) -> None:
    """Publish a complete batch while the caller holds the SQLite writer lock."""
    previous = path.read_bytes() if path.exists() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"
    # F6 (самостоятельная работа): подключить хэш-цепочку для новых записей здесь.
    batch = _encode_events(events).encode("utf-8")
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(previous)
        temporary.write(batch)
        temporary.close()
        Path(temporary.name).replace(path)


@contextmanager
def write_transaction() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE_PATH, autocommit=sqlite3.LEGACY_TRANSACTION_CONTROL)) as connection, connection:
        # Reserve the writer before checking tables or reading rows in this transaction.
        connection.execute("BEGIN IMMEDIATE")
        yield connection


def stage_handoff(connection: sqlite3.Connection, request: RequestJournal) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pending_handoff_events (
            case_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL
        )
    """)
    connection.execute(
        "INSERT INTO pending_handoff_events (case_id, payload) VALUES (?, ?)",
        (request.case_id, _encode_events([*request.events, request.event("handoff")])),
    )


def _sync_journal(connection: sqlite3.Connection) -> Path:
    path = journal_path()
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not path.exists():
        if version >= TEXT_JOURNAL_VERSION:
            raise JournalError("Файл журнала journal.txt отсутствует.")
        legacy = []
        if "events" in tables:
            legacy.extend(connection.execute("SELECT case_id, activity, timestamp, category FROM events ORDER BY rowid"))
        if "journal_events" in tables:
            legacy.extend(connection.execute("SELECT case_id, activity, timestamp, category FROM journal_events ORDER BY id"))
        append_events(path, [Event(*row) for row in legacy])
    if version < TEXT_JOURNAL_VERSION:
        connection.execute(f"PRAGMA user_version = {TEXT_JOURNAL_VERSION}")

    if "pending_handoff_events" in tables:
        pending = connection.execute("SELECT case_id, payload FROM pending_handoff_events ORDER BY rowid").fetchall()
        if pending:
            events = _decode_events(path.read_text(encoding="utf-8-sig"))
            recorded = {event.case_id for event in events if event.activity == "handoff"}
            for case_id, payload in pending:
                # A restart after publishing the file can leave the batch pending in SQLite.
                if case_id not in recorded:
                    append_events(path, _decode_events(payload))
                connection.execute("DELETE FROM pending_handoff_events WHERE case_id = ?", (case_id,))
    return path


def save_events(events: list[Event]) -> None:
    try:
        with write_transaction() as connection:
            path = _sync_journal(connection)
            if events:
                append_events(path, events)
    except (OSError, UnicodeError, sqlite3.Error) as error:
        raise JournalError("Не удалось записать события в журнал.") from error


def read_events() -> list[Event]:
    if not DATABASE_PATH.exists() and not journal_path().exists():
        return []
    try:
        with write_transaction() as connection:
            path = _sync_journal(connection)
            return _decode_events(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, sqlite3.Error) as error:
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
