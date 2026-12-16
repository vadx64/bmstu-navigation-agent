import csv
import hashlib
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
from typing import TypedDict, get_type_hints

DATABASE_PATH = Path(".runtime/agent.sqlite3")
TEXT_JOURNAL_VERSION = 1
UNKNOWN_CATEGORY = "unknown"

class JournalHasher:
    def __init__(self, last_hash: str | None = None) -> None:
        self._last_hash: str = last_hash if last_hash is not None else "0" * 64

    @staticmethod
    def _compute_hash(payload: Event) -> str:
        canonical_bytes = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()

    def sign(self, event: Event) -> None:
        event["prev_hash"] = self._last_hash
        computed_hash = self._compute_hash(event)
        event["hash"] = computed_hash
        self._last_hash = computed_hash

    @classmethod
    def verify(cls, all_events: list[Event]) -> bool:
        expected_prev_hash = "0" * 64

        for event in all_events:
            if event["prev_hash"] != expected_prev_hash:
                return False

            body = {k: v for k, v in event.items() if k != "hash"}
            if cls._compute_hash(body) != event["hash"]:
                return False

            expected_prev_hash = event["hash"]

        return True


class JournalError(RuntimeError):
    """The event journal could not be read or written."""


class Event(TypedDict):
    """Represents journal event record."""
    case_id: str
    activity: str
    timestamp: str
    category: str
    prev_hash: str
    hash: str


@dataclass
class RequestJournal:
    case_id: str
    category: str = UNKNOWN_CATEGORY
    events: list[Event] = field(default_factory=list)

    def event(self, activity: str) -> Event:
        return Event(
            case_id=self.case_id,
            activity=activity,
            timestamp=datetime.now(UTC).isoformat(timespec="milliseconds"),
            category=self.category)

    def record(self, activity: str) -> None:
        self.events.append(self.event(activity))


def journal_path() -> Path:
    return DATABASE_PATH.with_name("journal.txt")


def _encode_events(events: list[Event]) -> str:
    return "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)


def _decode_events(text: str) -> list[Event]:
    events = []
    for number, line in enumerate(StringIO(text), start=1):
        try:
            record = json.loads(line)
            event = Event(
                case_id=record["case_id"],
                activity=record["activity"],
                timestamp=record["timestamp"],
                category=record["category"],
                prev_hash=record["prev_hash"],
                hash=record["hash"]
            )
            if not all(isinstance(value, str) for value in event.values()):
                raise ValueError("Invalid event fields")
            datetime.fromisoformat(event["timestamp"])
        except (KeyError, TypeError, ValueError) as error:
            raise JournalError(f"Неверный формат записи журнала в строке {number}.") from error
        events.append(event)
    return events


def append_events(path: Path, events: list[Event]) -> None:
    """Publish a complete batch while the caller holds the SQLite writer lock."""
    previous = path.read_bytes() if path.exists() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"

    tail = previous.rstrip(b"\r\n")
    last_hash = None
    if tail:
        last_record = json.loads(tail.rsplit(b"\n", 1)[-1])
        last_hash = last_record.get("hash")
        if last_hash is None:
            raise JournalError("Существующий журнал нужно перенести в формат с хэш-цепочкой.")

    hasher = JournalHasher(last_hash)
    signed_events = []
    for event in events:
        record = event.copy()
        record.pop("hash", None)
        hasher.sign(record)
        signed_events.append(record)

    batch = _encode_events(signed_events).encode("utf-8")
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


def save_events(events: list[Event]) -> None:
    try:
        if events:
            append_events(journal_path(), events)
    except (OSError, UnicodeError, sqlite3.Error) as error:
        raise JournalError("Не удалось записать события в журнал.") from error


def read_events() -> list[Event]:
    if not DATABASE_PATH.exists() and not journal_path().exists():
        return []
    try:
        return _decode_events(journal_path().read_text(encoding="utf-8-sig"))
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
        if event["category"] != UNKNOWN_CATEGORY or event["case_id"] not in categories:
            categories[event["case_id"]] = event["category"]
        if event["activity"] == "handoff":
            handoffs.add(event["case_id"])
        timestamp = datetime.fromisoformat(event["timestamp"])
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        if event["case_id"] in previous:
            activity, start = previous[event["case_id"]]
            seconds = (timestamp - start).total_seconds()
            if seconds >= 0:
                pair = (activity, event["activity"])
                totals[pair] += seconds
                counts[pair] += 1
        previous[event["case_id"]] = (event["activity"], timestamp)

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
    writer = csv.DictWriter(output, fieldnames=list(get_type_hints(Event)))
    writer.writeheader()
    writer.writerows(events)
    return output.getvalue().encode("utf-8-sig")
