import sqlite3
from contextlib import closing
from uuid import uuid4

from bmstu_navigation_agent import journal
from bmstu_navigation_agent.journal import RequestJournal

HANDOFF_REASONS = {
    "complaint": "Жалоба или сообщение об ошибке карты",
    "conflict": "Источники содержат противоречивые сведения",
    "unresolved": "После уточнения не хватило данных для ответа",
}


class HandoffQueueError(RuntimeError):
    """The local queue could not be written."""


def enqueue_handoff(
    reason: str, verified_location: str | None = None, *, request_journal: RequestJournal | None = None,
) -> int:
    description = HANDOFF_REASONS[reason]
    if verified_location:
        description = f"{description}. {verified_location}"
    try:
        case_id = request_journal.case_id if request_journal else uuid4().hex
        with journal.write_transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS handoff_queue (
                    id INTEGER PRIMARY KEY,
                    case_id TEXT NOT NULL UNIQUE,
                    reason TEXT NOT NULL,
                    description TEXT NOT NULL
                )
            """)
            row = connection.execute("""
                INSERT INTO handoff_queue (case_id, reason, description) VALUES (?, ?, ?)
                ON CONFLICT (case_id) DO NOTHING RETURNING id
            """, (case_id, reason, description)).fetchone()
            if row is None:
                row = connection.execute("SELECT id FROM handoff_queue WHERE case_id = ?", (case_id,)).fetchone()
            elif request_journal is not None:
                journal.stage_handoff(connection, request_journal)
    except (OSError, sqlite3.Error) as error:
        raise HandoffQueueError("Не удалось передать обращение дежурному. Попробуйте ещё раз позже.") from error
    if request_journal is not None:
        journal.save_events([])
    return row[0]


def main() -> None:
    if not journal.DATABASE_PATH.is_file():
        print("В очереди пока нет обращений.")
        return
    with closing(sqlite3.connect(f"{journal.DATABASE_PATH.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        table = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'handoff_queue'")
        rows = connection.execute("SELECT id, description FROM handoff_queue ORDER BY id").fetchall() if table.fetchone() else []
    if not rows:
        print("В очереди пока нет обращений.")
    for number, description in rows:
        print(f"№ {number} — {description}")


if __name__ == "__main__":
    main()
