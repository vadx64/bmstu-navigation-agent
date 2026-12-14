import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4


QUEUE_PATH = Path(".runtime/agent.sqlite3")
HANDOFF_REASONS = {
    "complaint": "Жалоба или сообщение об ошибке карты",
    "conflict": "Источники содержат противоречивые сведения",
    "unresolved": "После уточнения не хватило данных для ответа",
}


class HandoffQueueError(RuntimeError):
    """The local queue could not be written."""


def enqueue_handoff(reason: str, verified_location: str | None = None) -> int:
    description = HANDOFF_REASONS[reason]
    if verified_location:
        description = f"{description}. {verified_location}"
    try:
        QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(QUEUE_PATH)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS handoff_queue (
                    id INTEGER PRIMARY KEY,
                    case_id TEXT NOT NULL UNIQUE,
                    reason TEXT NOT NULL,
                    description TEXT NOT NULL
                )
            """)
            cursor = connection.execute(
                "INSERT INTO handoff_queue (case_id, reason, description) VALUES (?, ?, ?)",
                (uuid4().hex, reason, description),
            )
            return cursor.lastrowid
    except (OSError, sqlite3.Error) as error:
        raise HandoffQueueError("Не удалось передать обращение дежурному. Попробуйте ещё раз позже.") from error


def main() -> None:
    if not QUEUE_PATH.is_file():
        print("В очереди пока нет обращений.")
        return
    with closing(sqlite3.connect(f"{QUEUE_PATH.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        table = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'handoff_queue'")
        rows = connection.execute("SELECT id, description FROM handoff_queue ORDER BY id").fetchall() if table.fetchone() else []
    if not rows:
        print("В очереди пока нет обращений.")
    for number, description in rows:
        print(f"№ {number} — {description}")


if __name__ == "__main__":
    main()
