"""Checking journal integrity script."""
import sys
from bmstu_navigation_agent.journal import JournalHasher, read_events

def main() -> None:
    """Entry point."""
    events = read_events()
    if not events:
        print("Журнал на содержит событий.")
        sys.exit()

    last_hash = events[-1]["hash"]
    hasher = JournalHasher(last_hash)
    result = hasher.verify(events)
    if result:
        print("Проверка целостности прошла успешно.")
    else:
        print("Выявлено нарушение целостности журнала!")

if __name__ == "__main__":
    main()