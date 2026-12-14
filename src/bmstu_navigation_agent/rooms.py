import csv
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path


DATA_DIR = Path(__file__).with_name("data")


class RoomIndexError(RuntimeError):
    """The floor plan tables could not be loaded."""


@dataclass(frozen=True)
class RoomQuery:
    number: str
    building: str | None = None
    wing: str | None = None


@dataclass
class Room:
    building: str
    wing: str | None
    floor: str
    landmarks: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    @property
    def location(self) -> str:
        parts = [self.building]
        if self.wing:
            parts.append(f"{self.wing} крыло")
        parts.append(f"этаж {self.floor}")
        return ", ".join(parts)


@cache
def _room_index() -> dict[str, list[Room]]:
    records: dict[str, dict[tuple[str, str | None, str], Room]] = {}
    try:
        for filename in ("pdf_rooms.tsv", "site_rooms.tsv"):
            with (DATA_DIR / filename).open(encoding="utf-8-sig", newline="") as table:
                rows = csv.reader(table, delimiter="\t")
                next(rows, None)
                for code, floor, source, numbers, landmark in rows:
                    building, wing = code, None
                    if code == "Ю":
                        building, wing = "ГУК", "южное"
                    elif code == "ГУК" and landmark.startswith("Северное крыло"):
                        wing = "северное"

                    reference = f"план PDF, с. {source}" if filename == "pdf_rooms.tsv" else (
                        f"[официальная схема]({source})"
                    )
                    for number in numbers.split():
                        locations = records.setdefault(number.casefold(), {})
                        room = locations.setdefault((building, wing, floor), Room(building, wing, floor))
                        if landmark and landmark not in room.landmarks:
                            room.landmarks.append(landmark)
                        if reference not in room.sources:
                            room.sources.append(reference)
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        raise RoomIndexError("Не удалось прочитать таблицы с планами аудиторий.") from error
    return {number: list(locations.values()) for number, locations in records.items()}


def find_rooms(query: RoomQuery) -> list[Room]:
    return [
        room for room in _room_index().get(query.number.casefold(), [])
        if (query.building is None or room.building == query.building)
        and (query.wing is None or room.wing == query.wing)
    ]


def has_room_source_conflict(matches: list[Room]) -> bool:
    return (
        len({(room.building, room.wing) for room in matches}) == 1
        and len({room.floor for room in matches}) > 1
        and len({source for room in matches for source in room.sources}) > 1
    )


def describe_room_search(query: RoomQuery, matches: list[Room] | None = None) -> str:
    if matches is None:
        matches = find_rooms(query)
    if not matches:
        scope = ", ".join(part for part in (query.building, f"{query.wing} крыло" if query.wing else None) if part)
        scope = f" ({scope})" if scope else ""
        return f"В указателе не найдена аудитория {query.number}{scope}. Проверьте номер и корпус."
    if len(matches) > 1:
        options = "\n".join(f"- {room.location}" for room in matches)
        example = f"{query.number} в {matches[-1].building}"
        if matches[-1].wing:
            example += f", {matches[-1].wing} крыло"
        return f"У аудитории {query.number} несколько совпадений:\n\n{options}\n\nУточните место, например «{example}»."

    room = matches[0]
    lines = [
        f"**Аудитория {query.number}** — {room.location}.",
        *room.landmarks,
        f"Источник: {' · '.join(room.sources)}.",
    ]
    return "\n\n".join(lines)
