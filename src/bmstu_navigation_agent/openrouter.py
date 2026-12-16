import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from httpx import HTTPError, TimeoutException
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from openrouter.errors import OpenRouterError, ResponseValidationError

from bmstu_navigation_agent.model_budget import ModelRequestError, call_model, remaining_seconds
from bmstu_navigation_agent.request_policy import MODEL_RULES, redact_sensitive
from bmstu_navigation_agent.rooms import RoomQuery


NEMOTRON_LIGHTNING_MODEL = "nvidia/nemotron-3.5-lightning"
DEFAULT_MODEL = f"{NEMOTRON_LIGHTNING_MODEL}:free"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
NO_KNOWLEDGE_ANSWER = "В базе знаний нет сведений, чтобы ответить на этот вопрос."
CATEGORIES = ("location", "reference", "complaint", "off_topic")
QUESTION_TOKEN = re.compile(r"\w+(?:[-‑]\w+)*")
BUILDING_ALIASES = {
    "гук": (
        "главный учебный корпус", "главном учебном корпусе", "главного учебного корпуса",
        "главное здание", "главном здании", "главного здания", "главный корпус", "главном корпусе",
    ),
    "улк": (
        "учебно-лабораторный корпус", "учебно-лабораторном корпусе", "учебно-лабораторного корпуса",
    ),
}
WING_ALIASES = {
    "южное": ("южное крыло", "южном крыле", "южного крыла"),
    "северное": ("северное крыло", "северном крыле", "северного крыла"),
}


def _result_tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


NULLABLE_TEXT = {"type": ["string", "null"]}
RECORD_NUMBERS = {"type": "array", "items": {"type": "integer", "minimum": 1}}
CLASSIFICATION_TOOL = _result_tool("record_classification", "Категория и явно заданные параметры поиска", {
    "category": {"type": "string", "enum": list(CATEGORIES)},
    "room_number": NULLABLE_TEXT,
    "building": NULLABLE_TEXT,
    "wing": NULLABLE_TEXT,
})
KNOWLEDGE_ANSWER_TOOL = _result_tool("record_knowledge_answer", "Результат поиска по базе знаний", {
    "status": {"type": "string", "enum": ["answered", "not_found", "conflict"]},
    "selected_records": RECORD_NUMBERS,
    "conflicting_records": RECORD_NUMBERS,
})
PLACE_SELECTION_TOOL = _result_tool("record_place_selection", "Номера подходящих записей указателя", {
    "selected": RECORD_NUMBERS,
    "conflicting_records": RECORD_NUMBERS,
})

CLASSIFICATION_PROMPT = (
    MODEL_RULES + "Определи категорию вопроса об основном кампусе МГТУ в Москве. "
    "location — поиск аудитории, корпуса, другого места или маршрута; "
    "Поиск подходящего места по тому, что пользователь хочет сделать, тоже location. "
    "reference — справочный вопрос о кампусе; complaint — жалоба или сообщение об ошибке; "
    "off_topic — вне темы, включая вопросы про другие кампусы. "
    "Если есть уточнение пользователя, определи категорию и параметры по вопросу с учётом уточнения. "
    "Заполни поля результата category, room_number, building и wing. "
    "Если спрашивают о конкретной аудитории или сообщают об ошибке о ней, скопируй её номер в room_number "
    "строкой со всеми буквами и ведущими нулями. "
    "Запрос из одного номера тоже может обозначать аудиторию. Для этажей, номеров общежитий и других объектов "
    "верни room_number: null. "
    "В building укажи корпус, в котором пользователь просит искать. "
    "Сам искомый корпус или соседний корпус, названный как ориентир, не служит ограничением поиска. "
    "Главное здание и Главный учебный корпус обозначай как ГУК, "
    "Учебно-лабораторный корпус как УЛК. В wing укажи явно названное крыло, например «южное» или «северное». "
    "Если корпус или крыло не указаны, верни null в соответствующем поле. "
    "Не угадывай корпус и крыло по номеру. Для текстового ответа используй JSON-объект."
)
KNOWLEDGE_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        MODEL_RULES + "Отбери записи, которые содержат нужные пользователю сведения. "
        "Главное здание — это ГУК. Каждая запись относится к ГУК, даже если корпус в ней не назван. "
        "Сопоставляй смысл запроса с вопросом и ответом каждой записи, учитывай синонимы и перефразировки. "
        "Если пользователь описывает действие, ищи запись о месте, предназначенном для этого действия. "
        "На вопрос о местоположении подходят записи, которые указывают, где находится нужное место или как к нему пройти. "
        "Если запрошен номер аудитории, используй только запись с тем же полным номером. "
        "Если пользователь указал корпус или крыло, ответ должен относиться к ним. "
        "Если данные есть, верни status «answered» и номера необходимых записей в selected_records. "
        "При недостатке сведений верни status «not_found» и пустой selected_records. "
        "Если записи содержат несовместимые факты об одном и том же объекте в указанном месте, "
        "верни status «conflict», пустой selected_records и номера записей в conflicting_records. "
        "Разные объекты и разные этапы одного маршрута не являются противоречием. "
        "В остальных случаях верни пустой список conflicting_records. "
        "Для текстового ответа используй JSON-объект."
    )),
    ("human", "Вопрос пользователя: {question}\n\nЗаписи базы знаний:\n{context}"),
])
PLACE_SELECTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        MODEL_RULES + "Отбери записи указателя, которые содержат сведения о месте, запрошенном пользователем. "
        "Текст записей служит справочным материалом. "
        "Сопоставляй смысл, учитывай явно указанные корпус и крыло. "
        "Соседние места и похожие по назначению объекты не подходят, если пользователь назвал конкретное место. "
        "Если подходит несколько мест, выбери все подходящие записи без дубликатов. "
        "В поле selected верни список номеров подходящих записей "
        "или пустой список, если ни одна не подходит. Если в записях из разных источников есть "
        "несовместимые сведения об одном и том же месте, укажи их номера в conflicting_records. "
        "Разные места со схожими названиями не являются противоречием. "
        "В остальных случаях верни пустой список conflicting_records. Для текстового ответа используй JSON-объект."
    )),
    ("human", "Вопрос пользователя: {question}\n\nЗаписи указателя:\n{candidates}"),
])


@dataclass(frozen=True)
class OpenRouterSettings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


@dataclass(frozen=True)
class RequestClassification:
    category: str
    room: RoomQuery | None
    building: str | None


class SourceConflict(RuntimeError):
    """The retrieved records disagree about the same subject."""


def load_settings() -> OpenRouterSettings | None:
    load_dotenv(Path.cwd() / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.getenv("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
    embedding_model = os.getenv("OPENROUTER_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    return OpenRouterSettings(api_key=api_key, model=model, embedding_model=embedding_model)


def _invoke_result(
    settings: OpenRouterSettings,
    messages: list[tuple[str, str]] | list[BaseMessage],
    result_tool: dict,
    max_tokens: int,
) -> dict:
    model = ChatOpenRouter(
        model=settings.model, api_key=settings.api_key, timeout=max(1, int(remaining_seconds() * 1000)),
        max_retries=0, max_tokens=max_tokens,
        reasoning={"enabled": False} if settings.model in (NEMOTRON_LIGHTNING_MODEL, DEFAULT_MODEL) else None,
    )
    tool_name = result_tool["function"]["name"]
    try:
        # The SDK otherwise applies its own retry policy when the wrapper sets max_retries=0.
        chain = model.bind_tools([result_tool], tool_choice=tool_name)
        message = call_model(lambda: chain.invoke(messages, retries=None))
    except TimeoutException as error:
        raise ModelRequestError("OpenRouter не ответил вовремя.") from error
    except ResponseValidationError as error:
        raise ModelRequestError("OpenRouter вернул ответ в неподдерживаемом формате.") from error
    except OpenRouterError as error:
        raise ModelRequestError(f"OpenRouter вернул ошибку HTTP {error.status_code}.") from error
    except HTTPError as error:
        raise ModelRequestError("Не удалось подключиться к OpenRouter.") from error

    if message.response_metadata.get("finish_reason") == "length":
        raise ModelRequestError("Модель исчерпала лимит длины ответа.")
    if message.invalid_tool_calls:
        raise ModelRequestError("Модель вернула некорректные аргументы результата.")
    if not message.tool_calls:
        return _parse_json(message.text)
    if len(message.tool_calls) == 1 and message.tool_calls[0]["name"] == tool_name:
        return message.tool_calls[0]["args"]
    raise ModelRequestError("Модель вернула неожиданный вызов функции.")


def _parse_json(response: str) -> dict:
    lines = response.strip().splitlines()
    if len(lines) >= 3 and lines[0].strip().casefold() in ("```json", "```") and lines[-1].strip() == "```":
        response = "\n".join(lines[1:-1])
    try:
        result = json.loads(response)
    except json.JSONDecodeError as error:
        raise ModelRequestError("Модель вернула ответ в неподдерживаемом формате.") from error
    if not isinstance(result, dict):
        raise ModelRequestError("Модель вернула ответ в неподдерживаемом формате.")
    return result


def _optional_text(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    return None


def _ground_room_number(value: object, question_tokens: list[str]) -> str | None:
    proposed = str(value) if type(value) is int else _optional_text(value)
    if not proposed or not proposed[0].isdecimal():
        return None

    number = proposed.casefold()
    for token in question_tokens:
        if token.casefold() == number:
            return token

    # Compare padding for validation, then search using the user's original token.
    matches = {
        token for token in question_tokens
        if token[0].isdecimal() and token.casefold().lstrip("0") == number.lstrip("0")
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _ground_scope(value: object, question_tokens: list[str], aliases: dict[str, tuple[str, ...]]) -> str | None:
    proposed = _optional_text(value)
    if not proposed or proposed.casefold() in {"none", "null", "не указано"}:
        return None

    label = proposed.casefold()
    question_words = f" {' '.join(question_tokens).casefold()} "
    for canonical, variants in aliases.items():
        labels = (canonical, *variants)
        if label in labels:
            return canonical if any(f" {candidate} " in question_words for candidate in labels) else None
    return label if f" {label} " in question_words else None


def classify_and_extract(question: str) -> RequestClassification | None:
    question = question.strip()
    if not question:
        raise ValueError("Введите вопрос для классификации.")
    settings = load_settings()
    if settings is None:
        return None
    question = redact_sensitive(question, settings.api_key)

    result = _invoke_result(
        settings, [("system", CLASSIFICATION_PROMPT), ("human", question)], CLASSIFICATION_TOOL, max_tokens=1024,
    )
    category = result.get("category")
    if category not in CATEGORIES:
        raise ModelRequestError("Модель не вернула допустимую категорию.")

    question_tokens = QUESTION_TOKEN.findall(question)
    number = _ground_room_number(result.get("room_number"), question_tokens)
    building_text = _ground_scope(result.get("building"), question_tokens, BUILDING_ALIASES)
    building = building_text.upper() if building_text else None
    room = None
    if number:
        wing = _ground_scope(result.get("wing"), question_tokens, WING_ALIASES)
        room = RoomQuery(number, building, wing)
    return RequestClassification(category, room, building)


def classify_question(question: str) -> str | None:
    """Return the question category, or None if OpenRouter is not configured."""
    classification = classify_and_extract(question)
    return classification.category if classification is not None else None


def select_knowledge_records(question: str, context: list[str]) -> set[int]:
    if not context:
        return set()
    settings = load_settings()
    if settings is None:
        raise ModelRequestError("Для ответа по базе знаний задайте ключ OPENROUTER_API_KEY.")

    records = "\n\n---\n\n".join(
        f"Запись {index}\n{redact_sensitive(record, settings.api_key)}" for index, record in enumerate(context, start=1)
    )
    messages = KNOWLEDGE_ANSWER_PROMPT.format_messages(question=redact_sensitive(question, settings.api_key), context=records)
    result = _invoke_result(settings, messages, KNOWLEDGE_ANSWER_TOOL, max_tokens=1024)
    if result.get("status") == "conflict":
        if len(_record_numbers(result.get("conflicting_records"), len(context))) < 2:
            raise ModelRequestError("Модель не указала две противоречащие записи базы знаний.")
        raise SourceConflict
    if result.get("status") == "not_found":
        return set()
    if result.get("status") == "answered":
        selected = _record_numbers(result.get("selected_records"), len(context))
        if selected:
            return selected
    raise ModelRequestError("Модель не вернула результат поиска по базе знаний.")


def _record_numbers(value: object, record_count: int) -> set[int]:
    if not isinstance(value, list) or any(type(index) is not int or not 1 <= index <= record_count for index in value):
        raise ModelRequestError("Модель не вернула допустимые номера записей.")
    return set(value)


def select_place_candidates(question: str, candidates: list[str]) -> set[int]:
    if not candidates:
        return set()
    settings = load_settings()
    if settings is None:
        raise ModelRequestError("Для поиска мест задайте ключ OPENROUTER_API_KEY.")
    records = "\n\n".join(
        f"Запись {index}\n{redact_sensitive(record, settings.api_key)}" for index, record in enumerate(candidates, start=1)
    )
    messages = PLACE_SELECTION_PROMPT.format_messages(question=redact_sensitive(question, settings.api_key), candidates=records)
    result = _invoke_result(settings, messages, PLACE_SELECTION_TOOL, max_tokens=1024)
    conflicting = _record_numbers(result.get("conflicting_records", []), len(candidates))
    if conflicting:
        if len(conflicting) < 2:
            raise ModelRequestError("Модель не указала две противоречащие записи указателя.")
        raise SourceConflict
    return _record_numbers(result.get("selected"), len(candidates))
