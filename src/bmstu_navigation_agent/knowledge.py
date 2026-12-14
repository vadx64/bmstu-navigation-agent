import re
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document

from bmstu_navigation_agent import openrouter
from bmstu_navigation_agent.request_policy import redact_sensitive
from bmstu_navigation_agent.semantic_search import SemanticIndexError, search_documents


KNOWLEDGE_PATH = Path("knowledge_base.md")
KNOWLEDGE_BUILDING = "ГУК"
INDEX_DIR = Path(".runtime/knowledge_index")
CONTEXT_LIMIT = 3
QUESTION_MARKER = re.compile(r"^[ \t]*(?:\*\*)?(?:\d+\)[ \t]*)?Вопрос:(?:\*\*)?[ \t]*", re.MULTILINE)
ANSWER_MARKER = re.compile(r"^[ \t]*(?:\*\*)?Ответ:(?:\*\*)?[ \t]*", re.MULTILINE)


class KnowledgeBaseError(RuntimeError):
    """The knowledge base or its local index could not be accessed."""


@dataclass(frozen=True)
class KnowledgeEntry:
    question: str
    answer: str

    @property
    def source_id(self) -> str:
        return uuid5(NAMESPACE_URL, f"{self.question}\nОтвет: {self.answer}").hex


def parse_knowledge(text: str) -> list[Document]:
    documents = []
    for entry in QUESTION_MARKER.split(text)[1:]:
        parts = ANSWER_MARKER.split(entry, maxsplit=1)
        if len(parts) != 2:
            continue
        question, answer = (part.strip() for part in parts)
        if question and answer:
            documents.append(Document(page_content=f"Вопрос: {question}\nОтвет: {answer}"))
    return documents


def _read_knowledge_text() -> str:
    try:
        return KNOWLEDGE_PATH.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError) as error:
        raise KnowledgeBaseError("Не удалось прочитать файл базы знаний.") from error


def search_knowledge(question: str) -> list[Document]:
    text = _read_knowledge_text()
    try:
        return search_documents(question, parse_knowledge(text), text, INDEX_DIR, limit=CONTEXT_LIMIT)
    except SemanticIndexError as error:
        raise KnowledgeBaseError("Не удалось загрузить или сохранить индекс базы знаний.") from error


def _normalize_question(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split()).rstrip("?!. ")


def _knowledge_entry(document: Document, api_key: str) -> KnowledgeEntry | None:
    text = redact_sensitive(document.page_content, api_key)
    question, _, answer = text.partition("\nОтвет: ")
    if question and answer:
        return KnowledgeEntry(question.removeprefix("Вопрос: "), answer)
    return None


def read_knowledge_source(source_id: str, api_key: str = "") -> KnowledgeEntry | None:
    for document in parse_knowledge(_read_knowledge_text()):
        entry = _knowledge_entry(document, api_key)
        if entry and entry.source_id == source_id:
            return entry
    return None


def format_knowledge_answer(documents: list[Document]) -> str | None:
    if not documents:
        return None
    settings = openrouter.load_settings()
    api_key = settings.api_key if settings else ""
    entries = dict.fromkeys(
        entry for document in documents if (entry := _knowledge_entry(document, api_key)) is not None
    )
    if not entries:
        return None

    answer = "\n\n".join(dict.fromkeys(entry.answer for entry in entries))
    label = "Источник" if len(entries) == 1 else "Источники"
    links = []
    for entry in entries:
        title = re.sub(r"([\\\[\]`*_<>])", r"\\\1", " ".join(entry.question.split()))
        links.append(f"- [«{title}»](?source={entry.source_id})")
    return "\n".join([answer, "", f"{label} — база знаний навигатора.", "", *links])


def find_exact_knowledge_record(question: str) -> Document | None:
    target = _normalize_question(question)
    matches: dict[str, Document] = {}
    for document in parse_knowledge(_read_knowledge_text()):
        stored_question, _, answer = document.page_content.partition("\nОтвет: ")
        if _normalize_question(stored_question.removeprefix("Вопрос: ")) == target:
            matches.setdefault(answer, document)
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None
