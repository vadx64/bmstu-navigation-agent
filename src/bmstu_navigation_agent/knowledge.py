import re
from pathlib import Path

from langchain_core.documents import Document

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


def find_exact_knowledge_answer(question: str) -> str | None:
    target = _normalize_question(question)
    answers = set()
    for document in parse_knowledge(_read_knowledge_text()):
        stored_question, _, answer = document.page_content.partition("\nОтвет: ")
        if _normalize_question(stored_question.removeprefix("Вопрос: ")) == target:
            answers.add(answer)
    if len(answers) == 1:
        return redact_sensitive(answers.pop())
    return None
