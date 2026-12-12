import re
from pathlib import Path

from langchain_core.documents import Document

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


def search_knowledge(question: str) -> list[Document]:
    try:
        text = KNOWLEDGE_PATH.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError) as error:
        raise KnowledgeBaseError("Не удалось прочитать файл базы знаний.") from error

    try:
        return search_documents(question, parse_knowledge(text), text, INDEX_DIR, limit=CONTEXT_LIMIT)
    except SemanticIndexError as error:
        raise KnowledgeBaseError("Не удалось загрузить или сохранить индекс базы знаний.") from error
