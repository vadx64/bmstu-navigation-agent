import hashlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from openai import APIError

from bmstu_navigation_agent import openrouter
from bmstu_navigation_agent.openrouter import ModelRequestError, OpenRouterSettings


INDEX_LOCK = Lock()


class SemanticIndexError(RuntimeError):
    """A local semantic index could not be loaded or saved."""


def _load_or_build_index(
    path: Path, documents: list[Document], settings: OpenRouterSettings,
) -> InMemoryVectorStore:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.api_key,
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False,
        request_timeout=15,
        max_retries=0,
    )
    with INDEX_LOCK:
        try:
            return InMemoryVectorStore.load(str(path), embeddings)
        except (FileNotFoundError, ValueError):
            store = InMemoryVectorStore(embeddings)
            store.add_documents(documents)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as directory:
                temporary_path = Path(directory) / path.name
                store.dump(str(temporary_path))
                temporary_path.replace(path)
            return store


def search_documents(
    question: str,
    documents: list[Document],
    source_text: str,
    index_dir: Path,
    *,
    limit: int,
    filter_document: Callable[[Document], bool] | None = None,
) -> list[Document]:
    if not documents:
        return []
    settings = openrouter.load_settings()
    if settings is None:
        raise ModelRequestError("Для семантического поиска задайте ключ OPENROUTER_API_KEY.")
    fingerprint = hashlib.sha256(repr((settings.embedding_model, source_text)).encode("utf-8")).hexdigest()
    try:
        index = _load_or_build_index(index_dir / f"{fingerprint}.json", documents, settings)
        return index.similarity_search(question, k=limit, filter=filter_document)
    except APIError as error:
        raise ModelRequestError("OpenRouter не смог получить эмбеддинги для семантического поиска.") from error
    except OSError as error:
        raise SemanticIndexError("Не удалось загрузить или сохранить индекс.") from error
