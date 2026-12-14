import csv
from io import StringIO
from pathlib import Path

from langchain_core.documents import Document

from bmstu_navigation_agent.openrouter import select_place_candidates
from bmstu_navigation_agent.semantic_search import SemanticIndexError, search_documents


DATA_DIR = Path(__file__).with_name("data")
INDEX_DIR = Path(".runtime/place_index")
PLACE_LIMIT = 5
NO_PLACE_ANSWER = "В указателе кампуса не нашлось подходящего места."


class PlaceIndexError(RuntimeError):
    """The campus place tables or their index could not be accessed."""


def _parse_places(text: str, *, from_pdf: bool) -> list[Document]:
    rows = csv.reader(StringIO(text), delimiter="\t")
    documents = []
    for row in rows:
        if not row or not row[0].strip() or row[0].startswith("#"):
            continue
        title, aliases, description, source, *building_column = row
        building = building_column[0].strip() if building_column else ""
        documents.append(Document(
            page_content=f"{title}\n{aliases.replace('|', ', ')}\n{description}",
            metadata={
                "title": title,
                "description": description,
                "building": building.upper(),
                "source": f"план PDF, с. {source}" if from_pdf else f"[официальная схема]({source})",
            },
        ))
    return documents


def search_places(question: str, building: str | None = None) -> list[Document]:
    try:
        pdf_text = (DATA_DIR / "pdf_places.tsv").read_text(encoding="utf-8-sig")
        site_text = (DATA_DIR / "site_places.tsv").read_text(encoding="utf-8-sig")
        documents = _parse_places(pdf_text, from_pdf=True) + _parse_places(site_text, from_pdf=False)
    except (OSError, ValueError, csv.Error) as error:
        raise PlaceIndexError("Не удалось прочитать таблицы с местами кампуса.") from error

    def matches_building(document: Document) -> bool:
        # Some rows cover several buildings and name them in the description.
        return building is None or document.metadata["building"] in ("", building)

    try:
        return search_documents(
            question, documents, repr((pdf_text, site_text)), INDEX_DIR,
            limit=PLACE_LIMIT, filter_document=matches_building,
        )
    except SemanticIndexError as error:
        raise PlaceIndexError("Не удалось загрузить или сохранить индекс мест кампуса.") from error


def describe_place_search(question: str, building: str | None = None) -> str:
    candidates = search_places(question, building)
    selected = select_place_candidates(question, [
        f"{document.page_content}\nИсточник: {document.metadata['source']}" for document in candidates
    ])
    if not selected:
        return NO_PLACE_ANSWER

    descriptions = []
    for index, document in enumerate(candidates, start=1):
        if index in selected:
            metadata = document.metadata
            descriptions.append(f"**{metadata['title']}**\n\n{metadata['description']}\n\nИсточник: {metadata['source']}.")
    return "\n\n".join(descriptions)
