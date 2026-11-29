"""Read a file or directory into page-aware documents with layout blocks."""

from pathlib import Path

from rag_pipeline.extract.pdf_layout import extract_pdf_pages
from rag_pipeline.types import Block, Document, Page

_SUPPORTED = {".pdf", ".txt", ".md"}


def extract_documents(source: Path, images_dir: Path | None = None) -> list[Document]:
    """Load source files while keeping page numbers and layout blocks."""
    source = source.resolve()
    images_dir = (images_dir or Path("data/images")).resolve()

    if source.is_file():
        return [_load_file(source, images_dir)]
    if not source.is_dir():
        raise FileNotFoundError(f"source not found: {source}")

    documents: list[Document] = []
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix.lower() in _SUPPORTED:
            documents.append(_load_file(path, images_dir))
    return documents


def _load_file(path: Path, images_dir: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = extract_pdf_pages(path, images_dir=images_dir)
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8").strip()
        pages = (
            (
                Page(
                    number=1,
                    blocks=(Block(kind="text", page=1, text=text, bbox=None),),
                ),
            )
            if text
            else ()
        )
    else:
        raise ValueError(f"unsupported file type: {path}")

    if not pages:
        raise ValueError(f"no extractable content in {path}")

    return Document(
        id=path.stem,
        source=str(path),
        file_name=path.name,
        pages=pages,
    )
