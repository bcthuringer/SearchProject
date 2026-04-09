import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RawDocument:
    content: str
    metadata: dict


def load_text_file(path: Path) -> RawDocument:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return RawDocument(content=text, metadata={"source": str(path), "title": path.stem})


def load_pdf(path: Path) -> RawDocument:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        extracted = page.extract_text() or ""
        pages.append(extracted)
    full_text = "\n\n".join(pages)
    metadata = {
        "source": str(path),
        "title": path.stem,
        "page_count": len(reader.pages),
    }
    return RawDocument(content=full_text, metadata=metadata)


def load_url(url: str) -> RawDocument:
    import httpx
    from html.parser import HTMLParser

    class _TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self._parts: list[str] = []
            self._skip = False

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "nav", "footer"):
                self._skip = True

        def handle_endtag(self, tag):
            if tag in ("script", "style", "nav", "footer"):
                self._skip = False

        def handle_data(self, data):
            if not self._skip:
                stripped = data.strip()
                if stripped:
                    self._parts.append(stripped)

        def get_text(self) -> str:
            return " ".join(self._parts)

    response = httpx.get(url, follow_redirects=True, timeout=15)
    response.raise_for_status()
    parser = _TextExtractor()
    parser.feed(response.text)
    return RawDocument(content=parser.get_text(), metadata={"source": url, "title": url})


def load_source(source: str) -> RawDocument:
    """Auto-detect source type and load document."""
    if source.startswith("http://") or source.startswith("https://"):
        logger.info(f"Loading URL: {source}")
        return load_url(source)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {source}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        logger.info(f"Loading PDF: {source}")
        return load_pdf(path)
    elif suffix in (".txt", ".md", ".rst"):
        logger.info(f"Loading text file: {source}")
        return load_text_file(path)
    else:
        logger.warning(f"Unknown file type '{suffix}', attempting plain text load.")
        return load_text_file(path)


def load_directory(directory: str) -> list[RawDocument]:
    """Load all supported files from a directory."""
    supported = {".pdf", ".txt", ".md", ".rst"}
    docs = []
    for path in Path(directory).rglob("*"):
        if path.suffix.lower() in supported:
            try:
                docs.append(load_source(str(path)))
            except Exception as e:
                logger.error(f"Failed to load {path}: {e}")
    logger.info(f"Loaded {len(docs)} documents from {directory}")
    return docs
