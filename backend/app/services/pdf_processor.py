
import fitz
from hashlib import sha256
import re
from collections.abc import Mapping, Sequence
from typing import TypedDict


class ExtractedPage(TypedDict):
    page_number: int
    text: str


class ExtractedChunk(TypedDict):
    chunk_index: int
    page_number: int
    content: str


def extract_text_from_pdf(file_bytes: bytes) -> list[ExtractedPage]:
    """
    Extract text from every page of a PDF.
    Returns page-wise text.
    """

    pages: list[ExtractedPage] = []

    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            # Clean unnecessary spaces and blank lines
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = text.strip()

            if text:
                pages.append({
                    "page_number": page_number,
                    "text": text
                })

    if not pages:
        raise ValueError(
            "No extractable text found. The PDF may be scanned or empty."
        )

    return pages


def hash_extracted_content(
    pages: Sequence[Mapping[str, object]],
) -> str:
    normalized_text = "\n".join(
        re.sub(r"\s+", " ", str(page.get("text") or "")).strip().casefold()
        for page in pages
    )
    if not normalized_text.strip():
        raise ValueError("Cannot hash a document with no extracted text.")
    return sha256(normalized_text.encode("utf-8")).hexdigest()


def create_chunks(
    pages: Sequence[Mapping[str, object]],
    chunk_size: int = 1000,
    overlap: int = 200
) -> list[ExtractedChunk]:
    """
    Split page text into overlapping character-based chunks.
    """

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    chunks: list[ExtractedChunk] = []
    chunk_id = 0

    for page in pages:

        text = page.get("text")
        page_number = page.get("page_number")
        if not isinstance(text, str) or not isinstance(page_number, int):
            raise ValueError("Each page requires text and a page number.")
        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_index": chunk_id,
                    "page_number": page_number,
                    "content": chunk_text
                })
                chunk_id += 1

            if end == len(text):
                break

            start = end - overlap

    return chunks
