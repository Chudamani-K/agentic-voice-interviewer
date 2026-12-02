"""PDF resume text extraction.

The raw resume text is used once to extract a structured profile and is never
logged or stored (only the extracted profile is saved).
"""

import io
import logging
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger("resume_parser")

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_PAGES = 6
MIN_TEXT_CHARS = 200  # less than this usually means a scanned (image-only) PDF
MAX_TEXT_CHARS = 15_000  # keeps the extraction prompt within free-tier token limits


class ResumeParsingError(Exception):
    """The upload is not a readable text PDF resume."""


def extract_resume_text(pdf_bytes: bytes) -> str:
    if not pdf_bytes:
        raise ResumeParsingError("The file is empty.")
    if len(pdf_bytes) > MAX_FILE_BYTES:
        raise ResumeParsingError("The file is larger than 5 MB.")
    if not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise ResumeParsingError("The file is not a PDF.")
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        if len(reader.pages) > MAX_PAGES:
            raise ResumeParsingError(f"The resume has more than {MAX_PAGES} pages.")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as error:
        raise ResumeParsingError("The PDF could not be read.") from error

    text = clean_text(text)
    if len(text) < MIN_TEXT_CHARS:
        raise ResumeParsingError("Almost no text found. Scanned (image-only) PDFs are not supported.")
    logger.info("resume_parsed pages=%d chars=%d", len(reader.pages), len(text))  # sizes only, no content
    return text[:MAX_TEXT_CHARS]


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("•", "-").replace("", "-")  # bullets
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()
