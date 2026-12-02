"""Structure-aware chunking.

Rules:
1. A chunk never crosses a section boundary (sections come from headings).
2. Very short sections are merged into the following section of the same page,
   so we do not create tiny chunks with no context.
3. A long section is split on paragraph/line boundaries into pieces of about
   `chunk_size` characters, with `chunk_overlap` characters repeated between
   neighbouring pieces so a sentence on the boundary is not lost.
4. Every chunk starts with its heading path ("Page > Section > Subsection"),
   which gives the embedding model context about where the text comes from.

Chunk size and overlap are measured in characters (simple and model-independent).
They are configurable and were compared in the retrieval evaluation.
"""

import hashlib
import re

from backend.knowledge_base.loaders import load_concept_catalogue
from backend.schemas import DocumentSection, LoadedDocument

MIN_SECTION_CHARS = 200


def chunk_document(document: LoadedDocument, chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Return chunks as {"id", "text", "metadata"} dicts ready for ChromaDB."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    for section in merge_short_sections(document.sections):
        heading = " > ".join(section.heading_path)
        for piece in split_text(section.text, chunk_size, chunk_overlap):
            text = f"{heading}\n\n{piece}"
            chunk_index = len(chunks)
            chunks.append(
                {
                    # stable id: same page + position + content -> same id
                    "id": hashlib.sha1(f"{document.url}|{chunk_index}|{text}".encode()).hexdigest(),
                    "text": text,
                    "metadata": {
                        "topic": document.topic,
                        "subtopic": document.title,
                        "concept": assign_concept(document.topic, section),
                        "source_url": document.url,
                        "section_title": heading,
                        "chunk_index": chunk_index,
                    },
                }
            )
    return chunks


def merge_short_sections(sections: list[DocumentSection]) -> list[DocumentSection]:
    """Merge sections shorter than MIN_SECTION_CHARS into the next section."""
    merged: list[DocumentSection] = []
    pending: list[str] = []  # short sections waiting to be prepended to the next one
    for position, section in enumerate(sections):
        is_last = position == len(sections) - 1
        if len(section.text) < MIN_SECTION_CHARS and not is_last:
            # keep the short section's own heading inside the text so it is not lost
            pending.append(f"{section.heading_path[-1]}: {section.text}")
            continue
        text = "\n\n".join(pending + [section.text])
        merged.append(DocumentSection(heading_path=section.heading_path, text=text))
        pending = []
    return merged


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into ~chunk_size pieces on line boundaries, with overlap."""
    if len(text) <= chunk_size:
        return [text]

    # Break into units no longer than chunk_size: lines first, then words for very long lines.
    units = []
    for line in text.split("\n"):
        while len(line) > chunk_size:
            cut = line.rfind(" ", 0, chunk_size)
            cut = cut if cut > 0 else chunk_size
            units.append(line[:cut])
            line = line[cut:].lstrip()
        units.append(line)

    pieces, current = [], ""
    for unit in units:
        candidate = f"{current}\n{unit}" if current else unit
        if len(candidate) > chunk_size and current:
            pieces.append(current.strip())
            current = f"{_tail(current, chunk_overlap)}\n{unit}"
        else:
            current = candidate
    if current.strip():
        pieces.append(current.strip())
    return pieces


def _tail(text: str, length: int) -> str:
    """Last `length` characters of text, starting at a word boundary."""
    if length <= 0:
        return ""
    tail = text[-length:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < len(tail) // 2 else tail


def assign_concept(topic: str, section: DocumentSection) -> str:
    """Tag a section with the catalogue concept whose aliases match it best.

    Heading matches count much more than body matches. Returns "general" when
    nothing matches.
    """
    concepts = load_concept_catalogue().get(topic, [])
    heading = " ".join(section.heading_path).lower()
    body = section.text.lower()
    best_name, best_score = "general", 0
    for concept in concepts:
        score = 0
        for alias in concept["aliases"]:
            alias = alias.lower()
            if alias in heading:
                score += 5
            score += min(len(re.findall(re.escape(alias), body)), 5)
        if score > best_score:
            best_name, best_score = concept["name"], score
    return best_name
