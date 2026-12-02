"""Load documentation (HTML, Markdown, PDF) into clean, heading-structured sections.

Every loader returns a LoadedDocument: page title + a list of sections, where
each section keeps its heading path (e.g. "Persistence > Checkpoints"). Keeping
the structure is what lets chunking stay inside sections and lets retrieval
results cite the exact section.
"""

import html
import io
import re
from functools import lru_cache
from pathlib import Path

import yaml
from bs4 import BeautifulSoup, Tag
from pypdf import PdfReader

from backend.schemas import DocumentSection, LoadedDocument

KNOWLEDGE_BASE_DIR = Path(__file__).parent
HEADINGS = ["h1", "h2", "h3", "h4"]
API_ENTRY_LEVEL = 5  # API entries sit below the deepest heading level we use
TEXT_BLOCKS = ["p", "li", "pre", "dt", "dd", "td", "th", "blockquote"]
MAX_HEADING_DEPTH = 4

# Where the main article lives on each documentation site (first match wins).
CONTENT_SELECTORS = [
    "article.md-content__inner",  # FastAPI (MkDocs Material)
    "article.bd-article",  # scikit-learn (PyData Sphinx theme)
    "div[role=main]",  # docs.python.org (Sphinx)
    "div.body",
    "div.prose",  # Hugging Face Learn
    "main",
    "article",
    "body",
]
# Page furniture that is not documentation content.
NOISE_SELECTORS = [
    "script", "style", "nav", "footer", "aside", "button", "svg", "form",
    "a.headerlink", ".headerlink", ".md-source-file", ".sphx-glr-download", ".copybtn",
]


def normalize_whitespace(text: str) -> str:
    text = text.replace("¶", "").replace("\xa0", " ")  # pilcrow anchors, non-breaking spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def load_html(html: str, url: str, topic: str) -> LoadedDocument:
    soup = BeautifulSoup(html, "html.parser")
    page_title = normalize_whitespace(soup.title.get_text()) if soup.title else url
    root = next((soup.select_one(selector) for selector in CONTENT_SELECTORS if soup.select_one(selector)), soup)
    for selector in NOISE_SELECTORS:
        for element in root.select(selector):
            element.decompose()

    sections: list[DocumentSection] = []
    headings: list[tuple[int, str]] = []  # stack of (level, heading text)
    buffer: list[str] = []

    def flush():
        text = normalize_whitespace("\n".join(buffer))
        if text:
            path = [heading for _, heading in headings] or [page_title]
            sections.append(DocumentSection(heading_path=path, text=text))
        buffer.clear()

    for element in root.find_all(HEADINGS + TEXT_BLOCKS):
        if element.name in HEADINGS:
            flush()
            push_heading(headings, int(element.name[1]), normalize_whitespace(element.get_text(" ")))
        elif _is_api_entry(element):
            # Python API reference: each function/class (<dt id="functools.wraps">) becomes
            # its own section, one level below the headings.
            flush()
            push_heading(headings, API_ENTRY_LEVEL, element["id"])
            buffer.append(element.get_text(" "))  # the signature itself, e.g. "functools.wraps(wrapped, ...)"
        elif not _inside_other_block(element):
            # code: keep the text exactly (notebook code is split into many <span>s)
            text = element.get_text("" if element.name == "pre" else " ")
            if element.name == "li":
                text = "- " + text
            buffer.append(text)
    flush()

    title = sections[0].heading_path[0] if sections else page_title
    return LoadedDocument(url=url, title=title, topic=topic, sections=sections)


def push_heading(headings: list[tuple[int, str]], level: int, text: str) -> None:
    """Update the heading stack: a heading closes every open heading at its level or deeper.

    Works even when levels are skipped (e.g. <h1> followed directly by <h3>).
    """
    while headings and headings[-1][0] >= level:
        headings.pop()
    headings.append((level, text))


def _is_api_entry(element: Tag) -> bool:
    """A Sphinx API signature such as <dl class="py function"><dt id="functools.wraps">."""
    parent = element.parent
    return (
        element.name == "dt" and bool(element.get("id"))
        and parent is not None and "py" in (parent.get("class") or [])
        and parent.find_parent("dd") is None  # skip methods nested inside a class entry
    )


def _inside_other_block(element: Tag) -> bool:
    """Skip blocks nested in another block (e.g. <p> inside <li>) so text is not duplicated."""
    return element.find_parent(TEXT_BLOCKS) is not None


# ---------------------------------------------------------------------------
# Markdown (LangChain docs serve .md versions of their pages)
# ---------------------------------------------------------------------------
MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
MDX_TAG_LINE = re.compile(r"^\s*</?[A-Z][A-Za-z]*[^>]*>\s*$")  # <Tip>, </CodeGroup>, <Card title="..."> ...


def _is_site_notice(line: str) -> bool:
    """LangChain .md pages start with a notice about their documentation index."""
    return line.startswith(">") and ("Documentation Index" in line or "llms.txt" in line or "discover all available pages" in line)


def load_markdown(markdown: str, url: str, topic: str) -> LoadedDocument:
    lines = markdown.splitlines()
    title = None
    if lines and lines[0].strip() == "---":  # front matter
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
        for line in lines[1:end]:
            if line.lower().startswith("title:"):
                title = line.split(":", 1)[1].strip().strip("'\"")
        lines = lines[end + 1:]

    sections: list[DocumentSection] = []
    headings: list[tuple[int, str]] = [(1, title)] if title else []  # front-matter title acts as "#"
    buffer: list[str] = []
    in_code = False

    def flush():
        text = normalize_whitespace(html.unescape("\n".join(buffer)))
        if text:
            path = [heading for _, heading in headings] or [title or url]
            sections.append(DocumentSection(heading_path=path, text=text))
        buffer.clear()

    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
            buffer.append(line)
            continue
        match = None if in_code else MD_HEADING.match(line)
        if match and len(match.group(1)) <= MAX_HEADING_DEPTH:
            flush()
            level = len(match.group(1))
            heading = html.unescape(MD_LINK.sub(r"\1", match.group(2))).strip()
            if title is None and level == 1:
                title = heading
            push_heading(headings, level, heading)
            continue
        if not in_code and (MDX_TAG_LINE.match(line) or line.startswith("import ") or _is_site_notice(line)):
            continue
        buffer.append(line if in_code else MD_LINK.sub(r"\1", line))
    flush()
    return LoadedDocument(url=url, title=title or url, topic=topic, sections=sections)


# ---------------------------------------------------------------------------
# PDF (for local documentation files, e.g. data/knowledge_base/local/<topic>/*.pdf)
# ---------------------------------------------------------------------------
def load_pdf(pdf_bytes: bytes, url: str, topic: str) -> LoadedDocument:
    """PDFs have no reliable headings, so each page becomes one section."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else None) or Path(url).stem
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = normalize_whitespace(page.extract_text() or "")
        if text:
            sections.append(DocumentSection(heading_path=[title, f"Page {number}"], text=text))
    return LoadedDocument(url=url, title=title, topic=topic, sections=sections)


# ---------------------------------------------------------------------------
# Configuration files
# ---------------------------------------------------------------------------
@lru_cache
def load_sources() -> dict:
    with open(KNOWLEDGE_BASE_DIR / "sources.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)["topics"]


@lru_cache
def load_concept_catalogue() -> dict[str, list[dict]]:
    """{topic: [{"name", "aliases", "related"}, ...]} from concepts.yaml."""
    with open(KNOWLEDGE_BASE_DIR / "concepts.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)
