"""Tests for the RAG knowledge base: loaders, chunking, catalogue, retrieval, agent integration."""

from urllib.parse import urlparse

import pytest

from backend.agents import question_agent
from backend.config import AVAILABLE_TOPICS
from backend.knowledge_base import chunking, loaders
from backend.schemas import DocumentSection, LoadedDocument
from backend.tools import knowledge_tools

OFFICIAL_DOMAINS = {
    "docs.python.org", "scikit-learn.org", "huggingface.co", "docs.langchain.com", "fastapi.tiangolo.com",
}


# ------------------------------------------------------------------ loaders
def test_html_loader_keeps_heading_structure_and_drops_navigation():
    html = """<html><head><title>Page</title></head><body>
      <nav>Menu Home About</nav>
      <div role="main">
        <h1>Generators<a class="headerlink">¶</a></h1><p>Intro text.</p>
        <h3>Passing values</h3><p>Use send().</p><ul><li>first <p>nested</p></li></ul>
        <h2>Iterators</h2><pre><span>for</span> x <span>in</span> y: pass</pre>
      </div><footer>Copyright</footer></body></html>"""
    document = loaders.load_html(html, "https://docs.python.org/x", "Python")
    paths = [" > ".join(section.heading_path) for section in document.sections]
    assert paths == ["Generators", "Generators > Passing values", "Generators > Iterators"]
    text = " ".join(section.text for section in document.sections)
    assert "Menu" not in text and "Copyright" not in text and "¶" not in text
    assert text.count("nested") == 1  # <p> inside <li> not duplicated
    assert "for x in y: pass" in document.sections[-1].text  # code spans joined exactly


def test_heading_stack_handles_skipped_levels():
    headings = []
    loaders.push_heading(headings, 1, "Page")
    loaders.push_heading(headings, 3, "A")
    loaders.push_heading(headings, 3, "B")  # sibling replaces A even though level 2 was skipped
    assert [text for _, text in headings] == ["Page", "B"]


def test_python_api_entries_become_sections():
    html = """<div role="main"><h1>functools</h1><p>Module intro.</p>
      <dl class="py function"><dt id="functools.wraps">functools.wraps(wrapped)</dt><dd><p>Copies metadata.</p></dd></dl>
      <dl class="py function"><dt id="functools.cache">functools.cache(f)</dt><dd><p>Unbounded cache.</p></dd></dl></div>"""
    document = loaders.load_html(html, "https://docs.python.org/f", "Python")
    assert [section.heading_path for section in document.sections] == [
        ["functools"], ["functools", "functools.wraps"], ["functools", "functools.cache"]]


def test_markdown_loader():
    markdown = """---
title: Persistence
---
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.langchain.com/llms.txt

Intro about [checkpointers](https://example.com).

<Tip>
Tip text stays.
</Tip>

## Threads
```python
# this is a comment, not a heading
graph.invoke(x)
```
### Checkpoints &amp; state
Details.
"""
    document = loaders.load_markdown(markdown, "https://docs.langchain.com/p", "LangChain and LangGraph")
    assert document.title == "Persistence"
    assert [section.heading_path for section in document.sections] == [
        ["Persistence"], ["Persistence", "Threads"], ["Persistence", "Threads", "Checkpoints & state"]]
    first = document.sections[0].text
    assert "Documentation Index" not in first and "<Tip>" not in first
    assert "Intro about checkpointers." in first and "Tip text stays." in first
    assert "# this is a comment" in document.sections[1].text


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 144]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    pdf, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj".encode() + body + b"endobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    pdf += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF".encode()
    return pdf


def test_pdf_loader_makes_one_section_per_page():
    document = loaders.load_pdf(_minimal_pdf("Embeddings map text to vectors"), "local:RAG/notes.pdf", "RAG")
    assert len(document.sections) == 1
    assert "Embeddings map text to vectors" in document.sections[0].text
    assert document.sections[0].heading_path[-1] == "Page 1"


# ------------------------------------------------------------------ chunking
def test_split_text_respects_size_and_overlaps():
    text = "\n".join(f"Sentence number {i} about retrieval and chunking." for i in range(60))
    pieces = chunking.split_text(text, chunk_size=300, chunk_overlap=60)
    assert len(pieces) > 1
    assert all(len(piece) <= 300 + 60 + 60 for piece in pieces)
    for previous, current in zip(pieces, pieces[1:]):
        assert previous[-20:].split()[-1] in current  # overlap carries the end of the previous piece


def test_chunks_stay_inside_sections_and_carry_metadata():
    document = LoadedDocument(
        url="https://docs.langchain.com/x", title="Interrupts", topic="LangChain and LangGraph",
        sections=[
            DocumentSection(heading_path=["Interrupts", "Short"], text="Tiny intro."),
            DocumentSection(heading_path=["Interrupts", "Resuming interrupts"], text="Resume with Command. " * 80),
        ],
    )
    chunks = chunking.chunk_document(document, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 3
    assert all(chunk["text"].startswith("Interrupts > Resuming interrupts\n\n") for chunk in chunks)
    assert "Short: Tiny intro." in chunks[0]["text"]  # short section merged, its heading kept
    metadata = chunks[0]["metadata"]
    assert metadata["concept"] == "Interrupts and human-in-the-loop"
    assert set(metadata) == {"topic", "subtopic", "concept", "source_url", "section_title", "chunk_index"}
    assert all(value is not None for value in metadata.values())
    assert len({chunk["id"] for chunk in chunks}) == len(chunks)


def test_overlap_must_be_smaller_than_chunk_size():
    document = LoadedDocument(url="u", title="t", topic="RAG", sections=[DocumentSection(heading_path=["t"], text="x")])
    with pytest.raises(ValueError):
        chunking.chunk_document(document, chunk_size=100, chunk_overlap=100)


# ------------------------------------------------------------------ catalogue and sources
def test_concept_catalogue_covers_every_topic():
    catalogue = loaders.load_concept_catalogue()
    assert set(catalogue) == set(AVAILABLE_TOPICS)
    for topic, concepts in catalogue.items():
        names = [concept["name"] for concept in concepts]
        assert len(names) >= 5 and len(names) == len(set(names)), topic
        for concept in concepts:
            assert concept["aliases"] and all(alias == alias.lower() for alias in concept["aliases"])
            assert all(related in names or related for related in concept["related"])


def test_sources_are_official_and_cover_every_topic():
    sources = loaders.load_sources()
    assert set(sources) == set(AVAILABLE_TOPICS)
    for topic, config in sources.items():
        assert config["licence"] and len(config["pages"]) >= 5, topic
        for page in config["pages"]:
            assert urlparse(page["url"]).netloc in OFFICIAL_DOMAINS


# ------------------------------------------------------------------ knowledge tools + question agent
FAKE_CHUNK = {
    "text": "Interrupts > Resuming interrupts\n\nResume with Command(resume=value).",
    "score": 0.8, "topic": "LangChain and LangGraph", "concept": "Interrupts and human-in-the-loop",
    "source_url": "https://docs.langchain.com/oss/python/langgraph/interrupts",
    "section_title": "Interrupts > Resuming interrupts", "subtopic": "Interrupts", "chunk_index": 3,
}


def test_format_context_and_sources():
    context = knowledge_tools.format_documentation_context([FAKE_CHUNK, FAKE_CHUNK])
    assert context.startswith("[1] Interrupts > Resuming interrupts") and "[2]" in context
    assert knowledge_tools.source_references([FAKE_CHUNK, FAKE_CHUNK]) == [
        {"url": FAKE_CHUNK["source_url"], "section": FAKE_CHUNK["section_title"]}]
    assert knowledge_tools.format_documentation_context([]) == "(no reference documentation available)"


def test_question_generator_uses_retrieved_documentation(fake_llm, monkeypatch):
    queries = []
    monkeypatch.setattr(knowledge_tools, "search_documentation",
                        lambda query, topic=None, k=None: queries.append((query, topic)) or [FAKE_CHUNK])
    state = {
        "plan": {"topics": [{"name": "LangChain and LangGraph", "importance": "critical",
                             "target_concepts": ["Interrupts"], "rationale": "r", "question_quota": 2}]},
        "current_topic_index": 0, "current_difficulty": "medium", "qa_history": [], "last_decision": None,
    }
    question = question_agent.generate_question(state)
    assert queries == [("LangChain and LangGraph: Interrupts", "LangChain and LangGraph")]
    assert "Resume with Command(resume=value)." in fake_llm.last_messages[1].content
    assert question["sources"] == [{"url": FAKE_CHUNK["source_url"], "section": FAKE_CHUNK["section_title"]}]


def test_catalogue_concepts_used_after_planned_ones_run_out():
    topic = {"name": "RAG", "target_concepts": ["Chunking"]}
    history = [{"question": {"topic": "RAG", "concept": "Chunking"}}]
    assert question_agent.choose_next_concept(topic, history) == "Embeddings"  # next catalogue concept


# ------------------------------------------------------------------ real index (needs ingestion)
def _index_available() -> bool:
    try:
        from backend.knowledge_base import retriever

        retriever.search("test", k=1)
        return True
    except Exception:
        return False


@pytest.mark.uses_knowledge_base
def test_real_retrieval_respects_topic_filter_and_finds_expected_page():
    if not _index_available():
        pytest.skip("Knowledge base not built: python -m backend.knowledge_base.ingestion all")
    results = knowledge_tools.search_documentation("How do I resume a graph after an interrupt?", topic="LangChain and LangGraph", k=3)
    assert len(results) == 3
    assert all(chunk["topic"] == "LangChain and LangGraph" for chunk in results)
    assert any("langgraph/interrupts" in chunk["source_url"] for chunk in results)


@pytest.mark.uses_knowledge_base
def test_search_documentation_returns_empty_list_when_index_missing(monkeypatch):
    from backend.knowledge_base import retriever

    def broken(*args, **kwargs):
        raise RuntimeError("collection does not exist")

    monkeypatch.setattr(retriever, "search", broken)
    assert knowledge_tools.search_documentation("anything", topic="RAG") == []
