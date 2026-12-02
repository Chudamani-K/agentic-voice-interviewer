"""Knowledge base ingestion pipeline.

    download:  fetch the pages listed in sources.yaml into data/knowledge_base/raw/
    build:     load -> clean -> chunk -> embed -> store in ChromaDB

Run from the project root:
    python -m backend.knowledge_base.ingestion download
    python -m backend.knowledge_base.ingestion build                       # uses CHUNK_SIZE / CHUNK_OVERLAP
    python -m backend.knowledge_base.ingestion build --chunk-size 600 --chunk-overlap 100

Local files can be added too: put .html, .md or .pdf files in
data/knowledge_base/local/<Topic name>/ and they are ingested for that topic.

Each chunk size/overlap combination gets its own ChromaDB collection, so
different settings can be compared side by side in the retrieval evaluation.
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path

import chromadb
import requests
from chromadb.config import Settings as ChromaSettings

from backend.config import get_settings
from backend.knowledge_base.chunking import chunk_document
from backend.knowledge_base.embeddings import embed_documents
from backend.knowledge_base.loaders import load_html, load_markdown, load_pdf, load_sources
from backend.schemas import LoadedDocument

logger = logging.getLogger("ingestion")

# Generic, polite client name (no personal data). One request per second.
USER_AGENT = "AgenticVoiceInterviewer/0.1 (educational project; documentation ingestion)"
REQUEST_DELAY_SECONDS = 1.0


def collection_name(chunk_size: int, chunk_overlap: int) -> str:
    return f"docs_cs{chunk_size}_ov{chunk_overlap}"


def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(get_settings().chroma_path), settings=ChromaSettings(anonymized_telemetry=False)
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _raw_dir() -> Path:
    return get_settings().knowledge_raw_path / "raw"


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
def download_sources(force: bool = False) -> list[dict]:
    """Download every page in sources.yaml once (skips files already on disk)."""
    manifest = []
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for topic, config in load_sources().items():
        for page in config["pages"]:
            page_format = page.get("format", "html")
            url = page["url"]
            fetch_url = url + ".md" if page_format == "markdown" else url
            extension = "md" if page_format == "markdown" else "html"
            path = _raw_dir() / _slug(topic) / f"{_slug(url.split('://', 1)[1])}.{extension}"
            if force or not path.exists():
                response = session.get(fetch_url, timeout=30)
                response.raise_for_status()
                # Some servers omit the charset; requests then guesses Latin-1. These docs are UTF-8.
                if "charset" not in response.headers.get("content-type", "").lower():
                    response.encoding = "utf-8"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(response.text, encoding="utf-8")
                logger.info("downloaded %s", fetch_url)
                time.sleep(REQUEST_DELAY_SECONDS)
            manifest.append({"topic": topic, "url": url, "format": page_format, "file": str(path.relative_to(_raw_dir()))})
    (_raw_dir() / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 2. Load
# ---------------------------------------------------------------------------
def load_all_documents() -> list[LoadedDocument]:
    manifest_path = _raw_dir() / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("No downloaded docs. Run: python -m backend.knowledge_base.ingestion download")

    documents = []
    for entry in json.loads(manifest_path.read_text(encoding="utf-8")):
        content = (_raw_dir() / entry["file"]).read_text(encoding="utf-8")
        loader = load_markdown if entry["format"] == "markdown" else load_html
        documents.append(loader(content, entry["url"], entry["topic"]))

    # Optional local files: data/knowledge_base/local/<Topic>/*.html|.md|.pdf
    local_dir = get_settings().knowledge_raw_path / "local"
    if local_dir.exists():
        for path in sorted(local_dir.glob("*/*")):
            topic, url = path.parent.name, f"local:{path.parent.name}/{path.name}"
            if path.suffix == ".pdf":
                documents.append(load_pdf(path.read_bytes(), url, topic))
            elif path.suffix in (".md", ".markdown"):
                documents.append(load_markdown(path.read_text(encoding="utf-8"), url, topic))
            elif path.suffix in (".html", ".htm"):
                documents.append(load_html(path.read_text(encoding="utf-8"), url, topic))
    return documents


# ---------------------------------------------------------------------------
# 3-5. Chunk, embed, store
# ---------------------------------------------------------------------------
def build_index(chunk_size: int | None = None, chunk_overlap: int | None = None) -> dict:
    settings = get_settings()
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    started = time.perf_counter()
    documents = load_all_documents()
    chunks = [chunk for document in documents for chunk in chunk_document(document, chunk_size, chunk_overlap)]
    if not chunks:
        raise RuntimeError("No chunks produced; check the downloaded documents.")

    embeddings = embed_documents([chunk["text"] for chunk in chunks])

    client = get_chroma_client()
    name = collection_name(chunk_size, chunk_overlap)
    if name in [collection.name for collection in client.list_collections()]:
        client.delete_collection(name)  # rebuild from scratch so removed pages disappear
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    batch = 500
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        collection.add(
            ids=[chunk["id"] for chunk in part],
            documents=[chunk["text"] for chunk in part],
            metadatas=[chunk["metadata"] for chunk in part],
            embeddings=embeddings[start:start + batch],
        )

    stats = {
        "collection": name,
        "documents": len(documents),
        "chunks": len(chunks),
        "avg_chunk_chars": round(sum(len(chunk["text"]) for chunk in chunks) / len(chunks)),
        "seconds": round(time.perf_counter() - started, 1),
    }
    logger.info("index_built %s", stats)
    return stats


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build the documentation knowledge base.")
    parser.add_argument("command", choices=["download", "build", "all"])
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-download pages already on disk")
    args = parser.parse_args()

    if args.command in ("download", "all"):
        print(f"Downloaded/available pages: {len(download_sources(force=args.force))}")
    if args.command in ("build", "all"):
        print(build_index(args.chunk_size, args.chunk_overlap))


if __name__ == "__main__":
    main()
