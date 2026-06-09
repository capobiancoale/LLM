"""
Build and load the Chroma vector store.

Design choice vs. the reference example: we **persist** the store to disk
(``chroma_db/``) and reuse it across runs, instead of re-scraping and
re-embedding every time the program starts. This makes the CLI start
instantly after the first build and makes the evaluation reproducible
(the same index is scored each time).

Run this module directly to (re)build the index:

    python -m src.vectorstore           # build if missing
    python -m src.vectorstore --rebuild # force a fresh rebuild
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .scraper import load_html_documents

load_dotenv()


def _require_api_key() -> None:
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )


def _embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)


def _index_exists() -> bool:
    """A persisted Chroma store leaves a chroma.sqlite3 file behind."""
    return (Path(config.CHROMA_DIR) / "chroma.sqlite3").exists()


async def _scrape_and_split(
    chunk_size: int, chunk_overlap: int
) -> list:
    urls = config.destination_urls()
    print(f"Downloading {len(urls)} WikiVoyage pages...")
    docs = await load_html_documents(urls)
    print(f"Loaded {len(docs)} pages.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={chunk_overlap}).")
    return chunks


def build_index(
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    persist_directory: str = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Scrape, split, embed and persist the corpus. Returns the Chroma store."""
    _require_api_key()
    chunks = asyncio.run(_scrape_and_split(chunk_size, chunk_overlap))

    print("Creating embeddings and persisting to Chroma...")
    store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(),
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    print(f"Vector store ready at {persist_directory}\n")
    return store


def load_index(
    persist_directory: str = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Open the persisted store without rebuilding it."""
    _require_api_key()
    return Chroma(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_function=_embeddings(),
    )


def get_vectorstore(force_rebuild: bool = False) -> Chroma:
    """Load the index if it exists, otherwise build it (lazy initialisation)."""
    if force_rebuild or not _index_exists():
        return build_index()
    return load_index()


if __name__ == "__main__":
    rebuild = "--rebuild" in sys.argv
    if rebuild and _index_exists():
        print("Rebuilding from scratch...")
    get_vectorstore(force_rebuild=rebuild)
