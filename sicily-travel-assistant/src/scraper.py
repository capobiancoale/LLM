"""
Asynchronous WikiVoyage scraper.

Modern replacement for the deprecated ``langchain_community.AsyncHtmlLoader``,
built on aiohttp + BeautifulSoup. It downloads the configured pages in
parallel, strips boilerplate (scripts, nav, footer...), and returns clean
LangChain ``Document`` objects with their source URL in the metadata.

The ``source`` metadata is important: the evaluation uses it as the
ground-truth label for retrieval (did we retrieve a chunk from the right page?).
"""

import asyncio
import os

import aiohttp
from bs4 import BeautifulSoup
from langchain_core.documents import Document

# Polite delay between requests so we don't hammer the WikiVoyage servers.
REQUEST_DELAY_SECONDS = 0.5

_HEADERS = {
    "User-Agent": os.environ.get(
        "USER_AGENT", "Sicily-Travel-Assistant/1.0 (BBS-AIIM educational project)"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}


async def _fetch_and_parse(session: aiohttp.ClientSession, url: str) -> str:
    """Download one page and return its cleaned plain-text content."""
    await asyncio.sleep(REQUEST_DELAY_SECONDS)  # be respectful to the server

    async with session.get(url) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} for {url}")

        html = await response.text()
        soup = BeautifulSoup(html, "html.parser")

        # Drop non-content elements that would only add noise to the embeddings.
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.extract()

        text = soup.get_text()
        # Collapse runs of whitespace into single spaces for consistent chunks.
        return " ".join(text.split())


async def load_html_documents(urls: list[str]) -> list[Document]:
    """
    Download and parse all URLs concurrently.

    Failed pages are logged and skipped rather than crashing the whole run.
    """
    async with aiohttp.ClientSession(headers=_HEADERS) as session:
        tasks = [_fetch_and_parse(session, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    documents: list[Document] = []
    for url, result in zip(urls, results):
        if isinstance(result, Exception):
            print(f"  /!\\ Skipping {url}: {result}")
            continue
        documents.append(Document(page_content=result, metadata={"source": url}))

    return documents
