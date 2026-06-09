"""
Agent tools.

For the single-agent (track A) baseline there is exactly one tool: semantic
search over the WikiVoyage corpus. We expose it through a factory so the same
tool can be bound to a retriever configured for different k values during the
evaluation, and (later, track B) re-used by specialised sub-agents.
"""

from langchain_core.tools import tool

from . import config


def make_search_tool(retriever, k: int = config.RETRIEVER_K):
    """Create a ``search_travel_info`` tool bound to a given retriever."""

    @tool
    def search_travel_info(query: str) -> str:
        """Search WikiVoyage content about Sicily using semantic similarity.

        Use this whenever the user asks about Sicilian destinations: beaches,
        attractions, history, food, transport, or activities. Returns the most
        relevant passages from the travel knowledge base.

        Args:
            query: A natural-language question, e.g. "best beaches near Cefalu".
        """
        docs = retriever.invoke(query)
        top_docs = docs[:k] if isinstance(docs, list) else docs
        return "\n---\n".join(doc.page_content for doc in top_docs)

    return search_travel_info
