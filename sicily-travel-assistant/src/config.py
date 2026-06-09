"""
Central configuration for the Sicily Travel Assistant.

Everything that defines the *knowledge domain* and the *retrieval behaviour*
lives here, so that experiments (e.g. changing chunk size or top-k for the
evaluation ablation) only require editing this one file.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# KNOWLEDGE BASE: which WikiVoyage pages form our corpus
# --------------------------------------------------------------------------
# These slugs map to https://en.wikivoyage.org/wiki/<slug>
# We picked Sicily (the region overview) plus the major destination cities,
# so the corpus contains both broad regional context and city-level detail.
DESTINATIONS = [
    "Sicily",            # Region overview
    "Palermo",           # Capital, markets, Arab-Norman heritage
    "Catania",           # Baroque city at the foot of Mt Etna
    "Taormina",          # Clifftop resort town, Greek theatre
    "Syracuse_(Italy)",  # Ancient Greek history, Ortigia
    "Agrigento",         # Valley of the Temples
    "Cefalu",            # Norman cathedral, beach town
    "Trapani",           # Salt pans, gateway to the Egadi Islands
]

WIKIVOYAGE_BASE = "https://en.wikivoyage.org/wiki/"

# --------------------------------------------------------------------------
# TEXT SPLITTING: how documents are chunked before embedding
# --------------------------------------------------------------------------
# Chunk size and overlap are the most important retrieval hyper-parameters.
# They are surfaced here precisely so the evaluation can sweep over them.
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128

# --------------------------------------------------------------------------
# MODELS (Google Gemini)
# --------------------------------------------------------------------------
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-flash-latest"
LLM_TEMPERATURE = 0  # deterministic answers -> reproducible evaluation

# --------------------------------------------------------------------------
# RETRIEVAL
# --------------------------------------------------------------------------
RETRIEVER_K = 4  # number of chunks returned per search

# --------------------------------------------------------------------------
# PERSISTENCE
# --------------------------------------------------------------------------
# The Chroma store is built once and reused, so repeated runs (and the
# evaluation) are fast and reproducible. The directory is git-ignored.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")
COLLECTION_NAME = "sicily_wikivoyage"


def destination_urls() -> list[str]:
    """Return the full WikiVoyage URLs for the configured destinations."""
    return [f"{WIKIVOYAGE_BASE}{slug}" for slug in DESTINATIONS]
