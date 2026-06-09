# Sicily Travel Assistant — an LLM agent with retrieval over WikiVoyage

**Course:** LLM and Generative AI (BBS-AIIM) — final project work
**Team:** Alessio Capobianco · Elena La Chiusa · Francesco Pirovano

A conversational travel assistant for Sicily. It answers questions about
beaches, history, food, transport and things to do by retrieving relevant
passages from a [WikiVoyage](https://en.wikivoyage.org/) knowledge base and
letting a Gemini LLM reason over them — a Retrieval-Augmented Generation (RAG)
agent built with **LangGraph**.

> Project track: *AI agent with tool use + RAG over a domain-specific corpus,
> with retrieval evaluation.*

---

## 1. Problem framing

<!-- TODO (group): write this in your own words for the slides + grade.
     A few prompts to answer:
     - Who is the user and what question are they trying to answer?
     - Why is a plain LLM (no retrieval) not enough here? (hallucination,
       no access to up-to-date / niche local travel facts)
     - Why WikiVoyage as a source? (open licence, structured travel content)
     - What does "good" look like for this assistant? -->

A general LLM can talk about Sicily in vague terms but will happily invent
specific facts (opening times, how to reach an island, which beach is where).
We ground answers in a curated corpus so the assistant cites *real* travel
content, and we **measure** whether the retrieval step actually surfaces the
right source. That measurement is the core of the project.

## 2. Architecture

```
                       ┌──────────────────────────────┐
   user question ─────▶│  LangGraph agent (src/agent) │
                       │                              │
                       │   llm_node ─[has tool call?]─┼─▶ no ─▶ final answer
                       │      ▲                       │
                       │      │ tool result          │
                       │   tools node ───────────────┘ yes
                       │      │ search_travel_info(query)
                       └──────┼───────────────────────┘
                              ▼
                   Chroma vector store  ◀── embeddings (Gemini)
                              ▲
                   chunks ◀── RecursiveCharacterTextSplitter
                              ▲
                   clean text ◀── async scraper (aiohttp + BeautifulSoup)
                              ▲
                   WikiVoyage pages (src/config.DESTINATIONS)
```

| Layer | File | Responsibility |
|-------|------|----------------|
| Config | `src/config.py` | Corpus pages, chunking, models, retrieval `k` |
| Ingestion | `src/scraper.py` | Async download + clean WikiVoyage HTML |
| Index | `src/vectorstore.py` | Split → embed → persist to Chroma |
| Tool | `src/tools.py` | `search_travel_info` semantic search |
| Agent | `src/agent.py` | LangGraph state machine (LLM ↔ tools loop) |
| Interface | `src/cli.py` | Interactive chat loop |
| Evaluation | `eval/evaluate.py` | Hit@k, Recall@k, Precision@k, MRR |

## 3. Key design decisions (and alternatives we rejected)

This section is the heart of the written defence. Fill in the *why* with your
own reasoning; the table below is a starting scaffold.

| Decision | What we chose | Alternatives considered | Why |
|----------|---------------|-------------------------|-----|
| Knowledge source | WikiVoyage (8 Sicily pages) | Official tourism sites, Wikipedia | Open licence, travel-focused, consistent structure |
| Chunking | Recursive splitter, 1024 / 128 | Fixed-size, semantic chunking | <!-- TODO: justify with eval --> |
| Embeddings | Gemini `gemini-embedding-001` | OpenAI, local sentence-transformers | <!-- TODO --> |
| Vector DB | Chroma, **persisted to disk** | In-memory (the reference example), FAISS | Build once → reproducible eval, instant startup |
| Orchestration | LangGraph single-agent ReAct loop | Plain LangChain agent, manual loop | Explicit state + conditional routing, extensible to multi-agent |
| Retrieval `k` | 4 (default) | <!-- TODO: report sweep --> | Chosen from the evaluation in §5 |

> **Difference from the course reference example:** the provided
> `agent.py` rebuilds the vector store in memory on every launch and has **no
> evaluation**. We refactored it into testable modules, added disk persistence,
> swapped the domain to Sicily, and built a retrieval evaluation harness.

## 4. Setup & usage

```bash
# 1. Install dependencies (use a virtual environment)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Add your Google API key (free at https://aistudio.google.com/app/apikey)
cp .env.example .env        # then edit .env and paste your key

# 3. Build the knowledge base (scrapes + embeds, ~1-2 min, one-off)
python -m src.vectorstore

# 4a. Chat with the assistant
python -m src.cli

# 4b. Run the retrieval evaluation
python -m eval.evaluate
```

## 5. Evaluation methodology & results

**Method.** Each gold question in `eval/gold_questions.json` is labelled with
the WikiVoyage page(s) that contain its answer. We run the retriever, take the
source page of each returned chunk, and compute page-level **Hit@k, Recall@k,
Precision@k and MRR**, averaged over all questions, swept across several `k`.

**Why page-level labels?** Hand-labelling individual chunks is subjective and
slow; the source page is an objective, auto-checkable proxy for relevance. This
keeps the evaluation fully reproducible. (Trade-off: it cannot tell apart two
relevant chunks from the same page.)

**Results.** <!-- TODO (group): run `python -m eval.evaluate`, paste the table
from results.csv here, and INTERPRET it in your own words:
  - At which k does Recall plateau? What k do you pick for the agent and why?
  - Where does retrieval fail, and why (ambiguous pages, region vs. city)?
  - What does this imply about chunk size / corpus design? -->

| k | Hit@k | Recall@k | Precision@k | MRR |
|---|-------|----------|-------------|-----|
| _to be filled from results.csv_ | | | | |

## 6. Roadmap — towards a real multi-agent system (track B)

The current system is a single agent with one tool. The planned extension is a
**supervisor** routing to specialised sub-agents (e.g. *attractions* via RAG,
*itinerary planner*, *practical info*), each with its own tools. The LangGraph
structure in `src/agent.py` was written to make this extension straightforward.

## 7. AI usage disclosure

In line with the course AI policy, this section discloses where AI tools
assisted the project.

- **Tool(s):** Claude (Claude Code).
- **Where it contributed:** scaffolding the modular pipeline (scraper,
  vectorstore, agent graph), boilerplate for the evaluation harness, and
  drafting this README structure.
- **What remains the group's own intellectual work:** problem framing, the
  choice and labelling of the gold evaluation set, the design-decision
  rationale, interpretation of the evaluation results, and the slide deck.

<!-- TODO (group): keep this honest and specific as the project evolves. -->

## 8. Repository layout

```
sicily-travel-assistant/
├── src/            # application code
├── eval/           # gold questions + evaluation harness
├── notebooks/      # reproducible demo notebook (to add)
├── docs/           # slides / supporting material
├── requirements.txt
├── .env.example
└── README.md
```
