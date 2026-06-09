"""
Retrieval evaluation for the Sicily Travel Assistant.

WHAT THIS MEASURES
------------------
We treat retrieval as a page-level ranking problem: each gold question is
labelled with the WikiVoyage page(s) that actually contain the answer. We run
the retriever, look at the source page of each returned chunk, and score how
well the relevant page(s) are surfaced. Metrics (averaged over all questions):

  * Hit@k       - did at least one relevant page appear in the top-k?
  * Recall@k    - fraction of the question's relevant pages found in the top-k.
  * Precision@k - fraction of the top-k chunks that come from a relevant page.
  * MRR         - mean reciprocal rank of the first relevant chunk.

WHY PAGE-LEVEL
--------------
Labelling individual chunks by hand is slow and subjective; the page a chunk
comes from is an objective, automatically-checkable proxy for relevance. This
keeps the evaluation reproducible. (Document this trade-off in the README.)

USAGE
-----
    python -m eval.evaluate                 # evaluate at the configured k values
    python -m eval.evaluate --k 1 3 5 8     # custom k sweep

The vector store must be built first (python -m src.vectorstore).
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src import config
from src.vectorstore import get_vectorstore

GOLD_PATH = Path(__file__).parent / "gold_questions.json"
RESULTS_PATH = Path(__file__).parent / "results.csv"
DEFAULT_K_VALUES = [1, 2, 3, 4, 6, 8]


def page_slug(url: str) -> str:
    """Extract the WikiVoyage slug (last path segment) from a source URL."""
    return urlparse(url).path.rsplit("/", 1)[-1]


def load_gold() -> list[dict]:
    data = json.loads(GOLD_PATH.read_text())
    return data["questions"]


def evaluate(k_values: list[int]) -> pd.DataFrame:
    questions = load_gold()
    max_k = max(k_values)

    store = get_vectorstore()
    retriever = store.as_retriever(search_kwargs={"k": max_k})

    # For each question, retrieve once at max_k and record the ranked slugs.
    per_question = []
    for q in questions:
        relevant = set(q["relevant_sources"])
        docs = retriever.invoke(q["question"])
        ranked_slugs = [page_slug(d.metadata.get("source", "")) for d in docs]
        per_question.append({"relevant": relevant, "ranked": ranked_slugs})

    # Aggregate metrics at each k.
    rows = []
    for k in k_values:
        hit = recall = precision = mrr = 0.0
        for item in per_question:
            relevant = item["relevant"]
            topk = item["ranked"][:k]

            found = [s for s in topk if s in relevant]
            hit += 1.0 if found else 0.0
            recall += len(set(topk) & relevant) / len(relevant)
            precision += len(found) / k

            rr = 0.0
            for rank, slug in enumerate(topk, start=1):
                if slug in relevant:
                    rr = 1.0 / rank
                    break
            mrr += rr

        n = len(per_question)
        rows.append({
            "k": k,
            "Hit@k": round(hit / n, 3),
            "Recall@k": round(recall / n, 3),
            "Precision@k": round(precision / n, 3),
            "MRR": round(mrr / n, 3),
        })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval evaluation")
    parser.add_argument(
        "--k", nargs="+", type=int, default=DEFAULT_K_VALUES,
        help="k values to evaluate (default: 1 2 3 4 6 8)",
    )
    args = parser.parse_args()

    df = evaluate(args.k)
    print(f"\nRetrieval evaluation over {len(load_gold())} questions")
    print(f"corpus: {len(config.DESTINATIONS)} pages, "
          f"chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}, "
          f"embedding={config.EMBEDDING_MODEL}\n")
    print(df.to_markdown(index=False))

    df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
