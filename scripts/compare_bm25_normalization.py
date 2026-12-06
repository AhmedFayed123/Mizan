
import json
from pathlib import Path

from mizan.metrics import (
    recall_at_k,
    mrr_at_k,
    ndcg_at_k,
)
from mizan.retrieval import BM25Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "runs"
    / "bm25"
    / "normalization_comparison.json"
)

NORMALIZATION_MODES = [
    "none",
    "basic",
    "aggressive",
    "stem",
]


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def evaluate_retrieval(retriever, queries):
    totals = {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "mrr@10": 0.0,
        "ndcg@10": 0.0,
    }

    for query in queries:
        results = retriever.search(
            query["text"],
            top_k=10,
        )

        retrieved_ids = [
            result["doc_id"]
            for result in results
        ]

        relevant_ids = set(query["gold_doc_ids"])

        totals["recall@5"] += recall_at_k(
            retrieved_ids, relevant_ids, 5
        )

        totals["recall@10"] += recall_at_k(
            retrieved_ids, relevant_ids, 10
        )

        totals["mrr@10"] += mrr_at_k(
            retrieved_ids, relevant_ids, 10
        )

        totals["ndcg@10"] += ndcg_at_k(
            retrieved_ids, relevant_ids, 10
        )

    if not queries:
        raise ValueError("No queries available for evaluation")

    return {
        metric: value / len(queries)
        for metric, value in totals.items()
    }


def main():
    print("Loading dataset...")

    documents = load_jsonl(CORPUS_PATH)
    all_queries = load_jsonl(QUERIES_PATH)

    tune_queries = [
        query
        for query in all_queries
        if query["split"] == "tune"
    ]

    print(f"Documents: {len(documents):,}")
    print(f"Tune queries: {len(tune_queries):,}")

    comparison_results = {}

    for mode in NORMALIZATION_MODES:
        print(f"\n=== Testing normalization: {mode} ===")

        retriever = BM25Retriever(
            documents,
            normalization=mode,
        )

        metrics = evaluate_retrieval(
            retriever,
            tune_queries,
        )

        comparison_results[mode] = metrics

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            comparison_results,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n=== Normalization Comparison Completed ===")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
