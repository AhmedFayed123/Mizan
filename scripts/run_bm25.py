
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
OUTPUT_DIR = PROJECT_ROOT / "runs" / "bm25"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate_retrieval(
    retriever: BM25Retriever,
    queries: list[dict],
) -> dict:
    metric_totals = {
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

        metric_totals["recall@5"] += recall_at_k(
            retrieved_ids,
            relevant_ids,
            5,
        )

        metric_totals["recall@10"] += recall_at_k(
            retrieved_ids,
            relevant_ids,
            10,
        )

        metric_totals["mrr@10"] += mrr_at_k(
            retrieved_ids,
            relevant_ids,
            10,
        )

        metric_totals["ndcg@10"] += ndcg_at_k(
            retrieved_ids,
            relevant_ids,
            10,
        )

    query_count = len(queries)

    if query_count == 0:
        raise ValueError("No queries available for evaluation")

    return {
        metric: value / query_count
        for metric, value in metric_totals.items()
    }


def main():
    print("Loading corpus and queries...")

    documents = load_jsonl(CORPUS_PATH)
    all_queries = load_jsonl(QUERIES_PATH)

    tune_queries = [
        query
        for query in all_queries
        if query["split"] == "tune"
    ]

    print(f"Documents: {len(documents):,}")
    print(f"Tune queries: {len(tune_queries):,}")

    print("\nBuilding BM25 index...")

    retriever = BM25Retriever(
        documents,
        normalization="basic",
    )

    print("BM25 index ready.")

    print("\nRunning evaluation...")

    metrics = evaluate_retrieval(
        retriever,
        tune_queries,
    )

    print("\n=== BM25 Baseline Results ===")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "basic_metrics.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
