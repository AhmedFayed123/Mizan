import json
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.metrics import (
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "dense"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate_retrieval(
    retriever: DenseRetriever,
    queries: list[dict],
) -> dict[str, float]:
    if not queries:
        raise ValueError("No queries available for evaluation")

    ranked_results = retriever.search_many(
        [query["text"] for query in queries],
        top_k=10,
    )
    metric_totals = {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "mrr@10": 0.0,
        "ndcg@10": 0.0,
    }

    for query, results in zip(queries, ranked_results):
        retrieved_ids = [result["doc_id"] for result in results]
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

    return {
        metric: value / len(queries)
        for metric, value in metric_totals.items()
    }


def main() -> None:
    print("Loading corpus and queries...")
    documents = load_jsonl(CORPUS_PATH)
    all_queries = load_jsonl(QUERIES_PATH)
    tune_queries = [
        query
        for query in all_queries
        if query["split"] == "tune"
    ]
    dense_config = load_config()["dense_retrieval"]

    print(f"Documents: {len(documents):,}")
    print(f"Tune queries: {len(tune_queries):,}")
    print(f"Model: {dense_config['model_name']}")
    print(f"Normalization: {dense_config['normalization']}")
    print("\nBuilding Dense Retrieval index...")

    retriever = DenseRetriever(
        documents,
        normalization=dense_config["normalization"],
        model_name=dense_config["model_name"],
        document_batch_size=dense_config["document_batch_size"],
        query_batch_size=dense_config["query_batch_size"],
        device=dense_config["device"],
        cache_enabled=dense_config["cache_enabled"],
        cache_dir=PROJECT_ROOT / dense_config["cache_dir"],
    )

    if retriever.cache_hit:
        print("Loaded document embeddings from cache.")
    elif dense_config["cache_enabled"]:
        print("Built and saved document embedding cache.")
    else:
        print("Document embedding cache is disabled.")

    print("Dense Retrieval index ready.")
    print("\nRunning evaluation...")
    metrics = evaluate_retrieval(retriever, tune_queries)

    print("\n=== Dense Retrieval Baseline Results ===")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "basic_metrics.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
