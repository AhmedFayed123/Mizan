import json
from pathlib import Path
import time

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.hybrid_retrieval import HybridRetriever
from mizan.metrics import (
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from mizan.retrieval import BM25Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "hybrid"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate_rankings(
    rankings: list[list[dict]],
    queries: list[dict],
) -> dict[str, float]:
    if not queries:
        raise ValueError("No queries available for evaluation")
    if len(rankings) != len(queries):
        raise ValueError("Each query must have exactly one ranking")

    metric_totals = {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "mrr@10": 0.0,
        "ndcg@10": 0.0,
    }

    for query, results in zip(queries, rankings):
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
    started_at = time.perf_counter()
    print("Loading corpus and queries...")
    documents = load_jsonl(CORPUS_PATH)
    all_queries = load_jsonl(QUERIES_PATH)
    tune_queries = [
        query for query in all_queries if query["split"] == "tune"
    ]
    dense_config = load_config()["dense_retrieval"]
    hybrid_config = load_config()["hybrid_retrieval"]

    print(f"Documents: {len(documents):,}")
    print(f"Tune queries: {len(tune_queries):,}")
    print(f"Model: {dense_config['model_name']}")
    print(f"Normalization: {dense_config['normalization']}")
    print(f"RRF constant: {hybrid_config['rrf_constant']}")
    print(
        "Candidate depths: "
        f"BM25={hybrid_config['bm25_candidate_depth']}, "
        f"Dense={hybrid_config['dense_candidate_depth']}"
    )

    bm25_retriever = BM25Retriever(
        documents,
        normalization=dense_config["normalization"],
    )
    dense_retriever = DenseRetriever(
        documents,
        normalization=dense_config["normalization"],
        model_name=dense_config["model_name"],
        document_batch_size=dense_config["document_batch_size"],
        query_batch_size=dense_config["query_batch_size"],
        device=dense_config["device"],
        cache_enabled=dense_config["cache_enabled"],
        cache_dir=PROJECT_ROOT / dense_config["cache_dir"],
    )
    if dense_retriever.cache_hit:
        print("Dense document embeddings loaded from cache.")
    elif dense_config["cache_enabled"]:
        print("Dense document embeddings generated and cache rebuilt.")
    else:
        print("Dense embedding cache is disabled.")

    hybrid_retriever = HybridRetriever(
        bm25_retriever,
        dense_retriever,
        rrf_constant=hybrid_config["rrf_constant"],
        bm25_candidate_depth=hybrid_config["bm25_candidate_depth"],
        dense_candidate_depth=hybrid_config["dense_candidate_depth"],
    )

    query_texts = [query["text"] for query in tune_queries]
    component_rankings = hybrid_retriever.search_many_with_components(
        query_texts,
        top_k=10,
    )
    print(
        "\nRunning Dense E5 at its native top-10 cutoff for baseline "
        "comparison..."
    )
    dense_top_ten_rankings = dense_retriever.search_many(
        query_texts,
        top_k=10,
    )
    metrics_by_system = {
        "bm25": evaluate_rankings(
            component_rankings["bm25"],
            tune_queries,
        ),
        "dense": evaluate_rankings(
            dense_top_ten_rankings,
            tune_queries,
        ),
        "hybrid": evaluate_rankings(
            component_rankings["hybrid"],
            tune_queries,
        ),
    }

    print("\n=== Tune Split Comparison ===")
    print(
        f"{'Metric':<12} {'BM25':>10} {'Dense E5':>10} "
        f"{'Hybrid RRF':>12}"
    )
    for metric in ("recall@5", "recall@10", "mrr@10", "ndcg@10"):
        print(
            f"{metric:<12} "
            f"{metrics_by_system['bm25'][metric]:>10.4f} "
            f"{metrics_by_system['dense'][metric]:>10.4f} "
            f"{metrics_by_system['hybrid'][metric]:>12.4f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "basic_metrics.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics_by_system["hybrid"],
            file,
            ensure_ascii=False,
            indent=4,
        )

    print(f"\nHybrid metrics saved to: {output_path}")
    print(f"Total runtime: {time.perf_counter() - started_at:.2f} seconds")


if __name__ == "__main__":
    main()
