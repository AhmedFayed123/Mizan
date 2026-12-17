"""Evaluate the cross-encoder reranker on a fixed tune subset."""

import json
import argparse
import platform
import time
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.evaluation_stats import (
    bootstrap_mean_interval,
    paired_bootstrap_difference,
)
from mizan.hybrid_retrieval import HybridRetriever
from mizan.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from mizan.reranking import CrossEncoderReranker
from mizan.retrieval import BM25Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "reranker"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def summarize(rankings: list[list[dict]], queries: list[dict], seed: int) -> dict:
    result = {"recall@10": [], "mrr@10": [], "ndcg@10": []}
    for ranking, query in zip(rankings, queries):
        ids = [item["doc_id"] for item in ranking]
        relevant = set(query["gold_doc_ids"])
        result["recall@10"].append(recall_at_k(ids, relevant, 10))
        result["mrr@10"].append(mrr_at_k(ids, relevant, 10))
        result["ndcg@10"].append(ndcg_at_k(ids, relevant, 10))
    intervals = {
        name: bootstrap_mean_interval(values, seed=seed)
        for name, values in result.items()
    }
    return {"intervals": intervals, "per_query": result}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the multilingual cross-encoder reranker."
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional query limit for a small CPU smoke evaluation.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=4,
        help="PyTorch CPU threads used for reranking (default: 4).",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.torch_threads <= 0:
        parser.error("--torch-threads must be positive")

    import torch

    if not torch.cuda.is_available():
        torch.set_num_threads(args.torch_threads)

    config = load_config()
    retrieval = config["retrieval"]
    dense_config = config["dense_retrieval"]
    hybrid_config = config["hybrid_retrieval"]
    reranker_config = config["reranker"]
    documents = load_jsonl(CORPUS_PATH)
    queries = [
        query for query in load_jsonl(QUERIES_PATH)
        if query["split"] == "tune"
    ]
    planned_limit = reranker_config["evaluation_query_limit"]
    effective_limit = min(args.limit or planned_limit, planned_limit)
    queries = queries[:effective_limit]
    documents_by_id = {document["doc_id"]: document for document in documents}
    bm25 = BM25Retriever(documents, normalization=dense_config["normalization"])
    dense = DenseRetriever(
        documents,
        normalization=dense_config["normalization"],
        model_name=dense_config["model_name"],
        document_batch_size=dense_config["document_batch_size"],
        query_batch_size=dense_config["query_batch_size"],
        device=dense_config["device"],
        cache_enabled=dense_config["cache_enabled"],
        cache_dir=PROJECT_ROOT / dense_config["cache_dir"],
    )
    hybrid = HybridRetriever(
        bm25,
        dense,
        rrf_constant=hybrid_config["rrf_constant"],
        bm25_candidate_depth=hybrid_config["bm25_candidate_depth"],
        dense_candidate_depth=hybrid_config["dense_candidate_depth"],
    )
    candidates = hybrid.search_many(
        [query["text"] for query in queries],
        top_k=reranker_config["candidate_depth"],
    )
    reranker = CrossEncoderReranker(
        model_name=reranker_config["model_name"],
        device=reranker_config["device"],
    )

    reranked = []
    latencies_ms = []
    for query, results in zip(queries, candidates):
        started = time.perf_counter()
        reranked.append(
            reranker.rerank(
                query["text"],
                results,
                documents_by_id,
                top_k=retrieval["top_k"],
                batch_size=reranker_config["batch_size"],
            )
        )
        latencies_ms.append((time.perf_counter() - started) * 1000)
        if len(reranked) % 10 == 0 or len(reranked) == len(queries):
            print(f"Reranked {len(reranked)}/{len(queries)} queries", flush=True)

    baseline = [ranking[: retrieval["top_k"]] for ranking in candidates]
    metrics = {
        "hybrid": summarize(baseline, queries, config["project"]["seed"]),
        "hybrid_reranked": summarize(
            reranked,
            queries,
            config["project"]["seed"],
        ),
    }
    metrics["paired_difference_reranked_minus_hybrid"] = {
        name: paired_bootstrap_difference(
            metrics["hybrid"]["per_query"][name],
            metrics["hybrid_reranked"]["per_query"][name],
            seed=config["project"]["seed"],
        )
        for name in metrics["hybrid"]["per_query"]
    }
    for system in ("hybrid", "hybrid_reranked"):
        metrics[system].pop("per_query")
    output = {
        "split": "tune",
        "query_count": len(queries),
        "candidate_depth": reranker_config["candidate_depth"],
        "model": reranker.model_name,
        "device": reranker.device,
        "hardware": platform.platform(),
        "bootstrap": {
            "method": (
                "percentile bootstrap for metrics; paired query bootstrap "
                "for reranked-minus-hybrid differences"
            ),
            "seed": config["project"]["seed"],
            "resamples": 1000,
        },
        "reranker_latency_ms": {
            "p50": percentile(latencies_ms, 0.50),
            "p95": percentile(latencies_ms, 0.95),
        },
        "metrics": metrics,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / (
        "evaluation.json"
        if len(queries) == planned_limit
        else f"evaluation_limit_{len(queries)}.json"
    )
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()
