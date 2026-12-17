"""Tune weighted BM25/Dense fusion on a reproducible Tune subset."""

import hashlib
import json
import random
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.hybrid_retrieval import HybridRetriever, weighted_score_fusion
from mizan.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from mizan.retrieval import BM25Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "runs" / "hybrid" / "weighted_alpha_sweep.json"
SAMPLE_SIZE = 150


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate(rankings: list[list[dict]], queries: list[dict]) -> dict:
    totals = {"recall@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}
    for ranking, query in zip(rankings, queries):
        ids = [result["doc_id"] for result in ranking]
        relevant = set(query["gold_doc_ids"])
        totals["recall@10"] += recall_at_k(ids, relevant, 10)
        totals["mrr@10"] += mrr_at_k(ids, relevant, 10)
        totals["ndcg@10"] += ndcg_at_k(ids, relevant, 10)
    return {metric: value / len(queries) for metric, value in totals.items()}


def main() -> None:
    config = load_config()
    seed = config["project"]["seed"]
    dense_config = config["dense_retrieval"]
    hybrid_config = config["hybrid_retrieval"]
    queries = [
        query for query in load_jsonl(QUERIES_PATH)
        if query["split"] == "tune"
    ]
    if len(queries) < SAMPLE_SIZE:
        raise ValueError(f"Need at least {SAMPLE_SIZE} Tune queries")
    queries.sort(key=lambda query: query["qid"])
    queries = random.Random(seed).sample(queries, SAMPLE_SIZE)
    documents = load_jsonl(CORPUS_PATH)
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
    components = hybrid.search_many_with_components(
        [query["text"] for query in queries],
        top_k=hybrid_config["bm25_candidate_depth"],
    )
    alpha_sweep = {}
    for step in range(11):
        alpha = step / 10
        fused = [
            weighted_score_fusion(
                (bm25_ranking, dense_ranking),
                (alpha, 1 - alpha),
                top_k=10,
            )
            for bm25_ranking, dense_ranking in zip(
                components["bm25"],
                components["dense"],
            )
        ]
        alpha_sweep[f"{alpha:.1f}"] = evaluate(fused, queries)
    query_digest = hashlib.sha256(
        "\n".join(str(query["qid"]) for query in queries).encode("utf-8")
    ).hexdigest()
    output = {
        "split": "tune",
        "sample_size": len(queries),
        "seed": seed,
        "query_ids_sha256": query_digest,
        "selection_metric": "ndcg@10",
        "candidate_depth": {
            "bm25": hybrid_config["bm25_candidate_depth"],
            "dense": hybrid_config["dense_candidate_depth"],
        },
        "score_normalization": "per-query z-score; missing candidate score is 0",
        "alpha_sweep": alpha_sweep,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Weighted sweep: {OUTPUT_PATH}")
    print(json.dumps(alpha_sweep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
