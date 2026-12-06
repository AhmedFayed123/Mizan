
import math
from statistics import fmean


def recall_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Calculate Recall@K."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_doc_ids:
        return 0.0

    retrieved = set(retrieved_doc_ids[:k])
    relevant_retrieved = retrieved & relevant_doc_ids

    return len(relevant_retrieved) / len(relevant_doc_ids)


def mrr_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Calculate Reciprocal Rank for a single query."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Calculate nDCG@K using binary relevance."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1)
        if doc_id in relevant_doc_ids
    )

    ideal_relevant_count = min(len(relevant_doc_ids), k)

    if ideal_relevant_count == 0:
        return 0.0

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg


def evaluate_retrieval(
    retrieval_results: dict[str, list[str]],
    qrels: dict[str, set[str]],
    k: int = 10,
) -> dict:
    """
    Evaluate retrieval performance across multiple queries.

    Queries without relevant documents are excluded.
    Missing retrieval results are treated as empty rankings.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    evaluation_queries = [
        (qid, relevant_docs)
        for qid, relevant_docs in qrels.items()
        if relevant_docs
    ]

    if not evaluation_queries:
        raise ValueError("No queries with relevant documents to evaluate")

    recalls = []
    reciprocal_ranks = []
    ndcgs = []

    for qid, relevant_docs in evaluation_queries:
        retrieved_docs = retrieval_results.get(qid, [])

        recalls.append(
            recall_at_k(retrieved_docs, relevant_docs, k)
        )

        reciprocal_ranks.append(
            mrr_at_k(retrieved_docs, relevant_docs, k)
        )

        ndcgs.append(
            ndcg_at_k(retrieved_docs, relevant_docs, k)
        )

    return {
        "num_queries": len(evaluation_queries),
        f"recall@{k}": fmean(recalls),
        f"mrr@{k}": fmean(reciprocal_ranks),
        f"ndcg@{k}": fmean(ndcgs),
    }
