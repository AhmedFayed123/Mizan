from collections.abc import Sequence
import math
from typing import Any


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[dict]],
    rrf_constant: int = 60,
    top_k: int | None = None,
) -> list[dict]:
    """Fuse ranked document lists using one-based reciprocal ranks."""
    if (
        not isinstance(rrf_constant, int)
        or isinstance(rrf_constant, bool)
        or rrf_constant <= 0
    ):
        raise ValueError("rrf_constant must be a positive integer")
    if top_k is not None and (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer")

    scores: dict[str, float] = {}
    for ranking in rankings:
        seen_in_ranking = set()
        for rank, result in enumerate(ranking, start=1):
            doc_id = result.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError("Each ranked document must have a doc_id")
            if doc_id in seen_in_ranking:
                continue

            seen_in_ranking.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + (
                1.0 / (rrf_constant + rank)
            )

    ranked_results = [
        {"doc_id": doc_id, "score": score}
        for doc_id, score in sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    return ranked_results if top_k is None else ranked_results[:top_k]


def weighted_score_fusion(
    rankings: Sequence[Sequence[dict]],
    weights: Sequence[float],
    top_k: int | None = None,
) -> list[dict]:
    """Fuse retrieval scores after per-query z-score normalization.

    A document missing from one candidate list receives zero for that
    retriever, the mean normalized score. This keeps candidate absence from
    being treated as an extreme negative score.
    """
    if len(rankings) != len(weights) or not rankings:
        raise ValueError("rankings and weights must have equal non-zero length")
    if any(
        not isinstance(weight, (int, float))
        or isinstance(weight, bool)
        or not math.isfinite(weight)
        or weight < 0
        for weight in weights
    ) or not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
        raise ValueError("weights must be finite, non-negative, and sum to 1")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer")

    normalized_by_retriever: list[dict[str, float]] = []
    all_doc_ids: set[str] = set()
    for ranking in rankings:
        raw_scores: dict[str, float] = {}
        for result in ranking:
            doc_id = result.get("doc_id")
            score = result.get("score")
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError("Each ranked document must have a doc_id")
            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not math.isfinite(score)
            ):
                raise ValueError("Each ranked document must have a finite score")
            raw_scores[doc_id] = float(score)
        all_doc_ids.update(raw_scores)
        if not raw_scores:
            normalized_by_retriever.append({})
            continue
        mean = sum(raw_scores.values()) / len(raw_scores)
        variance = (
            sum((score - mean) ** 2 for score in raw_scores.values())
            / len(raw_scores)
        )
        scale = math.sqrt(variance)
        normalized_by_retriever.append(
            {
                doc_id: (score - mean) / scale if scale else 0.0
                for doc_id, score in raw_scores.items()
            }
        )

    combined = []
    for doc_id in all_doc_ids:
        score = sum(
            weight * normalized.get(doc_id, 0.0)
            for weight, normalized in zip(weights, normalized_by_retriever)
        )
        combined.append({"doc_id": doc_id, "score": score})
    combined.sort(key=lambda item: (-item["score"], item["doc_id"]))
    return combined if top_k is None else combined[:top_k]


class HybridRetriever:
    """Combine existing BM25 and Dense retrievers with RRF."""

    def __init__(
        self,
        bm25_retriever: Any,
        dense_retriever: Any,
        rrf_constant: int = 60,
        bm25_candidate_depth: int = 100,
        dense_candidate_depth: int = 100,
    ):
        self._validate_positive_integer(rrf_constant, "rrf_constant")
        self._validate_positive_integer(
            bm25_candidate_depth,
            "bm25_candidate_depth",
        )
        self._validate_positive_integer(
            dense_candidate_depth,
            "dense_candidate_depth",
        )
        if not callable(getattr(bm25_retriever, "search", None)):
            raise TypeError("bm25_retriever must provide search()")
        if not callable(getattr(dense_retriever, "search_many", None)):
            raise TypeError("dense_retriever must provide search_many()")

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_constant = rrf_constant
        self.bm25_candidate_depth = bm25_candidate_depth
        self.dense_candidate_depth = dense_candidate_depth

    @staticmethod
    def _validate_positive_integer(value: int, name: str) -> None:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        return self.search_many([query], top_k=top_k)[0]

    def search_many_with_components(
        self,
        queries: Sequence[str],
        top_k: int = 10,
    ) -> dict[str, list[list[dict]]]:
        """Return component rankings and their RRF fusion for evaluation."""
        self._validate_positive_integer(top_k, "top_k")
        if isinstance(queries, (str, bytes)) or not isinstance(
            queries,
            Sequence,
        ):
            raise TypeError("queries must be a sequence of strings")
        for index, query in enumerate(queries):
            if not isinstance(query, str):
                raise TypeError(f"Query at index {index} must be a string")

        bm25_rankings = [
            self.bm25_retriever.search(
                query,
                top_k=self.bm25_candidate_depth,
            )
            for query in queries
        ]
        dense_rankings = self.dense_retriever.search_many(
            queries,
            top_k=self.dense_candidate_depth,
        )
        if len(dense_rankings) != len(queries):
            raise ValueError(
                "dense_retriever.search_many() returned a different number "
                "of rankings than queries"
            )

        hybrid_rankings = [
            reciprocal_rank_fusion(
                (bm25_ranking, dense_ranking),
                rrf_constant=self.rrf_constant,
                top_k=top_k,
            )
            for bm25_ranking, dense_ranking in zip(
                bm25_rankings,
                dense_rankings,
            )
        ]
        return {
            "bm25": bm25_rankings,
            "dense": dense_rankings,
            "hybrid": hybrid_rankings,
        }

    def search_many(
        self,
        queries: Sequence[str],
        top_k: int = 10,
    ) -> list[list[dict]]:
        return self.search_many_with_components(queries, top_k)["hybrid"]
