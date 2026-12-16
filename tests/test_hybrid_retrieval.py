import pytest

from mizan.hybrid_retrieval import (
    HybridRetriever,
    reciprocal_rank_fusion,
)


def result_ids(results):
    return [result["doc_id"] for result in results]


def test_rrf_combines_scores_by_one_based_rank():
    fused = reciprocal_rank_fusion(
        [
            [{"doc_id": "a"}, {"doc_id": "b"}],
            [{"doc_id": "b"}, {"doc_id": "c"}],
        ],
        rrf_constant=60,
    )
    by_id = {result["doc_id"]: result["score"] for result in fused}

    assert by_id["a"] == pytest.approx(1 / 61)
    assert by_id["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["c"] == pytest.approx(1 / 62)


def test_rrf_includes_documents_found_in_only_one_ranking():
    fused = reciprocal_rank_fusion(
        [[{"doc_id": "bm25-only"}], [{"doc_id": "dense-only"}]]
    )

    assert set(result_ids(fused)) == {"bm25-only", "dense-only"}
    assert fused[0]["score"] == pytest.approx(1 / 61)
    assert fused[1]["score"] == pytest.approx(1 / 61)


def test_rrf_deduplicates_within_and_across_rankings():
    fused = reciprocal_rank_fusion(
        [
            [
                {"doc_id": "shared", "score": -1000},
                {"doc_id": "shared", "score": 9999},
                {"doc_id": "bm25-only"},
            ],
            [{"doc_id": "shared", "score": 0}],
        ]
    )
    by_id = {result["doc_id"]: result["score"] for result in fused}

    assert result_ids(fused).count("shared") == 1
    assert by_id["shared"] == pytest.approx(1 / 61 + 1 / 61)
    assert by_id["bm25-only"] == pytest.approx(1 / 63)


def test_rrf_ties_use_doc_id_as_deterministic_order():
    fused = reciprocal_rank_fusion(
        [[{"doc_id": "z"}, {"doc_id": "a"}]]
    )

    assert result_ids(fused) == ["z", "a"]

    tied = reciprocal_rank_fusion(
        [[{"doc_id": "z"}], [{"doc_id": "a"}]]
    )
    assert result_ids(tied) == ["a", "z"]


def test_rrf_returns_correct_final_ranking_and_top_k():
    fused = reciprocal_rank_fusion(
        [
            [
                {"doc_id": "a"},
                {"doc_id": "b"},
                {"doc_id": "c"},
            ],
            [
                {"doc_id": "a"},
                {"doc_id": "c"},
                {"doc_id": "b"},
            ],
        ],
        top_k=2,
    )

    assert result_ids(fused) == ["a", "b"]
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 61)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_rrf_rejects_invalid_rrf_constant(value):
    with pytest.raises(ValueError, match="rrf_constant"):
        reciprocal_rank_fusion([], rrf_constant=value)


class FakeBM25Retriever:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return [
            {"doc_id": "shared", "score": 999.0},
            {"doc_id": "bm25-only", "score": 0.1},
        ][:top_k]


class FakeDenseRetriever:
    def __init__(self):
        self.calls = []

    def search_many(self, queries, top_k):
        self.calls.append((list(queries), top_k))
        return [
            [
                {"doc_id": "shared", "score": -1.0},
                {"doc_id": "dense-only", "score": 1.0},
            ][:top_k]
            for _ in queries
        ]


def test_hybrid_retriever_integration_and_component_rankings():
    bm25 = FakeBM25Retriever()
    dense = FakeDenseRetriever()
    retriever = HybridRetriever(
        bm25,
        dense,
        rrf_constant=60,
        bm25_candidate_depth=100,
        dense_candidate_depth=100,
    )

    results = retriever.search_many_with_components(
        ["one", "two"],
        top_k=2,
    )

    assert len(bm25.calls) == 2
    assert all(call[1] == 100 for call in bm25.calls)
    assert dense.calls == [(["one", "two"], 100)]
    assert result_ids(results["hybrid"][0]) == [
        "shared",
        "bm25-only",
    ]
    assert results["hybrid"][0][0]["score"] == pytest.approx(
        1 / 61 + 1 / 61
    )


def test_hybrid_search_returns_one_ranked_list():
    retriever = HybridRetriever(
        FakeBM25Retriever(),
        FakeDenseRetriever(),
    )

    results = retriever.search("query", top_k=1)

    assert len(results) == 1
    assert results[0]["doc_id"] == "shared"


def test_hybrid_retriever_rejects_invalid_candidate_depth():
    with pytest.raises(ValueError, match="bm25_candidate_depth"):
        HybridRetriever(
            FakeBM25Retriever(),
            FakeDenseRetriever(),
            bm25_candidate_depth=0,
        )
