
import pytest

from mizan.retrieval import BM25Retriever


@pytest.fixture
def sample_documents():
    return [
        {
            "doc_id": "doc1",
            "title": "الذكاء الاصطناعي",
            "text": "الذكاء الاصطناعي وتعلم الآلة",
            "source": "test",
        },
        {
            "doc_id": "doc2",
            "title": "البرمجة",
            "text": "تعلم البرمجة باستخدام بايثون",
            "source": "test",
        },
        {
            "doc_id": "doc3",
            "title": "تعلم الآلة",
            "text": "تطبيقات تعلم الآلة في تحليل البيانات",
            "source": "test",
        },
    ]


def test_bm25_initialization(sample_documents):
    retriever = BM25Retriever(sample_documents)

    assert len(retriever.doc_ids) == 3


def test_bm25_returns_relevant_document_first(sample_documents):
    retriever = BM25Retriever(sample_documents)

    results = retriever.search("الذكاء الاصطناعي")

    assert results[0]["doc_id"] == "doc1"


def test_bm25_respects_top_k(sample_documents):
    retriever = BM25Retriever(sample_documents)

    results = retriever.search("تعلم", top_k=2)

    assert len(results) == 2


def test_bm25_returns_empty_for_empty_query(sample_documents):
    retriever = BM25Retriever(sample_documents)

    assert retriever.search("   ") == []


def test_bm25_rejects_empty_documents():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_bm25_rejects_invalid_top_k(sample_documents):
    retriever = BM25Retriever(sample_documents)

    with pytest.raises(ValueError):
        retriever.search("الذكاء", top_k=0)


def test_bm25_supports_all_normalization_modes(sample_documents):
    for mode in ("none", "basic", "aggressive", "stem"):
        retriever = BM25Retriever(
            sample_documents,
            normalization=mode,
        )

        assert len(retriever.search("الذكاء")) > 0
