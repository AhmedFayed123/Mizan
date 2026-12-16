import json

import numpy as np
import pytest

from mizan.dense_retrieval import DenseRetriever


class FakeEncoder:
    def __init__(self):
        self.calls = []
        self.max_seq_length = 512
        self.model_revision = "fake-commit-1"

    def encode(
        self,
        texts,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar,
    ):
        self.calls.append(
            {
                "texts": texts,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
                "show_progress_bar": show_progress_bar,
            }
        )
        embeddings = np.zeros((len(texts), 768), dtype=np.float32)
        for row, text in enumerate(texts):
            if "alpha" in text or "الفا" in text:
                embeddings[row, 0] = 1.0
            elif "beta" in text:
                embeddings[row, 1] = 1.0
            elif "gamma" in text:
                embeddings[row, 2] = 1.0
        return embeddings


@pytest.fixture
def sample_documents():
    return [
        {"doc_id": "doc1", "text": "alpha"},
        {"doc_id": "doc2", "text": "beta"},
        {"doc_id": "doc3", "text": "gamma"},
    ]


def test_initialization_encodes_normalized_passages(sample_documents):
    encoder = FakeEncoder()

    retriever = DenseRetriever(
        sample_documents,
        model=encoder,
        cache_enabled=False,
    )

    assert retriever.doc_ids == ["doc1", "doc2", "doc3"]
    assert encoder.calls[0]["texts"] == [
        "passage: alpha",
        "passage: beta",
        "passage: gamma",
    ]
    assert encoder.calls[0]["normalize_embeddings"] is True
    assert encoder.calls[0]["batch_size"] == 32


def test_search_returns_scores_and_respects_top_k(sample_documents):
    retriever = DenseRetriever(
        sample_documents,
        model=FakeEncoder(),
        cache_enabled=False,
    )

    results = retriever.search("alpha", top_k=2)

    assert len(results) == 2
    assert results[0]["doc_id"] == "doc1"
    assert results[0]["score"] == pytest.approx(1.0)
    assert set(results[0]) == {"doc_id", "score"}
    assert len(retriever.search("alpha", top_k=10)) == 3


def test_search_returns_empty_for_empty_query(sample_documents):
    encoder = FakeEncoder()
    retriever = DenseRetriever(
        sample_documents,
        model=encoder,
        cache_enabled=False,
    )

    assert retriever.search("   ") == []
    assert retriever.search_many(["", "  "]) == [[], []]
    assert len(encoder.calls) == 1


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_rejects_non_positive_top_k(sample_documents, top_k):
    retriever = DenseRetriever(
        sample_documents,
        model=FakeEncoder(),
        cache_enabled=False,
    )

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("alpha", top_k=top_k)


def test_search_rejects_non_integer_top_k(sample_documents):
    retriever = DenseRetriever(
        sample_documents,
        model=FakeEncoder(),
        cache_enabled=False,
    )

    with pytest.raises(TypeError, match="top_k"):
        retriever.search("alpha", top_k=1.5)


@pytest.mark.parametrize(
    "documents",
    [
        [],
        [{"text": "alpha"}],
        [{"doc_id": "doc1", "text": "  "}],
        [{"doc_id": "", "text": "alpha"}],
    ],
)
def test_initialization_rejects_invalid_documents(documents):
    with pytest.raises(ValueError):
        DenseRetriever(
            documents,
            model=FakeEncoder(),
            cache_enabled=False,
        )


def test_normalization_is_applied_before_e5_prefixes():
    encoder = FakeEncoder()
    retriever = DenseRetriever(
        [{"doc_id": "doc1", "text": "أَلْفا"}],
        normalization="basic",
        model=encoder,
        cache_enabled=False,
    )

    assert encoder.calls[0]["texts"] == ["passage: الفا"]

    retriever.search("أَلْفا")

    assert encoder.calls[1]["texts"] == ["query: الفا"]


def test_search_many_encodes_queries_in_configured_batches(sample_documents):
    encoder = FakeEncoder()
    retriever = DenseRetriever(
        sample_documents,
        query_batch_size=2,
        model=encoder,
        cache_enabled=False,
    )

    results = retriever.search_many(
        ["alpha", "beta", "gamma"],
        top_k=1,
    )

    assert [result[0]["doc_id"] for result in results] == [
        "doc1",
        "doc2",
        "doc3",
    ]
    assert [len(call["texts"]) for call in encoder.calls[1:]] == [2, 1]
    assert all(
        call["batch_size"] == 2 and call["normalize_embeddings"] is True
        for call in encoder.calls[1:]
    )


def build_cached_retriever(documents, encoder, cache_dir, **kwargs):
    return DenseRetriever(
        documents,
        model=encoder,
        cache_dir=cache_dir,
        **kwargs,
    )


def test_first_run_builds_embedding_cache(sample_documents, tmp_path):
    encoder = FakeEncoder()

    retriever = build_cached_retriever(
        sample_documents,
        encoder,
        tmp_path,
    )

    metadata = json.loads(
        (tmp_path / "metadata.json").read_text(encoding="utf-8")
    )
    embedding_path = tmp_path / metadata["embedding_file"]
    embeddings = np.load(embedding_path, allow_pickle=False)

    assert not retriever.cache_hit
    assert len(encoder.calls) == 1
    assert metadata["document_ids"] == retriever.doc_ids
    assert len(metadata["corpus_sha256"]) == 64
    assert len(metadata["document_ids_sha256"]) == 64
    assert len(metadata["embeddings_sha256"]) == 64
    assert metadata["embedding_dimension"] == 768
    assert metadata["embedding_dtype"] == "float32"
    assert metadata["max_sequence_length"] == 512
    assert metadata["model_revision"] == "fake-commit-1"
    assert embeddings.shape == (3, 768)
    assert embeddings.dtype == np.float32


def test_second_run_loads_cache_without_document_encoding(
    sample_documents,
    tmp_path,
):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    second_encoder = FakeEncoder()

    retriever = build_cached_retriever(
        sample_documents,
        second_encoder,
        tmp_path,
    )

    assert retriever.cache_hit
    assert second_encoder.calls == []


@pytest.mark.parametrize(
    ("change", "expected_normalization"),
    [
        ("content", "basic"),
        ("order", "basic"),
        ("model", "basic"),
        ("normalization", "aggressive"),
        ("revision", "basic"),
    ],
)
def test_cache_invalidates_when_identity_changes(
    sample_documents,
    tmp_path,
    change,
    expected_normalization,
):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    changed_documents = [document.copy() for document in sample_documents]
    options = {"normalization": expected_normalization}
    encoder = FakeEncoder()

    if change == "content":
        changed_documents[0]["text"] = "alpha changed"
    elif change == "order":
        changed_documents.reverse()
    elif change == "model":
        options["model_name"] = "another-model"
    elif change == "revision":
        encoder.model_revision = "different-commit"

    retriever = build_cached_retriever(
        changed_documents,
        encoder,
        tmp_path,
        **options,
    )

    assert not retriever.cache_hit
    assert len(encoder.calls) == 1


def test_cache_invalidates_when_embedding_dimension_changes(
    sample_documents,
    tmp_path,
):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    metadata_path = tmp_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["embedding_dimension"] = 384
    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    encoder = FakeEncoder()

    retriever = build_cached_retriever(
        sample_documents,
        encoder,
        tmp_path,
    )

    assert not retriever.cache_hit
    assert len(encoder.calls) == 1


def test_corrupt_json_metadata_rebuilds_cache(sample_documents, tmp_path):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    (tmp_path / "metadata.json").write_text("{broken", encoding="utf-8")
    encoder = FakeEncoder()

    with pytest.warns(RuntimeWarning, match="metadata"):
        retriever = build_cached_retriever(
            sample_documents,
            encoder,
            tmp_path,
        )

    assert not retriever.cache_hit
    assert len(encoder.calls) == 1


def test_non_utf8_metadata_rebuilds_cache(sample_documents, tmp_path):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    (tmp_path / "metadata.json").write_bytes(b"\xff")
    encoder = FakeEncoder()

    with pytest.warns(RuntimeWarning, match="metadata"):
        retriever = build_cached_retriever(
            sample_documents,
            encoder,
            tmp_path,
        )

    assert not retriever.cache_hit
    assert len(encoder.calls) == 1


def test_corrupt_numpy_cache_rebuilds_cache(sample_documents, tmp_path):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    metadata = json.loads(
        (tmp_path / "metadata.json").read_text(encoding="utf-8")
    )
    (tmp_path / metadata["embedding_file"]).write_bytes(b"not a numpy file")
    encoder = FakeEncoder()

    with pytest.warns(RuntimeWarning, match="checksum"):
        retriever = build_cached_retriever(
            sample_documents,
            encoder,
            tmp_path,
        )

    assert not retriever.cache_hit
    assert len(encoder.calls) == 1


def test_cached_retrieval_matches_fresh_embeddings(sample_documents, tmp_path):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    cached_retriever = build_cached_retriever(
        sample_documents,
        FakeEncoder(),
        tmp_path,
    )
    fresh_retriever = DenseRetriever(
        sample_documents,
        model=FakeEncoder(),
        cache_enabled=False,
    )

    cached_results = cached_retriever.search("alpha", top_k=3)
    fresh_results = fresh_retriever.search("alpha", top_k=3)

    assert [result["doc_id"] for result in cached_results] == [
        result["doc_id"] for result in fresh_results
    ]
    assert [result["score"] for result in cached_results] == pytest.approx(
        [result["score"] for result in fresh_results]
    )


def test_disabling_cache_always_encodes_documents(sample_documents, tmp_path):
    build_cached_retriever(sample_documents, FakeEncoder(), tmp_path)
    first_encoder = FakeEncoder()
    second_encoder = FakeEncoder()

    first = build_cached_retriever(
        sample_documents,
        first_encoder,
        tmp_path,
        cache_enabled=False,
    )
    second = build_cached_retriever(
        sample_documents,
        second_encoder,
        tmp_path,
        cache_enabled=False,
    )

    assert not first.cache_hit
    assert not second.cache_hit
    assert len(first_encoder.calls) == 1
    assert len(second_encoder.calls) == 1
