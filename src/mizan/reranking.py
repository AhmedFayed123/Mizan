"""Cross-encoder reranking for a bounded candidate set."""

from collections.abc import Sequence
from typing import Any


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        model: Any = None,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device)
        if not callable(getattr(model, "predict", None)):
            raise TypeError("model must provide predict()")
        self.model = model
        self.model_name = model_name
        self.device = device

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict],
        documents_by_id: dict[str, dict],
        *,
        top_k: int = 10,
        batch_size: int = 16,
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        for name, value in (("top_k", top_k), ("batch_size", batch_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        pairs = []
        candidate_ids = []
        for candidate in candidates:
            doc_id = candidate.get("doc_id")
            document = documents_by_id.get(doc_id)
            if not isinstance(doc_id, str) or document is None:
                raise ValueError(f"Candidate document not found: {doc_id}")
            text = f"{document.get('title', '')}\n{document.get('text', '')}"
            pairs.append((query, text))
            candidate_ids.append(doc_id)
        if not pairs:
            return []
        scores = self.model.predict(pairs, batch_size=batch_size)
        if len(scores) != len(candidate_ids):
            raise ValueError("Cross-encoder returned an unexpected score count")
        ranked = [
            {"doc_id": doc_id, "score": float(score)}
            for doc_id, score in zip(candidate_ids, scores)
        ]
        ranked.sort(key=lambda result: (-result["score"], result["doc_id"]))
        return ranked[:top_k]
