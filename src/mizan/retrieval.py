
from rank_bm25 import BM25Okapi

from mizan.normalization import normalize_arabic


class BM25Retriever:
    """BM25-based Arabic text retrieval engine."""

    def __init__(
        self,
        documents: list[dict],
        normalization: str = "basic",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if not documents:
            raise ValueError("Documents cannot be empty")

        self.normalization = normalization
        self.documents = documents

        self.doc_ids = []
        tokenized_documents = []

        for document in documents:
            doc_id = document.get("doc_id")
            text = document.get("text", "")

            if not doc_id:
                raise ValueError("Every document must have a doc_id")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Document {doc_id} has empty or invalid text"
                )

            normalized_text = normalize_arabic(
                text,
                mode=normalization,
            )

            tokens = normalized_text.split()

            self.doc_ids.append(doc_id)
            tokenized_documents.append(tokens)

        self.bm25 = BM25Okapi(
            tokenized_documents,
            k1=k1,
            b=b,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict]:
        """Retrieve the top K documents for a query."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        normalized_query = normalize_arabic(
            query,
            mode=self.normalization,
        )

        query_tokens = normalized_query.split()

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices[:top_k]:
            results.append({
                "doc_id": self.doc_ids[index],
                "score": float(scores[index]),
            })

        return results
