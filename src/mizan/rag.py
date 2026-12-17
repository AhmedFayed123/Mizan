from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mizan.rag_prompt import (
    SYSTEM_INSTRUCTION,
    build_context,
    build_user_prompt,
)


@dataclass(frozen=True)
class RAGSource:
    doc_id: str
    title: str
    retrieval_rank: int


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    sources: list[RAGSource]

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": [
                {
                    "doc_id": source.doc_id,
                    "title": source.title,
                    "retrieval_rank": source.retrieval_rank,
                }
                for source in self.sources
            ],
        }


class RAGPipeline:
    """Retrieve supporting documents and generate a grounded answer."""

    def __init__(
        self,
        retriever: Any,
        generator: Any,
        documents: Sequence[dict],
        top_k: int = 5,
    ):
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")
        if not callable(getattr(retriever, "search", None)):
            raise TypeError("retriever must provide search()")
        if not callable(getattr(generator, "generate", None)):
            raise TypeError("generator must provide generate()")

        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.documents_by_id = {}
        for document in documents:
            doc_id = document.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError("Every document must have a non-empty doc_id")
            if doc_id in self.documents_by_id:
                raise ValueError(f"Duplicate document ID: {doc_id}")
            self.documents_by_id[doc_id] = document

    def answer(self, question: str) -> RAGResponse:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string")

        retrieved = self.retriever.search(
            question,
            top_k=self.top_k,
        )
        context_documents = []
        sources = []
        for rank, result in enumerate(retrieved, start=1):
            doc_id = result.get("doc_id")
            document = self.documents_by_id.get(doc_id)
            if document is None:
                raise ValueError(
                    f"Retriever returned unknown document ID: {doc_id}"
                )
            title = document.get("title")
            text = document.get("text")
            source = RAGSource(
                doc_id=doc_id,
                title=title,
                retrieval_rank=rank,
            )
            sources.append(source)
            context_documents.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "text": text,
                    "retrieval_rank": rank,
                }
            )

        context = build_context(context_documents)
        prompt = build_user_prompt(question, context)
        generated_answer = self.generator.generate(
            prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )
        if not isinstance(generated_answer, str) or not generated_answer.strip():
            raise ValueError("Generator returned an empty answer")

        return RAGResponse(
            answer=generated_answer.strip(),
            sources=sources,
        )
