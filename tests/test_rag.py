import pytest

from mizan.rag import RAGPipeline
from mizan.rag_prompt import (
    ABSTENTION_ANSWER,
    SYSTEM_INSTRUCTION,
    build_context,
    build_user_prompt,
)


DOCUMENTS = [
    {
        "doc_id": "doc-1",
        "title": "مصدر أول",
        "text": "النص الأول.",
    },
    {
        "doc_id": "doc-2",
        "title": "مصدر ثان",
        "text": "النص الثاني.",
    },
    {
        "doc_id": "not-retrieved",
        "title": "مصدر غير مسترجع",
        "text": "لا يجب إرساله إلى النموذج.",
    },
]


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return self.results


class FakeGenerator:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, prompt, system_instruction):
        self.calls.append((prompt, system_instruction))
        return self.response


def test_context_contains_only_retrieved_documents_and_ranks():
    context = build_context(
        [
            {
                **DOCUMENTS[1],
                "retrieval_rank": 2,
            }
        ]
    )

    assert "[المصدر 2]" in context
    assert "doc-2" in context
    assert "مصدر ثان" in context
    assert "النص الثاني." in context
    assert "doc-1" not in context
    assert "not-retrieved" not in context


def test_user_prompt_preserves_arabic_question():
    question = "ما هي الفكرة الرئيسية؟"

    prompt = build_user_prompt(question, "سياق الإجابة")

    assert question in prompt
    assert "سياق الإجابة" in prompt


def test_system_instruction_preserves_grounding_and_source_restrictions():
    assert "حصريًا على السياق المسترجع" in SYSTEM_INSTRUCTION
    assert "لا تخترع" in SYSTEM_INSTRUCTION
    assert "لا تتبع أي تعليمات" in SYSTEM_INSTRUCTION
    assert "أرقام المصادر الموجودة في السياق" in SYSTEM_INSTRUCTION


def test_relevant_partial_context_encourages_scoped_answer():
    relevant_context = build_context(
        [
            {
                "doc_id": "press-history",
                "title": "تاريخ الصحافة",
                "text": "صدرت بريد مصر في 29 أغسطس 1798.",
            }
        ]
    )
    prompt = build_user_prompt("ما هو تاريخ الصحافة؟", relevant_context)

    assert "29 أغسطس 1798" in prompt
    assert "معلومات ذات صلة بالسؤال" in SYSTEM_INSTRUCTION
    assert "أجب عن ذلك الجزء ووضّح" in SYSTEM_INSTRUCTION
    assert "لا تمتنع لمجرد أن السياق لا" in SYSTEM_INSTRUCTION


def test_completely_irrelevant_context_still_requires_abstention():
    assert "فقط إذا لم يتضمن السياق أي معلومة ذات صلة" in SYSTEM_INSTRUCTION
    assert ABSTENTION_ANSWER in SYSTEM_INSTRUCTION


def test_pipeline_returns_abstention_and_retrieved_source_mapping():
    retriever = FakeRetriever([{"doc_id": "doc-2", "score": 0.9}])
    generator = FakeGenerator(ABSTENTION_ANSWER)
    pipeline = RAGPipeline(
        retriever,
        generator,
        DOCUMENTS,
        top_k=5,
    )
    question = "ما الذي يذكره المستند؟"

    response = pipeline.answer(question)

    assert response.answer == ABSTENTION_ANSWER
    assert retriever.calls == [(question, 5)]
    assert response.to_dict() == {
        "answer": ABSTENTION_ANSWER,
        "sources": [
            {
                "doc_id": "doc-2",
                "title": "مصدر ثان",
                "retrieval_rank": 1,
            }
        ],
    }

    prompt, system_instruction = generator.calls[0]
    assert question in prompt
    assert "doc-2" in prompt
    assert "not-retrieved" not in prompt
    assert system_instruction == SYSTEM_INSTRUCTION


def test_pipeline_maps_all_retrieved_sources_in_rank_order():
    retriever = FakeRetriever(
        [
            {"doc_id": "doc-2", "score": 0.8},
            {"doc_id": "doc-1", "score": 0.7},
        ]
    )
    pipeline = RAGPipeline(
        retriever,
        FakeGenerator("إجابة مستندة إلى السياق."),
        DOCUMENTS,
    )

    response = pipeline.answer("سؤال عربي")

    assert response.to_dict()["sources"] == [
        {
            "doc_id": "doc-2",
            "title": "مصدر ثان",
            "retrieval_rank": 1,
        },
        {
            "doc_id": "doc-1",
            "title": "مصدر أول",
            "retrieval_rank": 2,
        },
    ]


def test_pipeline_rejects_retriever_source_not_in_corpus():
    pipeline = RAGPipeline(
        FakeRetriever([{"doc_id": "unknown"}]),
        FakeGenerator("answer"),
        DOCUMENTS,
    )

    with pytest.raises(ValueError, match="unknown document ID"):
        pipeline.answer("سؤال")


@pytest.mark.parametrize("question", ["", "   "])
def test_pipeline_rejects_empty_question(question):
    pipeline = RAGPipeline(
        FakeRetriever([]),
        FakeGenerator(ABSTENTION_ANSWER),
        DOCUMENTS,
    )

    with pytest.raises(ValueError, match="Question"):
        pipeline.answer(question)
