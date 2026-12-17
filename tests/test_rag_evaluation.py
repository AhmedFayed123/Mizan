import pytest

from google.genai import errors

from mizan.rag_evaluation import (
    GeminiJudge,
    JudgeAPIError,
    JudgeResponseError,
    aggregate_rag_metrics,
    detect_abstention,
    parse_judge_response,
    select_answerable_test_cases,
    validate_citation_ids,
)
from mizan.rag_prompt import ABSTENTION_ANSWER
from scripts.run_rag_evaluation import build_case_result


def test_fixed_seed_sampling_uses_only_answerable_test_queries():
    queries = [
        {
            "qid": "tune-1",
            "text": "سؤال تدريب",
            "split": "tune",
            "answers": ["إجابة"],
            "gold_doc_ids": ["doc-1"],
        },
        *[
            {
                "qid": f"test-{index}",
                "text": f"سؤال {index}",
                "split": "test",
                "answers": [f"إجابة {index}"],
                "gold_doc_ids": [f"doc-{index}"],
            }
            for index in range(5)
        ],
    ]
    qrels = {
        f"test-{index}": [f"doc-{index}"]
        for index in range(5)
    }

    sample = select_answerable_test_cases(
        queries,
        qrels,
        sample_size=3,
        seed=42,
    )

    assert sample == select_answerable_test_cases(
        queries,
        qrels,
        sample_size=3,
        seed=42,
    )
    assert len(sample) == 3
    assert all(case["split"] == "test" for case in sample)
    assert all(case["expected_behavior"] == "answer" for case in sample)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (ABSTENTION_ANSWER, True),
        (f"  {ABSTENTION_ANSWER}  ", True),
        ("لا توجد إجابة كافية في السياق.", False),
        ("إجابة موثقة.", False),
    ],
)
def test_abstention_uses_exact_configured_message(answer, expected):
    assert detect_abstention(answer) is expected


def test_citation_validation_checks_source_ids_and_rank_mapping():
    retrieved_documents = [
        {
            "doc_id": "tydi_doc_1",
            "title": "عنوان",
            "retrieval_rank": 1,
        }
    ]
    returned_sources = [
        {
            "doc_id": "tydi_doc_1",
            "title": "عنوان",
            "retrieval_rank": 1,
        }
    ]

    valid = validate_citation_ids(
        "الإجابة [المصدر ١] (tydi_doc_1).",
        returned_sources,
        retrieved_documents,
    )
    invalid = validate_citation_ids(
        "الإجابة [المصدر 2] (tydi_unknown).",
        returned_sources,
        retrieved_documents,
    )

    assert valid["valid"] is True
    assert valid["answer_cited_doc_ids"] == ["tydi_doc_1"]
    assert valid["answer_cited_source_ranks"] == [1]
    assert invalid["valid"] is False
    assert "answer_cites_unknown_doc_id:tydi_unknown" in invalid["errors"]
    assert "answer_cites_unknown_source_rank:2" in invalid["errors"]


def test_citation_validation_rejects_mismatched_document_mapping():
    result = validate_citation_ids(
        "إجابة",
        [
            {
                "doc_id": "tydi_doc_1",
                "title": "عنوان خاطئ",
                "retrieval_rank": 2,
            }
        ],
        [
            {
                "doc_id": "tydi_doc_1",
                "title": "العنوان الصحيح",
                "retrieval_rank": 1,
            }
        ],
    )

    assert result["valid"] is False
    assert "source_title_mismatch:tydi_doc_1" in result["errors"]
    assert "source_rank_mismatch:tydi_doc_1" in result["errors"]


def test_aggregate_metrics_separates_answerable_and_unanswerable_cases():
    citation_validity = {"valid": True, "errors": []}
    metrics = aggregate_rag_metrics(
        [
            {
                "case_type": "answerable",
                "abstained": False,
                "citation_id_validity": citation_validity,
                "judge_scores": {
                    "answer_relevance": 1,
                    "faithfulness": 0.8,
                    "citation_support": 0.6,
                },
            },
            {
                "case_type": "answerable",
                "abstained": True,
                "citation_id_validity": citation_validity,
                "judge_scores": {
                    "answer_relevance": 0.4,
                    "faithfulness": 1,
                    "citation_support": 0.8,
                },
            },
            {
                "case_type": "unanswerable",
                "abstained": True,
                "expected_behavior": "abstain",
                "citation_id_validity": citation_validity,
            },
        ]
    )

    assert metrics == {
        "answerable_count": 2,
        "unanswerable_count": 1,
        "answer_relevance_mean": 0.7,
        "faithfulness_mean": 0.9,
        "citation_support_mean": 0.7,
        "citation_id_validity_rate": 1.0,
        "answerable_coverage": 0.5,
        "false_abstention_rate": 0.5,
        "correct_abstention_rate": 1.0,
    }


def test_judge_json_response_is_validated():
    assert parse_judge_response(
        '{"answer_relevance":0.8,"faithfulness":1,'
        '"citation_support":0.5}'
    ) == {
        "answer_relevance": 0.8,
        "faithfulness": 1.0,
        "citation_support": 0.5,
    }
    with pytest.raises(JudgeResponseError, match="valid JSON"):
        parse_judge_response("not json")
    with pytest.raises(JudgeResponseError, match="finite number"):
        parse_judge_response(
            '{"answer_relevance":2,"faithfulness":1,'
            '"citation_support":0.5}'
        )


def test_judge_api_errors_are_reported_not_scored_as_zero():
    class FailedModels:
        def generate_content(self, **kwargs):
            raise errors.APIError(
                500,
                {"error": {"message": "synthetic failure"}},
            )

    class FailedClient:
        models = FailedModels()

    judge = GeminiJudge(FailedClient(), "mock-judge")

    with pytest.raises(JudgeAPIError, match="Gemini judge request failed"):
        judge.evaluate(
            question="سؤال",
            reference_answers=["إجابة مرجعية"],
            answer="إجابة",
            retrieved_documents=[],
            returned_sources=[],
        )


def test_case_execution_judges_only_answerable_cases():
    class FakeResponse:
        answer = "إجابة."

        def to_dict(self):
            return {
                "answer": self.answer,
                "sources": [
                    {
                        "doc_id": "tydi_doc_1",
                        "title": "عنوان",
                        "retrieval_rank": 1,
                    }
                ],
            }

    class FakePipeline:
        def answer(self, question):
            return FakeResponse()

    class FakeJudge:
        calls = 0

        def evaluate(self, **kwargs):
            self.calls += 1
            return {
                "answer_relevance": 1.0,
                "faithfulness": 1.0,
                "citation_support": 1.0,
            }

    judge = FakeJudge()
    documents_by_id = {
        "tydi_doc_1": {
            "doc_id": "tydi_doc_1",
            "title": "عنوان",
            "text": "النص المسترجع.",
        }
    }
    answerable = build_case_result(
        {
            "case_id": "answerable:q1",
            "case_type": "answerable",
            "split": "test",
            "qid": "q1",
            "question": "سؤال",
            "reference_answers": ["إجابة مرجعية"],
            "gold_doc_ids": ["tydi_doc_1"],
            "expected_behavior": "answer",
        },
        FakePipeline(),
        judge,
        documents_by_id,
    )
    unanswerable = build_case_result(
        {
            "case_id": "unanswerable:q1",
            "case_type": "unanswerable",
            "split": "supplemental_unanswerable",
            "question": "سؤال غير مدعوم",
            "expected_behavior": "abstain",
            "reason": "يتطلب معلومة آنية.",
            "corpus_relevance_review": {"reviewed": True},
        },
        FakePipeline(),
        judge,
        documents_by_id,
    )

    assert "judge_scores" in answerable
    assert "judge_scores" not in unanswerable
    assert answerable["retrieved_documents"][0]["text"] == "النص المسترجع."
    assert unanswerable["expected_behavior"] == "abstain"
    assert judge.calls == 1
