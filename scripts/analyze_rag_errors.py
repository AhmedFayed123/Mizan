"""Add exact-match metrics and a retrieval/generation error breakdown."""

import json
import re
from collections import Counter
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.normalization import normalize_arabic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
RESULTS_PATH = PROJECT_ROOT / "runs" / "rag_evaluation" / "per_question.jsonl"
ANSWER_METRICS_PATH = PROJECT_ROOT / "runs" / "rag_evaluation" / "answer_metrics.json"
ERROR_REPORT_PATH = PROJECT_ROOT / "reports" / "error_analysis.md"
PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_answer(text: str) -> str:
    normalized = normalize_arabic(text, mode="basic").lower()
    normalized = PUNCTUATION.sub(" ", normalized)
    return " ".join(normalized.split())


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)
    overlap = Counter(predicted_tokens) & Counter(reference_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(predicted_tokens)
    recall = common / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def latest_records(path: Path) -> list[dict]:
    records = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records[record["case_id"]] = record
    return list(records.values())


def main() -> None:
    config = load_config()
    dense_config = config["dense_retrieval"]
    documents = [
        json.loads(line)
        for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = [
        record for record in latest_records(RESULTS_PATH)
        if record.get("case_type") == "answerable"
    ]
    retriever = DenseRetriever(
        documents,
        normalization=dense_config["normalization"],
        model_name=dense_config["model_name"],
        document_batch_size=dense_config["document_batch_size"],
        query_batch_size=dense_config["query_batch_size"],
        device=dense_config["device"],
        cache_enabled=dense_config["cache_enabled"],
        cache_dir=PROJECT_ROOT / dense_config["cache_dir"],
    )
    top50 = retriever.search_many(
        [record["question"] for record in records],
        top_k=50,
    )

    analyzed = []
    for record, ranking in zip(records, top50):
        retrieved_top50 = [result["doc_id"] for result in ranking]
        retrieved_top5 = [
            result["doc_id"] for result in record["retrieved_documents"]
        ]
        gold_ids = set(record["gold_doc_ids"])
        normalized_references = [
            normalize_answer(answer)
            for answer in record["reference_answers"]
        ]
        normalized_prediction = normalize_answer(record["answer"])
        exact_match = float(
            any(normalized_prediction == ref for ref in normalized_references)
        )
        f1 = max(
            token_f1(record["answer"], reference)
            for reference in record["reference_answers"]
        )
        containment = float(
            any(
                ref and ref in normalized_prediction
                for ref in normalized_references
            )
        )
        if not gold_ids.intersection(retrieved_top50):
            error_type = "retrieval_miss"
        elif not gold_ids.intersection(retrieved_top5):
            error_type = "ranking_miss"
        elif (
            record["abstained"]
            or record["judge_scores"]["answer_relevance"] < 0.5
            or record["judge_scores"]["faithfulness"] < 0.5
        ):
            error_type = "generation_error"
        elif not containment and f1 < 0.2:
            error_type = "label_or_normalization_issue"
        else:
            error_type = None
        analyzed.append(
            {
                "case_id": record["case_id"],
                "qid": record.get("qid"),
                "question": record["question"],
                "answer": record["answer"],
                "reference_answers": record["reference_answers"],
                "gold_doc_ids": sorted(gold_ids),
                "retrieved_top5": retrieved_top5,
                "retrieved_top50": retrieved_top50,
                "exact_match": exact_match,
                "token_f1": f1,
                "containment": containment,
                "judge_scores": record["judge_scores"],
                "error_type": error_type,
            }
        )

    ANSWER_METRICS_PATH.write_text(
        json.dumps(analyzed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    failures = [record for record in analyzed if record["error_type"]]
    counts = Counter(record["error_type"] for record in failures)
    lines = [
        "# RAG Error Analysis",
        "",
        f"Answerable test cases analyzed: {len(analyzed)}",
        f"Cases with a categorized failure: {len(failures)}",
        "",
        "| Error type | Count |",
        "| --- | ---: |",
    ]
    for error_type in (
        "retrieval_miss",
        "ranking_miss",
        "generation_error",
        "label_or_normalization_issue",
    ):
        lines.append(f"| {error_type} | {counts[error_type]} |")
    lines += ["", "## Failure cases", ""]
    for record in failures[:30]:
        lines += [
            f"### {record['case_id']} — {record['error_type']}",
            "",
            f"Question: {record['question']}",
            f"Answer: {record['answer']}",
            f"References: {'; '.join(record['reference_answers'])}",
            f"Exact match: {record['exact_match']:.0f}; "
            f"token F1: {record['token_f1']:.3f}; "
            f"containment: {record['containment']:.0f}",
            "",
        ]
    lines += [
        "## Method limits",
        "",
        "Top-50 and top-5 labels use gold document IDs. Generation failures "
        "use the judge's 0.5 relevance/faithfulness threshold. Label issues "
        "are candidate cases for human review, not confirmed annotation errors.",
        "",
    ]
    ERROR_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Answer metrics: {ANSWER_METRICS_PATH}")
    print(f"Error analysis: {ERROR_REPORT_PATH}")
    print(json.dumps(dict(counts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
