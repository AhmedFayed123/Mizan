from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.evaluation_stats import bootstrap_mean_interval
from mizan.gemini import GeminiGenerator
from mizan.rag import RAGPipeline
from mizan.rag_evaluation import (
    GeminiJudge,
    aggregate_rag_metrics,
    detect_abstention,
    validate_citation_ids,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
EVALUATION_DATA_DIR = PROJECT_ROOT / "data" / "evaluation"
ANSWERABLE_CASES_PATH = (
    EVALUATION_DATA_DIR / "rag_answerable_test.jsonl"
)
UNANSWERABLE_CASES_PATH = (
    EVALUATION_DATA_DIR / "rag_unanswerable_test.jsonl"
)
DATASET_METADATA_PATH = (
    EVALUATION_DATA_DIR / "rag_evaluation_dataset.json"
)
OUTPUT_DIR = PROJECT_ROOT / "runs" / "rag_evaluation"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def load_resume_records(
    results_path: Path,
    config_path: Path,
    current_config: dict,
    expected_case_ids: set[str],
) -> list[dict]:
    if not results_path.exists():
        return []
    if not config_path.exists():
        raise ValueError(
            "Existing per-question results have no run config; move them "
            "aside before starting a new evaluation."
        )
    previous_config = json.loads(config_path.read_text(encoding="utf-8"))
    dynamic_fields = {"started_at_utc", "resumed_at_utc", "completed_case_count"}
    previous_stable = {
        key: value
        for key, value in previous_config.items()
        if key not in dynamic_fields
    }
    current_stable = {
        key: value
        for key, value in current_config.items()
        if key not in dynamic_fields
    }
    if previous_stable != current_stable:
        raise ValueError(
            "Existing results were produced with a different evaluation "
            "config. Move them aside before running a fresh evaluation."
        )

    latest_by_id = {}
    lines = results_path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if line_number == len(lines):
                break
            raise ValueError(
                f"Invalid JSON in existing result line {line_number}"
            )
        case_id = record.get("case_id")
        if case_id not in expected_case_ids:
            raise ValueError(f"Unexpected existing case result: {case_id}")
        latest_by_id[case_id] = record
    return list(latest_by_id.values())


def build_case_result(
    case: dict,
    pipeline: RAGPipeline,
    judge: GeminiJudge | None,
    documents_by_id: dict[str, dict],
) -> dict:
    response = pipeline.answer(case["question"])
    response_dict = response.to_dict()
    retrieved_documents = []
    for source in response_dict["sources"]:
        document = documents_by_id.get(source["doc_id"])
        if document is None:
            raise ValueError(
                f"Returned source is not in corpus: {source['doc_id']}"
            )
        retrieved_documents.append(
            {
                "doc_id": source["doc_id"],
                "title": document["title"],
                "text": document["text"],
                "retrieval_rank": source["retrieval_rank"],
            }
        )

    record = {
        "case_id": case["case_id"],
        "case_type": case["case_type"],
        "split": case["split"],
        "qid": case.get("qid"),
        "question": case["question"],
        "reference_answers": case.get("reference_answers"),
        "gold_doc_ids": case.get("gold_doc_ids"),
        "expected_behavior": case["expected_behavior"],
        "retrieved_documents": retrieved_documents,
        "answer": response.answer,
        "returned_sources": response_dict["sources"],
        "citation_id_validity": validate_citation_ids(
            response.answer,
            response_dict["sources"],
            retrieved_documents,
        ),
        "abstained": detect_abstention(response.answer),
    }

    if case["case_type"] == "answerable":
        if judge is not None:
            record["judge_scores"] = judge.evaluate(
                question=case["question"],
                reference_answers=case["reference_answers"],
                answer=response.answer,
                retrieved_documents=retrieved_documents,
                returned_sources=response_dict["sources"],
            )
    elif case["case_type"] == "unanswerable":
        record["unanswerable_reason"] = case["reason"]
        record["corpus_relevance_review"] = case[
            "corpus_relevance_review"
        ]
    else:
        raise ValueError(f"Unknown evaluation case type: {case['case_type']}")

    return record


def score_case_record(
    case: dict,
    record: dict,
    judge: GeminiJudge,
) -> dict:
    record["judge_scores"] = judge.evaluate(
        question=case["question"],
        reference_answers=case["reference_answers"],
        answer=record["answer"],
        retrieved_documents=record["retrieved_documents"],
        returned_sources=record["returned_sources"],
    )
    record.pop("judge_error", None)
    return record


def main() -> None:
    config = load_config()
    rag_config = config["rag"]
    dense_config = config["dense_retrieval"]
    evaluation_config = config["rag_evaluation"]
    seed = config["project"]["seed"]
    answerable_cases = load_jsonl(ANSWERABLE_CASES_PATH)
    unanswerable_cases = load_jsonl(UNANSWERABLE_CASES_PATH)
    dataset_metadata = json.loads(
        DATASET_METADATA_PATH.read_text(encoding="utf-8")
    )

    if any(
        case.get("split") != "test"
        or case.get("case_type") != "answerable"
        for case in answerable_cases
    ):
        raise ValueError(
            "Answerable evaluation cases must come only from the test split"
        )
    if any(
        case.get("split") != "supplemental_unanswerable"
        or case.get("case_type") != "unanswerable"
        or case.get("expected_behavior") != "abstain"
        for case in unanswerable_cases
    ):
        raise ValueError("Invalid supplemental unanswerable evaluation cases")
    if len(answerable_cases) != evaluation_config["answerable_sample_size"]:
        raise ValueError("Answerable evaluation dataset has an unexpected size")
    if len(unanswerable_cases) != 10:
        raise ValueError("Expected exactly 10 unanswerable cases")
    if rag_config["llm_provider"].lower() != "gemini":
        raise ValueError("RAG evaluation currently supports Gemini only")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTPUT_DIR / "per_question.jsonl"
    metrics_path = OUTPUT_DIR / "aggregate_metrics.json"
    intervals_path = OUTPUT_DIR / "bootstrap_intervals.json"
    run_config_path = OUTPUT_DIR / "evaluation_config.json"
    run_config = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "answerable_case_count": len(answerable_cases),
        "unanswerable_case_count": len(unanswerable_cases),
        "dataset_metadata": dataset_metadata,
        "seed": seed,
        "generation": {
            "provider": rag_config["llm_provider"],
            "model": rag_config["model_name"],
            "temperature": rag_config["temperature"],
            "max_output_tokens": rag_config["max_output_tokens"],
        },
        "retrieval": {
            "model": dense_config["model_name"],
            "normalization": dense_config["normalization"],
            "top_k": rag_config["retrieval_top_k"],
            "cache_directory": dense_config["cache_dir"],
        },
        "judge": {
            "provider": "gemini",
            "model": evaluation_config["judge_model_name"],
            "structured_output": "application/json",
            "scores": [
                "answer_relevance",
                "faithfulness",
                "citation_support",
            ],
        },
        "abstention_detection": (
            "True when the exact configured Arabic abstention sentence "
            "occurs in the stripped answer."
        ),
        "aggregation": "Macro mean over cases in each applicable group.",
        "api_call_estimate": (
            f"{len(answerable_cases) + len(unanswerable_cases)} generation "
            f"calls and {len(answerable_cases)} judge calls."
        ),
        "google_genai_sdk_version": importlib.metadata.version("google-genai"),
    }
    cases = [*answerable_cases, *unanswerable_cases]
    records = load_resume_records(
        results_path,
        run_config_path,
        run_config,
        {case["case_id"] for case in cases},
    )
    records_by_id = {record["case_id"]: record for record in records}
    run_config["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    if run_config_path.exists():
        previous_config = json.loads(
            run_config_path.read_text(encoding="utf-8")
        )
        run_config["started_at_utc"] = previous_config.get(
            "started_at_utc", run_config["started_at_utc"]
        )
        run_config["resumed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_config_path, run_config)

    generator = GeminiGenerator(
        model_name=rag_config["model_name"],
        api_key_env_var=rag_config["api_key_env_var"],
        temperature=rag_config["temperature"],
        max_output_tokens=rag_config["max_output_tokens"],
    )
    try:
        documents = load_jsonl(CORPUS_PATH)
        documents_by_id = {
            document["doc_id"]: document for document in documents
        }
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
        print(
            "Dense embedding cache: "
            + ("loaded" if retriever.cache_hit else "rebuilt")
        )
        pipeline = RAGPipeline(
            retriever,
            generator,
            documents,
            top_k=rag_config["retrieval_top_k"],
        )
        judge = GeminiJudge(
            generator.client,
            model_name=evaluation_config["judge_model_name"],
        )

        open_mode = "a" if results_path.exists() else "w"
        with results_path.open(open_mode, encoding="utf-8") as result_file:
            for index, case in enumerate(cases, start=1):
                case_id = case["case_id"]
                record = records_by_id.get(case_id)
                if record is None:
                    print(
                        f"Generating {index}/{len(cases)}: {case_id}"
                    )
                    record = build_case_result(
                        case,
                        pipeline,
                        None,
                        documents_by_id,
                    )
                    records_by_id[case_id] = record
                    result_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    result_file.flush()
                if (
                    case["case_type"] == "answerable"
                    and "judge_scores" not in record
                ):
                    print(f"Judging {index}/{len(cases)}: {case_id}")
                    record = score_case_record(case, record, judge)
                    records_by_id[case_id] = record
                    result_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    result_file.flush()

        records = [records_by_id[case["case_id"]] for case in cases]
        run_config["completed_case_count"] = len(records)
        write_json(run_config_path, run_config)
        metrics = aggregate_rag_metrics(records)
        write_json(metrics_path, metrics)
        answerable_records = [
            record for record in records if record["case_type"] == "answerable"
        ]
        unanswerable_records = [
            record for record in records if record["case_type"] == "unanswerable"
        ]
        metric_values = {
            "answer_relevance": [
                record["judge_scores"]["answer_relevance"]
                for record in answerable_records
            ],
            "faithfulness": [
                record["judge_scores"]["faithfulness"]
                for record in answerable_records
            ],
            "citation_support": [
                record["judge_scores"]["citation_support"]
                for record in answerable_records
            ],
            "answerable_coverage": [
                float(not record["abstained"])
                for record in answerable_records
            ],
            "false_abstention_rate": [
                float(record["abstained"])
                for record in answerable_records
            ],
            "correct_abstention_rate": [
                float(record["abstained"])
                for record in unanswerable_records
            ],
            "hallucination_rate_unanswerable": [
                float(not record["abstained"])
                for record in unanswerable_records
            ],
            "citation_id_validity": [
                float(record["citation_id_validity"]["valid"])
                for record in records
            ],
        }
        intervals = {
            name: bootstrap_mean_interval(values, seed=seed)
            for name, values in metric_values.items()
        }
        write_json(
            intervals_path,
            {
                "method": "Percentile bootstrap over cases, stratified by metric group",
                "seed": seed,
                "confidence_level": 0.95,
                "resamples": 1000,
                "intervals": intervals,
            },
        )
    finally:
        generator.close()

    print(f"Metrics: {metrics_path}")
    print(f"Bootstrap intervals: {intervals_path}")
    print(f"Per-question results: {results_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
