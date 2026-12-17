"""Compare one-shot RAG, fixed workflow, and the bounded agent."""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from mizan.agent import RetrievalAgent
from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.evaluation_stats import bootstrap_mean_interval
from mizan.gemini import GeminiGenerator
from mizan.rag import RAGPipeline
from mizan.rag_evaluation import GeminiJudge
from mizan.rag_prompt import SYSTEM_INSTRUCTION, build_context, build_user_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "agent_evaluation"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_corpus() -> list[dict]:
    return load_jsonl(CORPUS_PATH)


def load_saved_records(path: Path, expected_ids: set[str]) -> dict[str, dict]:
    latest = {}
    if not path.is_file():
        return latest
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"Invalid saved evaluation record at line {line_number}")
        case_id = record.get("case_id")
        if case_id not in expected_ids:
            raise ValueError(f"Unexpected saved evaluation case: {case_id}")
        latest[case_id] = record
    return latest


def run_fixed_workflow(case: dict, retriever, generator, documents_by_id, k: int):
    retrieved = {}
    for component in case["components"]:
        for result in retriever.search(component["question"], top_k=k):
            doc_id = result["doc_id"]
            document = documents_by_id.get(doc_id)
            if document is not None:
                retrieved.setdefault(doc_id, document)
    ranked_documents = [
        {
            "doc_id": doc_id,
            "title": document["title"],
            "text": document["text"],
            "retrieval_rank": rank,
        }
        for rank, (doc_id, document) in enumerate(retrieved.items(), start=1)
    ]
    context = build_context(ranked_documents)
    prompt = build_user_prompt(case["question"], context)
    answer = generator.generate(prompt, system_instruction=SYSTEM_INSTRUCTION)
    return answer, ranked_documents, len(case["components"]), len(prompt) // 4


def score_components(case: dict, answer: str, retrieved_docs: list[dict], judge):
    component_scores = []
    for component in case["components"]:
        scores = judge.evaluate(
            question=component["question"],
            reference_answers=component["reference_answers"],
            answer=answer,
            retrieved_documents=retrieved_docs,
            returned_sources=[
                {
                    "doc_id": document["doc_id"],
                    "title": document["title"],
                    "retrieval_rank": document["retrieval_rank"],
                }
                for document in retrieved_docs
            ],
        )
        component_scores.append(scores)
    return component_scores


def mean_scores(scores: list[dict]) -> dict[str, float]:
    if not scores:
        return {}
    fields = scores[0]
    return {
        name: sum(record[name] for record in scores) / len(scores)
        for name in fields
    }


def summarize_run(records: list[dict], seed: int) -> dict:
    summary = {}
    for variant in ("v0_rag", "v2_workflow", "v3_agent"):
        rows = [record[variant] for record in records]
        fields = (
            "answer_relevance",
            "faithfulness",
            "citation_support",
        )
        quality = {
            field: [
                row["mean_judge_scores"][field]
                for row in rows
                if row["mean_judge_scores"]
            ]
            for field in fields
        }
        summary[variant] = {
            "case_count": len(rows),
            "judge_score_intervals": {
                field: bootstrap_mean_interval(values, seed=seed)
                for field, values in quality.items()
                if values
            },
            "mean_generator_calls": sum(
                row["generator_calls"] for row in rows
            ) / len(rows),
            "mean_retrieval_tool_calls": sum(
                row["retrieval_tool_calls"] for row in rows
            ) / len(rows),
            "mean_estimated_tokens": sum(
                row["estimated_tokens"] for row in rows
            ) / len(rows),
            "latency_ms": {
                "p50": sorted(row["latency_ms"] for row in rows)[
                    (len(rows) - 1) // 2
                ],
                "mean": sum(row["latency_ms"] for row in rows) / len(rows),
            },
        }
    return summary


def evaluate_variant(
    variant: str,
    case: dict,
    rag: RAGPipeline,
    retriever,
    agent: RetrievalAgent,
    generator: GeminiGenerator,
    judge: GeminiJudge,
    documents_by_id: dict[str, dict],
    k: int,
    on_generated=None,
) -> dict:
    started = time.perf_counter()
    if variant == "v0_rag":
        response = rag.answer(case["question"])
        answer = response.answer
        retrieved_docs = [
            {
                "doc_id": source.doc_id,
                "title": source.title,
                "text": documents_by_id[source.doc_id]["text"],
                "retrieval_rank": source.retrieval_rank,
            }
            for source in response.sources
        ]
        generator_calls = 1
        estimated_tokens = len(case["question"]) // 4 + sum(
            len(document["text"]) // 4 for document in retrieved_docs
        )
        tool_calls = 1
    elif variant == "v2_workflow":
        answer, retrieved_docs, tool_calls, estimated_tokens = run_fixed_workflow(
            case, retriever, generator, documents_by_id, k
        )
        generator_calls = 1
    else:
        response = agent.run(case["question"])
        answer = response.answer
        estimated_tokens = response.estimated_tokens
        generator_calls = len(response.traces)
        tool_calls = sum(
            trace.get("tool") == "search" for trace in response.traces
        )
        retrieved_docs = [
            {
                "doc_id": doc_id,
                "title": documents_by_id[doc_id]["title"],
                "text": documents_by_id[doc_id]["text"],
                "retrieval_rank": rank,
            }
            for rank, doc_id in enumerate(response.retrieved_doc_ids, start=1)
            if doc_id in documents_by_id
        ]

    result = {
        "variant": variant,
        "answer": answer,
        "generator_calls": generator_calls,
        "retrieval_tool_calls": tool_calls,
        "estimated_tokens": estimated_tokens,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "retrieved_doc_ids": [document["doc_id"] for document in retrieved_docs],
        "retrieved_documents": retrieved_docs,
    }
    if on_generated is not None:
        on_generated(result)
    judged = score_components(case, answer, retrieved_docs, judge)
    result["component_judge_scores"] = judged
    result["mean_judge_scores"] = mean_scores(judged)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--case-type",
        choices=("compound", "simple"),
        default="compound",
    )
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")

    config = load_config()
    rag_config = config["rag"]
    dense_config = config["dense_retrieval"]
    agent_config = config["agent"]
    cases_path = EVALUATION_DIR / (
        "compound_test.jsonl"
        if args.case_type == "compound"
        else "simple_control_test.jsonl"
    )
    cases = load_jsonl(cases_path)[: args.limit]
    if not cases:
        raise SystemExit(
            f"No cases found at {cases_path}. Prepare the compound dataset first."
        )

    documents = load_corpus()
    documents_by_id = {document["doc_id"]: document for document in documents}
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
    generator = GeminiGenerator(
        model_name=rag_config["model_name"],
        api_key_env_var=rag_config["api_key_env_var"],
        temperature=rag_config["temperature"],
        max_output_tokens=rag_config["max_output_tokens"],
    )
    judge = GeminiJudge(generator.client, config["rag_evaluation"]["judge_model_name"])
    rag = RAGPipeline(
        retriever,
        generator,
        documents,
        top_k=rag_config["retrieval_top_k"],
    )
    agent = RetrievalAgent(
        retriever,
        generator,
        documents,
        default_k=agent_config["default_k"],
        max_k=agent_config["max_k"],
        max_steps=agent_config["max_steps"],
        token_budget=agent_config["token_budget"],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{args.case_type}_limit_{args.limit}.jsonl"
    config_path = OUTPUT_DIR / f"{args.case_type}_limit_{args.limit}_config.json"
    metrics_path = OUTPUT_DIR / f"{args.case_type}_limit_{args.limit}_metrics.json"
    run_config = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_type": args.case_type,
        "case_count": len(cases),
        "source_file": cases_path.name,
        "cases_sha256": hashlib.sha256(
            cases_path.read_bytes()
        ).hexdigest(),
        "variants": ["v0_rag", "v2_workflow", "v3_agent"],
        "judge_model": config["rag_evaluation"]["judge_model_name"],
        "generation_model": rag_config["model_name"],
        "retrieval_model": dense_config["model_name"],
        "token_counts": "Estimates only; SDK usage metadata is unavailable.",
    }
    case_ids = {case["case_id"] for case in cases}
    all_records_by_id = load_saved_records(output_path, case_ids)
    if config_path.exists() and all_records_by_id:
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        if any(
            previous_config.get(key) != run_config.get(key)
            for key in (
                "case_type",
                "case_count",
                "source_file",
                "variants",
                "judge_model",
                "generation_model",
                "retrieval_model",
                "cases_sha256",
            )
        ):
            raise ValueError(
                "Saved Agent results use a different config; choose a new "
                "case limit or move the existing run artifacts first."
            )
    config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    open_mode = "a" if output_path.exists() else "w"
    with output_path.open(open_mode, encoding="utf-8") as output:
        for index, case in enumerate(cases, start=1):
            case_id = case["case_id"]
            record = all_records_by_id.get(
                case_id,
                {"case_id": case_id, "case_type": args.case_type},
            )
            for variant in ("v0_rag", "v2_workflow", "v3_agent"):
                saved_variant = record.get(variant)
                if saved_variant is None:
                    print(
                        f"Evaluating {index}/{len(cases)} {case_id}: {variant}"
                    )

                    def save_generated(result: dict) -> None:
                        record[variant] = result
                        all_records_by_id[case_id] = record
                        output.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
                        output.flush()

                    record[variant] = evaluate_variant(
                        variant,
                        case,
                        rag,
                        retriever,
                        agent,
                        generator,
                        judge,
                        documents_by_id,
                        agent_config["default_k"],
                        on_generated=save_generated,
                    )
                elif "component_judge_scores" not in saved_variant:
                    print(f"Resuming judgment for {case_id}: {variant}")
                    component_scores = score_components(
                        case,
                        saved_variant["answer"],
                        saved_variant["retrieved_documents"],
                        judge,
                    )
                    saved_variant["component_judge_scores"] = component_scores
                    saved_variant["mean_judge_scores"] = mean_scores(
                        component_scores
                    )
                all_records_by_id[case_id] = record
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
    all_records = [all_records_by_id[case["case_id"]] for case in cases]
    if any(
        not all(variant in record for variant in ("v0_rag", "v2_workflow", "v3_agent"))
        for record in all_records
    ):
        raise ValueError("Agent evaluation remains incomplete; rerun to resume")
    metrics = summarize_run(all_records, config["project"]["seed"])
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    generator.close()
    print(f"Results: {output_path}")
    print(f"Run config: {config_path}")
    print(f"Aggregate metrics: {metrics_path}")


if __name__ == "__main__":
    main()
