"""Build a Markdown summary from experiment artifacts already in runs/."""

import json
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "runs"
REPORT_PATH = PROJECT_ROOT / "reports" / "experiment_report.md"


def read_json(relative_path: str):
    path = RUNS_DIR / relative_path
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def metric_table(rows: list[tuple[str, dict]], metrics: tuple[str, ...]) -> str:
    header = "| System | " + " | ".join(metrics) + " |"
    divider = "| --- | " + " | ".join("---:" for _ in metrics) + " |"
    body = []
    for name, values in rows:
        rendered = [f"{values[key]:.4f}" if key in values else "—" for key in metrics]
        body.append("| " + name + " | " + " | ".join(rendered) + " |")
    return "\n".join([header, divider, *body])


def main() -> None:
    rows = []
    for label, path in (
        ("BM25", "bm25/basic_metrics.json"),
        ("Dense E5", "dense/basic_metrics.json"),
        ("Hybrid RRF", "hybrid/basic_metrics.json"),
    ):
        metrics = read_json(path)
        if metrics is not None:
            rows.append((label, metrics))

    if not rows:
        raise SystemExit(
            "No retrieval results found. Run the retrieval scripts first."
        )

    rag_metrics = read_json("rag_evaluation/aggregate_metrics.json")
    rag_intervals = read_json("rag_evaluation/bootstrap_intervals.json")
    weighted = read_json("hybrid/weighted_alpha_sweep.json")
    reranker = read_json("reranker/evaluation.json")
    agent_compound = read_json("agent_evaluation/compound_limit_200_metrics.json")
    if agent_compound is None:
        agent_compound = read_json("agent_evaluation/compound_limit_10_metrics.json")
    compound_limit = (
        agent_compound.get("v0_rag", {}).get("case_count", 10)
        if agent_compound
        else 10
    )
    agent_simple = read_json("agent_evaluation/simple_limit_100_metrics.json")
    if agent_simple is None:
        agent_simple = read_json("agent_evaluation/simple_limit_10_metrics.json")
    simple_limit = (
        agent_simple.get("v0_rag", {}).get("case_count", 10)
        if agent_simple
        else 10
    )
    error_analysis = None
    error_path = PROJECT_ROOT / "reports" / "error_analysis.md"
    if error_path.is_file():
        error_analysis = error_path.read_text(encoding="utf-8")
    timestamp = datetime.now(timezone.utc).isoformat()
    content = [
        "# Mizan Experiment Report",
        "",
        f"Generated at: `{timestamp}`",
        "",
        "## Retrieval",
        "",
        "Metrics are copied from the latest artifacts in `runs/`; this report "
        "does not rerun experiments. Confirm the split and run configuration "
        "in the corresponding artifacts before comparing results.",
        "",
        metric_table(rows, ("recall@5", "recall@10", "mrr@10", "ndcg@10")),
        "",
    ]
    if weighted is not None:
        content += [
            "### Weighted hybrid sweep (tune split)",
            "",
            "Alpha is the BM25 weight; beta is `1 - alpha`. Select the "
            "configuration using tune results only.",
            "",
            "| BM25 alpha | Recall@10 | MRR@10 | nDCG@10 |",
            "| ---: | ---: | ---: | ---: |",
        ]
        for alpha, values in weighted["alpha_sweep"].items():
            content.append(
                f"| {alpha} | {values['recall@10']:.4f} | "
                f"{values['mrr@10']:.4f} | {values['ndcg@10']:.4f} |"
            )
        content.append("")

    if reranker is not None:
        content += [
            "### Cross-encoder reranker",
            "",
            f"Tune queries: {reranker['query_count']}; "
            f"candidate depth: {reranker['candidate_depth']}; "
            f"device: {reranker['device']}.",
            "",
            "| System | nDCG@10 mean | 95% CI | Recall@10 mean | 95% CI |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for system, label in (
            ("hybrid", "Hybrid"),
            ("hybrid_reranked", "Hybrid + reranker"),
        ):
            values = reranker["metrics"][system]["intervals"]
            ndcg = values["ndcg@10"]
            recall = values["recall@10"]
            content.append(
                f"| {label} | {ndcg['mean']:.4f} | "
                f"[{ndcg['lower']:.4f}, {ndcg['upper']:.4f}] | "
                f"{recall['mean']:.4f} | "
                f"[{recall['lower']:.4f}, {recall['upper']:.4f}] |"
            )
        latency = reranker["reranker_latency_ms"]
        content += [
            "",
            f"Reranker latency: p50 {latency['p50']:.1f} ms; "
            f"p95 {latency['p95']:.1f} ms.",
            "",
        ]

    for case_type, metrics, sample_limit in (
        ("Compound", agent_compound, compound_limit),
        ("Simple control", agent_simple, simple_limit),
    ):
        if metrics is None:
            continue
        content += [
            f"### Agent comparison: {case_type}",
            "",
            f"Cases evaluated: {sample_limit} (full planned set: "
            f"{'yes' if sample_limit == (200 if case_type == 'Compound' else 100) else 'no'}).",
            "Judge scores are model ratings; token counts are estimates. "
            "Run configuration and raw cases are stored under `runs/agent_evaluation/`.",
            "",
            "| Variant | Answer relevance | Faithfulness | Citation support | "
            "Mean estimated tokens | Mean retrieval calls | Mean latency ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for variant, label in (
            ("v0_rag", "V0 RAG"),
            ("v2_workflow", "V2 Workflow"),
            ("v3_agent", "V3 Agent"),
        ):
            row = metrics[variant]
            scores = row["judge_score_intervals"]
            quality = [
                f"{scores[name]['mean']:.3f}"
                for name in (
                    "answer_relevance",
                    "faithfulness",
                    "citation_support",
                )
            ]
            content.append(
                f"| {label} | " + " | ".join(quality) + " | "
                f"{row['mean_estimated_tokens']:.0f} | "
                f"{row['mean_retrieval_tool_calls']:.2f} | "
                f"{row['latency_ms']['mean']:.0f} |"
            )
        content.append("")

    if error_analysis is not None:
        content += ["## Error analysis", "", "Full case details: `reports/error_analysis.md`.", ""]
        for line in error_analysis.splitlines():
            if line.startswith("Cases with a categorized failure:"):
                content.append(line)
                break

    if rag_metrics is None:
        content += [
            "## Generation and abstention",
            "",
            "No RAG evaluation artifact found. Run `python "
            "scripts/run_rag_evaluation.py` to add these results.",
            "",
        ]
    else:
        content += ["## Generation and abstention", "", "```json"]
        content.append(json.dumps(rag_metrics, ensure_ascii=False, indent=2))
        content += ["```", ""]
        if rag_intervals is not None:
            content += [
                "Bootstrap confidence intervals (95%; percentile, 1,000 "
                "resamples):",
                "",
                "| Metric | Mean | Lower | Upper | n |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for name, interval in rag_intervals["intervals"].items():
                content.append(
                    f"| {name} | {interval['mean']:.4f} | "
                    f"{interval['lower']:.4f} | {interval['upper']:.4f} | "
                    f"{interval['n']} |"
                )
            content.append("")

    content += [
        "## Interpretation limits",
        "",
        "- This report summarizes available artifacts; missing experiments "
        "are not treated as zero.",
        "- Confidence intervals are available only for experiments that "
        "store per-query results; baseline retrieval aggregates do not include "
        "them. Results from different splits are not combined.",
        "- RAG judge scores are model judgments and require human calibration "
        "before strong quality claims.",
        "- The planned 30 confirmed error cases are not available: the current "
        "50-case RAG audit categorizes only its observed failures.",
        "- Full agent comparisons, reranker results, human agreement, and "
        "hosted-demo publication appear only after their artifacts exist.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(content), encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
