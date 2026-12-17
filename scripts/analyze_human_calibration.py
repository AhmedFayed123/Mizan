"""Compare human labels with the predeclared rubric-derived judge labels."""

import csv
import json
from pathlib import Path

from mizan.evaluation_stats import cohens_kappa


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = PROJECT_ROOT / "reports" / "human_labels.csv"
RESULTS_PATH = PROJECT_ROOT / "runs" / "rag_evaluation" / "per_question.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "runs" / "rag_evaluation" / "human_calibration.json"
ALLOWED_LABELS = {"correct", "incorrect", "abstain"}


def main() -> None:
    with RESULTS_PATH.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    latest = {record["case_id"]: record for record in records}
    with LABELS_PATH.open(encoding="utf-8-sig", newline="") as file:
        labels = list(csv.DictReader(file))

    judged = []
    for row in labels:
        human = row.get("human_verdict", "").strip().lower()
        if human not in ALLOWED_LABELS:
            raise ValueError(
                f"Invalid or missing human_verdict for {row.get('case_id')}"
            )
        record = latest.get(row.get("case_id"))
        if record is None or "judge_scores" not in record:
            raise ValueError(f"Missing judge result for {row.get('case_id')}")
        if record["abstained"]:
            proxy_verdict = "abstain"
        else:
            scores = record["judge_scores"]
            proxy_verdict = (
                "correct"
                if scores["answer_relevance"] >= 0.5
                and scores["faithfulness"] >= 0.5
                else "incorrect"
            )
        judged.append((human, proxy_verdict))

    human_labels = [pair[0] for pair in judged]
    judge_labels = [pair[1] for pair in judged]
    agreement = sum(
        human == judge for human, judge in judged
    ) / len(judged)
    result = {
        "sample_size": len(judged),
        "raw_agreement": agreement,
        "cohens_kappa": cohens_kappa(human_labels, judge_labels),
        "judge_label_rule": (
            "abstain when the system abstains; otherwise correct when both "
            "answer_relevance and faithfulness scores are at least 0.5"
        ),
        "interpretation": (
            "This compares human labels with a fixed threshold applied to "
            "judge dimensions; it is not a separately elicited judge verdict."
        ),
    }
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
