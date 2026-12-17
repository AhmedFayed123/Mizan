"""Export a blinded answer sample for manual judge calibration."""

import csv
import json
import random
from pathlib import Path

from mizan.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "runs" / "rag_evaluation" / "per_question.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "human_labels.csv"
LABELS = {"correct", "incorrect", "abstain"}


def main() -> None:
    config = load_config()
    seed = config["project"]["seed"]
    with RESULTS_PATH.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    latest = {}
    for record in records:
        latest[record["case_id"]] = record
    answerable = [
        record for record in latest.values()
        if record.get("case_type") == "answerable"
    ]
    sample_size = min(50, len(answerable))
    selected = random.Random(seed).sample(answerable, sample_size)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "case_id",
                "question",
                "reference_answers",
                "answer",
                "human_verdict",
                "notes",
            ),
        )
        writer.writeheader()
        for record in selected:
            writer.writerow(
                {
                    "case_id": record["case_id"],
                    "question": record["question"],
                    "reference_answers": json.dumps(
                        record["reference_answers"], ensure_ascii=False
                    ),
                    "answer": record["answer"],
                    "human_verdict": "",
                    "notes": "",
                }
            )
    print(f"Blinded labels: {OUTPUT_PATH}")
    print(f"Rows: {sample_size}; labels: {', '.join(sorted(LABELS))}")


if __name__ == "__main__":
    main()
