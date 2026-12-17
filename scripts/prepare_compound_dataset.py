"""Build fixed compound and simple-control sets from held-out QA queries."""

import hashlib
import json
import random
from pathlib import Path

from mizan.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 1.0


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_compound_cases(
    queries: list[dict],
    *,
    sample_size: int,
    control_size: int,
    seed: int,
    max_question_jaccard: float = 0.3,
) -> tuple[list[dict], list[dict]]:
    eligible = [
        query for query in queries
        if query.get("split") == "test"
        and query.get("text", "").strip()
        and query.get("answers")
        and query.get("gold_doc_ids")
    ]
    if len(eligible) < control_size or len(eligible) < 2:
        raise ValueError("Not enough answerable test queries for compound set")

    randomizer = random.Random(seed)
    randomizer.shuffle(eligible)
    compounds = []
    used_qids = set()
    for left_index, left in enumerate(eligible):
        if len(compounds) >= sample_size:
            break
        if left["qid"] in used_qids:
            continue
        left_docs = set(left["gold_doc_ids"])
        for right in eligible[left_index + 1 :]:
            if right["qid"] in used_qids:
                continue
            if left_docs & set(right["gold_doc_ids"]):
                continue
            if token_jaccard(left["text"], right["text"]) > max_question_jaccard:
                continue
            component_ids = sorted((str(left["qid"]), str(right["qid"])))
            compounds.append(
                {
                    "case_id": "compound:" + "+".join(component_ids),
                    "case_type": "compound",
                    "split": "test",
                    "question": f"{left['text'].strip()} وكمان {right['text'].strip()}",
                    "reference_answers": [
                        *left["answers"],
                        *right["answers"],
                    ],
                    "gold_doc_ids": sorted(
                        left_docs | set(right["gold_doc_ids"])
                    ),
                    "components": [
                        {
                            "qid": left["qid"],
                            "question": left["text"],
                            "reference_answers": left["answers"],
                            "gold_doc_ids": left["gold_doc_ids"],
                        },
                        {
                            "qid": right["qid"],
                            "question": right["text"],
                            "reference_answers": right["answers"],
                            "gold_doc_ids": right["gold_doc_ids"],
                        },
                    ],
                }
            )
            used_qids.update((left["qid"], right["qid"]))
            break

    if len(compounds) != sample_size:
        raise ValueError(
            f"Requested {sample_size} compound cases; built {len(compounds)}. "
            "Reduce the sample size or adjust the documented similarity filter."
        )

    control_candidates = [
        query for query in eligible if query["qid"] not in used_qids
    ]
    if len(control_candidates) < control_size:
        raise ValueError(
            "Not enough unused test queries remain for the simple control set"
        )
    controls = [
        {
            "case_id": f"simple:{query['qid']}",
            "case_type": "simple",
            "split": "test",
            "question": query["text"],
            "reference_answers": query["answers"],
            "gold_doc_ids": query["gold_doc_ids"],
            "components": [
                {
                    "qid": query["qid"],
                    "question": query["text"],
                    "reference_answers": query["answers"],
                    "gold_doc_ids": query["gold_doc_ids"],
                }
            ],
        }
        for query in control_candidates[:control_size]
    ]
    return compounds, controls


def main() -> None:
    config = load_config()
    settings = config["agent_evaluation"]
    seed = config["project"]["seed"]
    queries = load_jsonl(QUERIES_PATH)
    compounds, controls = build_compound_cases(
        queries,
        sample_size=settings["compound_sample_size"],
        control_size=settings["control_sample_size"],
        seed=seed,
        max_question_jaccard=settings["max_question_jaccard"],
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    compound_path = OUTPUT_DIR / "compound_test.jsonl"
    control_path = OUTPUT_DIR / "simple_control_test.jsonl"
    write_jsonl(compound_path, compounds)
    write_jsonl(control_path, controls)
    digest = hashlib.sha256(QUERIES_PATH.read_bytes()).hexdigest()
    metadata = {
        "seed": seed,
        "source_split": "test",
        "source_queries_sha256": digest,
        "compound_count": len(compounds),
        "simple_control_count": len(controls),
        "pair_constraints": [
            "component gold document IDs are disjoint",
            f"question token Jaccard <= {settings['max_question_jaccard']}",
        ],
        "compound_file": compound_path.name,
        "control_file": control_path.name,
    }
    metadata_path = OUTPUT_DIR / "compound_evaluation_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Compound cases: {len(compounds)} -> {compound_path}")
    print(f"Simple controls: {len(controls)} -> {control_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
