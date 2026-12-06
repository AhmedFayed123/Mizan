
import hashlib
import json
from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "asas-ai/tydiqa-ar-secondary_task"
SOURCE_NAME = "tydiqa_ar_secondary_task"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / SOURCE_NAME
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def make_doc_id(title: str, context: str) -> str:
    """Generate a stable document ID from its content."""
    content = f"{title.strip()}\n{context.strip()}"

    digest = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()[:16]

    return f"tydi_{digest}"


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records to a UTF-8 JSONL file."""
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def main():
    print("Loading Arabic TyDi QA dataset...")

    dataset = load_dataset(DATASET_NAME)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    corpus = {}
    queries = []
    qrels = []

    splits = {
        "train": "tune",
        "validation": "test",
    }

    for original_split, project_split in splits.items():
        samples = dataset[original_split]

        # Preserve the original downloaded records.
        raw_records = [
            dict(sample)
            for sample in samples
        ]

        write_jsonl(
            RAW_DIR / f"{original_split}.jsonl",
            raw_records,
        )

        for sample in samples:
            title = sample["title"].strip()
            context = sample["context"].strip()
            question = sample["question"].strip()

            doc_id = make_doc_id(title, context)
            qid = sample["id"]

            # Deduplicate documents across both splits.
            corpus[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "text": context,
                "source": SOURCE_NAME,
            }

            answer_texts = sample["answers"]["text"]

            queries.append({
                "qid": qid,
                "text": question,
                "split": project_split,
                "answers": answer_texts,
                "gold_doc_ids": [doc_id],
            })

            qrels.append(
                (qid, doc_id)
            )

        print(
            f"{original_split}: "
            f"{len(samples):,} samples processed"
        )

    # Save processed corpus.
    write_jsonl(
        PROCESSED_DIR / "corpus.jsonl",
        list(corpus.values()),
    )

    # Save processed queries.
    write_jsonl(
        PROCESSED_DIR / "queries.jsonl",
        queries,
    )

    # Save qrels in standard four-column format.
    qrels_path = PROCESSED_DIR / "qrels.tsv"

    with qrels_path.open("w", encoding="utf-8") as file:
        for qid, doc_id in qrels:
            file.write(f"{qid}\t0\t{doc_id}\t1\n")

    print("\n=== Dataset Preparation Summary ===")
    print(f"Total documents: {len(corpus):,}")
    print(f"Total queries: {len(queries):,}")
    print(f"Total qrels: {len(qrels):,}")
    print(f"Tune queries: {sum(q['split'] == 'tune' for q in queries):,}")
    print(f"Test queries: {sum(q['split'] == 'test' for q in queries):,}")

    print("\nGenerated files:")
    print(f"- {RAW_DIR}")
    print(f"- {PROCESSED_DIR / 'corpus.jsonl'}")
    print(f"- {PROCESSED_DIR / 'queries.jsonl'}")
    print(f"- {qrels_path}")

    print("\nDataset preparation completed successfully.")


if __name__ == "__main__":
    main()
