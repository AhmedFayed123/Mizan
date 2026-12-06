
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def read_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {error}"
                )

    return records


def main():
    print("Loading processed dataset files...")

    corpus = read_jsonl(PROCESSED_DIR / "corpus.jsonl")
    queries = read_jsonl(PROCESSED_DIR / "queries.jsonl")

    qrels_path = PROCESSED_DIR / "qrels.tsv"

    with qrels_path.open("r", encoding="utf-8") as file:
        qrels = [
            line.rstrip("\n").split("\t")
            for line in file
            if line.strip()
        ]

    errors = []

    # 1. Check document IDs.
    doc_ids = [doc["doc_id"] for doc in corpus]
    doc_id_set = set(doc_ids)

    if len(doc_ids) != len(doc_id_set):
        errors.append("Duplicate document IDs found.")

    # 2. Check query IDs.
    query_ids = [query["qid"] for query in queries]
    query_id_set = set(query_ids)

    if len(query_ids) != len(query_id_set):
        errors.append("Duplicate query IDs found.")

    # 3. Check required query fields.
    for query in queries:
        if not query["text"].strip():
            errors.append(f"Empty question: {query['qid']}")

        if not query["answers"]:
            errors.append(f"Question without answers: {query['qid']}")

        if query["split"] not in {"tune", "test"}:
            errors.append(
                f"Invalid split for question: {query['qid']}"
            )

        if not query["gold_doc_ids"]:
            errors.append(
                f"Missing gold documents: {query['qid']}"
            )

        for doc_id in query["gold_doc_ids"]:
            if doc_id not in doc_id_set:
                errors.append(
                    f"Missing document {doc_id} for query {query['qid']}"
                )

    # 4. Check qrels structure and references.
    qrel_pairs = set()

    for row in qrels:
        if len(row) != 4:
            errors.append(f"Invalid qrels row: {row}")
            continue

        qid, iteration, doc_id, relevance = row

        if qid not in query_id_set:
            errors.append(f"Unknown query in qrels: {qid}")

        if doc_id not in doc_id_set:
            errors.append(f"Unknown document in qrels: {doc_id}")

        if iteration != "0" or relevance != "1":
            errors.append(f"Unexpected qrels values: {row}")

        qrel_pairs.add((qid, doc_id))

    # 5. Check query-to-qrels consistency.
    for query in queries:
        for doc_id in query["gold_doc_ids"]:
            if (query["qid"], doc_id) not in qrel_pairs:
                errors.append(
                    f"Missing qrels relation for query: {query['qid']}"
                )

    tune_count = sum(
        query["split"] == "tune" for query in queries
    )

    test_count = sum(
        query["split"] == "test" for query in queries
    )

    print("\n=== Dataset Integrity Report ===")
    print(f"Documents: {len(corpus):,}")
    print(f"Queries: {len(queries):,}")
    print(f"Qrels: {len(qrels):,}")
    print(f"Tune queries: {tune_count:,}")
    print(f"Test queries: {test_count:,}")

    print("\n=== Validation Result ===")

    if errors:
        print(f"FAILED: {len(errors)} issue(s) found.")

        for error in errors[:20]:
            print(f"- {error}")

        raise SystemExit(1)

    print("PASS: All integrity checks passed.")
    print("The processed dataset is ready for the next stage.")


if __name__ == "__main__":
    main()
