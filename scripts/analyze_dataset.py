
from datasets import load_dataset


DATASET_NAME = "asas-ai/tydiqa-ar-secondary_task"


def main():
    dataset = load_dataset(DATASET_NAME)

    train = dataset["train"]
    validation = dataset["validation"]

    def document_key(sample):
        return (
            sample["title"].strip(),
            sample["context"].strip()
        )

    train_docs = {
        document_key(sample)
        for sample in train
    }

    validation_docs = {
        document_key(sample)
        for sample in validation
    }

    train_questions = {
        sample["question"].strip()
        for sample in train
    }

    validation_questions = {
        sample["question"].strip()
        for sample in validation
    }

    shared_documents = train_docs & validation_docs
    shared_questions = train_questions & validation_questions

    print("=== Cross-Split Leakage Analysis ===")

    print(f"Train documents: {len(train_docs):,}")
    print(f"Validation documents: {len(validation_docs):,}")

    print(f"Shared documents: {len(shared_documents):,}")
    print(f"Shared questions: {len(shared_questions):,}")

    print("\n=== Result ===")

    if shared_questions:
        print("WARNING: Duplicate questions exist across splits.")
    else:
        print("PASS: No duplicate questions across splits.")

    print(
        "Document overlap is reported for analysis; "
        "it is not automatically considered leakage."
    )


if __name__ == "__main__":
    main()
