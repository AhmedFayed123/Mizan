
from datasets import load_dataset


DATASET_NAME = "asas-ai/tydiqa-ar-secondary_task"


def main():
    print("Loading Arabic TyDi QA dataset...")

    dataset = load_dataset(DATASET_NAME)

    print("\nDataset splits:")
    for split_name, split_data in dataset.items():
        print(f"{split_name}: {len(split_data):,} samples")

    print("\nDataset features:")
    print(dataset["train"].features)

    print("\nFirst training sample:")
    sample = dataset["train"][0]

    for key, value in sample.items():
        print(f"\n{key}:")
        print(value)

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()
