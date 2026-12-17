
# Mizan Dataset Card

## 1. Dataset Overview

- **Dataset Name:** Arabic TyDi QA
- **Hugging Face ID:** asas-ai/tydiqa-ar-secondary_task
- **Language:** Arabic
- **Task:** Question Answering and Information Retrieval
- **Project:** Mizan - Arabic RAG and Agent Evaluation Lab

## 2. Dataset Source

The dataset is loaded from the Hugging Face Datasets Hub.

- **Source:** https://huggingface.co/datasets/asas-ai/tydiqa-ar-secondary_task
- **Original Splits:** train, validation
- **Download Method:** Hugging Face `datasets` library

## 3. Dataset Statistics

| Metric | Count |
|---|---:|
| Original Train Samples | 14,805 |
| Original Validation Samples | 921 |
| Total Questions | 15,726 |
| Unique Documents | 11,320 |
| Total Qrels | 15,726 |
| Questions Without Answers | 0 |
| Duplicate Question IDs | 0 |

## 4. Data Schema

### Corpus

File: `data/processed/corpus.jsonl`

Each record contains:

- `doc_id`: Stable document identifier.
- `title`: Document title.
- `text`: Document content.
- `source`: Original dataset identifier.

### Queries

File: `data/processed/queries.jsonl`

Each record contains:

- `qid`: Unique question identifier.
- `text`: Question text.
- `split`: Evaluation split (`tune` or `test`).
- `answers`: List of reference answers.
- `gold_doc_ids`: Relevant document identifiers.

### Relevance Judgments

File: `data/processed/qrels.tsv`

Four-column format:

`qid    iteration    doc_id    relevance`

## 5. Split Strategy

The original dataset splits are preserved:

| Original Split | Mizan Split | Questions |
|---|---|---:|
| train | tune | 14,805 |
| validation | test | 921 |

No random re-splitting is performed.

## 6. Preprocessing

- Original records are preserved under `data/raw/`.
- Documents are deduplicated using their title and context.
- Document IDs are generated using SHA-256.
- Question IDs are preserved from the source dataset.
- Reference answers are retained.
- Each question is linked to its original source document.
- JSONL files are encoded using UTF-8.

## 7. Data Quality and Leakage Checks

Initial analysis:

- No duplicate question IDs were found.
- No questions without answers were found.
- 124 documents are shared between train and validation.
- No identical question text was found across the two splits.

Document overlap is reported transparently and is not automatically considered leakage because multiple questions may refer to the same source document.

The processed dataset passed automated integrity validation:

- Valid JSONL records.
- Unique document and query IDs.
- Existing gold document references.
- Valid qrels references.
- Consistent tune/test assignments.

## 8. Limitations

- The dataset represents a specific Arabic QA benchmark and does not cover every Arabic dialect or domain.
- The validation split is used as the test split in Mizan; it is not an independent external test set.
- Multiple questions may share the same source document.
- Retrieval performance on this dataset should not be interpreted as universal Arabic RAG performance.

## 9. Licensing

The upstream Hugging Face dataset card declares **Apache-2.0**. The original
TyDi QA release also publishes its dataset and evaluation code under Apache-2.0.
The Mizan repository's MIT license applies to project code and documentation;
it does not replace the dataset's upstream terms or the separate licenses of
pretrained models. The raw and processed dataset files are excluded from Git.

The configured Dense E5 model declares MIT, and the optional BGE multilingual
reranker declares Apache-2.0. Review each upstream model card before
redistributing model weights.

Sources:

- [Arabic TyDi QA dataset card](https://huggingface.co/datasets/asas-ai/tydiqa-ar-secondary_task)
- [Original Google Research TyDi QA repository](https://github.com/google-research-datasets/tydiqa)
- [Multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-base)
- [BGE reranker model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)

## 10. Reproducibility

- Dataset loading: Hugging Face `datasets`
- Dataset identifier: `asas-ai/tydiqa-ar-secondary_task`
- Document ID algorithm: SHA-256
- Project configuration seed: 42
- Processed data format: JSONL and TSV

---

**Maintained by:** Mizan Project  
**Status:** Dataset preparation and integrity validation completed.
