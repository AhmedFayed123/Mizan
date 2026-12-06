# BM25 Normalization Experiments

## Experiment Overview

- Dataset: Arabic TyDi QA (`asas-ai/tydiqa-ar-secondary_task`)
- Corpus size: 11,320 documents
- Evaluation queries: 14,805 (tune split)
- Retrieval algorithm: BM25Okapi
- Top K: 5 and 10
- Metrics: Recall@K, MRR@10, nDCG@10

## Results

| Normalization | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| None | 0.4929 | 0.5592 | 0.3909 | 0.4312 |
| Basic | **0.5131** | **0.5818** | **0.4083** | **0.4499** |
| Aggressive | 0.5130 | 0.5816 | 0.4083 | 0.4499 |
| Stem | 0.4858 | 0.5618 | 0.3756 | 0.4201 |

## Observations

1. Basic normalization achieved the best overall retrieval performance.
2. Aggressive normalization produced nearly identical results, without a meaningful improvement.
3. ISRI stemming reduced retrieval performance on this dataset.
4. Basic normalization improved Recall@10 by 2.26 percentage points compared with no normalization.

## Decision

Use `basic` normalization as the current BM25 baseline configuration.

Keep the other normalization modes available for future experiments.

## Limitations

- Results are measured on the tune split, not the held-out test split.
- These results represent a lexical retrieval baseline and do not establish the performance of semantic retrieval methods.
- Differences are based on the reported rounded metrics.

## Next Experiment

Implement Dense Retrieval using multilingual embeddings and compare its performance against the BM25 baseline.
