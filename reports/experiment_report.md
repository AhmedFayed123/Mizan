# Mizan Experiment Report

Generated at: `2026-12-17T17:20:25.206669+00:00`

## Retrieval

Metrics are copied from the latest artifacts in `runs/`; this report does not rerun experiments. Confirm the split and run configuration in the corresponding artifacts before comparing results.

| System | recall@5 | recall@10 | mrr@10 | ndcg@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.5131 | 0.5818 | 0.4083 | 0.4499 |
| Dense E5 | 0.9102 | 0.9419 | 0.8141 | 0.8456 |
| Hybrid RRF | 0.7443 | 0.8280 | 0.5983 | 0.6535 |

### Weighted hybrid sweep (tune split)

Alpha is the BM25 weight; beta is `1 - alpha`. Select the configuration using tune results only.

| BM25 alpha | Recall@10 | MRR@10 | nDCG@10 |
| ---: | ---: | ---: | ---: |
| 0.0 | 0.9333 | 0.7891 | 0.8250 |
| 0.1 | 0.9333 | 0.7976 | 0.8314 |
| 0.2 | 0.9267 | 0.7966 | 0.8291 |
| 0.3 | 0.9267 | 0.7927 | 0.8263 |
| 0.4 | 0.9267 | 0.7723 | 0.8105 |
| 0.5 | 0.9267 | 0.7514 | 0.7943 |
| 0.6 | 0.8867 | 0.7047 | 0.7495 |
| 0.7 | 0.8600 | 0.6347 | 0.6889 |
| 0.8 | 0.7533 | 0.5219 | 0.5770 |
| 0.9 | 0.6600 | 0.4811 | 0.5240 |
| 1.0 | 0.6000 | 0.4224 | 0.4652 |

### Agent comparison: Compound

Cases evaluated: 10 (full planned set: no).
Judge scores are model ratings; token counts are estimates. Run configuration and raw cases are stored under `runs/agent_evaluation/`.

| Variant | Answer relevance | Faithfulness | Citation support | Mean estimated tokens | Mean retrieval calls | Mean latency ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 RAG | 0.780 | 0.803 | 0.755 | 603 | 1.00 | 7578 |
| V2 Workflow | 0.730 | 0.685 | 0.685 | 1531 | 2.00 | 15336 |
| V3 Agent | 0.325 | 0.350 | 0.300 | 3902 | 1.60 | 40089 |

## Error analysis

Full case details: `reports/error_analysis.md`.

Cases with a categorized failure: 5
## Generation and abstention

```json
{
  "answerable_count": 50,
  "unanswerable_count": 10,
  "answer_relevance_mean": 0.992,
  "faithfulness_mean": 0.98,
  "citation_support_mean": 0.95,
  "citation_id_validity_rate": 1.0,
  "answerable_coverage": 0.92,
  "false_abstention_rate": 0.08,
  "correct_abstention_rate": 1.0
}
```

Bootstrap confidence intervals (95%; percentile, 1,000 resamples):

| Metric | Mean | Lower | Upper | n |
| --- | ---: | ---: | ---: | ---: |
| answer_relevance | 0.9920 | 0.9800 | 1.0000 | 50 |
| faithfulness | 0.9800 | 0.9500 | 1.0000 | 50 |
| citation_support | 0.9500 | 0.9000 | 0.9900 | 50 |
| answerable_coverage | 0.9200 | 0.8400 | 0.9800 | 50 |
| false_abstention_rate | 0.0800 | 0.0200 | 0.1600 | 50 |
| correct_abstention_rate | 1.0000 | 1.0000 | 1.0000 | 10 |
| hallucination_rate_unanswerable | 0.0000 | 0.0000 | 0.0000 | 10 |
| citation_id_validity | 1.0000 | 1.0000 | 1.0000 | 60 |

## Interpretation limits

- This report summarizes available artifacts; missing experiments are not treated as zero.
- Confidence intervals are available only for experiments that store per-query results; baseline retrieval aggregates do not include them. Results from different splits are not combined.
- RAG judge scores are model judgments and require human calibration before strong quality claims.
- The planned 30 confirmed error cases are not available: the current 50-case RAG audit categorizes only its observed failures.
- Full agent comparisons, reranker results, human agreement, and hosted-demo publication appear only after their artifacts exist.
