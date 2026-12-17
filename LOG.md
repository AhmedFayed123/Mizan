# Project log

## 2026-12-17 — Evaluation and release readiness

- Added resumable Arabic RAG and bounded-agent evaluation pipelines, seeded
  bootstrap intervals, and a generated experiment report.
- Completed RAG evaluation on 50 answerable and 10 unanswerable cases.
- Completed the weighted BM25/Dense fusion sweep on 150 Tune queries.
- Fixed duplicate component selection in compound agent cases and reran the
  corrected 10-case comparison; the larger agent suites remain pending.
- Added a human calibration sheet and an automated error-analysis artifact.
- Added a Gradio demo entry point, GitHub Actions CI, MIT source license,
  project log, and parking-lot file.
- Dataset validation passed for 11,320 documents, 15,726 queries, and 15,726
  qrels. The test suite passed: 98 tests. Demo import and no-key input checks
  passed; Python compile and Git whitespace checks pass.
- Attempted the 200-query cross-encoder run, then a 10-query CPU smoke run.
  Both were stopped after sustained low CPU throughput before producing
  metrics. No reranker result is included in the report.

## Remaining work

- Run compound and simple agent evaluations at their full planned sizes. These
  require a newly issued `GEMINI_API_KEY`; the key previously shared in chat
  should be rotated and must not be reused.
- Complete manual labels in `reports/human_labels.csv` before reporting judge
  agreement as human-calibrated.
- Review the error audit and expand it to the planned 30 confirmed failures;
  current RAG judge labels identify only five failures in the 50 answerable
  cases, so they do not support a 30-failure claim.
- Publish the demo/Space and record its URL after configuring the secret.
