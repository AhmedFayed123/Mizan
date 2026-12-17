
---
title: Mizan Arabic RAG Demo
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Mizan

An Arabic RAG and Agent Evaluation Lab.

[![CI](https://github.com/AhmedFayed123/Mizan/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedFayed123/Mizan/actions/workflows/ci.yml)

## Overview

Mizan is a Python-based experimental project for building and
evaluating Arabic Retrieval-Augmented Generation (RAG) systems
and simple AI agents.

## Project Goals

- Build an Arabic evaluation dataset.
- Compare BM25, Dense, and Hybrid retrieval.
- Evaluate answer quality and faithfulness.
- Measure abstention when evidence is insufficient.
- Experiment with simple agent workflows.

## Project Structure

- `configs/`: Project configuration.
- `data/`: Raw and processed datasets.
- `notebooks/`: Experiments and analysis.
- `scripts/`: Data preparation scripts.
- `src/mizan/`: Main Python package.
- `tests/`: Automated tests.
- `runs/`: Experiment outputs.

## Retrieval baselines

Run the BM25 tune evaluation with:

```powershell
python scripts/run_bm25.py
```

Run Dense E5 with:

```powershell
python scripts/run_dense.py
```

Dense Retrieval uses `intfloat/multilingual-e5-base` on CPU by default.
Document embeddings are cached under `cache/dense/` and reused when the
corpus and model configuration match.

Run the BM25 + Dense E5 Reciprocal Rank Fusion evaluation with:

```powershell
python scripts/run_hybrid.py
```

The Hybrid tune evaluation uses RRF constant 60 and candidate depths of
100 for each retriever. Evaluation outputs are written under `runs/`.
Tune weighted fusion separately on a fixed, seeded sample of 150 Tune queries:

```powershell
python scripts/run_weighted_sweep.py
```

The sweep evaluates BM25 weights from 0.0 to 1.0 in 0.1 increments, using
per-query z-score normalization. Results are saved to
`runs/hybrid/weighted_alpha_sweep.json`.

## Grounded Arabic RAG

Install the project dependencies and set `GEMINI_API_KEY` in the
environment. `.env.example` documents the required key name; the application
reads the key directly from the environment and does not load `.env` files.

In PowerShell, set the key for the current session and ask a question:

```powershell
$env:GEMINI_API_KEY = "your_api_key"
python scripts/run_rag.py "ما هي الفكرة الرئيسية في المستندات؟"
```

The pipeline retrieves five documents with Dense E5, then asks the configured
Gemini model to answer only from that context. The JSON response includes the
answer and the retrieved document IDs, titles, and ranks.

### RAG evaluation

Prepare a reproducible evaluation set from 50 answerable `test` queries and
10 separately documented unanswerable cases:

```powershell
python scripts/prepare_rag_evaluation_dataset.py
```

Set `GEMINI_API_KEY` in the environment, then run generation and judging:

```powershell
python scripts/run_rag_evaluation.py
```

The dataset preparation step is available as `make rag-data`.

The evaluation reuses the Dense E5 embedding cache and writes per-question
results, aggregate metrics, and run configuration under
`runs/rag_evaluation/`. It also calculates seeded 95% percentile bootstrap
intervals for answer quality, coverage, abstention, hallucination, and citation
validity. It makes one generation request per case and one additional judge
request per answerable case.

Export a blinded 50-answer sheet for manual calibration with
`python scripts/export_human_calibration.py`. Fill `human_verdict` with
`correct`, `incorrect`, or `abstain`, then run
`python scripts/analyze_human_calibration.py` for agreement and Cohen's kappa.
The analysis derives a verdict from answer relevance and faithfulness scores
at a fixed 0.5 threshold; it reports this as a proxy, not as a direct judge
verdict.

The current generated metrics and error audit are linked from
[`reports/experiment_report.md`](reports/experiment_report.md) and
[`reports/error_analysis.md`](reports/error_analysis.md). The current audit
identifies five categorized cases from the 50 answerable RAG cases; it is not
presented as the 30 confirmed failures specified in the original plan.

### Experiment report

After running the retrieval baselines and, optionally, the RAG evaluation,
generate a Markdown summary from the artifacts currently under `runs/`:

```powershell
make report
```

The report is written to `reports/experiment_report.md`. This command only
summarizes existing results; it does not download data, run models, or make
API calls. Missing RAG evaluation results are identified in the report.

## Bounded retrieval agent

Run the ReAct-style agent on a question (including compound questions) with
the same `GEMINI_API_KEY` setup:

```powershell
python scripts/run_agent.py "ما أوجه الشبه بين السؤال الأول والسؤال الثاني؟"
```

The agent can search and finish, with a six-step limit, repeated-query guard,
and an 8,000-token **character-based estimate** budget. The trace records
estimated rather than provider-reported token use because the current client
does not expose usage metadata.

### Agent experiment

Prepare the fixed held-out compound set and its disjoint simple controls:

```powershell
python scripts/prepare_compound_dataset.py
```

Compare V0 one-shot RAG, V2 fixed workflow, and V3 agent on a small ten-case
compound sample:

```powershell
$env:GEMINI_API_KEY = "your_api_key"
python scripts/run_agent_evaluation.py --case-type compound --limit 10
python scripts/run_agent_evaluation.py --case-type simple --limit 10
```

The evaluation records per-component judge scores, generator and retrieval
calls, latency, and estimated token use. Use `--limit 200` for the full
compound set and `--limit 100` for simple controls. The judge score is a model
rating, not a human correctness label.

### Cross-encoder reranker

Evaluate the configured multilingual cross-encoder on 200 Tune queries:

```powershell
python scripts/run_reranker.py
```

The run compares Hybrid top 10 with reranked top 10 from 50 candidates and
records nDCG/Recall confidence intervals plus p50/p95 reranker latency. It
downloads the configured model on first use.
On CPU, use `python scripts/run_reranker.py --limit 10` for a smoke-sized run;
the smaller run is saved separately and is not used as the full evaluation.

## Interactive demo

Install the demo extra, set `GEMINI_API_KEY`, and launch the Gradio interface:

```powershell
python -m pip install -e ".[demo]"
$env:GEMINI_API_KEY = "your_api_key"
python app.py
```

The first request prepares the dataset if it is missing and loads the Dense E5
model. For a Hugging Face Space, configure `GEMINI_API_KEY` as a Space secret;
never put it in the repository. Publishing the Space itself requires the
project owner's Hugging Face account.

## Limitations and licenses

- This is a benchmark lab for the Arabic TyDi QA secondary task, not a claim of
  general Arabic or dialect-wide performance. The validation split is used as
  the held-out test split, and 124 source documents overlap between the
  original train and validation splits.
- RAG quality and agent comparisons use Gemini as a judge. Human calibration
  is pending until the blinded labels are completed; generated scores are not
  human correctness labels.
- The corrected agent comparison currently covers only ten compound cases.
  Full compound and simple-control runs need a valid Gemini API key.
- CPU reranker measurements are hardware-specific; no reranker result is
  reported until its run completes.
- The repository code is MIT licensed. The upstream TyDi QA dataset declares
  Apache-2.0; see [`DATA_CARD.md`](DATA_CARD.md). Pretrained model licenses
  remain governed by their individual model cards.

## Reproducible checks

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m compileall -q src scripts
python scripts/validate_dataset.py
python scripts/generate_report.py
```

## Status

Core retrieval, RAG evaluation, and a bounded agent are implemented. Items
that still need external credentials, human labels, a completed CPU reranker
run, or publication are listed in [`LOG.md`](LOG.md).
