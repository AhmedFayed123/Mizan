
# Mizan

An Arabic RAG and Agent Evaluation Lab.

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

## Status

Under development.
