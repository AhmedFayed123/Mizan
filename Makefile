
.PHONY: help test install clean report data retrieval weighted-sweep reranker agent-data agent-eval agent-eval-simple rag-data rag-eval human-labels human-calibration demo validate

help:
	@echo "Mizan available commands:"
	@echo "  make install  - Install project dependencies"
	@echo "  make test     - Run tests"
	@echo "  make report   - Build a Markdown report from existing runs/ artifacts"
	@echo "  make data     - Prepare and validate the TyDi QA dataset"
	@echo "  make retrieval - Run BM25, Dense, and Hybrid evaluations"
	@echo "  make weighted-sweep - Tune weighted fusion on 150 Tune queries"
	@echo "  make reranker - Run the cross-encoder reranker evaluation"
	@echo "  make agent-data - Prepare compound and simple test cases"
	@echo "  make agent-eval - Evaluate 10 compound cases (requires Gemini API key)"
	@echo "  make agent-eval-simple - Evaluate 10 simple controls (requires Gemini API key)"
	@echo "  make rag-data  - Prepare RAG answerable and unanswerable cases"
	@echo "  make rag-eval  - Run RAG evaluation (requires Gemini API key)"
	@echo "  make human-labels - Export a blinded 50-answer calibration sheet"
	@echo "  make human-calibration - Analyze completed human labels"
	@echo "  make demo     - Run the local Gradio demo (requires Gemini API key)"
	@echo "  make validate - Validate the prepared dataset"
	@echo "  make clean    - Remove Python cache files"

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -v

report:
	python scripts/generate_report.py

data:
	python scripts/prepare_dataset.py
	python scripts/validate_dataset.py

retrieval:
	python scripts/run_bm25.py
	python scripts/run_dense.py
	python scripts/run_hybrid.py

weighted-sweep:
	python scripts/run_weighted_sweep.py

reranker:
	python scripts/run_reranker.py

agent-data:
	python scripts/prepare_compound_dataset.py

agent-eval:
	python scripts/run_agent_evaluation.py --case-type compound --limit 10

agent-eval-simple:
	python scripts/run_agent_evaluation.py --case-type simple --limit 10

rag-data:
	python scripts/prepare_rag_evaluation_dataset.py

rag-eval:
	python scripts/run_rag_evaluation.py

human-labels:
	python scripts/export_human_calibration.py

human-calibration:
	python scripts/analyze_human_calibration.py

demo:
	python app.py

validate:
	python scripts/validate_dataset.py

clean:
	python -c "import shutil; from pathlib import Path; [shutil.rmtree(p) for p in Path('.').rglob('__pycache__') if p.is_dir()]"
