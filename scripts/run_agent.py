"""Run the bounded retrieval agent against the processed corpus."""

import json
import sys
from pathlib import Path

from mizan.agent import RetrievalAgent
from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.gemini import GeminiGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> None:
    if len(sys.argv) < 2 or not " ".join(sys.argv[1:]).strip():
        raise SystemExit(
            'Usage: python scripts/run_agent.py "Arabic question"'
        )
    config = load_config()
    rag_config = config["rag"]
    dense_config = config["dense_retrieval"]
    agent_config = config["agent"]
    documents = load_jsonl(CORPUS_PATH)
    retriever = DenseRetriever(
        documents,
        normalization=dense_config["normalization"],
        model_name=dense_config["model_name"],
        document_batch_size=dense_config["document_batch_size"],
        query_batch_size=dense_config["query_batch_size"],
        device=dense_config["device"],
        cache_enabled=dense_config["cache_enabled"],
        cache_dir=PROJECT_ROOT / dense_config["cache_dir"],
    )
    generator = GeminiGenerator(
        model_name=rag_config["model_name"],
        api_key_env_var=rag_config["api_key_env_var"],
        temperature=0.0,
        max_output_tokens=rag_config["max_output_tokens"],
    )
    try:
        agent = RetrievalAgent(
            retriever,
            generator,
            documents,
            default_k=agent_config["default_k"],
            max_k=agent_config["max_k"],
            max_steps=agent_config["max_steps"],
            token_budget=agent_config["token_budget"],
        )
        response = agent.run(" ".join(sys.argv[1:]))
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    finally:
        generator.close()


if __name__ == "__main__":
    main()
