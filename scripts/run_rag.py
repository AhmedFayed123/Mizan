import argparse
import json
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.gemini import GeminiGenerator
from mizan.rag import RAGPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"


def load_corpus(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer one question using Dense E5 retrieval and Gemini."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Arabic question; if omitted, the script prompts for one.",
    )
    args = parser.parse_args()
    question = args.question or input("اكتب سؤالك باللغة العربية: ")

    config = load_config()
    rag_config = config["rag"]
    dense_config = config["dense_retrieval"]
    provider = rag_config["llm_provider"].lower()
    if provider != "gemini":
        raise ValueError(f"Unsupported LLM provider: {provider}")

    generator = GeminiGenerator(
        model_name=rag_config["model_name"],
        api_key_env_var=rag_config["api_key_env_var"],
        temperature=rag_config["temperature"],
        max_output_tokens=rag_config["max_output_tokens"],
    )
    try:
        documents = load_corpus(CORPUS_PATH)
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
        print(
            "Dense embedding cache: "
            + ("loaded" if retriever.cache_hit else "built")
        )
        pipeline = RAGPipeline(
            retriever,
            generator,
            documents,
            top_k=rag_config["retrieval_top_k"],
        )
        response = pipeline.answer(question)
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    finally:
        generator.close()


if __name__ == "__main__":
    main()
