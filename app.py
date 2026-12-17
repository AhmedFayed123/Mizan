"""Small Gradio interface for the Arabic grounded RAG pipeline."""

import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.gemini import GeminiGenerator
from mizan.rag import RAGPipeline


PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"


def load_corpus() -> list[dict]:
    if not CORPUS_PATH.is_file():
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_dataset.py")],
            cwd=PROJECT_ROOT,
            check=True,
        )
    with CORPUS_PATH.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


@lru_cache(maxsize=1)
def load_pipeline() -> RAGPipeline:
    config = load_config()
    rag_config = config["rag"]
    dense_config = config["dense_retrieval"]
    documents = load_corpus()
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
        temperature=rag_config["temperature"],
        max_output_tokens=rag_config["max_output_tokens"],
    )
    return RAGPipeline(
        retriever,
        generator,
        documents,
        top_k=rag_config["retrieval_top_k"],
    )


def answer_question(question: str) -> str:
    if not question or not question.strip():
        return "اكتب سؤالًا بالعربية أولًا."
    if not os.getenv("GEMINI_API_KEY"):
        return "إعداد العرض ناقص: عيّن GEMINI_API_KEY في متغيرات البيئة أو أسرار Space."
    response = load_pipeline().answer(question.strip())
    lines = [response.answer, "", "### المصادر"]
    lines.extend(
        f"{source.retrieval_rank}. **{source.title}** — `{source.doc_id}`"
        for source in response.sources
    )
    return "\n".join(lines)


demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(
        label="اسأل سؤالًا بالعربية",
        lines=3,
        placeholder="اكتب سؤالك هنا",
    ),
    outputs=gr.Markdown(label="الإجابة والمصادر"),
    title="ميزان — RAG عربي موثّق",
    description=(
        "يسترجع النظام مقاطع من مجموعة TyDi QA العربية ويجيب اعتمادًا عليها. "
        "قد يمتنع عن الإجابة إذا لم يجد سندًا كافيًا."
    ),
    examples=["ما هي الفكرة الرئيسية في المستندات؟"],
)


if __name__ == "__main__":
    demo.launch()
