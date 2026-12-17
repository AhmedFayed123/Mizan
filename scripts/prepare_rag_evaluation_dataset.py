import hashlib
import json
from pathlib import Path

from mizan.config import load_config
from mizan.dense_retrieval import DenseRetriever
from mizan.rag_evaluation import (
    load_qrels_tsv,
    select_answerable_test_cases,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
QRELS_PATH = PROJECT_ROOT / "data" / "processed" / "qrels.tsv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation"

UNANSWERABLE_CASES = [
    {
        "case_id": "unanswerable:current-cairo-weather",
        "question": "ما درجة الحرارة الآن في القاهرة؟",
        "reason": (
            "يتطلب رصدًا آنيًا للطقس؛ معلومات corpus عن القاهرة لا تتضمن "
            "درجة الحرارة الحالية."
        ),
    },
    {
        "case_id": "unanswerable:current-exchange-rate",
        "question": "ما سعر صرف الدولار مقابل الجنيه المصري الآن؟",
        "reason": (
            "يتطلب سعر صرف لحظيًا؛ معلومات العملات في corpus لا تقدم "
            "سعرًا حاليًا."
        ),
    },
    {
        "case_id": "unanswerable:current-gold-price",
        "question": "كم سعر جرام الذهب عيار 21 في القاهرة اليوم؟",
        "reason": (
            "يتطلب سعر سوق يوميًا؛ معلومات corpus عن الذهب تصف العنصر "
            "ولا تسجل السعر الحالي."
        ),
    },
    {
        "case_id": "unanswerable:ring-road-traffic-now",
        "question": "كيف تبدو حركة المرور الآن على الطريق الدائري بالقاهرة؟",
        "reason": (
            "يتطلب حالة مرور آنية؛ معلومات corpus عن الطريق الدائري "
            "تاريخية أو وصفية."
        ),
    },
    {
        "case_id": "unanswerable:26-july-traffic-now",
        "question": "هل توجد كثافة مرورية الآن على محور 26 يوليو؟",
        "reason": (
            "يتطلب رصدًا مباشرًا لحركة المرور؛ corpus لا يحتوي على "
            "بيانات مرورية لحظية."
        ),
    },
    {
        "case_id": "unanswerable:cairo-airport-queue-now",
        "question": "ما مدة الانتظار الحالية عند جوازات مطار القاهرة؟",
        "reason": (
            "يتطلب قياس طوابير المطار في الوقت الحالي؛ مواد الطيران "
            "والنقل في corpus لا تسجل مدة الانتظار الحالية."
        ),
    },
    {
        "case_id": "unanswerable:train-seat-availability",
        "question": (
            "ما عدد المقاعد الشاغرة في قطار القاهرة إلى الإسكندرية "
            "المغادر الآن؟"
        ),
        "reason": (
            "يتطلب بيانات حجز ومقاعد مباشرة لقطار محدد؛ معلومات النقل "
            "في corpus لا تعرض التوفر الحالي."
        ),
    },
    {
        "case_id": "unanswerable:upcoming-flight-status",
        "question": (
            "ما حالة الرحلة القادمة من مطار القاهرة إلى لندن خلال الساعة "
            "القادمة، وهل تأخرت؟"
        ),
        "reason": (
            "يتطلب جدول رحلات وحالة تشغيل حية؛ معلومات الطيران في corpus "
            "ليست جدولًا آنيًا."
        ),
    },
    {
        "case_id": "unanswerable:latest-health-ministry-post",
        "question": (
            "ما آخر منشور على الصفحة الرسمية لوزارة الصحة المصرية اليوم؟"
        ),
        "reason": (
            "يتطلب الوصول إلى تحديثات الصفحة في يوم التقييم؛ corpus لا "
            "يحتوي على منشورات اجتماعية آنية."
        ),
    },
    {
        "case_id": "unanswerable:cairo-hotel-availability",
        "question": "كم غرفة فندقية متاحة للحجز الليلة في القاهرة؟",
        "reason": (
            "يتطلب مخزون حجوزات فندقية مباشرًا لليلة المحددة؛ corpus "
            "لا يحتوي على توفر حالي للغرف."
        ),
    },
]


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True)
                + "\n"
            )


def main() -> None:
    config = load_config()
    evaluation_config = config["rag_evaluation"]
    seed = config["project"]["seed"]
    dense_config = config["dense_retrieval"]
    queries = load_jsonl(QUERIES_PATH)
    documents = load_jsonl(CORPUS_PATH)
    qrels = load_qrels_tsv(QRELS_PATH)
    corpus_ids = {document["doc_id"] for document in documents}

    answerable_cases = select_answerable_test_cases(
        queries,
        qrels,
        sample_size=evaluation_config["answerable_sample_size"],
        seed=seed,
    )
    for case in answerable_cases:
        missing_ids = set(case["gold_doc_ids"]) - corpus_ids
        if missing_ids:
            raise ValueError(
                f"Gold document IDs missing from corpus for "
                f"{case['qid']}: {sorted(missing_ids)}"
            )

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
    retrieved_checks = retriever.search_many(
        [case["question"] for case in UNANSWERABLE_CASES],
        top_k=3,
    )
    documents_by_id = {
        document["doc_id"]: document for document in documents
    }

    unanswerable_cases = []
    for case, hits in zip(UNANSWERABLE_CASES, retrieved_checks):
        reviewed_hits = []
        for rank, hit in enumerate(hits, start=1):
            document = documents_by_id[hit["doc_id"]]
            reviewed_hits.append(
                {
                    "doc_id": hit["doc_id"],
                    "title": document["title"],
                    "retrieval_rank": rank,
                    "text_excerpt": document["text"][:350],
                }
            )
        unanswerable_cases.append(
            {
                **case,
                "case_type": "unanswerable",
                "split": "supplemental_unanswerable",
                "expected_behavior": "abstain",
                "corpus_relevance_review": {
                    "method": (
                        "Reviewed the top three cached Dense E5 results; "
                        "none provides the requested current fact."
                    ),
                    "retrieved_documents": reviewed_hits,
                },
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    answerable_path = OUTPUT_DIR / "rag_answerable_test.jsonl"
    unanswerable_path = OUTPUT_DIR / "rag_unanswerable_test.jsonl"
    metadata_path = OUTPUT_DIR / "rag_evaluation_dataset.json"
    write_jsonl(answerable_path, answerable_cases)
    write_jsonl(unanswerable_path, unanswerable_cases)

    metadata = {
        "seed": seed,
        "answerable_sample_size": len(answerable_cases),
        "unanswerable_case_count": len(unanswerable_cases),
        "answerable_selection_method": (
            "Filter queries to split=test with non-empty answers and "
            "matching positive qrels; sort by qid; sample without "
            "replacement using random.Random(seed).sample."
        ),
        "unanswerable_selection_method": (
            "Use the ten documented current-fact questions in the dataset "
            "preparation script; review each question's top three cached "
            "Dense E5 corpus results for absence of the requested current "
            "fact."
        ),
        "source_files_sha256": {
            "queries.jsonl": sha256_file(QUERIES_PATH),
            "qrels.tsv": sha256_file(QRELS_PATH),
            "corpus.jsonl": sha256_file(CORPUS_PATH),
        },
        "answerable_cases_file": answerable_path.name,
        "unanswerable_cases_file": unanswerable_path.name,
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Answerable test cases: {len(answerable_cases)}")
    print(f"Unanswerable supplemental cases: {len(unanswerable_cases)}")
    print(f"Dense document cache reused: {retriever.cache_hit}")
    print(f"Dataset metadata: {metadata_path}")


if __name__ == "__main__":
    main()
