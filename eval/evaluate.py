"""
Evaluation harness for the RAG pipeline.

Measures:
  1. Retrieval Recall@k — did a chunk from the expected source document appear
     in the top-k retrieved chunks?
  2. Answer keyword accuracy — does the generated answer contain at least one
     of the expected keywords (a cheap proxy for factual correctness without
     needing a human grader or a second LLM-as-judge call)?
  3. Latency — mean/median/p95 retrieval, generation, and total latency in ms.

Run:  python -m eval.evaluate
Writes results to eval/results.json and prints a summary table.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from rag.pipeline import RAGPipeline

EVAL_SET_PATH = Path(__file__).resolve().parent / "eval_set.json"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"
TOP_K = 3


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(round(pct / 100 * (len(values) - 1))))
    return values[idx]


def run_eval() -> dict:
    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    pipeline = RAGPipeline()

    per_question = []
    retrieval_hits = 0
    answer_hits = 0
    retrieval_latencies: list[float] = []
    generation_latencies: list[float] = []
    total_latencies: list[float] = []

    for item in eval_set:
        result = pipeline.answer(item["question"], top_k=TOP_K)
        retrieved_docs = {src.doc_id for src in result.sources}
        retrieval_hit = item["expected_doc"] in retrieved_docs
        answer_lower = result.answer.lower()
        answer_hit = any(kw.lower() in answer_lower for kw in item["keywords"])

        retrieval_hits += int(retrieval_hit)
        answer_hits += int(answer_hit)
        retrieval_latencies.append(result.retrieval_ms)
        generation_latencies.append(result.generation_ms)
        total_latencies.append(result.total_ms)

        per_question.append({
            "question": item["question"],
            "expected_doc": item["expected_doc"],
            "retrieved_docs": list(retrieved_docs),
            "retrieval_hit": retrieval_hit,
            "generated_answer": result.answer,
            "answer_hit": answer_hit,
            "total_ms": round(result.total_ms, 1),
        })

    n = len(eval_set)
    summary = {
        "n_questions": n,
        "top_k": TOP_K,
        "retrieval_recall_at_k": round(retrieval_hits / n, 3),
        "answer_keyword_accuracy": round(answer_hits / n, 3),
        "latency_ms": {
            "retrieval_mean": round(statistics.mean(retrieval_latencies), 1),
            "generation_mean": round(statistics.mean(generation_latencies), 1),
            "total_mean": round(statistics.mean(total_latencies), 1),
            "total_median": round(statistics.median(total_latencies), 1),
            "total_p95": round(percentile(total_latencies, 95), 1),
        },
    }

    output = {"summary": summary, "per_question": per_question}
    RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nFull per-question results written to {RESULTS_PATH}")
    return output


if __name__ == "__main__":
    run_eval()
