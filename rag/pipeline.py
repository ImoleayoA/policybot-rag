"""End-to-end RAG pipeline: retrieve relevant chunks, then generate a grounded
answer, with latency instrumentation for both stages."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .generator import Generator
from .retriever import Retriever, RetrievedChunk


@dataclass
class RAGResult:
    answer: str
    sources: list[RetrievedChunk]
    retrieval_ms: float
    generation_ms: float

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms


class RAGPipeline:
    def __init__(self) -> None:
        self.retriever = Retriever()
        self.generator = Generator()

    def answer(self, question: str, top_k: int = 3) -> RAGResult:
        t0 = time.perf_counter()
        sources = self.retriever.search(question, top_k=top_k)
        t1 = time.perf_counter()
        answer = self.generator.generate(question, [c.text for c in sources])
        t2 = time.perf_counter()
        return RAGResult(
            answer=answer,
            sources=sources,
            retrieval_ms=(t1 - t0) * 1000,
            generation_ms=(t2 - t1) * 1000,
        )
