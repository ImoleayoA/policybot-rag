"""Vector-search retriever: embeds a query and returns the top-k most similar chunks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    score: float


class Retriever:
    def __init__(self) -> None:
        meta_path = INDEX_DIR / "meta.json"
        if not meta_path.exists():
            from .ingest import build_index
            build_index()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(meta["embedding_model"])
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        q_emb = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, indices = self.index.search(q_emb, top_k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append(RetrievedChunk(doc_id=chunk["doc_id"], text=chunk["text"], score=float(score)))
        return results
