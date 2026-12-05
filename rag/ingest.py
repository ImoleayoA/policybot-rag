"""
Ingestion pipeline: load markdown docs, chunk them, embed each chunk with a
sentence-transformers model, and persist a FAISS index + chunk metadata to disk.

Run directly:  python -m rag.ingest
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"
INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking parameters. Paragraph-based chunking with a small overlap keeps each
# chunk topically coherent (important for retrieval precision) while the
# overlap avoids losing context that straddles a paragraph boundary.
MAX_CHUNK_CHARS = 500
OVERLAP_CHARS = 80


@dataclass
class Chunk:
    chunk_id: int
    doc_id: str
    text: str


def _split_into_chunks(text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) + 1 <= MAX_CHUNK_CHARS:
            buffer = f"{buffer}\n{para}".strip()
        else:
            if buffer:
                chunks.append(buffer)
            # start new buffer with overlap tail of the previous chunk
            tail = buffer[-OVERLAP_CHARS:] if buffer else ""
            buffer = f"{tail}\n{para}".strip()
    if buffer:
        chunks.append(buffer)
    return chunks


def load_documents() -> list[tuple[str, str]]:
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        docs.append((path.stem, path.read_text(encoding="utf-8")))
    return docs


def build_index() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    chunks: list[Chunk] = []
    chunk_id = 0
    for doc_id, text in load_documents():
        for piece in _split_into_chunks(text):
            chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc_id, text=piece))
            chunk_id += 1

    if not chunks:
        raise RuntimeError(f"No documents found in {DOCS_DIR}")

    embeddings = model.encode(
        [c.text for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity via inner product
        show_progress_bar=False,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # exact inner-product search (cosine, since normalized)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    with open(INDEX_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2)
    with open(INDEX_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"embedding_model": EMBEDDING_MODEL_NAME, "dim": dim, "n_chunks": len(chunks)}, f, indent=2)

    print(f"Indexed {len(chunks)} chunks from {len(load_documents())} documents "
          f"using {EMBEDDING_MODEL_NAME} (dim={dim}).")


if __name__ == "__main__":
    build_index()
