# PolicyBot — Internal Knowledge Base Assistant (RAG)

A small, fully local Retrieval-Augmented Generation (RAG) system that answers
natural-language questions against a company policy knowledge base (HR leave,
IT security, onboarding, remote work). Built to demonstrate the core building
blocks of an applied LLM system — chunking, embeddings, vector search, grounded
generation, and quantitative evaluation — end to end, with zero external API
cost.

**Live-style demo:** run `streamlit run app.py` (see Setup below). Ask things
like *"How many sick days do I get?"* or *"What's the home office stipend?"*

## Why this project

Most of my earlier projects (a birthday tracker, a flyer generator) are web
utilities that happen to have been built *with* AI assistance. This one is
different: it's an AI/ML system — it uses an embedding model, a vector index,
and a language model as core functional components, not as a coding aid.

## Architecture

```
          ┌─────────────┐      ┌────────────────────┐
question  │  Retriever  │ ───▶ │ FAISS vector index  │
  ───────▶│ (MiniLM     │      │ (4 markdown docs,   │
          │  embedding) │ ◀─── │  chunked, embedded) │
          └──────┬──────┘      └────────────────────┘
                 │ top-k chunks
                 ▼
          ┌─────────────┐
          │  Generator  │   grounded prompt:
          │ (FLAN-T5-   │   "answer using only this context..."
          │  small)     │
          └──────┬──────┘
                 ▼
             answer + sources + latency
```

1. **Ingestion** (`rag/ingest.py`) — loads the markdown docs in `data/docs/`,
   splits each into ~500-character paragraph-aware chunks with a small
   overlap, embeds every chunk with `sentence-transformers/all-MiniLM-L6-v2`,
   and writes a FAISS `IndexFlatIP` (cosine similarity via normalized inner
   product) plus chunk metadata to `data/index/`.
2. **Retrieval** (`rag/retriever.py`) — embeds the incoming question with the
   same model and returns the top-k nearest chunks by cosine similarity.
3. **Generation** (`rag/generator.py`) — builds a grounded prompt ("answer
   using only the context below; say you don't know if it isn't there") and
   generates an answer with `google/flan-t5-small`, a small instruction-tuned
   seq2seq model that runs comfortably on CPU.
4. **Pipeline** (`rag/pipeline.py`) — wires retrieval + generation together
   and times each stage separately.
5. **App** (`app.py`) — a Streamlit UI showing the answer, the retrieved
   source chunks with similarity scores, and per-stage latency.
6. **Evaluation** (`eval/evaluate.py`) — runs a 10-question labeled eval set
   through the full pipeline and reports retrieval recall, answer accuracy,
   and latency percentiles.

## Why these specific choices

| Decision | Why |
|---|---|
| `all-MiniLM-L6-v2` for embeddings | 384-dim, ~90MB, CPU-fast, strong accuracy/size tradeoff for small corpora |
| FAISS `IndexFlatIP` | Exact (not approximate) search — correct choice at this corpus size (9 chunks); would swap to `IndexIVFFlat`/HNSW if the corpus grew past ~100k chunks |
| `flan-t5-small` for generation | ~80M params, instruction-tuned, runs on CPU in well under a second per answer, no API key or GPU required |
| Paragraph-based chunking with overlap | Keeps each chunk topically coherent; overlap prevents losing facts that sit on a paragraph boundary |
| Grounded prompt ("answer only from context") | Reduces hallucination risk — the model is explicitly instructed not to use outside knowledge |

## Evaluation results

Run with `python -m eval.evaluate` against the 10-question labeled set in
`eval/eval_set.json`. Latest run (`eval/results.json`):

| Metric | Result |
|---|---|
| Retrieval Recall@3 | **100%** (10/10 — correct source doc always in top-3) |
| Answer keyword accuracy | **90%** (9/10) |
| Mean retrieval latency | 13.7 ms |
| Mean generation latency | 345.7 ms |
| Mean total latency | 359.4 ms |
| Median / P95 total latency | 202.7 ms / 1787.1 ms |

**On the one "miss":** the question *"How many days per week can employees
work remotely without extra sign-off?"* retrieved the right document and the
model answered `"3"` — factually correct — but the keyword check expected the
literal phrase `"3 days"`, so the automated scorer flagged a false negative.
This is a known limitation of keyword-based answer scoring (vs. a stricter
semantic-similarity or LLM-as-judge scorer) and is documented rather than
hidden.

**Cost:** $0 marginal cost per query — both models run locally on CPU. The
tradeoff is latency (hundreds of ms instead of low tens of ms you might get
from a hosted embedding API) and ceiling on answer quality compared to a
larger hosted LLM; both are reasonable trades for an internal low-traffic tool.

## Setup

```bash
git clone <this-repo>
cd doc-qa-assistant
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# CPU-only torch build (smaller download, no GPU needed):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m rag.ingest          # build the vector index (run once, or after editing data/docs/)
python -m eval.evaluate        # optional: reproduce the metrics above
streamlit run deactivateapp.py           # launch the UI
```

## Project structure

```
doc-qa-assistant/
  app.py                   Streamlit UI
  rag/
    ingest.py               Chunk + embed docs, build FAISS index
    retriever.py             Vector search over the index
    generator.py             FLAN-T5-small grounded answer generation
    pipeline.py               Retrieve + generate, with latency timing
  data/
    docs/                    4 sample markdown policy documents
    index/                   Generated FAISS index + chunk metadata (gitignored)
  eval/
    eval_set.json             10 labeled QA pairs
    evaluate.py                Retrieval recall / answer accuracy / latency harness
    results.json               Latest evaluation output (gitignored, regenerate locally)
  requirements.txt
```

## Limitations & future work

- Corpus is intentionally small (4 docs, 9 chunks) to keep the demo fast and
  self-contained; retrieval approach (exact FAISS search) would need to move
  to an approximate index (HNSW/IVF) at much larger scale.
- Answer evaluation uses keyword matching, a cheap proxy for correctness. A
  stronger evaluation would use a second LLM as a judge, or human-labeled
  correctness scores.
- `flan-t5-small` is deliberately small for CPU speed; swapping in a larger
  instruction-tuned model (or a hosted API) would likely improve answer
  fluency at the cost of latency and/or $ per query.
- No conversation memory — each question is answered independently. A
  natural next step is multi-turn chat with conversation-aware retrieval.
