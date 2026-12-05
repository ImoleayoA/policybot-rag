import time

import streamlit as st

from rag.pipeline import RAGPipeline

st.set_page_config(page_title="PolicyBot — Internal Knowledge Assistant", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading embedding model + FLAN-T5-small (first run only)...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


st.title("📄 PolicyBot")
st.caption(
    "A Retrieval-Augmented Generation assistant that answers questions about a small "
    "internal policy knowledge base (HR leave, IT security, onboarding, remote work) — "
    "fully local, zero API cost."
)

with st.sidebar:
    st.header("Architecture")
    st.markdown(
        "- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers)\n"
        "- **Vector search:** FAISS, exact cosine similarity\n"
        "- **Generator:** `google/flan-t5-small`, grounded on retrieved chunks\n"
        "- **Corpus:** 4 markdown policy docs, chunked with overlap\n"
        "- **Cost:** $0 — fully local CPU inference, no external API\n"
    )
    top_k = st.slider("Chunks retrieved (top-k)", 1, 5, 3)
    st.markdown("See `eval/results.json` for retrieval accuracy and latency benchmarks.")

question = st.text_input("Ask a question about company policy", placeholder="How many sick days do I get?")
ask = st.button("Ask", type="primary")

if ask and question.strip():
    pipeline = get_pipeline()
    with st.spinner("Retrieving + generating..."):
        result = pipeline.answer(question, top_k=top_k)

    st.subheader("Answer")
    st.write(result.answer)

    col1, col2, col3 = st.columns(3)
    col1.metric("Retrieval latency", f"{result.retrieval_ms:.0f} ms")
    col2.metric("Generation latency", f"{result.generation_ms:.0f} ms")
    col3.metric("Total latency", f"{result.total_ms:.0f} ms")

    st.subheader("Retrieved sources")
    for src in result.sources:
        with st.expander(f"{src.doc_id}  ·  similarity {src.score:.3f}"):
            st.write(src.text)
elif ask:
    st.warning("Type a question first.")
