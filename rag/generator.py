"""Grounded answer generation: feeds retrieved context + question to a small
local instruction-tuned seq2seq model (FLAN-T5-small) and returns a generated
answer. Kept local/CPU-only so the whole system runs with zero inference cost
and no external API key."""
from __future__ import annotations

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

GENERATOR_MODEL_NAME = "google/flan-t5-small"

PROMPT_TEMPLATE = (
    "Answer the question using only the context below. "
    "If the answer is not contained in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)


class Generator:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL_NAME)

    def generate(self, question: str, context_chunks: list[str], max_new_tokens: int = 80) -> str:
        context = "\n---\n".join(context_chunks)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
