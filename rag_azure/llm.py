"""Answer from the retrieved passages only, with [n] citations.

The prompt and the offline answerer come from
https://github.com/piterramon33/rag-over-your-docs (rag/llm.py).
"""
import re
from typing import Protocol

from .config import IDK, Settings
from .embeddings import STOP, tokenize
from .index.base import Hit

SYSTEM = f"""You answer questions using ONLY the numbered context passages.
Rules:
- After every claim, cite the passage it came from as [n], e.g. "The limit is 4 C [2]."
- Use only passage numbers that appear in the context.
- If the context does not contain the answer, reply with exactly: {IDK}
- Do not use outside knowledge. Be concise."""


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.label})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def make_client(settings: Settings, provider: str):
    """An OpenAI SDK client for the given provider. Imported lazily: local mode never needs it."""
    if provider == "azure_openai":
        if not (settings.azure_openai_endpoint and settings.azure_openai_api_key):
            raise RuntimeError("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY (see .env.example).")
        from openai import AzureOpenAI

        return AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY (see .env.example).")
        from openai import OpenAI

        return OpenAI(base_url=settings.openrouter_base_url, api_key=settings.openrouter_api_key)
    raise ValueError(f"no API client for provider {provider!r}")


class ChatAnswerer:
    def __init__(self, client, model: str):
        self._client = client
        self._model = model

    def answer(self, question: str, hits: list[Hit]) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


class ExtractiveAnswerer:
    """No-LLM stand-in for local mode: returns the sentence that best overlaps the question.

    It copies text instead of reasoning, so it is a smoke test of the plumbing,
    not a measure of answer quality.
    """

    def answer(self, question: str, hits: list[Hit]) -> str:
        q = set(tokenize(question)) - STOP
        best, best_score, best_n = "", 0, 1
        for n, h in enumerate(hits, 1):
            for paragraph in re.split(r"\n\s*\n", h.chunk.text):
                # Lines are hard-wrapped, so join them before looking for sentence ends.
                for sent in re.split(r"(?<=[.!?])\s+", " ".join(paragraph.split())):
                    score = len(q & set(tokenize(sent)))
                    if score > best_score:
                        best, best_score, best_n = sent.strip(), score, n
        # One shared word is usually noise; refuse rather than quote something unrelated.
        if best_score < min(2, len(q)):
            return IDK
        return f"{best} [{best_n}]"


def make_answerer(settings: Settings) -> Answerer:
    provider = settings.model_provider
    if provider == "local":
        return ExtractiveAnswerer()
    client = make_client(settings, provider)
    if provider == "azure_openai":
        return ChatAnswerer(client, settings.azure_openai_chat_deployment)
    return ChatAnswerer(client, settings.openrouter_chat_model)
