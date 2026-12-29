"""Score whole answers: right answer, wrong passage cited, or "I don't know".

    python eval/run_answer_eval.py                  # local extractive answerer, free
    python eval/run_answer_eval.py --write-readme   # refresh the table in README.md

Answerable questions are eval/questions.jsonl and eval/paraphrases.jsonl; an answer is
correct when it cites the passage that holds the fact. eval/unanswerable.jsonl holds
questions the documents cannot answer, and the right reply to them is a refusal.

MODEL_PROVIDER picks the answerer, as in the API. Anything other than `local` calls a
paid model: 38 questions per search mode.
"""
import argparse
from pathlib import Path

from rag_azure.config import Settings
from rag_azure.evaluation import (
    answers_to_markdown,
    evaluate_answers,
    load_cases,
    load_unanswerable,
    write_into_readme,
)
from rag_azure.index.memory import MemoryIndex
from rag_azure.pipeline import RagPipeline

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- answers:start -->", "<!-- answers:end -->"
ANSWERERS = {"local": "local extractive", "azure_openai": "Azure OpenAI", "openrouter": "OpenRouter"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", default="hybrid,keyword,vector")
    ap.add_argument("--docs", default=str(ROOT / "sample_docs"))
    ap.add_argument("--write-readme", action="store_true")
    args = ap.parse_args()

    settings = Settings()
    if settings.search_backend == "memory":
        pipeline = RagPipeline(settings, index=MemoryIndex(path=None))
        pipeline.ingest(args.docs)
    else:
        pipeline = RagPipeline(settings)
    answerable = load_cases(ROOT / "eval" / "questions.jsonl") + load_cases(ROOT / "eval" / "paraphrases.jsonl")
    unanswerable = load_unanswerable(ROOT / "eval" / "unanswerable.jsonl")

    label = ANSWERERS.get(settings.model_provider, settings.model_provider)
    if settings.model_provider == "openrouter" and "openrouter.ai" not in settings.openrouter_base_url:
        # Same client pointed at another OpenAI-compatible server, such as Ollama.
        label = f"`{settings.openrouter_chat_model}` (OpenAI-compatible endpoint)"
    rows = []
    for mode in args.modes.split(","):
        r = evaluate_answers(pipeline, answerable, unanswerable, mode)
        rows.append((label, mode, r))
        for verdict, q, text in r.not_correct:
            print(f"{verdict.upper():11} [{mode}] {q}\n            -> {text[:160]}")
        for q, text in r.false_answers:
            print(f"ANSWERED    [{mode}] {q}\n            -> {text[:160]}")

    report = answers_to_markdown(rows) + (
        f"\n\n_{len(answerable)} answerable and {len(unanswerable)} unanswerable questions, "
        f"`{settings.embedding_provider}` embeddings, top {settings.top_k} passages._"
    )
    print(report)
    if args.write_readme:
        write_into_readme(ROOT / "README.md", report, START, END)
        print("README.md updated")


if __name__ == "__main__":
    main()
