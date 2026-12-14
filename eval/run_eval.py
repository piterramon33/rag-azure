"""Compare vector-only, hybrid and keyword retrieval, for one or more embedders.

    python eval/run_eval.py                                  # local hash embeddings only
    python eval/run_eval.py --embedders local,fastembed      # needs pip install -e ".[semantic]"
    python eval/run_eval.py --embedders local,fastembed --write-readme

Two question sets are scored separately:
    eval/questions.jsonl     20 questions, mostly worded like the documents
    eval/paraphrases.jsonl   questions that avoid the documents' own words

With SEARCH_BACKEND=memory (the default) the script builds a throwaway index per
embedder from the sample documents, so it costs nothing and touches no files.
With SEARCH_BACKEND=azure_search it measures the existing index as it is, with the
configured embedder only: run `python -m rag_azure.ingest` first. That makes real,
billable calls.
"""
import argparse
import dataclasses
from pathlib import Path

from rag_azure.config import Settings
from rag_azure.evaluation import ModeResult, evaluate_mode, load_cases, to_markdown, write_into_readme
from rag_azure.index.memory import MemoryIndex
from rag_azure.pipeline import RagPipeline

ROOT = Path(__file__).resolve().parent.parent
QUESTION_SETS = {
    "questions.jsonl": "Main set",
    "paraphrases.jsonl": "Paraphrase set: questions that avoid the documents' wording",
}
EMBEDDING_LABELS = {"local": "local hash", "fastembed": "fastembed bge-small"}


def build_pipelines(settings: Settings, embedders: list[str], docs: str) -> dict[str, RagPipeline]:
    if settings.search_backend != "memory":
        return {settings.embedding_provider: RagPipeline(settings)}
    pipelines = {}
    for name in embedders:
        s = dataclasses.replace(settings, embedding_provider=name)
        pipelines[name] = RagPipeline(s, index=MemoryIndex(path=None))
        pipelines[name].ingest(docs)
    return pipelines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedders", default="local", help="comma-separated: local, fastembed, azure_openai, ...")
    ap.add_argument("--docs", default=str(ROOT / "sample_docs"))
    ap.add_argument("--repeats", type=int, default=20, help="timed runs per question and mode")
    ap.add_argument("--write-readme", action="store_true")
    args = ap.parse_args()

    settings = Settings()
    pipelines = build_pipelines(settings, args.embedders.split(","), args.docs)
    n_chunks = next(iter(pipelines.values())).index.count()

    tables = []
    for filename, title in QUESTION_SETS.items():
        cases = load_cases(ROOT / "eval" / filename)
        rows: list[tuple[str, ModeResult]] = []
        for name, pipeline in pipelines.items():
            for mode in ("vector", "hybrid"):
                rows.append((EMBEDDING_LABELS.get(name, name), evaluate_mode(pipeline, cases, mode, args.repeats)))
        # Keyword search ignores the embedder, so it is measured once.
        rows.append(("none", evaluate_mode(next(iter(pipelines.values())), cases, "keyword", args.repeats)))
        tables.append(to_markdown(rows, f"**{title}** ({len(cases)} questions)"))
        for label, r in rows:
            for q in r.misses:
                print(f"MISS [{filename} | {label} | {r.mode}] {q}")

    footer = (
        f"_{n_chunks} chunks, `{settings.search_backend}` index, {args.repeats} timed runs per question and mode. "
        "Latency includes embedding the question._"
    )
    report = "\n\n".join([*tables, footer])
    print(report)
    if args.write_readme:
        write_into_readme(ROOT / "README.md", report)
        print("README.md updated")


if __name__ == "__main__":
    main()
