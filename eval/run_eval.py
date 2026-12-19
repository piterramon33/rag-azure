"""Compare vector-only, hybrid and keyword retrieval, for one or more embedders.

    python eval/run_eval.py                                  # local hash embeddings only
    python eval/run_eval.py --embedders local,fastembed      # needs pip install -e ".[semantic]"
    python eval/run_eval.py --embedders local,fastembed --write-readme
    python eval/run_eval.py --vector-weights 1,2,4               # hybrid rows per vector weight
    python eval/run_eval.py --rerank                             # adds cross-encoder rows (needs .[semantic])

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
from rag_azure.rerank import make_reranker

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


def with_vector_weight(pipeline: RagPipeline, weight: float) -> RagPipeline:
    """The same index and embedder, fused with another vector weight."""
    s = dataclasses.replace(pipeline.settings, hybrid_vector_weight=weight)
    return RagPipeline(s, index=pipeline.index, embedder=pipeline.embedder)


def with_reranker(pipeline: RagPipeline, reranker) -> RagPipeline:
    """The same index and embedder, with a cross-encoder pass over RERANK_CANDIDATES passages."""
    return RagPipeline(pipeline.settings, index=pipeline.index, embedder=pipeline.embedder, reranker=reranker)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedders", default="local", help="comma-separated: local, fastembed, azure_openai, ...")
    ap.add_argument("--docs", default=str(ROOT / "sample_docs"))
    ap.add_argument("--repeats", type=int, default=20, help="timed runs per question and mode")
    ap.add_argument(
        "--vector-weights", default="1,2", help="comma-separated HYBRID_VECTOR_WEIGHT values to score hybrid with"
    )
    ap.add_argument("--rerank", action="store_true", help="also score each mode with the fastembed cross-encoder")
    ap.add_argument(
        "--rerank-repeats", type=int, default=0, help="extra timed runs for reranked rows; 0 times the scoring pass"
    )
    ap.add_argument("--write-readme", action="store_true")
    args = ap.parse_args()

    settings = Settings()
    pipelines = build_pipelines(settings, args.embedders.split(","), args.docs)
    weights = [float(w) for w in args.vector_weights.split(",")]
    reranker = None
    if args.rerank:
        reranker = make_reranker(dataclasses.replace(settings, reranker="fastembed"))
    n_chunks = next(iter(pipelines.values())).index.count()

    tables = []
    for filename, title in QUESTION_SETS.items():
        cases = load_cases(ROOT / "eval" / filename)
        rows: list[tuple[str, ModeResult]] = []
        for name, pipeline in pipelines.items():
            label = EMBEDDING_LABELS.get(name, name)
            rows.append((label, evaluate_mode(pipeline, cases, "vector", args.repeats)))
            for w in weights:
                weighted = with_vector_weight(pipeline, w)
                r = evaluate_mode(weighted, cases, "hybrid", args.repeats)
                rows.append((label, dataclasses.replace(r, mode=f"Hybrid, vector weight {w:g}")))
            if reranker:
                # Hybrid only: during development vector + reranker gave the same hit rates.
                r = evaluate_mode(with_reranker(pipeline, reranker), cases, "hybrid", args.rerank_repeats)
                rows.append((label, dataclasses.replace(r, mode="Hybrid + reranker")))
        # Keyword search ignores the embedder, so it is measured once.
        first = next(iter(pipelines.values()))
        rows.append(("none", evaluate_mode(first, cases, "keyword", args.repeats)))

        tables.append(to_markdown(rows, f"**{title}** ({len(cases)} questions)"))
        for label, r in rows:
            for q in r.misses:
                print(f"MISS [{filename} | {label} | {r.mode}] {q}")

    rerank_note = "."
    if reranker:
        timing = f"{args.rerank_repeats} timed runs" if args.rerank_repeats else "timed on the scoring pass alone"
        rerank_note = f"; reranked rows rerank the top {settings.rerank_candidates}, {timing}."
    footer = (
        f"_{n_chunks} chunks, `{settings.search_backend}` index, {args.repeats} timed runs per question and mode. "
        "Latency includes embedding the question"
        + rerank_note
        + "_"
    )
    report = "\n\n".join([*tables, footer])
    print(report)
    if args.write_readme:
        write_into_readme(ROOT / "README.md", report)
        print("README.md updated")


if __name__ == "__main__":
    main()
