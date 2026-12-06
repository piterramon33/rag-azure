"""Compare vector-only against hybrid retrieval on the 20-question set.

    python eval/run_eval.py                  # print the table
    python eval/run_eval.py --write-readme   # also refresh the table in README.md

With SEARCH_BACKEND=memory (the default) the script builds a throwaway index
from the sample documents, so it costs nothing and touches no files.
With SEARCH_BACKEND=azure_search it measures the existing index as it is:
run `python -m rag_azure.ingest` first. That makes real, billable calls.
"""
import argparse
from pathlib import Path

from rag_azure.config import Settings
from rag_azure.evaluation import evaluate_mode, load_cases, to_markdown, write_into_readme
from rag_azure.index.memory import MemoryIndex
from rag_azure.pipeline import RagPipeline

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    ap.add_argument("--docs", default=str(ROOT / "sample_docs"))
    ap.add_argument("--modes", default="vector,hybrid,keyword")
    ap.add_argument("--repeats", type=int, default=20, help="timed runs per question and mode")
    ap.add_argument("--write-readme", action="store_true")
    args = ap.parse_args()

    settings = Settings()
    if settings.search_backend == "memory":
        pipeline = RagPipeline(settings, index=MemoryIndex(path=None))
        pipeline.ingest(args.docs)
    else:
        pipeline = RagPipeline(settings)

    cases = load_cases(args.questions)
    results = [evaluate_mode(pipeline, cases, mode, args.repeats) for mode in args.modes.split(",")]
    setup = (
        f"`{settings.embedding_provider}` embeddings, `{settings.search_backend}` index, "
        f"{args.repeats} timed runs per question"
    )
    table = to_markdown(results, len(cases), pipeline.index.count(), setup)
    print(table)
    for r in results:
        for q in r.misses:
            print(f"MISS [{r.mode}] {q}")
    if args.write_readme:
        write_into_readme(ROOT / "README.md", table)
        print("README.md updated")


if __name__ == "__main__":
    main()
