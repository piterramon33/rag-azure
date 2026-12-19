"""CLI: bring the index in line with a folder of documents.

    python -m rag_azure.ingest                 # DOCS_DIR (default: sample_docs)
    python -m rag_azure.ingest path/to/folder
    python -m rag_azure.ingest --full          # re-embed everything, not only changed files
"""
import argparse

from .pipeline import RagPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Load, chunk, embed and index documents.")
    ap.add_argument("folder", nargs="?", help="folder with .pdf, .md or .txt files")
    ap.add_argument("--full", action="store_true", help="rebuild the whole index instead of only changed files")
    args = ap.parse_args()

    pipeline = RagPipeline()
    s = pipeline.settings
    r = pipeline.ingest(args.folder, full=args.full)
    how = "rebuilt" if r.rebuilt else (
        f"{len(r.added)} added, {len(r.updated)} updated, {len(r.removed)} removed, {r.unchanged} unchanged"
    )
    print(f"{r.chunks} chunks in the index ({how}; embeddings: {s.embedding_provider}, index: {s.search_backend})")
    if r.no_text:
        print(f"no text found in: {', '.join(r.no_text)}")


if __name__ == "__main__":
    main()
