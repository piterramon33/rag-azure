"""CLI: rebuild the index.

    python -m rag_azure.ingest                 # DOCS_DIR (default: sample_docs)
    python -m rag_azure.ingest path/to/folder
"""
import argparse

from .pipeline import RagPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Load, chunk, embed and index documents.")
    ap.add_argument("folder", nargs="?", help="folder with .pdf, .md or .txt files")
    args = ap.parse_args()

    pipeline = RagPipeline()
    s = pipeline.settings
    n = pipeline.ingest(args.folder)
    print(f"indexed {n} chunks (embeddings: {s.embedding_provider}, index: {s.search_backend})")


if __name__ == "__main__":
    main()
