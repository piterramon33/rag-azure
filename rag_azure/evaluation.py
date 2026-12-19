"""Retrieval evaluation: does the chunk that holds the answer come back, and how fast?

A question counts as a hit at k when one of the top-k chunks comes from the
gold `source` file and contains the gold `match` regex. No LLM is involved, so
the numbers isolate the retriever, which is the part the search mode changes.
"""
import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .index import Hit
from .pipeline import RagPipeline

KS = (1, 3, 5)
START, END = "<!-- eval:start -->", "<!-- eval:end -->"


@dataclass
class Case:
    question: str
    expected: str
    source: str
    match: str


@dataclass
class ModeResult:
    mode: str
    hit_at: dict[int, float]
    mrr: float
    mean_ms: float
    p95_ms: float
    misses: list[str]  # questions with no hit in the top max(KS)


def load_cases(path: str | Path) -> list[Case]:
    with open(path, encoding="utf-8") as f:
        return [Case(**json.loads(line)) for line in f if line.strip()]


def first_hit_rank(case: Case, hits: list[Hit]) -> int | None:
    """1-based rank of the first chunk that holds the answer, or None."""
    pattern = re.compile(case.match, re.I)
    for rank, h in enumerate(hits, start=1):
        text = re.sub(r"\s+", " ", h.chunk.text)
        if h.chunk.source == case.source and pattern.search(text):
            return rank
    return None


def evaluate_mode(pipeline: RagPipeline, cases: list[Case], mode: str, repeats: int = 20) -> ModeResult:
    depth = max(KS)
    ranks: list[int | None] = []
    timings: list[float] = []
    for case in cases:
        start = time.perf_counter()
        ranks.append(first_hit_rank(case, pipeline.retrieve(case.question, mode=mode, top_k=depth)))
        if repeats == 0:  # slow pipelines: time the scoring pass itself
            timings.append((time.perf_counter() - start) * 1000)
        for _ in range(repeats):
            start = time.perf_counter()
            pipeline.retrieve(case.question, mode=mode, top_k=depth)
            timings.append((time.perf_counter() - start) * 1000)
    n = len(cases)
    timings.sort()
    return ModeResult(
        mode=mode,
        hit_at={k: sum(1 for r in ranks if r and r <= k) / n for k in KS},
        mrr=sum(1 / r for r in ranks if r) / n,
        mean_ms=statistics.fmean(timings),
        p95_ms=timings[min(len(timings) - 1, int(0.95 * len(timings)))],
        misses=[c.question for c, r in zip(cases, ranks) if r is None],
    )


MODE_LABELS = {"vector": "Vector only", "hybrid": "Hybrid (vector + BM25, RRF)", "keyword": "Keyword only (BM25)"}


def to_markdown(rows: list[tuple[str, ModeResult]], title: str) -> str:
    """One table; each row is (embeddings label, result). Keyword rows use no embeddings."""
    lines = [
        title,
        "",
        "| Embeddings | Search mode | Hit@1 | Hit@3 | Hit@5 | MRR | Mean latency | p95 latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for embeddings, r in rows:
        lines.append(
            f"| {embeddings} | {MODE_LABELS.get(r.mode, r.mode)} "
            f"| {r.hit_at[1]:.0%} | {r.hit_at[3]:.0%} | {r.hit_at[5]:.0%} "
            f"| {r.mrr:.3f} | {r.mean_ms:.2f} ms | {r.p95_ms:.2f} ms |"
        )
    return "\n".join(lines)


def write_into_readme(readme: str | Path, table: str) -> None:
    path = Path(readme)
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{path} has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{table}\n{END}{tail}", encoding="utf-8")
