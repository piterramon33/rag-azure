"""Retrieval evaluation: does the chunk that holds the answer come back, and how fast?

A question counts as a hit at k when one of the top-k chunks comes from the
gold `source` file and contains the gold `match` regex. No LLM is involved, so
the numbers isolate the retriever, which is the part the search mode changes.

The answer evaluation goes one step further and runs the whole pipeline: does it
answer the questions the documents can answer, citing the right passage, and say
"I don't know" to the ones they cannot?
"""
import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .index import Hit
from .pipeline import Answer, RagPipeline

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


def write_into_readme(readme: str | Path, table: str, start: str = START, end: str = END) -> None:
    path = Path(readme)
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise ValueError(f"{path} has no {start} ... {end} block")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{start}\n{table}\n{end}{tail}", encoding="utf-8")


# -- answers: right answer, wrong answer or refusal ------------------------------


@dataclass
class Unanswerable:
    question: str
    kind: str  # "near miss": the topic is in the documents, the fact is not; or "off topic"
    why: str


def load_unanswerable(path: str | Path) -> list[Unanswerable]:
    with open(path, encoding="utf-8") as f:
        return [Unanswerable(**json.loads(line)) for line in f if line.strip()]


def judge(case: Case, answer: Answer) -> str:
    """'correct' when the answer cites the gold passage, 'refused', or 'unsupported'.

    'unsupported' is an answer whose citations do not include the passage that holds
    the fact: wrong, or right for a reason the citations do not show.
    """
    if answer.refused:
        return "refused"
    pattern = re.compile(case.match, re.I)
    for c in answer.citations:
        if c.source == case.source and pattern.search(re.sub(r"\s+", " ", c.text)):
            return "correct"
    return "unsupported"


@dataclass
class AnswerResult:
    answerable: dict[str, int]  # correct / unsupported / refused counts
    unanswerable_refused: dict[str, tuple[int, int]]  # kind -> (refused, total)
    false_answers: list[tuple[str, str]]  # (question, answer) for unanswerable questions it answered
    not_correct: list[tuple[str, str, str]]  # (verdict, question, answer) for answerable ones


def evaluate_answers(
    pipeline: RagPipeline, answerable: list[Case], unanswerable: list[Unanswerable], mode: str
) -> AnswerResult:
    counts = {"correct": 0, "unsupported": 0, "refused": 0}
    not_correct = []
    for case in answerable:
        answer = pipeline.query(case.question, mode=mode)
        verdict = judge(case, answer)
        counts[verdict] += 1
        if verdict != "correct":
            not_correct.append((verdict, case.question, answer.text))
    refused: dict[str, tuple[int, int]] = {}
    false_answers = []
    for u in unanswerable:
        answer = pipeline.query(u.question, mode=mode)
        done, total = refused.get(u.kind, (0, 0))
        refused[u.kind] = (done + answer.refused, total + 1)
        if not answer.refused:
            false_answers.append((u.question, answer.text))
    return AnswerResult(counts, refused, false_answers, not_correct)


def answers_to_markdown(rows: list[tuple[str, str, AnswerResult]]) -> str:
    """One row per (answerer, search mode, result)."""
    lines = [
        "| Answerer | Search mode | Answered correctly | Wrong passage cited | Refused by mistake "
        "| Near misses refused | Off-topic refused |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, mode, r in rows:
        n = sum(r.answerable.values())
        cells = [f"{r.answerable[k]}/{n}" for k in ("correct", "unsupported", "refused")]
        for kind in ("near miss", "off topic"):
            done, total = r.unanswerable_refused.get(kind, (0, 0))
            cells.append(f"{done}/{total}")
        lines.append(f"| {label} | {MODE_LABELS.get(mode, mode)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
