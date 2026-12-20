"""The answer evaluation: verdicts, the unanswerable set and the README table."""
from pathlib import Path

from rag_azure.config import IDK
from rag_azure.evaluation import (
    AnswerResult,
    Case,
    answers_to_markdown,
    evaluate_answers,
    judge,
    load_unanswerable,
    write_into_readme,
)
from rag_azure.pipeline import Answer, Citation

EVAL = Path(__file__).resolve().parent.parent / "eval"
CASE = Case("Speed limit in the freezer?", "5 km/h", "forklift_safety.md", r"limit drops to 5 km/h")


def cited(source, text):
    return Answer("It is 5 km/h [1].", citations=[Citation(1, source, None, "id", 0.1, text)])


def test_a_citation_of_the_gold_passage_is_correct():
    assert judge(CASE, cited("forklift_safety.md", "In the freezer the limit\ndrops to 5 km/h.")) == "correct"


def test_a_citation_of_another_passage_is_unsupported():
    assert judge(CASE, cited("forklift_safety.md", "The speed limit inside the warehouse is 8 km/h.")) == "unsupported"
    assert judge(CASE, cited("alarm_codes.md", "the limit drops to 5 km/h")) == "unsupported"
    assert judge(CASE, Answer("It is 5 km/h.")) == "unsupported"  # no citation at all


def test_a_refusal_is_counted_as_one():
    assert judge(CASE, Answer(IDK)) == "refused"


def test_the_unanswerable_set_has_both_kinds():
    cases = load_unanswerable(EVAL / "unanswerable.jsonl")
    assert len(cases) >= 10 and {c.kind for c in cases} == {"near miss", "off topic"}
    assert all(c.question.endswith("?") and c.why for c in cases)


def test_the_local_answerer_refuses_off_topic_questions(pipeline):
    off_topic = [u for u in load_unanswerable(EVAL / "unanswerable.jsonl") if u.kind == "off topic"]
    r = evaluate_answers(pipeline, [], off_topic, "hybrid")
    assert r.unanswerable_refused == {"off topic": (len(off_topic), len(off_topic))} and r.false_answers == []


def test_table_and_readme_block(tmp_path):
    r = AnswerResult({"correct": 3, "unsupported": 1, "refused": 0}, {"near miss": (1, 2), "off topic": (2, 2)}, [], [])
    table = answers_to_markdown([("local extractive", "keyword", r)])
    assert "| local extractive | Keyword only (BM25) | 3/4 | 1/4 | 0/4 | 1/2 | 2/2 |" in table
    readme = tmp_path / "README.md"
    readme.write_text("a\n<!-- answers:start -->\nold\n<!-- answers:end -->\nb", encoding="utf-8")
    write_into_readme(readme, table, "<!-- answers:start -->", "<!-- answers:end -->")
    assert readme.read_text(encoding="utf-8") == f"a\n<!-- answers:start -->\n{table}\n<!-- answers:end -->\nb"
