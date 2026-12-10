"""Tests for prompt building, citation parsing, refusal detection, metrics and the pipeline (no LLM or downloads)."""
import numpy as np
import pytest

from llm import ExtractiveLLM, make_llm
from metrics import groundedness, sentences, strip_citations, summarise
from rag import (REFUSAL, STRICT_SYSTEM, answer_question, build_prompt, cited_numbers, is_refusal, tidy,
                 truncate_words)

ANSWERS = [
    "Term life insurance expires at the end of the term . It has no cash value .",
    "Renters insurance does not have cash value , so you can not borrow from it .",
    "Whole life insurance builds cash value that you can borrow against .",
]


class FakeNLI:
    threshold = 0.5

    def entailment(self, pairs):
        out = []
        for premise, hyp in pairs:
            h = set(hyp.lower().strip(".").split())
            out.append(len(h & set(premise.lower().split())) / max(1, len(h)))
        return np.array(out)


def test_tidy_fixes_tokenised_text():
    assert tidy("You do n't need it , ( really ) .") == "You don't need it, (really)."


def test_truncate_words():
    assert truncate_words("a b c d", 2) == "a b ..."
    assert truncate_words("a b", 5) == "a b"


def test_prompt_numbers_sources_and_includes_question():
    p = build_prompt("Can I borrow?", ANSWERS[:2])
    assert p.startswith("Sources:\n[1] Term life") and "\n[2] Renters" in p
    assert p.rstrip().endswith("Question: Can I borrow?\nAnswer:")


def test_closed_book_prompt_has_no_sources():
    assert "Sources" not in build_prompt("Q?", [])


def test_strict_prompt_demands_citations_and_refusal():
    assert "ONLY" in STRICT_SYSTEM and REFUSAL in STRICT_SYSTEM and "[1]" in STRICT_SYSTEM


@pytest.mark.parametrize("text,n,expected", [
    ("Yes [1]. Also [2][3].", 3, [1, 2, 3]),
    ("Yes [2, 1] and [2].", 3, [2, 1]),
    ("Out of range [7] and [0].", 3, []),
    ("No citations here.", 3, []),
    ("Years [2019] are not sources", 3, []),
])
def test_cited_numbers(text, n, expected):
    assert cited_numbers(text, n) == expected


@pytest.mark.parametrize("text,refused", [
    (REFUSAL, True),
    ("The sources do not mention Indian GST rules.", True),
    ("I do not know.", True),
    ("Yes, renters insurance has no cash value [2].", False),
])
def test_is_refusal(text, refused):
    assert is_refusal(text) == refused


def test_strip_citations_and_sentences():
    assert strip_citations("It has no cash value [1][2].") == "It has no cash value."
    assert sentences("It has no cash value [1]. You can not borrow from it [2]. Ok.") == [
        "It has no cash value.", "You can not borrow from it."]


def test_groundedness_supported_vs_made_up():
    passages = [tidy(a) for a in ANSWERS]
    good = groundedness("Renters insurance does not have cash value [2].", passages, FakeNLI())
    bad = groundedness("Renters insurance pays out a guaranteed 7 percent dividend every year.", passages, FakeNLI())
    assert good == 1.0 and bad == 0.0
    assert groundedness("", passages, FakeNLI()) is None


def test_extractive_llm_cites_first_source_and_refuses_without_sources():
    llm = ExtractiveLLM()
    text, _ = llm.chat(STRICT_SYSTEM, build_prompt("Can I borrow from renters insurance?", [tidy(ANSWERS[1])]))
    assert text.endswith("[1]") and "cash value" in text
    text, _ = llm.chat(STRICT_SYSTEM, build_prompt("Q?", []))
    assert is_refusal(text)


def test_answer_question_maps_citations_to_corpus_ids():
    r = answer_question(ExtractiveLLM(), "Can I borrow from renters insurance?", [1, 2], ANSWERS)
    assert r.passage_ids == [1, 2] and r.cited_ids == [1] and not r.refused


def test_closed_book_ignores_passages():
    r = answer_question(ExtractiveLLM(), "Q?", [1, 2], ANSWERS, mode="closed_book")
    assert r.passage_ids == [] and r.refused


def test_summarise():
    rows = [
        {"retrieval_hit": True, "cited": True, "citation_correct": True, "refused": False, "similarity": 0.8,
         "grounded": 1.0, "seconds": 2.0},
        {"retrieval_hit": False, "cited": True, "citation_correct": False, "refused": False, "similarity": 0.4,
         "grounded": 0.5, "seconds": 4.0},
        {"retrieval_hit": False, "cited": False, "citation_correct": None, "refused": True, "seconds": 1.0},
    ]
    s = summarise(rows)
    assert s["refusal_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["citation_accuracy"] == 0.5 and s["groundedness"] == 0.75 and s["fully_grounded_answers"] == 0.5
    assert s["similarity_to_gold"] == pytest.approx(0.6)


def test_make_llm_unknown_backend():
    with pytest.raises(ValueError):
        make_llm("nope")
