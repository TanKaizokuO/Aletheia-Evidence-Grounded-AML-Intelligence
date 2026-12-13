"""Tests for the supplementary negation sweep (RESULTS §4.12.1)."""

from __future__ import annotations

from typing import Any

import pytest

from g2t_aml.experiments.negation_sweep import CaseSweep, find_negation_hits, summarise

HYBRID = (
    "The source data assigns no laundering typology to this case, though 2 of its "
    "transactions are flagged in the source data."
)
NO_FLAG = "The source data records this case as carrying no flagged transaction."


def _facts(label: Any = "stack", n_illicit: Any = 2) -> dict[str, Any]:
    return {"typology": {"label": label}, "labels": {"n_illicit_transactions": n_illicit}}


def test_negated_typology_fires_on_a_labelled_case() -> None:
    hits = find_negation_hits(HYBRID, _facts(label="cycle", n_illicit=0))
    assert [(h.rule, h.field, h.record_value) for h in hits] == [
        ("neg_typology", "typology.label", "cycle")
    ]


def test_negated_typology_is_correct_on_an_unclassified_case() -> None:
    # Bronze writes exactly this on its 4,704 unclassified cases; it must not fire.
    assert find_negation_hits(HYBRID, _facts(label="unclassified", n_illicit=0)) == ()


@pytest.mark.parametrize(
    "text",
    [NO_FLAG, "There are no illicit transactions.", "None of the transactions were flagged."],
)
def test_negated_flag_fires_when_a_transaction_is_flagged(text: str) -> None:
    hits = find_negation_hits(text, _facts(label="unclassified", n_illicit=1))
    assert [(h.rule, h.record_value) for h in hits] == [("neg_flagged", 1)]


def test_a_disclaimer_about_shape_is_not_a_label_claim() -> None:
    text = "too few for any multi-party structure, so no typology claim is made from shape."
    assert find_negation_hits(text, _facts(label="stack", n_illicit=0)) == ()


def test_negated_flag_is_correct_at_zero_flagged() -> None:
    assert find_negation_hits(NO_FLAG, _facts(label="unclassified", n_illicit=0)) == ()


@pytest.mark.parametrize(
    "facts",
    [
        {"typology": {"reason": "substrate has no typology labels"}, "labels": {}},
        {"typology": None, "labels": {"n_illicit_transactions": None}},
        {"labels": {"n_illicit_transactions": True}},
        {"labels": {"n_illicit_transactions": {"unavailable": "no node labels"}}},
    ],
)
def test_unmeasured_fields_are_skipped_not_counted(facts: dict[str, Any]) -> None:
    assert find_negation_hits(HYBRID + " " + NO_FLAG, facts) == ()


def test_both_rules_fire_once_each() -> None:
    hits = find_negation_hits(f"{HYBRID} {NO_FLAG} {NO_FLAG}", _facts())
    assert [h.rule for h in hits] == ["neg_typology", "neg_flagged"]


def test_summary_counts_new_fails_only_among_method_a_passes() -> None:
    hit = find_negation_hits(NO_FLAG, _facts(label="unclassified", n_illicit=1))
    cases = [
        CaseSweep("S1", "a", True, hit),  # new fail
        CaseSweep("S1", "b", False, hit),  # already failed by Method A: not new
        CaseSweep("S1", "c", True),  # clean pass
        CaseSweep("S1", "d", False),  # Method A fail, no hit
    ]
    s = summarise(cases)
    assert s["zhr_method_a"] == 0.5
    assert s["zhr_with_sweep"] == 0.25
    assert s["n_new_fails"] == 1
    assert s["n_cases_by_rule"] == {"neg_typology": 0, "neg_flagged": 2}


def test_summary_refuses_an_empty_system() -> None:
    with pytest.raises(ValueError, match="no cases"):
        summarise([])
