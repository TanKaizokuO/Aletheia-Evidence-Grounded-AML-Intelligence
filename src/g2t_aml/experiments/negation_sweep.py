"""Supplementary negation sweep: negated errors that Method A cannot see (RESULTS §4.12.1).

Method A turns no negated sentence into a claim, so a narrative that writes "no flagged
transaction" over a case with a flagged transaction passes Zero-Hallucination. Two negated
statements are unambiguous against the fact record and are never made by Bronze, the corpus
the instrument was built on:

* ``neg_typology``: "no (laundering) typology" when ``typology.label`` is a ground-truth
  typology rather than ``unclassified`` (Bronze uses the phrase on ``unclassified`` only).
* ``neg_flagged``: "no flagged/illicit transaction" when ``labels.n_illicit_transactions``
  is at least 1 (Bronze uses it at 0 only).

This is a **supplementary column, not the instrument**: it lives outside ``eval/``, owns no
verdict there, and changes no frozen number. A case fails the sweep when Method A failed it
or when either rule fires. A rule whose field is absent or not a measured value is skipped,
never counted (invariants 4 and 10).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

UNCLASSIFIED = "unclassified"

# "no typology claim is made from shape" says nothing about the label (Bronze, 477 times).
_NEG_TYPOLOGY = re.compile(r"\bno\s+(?:laundering\s+)?typology\b(?!\s+claim)", re.IGNORECASE)
_NEG_FLAGGED = re.compile(
    r"\bno\s+(?:flagged|illicit)\s+transactions?\b"
    r"|\bnone\s+of\s+(?:the|its)\s+transactions\s+(?:is|are|was|were)\s+flagged\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NegationHit:
    """One negated statement the record contradicts.

    Attributes:
        rule: ``neg_typology`` or ``neg_flagged``.
        matched: The matched text.
        field: The fact path the statement contradicts.
        record_value: The record's value at that path.
    """

    rule: str
    matched: str
    field: str
    record_value: str | int


@dataclass(frozen=True)
class CaseSweep:
    """The sweep's result for one narrative.

    Attributes:
        system: System name.
        case_id: Case id.
        method_a_pass: Method A's Zero-Hallucination verdict for the narrative.
        hits: Negated statements the record contradicts.
    """

    system: str
    case_id: str
    method_a_pass: bool
    hits: tuple[NegationHit, ...] = field(default_factory=tuple)

    @property
    def sweep_pass(self) -> bool:
        """Return True when Method A passed the narrative and no rule fired."""
        return self.method_a_pass and not self.hits


def _measured_int(value: Any) -> int | None:
    """Return ``value`` when it is a measured integer, else None (sentinels, bools, nulls)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def find_negation_hits(narrative: str, facts: Mapping[str, Any]) -> tuple[NegationHit, ...]:
    """Find negated statements in ``narrative`` that the fact record contradicts.

    Args:
        narrative: The generated text.
        facts: The case's serialised fact record (``case_facts`` as stored in the corpus).

    Returns:
        One hit per rule that fires, at most one per rule, in rule order.
    """
    hits: list[NegationHit] = []
    typology = facts.get("typology")
    label = typology.get("label") if isinstance(typology, Mapping) else None
    if isinstance(label, str) and label != UNCLASSIFIED:
        m = _NEG_TYPOLOGY.search(narrative)
        if m:
            hits.append(NegationHit("neg_typology", m.group(0), "typology.label", label))
    labels = facts.get("labels")
    n_illicit = (
        _measured_int(labels.get("n_illicit_transactions")) if isinstance(labels, Mapping) else None
    )
    if n_illicit is not None and n_illicit >= 1:
        m = _NEG_FLAGGED.search(narrative)
        if m:
            hits.append(
                NegationHit("neg_flagged", m.group(0), "labels.n_illicit_transactions", n_illicit)
            )
    return tuple(hits)


def summarise(cases: Iterable[CaseSweep]) -> dict[str, Any]:
    """Reduce one system's case results to its two Zero-Hallucination rates.

    Args:
        cases: Every scored narrative of one system.

    Returns:
        ``n_cases``, Method A's ZHR, the sweep ZHR, the number of narratives each rule fired
        on, and ``n_new_fails`` (narratives Method A passed that the sweep fails).

    Raises:
        ValueError: If ``cases`` is empty; a rate over no narratives is not a number.
    """
    rows = list(cases)
    if not rows:
        raise ValueError("no cases to summarise")
    n = len(rows)
    rules = ("neg_typology", "neg_flagged")
    return {
        "n_cases": n,
        "zhr_method_a": sum(c.method_a_pass for c in rows) / n,
        "zhr_with_sweep": sum(c.sweep_pass for c in rows) / n,
        "n_new_fails": sum(c.method_a_pass and bool(c.hits) for c in rows),
        "n_cases_by_rule": {r: sum(any(h.rule == r for h in c.hits) for c in rows) for r in rules},
    }
