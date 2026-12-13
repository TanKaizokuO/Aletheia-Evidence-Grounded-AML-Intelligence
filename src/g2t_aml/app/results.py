"""Typed results the application hands to a UI. Every one is JSON-serialisable via ``to_dict``.

Nothing here computes anything: these are containers. The numbers in them come from the
fact layer (:mod:`g2t_aml.facts`) and the evaluation layer (:mod:`g2t_aml.eval`), and this
package adds no threshold of its own (D-075).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

from g2t_aml.data.canonical import CanonicalGraph
from g2t_aml.facts.schema import CaseFacts, Unavailable

__all__ = [
    "Analysis",
    "ClaimResult",
    "DetectedPattern",
    "DisplayStats",
    "Generator",
    "Narrative",
    "Omission",
    "ScoreResult",
    "Scorer",
    "Verification",
    "jsonable",
]


def jsonable(value: Any) -> Any:  # noqa: PLR0911 -- one return per kind of value
    """Convert a record value into something ``json.dumps`` accepts.

    Args:
        value: Anything a fact record or a check result can hold.

    Returns:
        Datetimes as ISO-8601, ``Unavailable`` as ``{"available": false, "reason": ...}``,
        dataclasses, enums, mappings and sequences recursively converted.
    """
    if isinstance(value, Unavailable):
        return {"available": False, "reason": value.reason}
    if isinstance(value, datetime | date):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return jsonable(value.to_dict())
    if hasattr(value, "value") and hasattr(value, "name") and not isinstance(value, str):
        return jsonable(value.value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class ScoreResult:
    """An illicitness score for a case, or the honest reason there is none.

    Attributes:
        score: Risk probability in [0, 1], or None. **Never a placeholder**: when no model
            could run, this is None and ``reason`` says why.
        reason: Why ``score`` is None; None when a score exists.
        model_version: The checkpoint that produced the score.
        top_nodes: ``(account, attention)`` pairs, highest first, when the scorer exposes
            attribution.
        note: A caveat to display beside the number, e.g. that the encoder was trained on
            a different distribution than the upload.
    """

    score: float | None
    reason: str | None = None
    model_version: str | None = None
    top_nodes: tuple[tuple[str, float], ...] = ()
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the score as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        return {
            "score": self.score,
            "reason": self.reason,
            "model_version": self.model_version,
            "top_nodes": [{"account": n, "attention": a} for n, a in self.top_nodes],
            "note": self.note,
        }


@runtime_checkable
class Scorer(Protocol):
    """Anything that can attach an illicitness score to a case."""

    name: str

    def score(self, case: CanonicalGraph, seed_node: str) -> ScoreResult:
        """Score one case.

        Args:
            case: The case subgraph.
            seed_node: The focal account.

        Returns:
            The score, or a result whose ``score`` is None and whose ``reason`` explains.
        """
        ...


@dataclass(frozen=True)
class DetectedPattern:
    """A structural pattern the fact layer detected.

    Attributes:
        name: Motif name, e.g. ``"fan_out"``.
        descriptors: Its quantitative descriptors, e.g. ``{"width": 8}``.
    """

    name: str
    descriptors: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the pattern as a JSON-serialisable mapping.

        Returns:
            Name and descriptors.
        """
        return {"name": self.name, "descriptors": jsonable(self.descriptors)}


@dataclass(frozen=True)
class DisplayStats:
    """Numbers for the summary panel. Nothing here is summed across currencies.

    Attributes:
        n_accounts: Accounts in the case.
        n_transactions: Transactions in the case, self-loops included.
        n_self_loops: Of those, transactions from an account to itself.
        time_start: First transaction, ISO-8601.
        time_end: Last transaction, ISO-8601.
        span_hours: Observed extent in hours.
        case_by_currency: One row per payment currency: ``currency``, ``n_transactions``,
            ``total_paid``. Each total is within one currency.
        focal_inflow: One row per receiving currency for the focal account: ``currency``,
            ``n_transactions``, ``total``. Self-loops excluded.
        focal_outflow: The same for payments.
        n_counterparties_in: Distinct senders to the focal account.
        n_counterparties_out: Distinct recipients of the focal account.
        patterns: Motifs the fact layer detected.
        typology: ``{label, source, confidence}`` from the fact record.
        role: The focal account's controlled role.
        burst_detected: Whether the temporal block found a burst.
    """

    n_accounts: int
    n_transactions: int
    n_self_loops: int
    time_start: str | None
    time_end: str | None
    span_hours: float | None
    case_by_currency: list[dict[str, Any]]
    focal_inflow: list[dict[str, Any]]
    focal_outflow: list[dict[str, Any]]
    n_counterparties_in: int
    n_counterparties_out: int
    patterns: list[DetectedPattern]
    typology: dict[str, Any]
    role: str
    burst_detected: bool | None

    def to_dict(self) -> dict[str, Any]:
        """Return the stats as a JSON-serialisable mapping.

        Returns:
            Every field, patterns expanded.
        """
        out = dataclasses.asdict(self)
        out["patterns"] = [p.to_dict() for p in self.patterns]
        return jsonable(out)


@dataclass
class Analysis:
    """One investigation: the case, its facts, its score and its display statistics.

    Attributes:
        case_id: The case identifier.
        focal_account: The account the case is about.
        source: ``"upload"`` or ``"dataset"``.
        case: The case subgraph. Not included in :meth:`to_dict` as a frame; its nodes and
            edges are, under ``graph``.
        facts: The fact record, with ``model_signal`` populated when a score exists.
        score: The illicitness score or the reason there is none.
        stats: Display statistics.
        window: ``{"start", "end", "rule"}`` of the case window.
        provenance: Extraction provenance plus the app-level notes.
        notes: Caveats worth showing the user (deviations, ignored columns).
    """

    case_id: str
    focal_account: str
    source: str
    case: CanonicalGraph
    facts: CaseFacts
    score: ScoreResult
    stats: DisplayStats
    window: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the analysis as a JSON-serialisable mapping.

        Returns:
            Identity, score, stats, the full fact record and the case graph.
        """
        from g2t_aml.app.protocol import case_to_payload
        from g2t_aml.facts.schema import facts_to_dict

        graph = case_to_payload(self.case, seed_node=self.focal_account)
        return {
            "case_id": self.case_id,
            "focal_account": self.focal_account,
            "source": self.source,
            "score": self.score.to_dict(),
            "stats": self.stats.to_dict(),
            "window": dict(self.window),
            "notes": list(self.notes),
            "provenance": jsonable(self.provenance),
            "facts": facts_to_dict(self.facts),
            "graph": {"nodes": graph["nodes"], "edges": graph["edges"]},
        }


@dataclass(frozen=True)
class Narrative:
    """A narrative and where it came from.

    Attributes:
        text: The narrative.
        system: ``"template"``, or one of ``S1``/``B7``/``B6``/``A1``.
        method: ``"template"``, ``"remote_llm"`` or ``"precomputed"``.
        precomputed: True when the text was read from a cache rather than produced for this
            request. A UI must say so.
        latency_s: Generation time in seconds, when known.
        model_info: Description of the model that produced it.
        error: A message when generation failed; ``text`` is then empty.
    """

    text: str
    system: str
    method: str
    precomputed: bool = False
    latency_s: float | None = None
    model_info: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the narrative as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        return jsonable(dataclasses.asdict(self))  # type: ignore[no-any-return]


@runtime_checkable
class Generator(Protocol):
    """Anything that turns an :class:`Analysis` into a :class:`Narrative`."""

    def generate(self, analysis: Analysis) -> Narrative:
        """Produce a narrative.

        Args:
            analysis: The investigation.

        Returns:
            The narrative; on failure, one with empty ``text`` and ``error`` set.
        """
        ...


@dataclass(frozen=True)
class ClaimResult:
    """One checked claim.

    Attributes:
        text: The narrative text the claim was read from.
        span: ``(start, end)`` character offsets into the narrative.
        field_path: The fact field it was checked against, or None.
        claim_type: The tolerance class.
        verdict: ``supported``, ``contradicted`` or ``unverifiable``.
        evidence: What the record says, or None when it says nothing.
        reason: The checker's explanation.
        hallucination_class: ``H1``..``H8`` for an adverse verdict, else None.
        is_critical: Whether the class is one of H4, H6, H7.
    """

    text: str
    span: tuple[int, int]
    field_path: str | None
    claim_type: str
    verdict: str
    evidence: Any
    reason: str
    hallucination_class: str | None
    is_critical: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the claim as a JSON-serialisable mapping.

        Returns:
            Every field, with the evidence made JSON-safe.
        """
        out = dataclasses.asdict(self)
        out["span"] = list(self.span)
        out["evidence"] = jsonable(self.evidence)
        return out


@dataclass(frozen=True)
class Omission:
    """A fact the narrative should have mentioned and did not.

    Attributes:
        kind: ``"exculpatory"`` (class H9: a fact that weakens the suspicion) or
            ``"salient"`` (a field the typology's frozen salience list requires).
        field_path: The fact field.
        description: Why it matters.
        hallucination_class: ``"H9"`` for an exculpatory omission, else None.
        evidence: What the record says about it.
    """

    kind: str
    field_path: str
    description: str
    hallucination_class: str | None = None
    evidence: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Return the omission as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        out = dataclasses.asdict(self)
        out["evidence"] = jsonable(self.evidence)
        return out


@dataclass(frozen=True)
class Verification:
    """The checker's verdict on one narrative.

    Attributes:
        zhr: Zero-Hallucination, per narrative: 1 when no claim is contradicted, else 0.
        n_claims: Claims checked, including text-level findings (guilt, regulation, entity
            type).
        n_supported: Claims the record entails.
        n_contradicted: Claims the record refutes.
        n_unverifiable: Claims the record cannot speak to.
        precision: Supported over all claims (1.0 when there are none).
        recall: Salient-field coverage: required fields correctly asserted over required
            fields the record supports.
        f1: Harmonic mean of precision and recall.
        claims: Every claim, in document order.
        omissions: Exculpatory (H9) and salient omissions.
        categories: Hallucination classes present, each ``{id, title, severity, count,
            critical}``, H9 included.
        critical_error: True when the narrative carries an H4, H6 or H7 finding.
        extractor: Which claim extractor produced the claims.
    """

    zhr: int
    n_claims: int
    n_supported: int
    n_contradicted: int
    n_unverifiable: int
    precision: float
    recall: float
    f1: float
    claims: tuple[ClaimResult, ...]
    omissions: tuple[Omission, ...]
    categories: tuple[dict[str, Any], ...]
    critical_error: bool
    extractor: str = "method_a_deterministic"

    def to_dict(self) -> dict[str, Any]:
        """Return the verification as a JSON-serialisable mapping.

        Returns:
            Every field, claims and omissions expanded.
        """
        return {
            "zhr": self.zhr,
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "n_contradicted": self.n_contradicted,
            "n_unverifiable": self.n_unverifiable,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "claims": [c.to_dict() for c in self.claims],
            "omissions": [o.to_dict() for o in self.omissions],
            "categories": [dict(c) for c in self.categories],
            "critical_error": self.critical_error,
            "extractor": self.extractor,
        }
