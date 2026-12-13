"""Verify a narrative against its fact record, and export an investigation.

This module composes the Phase 10 harness and adds no logic of its own to it: claims come
from :class:`~g2t_aml.eval.claim_extraction.deterministic.DeterministicClaimExtractor`
(Method A), verdicts from the Phase 3 checker via
:func:`~g2t_aml.eval.layer2_faithfulness.score_case`, hallucination classes from
:mod:`g2t_aml.eval.taxonomy_scorer`, and the salient fields from the frozen salience lists.
No threshold is defined here (D-075).

**Zero-Hallucination is per narrative**: 1 if no claim is contradicted, else 0. It is the
headline for the reason D-077 gives -- one fabricated fact makes a SAR unfileable.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime

from g2t_aml.app.generation import render_template
from g2t_aml.app.results import (
    Analysis,
    ClaimResult,
    Narrative,
    Omission,
    Verification,
    jsonable,
)
from g2t_aml.corpus.bronze.renderer import RenderError
from g2t_aml.eval.claim_extraction.deterministic import DeterministicClaimExtractor
from g2t_aml.eval.layer2_faithfulness import score_case
from g2t_aml.eval.taxonomy_scorer import CRITICAL_IDS, EXCULPATORY_FACTS, classify, omissions
from g2t_aml.eval.types import ScoredCase, SystemOutput
from g2t_aml.facts.checkers import Verdict
from g2t_aml.facts.config import FactConfig
from g2t_aml.facts.salience import field_value, salience_report
from g2t_aml.facts.schema import CASE_FACTS_SCHEMA_VERSION
from g2t_aml.facts.taxonomy import class_by_id
from g2t_aml.facts.vocab import ControlledVocabulary, load_vocabulary

__all__ = ["export_bundle", "verify"]


def verify(
    analysis: Analysis,
    narrative: Narrative | str,
    *,
    config: FactConfig | None = None,
    vocabulary: ControlledVocabulary | None = None,
) -> Verification:
    """Check one narrative against the analysis's fact record.

    Args:
        analysis: The investigation the narrative is about.
        narrative: The narrative (or its text).
        config: Fact-layer thresholds and tolerance policy. Defaults are the published ones.
        vocabulary: The controlled vocabulary. Loaded from disk when omitted.

    Returns:
        The per-claim verdicts, omissions (exculpatory H9 and salient), hallucination
        classes present, and the narrative-level metrics.

    Raises:
        ValueError: If the narrative is empty. An empty narrative scores as trivially
            non-hallucinating, and a UI that verified a failed generation would show a
            perfect score for nothing.
    """
    text = narrative.text if isinstance(narrative, Narrative) else narrative
    system = narrative.system if isinstance(narrative, Narrative) else "narrative"
    if not text.strip():
        raise ValueError("cannot verify an empty narrative")

    facts = analysis.facts
    cfg = config if config is not None else FactConfig()
    vocab = vocabulary if vocabulary is not None else load_vocabulary()

    # Method A aligns against the Bronze rendering of the same record, exactly as the
    # evaluation harness does; with no rendering it degrades to rules alone.
    try:
        reference = render_template(facts)
    except RenderError:
        reference = None
    claims = DeterministicClaimExtractor(bronze=reference, vocabulary=vocab).extract(text, facts)

    scored = ScoredCase(SystemOutput(system=system, case_id=facts.case_id, narrative=text), facts)
    faithfulness = score_case(scored, claims, config=cfg, vocabulary=vocab)

    claim_results: list[ClaimResult] = []
    counts: dict[str, int] = {}
    for result in faithfulness.results:
        assignment = classify(result)
        klass = assignment[0] if assignment is not None else None
        if klass is not None:
            counts[klass] = counts.get(klass, 0) + 1
        path = result.claim.field_path
        evidence = result.expected
        if evidence is None and path is not None:
            evidence = field_value(facts, path)
        claim_results.append(
            ClaimResult(
                text=result.claim.raw_text,
                span=(int(result.claim.text_span[0]), int(result.claim.text_span[1])),
                field_path=path,
                claim_type=result.claim.claim_type.value,
                verdict=result.verdict.value,
                evidence=evidence,
                reason=result.reason,
                hallucination_class=klass,
                is_critical=klass in CRITICAL_IDS if klass is not None else False,
            )
        )
    claim_results.sort(key=lambda c: (c.span[0], c.span[1]))

    omitted: list[Omission] = []
    descriptions = {e.field_path: e.description for e in EXCULPATORY_FACTS}
    for finding in omissions(scored, faithfulness.results):
        path = finding.field_path or ""
        omitted.append(
            Omission(
                kind="exculpatory",
                field_path=path,
                description=descriptions.get(path, finding.reason),
                hallucination_class="H9",
                evidence=field_value(facts, path),
            )
        )
        counts["H9"] = counts.get("H9", 0) + 1
    covered = {
        r.claim.field_path
        for r in faithfulness.results
        if r.claim.field_path is not None and r.verdict is not Verdict.CONTRADICTED
    }
    # The instrument files an entity mention under no field path, so a narrative that
    # names the subject account never "covers" focal_entity.id in the coverage count. The
    # recall figure is reported as the instrument computes it; the omission *list* does not
    # tell a user the subject is missing from a narrative that opens by naming it.
    named_entities = {
        r.claim.raw_text
        for r in faithfulness.results
        if r.claim.field_path is None and r.verdict is Verdict.SUPPORTED
    }
    for path in salience_report(facts, vocab).required:
        if path == "focal_entity.id" and facts.focal_entity.id in named_entities:
            continue
        if path not in covered:
            omitted.append(
                Omission(
                    kind="salient",
                    field_path=path,
                    description=(
                        f"{path} is salient for a {facts.typology.label} case and the "
                        "narrative does not state it correctly"
                    ),
                    evidence=field_value(facts, path),
                )
            )

    categories = tuple(
        {
            "id": ident,
            "title": class_by_id(ident).title,
            "severity": class_by_id(ident).severity.value,
            "critical": ident in CRITICAL_IDS,
            "count": counts[ident],
        }
        for ident in sorted(counts)
    )
    return Verification(
        zhr=int(faithfulness.zero_hallucination),
        n_claims=faithfulness.n_claims,
        n_supported=faithfulness.n_supported,
        n_contradicted=faithfulness.n_contradicted,
        n_unverifiable=faithfulness.n_unverifiable,
        precision=faithfulness.fact_precision,
        recall=faithfulness.fact_coverage,
        f1=faithfulness.fact_f1,
        claims=tuple(claim_results),
        omissions=tuple(omitted),
        categories=categories,
        critical_error=any(c["critical"] for c in categories),
    )


def _claims_csv(verification: Verification) -> str:
    """Render claims and omissions as CSV.

    Args:
        verification: The verification.

    Returns:
        CSV text with a ``kind`` column distinguishing claims from omissions.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "kind",
            "text",
            "start",
            "end",
            "field_path",
            "claim_type",
            "verdict",
            "evidence",
            "reason",
            "hallucination_class",
            "is_critical",
        ]
    )
    for c in verification.claims:
        writer.writerow(
            [
                "claim",
                c.text,
                c.span[0],
                c.span[1],
                c.field_path or "",
                c.claim_type,
                c.verdict,
                json.dumps(jsonable(c.evidence)),
                c.reason,
                c.hallucination_class or "",
                c.is_critical,
            ]
        )
    for o in verification.omissions:
        writer.writerow(
            [
                "omission",
                "",
                "",
                "",
                o.field_path,
                o.kind,
                "omitted",
                json.dumps(jsonable(o.evidence)),
                o.description,
                o.hallucination_class or "",
                False,
            ]
        )
    return buffer.getvalue()


def export_bundle(
    analysis: Analysis, narrative: Narrative, verification: Verification
) -> dict[str, str]:
    """Build the downloadable files for an investigation.

    Args:
        analysis: The investigation.
        narrative: The narrative that was verified.
        verification: Its verification.

    Returns:
        File name to text content: ``sar.txt`` (the draft narrative with a provenance
        header), ``investigation.json`` (analysis, narrative and verification in full) and
        ``claims.csv`` (every claim and omission).
    """
    exported_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    header = [
        "DRAFT SUSPICIOUS ACTIVITY REPORT NARRATIVE -- for investigator review, not for filing",
        f"Case: {analysis.case_id}   Subject account: {analysis.focal_account}",
        f"Generated by: {narrative.system} ({narrative.method})"
        + ("   [PRECOMPUTED, not generated for this request]" if narrative.precomputed else ""),
        f"Verification: zero-hallucination={verification.zhr}  "
        f"supported={verification.n_supported}/{verification.n_claims}  "
        f"contradicted={verification.n_contradicted}  unverifiable={verification.n_unverifiable}",
        f"Exported: {exported_at}",
        "",
    ]
    investigation = {
        "exported_at": exported_at,
        "case_facts_schema_version": CASE_FACTS_SCHEMA_VERSION,
        "analysis": analysis.to_dict(),
        "narrative": narrative.to_dict(),
        "verification": verification.to_dict(),
    }
    return {
        "sar.txt": "\n".join(header) + narrative.text.strip() + "\n",
        "investigation.json": json.dumps(investigation, indent=2, sort_keys=True),
        "claims.csv": _claims_csv(verification),
    }
