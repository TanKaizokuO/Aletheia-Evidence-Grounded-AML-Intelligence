"""Method A / Method B agreement over a test slice, with Method B served by any ``Teacher``.

Method A is the deterministic extractor run the way ``eval.report`` runs it: the case's
Bronze slot alignment is the reference, claims are checked by the Phase 3 checker. Method B
is :class:`~g2t_aml.eval.claim_extraction.llm_based.LLMClaimExtractor` and **never** reaches
the checker (D-078); this module adds no checker call on Method B's claims. Only Method A's
claims are checked, because only Method A's verdicts come from the checker.

The slice is ``scripts/15_score_slice.py::select_slice``: the first ``limit`` test case ids
sorted ascending. That script's module name starts with a digit and cannot be imported, so
the selection is reimplemented here with identical semantics.

Text-level findings (``check_narrative_text``) are deliberately not part of Method A's
side of the agreement: they carry no claim span and so cannot be aligned against Method
B's spans.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from g2t_aml.corpus.factsio import facts_from_dict
from g2t_aml.corpus.record import BronzeNarrative, SlotAnnotation
from g2t_aml.corpus.silver.api_client import BudgetExceeded, Teacher, TeacherError
from g2t_aml.eval.claim_extraction.agreement import (
    AgreementCase,
    AgreementReport,
    measure_agreement,
)
from g2t_aml.eval.claim_extraction.deterministic import DeterministicClaimExtractor
from g2t_aml.eval.claim_extraction.llm_based import (
    DECOMPOSITION_PROMPT_NAME,
    ENTAILMENT_PROMPT_NAME,
    LLMClaimExtractor,
    LLMExtractionError,
    LLMExtractionReport,
)
from g2t_aml.eval.types import load_system_outputs
from g2t_aml.facts.checkers import CheckContext, CheckResult, check_claim
from g2t_aml.facts.config import FactConfig
from g2t_aml.facts.schema import CaseFacts
from g2t_aml.facts.vocab import ControlledVocabulary, load_vocabulary
from g2t_aml.utils.hashing import hash_id_list
from g2t_aml.utils.io import read_jsonl, write_json, write_jsonl
from g2t_aml.utils.run_context import RunContext

__all__ = ["MethodBSummary", "run_method_b_agreement"]

#: Pooled-section key in ``agreement.json``.
POOLED_KEY = "pooled"


@dataclass(frozen=True)
class MethodBSummary:
    """What a Method B agreement run produced.

    Attributes:
        out_dir: Directory holding every output file.
        slice_ids_hash: Hash of the slice's case ids.
        n_slice: Number of cases on the slice.
        n_scored: Cases scored by both methods, per system.
        n_failed: Cases whose Method B call failed, per system.
        n_missing: Slice cases a system produced no narrative for, per system.
        pooled: Agreement over every system's scored cases together.
        per_system: Agreement per system.
        cost_usd: Cost reported by the teacher across all Method B calls.
    """

    out_dir: Path
    slice_ids_hash: str
    n_slice: int
    n_scored: Mapping[str, int]
    n_failed: Mapping[str, int]
    n_missing: Mapping[str, int]
    pooled: AgreementReport
    per_system: Mapping[str, AgreementReport]
    cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a JSON-serialisable mapping.

        Returns:
            Counts, cost and the agreement reports.
        """
        return {
            "out_dir": str(self.out_dir),
            "slice_ids_hash": self.slice_ids_hash,
            "n_slice": self.n_slice,
            "n_scored": dict(self.n_scored),
            "n_failed": dict(self.n_failed),
            "n_missing": dict(self.n_missing),
            "cost_usd": self.cost_usd,
            "pooled": self.pooled.to_dict(),
            "per_system": {name: r.to_dict() for name, r in self.per_system.items()},
        }


@dataclass(frozen=True)
class _SliceCase:
    """One slice case as the corpus records it."""

    facts: CaseFacts
    bronze: BronzeNarrative


def _select_slice_ids(corpus_path: Path, limit: int) -> list[str]:
    """Pick the first ``limit`` test case ids, sorted ascending.

    Same semantics as ``scripts/15_score_slice.py::select_slice``.

    Args:
        corpus_path: ``bronze.jsonl``.
        limit: Slice size; 0 means every test record.

    Returns:
        The case ids.
    """
    ids = sorted(
        str(row["case_id"])
        for row in read_jsonl(corpus_path)
        if isinstance(row, dict) and str(row.get("split")) == "test"
    )
    return ids[:limit] if limit else ids


def _load_slice(corpus_path: Path, ids: list[str]) -> dict[str, _SliceCase]:
    """Load the fact record and Bronze alignment of each slice case.

    Args:
        corpus_path: ``bronze.jsonl``.
        ids: The slice.

    Returns:
        Case id to its record and alignment.
    """
    wanted = set(ids)
    cases: dict[str, _SliceCase] = {}
    for row in read_jsonl(corpus_path):
        if not isinstance(row, dict) or str(row.get("case_id")) not in wanted:
            continue
        case_id = str(row["case_id"])
        generator = row.get("generator") or {}
        cases[case_id] = _SliceCase(
            facts=facts_from_dict(dict(row["facts"])),
            bronze=BronzeNarrative(
                case_id=case_id,
                text=str(row["target_narrative"]),
                annotated="",
                slots=tuple(
                    SlotAnnotation.from_dict(s)
                    for s in row.get("target_slots") or ()
                    if isinstance(s, dict)
                ),
                family=str(generator.get("family", "unknown")),
                variant=int(generator.get("variant", 0)),
            ),
        )
    return cases


def _narratives(
    name: str, path: Path | None, slice_cases: Mapping[str, _SliceCase]
) -> tuple[dict[str, str], int]:
    """Resolve one system's narratives on the slice.

    Args:
        name: System name.
        path: Generations JSONL, or None for B1 (the Bronze narrative).
        slice_cases: The slice.

    Returns:
        ``(case id -> narrative, number of duplicate rows ignored)``. The first row per
        case id wins.
    """
    if path is None:
        return {cid: case.bronze.text for cid, case in slice_cases.items()}, 0
    out: dict[str, str] = {}
    duplicates = 0
    for output in load_system_outputs(path, system=name):
        if output.case_id not in slice_cases:
            continue
        if output.case_id in out:
            duplicates += 1
            continue
        out[output.case_id] = output.narrative
    return out, duplicates


def _method_a(
    narrative: str,
    case: _SliceCase,
    vocabulary: ControlledVocabulary,
    config: FactConfig,
) -> tuple[CheckResult, ...]:
    """Run Method A and check its claims.

    Args:
        narrative: The narrative.
        case: The slice case.
        vocabulary: Shared controlled vocabulary.
        config: Fact config.

    Returns:
        One checker result per Method A claim.
    """
    claims = DeterministicClaimExtractor(bronze=case.bronze, vocabulary=vocabulary).extract(
        narrative, case.facts
    )
    ctx = CheckContext(facts=case.facts, config=config, vocabulary=vocabulary)
    return tuple(check_claim(claim, ctx) for claim in claims)


def run_method_b_agreement(  # noqa: PLR0915 -- one linear pipeline
    teacher: Teacher,
    systems: Mapping[str, Path | None],
    *,
    corpus_path: Path,
    out_dir: Path,
    limit: int = 100,
    max_workers: int = 8,
) -> MethodBSummary:
    """Measure Method A / Method B agreement per system and pooled.

    Args:
        teacher: Serves Method B's decompose and entail calls.
        systems: System name to a generations JSONL; None means B1, the Bronze
            ``target_narrative`` of each slice case.
        corpus_path: ``bronze.jsonl``; supplies the slice, fact records and alignments.
        out_dir: New directory to write into. Existing files are never overwritten.
        limit: Slice size (first ``limit`` test ids sorted); 0 means every test case.
        max_workers: Concurrent Method B cases.

    Returns:
        The summary, also written to ``summary.json``.

    Raises:
        FileExistsError: If ``out_dir`` already holds a ``summary.json``.
        BudgetExceeded: Propagated from the teacher; nothing is written for the run.
        EvaluationInputError: If a generations file is missing or malformed.
    """
    out_dir = Path(out_dir)
    if (out_dir / "summary.json").exists():
        raise FileExistsError(f"{out_dir} already holds a run; use a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = _select_slice_ids(corpus_path, limit)
    slice_cases = _load_slice(corpus_path, ids)
    ids = [cid for cid in ids if cid in slice_cases]
    ids_hash = hash_id_list(ids)

    vocabulary = load_vocabulary()
    config = FactConfig()
    extractor = LLMClaimExtractor(teacher)

    jobs: list[tuple[str, str, str]] = []  # (system, case_id, narrative)
    n_missing: dict[str, int] = {}
    duplicates: dict[str, int] = {}
    for name, path in systems.items():
        narratives, dup = _narratives(name, path, slice_cases)
        duplicates[name] = dup
        n_missing[name] = len(ids) - len(narratives)
        jobs.extend((name, cid, narratives[cid]) for cid in ids if cid in narratives)

    def work(job: tuple[str, str, str]) -> tuple[AgreementCase, LLMExtractionReport]:
        """Run both methods on one (system, case)."""
        _, cid, narrative = job
        case = slice_cases[cid]
        method_a = _method_a(narrative, case, vocabulary, config)
        report = extractor.report(narrative, case.facts)
        return (
            AgreementCase(
                case_id=cid, narrative=narrative, method_a=method_a, method_b=report.claims
            ),
            report,
        )

    scored: dict[str, list[AgreementCase]] = {name: [] for name in systems}
    n_failed: Counter[str] = Counter()
    claim_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    cost = 0.0

    pool = ThreadPoolExecutor(max_workers=max(1, max_workers))
    try:
        futures = [pool.submit(work, job) for job in jobs]
        for job, future in zip(jobs, futures, strict=True):
            system, cid, _ = job
            try:
                agreement_case, report = future.result()
            except (TeacherError, LLMExtractionError) as exc:
                n_failed[system] += 1
                error_rows.append(
                    {
                        "system": system,
                        "case_id": cid,
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:500],
                    }
                )
                continue
            scored[system].append(agreement_case)
            cost += report.cost_usd
            claim_rows.append(
                {
                    "system": system,
                    "case_id": cid,
                    "unlocated": report.unlocated,
                    "cost_usd": report.cost_usd,
                    "claims": [c.to_dict() for c in report.claims],
                }
            )
    except BudgetExceeded:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)

    per_system = {name: measure_agreement(cases) for name, cases in scored.items()}
    pooled = measure_agreement([c for cases in scored.values() for c in cases])

    write_json(
        out_dir / "agreement.json",
        {
            "slice_ids_hash": ids_hash,
            "n_slice": len(ids),
            "per_system": {name: r.to_dict() for name, r in per_system.items()},
            POOLED_KEY: pooled.to_dict(),
        },
    )
    write_jsonl(out_dir / "method_b_claims.jsonl", claim_rows, canonical=False)
    write_jsonl(out_dir / "errors.jsonl", error_rows, canonical=False)

    summary = MethodBSummary(
        out_dir=out_dir,
        slice_ids_hash=ids_hash,
        n_slice=len(ids),
        n_scored={name: len(cases) for name, cases in scored.items()},
        n_failed={name: n_failed[name] for name in systems},
        n_missing=n_missing,
        pooled=pooled,
        per_system=per_system,
        cost_usd=cost,
    )
    summary_dict = summary.to_dict()
    summary_dict["n_duplicate_rows_ignored"] = duplicates
    write_json(out_dir / "summary.json", summary_dict)

    RunContext.capture(
        experiment_name="external_method_b_agreement",
        cfg={
            "systems": {n: (str(p) if p is not None else None) for n, p in systems.items()},
            "limit": limit,
            "max_workers": max_workers,
            "corpus_path": str(corpus_path),
        },
        seeds={},
        model_id=teacher.spec.model,
        teacher_key=teacher.spec.key,
        prompts=[DECOMPOSITION_PROMPT_NAME, ENTAILMENT_PROMPT_NAME],
        slice_ids_hash=ids_hash,
        corpus_path=str(corpus_path),
    ).save(out_dir)
    return summary
