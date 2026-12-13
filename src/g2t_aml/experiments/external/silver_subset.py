"""Build a Silver subset over the D-120 training cases with externally supplied teachers.

This is the Phase 5 build (``scripts/05_build_silver.py``) restricted to a prefix of the
training split and redirected into a caller-given, **new** directory. The teachers are
whatever :class:`~g2t_aml.corpus.silver.api_client.Teacher` objects the caller passes; this
module knows nothing about how they reach a model. Everything after generation is the
standard chain: verification and at most two repairs inside ``generate_one``, discard
logging, the quality filter and the ten-point harness.

**Case subset.** ``scripts/09_train_generator.py`` applies ``experiment.limit_cases`` by
sorting the Bronze *train records* by ``case_id`` and slicing (D-120). :func:`select_train_case_ids`
does exactly that over ``bronze.jsonl``, so ``limit_train=1573`` is the D-120 training subset
and any smaller limit is a prefix of it.

**Teacher families.** Nothing in assignment, generation or validation reads the literal
family names ``frontier`` / ``open_weights``; they appear only in docstrings and in the
config-path check ``specs_from_config`` (not used here). :func:`run_silver_subset` itself
requires two distinct teacher keys and two distinct families.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from g2t_aml.corpus.bronze.renderer import RENDERER_VERSION, RenderError, render_bronze
from g2t_aml.corpus.factsio import load_case_facts_file
from g2t_aml.corpus.silver.api_client import MIN_TEACHERS, CostTracker, Teacher
from g2t_aml.corpus.silver.generate import (
    CaseInput,
    SilverConfig,
    assign_teachers,
    discard_report,
    teacher_balance_report,
)
from g2t_aml.corpus.silver.quality import QualityConfig, filter_records
from g2t_aml.corpus.silver.run import run_generation
from g2t_aml.corpus.tokenization import get_token_counter
from g2t_aml.corpus.validate import validate_corpus
from g2t_aml.facts.vocab import ControlledVocabulary, load_vocabulary
from g2t_aml.utils.hashing import hash_id_list
from g2t_aml.utils.io import write_json, write_jsonl
from g2t_aml.utils.logging import get_logger
from g2t_aml.utils.run_context import RunContext

__all__ = [
    "SilverSubsetSummary",
    "build_silver_subset",
    "load_subset_cases",
    "run_silver_subset",
    "select_train_case_ids",
]

log = get_logger(__name__)

SUMMARY_FILE = "summary.json"


@dataclass(frozen=True)
class SilverSubsetSummary:
    """Outcome of one subset build.

    Attributes:
        n_cases: Cases the teachers were run on.
        n_requested: Case ids selected before exclusions.
        excluded: Exclusion reason to count (missing facts, too small, render error).
        per_teacher: Teacher key to ``assigned``, ``accepted``, ``discarded``,
            ``verification_discarded``, ``api_discarded``, ``repairs`` and ``discard_rate``.
        discard_rate: Overall discarded over attempted.
        verification_discard_rate: The model-attributable share, excluding API failures.
        discard_reasons: Reason to count, verification stage only.
        gate: Ten-point harness result and the discard-rate ceiling check.
        model_served: Teacher key to served-model string to response count.
        n_kept: Records surviving the quality filter.
        halted: Whether the run stopped on the budget cap.
        out_dir: Where everything was written.
    """

    n_cases: int
    n_requested: int
    excluded: dict[str, int]
    per_teacher: dict[str, dict[str, Any]]
    discard_rate: float
    verification_discard_rate: float
    discard_reasons: dict[str, int]
    gate: dict[str, Any]
    model_served: dict[str, dict[str, int]]
    n_kept: int
    halted: bool
    out_dir: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as the mapping written to ``summary.json``.

        Returns:
            A JSON-serialisable mapping.
        """
        return {
            "n_cases": self.n_cases,
            "n_requested": self.n_requested,
            "excluded": dict(self.excluded),
            "per_teacher": self.per_teacher,
            "discard_rate": self.discard_rate,
            "verification_discard_rate": self.verification_discard_rate,
            "discard_reasons": dict(self.discard_reasons),
            "gate": self.gate,
            "model_served": self.model_served,
            "n_kept": self.n_kept,
            "halted": self.halted,
            "out_dir": self.out_dir,
            "renderer_version": RENDERER_VERSION,
            **self.extra,
        }


def select_train_case_ids(bronze_path: Path, limit: int) -> list[str]:
    """Select the first ``limit`` Bronze train case ids in the D-120 order.

    The order is ``sorted(case_id)`` over the train records, which is what
    ``scripts/09_train_generator.py`` applies for ``experiment.limit_cases``. Case ids are
    content hashes, so a prefix is a deterministic pseudo-random subset of the split.

    Args:
        bronze_path: Path to ``bronze.jsonl``.
        limit: How many ids to keep; 0 keeps every train case.

    Returns:
        Sorted train case ids, truncated to ``limit``.

    Raises:
        FileNotFoundError: If ``bronze_path`` does not exist.
    """
    ids: set[str] = set()
    with Path(bronze_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                ids.add(str(row["case_id"]))
    ordered = sorted(ids)
    return ordered[:limit] if limit else ordered


def load_subset_cases(
    case_ids: Sequence[str],
    *,
    facts_dir: Path,
    split_manifest: Mapping[str, str],
    vocabulary: ControlledVocabulary,
    min_nodes: int,
) -> tuple[list[CaseInput], dict[str, int]]:
    """Load fact records for ``case_ids`` and re-render their Bronze drafts.

    Mirrors ``scripts/05_build_silver.py::_load_cases`` but over an explicit id list, in
    the order given.

    Args:
        case_ids: The cases to load.
        facts_dir: Directory of ``<case_id>.json`` fact records.
        split_manifest: Case id to split, from the frozen manifest.
        vocabulary: The controlled vocabulary.
        min_nodes: Exclude cases below this many accounts.

    Returns:
        ``(cases, exclusion counts)``.
    """
    excluded: dict[str, int] = {}
    cases: list[CaseInput] = []
    for case_id in case_ids:
        path = Path(facts_dir) / f"{case_id}.json"
        if not path.is_file():
            excluded["no_fact_record"] = excluded.get("no_fact_record", 0) + 1
            continue
        if case_id not in split_manifest:
            excluded["not_in_split_manifest"] = excluded.get("not_in_split_manifest", 0) + 1
            continue
        facts = load_case_facts_file(path)
        if facts.structure.n_nodes < min_nodes:
            excluded["below_min_nodes"] = excluded.get("below_min_nodes", 0) + 1
            continue
        try:
            bronze = render_bronze(facts, vocabulary=vocabulary)
        except RenderError as exc:
            log.error("case %s did not render: %s", case_id, exc)
            excluded["render_error"] = excluded.get("render_error", 0) + 1
            continue
        cases.append(
            CaseInput(case_id=case_id, split=split_manifest[case_id], facts=facts, bronze=bronze)
        )
    return cases, excluded


def run_silver_subset(
    teachers: Mapping[str, Teacher],
    *,
    limit_train: int,
    out_dir: Path,
    cfg_corpus: DictConfig | Mapping[str, Any],
    bronze_path: Path,
    facts_dir: Path,
    case_store: Path,
    split_manifest: Mapping[str, str],
    repo_root: Path,
    tracker: CostTracker | None = None,
    seed: int = 42,
    concurrency: int | None = None,
) -> SilverSubsetSummary:
    """Select the first ``limit_train`` train cases (D-120 order) and build their Silver.

    Args:
        teachers: Teacher key to client (two keys, two families).
        limit_train: Number of train cases; 1573 is the D-120 training subset, 300 a
            prefix of it. 0 means every train case.
        out_dir: A new output directory.
        cfg_corpus: The ``corpus`` config group.
        bronze_path: ``bronze.jsonl``, the source of the ordered train ids.
        facts_dir: Directory of fact records.
        case_store: Case store, for ``graph_ref``.
        split_manifest: Case id to split from the frozen manifest.
        repo_root: Repository root.
        tracker: Cost tracker wired into the teachers.
        seed: Global seed.
        concurrency: Worker threads override.

    Returns:
        The summary; see :func:`build_silver_subset`.

    Raises:
        ValueError: As :func:`build_silver_subset`.
        FileExistsError: As :func:`build_silver_subset`.
        FileNotFoundError: If ``bronze_path`` is missing.
    """
    from g2t_aml.corpus.graphref import build_graph_ref

    cfg = OmegaConf.create(cfg_corpus) if not isinstance(cfg_corpus, DictConfig) else cfg_corpus
    ids = select_train_case_ids(bronze_path, limit_train)
    vocab = load_vocabulary()
    cases, excluded = load_subset_cases(
        ids,
        facts_dir=facts_dir,
        split_manifest=split_manifest,
        vocabulary=vocab,
        min_nodes=int(cfg.min_nodes),
    )
    return build_silver_subset(
        teachers,
        cases=cases,
        out_dir=out_dir,
        cfg_corpus=cfg,
        split_manifest=split_manifest,
        graph_ref_for=lambda case_id: build_graph_ref(case_store, case_id, repo_root),
        repo_root=repo_root,
        tracker=tracker,
        vocabulary=vocab,
        n_requested=len(ids),
        excluded=excluded,
        seed=seed,
        concurrency=concurrency,
    )


def build_silver_subset(
    teachers: Mapping[str, Teacher],
    *,
    cases: Sequence[CaseInput],
    out_dir: Path,
    cfg_corpus: DictConfig | Mapping[str, Any],
    split_manifest: Mapping[str, str],
    graph_ref_for: Callable[[str], str],
    repo_root: Path,
    tracker: CostTracker | None = None,
    vocabulary: ControlledVocabulary | None = None,
    n_requested: int | None = None,
    excluded: Mapping[str, int] | None = None,
    seed: int = 42,
    concurrency: int | None = None,
) -> SilverSubsetSummary:
    """Generate, verify, filter and gate a Silver subset into a new directory.

    Cases come from :func:`select_train_case_ids` + :func:`load_subset_cases`. Assignment
    is :func:`~g2t_aml.corpus.silver.generate.assign_teachers` over exactly these cases, so
    a prefix subset is balanced within its own strata, not the full corpus's.

    Writes under ``out_dir`` only: ``silver.jsonl`` (accepted generation stream),
    ``silver_filtered.jsonl`` (after the quality filter), ``silver_discards.jsonl``,
    ``silver_discard_report.json``, ``silver_quality.json``, ``silver_validation.json``,
    ``silver_teacher_balance.json``, ``run_context.json`` and ``summary.json``.

    Args:
        teachers: Teacher key to client. Needs two distinct keys and two distinct families.
        cases: The cases to build, already loaded.
        out_dir: A **new** output directory.
        cfg_corpus: The ``corpus`` config group (``configs/corpus/silver.yaml`` values).
            Thresholds are read from ``generation``, ``verification`` and ``quality``.
        split_manifest: Case id to split, for harness check 10.
        graph_ref_for: Case id to its ``<case store>#<case_id>`` reference.
        repo_root: Repository root, for resolving graph references and git provenance.
        tracker: Cost tracker already wired into the teachers; a fresh one when omitted.
        vocabulary: Controlled vocabulary; loaded when omitted.
        n_requested: Ids selected before exclusions, for the summary.
        excluded: Exclusion counts from loading, for the summary.
        seed: Global seed recorded in the run context and on every record.
        concurrency: Worker threads; defaults to ``corpus.generation.concurrency``.

    Returns:
        The summary, also written to ``out_dir/summary.json``.

    Raises:
        ValueError: If fewer than two teachers or two families are given, or no cases.
        FileExistsError: If ``out_dir`` already holds a ``silver.jsonl`` or ``summary.json``
            (invariant 6: never overwrite results).
    """
    cfg = OmegaConf.create(cfg_corpus) if not isinstance(cfg_corpus, DictConfig) else cfg_corpus
    out_dir = Path(out_dir)
    if (
        len(teachers) < MIN_TEACHERS
        or len({t.spec.family for t in teachers.values()}) < MIN_TEACHERS
    ):
        raise ValueError("Silver needs two teachers from two different families")
    if not cases:
        raise ValueError("no cases to build")
    for name in ("silver.jsonl", SUMMARY_FILE):
        if (out_dir / name).exists():
            raise FileExistsError(f"{out_dir / name} exists; use a new output directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = vocabulary if vocabulary is not None else load_vocabulary()
    counter = get_token_counter(str(cfg.tokenizer))
    cost_tracker = tracker if tracker is not None else CostTracker()
    specs = tuple(t.spec for t in teachers.values())
    assignment = assign_teachers(cases, specs)

    silver_config = SilverConfig(
        max_unverifiable_rate=float(cfg.verification.max_unverifiable_rate),
        min_salience_coverage=float(cfg.verification.min_fact_recall),
        max_repair_attempts=int(cfg.generation.max_repair_attempts),
        min_words=int(cfg.generation.min_words),
        max_words=int(cfg.generation.max_words),
        tier=str(cfg.tier),
        seed=seed,
    )
    result = run_generation(
        list(cases),
        assignment,
        dict(teachers),
        vocabulary=vocab,
        config=silver_config,
        token_counter=counter,
        graph_ref_for=graph_ref_for,
        tracker=cost_tracker,
        checkpoint=None,
        records_path=out_dir / "silver.jsonl",
        discards_path=out_dir / "silver_discards.jsonl",
        concurrency=int(concurrency if concurrency is not None else cfg.generation.concurrency),
    )

    qcfg = cfg.quality
    kept, quality = filter_records(
        result.records,
        {c.case_id: c.bronze.text for c in cases},
        config=QualityConfig(
            dedup_jaccard=float(qcfg.dedup_jaccard),
            bronze_verbatim_jaccard=float(qcfg.bronze_verbatim_jaccard),
            min_sections=int(qcfg.min_sections),
            min_section_words=int(qcfg.min_section_words),
            max_ngram_repeats=int(qcfg.max_ngram_repeats),
            min_type_token_ratio=float(qcfg.min_type_token_ratio),
        ),
    )
    report = validate_corpus(
        kept,
        repo_root=repo_root,
        split_manifest=dict(split_manifest),
        vocabulary=vocab,
        token_counter=counter,
        dedup_threshold=float(qcfg.dedup_jaccard),
    )
    sample_size = int(cfg.verification.gate_sample_size)
    sample_report = None
    if len(kept) > sample_size:
        sample = random.Random(seed).sample(kept, sample_size)
        sample_report = validate_corpus(
            sample,
            repo_root=repo_root,
            split_manifest=dict(split_manifest),
            vocabulary=vocab,
            token_counter=counter,
            dedup_threshold=float(qcfg.dedup_jaccard),
        )

    discards = discard_report(result.discards, result.n_attempted)
    balance = teacher_balance_report(assignment, cases, kept={str(r["case_id"]) for r in kept})

    write_jsonl(out_dir / "silver_filtered.jsonl", kept)
    write_json(out_dir / "silver_validation.json", report.to_dict(), canonical=True)
    if sample_report is not None:
        write_json(
            out_dir / "silver_validation_sample.json", sample_report.to_dict(), canonical=True
        )
    write_json(out_dir / "silver_discard_report.json", discards, canonical=True)
    write_json(out_dir / "silver_teacher_balance.json", balance, canonical=True)
    write_json(out_dir / "silver_quality.json", quality.to_dict(), canonical=True)

    # --- per-teacher accounting -------------------------------------------------
    assigned = Counter(assignment[c.case_id] for c in cases)
    accepted = Counter(str(r.get("generator", {}).get("teacher", "-")) for r in result.records)
    discarded = Counter(d.teacher for d in result.discards)
    api_discarded = Counter(d.teacher for d in result.discards if d.stage == "api")
    repairs: Counter[str] = Counter()
    served: dict[str, Counter[str]] = {key: Counter() for key in teachers}
    for outcome in result.outcomes:
        repairs[outcome.teacher] += outcome.attempts
        for response in outcome.responses:
            served[outcome.teacher][response.model_served] += 1
    attempted_by = Counter(o.teacher for o in result.outcomes)
    per_teacher = {
        key: {
            "family": teachers[key].spec.family,
            "model": teachers[key].spec.model,
            "assigned": assigned.get(key, 0),
            "attempted": attempted_by.get(key, 0),
            "accepted": accepted.get(key, 0),
            "discarded": discarded.get(key, 0),
            "api_discarded": api_discarded.get(key, 0),
            "verification_discarded": discarded.get(key, 0) - api_discarded.get(key, 0),
            "repairs": repairs.get(key, 0),
            "discard_rate": (
                round(discarded.get(key, 0) / attempted_by[key], 6)
                if attempted_by.get(key)
                else 0.0
            ),
        }
        for key in sorted(teachers)
    }
    ceiling = float(cfg.verification.max_discard_rate)
    gate = {
        "ten_point_passed": bool(report.gate_passed),
        "ten_point_failed": report.failed,
        "ten_point_total": report.total,
        "sample_passed": None if sample_report is None else bool(sample_report.gate_passed),
        "discard_rate_ceiling": ceiling,
        "discard_rate_ok": discards["verification_discard_rate"] <= ceiling,
        "halted_on_budget": result.halted,
    }

    summary = SilverSubsetSummary(
        n_cases=len(cases),
        n_requested=n_requested if n_requested is not None else len(cases),
        excluded=dict(excluded or {}),
        per_teacher=per_teacher,
        discard_rate=discards["discard_rate"],
        verification_discard_rate=discards["verification_discard_rate"],
        discard_reasons=discards["by_reason"],
        gate=gate,
        model_served={k: dict(sorted(v.items())) for k, v in served.items()},
        n_kept=len(kept),
        halted=result.halted,
        out_dir=str(out_dir),
        extra={
            "cost_usd": round(cost_tracker.total_usd, 6),
            "repair_attempts_on_accepted": result.attempt_histogram(),
            "n_quality_dropped": quality.n_input - quality.n_kept,
        },
    )

    prompts = sorted(
        {
            (
                str(r["generator"].get("prompt_name", "")),
                str(r["generator"].get("prompt_hash", "")),
            )
            for r in result.records
        }
    )
    RunContext.capture(
        experiment_name="silver_subset",
        cfg=cfg,
        seeds={"global": seed},
        repo_root=repo_root,
        phase="5-external",
        teachers={k: t.spec.to_dict() for k, t in teachers.items()},
        models={
            k: {"requested": t.spec.model, "served": dict(served[k])} for k, t in teachers.items()
        },
        prompts=[{"name": n, "hash": h} for n, h in prompts],
        slice_ids_hash=hash_id_list([c.case_id for c in cases]),
        n_cases=len(cases),
    ).save(out_dir)
    write_json(out_dir / SUMMARY_FILE, summary.to_dict(), canonical=True)
    return summary
