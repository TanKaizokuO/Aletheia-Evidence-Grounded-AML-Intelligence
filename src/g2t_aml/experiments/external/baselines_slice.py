"""Run B3, B4 or B5 on the held-out test slice through any ``Teacher``.

The calls into :mod:`g2t_aml.experiments.baselines` match
:func:`g2t_aml.experiments.executors.run_api_baseline` argument for argument (k=5 exemplars
from the first 200 sorted TRAIN cases, three repair rounds, the verbose serialisation), so
a slice produced here is the matrix's arm run on a subset, not a variant of it.

The slice is the first ``limit`` TEST case ids sorted ascending: identical to
``scripts/15_score_slice.py::select_slice``, reimplemented because ``src`` cannot import
from ``scripts``.
"""

from __future__ import annotations

import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from g2t_aml.corpus.silver.api_client import (
    BudgetExceeded,
    Teacher,
    TeacherError,
    TeacherResponse,
    TeacherSpec,
)
from g2t_aml.corpus.silver.prompts import RenderedPrompt
from g2t_aml.experiments.baselines import (
    DEFAULT_K_SHOT,
    MAX_REPAIR_ROUNDS,
    BaselineError,
    BaselineOutput,
    Exemplar,
    assert_prompts_loadable,
    generate_agentic,
    generate_few_shot,
    generate_zero_shot,
)
from g2t_aml.experiments.executors import load_bronze_corpus
from g2t_aml.facts.serialiser import serialise_facts
from g2t_aml.facts.vocab import load_vocabulary
from g2t_aml.utils.hashing import hash_config
from g2t_aml.utils.io import write_json, write_jsonl
from g2t_aml.utils.run_context import RunContext

__all__ = ["BaselineSliceSummary", "run_baseline_slice"]

SystemName = Literal["B3", "B4", "B5"]
POOL_SIZE = 200


@dataclass(frozen=True)
class BaselineSliceSummary:
    """Totals for one slice run.

    Attributes:
        system: ``B3``, ``B4`` or ``B5``.
        system_label: The label written on every row.
        n_cases: Cases on the slice.
        n_ok: Cases that produced a narrative.
        n_failed: Cases recorded in ``errors.jsonl``.
        total_calls: Model calls. For B5 the sum of ``AgenticTrace.n_calls``.
        total_latency_s: Summed wall-clock latency of the calls actually made (zero for
            cache hits).
        model_served_counts: Calls per ``model_served`` string.
        slice_ids_hash: Hash of the ordered slice ids.
        out_dir: Where the outputs went.
    """

    system: str
    system_label: str
    n_cases: int
    n_ok: int
    n_failed: int
    total_calls: int
    total_latency_s: float
    model_served_counts: dict[str, int]
    slice_ids_hash: str
    out_dir: str

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        return {
            "system": self.system,
            "system_label": self.system_label,
            "n_cases": self.n_cases,
            "n_ok": self.n_ok,
            "n_failed": self.n_failed,
            "total_calls": self.total_calls,
            "total_latency_s": round(self.total_latency_s, 6),
            "model_served_counts": dict(sorted(self.model_served_counts.items())),
            "slice_ids_hash": self.slice_ids_hash,
            "out_dir": self.out_dir,
        }


@dataclass
class _Recorder:
    """A thread-safe ``Teacher`` proxy that tallies what the wrapped teacher served."""

    inner: Teacher
    calls: int = 0
    latency_s: float = 0.0
    served: Counter[str] = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def spec(self) -> TeacherSpec:
        """The wrapped teacher's spec."""
        return self.inner.spec

    def complete(
        self, prompt: RenderedPrompt, *, case_id: str, kind: str, attempt: int = 0
    ) -> TeacherResponse:
        """Delegate to the wrapped teacher and tally the response.

        Args:
            prompt: The rendered prompt.
            case_id: The case.
            kind: The call kind.
            attempt: Repair round index.

        Returns:
            The wrapped teacher's response, unchanged.

        Raises:
            TeacherError: Whatever the wrapped teacher raises.
            BudgetExceeded: When the wrapped teacher's cap is reached.
        """
        response = self.inner.complete(prompt, case_id=case_id, kind=kind, attempt=attempt)
        with self._lock:
            self.calls += 1
            self.latency_s += response.latency_s
            self.served[response.model_served] += 1
        return response


def _slice_ids(splits: dict[str, str], limit: int) -> list[str]:
    """Return the first ``limit`` test ids, sorted (0 means every test id).

    Args:
        splits: Case id to split.
        limit: Slice size.

    Returns:
        The ids, with the semantics of ``select_slice`` in ``scripts/15_score_slice.py``.
    """
    ids = sorted(c for c, s in splits.items() if s == "test")
    return ids[:limit] if limit else ids


def run_baseline_slice(
    system: SystemName,
    teacher: Teacher,
    *,
    corpus_path: Path,
    out_dir: Path,
    limit: int = 100,
    system_label: str,
    max_workers: int = 1,
) -> BaselineSliceSummary:
    """Run one baseline over the test slice and write its outputs.

    Writes ``generations.jsonl`` (readable by ``load_system_outputs``), ``errors.jsonl``,
    ``run_context.json`` and ``summary.json`` into ``out_dir``.

    Args:
        system: ``B3`` zero-shot, ``B4`` few-shot or ``B5`` agentic.
        teacher: The model client.
        corpus_path: ``bronze.jsonl``.
        out_dir: A new directory; refused if it already holds a ``generations.jsonl``.
        limit: Slice size.
        system_label: The label recorded on every row's ``system_label``.
        max_workers: Threads. The teacher must be thread-safe.

    Returns:
        The summary, also written as ``summary.json``.

    Raises:
        FileExistsError: If ``out_dir`` already holds results (invariant 6).
        ExecutorError: If the corpus is missing.
        BudgetExceeded: If the teacher's budget cap is reached; nothing is written.
    """
    out_dir = Path(out_dir)
    if (out_dir / "generations.jsonl").exists():
        raise FileExistsError(f"{out_dir} already holds results; use a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_hashes = assert_prompts_loadable()
    narratives, facts, splits = load_bronze_corpus(corpus_path)
    case_ids = _slice_ids(splits, limit)
    vocabulary = load_vocabulary()

    pool: tuple[Exemplar, ...] = ()
    if system in ("B4", "B5"):
        # TRAIN ONLY, first 200 sorted: the pool the matrix executor builds.
        pool = tuple(
            Exemplar(
                case_id=c,
                split="train",
                typology=facts[c].typology.label,
                serialised_facts=serialise_facts(facts[c], style="verbose"),
                narrative=narratives[c],
            )
            for c, s in sorted(splits.items())
            if s == "train"
        )[:POOL_SIZE]

    recorder = _Recorder(teacher)

    def one(case_id: str) -> BaselineOutput:
        record = facts[case_id]
        if system == "B5":
            return generate_agentic(
                record,
                recorder,
                pool=pool,
                system=system,
                k=DEFAULT_K_SHOT,
                max_rounds=MAX_REPAIR_ROUNDS,
                vocabulary=vocabulary,
            )
        if system == "B4":
            return generate_few_shot(
                record, recorder, pool, system=system, k=DEFAULT_K_SHOT, vocabulary=vocabulary
            )
        return generate_zero_shot(record, recorder, system=system, vocabulary=vocabulary)

    def guarded(case_id: str) -> tuple[str, BaselineOutput | None, str | None]:
        try:
            return case_id, one(case_id), None
        except BudgetExceeded:
            raise
        except (BaselineError, TeacherError) as exc:
            return case_id, None, repr(exc)

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
            results = list(pool_exec.map(guarded, case_ids))
    else:
        results = [guarded(c) for c in case_ids]
    results.sort(key=lambda r: r[0])

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    total_calls = 0
    for case_id, output, error in results:
        if output is None:
            errors.append({"case_id": case_id, "system": system, "error": error})
            continue
        row = output.to_dict()
        row["system_label"] = system_label
        row["seed"] = 0
        row["split"] = "test"
        rows.append(row)
        total_calls += output.trace.n_calls if output.trace is not None else 1

    write_jsonl(out_dir / "generations.jsonl", rows)
    write_jsonl(out_dir / "errors.jsonl", errors)

    ids_hash = hash_config({"case_ids": case_ids})
    summary = BaselineSliceSummary(
        system=system,
        system_label=system_label,
        n_cases=len(case_ids),
        n_ok=len(rows),
        n_failed=len(errors),
        total_calls=total_calls,
        total_latency_s=recorder.latency_s,
        model_served_counts=dict(recorder.served),
        slice_ids_hash=ids_hash,
        out_dir=str(out_dir),
    )
    RunContext.capture(
        experiment_name=f"external_baseline_{system}",
        cfg={"system": system, "limit": limit, "k": DEFAULT_K_SHOT},
        seeds={},
        model=teacher.spec.model,
        provider=teacher.spec.provider,
        prompt_hashes=prompt_hashes,
        slice_ids_hash=ids_hash,
        system_label=system_label,
    ).save(out_dir)
    write_json(out_dir / "summary.json", summary.to_dict())
    return summary
