#!/usr/bin/env python
"""Add the supplementary negation-sweep ZHR column to a scored slice (RESULTS §4.12.1).

Reads a directory written by ``scripts/15_score_slice.py`` (``results.json`` names each
system's generation file and the slice; ``per_case.jsonl`` holds Method A's per-narrative
verdict), applies ``g2t_aml.experiments.negation_sweep`` to every narrative and writes a new
``<metrics_dir>/negation_sweep/<UTC timestamp>/`` holding ``results.json``,
``per_case.jsonl``, ``results.md`` and ``run_context.json``. The scored directory is only
read. Method A's numbers are never changed: the sweep is a second, labelled column.

Usage:
    uv run python scripts/15b_negation_sweep.py --score-dir artifacts/metrics/sprint/<stamp>

Exits 1 when the inputs are missing or inconsistent, and 2 when B1 (Bronze) trips a rule:
Bronze never makes either negated statement, so a B1 hit means a rule is wrong.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from g2t_aml.app.pipeline import resolve_paths
from g2t_aml.eval.types import EvaluationInputError, load_system_outputs
from g2t_aml.experiments.negation_sweep import CaseSweep, find_negation_hits, summarise
from g2t_aml.utils.io import atomic_path, read_json, read_jsonl, write_json, write_jsonl
from g2t_aml.utils.logging import configure_logging, get_logger
from g2t_aml.utils.run_context import RunContext

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE = "B1"


def load_facts(corpus: Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    """Read the fact records of the slice from the Bronze corpus.

    Args:
        corpus: Path to ``bronze.jsonl``.
        wanted: Case ids to keep.

    Returns:
        Fact record per case id.
    """
    out: dict[str, dict[str, Any]] = {}
    with corpus.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record["case_id"] in wanted:
                out[record["case_id"]] = record["facts"]
    return out


def render_markdown(stamp: str, score_dir: Path, summary: dict[str, dict[str, Any]]) -> str:
    """Render the sweep's human summary.

    Args:
        stamp: This run's id.
        score_dir: The scored directory the sweep read.
        summary: Per-system output of ``summarise``.

    Returns:
        Markdown text.
    """
    lines = [
        f"# Negation sweep {stamp}",
        "",
        f"Supplementary to Method A, over `{score_dir}`. Not the instrument (RESULTS §4.12.1).",
        "",
        "| System | n | ZHR Method A | ZHR with sweep | new fails | neg_typology | neg_flagged |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary.items():
        r = s["n_cases_by_rule"]
        lines.append(
            f"| {name} | {s['n_cases']} | {s['zhr_method_a']:.2f} | {s['zhr_with_sweep']:.2f} "
            f"| {s['n_new_fails']} | {r['neg_typology']} | {r['neg_flagged']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911 -- one linear pipeline
    """Run the sweep over one scored slice directory.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        0 on success, 1 on bad inputs, 2 when Bronze trips a rule.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--override", action="append", default=[], help="Hydra override")
    args = parser.parse_args(argv)
    configure_logging()
    log = get_logger("negation_sweep")

    results_path = args.score_dir / "results.json"
    per_case_path = args.score_dir / "per_case.jsonl"
    if not (results_path.is_file() and per_case_path.is_file()):
        log.error("%s is not a scored slice directory", args.score_dir)
        return 1
    scored = read_json(results_path)
    slice_ids: list[str] = scored["slice"]["case_ids"]
    wanted = set(slice_ids)
    verdicts = {
        (row["system"], row["case_id"]): bool(row["zero_hallucination"])
        for row in read_jsonl(per_case_path)
    }
    sources = {name: Path(s["source"]) for name, s in scored["systems"].items()}
    facts = load_facts(sources[BASELINE], wanted)
    if set(facts) != wanted:
        log.error("%d slice cases have no fact record", len(wanted - set(facts)))
        return 1

    cases: list[CaseSweep] = []
    summary: dict[str, dict[str, Any]] = {}
    for name, source in sources.items():
        try:
            outputs = load_system_outputs(source, system=name)
        except EvaluationInputError as exc:
            log.error("system %r: %s", name, exc)
            return 1
        narratives = {o.case_id: o.narrative for o in outputs if o.case_id in wanted}
        missing = [c for c in slice_ids if (name, c) not in verdicts or c not in narratives]
        if missing:
            log.error("%s: %d slice cases lack a narrative or a verdict", name, len(missing))
            return 1
        rows = [
            CaseSweep(name, c, verdicts[(name, c)], find_negation_hits(narratives[c], facts[c]))
            for c in slice_ids
        ]
        cases.extend(rows)
        summary[name] = summarise(rows)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    paths = resolve_paths(REPO_ROOT, args.override)
    out_dir = paths.metrics_dir / "negation_sweep" / stamp
    if out_dir.exists():
        log.error("%s already exists; refusing to overwrite", out_dir)
        return 1
    write_json(
        out_dir / "results.json",
        {"run_id": stamp, "score_dir": str(args.score_dir), "systems": summary},
    )
    write_jsonl(
        out_dir / "per_case.jsonl",
        [
            {
                "system": c.system,
                "case_id": c.case_id,
                "method_a_pass": c.method_a_pass,
                "sweep_pass": c.sweep_pass,
                "hits": [vars(h) for h in c.hits],
            }
            for c in cases
        ],
    )
    with atomic_path(out_dir / "results.md") as tmp:
        tmp.write_text(render_markdown(stamp, args.score_dir, summary), encoding="utf-8")
    RunContext.capture(
        experiment_name="negation_sweep",
        cfg={"score_dir": str(args.score_dir), "systems": {k: str(v) for k, v in sources.items()}},
        seeds={},
        run_id=stamp,
        repo_root=REPO_ROOT,
        phase="sprint",
    ).save(out_dir)

    for name, s in summary.items():
        log.info(
            "%s: ZHR Method A %.2f, with sweep %.2f (%d new fails)",
            name,
            s["zhr_method_a"],
            s["zhr_with_sweep"],
            s["n_new_fails"],
        )
    log.info("wrote %s", out_dir)
    if any(c.hits for c in cases if c.system == BASELINE):
        log.error("Bronze trips a negation rule; the rule is wrong, not Bronze")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
