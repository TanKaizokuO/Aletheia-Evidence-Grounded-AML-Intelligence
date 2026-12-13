#!/usr/bin/env python
"""Score generator outputs on a fixed held-out slice and write the sprint results.

The slice is the first ``--limit`` (default 100) **test** records of ``bronze.jsonl``
sorted by case id. That is exactly what ``generator.generate.test_limit=100`` in
``scripts/09_train_generator.py`` and ``--limit 100`` in ``scripts/09c_local_zero_shot.py``
decode: both read the test records straight from the corpus and sort by case id before
truncating.

Scoring is the Phase 10 path, unchanged: ``scripts/10_evaluate.py``'s corpus reader and
``eval.report.evaluate`` with Method A (the deterministic extractor), no LLM and no
BERTScore. ``B1`` (the Bronze narratives themselves on the same slice) is always scored.

Each ``--system NAME=PATH`` names a ``generations.jsonl``. Its case ids are compared with the
slice; missing, extra and duplicated ids are **reported, never silently dropped**. Extra ids
are excluded from scoring (they are not on the slice) and ``--strict`` turns any mismatch
into a non-zero exit.

Writes a new ``<metrics_dir>/sprint/<UTC timestamp>/`` holding ``results.json``,
``per_case.jsonl``, ``results.md`` and ``run_context.json``. A directory is never reused.

Usage:
    uv run python scripts/15_score_slice.py
    uv run python scripts/15_score_slice.py --system S1=artifacts/runs/.../generations.jsonl \
        --system B7=.../generations.jsonl \
        --encoder-report artifacts/metrics/encoder/encoder_report.json \
        --train-log S1=.../history_S1.jsonl --profile S1=.../profile_S1.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from g2t_aml.app.pipeline import AppPaths, resolve_paths
from g2t_aml.corpus.record import BronzeNarrative
from g2t_aml.eval.report import evaluate
from g2t_aml.eval.types import EvaluationInputError, SystemOutput, load_system_outputs
from g2t_aml.facts.schema import CASE_FACTS_SCHEMA_VERSION
from g2t_aml.facts.taxonomy import HallucinationClass
from g2t_aml.facts.vocab import load_vocabulary
from g2t_aml.utils.io import atomic_path, read_json, read_jsonl, write_json, write_jsonl
from g2t_aml.utils.logging import configure_logging, get_logger
from g2t_aml.utils.run_context import RunContext

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE = "B1"
CLASS_IDS = tuple(h.ident for h in HallucinationClass)

_STEP_LINE = re.compile(
    r"step\s+(?P<step>\d+)\s+loss\s+(?P<loss>[-+0-9.eE]+|nan|inf)"
    r"(?:\s+gate\s+(?P<gate>[-+0-9.eE]+|n/a))?"
    r"(?:\s+grad\(fusion\)\s+(?P<grad>[-+0-9.eE]+))?"
)


def _load_script(filename: str) -> Any:
    """Import a sibling script as a module so its helpers are reused, not copied.

    Args:
        filename: File name under ``scripts/``.

    Returns:
        The loaded module.

    Raises:
        ImportError: If the file cannot be loaded.
    """
    spec = importlib.util.spec_from_file_location(
        filename.removesuffix(".py").replace("-", "_") + "_sprint",
        REPO_ROOT / "scripts" / filename,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _named(values: list[str], flag: str) -> dict[str, Path]:
    """Parse repeated ``NAME=PATH`` arguments.

    Args:
        values: The raw arguments.
        flag: The flag name, for the error message.

    Returns:
        Name to path, in the order given.

    Raises:
        ValueError: If an argument is not ``NAME=PATH`` or a name repeats.
    """
    out: dict[str, Path] = {}
    for raw in values:
        name, sep, path = raw.partition("=")
        if not sep or not name.strip() or not path.strip():
            raise ValueError(f"{flag} expects NAME=PATH, got {raw!r}")
        if name.strip() in out:
            raise ValueError(f"{flag} names {name.strip()!r} twice")
        out[name.strip()] = Path(path.strip())
    return out


def select_slice(corpus: Path, limit: int) -> tuple[list[str], dict[str, int]]:
    """Pick the held-out slice and count the corpus per split.

    Args:
        corpus: ``bronze.jsonl``.
        limit: Slice size; 0 means every test record.

    Returns:
        ``(case ids, records per split)``. The ids are the first ``limit`` test case ids
        sorted ascending, which is what the generator scripts decode.
    """
    per_split: Counter[str] = Counter()
    test_ids: list[str] = []
    for row in read_jsonl(corpus):
        if not isinstance(row, dict):
            continue
        split = str(row.get("split"))
        per_split[split] += 1
        if split == "test":
            test_ids.append(str(row["case_id"]))
    test_ids.sort()
    return (test_ids[:limit] if limit else test_ids), dict(sorted(per_split.items()))


def check_slice(outputs: list[SystemOutput], slice_ids: list[str]) -> dict[str, Any]:
    """Compare one system's case ids with the slice.

    Args:
        outputs: The system's loaded outputs.
        slice_ids: The slice.

    Returns:
        Counts and the offending ids: ``missing`` (on the slice, not produced), ``extra``
        (produced, not on the slice) and ``duplicated`` (same case and seed twice).
    """
    wanted = set(slice_ids)
    keys = Counter((o.seed, o.case_id) for o in outputs)
    produced = {o.case_id for o in outputs}
    missing = sorted(wanted - produced)
    extra = sorted(produced - wanted)
    duplicated = sorted({case for (_, case), n in keys.items() if n > 1})
    return {
        "n_rows": len(outputs),
        "n_on_slice": len([o for o in outputs if o.case_id in wanted]),
        "n_missing": len(missing),
        "n_extra": len(extra),
        "n_duplicated": len(duplicated),
        "missing": missing,
        "extra": extra,
        "duplicated": duplicated,
        "exact": not (missing or extra or duplicated),
    }


def count_manifests(splits_dir: Path, interim_name: str) -> dict[str, Any]:
    """Count the ids in the committed split manifests.

    Args:
        splits_dir: ``cfg.paths.splits_dir``.
        interim_name: ``cfg.data.interim_name``; its first underscore-free prefix names the
            manifest directory when the full name has none.

    Returns:
        ``{"dir", "counts": {split: n}}``; counts are empty when no manifest exists.
    """
    for candidate in (splits_dir / interim_name, splits_dir / interim_name.split("_")[0]):
        if candidate.is_dir():
            counts = {
                p.stem: sum(1 for line in p.read_text().splitlines() if line.strip())
                for p in sorted(candidate.glob("*.txt"))
            }
            return {"dir": str(candidate), "counts": counts}
    return {"dir": None, "counts": {}}


def bronze_build_info(corpus_dir: Path) -> dict[str, Any]:
    """Read whatever build report ``scripts/04_build_bronze.py`` left beside the corpus.

    ``04_build_bronze.py`` only *logs* its exclusion counters (``no_fact_record``,
    ``below_min_nodes``, ``render_error``); it writes ``bronze_validation.json`` and
    ``bronze_diversity.json``. Those are embedded when small, and large keys are named in
    ``omitted_keys`` rather than dropped silently.

    Args:
        corpus_dir: The corpus directory.

    Returns:
        File name to its (trimmed) content, or None when absent.
    """
    out: dict[str, Any] = {}
    for name in ("bronze_validation.json", "bronze_diversity.json"):
        path = corpus_dir / name
        if not path.is_file():
            out[name] = None
            continue
        raw = read_json(path)
        if not isinstance(raw, dict):
            out[name] = raw
            continue
        kept = {
            k: v
            for k, v in raw.items()
            if len(json.dumps(v, default=str)) <= _MAX_INLINE_JSON_CHARS
        }
        out[name] = {**kept, "omitted_keys": sorted(set(raw) - set(kept))}
    return out


_MAX_INLINE_JSON_CHARS = 2000


def parse_train_log(path: Path) -> dict[str, Any]:
    """Parse per-step loss and validation/probe metrics from a training log.

    Two formats are read. A text log: the trainer's ``step N  loss X  gate G  grad(fusion)
    Z`` lines (``train.py``), optionally behind a timestamp or rich prefix. A history
    ``.jsonl`` (``history_<ARM>.jsonl``): one diagnostic row per logged step, which also
    carries the periodic probe/validation metrics (``probe_*``, ``val*``) that the text log
    does not print.

    Args:
        path: The log or history file.

    Returns:
        ``{"format", "n_points", "steps": [{"step", "loss", ...}], "summary"}``.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no training log at {path}")
    steps: list[dict[str, Any]] = []
    if path.suffix == ".jsonl":
        fmt = "history_jsonl"
        for row in read_jsonl(path):
            if not isinstance(row, dict) or "step" not in row:
                continue
            point: dict[str, Any] = {"step": int(row["step"])}
            for key, value in row.items():
                numeric = isinstance(value, int | float) and not isinstance(value, bool)
                if numeric and (key == "loss" or key.startswith(("probe_", "val", "gate"))):
                    point[key] = float(value)
            steps.append(point)
    else:
        fmt = "text_log"
        for line in path.read_text(errors="replace").splitlines():
            match = _STEP_LINE.search(line)
            if match is None:
                continue
            point = {"step": int(match["step"]), "loss": float(match["loss"])}
            if match["gate"] and match["gate"] != "n/a":
                point["gate_mean"] = float(match["gate"])
            if match["grad"]:
                point["grad_norm_fusion"] = float(match["grad"])
            steps.append(point)

    summary: dict[str, Any] = {}
    losses = [p["loss"] for p in steps if "loss" in p]
    if losses:
        tail = losses[-10:]
        summary.update(
            first_loss=losses[0],
            last_loss=losses[-1],
            min_loss=min(losses),
            mean_last_10=sum(tail) / len(tail),
            last_step=steps[-1]["step"],
        )
    metric_keys = sorted({k for p in steps for k in p} - {"step", "loss"})
    summary["last_values"] = {k: next(p[k] for p in reversed(steps) if k in p) for k in metric_keys}
    return {"format": fmt, "n_points": len(steps), "steps": steps, "summary": summary}


def parse_profile(path: Path) -> dict[str, Any]:
    """Reduce a ``profile_<ARM>.json`` to decode latency per case and peak VRAM.

    Args:
        path: The profile written by ``scripts/09_train_generator.py``.

    Returns:
        Device name, per-phase seconds/examples/latency, and peak allocated/reserved GB.
        ``decode_seconds_per_case`` is the mean over the ``generate`` phase (None when that
        phase was not recorded); the peak is the max over all phases.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no profile at {path}")
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is not a JSON object")
    phases = [p for p in raw.get("phases", []) if isinstance(p, dict)]
    rows = []
    for p in phases:
        n = p.get("n_examples") or 0
        rows.append(
            {
                "phase": p.get("phase"),
                "seconds": p.get("seconds"),
                "n_examples": n,
                "seconds_per_example": (p["seconds"] / n) if n and p.get("seconds") else None,
                "peak_allocated_gb": p.get("peak_allocated_gb"),
                "peak_reserved_gb": p.get("peak_reserved_gb"),
                "oom": p.get("oom", False),
            }
        )
    decode = [r for r in rows if r["phase"] == "generate"]
    peaks = [r["peak_reserved_gb"] for r in rows if r["peak_reserved_gb"] is not None]
    peaks_alloc = [r["peak_allocated_gb"] for r in rows if r["peak_allocated_gb"] is not None]
    device = raw.get("device") if isinstance(raw.get("device"), dict) else {}
    return {
        "arm": raw.get("arm"),
        "device": device.get("name"),
        "phases": rows,
        "decode_seconds_per_case": decode[0]["seconds_per_example"] if decode else None,
        "peak_reserved_gb": max(peaks) if peaks else None,
        "peak_allocated_gb": max(peaks_alloc) if peaks_alloc else None,
        "deviations": raw.get("deviations", []),
    }


def encoder_summary(path: Path) -> dict[str, Any]:
    """Pull GATv2-versus-MLP test AUC-PR out of a Phase 7 ``encoder_report.json``.

    Args:
        path: The report.

    Returns:
        Per-arm test AUC-PR aggregate, the GATv2/MLP pair and their difference of means,
        and the report's own ``comparison`` block verbatim (it carries the paired
        bootstrap interval that decided the gate).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no encoder report at {path}")
    raw = read_json(path)
    arms = raw.get("arms", {}) if isinstance(raw, dict) else {}
    test = {name: a.get("test") for name, a in arms.items() if isinstance(a, dict)}

    def _find(*needles: str) -> str | None:
        return next((n for n in test if any(s in n.lower() for s in needles)), None)

    gat, mlp = _find("gatv2", "gat"), _find("mlp")
    delta = None
    if gat and mlp and isinstance(test[gat], dict) and isinstance(test[mlp], dict):
        delta = test[gat]["mean"] - test[mlp]["mean"]
    return {
        "test_auc_pr": test,
        "gatv2_arm": gat,
        "mlp_arm": mlp,
        "gatv2_minus_mlp_auc_pr": delta,
        "comparison": raw.get("comparison") if isinstance(raw, dict) else None,
    }


def _fmt(value: float | None, places: int = 3) -> str:
    """Format an optional float.

    Args:
        value: The number, or None.
        places: Decimal places.

    Returns:
        The formatted number, or ``n/a``.
    """
    return "n/a" if value is None else f"{value:.{places}f}"


def _ci(report_dict: dict[str, Any], metric: str) -> str:
    """Format a bootstrap interval from a system report dict.

    Args:
        report_dict: ``SystemReport.to_dict()``.
        metric: Interval key.

    Returns:
        ``point [lo, hi]`` or ``n/a``.
    """
    interval = report_dict.get("intervals", {}).get(metric)
    if not interval:
        return "n/a"
    return f"{interval['point']:.3f} [{interval['lo']:.3f}, {interval['hi']:.3f}]"


def render_markdown(results: dict[str, Any]) -> str:
    """Render ``results.json`` as the sprint's human summary, faithfulness first.

    Args:
        results: The results mapping built by :func:`main`.

    Returns:
        Markdown text.
    """
    systems: dict[str, Any] = results["systems"]
    sl = results["slice"]
    lines = [
        "# Slice results",
        "",
        f"Slice: first {sl['n']} test cases by case id (`{sl['first_case_id']}` .. "
        f"`{sl['last_case_id']}`), run `{results['run_id']}`. Method A only: no LLM, "
        "no BERTScore. Intervals are 95% bootstrap over cases.",
        "",
        "## Faithfulness (Layer 2)",
        "",
        "| System | n | ZHR [95% CI] | Precision | Coverage (recall) | F1 | Critical | "
        "Supported | Contradicted | Unverifiable |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in systems.items():
        f, rep = s["faithfulness"], s["report"]
        lines.append(
            f"| {name} | {f['n_cases']} | {_ci(rep, 'zero_hallucination')} | "
            f"{_ci(rep, 'fact_precision')} | {_ci(rep, 'fact_coverage')} | "
            f"{_ci(rep, 'fact_f1')} | {_fmt(f['critical_error_rate'])} | "
            f"{s['claims']['supported']} | {s['claims']['contradicted']} | "
            f"{s['claims']['unverifiable']} |"
        )
    lines += ["", "## Hallucination taxonomy (fraction of narratives with >= 1 finding)", ""]
    lines += ["| System | " + " | ".join(CLASS_IDS) + " |", "|---|" + "---|" * len(CLASS_IDS)]
    for name, s in systems.items():
        rates = s["report"]["taxonomy"]["rate_by_class"]
        lines.append(f"| {name} | " + " | ".join(_fmt(rates.get(c)) for c in CLASS_IDS) + " |")
    lines.append("")
    lines.append("H9 is exculpatory omission.")

    lines += ["", "## Slice integrity", ""]
    lines += [
        "| System | rows | on slice | missing | extra | duplicated |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in systems.items():
        c = s["slice_check"]
        lines.append(
            f"| {name} | {c['n_rows']} | {c['n_on_slice']} | {c['n_missing']} | "
            f"{c['n_extra']} | {c['n_duplicated']} |"
        )

    ds = results["dataset"]
    lines += [
        "",
        "## Dataset sizes",
        "",
        "| Split | manifest ids | Bronze records |",
        "|---|---|---|",
    ]
    for split in sorted(set(ds["manifest"]["counts"]) | set(ds["bronze_per_split"])):
        lines.append(
            f"| {split} | {ds['manifest']['counts'].get(split, 'n/a')} | "
            f"{ds['bronze_per_split'].get(split, 'n/a')} |"
        )
    if ds["unrendered_vs_manifest"]:
        gap = ", ".join(f"{k}: {v}" for k, v in ds["unrendered_vs_manifest"].items())
        lines += ["", f"Manifest ids with no Bronze record (derived): {gap}."]
    lines += [
        "",
        "`04_build_bronze.py` logs its exclusion counters but writes no file for them; "
        "see `results.json` -> `dataset.bronze_build`.",
    ]

    if results.get("encoder"):
        lines += _encoder_section(results["encoder"])
    if results.get("profiles"):
        lines += _profiles_section(results["profiles"])
    if results.get("train_logs"):
        lines += _training_section(results["train_logs"])
    return "\n".join(lines) + "\n"


def _encoder_section(e: dict[str, Any]) -> list[str]:
    """Render the encoder AUC-PR section of the markdown summary.

    Args:
        e: The ``encoder`` block of the results mapping.

    Returns:
        Markdown lines.
    """
    lines = [
        "",
        "## Encoder (Phase 7), test AUC-PR",
        "",
        "| Arm | mean | std | seeds |",
        "|---|---|---|---|",
    ]
    for arm, agg in e["test_auc_pr"].items():
        if isinstance(agg, dict):
            lines.append(
                f"| {arm} | {_fmt(agg.get('mean'), 4)} | {_fmt(agg.get('std'), 4)} | "
                f"{agg.get('n_seeds')} |"
            )
    lines.append("")
    lines.append(
        f"GATv2 - MLP control ({e['gatv2_arm']} vs {e['mlp_arm']}): "
        f"{_fmt(e['gatv2_minus_mlp_auc_pr'], 4)}."
    )
    return lines


def _profiles_section(profiles: dict[str, Any]) -> list[str]:
    """Render the decode-cost section of the markdown summary.

    Args:
        profiles: The ``profiles`` block of the results mapping.

    Returns:
        Markdown lines.
    """
    lines = [
        "",
        "## Decode cost",
        "",
        "| Arm | device | decode s/case | peak reserved GB | peak allocated GB |",
        "|---|---|---|---|---|",
    ]
    for name, p in profiles.items():
        lines.append(
            f"| {name} | {p['device']} | {_fmt(p['decode_seconds_per_case'], 2)} | "
            f"{_fmt(p['peak_reserved_gb'], 2)} | {_fmt(p['peak_allocated_gb'], 2)} |"
        )
    return lines


def _training_section(train_logs: dict[str, Any]) -> list[str]:
    """Render the training section of the markdown summary.

    Args:
        train_logs: The ``train_logs`` block of the results mapping.

    Returns:
        Markdown lines.
    """
    lines = [
        "",
        "## Training",
        "",
        "| Arm | points | first loss | last loss | min loss | mean last 10 | last step |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, t in train_logs.items():
        s = t["summary"]
        lines.append(
            f"| {name} | {t['n_points']} | {_fmt(s.get('first_loss'), 4)} | "
            f"{_fmt(s.get('last_loss'), 4)} | {_fmt(s.get('min_loss'), 4)} | "
            f"{_fmt(s.get('mean_last_10'), 4)} | {s.get('last_step', 'n/a')} |"
        )
        for key, value in s.get("last_values", {}).items():
            lines.append(f"| {name} `{key}` (last) | | | | | | {_fmt(value, 4)} |")
    return lines


def _per_case_rows(report: Any, per_case_row: Any) -> list[dict[str, Any]]:
    """Build one row per scored narrative, with its hallucination classes.

    Args:
        report: The :class:`EvaluationReport`.
        per_case_row: ``scripts/11c_score_matrix.py``'s ``per_case_row``.

    Returns:
        Per-case metrics plus ``hallucination_classes`` and a boolean flag per class.
    """
    rows: list[dict[str, Any]] = []
    for (system, _stream), block in sorted(report.systems.items()):
        found: dict[tuple[int | None, str], set[str]] = {}
        for err in block.taxonomy.errors:
            found.setdefault((None, err.case_id), set()).add(err.hallucination_class)
        for case in block.faithfulness.per_case:
            classes = found.get((None, case.case_id), set())
            row = per_case_row(case)
            row["system"] = system
            row["hallucination_classes"] = sorted(classes)
            row.update({f"has_{c}": c in classes for c in CLASS_IDS})
            rows.append(row)
    return rows


def _parse_named_args(
    args: argparse.Namespace, log: Any
) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path]] | None:
    """Parse the ``NAME=PATH`` options and reject a system named like the baseline.

    Args:
        args: The parsed command line.
        log: Logger used to report the problem.

    Returns:
        ``(systems, train_logs, profiles)``, or None after logging an error.
    """
    try:
        systems = _named(args.system, "--system")
        train_logs = _named(args.train_log, "--train-log")
        profiles = _named(args.profile, "--profile")
    except ValueError as exc:
        log.error("%s", exc)
        return None
    if BASELINE in systems:
        log.error("%s is always the Bronze narratives; pick another name", BASELINE)
        return None
    return systems, train_logs, profiles


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 -- one linear pipeline
    """Score the slice and write the sprint results directory.

    Args:
        argv: Command-line arguments; ``sys.argv`` when omitted.

    Returns:
        0 on success; 1 when inputs are missing, a case id has no fact record, or
        ``--strict`` is given and a system's ids differ from the slice.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--system", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--limit", type=int, default=100, help="slice size; 0 for all test")
    parser.add_argument("--encoder-report", type=Path, default=None)
    parser.add_argument("--train-log", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--profile", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--override", action="append", default=[], help="Hydra override")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true", help="fail on any slice mismatch")
    args = parser.parse_args(argv)

    configure_logging()
    log = get_logger("score_slice")

    named = _parse_named_args(args, log)
    if named is None:
        return 1
    systems, train_logs, profiles = named

    paths: AppPaths = resolve_paths(REPO_ROOT, args.override)
    corpus_dir = paths.processed_dir / paths.interim_name / "corpus"
    bronze_path = corpus_dir / "bronze.jsonl"
    if not bronze_path.is_file():
        log.error("no Bronze corpus at %s; run `make bronze` first", bronze_path)
        return 1

    slice_ids, bronze_per_split = select_slice(bronze_path, args.limit)
    if not slice_ids:
        log.error("no test records in %s", bronze_path)
        return 1
    wanted = set(slice_ids)
    log.info("slice: %d test cases (%s .. %s)", len(slice_ids), slice_ids[0], slice_ids[-1])

    evaluate_script = _load_script("10_evaluate.py")
    per_case_row = _load_script("11c_score_matrix.py").per_case_row
    _texts, bronze_index, facts = evaluate_script._load_corpus(bronze_path)

    outputs: list[SystemOutput] = [
        SystemOutput(
            system=BASELINE,
            case_id=case_id,
            narrative=_texts[case_id],
            split=None,
            stream="balanced",
            slots=bronze_index[case_id].slots,
        )
        for case_id in slice_ids
    ]
    checks: dict[str, dict[str, Any]] = {BASELINE: check_slice(outputs, slice_ids)}
    sources: dict[str, str] = {BASELINE: str(bronze_path)}
    scored: list[SystemOutput] = list(outputs)
    for name, path in systems.items():
        try:
            loaded = load_system_outputs(path, system=name)
        except EvaluationInputError as exc:
            log.error("system %r: %s", name, exc)
            return 1
        checks[name] = check_slice(loaded, slice_ids)
        sources[name] = str(path)
        scored.extend(o for o in loaded if o.case_id in wanted)
        c = checks[name]
        log.info(
            "%s: %d rows, %d missing, %d extra, %d duplicated",
            name,
            c["n_rows"],
            c["n_missing"],
            c["n_extra"],
            c["n_duplicated"],
        )
        if not c["exact"]:
            log.warning("%s does not match the slice exactly; see results.json slice_check", name)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out_dir = paths.metrics_dir / "sprint" / stamp
    if out_dir.exists():
        log.error("%s already exists; refusing to overwrite", out_dir)
        return 1

    bronze_index_slice: dict[str, BronzeNarrative] = {c: bronze_index[c] for c in slice_ids}
    report = evaluate(
        scored,
        {},
        facts,
        bronze=bronze_index_slice,
        run_id=stamp,
        vocabulary=load_vocabulary(),
        bertscore_model=None,
        metadata={
            "dataset": paths.interim_name,
            "schema_version": CASE_FACTS_SCHEMA_VERSION,
            "slice_size": len(slice_ids),
        },
        n_resamples=args.resamples,
        seed=args.seed,
    )
    report_dict = report.to_dict()

    per_system: dict[str, Any] = {}
    for (system, stream), block in sorted(report.systems.items()):
        cases = block.faithfulness.per_case
        per_system[system] = {
            "stream": stream,
            "source": sources[system],
            "slice_check": checks[system],
            "faithfulness": block.faithfulness.to_dict(),
            "claims": {
                "total": sum(c.n_claims for c in cases),
                "supported": sum(c.n_supported for c in cases),
                "contradicted": sum(c.n_contradicted for c in cases),
                "unverifiable": sum(c.n_unverifiable for c in cases),
            },
            "report": report_dict["systems"][f"{system}/{stream}"],
        }
    # B1 first, then the rest in the order given on the command line.
    order = [BASELINE, *systems]
    per_system = {k: per_system[k] for k in order if k in per_system}

    manifest = count_manifests(
        paths.splits_dir or REPO_ROOT / "schemas" / "splits", paths.interim_name
    )
    gap = {
        split: n - bronze_per_split.get(split, 0)
        for split, n in manifest["counts"].items()
        if split in bronze_per_split and n != bronze_per_split.get(split, 0)
    }
    results: dict[str, Any] = {
        "run_id": stamp,
        "headline_metric": report_dict["headline_metric"],
        "extractor": "method_a_deterministic",
        "slice": {
            "n": len(slice_ids),
            "limit": args.limit,
            "first_case_id": slice_ids[0],
            "last_case_id": slice_ids[-1],
            "case_ids": slice_ids,
            "rule": "first N test records of bronze.jsonl sorted by case_id",
        },
        "systems": per_system,
        "comparisons": report_dict["comparisons"],
        "dataset": {
            "interim_name": paths.interim_name,
            "manifest": manifest,
            "bronze_per_split": bronze_per_split,
            "unrendered_vs_manifest": gap,
            "bronze_build": bronze_build_info(corpus_dir),
        },
        "encoder": encoder_summary(args.encoder_report) if args.encoder_report else None,
        "train_logs": {n: parse_train_log(p) for n, p in train_logs.items()},
        "profiles": {n: parse_profile(p) for n, p in profiles.items()},
    }

    write_json(out_dir / "results.json", results)
    write_jsonl(out_dir / "per_case.jsonl", _per_case_rows(report, per_case_row))
    with atomic_path(out_dir / "results.md") as tmp:
        tmp.write_text(render_markdown(results), encoding="utf-8")
    RunContext.capture(
        experiment_name="sprint_slice",
        cfg={
            "slice": results["slice"]["rule"],
            "limit": args.limit,
            "systems": sources,
            "overrides": args.override,
            "paths": {k: str(v) for k, v in vars(paths).items()},
        },
        seeds={"bootstrap": args.seed},
        repo_root=REPO_ROOT,
        phase="sprint",
    ).save(out_dir)

    for name, s in per_system.items():
        f = s["faithfulness"]
        log.info(
            "%s: n=%d ZHR %.4f coverage %.4f precision %.4f",
            name,
            f["n_cases"],
            f["zero_hallucination_rate"],
            f["fact_coverage"],
            f["fact_precision"],
        )
    log.info("wrote %s", out_dir)
    return int(args.strict and not all(c["exact"] for c in checks.values()))


if __name__ == "__main__":
    sys.exit(main())
