#!/usr/bin/env python
"""Build the Streamlit app's precomputed-narrative cache from genuine model outputs.

The app's offline fallback (``PrecomputedGenerator``) reads ``<artifacts_dir>/demo/
precomputed.jsonl`` and looks a narrative up by ``(case_id, system)``. This script writes
that file from decoded ``generations.jsonl`` files and from nothing else: a narrative is
copied byte-for-byte from a generation row, never synthesised or edited, and a
``(case, system)`` pair a run did not decode is simply absent.

Which cases are cached
    The app offers ``pipeline.list_test_cases(store, splits_dir, limit=40)`` (held-out test
    cases, suspicious and licit interleaved). The decoded slice is the first 100 TEST
    records of ``bronze.jsonl`` by case id. This script keeps cases that are in the app's
    offered list AND decoded by the systems given, preferring cases every system decoded,
    in the app's order, up to ``--n``. The overlap is printed; a shortfall is reported.

Each record carries ``case_id``, ``system``, ``text`` and a ``provenance`` block (source
generations path, its SHA-256, run directory, ``generated_at`` when the row has one, and the
file's modification time) so the UI label "genuine offline output" is backed by data.

An existing cache is never overwritten (invariant 6): when ``precomputed.jsonl`` exists a
new ``precomputed-<UTC timestamp>.jsonl`` is written and the script says which file the
app reads. Nothing is repointed.

Usage:
    uv run python scripts/15_build_demo_cache.py --system S1=<run>/generations.jsonl \
        --system B7=<run>/generations.jsonl --system B6=<run>/generations.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from g2t_aml.app.pipeline import DatasetStore, list_test_cases, resolve_paths
from g2t_aml.utils.io import read_jsonl, write_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_NAME = "precomputed.jsonl"
APP_LIST_LIMIT = 40  # streamlit_app._test_cases default; keep in step with it
KNOWN_SYSTEMS = ("S1", "B7", "B6", "A1")


def _named(values: list[str]) -> dict[str, Path]:
    """Parse repeated ``NAME=PATH`` arguments.

    Args:
        values: The raw arguments.

    Returns:
        Upper-cased system name to path, in the order given.

    Raises:
        ValueError: If an argument is malformed, names an unknown system or repeats one.
    """
    out: dict[str, Path] = {}
    for raw in values:
        name, sep, path = raw.partition("=")
        name = name.strip().upper()
        if not sep or not name or not path.strip():
            raise ValueError(f"--system expects NAME=PATH, got {raw!r}")
        if name not in KNOWN_SYSTEMS:
            raise ValueError(f"unknown system {name!r}; the app serves {KNOWN_SYSTEMS}")
        if name in out:
            raise ValueError(f"--system names {name!r} twice")
        out[name] = Path(path.strip())
    return out


def _sha256(path: Path) -> str:
    """Hash a file.

    Args:
        path: The file.

    Returns:
        Hex SHA-256 of its bytes.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _text_of(row: dict[str, Any]) -> str:
    """Take the narrative out of a generation row without altering it.

    Args:
        row: A ``generations.jsonl`` row (``texts`` list, or ``text``/``narrative``).

    Returns:
        The first non-empty narrative string, or the empty string.
    """
    texts = row.get("texts")
    if isinstance(texts, list) and texts and isinstance(texts[0], str) and texts[0].strip():
        return texts[0]
    for key in ("narrative", "text"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _load_generations(path: Path) -> dict[str, dict[str, Any]]:
    """Read a generations file keyed by case id (first row wins).

    Args:
        path: ``generations.jsonl``.

    Returns:
        Case id to row, with rows lacking a narrative dropped.

    Raises:
        FileNotFoundError: If the file is absent.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no generations file at {path}")
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        if isinstance(row, dict) and _text_of(row):
            rows.setdefault(str(row.get("case_id", "")), row)
    return rows


def _offered_cases(overrides: list[str]) -> list[str] | None:
    """List the case ids the app's held-out selector offers by default.

    Args:
        overrides: Hydra overrides for path resolution.

    Returns:
        Case ids in the app's order, or None when the case store or split manifest is not
        on this machine.
    """
    paths = resolve_paths(REPO_ROOT, overrides)
    store = DatasetStore.from_paths(paths)
    if paths.splits_dir is None or not store.available():
        return None
    try:
        return [c.case_id for c in list_test_cases(store, paths.splits_dir, limit=APP_LIST_LIMIT)]
    except (FileNotFoundError, OSError):
        return None


def _destination(demo_dir: Path) -> Path:
    """Choose the output path without overwriting anything.

    Args:
        demo_dir: ``<artifacts_dir>/demo``.

    Returns:
        ``precomputed.jsonl`` when absent, else a UTC-timestamped sibling.
    """
    primary = demo_dir / CACHE_NAME
    if not primary.exists():
        return primary
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return demo_dir / f"precomputed-{stamp}.jsonl"


def _choose_cases(
    generations: dict[str, dict[str, Any]], offered: list[str] | None, n: int
) -> list[str]:
    """Pick the cases to cache: those the app offers, decoded by every system first.

    Args:
        generations: System name to its decoded rows keyed by case id.
        offered: The app's held-out case list, or None when it cannot be read here.
        n: How many cases to keep.

    Returns:
        Up to ``n`` case ids.
    """
    decoded_any = set().union(*(set(rows) for rows in generations.values()))
    decoded_all = set.intersection(*(set(rows) for rows in generations.values()))
    if offered is None:
        print(
            "WARNING: the case store or test manifest is not on this machine, so the app's "
            "offered list (pipeline.list_test_cases, limit 40) cannot be read; caching the "
            "first decoded cases by id instead. Rerun where `make cases` has been run to "
            "restrict to what the app offers."
        )
        ordered = sorted(decoded_any)
    else:
        ordered = [c for c in offered if c in decoded_any]
        print(
            f"app offers {len(offered)} cases; {len(ordered)} of them are decoded "
            f"({len([c for c in ordered if c in decoded_all])} by every system)"
        )
    ordered = [c for c in ordered if c in decoded_all] + [
        c for c in ordered if c not in decoded_all
    ]
    return ordered[:n]


def main(argv: list[str] | None = None) -> int:
    """Build the cache.

    Args:
        argv: Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        0 on success, 1 when fewer than ``--n`` cases could be cached or none could.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--system", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--n", type=int, default=12, help="cases to cache (default 12)")
    parser.add_argument("--override", action="append", default=[], help="Hydra override")
    args = parser.parse_args(argv)
    if not args.system:
        parser.error("give at least one --system NAME=PATH")
    systems = _named(args.system)
    generations = {name: _load_generations(path) for name, path in systems.items()}
    for name, rows in generations.items():
        print(f"{name}: {len(rows)} decoded cases from {systems[name]}")

    chosen = _choose_cases(generations, _offered_cases(args.override), args.n)

    paths = resolve_paths(REPO_ROOT, args.override)
    if paths.artifacts_dir is None:
        raise SystemExit("cfg.paths.artifacts_dir did not resolve")
    meta: dict[str, dict[str, Any]] = {}
    for name, path in systems.items():
        stat = path.stat()
        meta[name] = {
            "source_file": str(path.resolve()),
            "source_sha256": _sha256(path),
            "run_dir": str(path.resolve().parent),
            "source_mtime_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        }

    records: list[dict[str, Any]] = []
    for case_id in chosen:
        for name in systems:
            row = generations[name].get(case_id)
            if row is None:
                continue
            provenance = dict(meta[name])
            if row.get("generated_at") is not None:
                provenance["generated_at"] = row["generated_at"]
            model_info = {
                k: row[k]
                for k in ("model", "seed", "guard", "stream", "config", "prompt_hash")
                if k in row
            }
            records.append(
                {
                    "case_id": case_id,
                    "system": name,
                    "text": _text_of(row),
                    "model_info": model_info,
                    "provenance": provenance,
                }
            )
    if not records:
        print("ERROR: no (case, system) pair to cache.", file=sys.stderr)
        return 1

    dest = _destination(paths.artifacts_dir / "demo")
    write_jsonl(dest, records)
    primary = dest.parent / CACHE_NAME
    print(f"wrote {len(records)} records over {len(chosen)} cases -> {dest}")
    if dest == primary:
        print(f"the app reads this file ({primary}).")
    else:
        print(
            f"{primary} already exists and was left untouched; the app still reads it. "
            f"To use this build, move it into place yourself: {dest}"
        )
    if len(chosen) < args.n:
        print(f"WARNING: only {len(chosen)} of the requested {args.n} cases are available.")
    return 0 if len(chosen) >= min(args.n, 10) else 1


if __name__ == "__main__":
    raise SystemExit(main())
