"""UI-independent operations shared by the investigation interfaces."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from g2t_aml.app.generation import PrecomputedGenerator, RemoteLLMGenerator, generate
from g2t_aml.app.pipeline import (
    AppPaths,
    DatasetStore,
    EncoderScorer,
    NullScorer,
    list_test_cases,
)
from g2t_aml.app.results import Analysis, Narrative
from g2t_aml.app.upload import ParsedUpload, parse_transactions, write_sample_csv

DEFAULT_GENERATOR_URL = "http://127.0.0.1:8000"
FOCAL_COLOUR = "#d62728"
NODE_COLOUR = "#7f9bb5"


def generator_url() -> str:
    """Return the configured inference-server URL."""
    return os.environ.get("G2T_GENERATOR_URL", DEFAULT_GENERATOR_URL).rstrip("/")


def check_health(url: str) -> tuple[bool, str]:
    """Return server reachability and its response or failure reason."""
    try:
        with urllib.request.urlopen(url + "/health", timeout=3.0) as response:
            body = response.read().decode("utf-8", errors="replace")
        try:
            return True, json.dumps(json.loads(body))
        except json.JSONDecodeError:
            return True, body[:300]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return False, str(exc)


def test_cases(paths: AppPaths, store: DatasetStore, limit: int = 40) -> list[Any]:
    """Return held-out cases, or an empty list if the store is missing."""
    if paths.splits_dir is None or not store.available():
        return []
    try:
        return list_test_cases(store, paths.splits_dir, limit=limit)
    except (FileNotFoundError, OSError):
        return []


def scorer(paths: AppPaths) -> EncoderScorer | NullScorer:
    """Return the configured encoder scorer, or an honest null scorer."""
    candidate = EncoderScorer.from_checkpoints_dir(paths.checkpoints_dir)
    if candidate.checkpoint is not None and candidate.checkpoint.is_file():
        return candidate
    return NullScorer("no encoder checkpoint is configured on this machine")


def sample_csv_bytes() -> bytes:
    """Return the synthetic example as CSV bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        return write_sample_csv(Path(tmp) / "sample_transactions.csv").read_bytes()


def parse_upload(name: str, content: bytes, skip_invalid: bool) -> ParsedUpload:
    """Return the validation report and parsed upload, if valid."""
    return parse_transactions(content, name=name, skip_invalid_rows=skip_invalid)


def available_precomputed(
    analysis: Analysis, system: str, paths: AppPaths, seed_node: str | None
) -> PrecomputedGenerator | None:
    """Return cached output only for the original held-out case and account."""
    if (
        analysis.source != "dataset"
        or seed_node is None
        or analysis.focal_account != seed_node
        or paths.artifacts_dir is None
    ):
        return None
    gen = PrecomputedGenerator(paths.artifacts_dir / "demo" / "precomputed.jsonl", system)
    return gen if gen.has(analysis.case_id) else None


def choose_generator(
    analysis: Analysis, method: str, url: str, up: bool, paths: AppPaths, seed_node: str | None
) -> tuple[Any, bool, bool]:
    """Return the selected generator, whether it is cached, and whether it can run."""
    if method == "Template":
        return "template", False, True
    if up or check_health(url)[0]:
        return RemoteLLMGenerator(url, method), False, True
    pre = available_precomputed(analysis, method, paths, seed_node)
    if pre is not None:
        return pre, True, True
    return "template", False, False


def connection_fallback(
    analysis: Analysis,
    narrative: Narrative,
    generator: Any,
    method: str,
    url: str,
    paths: AppPaths,
    seed_node: str | None,
) -> Narrative | None:
    """Return legitimate cached output after a confirmed connection failure, if any."""
    if not isinstance(generator, RemoteLLMGenerator) or not narrative.error:
        return None
    if "could not reach the inference server" not in narrative.error or check_health(url)[0]:
        return None
    pre = available_precomputed(analysis, method, paths, seed_node)
    return generate(analysis, pre) if pre is not None else None


def graph_html(analysis: Analysis) -> str:
    """Return an interactive, self-contained graph of the analysis."""
    from pyvis.network import Network

    net = Network(height="560px", width="100%", directed=True, cdn_resources="in_line")
    net.set_options(
        json.dumps(
            {
                "physics": {"solver": "forceAtlas2Based", "stabilization": {"iterations": 150}},
                "edges": {"arrows": {"to": {"enabled": True, "scaleFactor": 0.5}}},
                "interaction": {"hover": True, "tooltipDelay": 80},
            }
        )
    )
    focal = analysis.focal_account
    for node in analysis.case.nodes["node_id"].to_list():
        is_focal = node == focal
        net.add_node(
            node,
            label=node.split("|")[-1],
            title=f"{node}" + ("\nFOCAL ACCOUNT" if is_focal else ""),
            color={"background": FOCAL_COLOUR, "border": "#7f0000"} if is_focal else NODE_COLOUR,
            size=32 if is_focal else 14,
            borderWidth=4 if is_focal else 1,
        )
    for row in analysis.case.edges.iter_rows(named=True):
        stamp = row.get("timestamp")
        paid = f"{row['amount_paid']:,.2f} {row['payment_currency']}"
        tip = f"{row['src']} -> {row['dst']}\nPaid: {paid}\nTime: {stamp}"
        if row.get("receiving_currency") != row.get("payment_currency"):
            tip += f"\nReceived: {row['amount_received']:,.2f} {row['receiving_currency']}"
        touches_focal = focal in (row["src"], row["dst"])
        net.add_edge(
            row["src"],
            row["dst"],
            title=tip,
            color="#e07b7b" if touches_focal else "#b0b0b0",
            width=2 if touches_focal else 1,
        )
    return str(net.generate_html())
