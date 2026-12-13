"""Run one investigation: list accounts, build a case, extract facts, score, generate, verify.

This is the single import surface for a UI::

    parsed = parse_transactions(uploaded_bytes, name="tx.csv")
    accounts = list_accounts(parsed.graph)
    analysis = analyse(parsed.graph, accounts[0].account, scorer=EncoderScorer(...))
    narrative = generate(analysis, "template")
    verification = verify(analysis, narrative)
    bundle = export_bundle(analysis, narrative, verification)

Nothing here re-implements case construction, fact extraction, Bronze rendering or the
checker. Cases are cut by :func:`g2t_aml.data.case_extraction.extract_case`, facts by
:func:`g2t_aml.facts.extractor.extract_facts`, text by the Bronze renderer and claims by
the Phase 10 harness.

**Deviation from Phase 2, stated once.** Phase 2 chooses a case's window from a laundering
stream's extent (positives) or from matched activity (negatives), both of which need
ground-truth labels. An uploaded file has none, so the window here is derived from the
focal account's *own* activity using the same helper Phase 2 uses
(:func:`~g2t_aml.data.case_sampling.bounded_window`) with its published defaults: the
account's first-to-last transaction extent padded by 12 hours each side and capped at 96
hours, centred on the median transaction time when capped. Everything after the window --
two-hop expansion, the 64-neighbour cap, the 150-node budget, amount-descending pruning --
is Phase 2's protocol unchanged (``ExtractionParams`` defaults), and the case identifier is
Phase 2's ``case_id_for``. A caller may pass an explicit window.

torch is never imported at module top: only :class:`EncoderScorer` imports it, on first use.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from g2t_aml.app.generation import generate
from g2t_aml.app.results import (
    Analysis,
    DetectedPattern,
    DisplayStats,
    Scorer,
    ScoreResult,
    jsonable,
)
from g2t_aml.app.verification import export_bundle, verify
from g2t_aml.data.canonical import CanonicalGraph
from g2t_aml.data.case_extraction import (
    CaseExtractionError,
    ExtractionParams,
    GraphIndex,
    TimeWindow,
    cut_case,
    materialise_cut,
)
from g2t_aml.data.case_sampling import CaseCollection, bounded_window
from g2t_aml.facts.config import FactConfig
from g2t_aml.facts.extractor import extract_facts
from g2t_aml.facts.schema import CaseFacts, ModelSignal, Unavailable

__all__ = [
    "AccountSummary",
    "AppPaths",
    "CaseSummary",
    "DatasetStore",
    "EncoderScorer",
    "NullScorer",
    "analyse",
    "build_index",
    "default_window",
    "export_bundle",
    "generate",
    "list_accounts",
    "list_test_cases",
    "load_dataset_case",
    "resolve_paths",
    "verify",
]

#: Padding and cap applied to a focal account's window; Phase 2's published defaults
#: (``SamplingParams.window_pad_hours`` / ``max_window_hours``), restated here because an
#: upload has no SamplingParams to read them from. ``tests/unit/test_app_pipeline.py``
#: asserts they still equal Phase 2's.
WINDOW_PAD_HOURS = 12.0
WINDOW_MAX_HOURS = 96.0


# ------------------------------------------------------------------ accounts ---


@dataclass(frozen=True)
class AccountSummary:
    """One row of the account picker.

    Attributes:
        account: Node id (``<bank>|<account>`` when banks are known).
        n_transactions: Transactions the account is party to, self-loops excluded.
        n_counterparties: Distinct counterparties in either direction.
        n_sent: Outbound transactions.
        n_received: Inbound transactions.
        first_seen: First activity, ISO-8601, or None.
        last_seen: Last activity, ISO-8601, or None.
    """

    account: str
    n_transactions: int
    n_counterparties: int
    n_sent: int
    n_received: int
    first_seen: str | None
    last_seen: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        return {
            "account": self.account,
            "n_transactions": self.n_transactions,
            "n_counterparties": self.n_counterparties,
            "n_sent": self.n_sent,
            "n_received": self.n_received,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }


def list_accounts(graph: CanonicalGraph, *, top: int | None = None) -> list[AccountSummary]:
    """List the accounts of a graph, busiest first, for an account picker.

    Degree here is distinct counterparties with self-loops excluded, the same convention
    the fact layer uses (CLAUDE.md note 8). The node table's own ``in_degree`` columns are
    not read.

    Args:
        graph: A graph from :mod:`g2t_aml.app.upload` or the interim store.
        top: Keep only this many rows.

    Returns:
        Summaries sorted by counterparties, then transactions, then account id.
    """
    edges = graph.edges.filter(pl.col("src") != pl.col("dst"))
    sent = edges.group_by("src").agg(pl.len().alias("n_sent")).rename({"src": "account"})
    received = edges.group_by("dst").agg(pl.len().alias("n_received")).rename({"dst": "account"})
    pairs = pl.concat(
        [
            edges.select(pl.col("src").alias("account"), pl.col("dst").alias("other")),
            edges.select(pl.col("dst").alias("account"), pl.col("src").alias("other")),
        ]
    ).unique()
    counterparties = pairs.group_by("account").agg(pl.len().alias("n_counterparties"))

    nodes = graph.nodes.select("node_id").rename({"node_id": "account"})
    for column in ("first_seen", "last_seen"):
        if column in graph.nodes.columns:
            nodes = nodes.with_columns(graph.nodes[column].alias(column))
        else:
            nodes = nodes.with_columns(pl.lit(None, dtype=pl.Datetime("us")).alias(column))
    table = (
        nodes.join(sent, on="account", how="left")
        .join(received, on="account", how="left")
        .join(counterparties, on="account", how="left")
        .with_columns(
            pl.col("n_sent").fill_null(0),
            pl.col("n_received").fill_null(0),
            pl.col("n_counterparties").fill_null(0),
        )
        .with_columns((pl.col("n_sent") + pl.col("n_received")).alias("n_transactions"))
        .sort(["n_counterparties", "n_transactions", "account"], descending=[True, True, False])
    )
    if top is not None:
        table = table.head(top)
    rows = []
    for row in table.iter_rows(named=True):
        first, last = row["first_seen"], row["last_seen"]
        rows.append(
            AccountSummary(
                account=str(row["account"]),
                n_transactions=int(row["n_transactions"]),
                n_counterparties=int(row["n_counterparties"]),
                n_sent=int(row["n_sent"]),
                n_received=int(row["n_received"]),
                first_seen=first.isoformat() if isinstance(first, datetime) else None,
                last_seen=last.isoformat() if isinstance(last, datetime) else None,
            )
        )
    return rows


# ------------------------------------------------------------------- scoring ---


class NullScorer:
    """A scorer that states, honestly, that nothing was scored.

    Attributes:
        name: ``"none"``.
    """

    name = "none"

    def __init__(self, reason: str = "no illicitness scorer is configured") -> None:
        """Create the scorer.

        Args:
            reason: Why there is no score; shown to the user.
        """
        self.reason = reason

    def score(self, case: CanonicalGraph, seed_node: str) -> ScoreResult:  # noqa: ARG002
        """Return a result with no score.

        Args:
            case: Ignored.
            seed_node: Ignored.

        Returns:
            A :class:`ScoreResult` whose ``score`` is None.
        """
        return ScoreResult(score=None, reason=self.reason)


class EncoderScorer:
    """Scores a case with a trained GATv2 encoder checkpoint, on CPU, loaded lazily.

    Nothing is imported or read until the first :meth:`score` call. If the checkpoint is
    absent, torch or torch-geometric is not installed, or inference fails, the result has
    ``score=None`` and a ``reason`` -- never a fabricated number.

    The checkpoint is a pickle written by this repository's own training and is loaded with
    ``weights_only=False``, as ``scripts/07b_score_cases.py`` does; only point this at a
    checkpoint you trained.

    Attributes:
        name: ``"encoder"``.
        checkpoint: The checkpoint path, or None.
        device: Torch device string.
    """

    name = "encoder"

    def __init__(self, checkpoint: str | Path | None, *, device: str = "cpu") -> None:
        """Bind the scorer to a checkpoint without loading it.

        Args:
            checkpoint: Path to a ``<arm>_seed<N>.pt`` file, or None.
            device: Torch device. CPU by default; the demo host has no GPU.
        """
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.device = device
        self._loaded: tuple[Any, Any, str] | None = None
        self._failure: str | None = None

    @classmethod
    def from_checkpoints_dir(
        cls,
        checkpoints_dir: str | Path,
        *,
        arch: str = "gatv2",
        seed: int = 42,
        device: str = "cpu",
    ) -> EncoderScorer:
        """Build a scorer for the repository's checkpoint layout.

        Args:
            checkpoints_dir: ``cfg.paths.checkpoints_dir``.
            arch: Encoder arm.
            seed: Training seed.
            device: Torch device.

        Returns:
            The scorer. The file is not checked until :meth:`score`.
        """
        return cls(
            Path(checkpoints_dir) / "encoder" / arch / f"{arch}_seed{seed}.pt", device=device
        )

    def _load(self) -> tuple[Any, Any, str] | None:
        """Load the checkpoint once, remembering any failure.

        Returns:
            ``(model, feature space, version)``, or None with ``_failure`` set.
        """
        if self._loaded is not None or self._failure is not None:
            return self._loaded
        if self.checkpoint is None or not self.checkpoint.is_file():
            self._failure = f"no encoder checkpoint at {self.checkpoint}"
            return None
        try:
            import torch
            from omegaconf import OmegaConf

            from g2t_aml.models.encoder.features import FeatureSpace
            from g2t_aml.models.encoder.registry import build_encoder
        except ImportError as exc:
            self._failure = f"torch / torch-geometric not available ({exc.name or exc})"
            return None
        try:
            payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            space = FeatureSpace.from_dict(payload["feature_space"])
            model = build_encoder(OmegaConf.create(payload["encoder_config"]), space)
            model.load_state_dict(payload["state_dict"])
            model.to(torch.device(self.device)).eval()
            version = f"{payload['arm']}-seed{payload['seed']}-epoch{payload['best_epoch']}"
        except Exception as exc:  # a corrupt checkpoint must not take the app down
            self._failure = f"encoder checkpoint could not be loaded: {type(exc).__name__}: {exc}"
            return None
        self._loaded = (model, space, version)
        return self._loaded

    def score(self, case: CanonicalGraph, seed_node: str) -> ScoreResult:
        """Score one case.

        Args:
            case: The case subgraph.
            seed_node: The focal account, used for the encoder's ``is_seed`` channel.

        Returns:
            The risk probability and attention-based top accounts, or a result with
            ``score=None`` and the reason.
        """
        loaded = self._load()
        if loaded is None:
            return ScoreResult(score=None, reason=self._failure)
        model, space, version = loaded
        try:
            import torch

            from g2t_aml.models.encoder.attention_viz import extract_attention
            from g2t_aml.models.encoder.features import build_case_data

            data = build_case_data(case, space, seed_node=seed_node)
            attention = extract_attention(model, [data], torch.device(self.device))[0]
        except Exception as exc:
            return ScoreResult(
                score=None,
                reason=f"encoder inference failed: {type(exc).__name__}: {exc}",
                model_version=version,
            )
        note = None
        if case.dataset != "amlworld_hi_small":
            note = (
                "The encoder was trained on synthetic AMLworld HI-Small. This score is on "
                "data from a different source and is not calibrated for it."
            )
        return ScoreResult(
            score=round(float(attention.risk_score), 6),
            model_version=version,
            top_nodes=tuple((n, round(float(w), 6)) for n, w in attention.top_nodes(5)),
            note=note,
        )


# ------------------------------------------------------------------ analysis ---


def build_index(graph: CanonicalGraph) -> GraphIndex:
    """Build the traversal index once so repeated analyses of one upload are cheap.

    Args:
        graph: The graph.

    Returns:
        The index; pass it to :func:`analyse`.

    Raises:
        CaseExtractionError: If node ids are not unique or an edge endpoint is missing.
    """
    return GraphIndex(graph)


def default_window(graph: CanonicalGraph, focal_account: str) -> TimeWindow:
    """Derive the focal account's case window from its own activity.

    See the module docstring for how this differs from Phase 2.

    Args:
        graph: The graph.
        focal_account: The account.

    Returns:
        The window.

    Raises:
        CaseExtractionError: If the account has no transaction.
    """
    stamps = (
        graph.edges.filter((pl.col("src") == focal_account) | (pl.col("dst") == focal_account))
        .get_column("timestamp")
        .sort()
        .to_list()
    )
    if not stamps:
        raise CaseExtractionError(f"account {focal_account!r} has no transactions")
    return bounded_window(
        stamps[0],
        stamps[-1],
        stamps[len(stamps) // 2],
        WINDOW_PAD_HOURS,
        WINDOW_MAX_HOURS,
    )


def _group_by_currency(
    rows: Sequence[tuple[str, float]], *, total_key: str
) -> list[dict[str, Any]]:
    """Total amounts within each currency, never across.

    Args:
        rows: ``(currency, amount)`` pairs.
        total_key: Name of the total column.

    Returns:
        One row per currency, sorted by currency.
    """
    count: dict[str, int] = defaultdict(int)
    total: dict[str, float] = defaultdict(float)
    for currency, amount in rows:
        count[currency] += 1
        total[currency] += amount
    return [
        {"currency": c, "n_transactions": count[c], total_key: round(total[c], 2)}
        for c in sorted(count)
    ]


def _display_stats(case: CanonicalGraph, facts: CaseFacts, focal: str) -> DisplayStats:
    """Compute the numbers for the summary panel.

    Args:
        case: The case.
        facts: Its fact record.
        focal: The focal account.

    Returns:
        The stats. Nothing is summed across currencies.
    """
    edges = case.edges
    stamps = edges["timestamp"].drop_nulls() if "timestamp" in edges.columns else pl.Series([])
    start = stamps.min() if len(stamps) else None
    end = stamps.max() if len(stamps) else None

    paid = [
        (str(r["payment_currency"]), float(r["amount_paid"]))
        for r in edges.select("payment_currency", "amount_paid").iter_rows(named=True)
        if r["payment_currency"] is not None and r["amount_paid"] is not None
    ]
    non_loop = edges.filter(pl.col("src") != pl.col("dst"))
    inflow = [
        (str(r["receiving_currency"]), float(r["amount_received"]))
        for r in non_loop.filter(pl.col("dst") == focal)
        .select("receiving_currency", "amount_received")
        .iter_rows(named=True)
    ]
    outflow = [
        (str(r["payment_currency"]), float(r["amount_paid"]))
        for r in non_loop.filter(pl.col("src") == focal)
        .select("payment_currency", "amount_paid")
        .iter_rows(named=True)
    ]

    patterns = [
        DetectedPattern(name=name, descriptors=dict(result.descriptors))
        for name, result in facts.motifs.as_mapping().items()
        if result.present
    ]
    temporal = facts.temporal
    return DisplayStats(
        n_accounts=case.num_nodes,
        n_transactions=case.num_edges,
        n_self_loops=int(edges.filter(pl.col("src") == pl.col("dst")).height),
        time_start=start.isoformat() if start is not None else None,
        time_end=end.isoformat() if end is not None else None,
        span_hours=(
            round((end - start).total_seconds() / 3600.0, 4)
            if start is not None and end is not None
            else None
        ),
        case_by_currency=_group_by_currency(paid, total_key="total_paid"),
        focal_inflow=_group_by_currency(inflow, total_key="total"),
        focal_outflow=_group_by_currency(outflow, total_key="total"),
        n_counterparties_in=facts.focal_entity.in_degree,
        n_counterparties_out=facts.focal_entity.out_degree,
        patterns=patterns,
        typology={
            "label": facts.typology.label,
            "source": facts.typology.source,
            "confidence": facts.typology.confidence,
        },
        role=facts.focal_entity.role,
        burst_detected=(
            None if isinstance(temporal, Unavailable) else bool(temporal.burst_detected)
        ),
    )


def analyse(
    graph: CanonicalGraph,
    focal_account: str,
    *,
    window: TimeWindow | None = None,
    params: ExtractionParams | None = None,
    scorer: Scorer | None = None,
    index: GraphIndex | None = None,
    fact_config: FactConfig | None = None,
    source: str = "upload",
) -> Analysis:
    """Build the case around one account, extract its facts and score it.

    Args:
        graph: The full graph (an upload, or an interim substrate graph).
        focal_account: The account to investigate; must be a node of ``graph``.
        window: Explicit case window. Defaults to :func:`default_window`.
        params: Case-construction parameters. Defaults to Phase 2's published defaults.
        scorer: Attaches an illicitness score. None records "not scored".
        index: A prebuilt index over ``graph`` (see :func:`build_index`).
        fact_config: Fact-layer thresholds. Defaults are the published ones.
        source: ``"upload"`` or ``"dataset"``, recorded on the result.

    Returns:
        The analysis. For an upload the case carries no label and no typology ground
        truth, so the fact record's ``labels`` block is an availability sentinel.

    Raises:
        ValueError: If ``focal_account`` is not in the graph or has no transactions.
    """
    idx = index if index is not None else GraphIndex(graph)
    try:
        idx.position_of(focal_account)
    except Exception as exc:  # GraphIndex raises its own error type for an unknown node
        raise ValueError(f"account {focal_account!r} is not in this graph") from exc
    try:
        used_window = window if window is not None else default_window(graph, focal_account)
        used_params = params if params is not None else ExtractionParams()
        case = materialise_cut(
            cut_case(graph, focal_account, used_window, used_params, index=idx), idx
        )
    except CaseExtractionError as exc:
        raise ValueError(str(exc)) from exc

    notes: list[str] = []
    if source == "upload":
        # cut_case labels a case "licit" when the edge table has an is_laundering column,
        # which says "no flag was found" rather than "no flag exists". An upload has no
        # ground truth at all, so the label is withdrawn.
        case.label = None
        notes.append(
            "Uploaded data carries no ground-truth labels: counterparties are neither "
            "licit nor illicit in this record, and no typology label is asserted from "
            "ground truth."
        )
    facts = extract_facts(case, fact_config)
    if facts.entity_inventory.focal_id != focal_account:
        raise RuntimeError(
            f"fact layer chose {facts.entity_inventory.focal_id!r} as focal entity instead "
            f"of {focal_account!r}; the case provenance lost its seed"
        )

    score = (scorer if scorer is not None else NullScorer()).score(case, focal_account)
    if score.score is not None:
        facts = facts.with_model_signal(
            ModelSignal(
                gnn_risk_score=score.score,
                top_contributing_nodes=score.top_nodes,
                model_version=score.model_version,
            )
        )
    if score.note:
        notes.append(score.note)

    return Analysis(
        case_id=case.graph_id,
        focal_account=focal_account,
        source=source,
        case=case,
        facts=facts,
        score=score,
        stats=_display_stats(case, facts, focal_account),
        window={
            "start": used_window.start.isoformat(),
            "end": used_window.end.isoformat(),
            "rule": "explicit"
            if window is not None
            else "focal_activity_extent_padded_12h_cap_96h",
        },
        provenance=dict(case.provenance),
        notes=notes,
    )


# ------------------------------------------------------------- dataset cases ---


@dataclass(frozen=True)
class AppPaths:
    """Directory roots the app reads, taken from ``cfg.paths``.

    Attributes:
        processed_dir: ``cfg.paths.processed_dir``.
        interim_dir: ``cfg.paths.interim_dir``.
        checkpoints_dir: ``cfg.paths.checkpoints_dir``.
        metrics_dir: ``cfg.paths.metrics_dir``.
        interim_name: ``cfg.data.interim_name``, the substrate's directory name.
        artifacts_dir: ``cfg.paths.artifacts_dir``, or None when not resolved.
        splits_dir: ``cfg.paths.splits_dir``, or None when not resolved.
    """

    processed_dir: Path
    interim_dir: Path
    checkpoints_dir: Path
    metrics_dir: Path
    interim_name: str = "amlworld_hi_small"
    artifacts_dir: Path | None = None
    splits_dir: Path | None = None


def resolve_paths(root: str | Path | None = None, overrides: Sequence[str] = ()) -> AppPaths:
    """Compose the Hydra config and read the directory roots from ``cfg.paths``.

    Streamlit owns the process, so ``@hydra.main`` is unavailable; this composes explicitly
    and installs ``HydraConfig`` the way the annotation interface does, because
    ``paths.root`` resolves through ``${hydra:runtime.cwd}``.

    Args:
        root: Repository root. Defaults to ``$G2T_AML_ROOT``, else the checkout this
            package was imported from.
        overrides: Hydra overrides, e.g. ``["data=amlworld_fixture"]``.

    Returns:
        The resolved roots.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig

    repo = (
        Path(root)
        if root is not None
        else Path(os.environ.get("G2T_AML_ROOT") or Path(__file__).resolve().parents[3])
    )
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(repo / "configs")):
        cfg = compose(config_name="config", overrides=list(overrides), return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        paths = AppPaths(
            processed_dir=Path(str(cfg.paths.processed_dir)),
            interim_dir=Path(str(cfg.paths.interim_dir)),
            checkpoints_dir=Path(str(cfg.paths.checkpoints_dir)),
            metrics_dir=Path(str(cfg.paths.metrics_dir)),
            interim_name=str(cfg.data.interim_name),
            artifacts_dir=Path(str(cfg.paths.artifacts_dir)),
            splits_dir=Path(str(cfg.paths.splits_dir)),
        )
    GlobalHydra.instance().clear()
    return paths


@dataclass(frozen=True)
class CaseSummary:
    """One row of the dataset-case picker.

    Attributes:
        case_id: The case identifier.
        seed_node: The focal account.
        label: ``"suspicious"`` or ``"licit"``.
        typology: Ground-truth typology, or None.
        n_nodes: Accounts.
        n_edges: Transactions.
    """

    case_id: str
    seed_node: str
    label: str
    typology: str | None
    n_nodes: int
    n_edges: int

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        return {
            "case_id": self.case_id,
            "seed_node": self.seed_node,
            "label": self.label,
            "typology": self.typology,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
        }


class DatasetStore:
    """The regenerated AMLworld artefacts: the interim graph and the Phase 2 case store.

    Nothing is read until first use, and the (large) graph index is built once.
    """

    def __init__(
        self, processed_dir: str | Path, interim_dir: str | Path, *, name: str = "amlworld_hi_small"
    ) -> None:
        """Bind the store to its directories.

        Args:
            processed_dir: ``cfg.paths.processed_dir``.
            interim_dir: ``cfg.paths.interim_dir``.
            name: The substrate directory name (``cfg.data.interim_name``).
        """
        self.processed_dir = Path(processed_dir)
        self.interim_dir = Path(interim_dir)
        self.name = name
        self._collection: CaseCollection | None = None
        self._index: GraphIndex | None = None

    @classmethod
    def from_paths(cls, paths: AppPaths) -> DatasetStore:
        """Build a store from :func:`resolve_paths` output.

        Args:
            paths: The resolved roots.

        Returns:
            The store.
        """
        return cls(paths.processed_dir, paths.interim_dir, name=paths.interim_name)

    @property
    def cases_dir(self) -> Path:
        """Return where Phase 2 wrote the case store.

        Returns:
            ``<processed>/<name>/cases``.
        """
        return self.processed_dir / self.name / "cases"

    @property
    def facts_dir(self) -> Path:
        """Return where Phase 3 wrote per-case fact records.

        Returns:
            ``<processed>/<name>/facts``.
        """
        return self.processed_dir / self.name / "facts"

    def available(self) -> bool:
        """Report whether the case store and the interim graph both exist.

        Returns:
            True when both are present.
        """
        return (self.cases_dir / "cases.jsonl").is_file() and (
            self.interim_dir / self.name / "canonical.json"
        ).is_file()

    def collection(self) -> CaseCollection:
        """Load the Phase 2 case collection.

        Returns:
            The collection, cached.

        Raises:
            FileNotFoundError: If ``make cases`` has not been run.
        """
        if self._collection is None:
            if not (self.cases_dir / "cases.jsonl").is_file():
                raise FileNotFoundError(f"no case store at {self.cases_dir}; run `make cases`")
            self._collection = CaseCollection.load(self.cases_dir)
        return self._collection

    def index(self) -> GraphIndex:
        """Load the interim graph and index it.

        Returns:
            The index, cached.

        Raises:
            FileNotFoundError: If ``make data`` has not been run.
        """
        if self._index is None:
            directory = self.interim_dir / self.name
            if not (directory / "canonical.json").is_file():
                raise FileNotFoundError(f"no interim graph at {directory}; run `make data`")
            self._index = GraphIndex(CanonicalGraph.load(directory))
        return self._index

    def list_cases(
        self, *, label: str | None = None, typology: str | None = None, limit: int | None = None
    ) -> list[CaseSummary]:
        """List cases for a picker.

        Args:
            label: Keep only ``"suspicious"`` or ``"licit"`` cases.
            typology: Keep only this ground-truth typology.
            limit: Keep at most this many.

        Returns:
            Summaries in build order.
        """
        out: list[CaseSummary] = []
        for record in self.collection().records:
            if label is not None and record.label != label:
                continue
            if typology is not None and record.typology != typology:
                continue
            out.append(
                CaseSummary(
                    case_id=record.case_id,
                    seed_node=record.seed_node,
                    label=record.label,
                    typology=record.typology,
                    n_nodes=record.n_nodes,
                    n_edges=record.n_edges,
                )
            )
            if limit is not None and len(out) >= limit:
                break
        return out

    def load_case(self, case_id: str) -> CanonicalGraph:
        """Materialise one stored case.

        Args:
            case_id: The case.

        Returns:
            The case subgraph with its recorded label, typology and provenance.

        Raises:
            KeyError: If the case is not in the store.
            FileNotFoundError: If the store or the graph is missing.
        """
        return self.collection().materialise(case_id, self.index())

    def stored_signal(self, case_id: str) -> ModelSignal | None:
        """Read the encoder signal written back into a stored fact record, if any.

        Args:
            case_id: The case.

        Returns:
            The stored ``model_signal`` when it carries a score, else None.
        """
        path = self.facts_dir / f"{case_id}.json"
        if not path.is_file():
            return None
        from g2t_aml.corpus.factsio import load_case_facts_file

        signal = load_case_facts_file(path).model_signal
        return signal if signal.gnn_risk_score is not None else None


def list_test_cases(
    store: DatasetStore, splits_dir: str | Path, *, limit: int = 40
) -> list[CaseSummary]:
    """List stored cases that belong to the frozen AMLworld test split.

    Suspicious and licit cases are interleaved so a short list shows both. Each class is
    ordered by case id, the order the evaluation slice is drawn in (D-120), so the cases
    offered first are the ones the trained arms decoded and the precomputed cache covers.

    Args:
        store: The artefact store.
        splits_dir: ``cfg.paths.splits_dir`` (the committed manifests live under
            ``<splits_dir>/<name>/test.txt``).
        limit: Keep at most this many.

    Returns:
        Summaries of test-split cases, alternating suspicious and licit.

    Raises:
        FileNotFoundError: If the test manifest or the case store is missing.
    """
    manifest = Path(splits_dir) / store.name.split("_")[0] / "test.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"no frozen test split manifest at {manifest}")
    test_ids = {line.strip() for line in manifest.read_text().splitlines() if line.strip()}
    rows = sorted((c for c in store.list_cases() if c.case_id in test_ids), key=lambda c: c.case_id)
    suspicious = [c for c in rows if c.label == "suspicious"]
    licit = [c for c in rows if c.label != "suspicious"]
    out: list[CaseSummary] = []
    for pair in zip(suspicious, licit, strict=False):
        out.extend(pair)
    out.extend(suspicious[len(licit) :] + licit[len(suspicious) :])
    return out[:limit]


def load_dataset_case(
    case_id: str,
    *,
    store: DatasetStore | None = None,
    scorer: Scorer | None = None,
    fact_config: FactConfig | None = None,
) -> Analysis:
    """Load a stored AMLworld case as an :class:`Analysis`.

    The case is the Phase 2 case exactly as stored (not re-cut), and its facts are
    extracted afresh with the current instrument. When no ``scorer`` is given, the score
    written back by ``scripts/07b_score_cases.py`` is reused if the stored fact record has
    one.

    Args:
        case_id: A case id from :meth:`DatasetStore.list_cases`.
        store: The artefact store. Defaults to the paths in the repository config.
        scorer: Scores the case afresh. Takes precedence over a stored score.
        fact_config: Fact-layer thresholds.

    Returns:
        The analysis, ``source="dataset"``. AMLworld carries ground-truth labels, so the
        record's ``labels`` block is populated.

    Raises:
        FileNotFoundError: If ``make data`` / ``make cases`` have not produced the store.
        KeyError: If the case id is unknown.
    """
    data = store if store is not None else DatasetStore.from_paths(resolve_paths())
    case = data.load_case(case_id)
    seed = str(case.provenance.get("seed_node", ""))
    facts = extract_facts(case, fact_config)

    notes = ["Stored AMLworld case: ground-truth labels are present in the fact record."]
    if scorer is not None:
        score = scorer.score(case, facts.entity_inventory.focal_id)
        signal = (
            ModelSignal(
                gnn_risk_score=score.score,
                top_contributing_nodes=score.top_nodes,
                model_version=score.model_version,
            )
            if score.score is not None
            else None
        )
    else:
        signal = data.stored_signal(case_id)
        score = (
            ScoreResult(
                score=signal.gnn_risk_score,
                model_version=signal.model_version,
                top_nodes=signal.top_contributing_nodes,
            )
            if signal is not None
            else ScoreResult(score=None, reason="no stored or live encoder score for this case")
        )
    if signal is not None:
        facts = facts.with_model_signal(signal)
    window = case.provenance.get("window") or {}
    return Analysis(
        case_id=case.graph_id,
        focal_account=seed or facts.entity_inventory.focal_id,
        source="dataset",
        case=case,
        facts=facts,
        score=score,
        stats=_display_stats(case, facts, facts.entity_inventory.focal_id),
        window={**jsonable(window), "rule": "phase2_stored"},
        provenance=dict(case.provenance),
        notes=notes,
    )
