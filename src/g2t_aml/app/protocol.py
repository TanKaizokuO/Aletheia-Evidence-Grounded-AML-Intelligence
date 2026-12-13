"""Wire protocol between the application and a remote GPU inference server.

The server side imports *this module* so request and response shapes cannot drift. It
exposes one endpoint::

    POST /generate   body: GenerateRequest.to_dict()  ->  GenerateResponse.to_dict()

Everything the server needs travels in the request: the case subgraph (so the graph
encoder can build its tensors), the fact record (so the prompt and the guard can read it)
and the compact serialisation the text-only baselines consume. Nothing is looked up by id
on the server, because a lookup by id is how a narrative gets scored against its
neighbour's facts.

This module imports only ``polars`` and the canonical graph, never ``torch``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import polars as pl

from g2t_aml.data.canonical import AvailabilityMask, CanonicalGraph

__all__ = [
    "GENERATE_PATH",
    "PROTOCOL_VERSION",
    "SYSTEMS",
    "GenerateRequest",
    "GenerateResponse",
    "ProtocolError",
    "case_from_payload",
    "case_to_payload",
]

#: Bumped when a field is added, removed or changes meaning. The server refuses a request
#: whose version it does not recognise rather than guessing.
PROTOCOL_VERSION = "1.0"

#: Path the server serves.
GENERATE_PATH = "/generate"

#: Systems a remote server may be asked for. S1 is the graph-conditioned generator, A1 its
#: shuffled-graph control, B7 the serialised-facts baseline, B6 the untuned model.
SYSTEMS: tuple[str, ...] = ("S1", "B7", "B6", "A1")

#: Columns holding datetimes in a case's node and edge tables.
_DATETIME_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "first_seen",
    "last_seen",
)


class ProtocolError(ValueError):
    """Raised when a request or response does not match the protocol."""


def _frame_to_records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Turn a frame into JSON-safe records.

    Args:
        frame: Any node or edge table.

    Returns:
        One dict per row, datetimes as ISO-8601 strings.
    """
    records = frame.to_dicts()
    for row in records:
        for key, value in row.items():
            if isinstance(value, datetime):
                row[key] = value.isoformat()
    return records


def _records_to_frame(records: list[dict[str, Any]], columns: list[str]) -> pl.DataFrame:
    """Rebuild a frame from :func:`_frame_to_records` output.

    Args:
        records: The rows.
        columns: Column order to restore, so an empty table keeps its schema.

    Returns:
        The frame, with datetime and label columns re-typed.
    """
    if not records:
        return pl.DataFrame({c: [] for c in columns})
    frame = pl.DataFrame(records, infer_schema_length=None).select(columns)
    for column in _DATETIME_COLUMNS:
        if column in frame.columns:
            frame = frame.with_columns(
                pl.col(column).cast(pl.Utf8).str.to_datetime(time_unit="us", strict=False)
            )
    for column in frame.columns:
        if frame[column].dtype == pl.Null:
            target = pl.Boolean if column == "is_laundering" else pl.Utf8
            frame = frame.with_columns(pl.col(column).cast(target))
    return frame


def case_to_payload(case: CanonicalGraph, *, seed_node: str | None = None) -> dict[str, Any]:
    """Serialise a case subgraph for transport.

    Args:
        case: The case.
        seed_node: The focal account, when the caller wants the server to know it.

    Returns:
        A JSON-serialisable mapping that :func:`case_from_payload` inverts.
    """
    return {
        "graph_id": case.graph_id,
        "dataset": case.dataset,
        "seed_node": seed_node,
        "label": case.label,
        "typology": case.typology,
        "availability": case.availability.to_dict(),
        "node_feature_names": list(case.node_feature_names),
        "edge_feature_names": list(case.edge_feature_names),
        "node_columns": list(case.nodes.columns),
        "edge_columns": list(case.edges.columns),
        "nodes": _frame_to_records(case.nodes),
        "edges": _frame_to_records(case.edges),
        "provenance": dict(case.provenance),
    }


def case_from_payload(payload: dict[str, Any]) -> CanonicalGraph:
    """Rebuild a case subgraph from :func:`case_to_payload` output.

    Args:
        payload: The mapping.

    Returns:
        The case graph.

    Raises:
        ProtocolError: If a required key is missing.
    """
    try:
        return CanonicalGraph(
            graph_id=str(payload["graph_id"]),
            dataset=str(payload["dataset"]),
            nodes=_records_to_frame(list(payload["nodes"]), list(payload["node_columns"])),
            edges=_records_to_frame(list(payload["edges"]), list(payload["edge_columns"])),
            node_feature_names=list(payload["node_feature_names"]),
            edge_feature_names=list(payload["edge_feature_names"]),
            availability=AvailabilityMask.from_dict(dict(payload["availability"])),
            label=payload.get("label"),
            typology=payload.get("typology"),
            provenance=dict(payload.get("provenance") or {}),
        )
    except KeyError as exc:
        raise ProtocolError(f"case payload is missing {exc.args[0]!r}") from exc


@dataclass(frozen=True)
class GenerateRequest:
    """What the application sends to ``POST /generate``.

    Attributes:
        system: One of :data:`SYSTEMS`.
        case_id: The case, echoed back on the response.
        case: The case subgraph, from :func:`case_to_payload`.
        facts: The fact record, from ``facts_to_dict``. Carries no ``model_signal``: the
            generators were trained on records without one, and serialising the encoder's
            own score into the no-encoder baseline would stop it being one (D-063).
        serialised_facts: Compact serialisation of ``facts``, the B7/B6 prompt body.
        max_new_tokens: Optional decoding cap. None leaves the server default.
        protocol_version: :data:`PROTOCOL_VERSION` of the sender.
    """

    system: str
    case_id: str
    case: dict[str, Any]
    facts: dict[str, Any]
    serialised_facts: str = ""
    max_new_tokens: int | None = None
    protocol_version: str = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        """Validate the request.

        Raises:
            ProtocolError: If ``system`` is not a known system.
        """
        if self.system not in SYSTEMS:
            raise ProtocolError(f"unknown system {self.system!r}; expected one of {SYSTEMS}")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON body.

        Returns:
            Every field.
        """
        return {
            "system": self.system,
            "case_id": self.case_id,
            "case": self.case,
            "facts": self.facts,
            "serialised_facts": self.serialised_facts,
            "max_new_tokens": self.max_new_tokens,
            "protocol_version": self.protocol_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerateRequest:
        """Parse a request body.

        Args:
            data: The decoded JSON.

        Returns:
            The request.

        Raises:
            ProtocolError: On a missing field, an unknown system or a version mismatch.
        """
        version = str(data.get("protocol_version", ""))
        if version != PROTOCOL_VERSION:
            raise ProtocolError(
                f"protocol version {version!r} does not match this server's {PROTOCOL_VERSION!r}"
            )
        try:
            return cls(
                system=str(data["system"]),
                case_id=str(data["case_id"]),
                case=dict(data["case"]),
                facts=dict(data["facts"]),
                serialised_facts=str(data.get("serialised_facts") or ""),
                max_new_tokens=(
                    None if data.get("max_new_tokens") is None else int(data["max_new_tokens"])
                ),
                protocol_version=version,
            )
        except KeyError as exc:
            raise ProtocolError(f"request is missing {exc.args[0]!r}") from exc


@dataclass(frozen=True)
class GenerateResponse:
    """What the server returns.

    Attributes:
        narrative: The generated narrative, greedy and unguarded unless ``model_info``
            says otherwise.
        latency_s: Server-side wall-clock generation time in seconds.
        model_info: Free-form description: base model, adapter, checkpoint, decoding.
        system: Echo of the request's system.
        case_id: Echo of the request's case id.
        error: A message when generation failed; ``narrative`` is then empty.
        protocol_version: :data:`PROTOCOL_VERSION` of the server.
    """

    narrative: str
    latency_s: float
    model_info: dict[str, Any] = field(default_factory=dict)
    system: str = ""
    case_id: str = ""
    error: str | None = None
    protocol_version: str = PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON body.

        Returns:
            Every field.
        """
        return {
            "narrative": self.narrative,
            "latency_s": self.latency_s,
            "model_info": dict(self.model_info),
            "system": self.system,
            "case_id": self.case_id,
            "error": self.error,
            "protocol_version": self.protocol_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerateResponse:
        """Parse a response body.

        Args:
            data: The decoded JSON.

        Returns:
            The response.

        Raises:
            ProtocolError: If ``narrative`` or ``latency_s`` is missing.
        """
        try:
            return cls(
                narrative=str(data["narrative"]),
                latency_s=float(data["latency_s"]),
                model_info=dict(data.get("model_info") or {}),
                system=str(data.get("system") or ""),
                case_id=str(data.get("case_id") or ""),
                error=None if data.get("error") is None else str(data["error"]),
                protocol_version=str(data.get("protocol_version") or PROTOCOL_VERSION),
            )
        except KeyError as exc:
            raise ProtocolError(f"response is missing {exc.args[0]!r}") from exc
