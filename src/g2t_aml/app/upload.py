"""Parse a user transaction file into the canonical graph the case extractor consumes.

Accepted formats are CSV, a JSON list of records (or an object wrapping one under
``transactions`` / ``edges`` / ``records``) and GraphML. Columns follow the AMLworld
HI-Small schema, with friendly aliases for the common case::

    Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
    Amount Paid, Payment Currency, Payment Format, [Is Laundering]

``Is Laundering`` is **read and discarded**. An uploaded file is an unlabelled
investigation: the label is never a feature, never a prediction input and never shown, and
the resulting graph carries no per-transaction labels at all. The fact layer then emits its
``labels`` block as an availability sentinel instead of claiming "no illicit counterparties"
(invariant 4: nothing may assert a fact the data does not carry).

Validation is exhaustive rather than first-failure: every missing column and every bad row
is reported in a :class:`ValidationReport`, because a user fixing a file one error at a time
is a user who gives up. The graph is only built when the report has no errors, unless
``skip_invalid_rows`` is set, in which case bad rows are dropped *and said so*.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from g2t_aml.data.canonical import AMLWORLD_AVAILABILITY, CanonicalGraph
from g2t_aml.data.loaders.amlworld import build_account_graph
from g2t_aml.utils.io import atomic_path

__all__ = [
    "UPLOAD_DATASET",
    "ParsedUpload",
    "UploadError",
    "ValidationIssue",
    "ValidationReport",
    "load_upload",
    "parse_transactions",
    "write_sample_csv",
]

#: Substrate key recorded on an uploaded graph. Deliberately not an AMLworld key: an
#: uploaded file is not AMLworld, even when it follows the same schema.
UPLOAD_DATASET = "user_upload"

#: Hard ceiling on rows, so a stray 5-million-row file fails fast with a message instead of
#: taking the demo down.
DEFAULT_MAX_ROWS = 200_000

#: Issues kept per report before the rest are summarised as a count.
_MAX_ISSUES = 100

#: Canonical column -> accepted header spellings, after normalisation (lower case, runs of
#: non-alphanumerics collapsed to ``_``).
_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "time", "date", "datetime", "ts", "transaction_time", "txn_date"),
    "src_bank": ("from_bank", "source_bank", "src_bank", "sender_bank", "origin_bank"),
    "dst_bank": ("to_bank", "target_bank", "dst_bank", "receiver_bank", "destination_bank"),
    "src_account": (
        "from_account",
        "source",
        "src",
        "sender",
        "origin",
        "from",
        "payer",
        "source_account",
        "src_account",
        "orig",
    ),
    "dst_account": (
        "account_1",
        "account_duplicated_0",
        "to_account",
        "target",
        "dst",
        "receiver",
        "destination",
        "to",
        "payee",
        "beneficiary",
        "target_account",
        "dst_account",
        "dest",
    ),
    "amount_received": ("amount_received", "received_amount"),
    "amount_paid": ("amount_paid", "paid_amount", "amount_sent"),
    "amount": ("amount", "value", "amt"),
    "receiving_currency": ("receiving_currency", "received_currency"),
    "payment_currency": ("payment_currency", "paid_currency"),
    "currency": ("currency", "ccy"),
    "payment_format": (
        "payment_format",
        "type",
        "format",
        "channel",
        "payment_type",
        "txn_type",
        "transaction_type",
        "method",
    ),
    "is_laundering": ("is_laundering", "laundering", "is_fraud", "fraud", "label"),
}
_REVERSE_ALIASES: dict[str, str] = {a: c for c, names in _ALIASES.items() for a in names}

#: Accepted timestamp layouts after ``datetime.fromisoformat`` has had its turn.
_TIMESTAMP_FORMATS: tuple[str, ...] = (
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y",
)

#: Share of background sample transactions denominated in Euro.
_EURO_SHARE = 0.12

_FRAME_SCHEMA: dict[str, Any] = {
    "timestamp": pl.Datetime("us"),
    "src_bank": pl.Utf8,
    "src_account": pl.Utf8,
    "dst_bank": pl.Utf8,
    "dst_account": pl.Utf8,
    "amount_received": pl.Float64,
    "receiving_currency": pl.Utf8,
    "amount_paid": pl.Float64,
    "payment_currency": pl.Utf8,
    "payment_format": pl.Utf8,
    "is_laundering": pl.Boolean,
}


@dataclass(frozen=True)
class ValidationIssue:
    """One problem (or notice) found in an uploaded file.

    Attributes:
        severity: ``"error"`` blocks the upload, ``"warning"`` and ``"info"`` do not.
        message: A sentence a non-engineer can act on.
        row: 1-based data-row number (the header is not counted), or None for a
            file-level or column-level issue.
        column: The offending column as spelled in the file, or None.
    """

    severity: str
    message: str
    row: int | None = None
    column: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the issue as a JSON-serialisable mapping.

        Returns:
            Every field.
        """
        return {
            "severity": self.severity,
            "message": self.message,
            "row": self.row,
            "column": self.column,
        }


@dataclass
class ValidationReport:
    """Everything found wrong (or worth knowing) about an uploaded file.

    Attributes:
        issues: Findings, in discovery order, capped at 100 with the rest counted in
            :attr:`n_issues_omitted`.
        n_rows_read: Data rows in the file.
        n_rows_accepted: Rows that became transactions.
        columns_mapped: Canonical column name to the header it was read from.
        columns_ignored: Headers that were read and deliberately discarded, including
            ``Is Laundering``.
        n_issues_omitted: Issues beyond the cap.
    """

    issues: list[ValidationIssue] = field(default_factory=list)
    n_rows_read: int = 0
    n_rows_accepted: int = 0
    columns_mapped: dict[str, str] = field(default_factory=dict)
    columns_ignored: list[str] = field(default_factory=list)
    n_issues_omitted: int = 0

    def add(
        self,
        severity: str,
        message: str,
        *,
        row: int | None = None,
        column: str | None = None,
    ) -> None:
        """Record an issue, respecting the cap.

        Args:
            severity: ``"error"``, ``"warning"`` or ``"info"``.
            message: What is wrong, and ideally what to do about it.
            row: 1-based data row, if the issue is about one.
            column: The column, if the issue is about one.
        """
        if len(self.issues) >= _MAX_ISSUES and severity != "error":
            self.n_issues_omitted += 1
            return
        if len(self.issues) >= _MAX_ISSUES * 2:
            self.n_issues_omitted += 1
            return
        self.issues.append(ValidationIssue(severity, message, row, column))

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return the blocking issues.

        Returns:
            Issues with severity ``"error"``.
        """
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return the non-blocking issues.

        Returns:
            Issues with severity ``"warning"``.
        """
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        """Report whether the file can be analysed.

        Returns:
            True when there is no error.
        """
        return not self.errors

    def summary(self) -> str:
        """Return a one-line summary for a UI banner.

        Returns:
            Counts of rows, errors and warnings.
        """
        return (
            f"{self.n_rows_accepted}/{self.n_rows_read} rows accepted; "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serialisable mapping.

        Returns:
            Every field, with issues expanded.
        """
        return {
            "ok": self.ok,
            "summary": self.summary(),
            "n_rows_read": self.n_rows_read,
            "n_rows_accepted": self.n_rows_accepted,
            "columns_mapped": dict(self.columns_mapped),
            "columns_ignored": list(self.columns_ignored),
            "n_issues_omitted": self.n_issues_omitted,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class ParsedUpload:
    """The result of parsing: a graph when valid, always a report.

    Attributes:
        graph: The canonical graph, or None when the report has errors.
        report: What was found.
        source_name: The file name, for display.
    """

    graph: CanonicalGraph | None
    report: ValidationReport
    source_name: str = "upload"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description (the graph itself is not embedded).

        Returns:
            The source name, the report and the graph summary when there is one.
        """
        return {
            "source_name": self.source_name,
            "report": self.report.to_dict(),
            "graph": self.graph.summary() if self.graph is not None else None,
        }


class UploadError(ValueError):
    """Raised by :func:`load_upload` when a file cannot be analysed.

    Attributes:
        report: The full validation report.
    """

    def __init__(self, report: ValidationReport) -> None:
        """Wrap a failing report.

        Args:
            report: The report with at least one error.
        """
        self.report = report
        first = "; ".join(i.message for i in report.errors[:3])
        super().__init__(f"{report.summary()}. {first}")


# ------------------------------------------------------------------ reading ---


def _normalise(header: str) -> str:
    """Normalise a header for alias lookup.

    Args:
        header: The header as spelled in the file.

    Returns:
        Lower case with runs of non-alphanumerics collapsed to ``_``.
    """
    return re.sub(r"[^a-z0-9]+", "_", str(header).strip().lower()).strip("_")


def _detect_format(text: str, name: str) -> str:
    """Choose a parser from the file name, falling back to the content.

    Args:
        text: The decoded file.
        name: The file name, possibly empty.

    Returns:
        ``"csv"``, ``"json"`` or ``"graphml"``.
    """
    suffix = Path(name).suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        return "csv"
    if suffix == ".json":
        return "json"
    if suffix in {".graphml", ".xml"}:
        return "graphml"
    head = text.lstrip()[:1]
    if head in {"[", "{"}:
        return "json"
    if head == "<":
        return "graphml"
    return "csv"


def _read_csv(text: str) -> tuple[list[str], list[list[Any]]]:
    """Read a CSV, keeping duplicate headers (AMLworld has two ``Account`` columns).

    Args:
        text: The decoded file.

    Returns:
        ``(headers, rows)``.

    Raises:
        ValueError: If the file is empty.
    """
    sample = text[:4096]
    delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        headers = [h.strip() for h in next(reader)]
    except StopIteration as exc:
        raise ValueError("the file is empty") from exc
    rows = [list(r) for r in reader if any(cell.strip() for cell in r)]
    return headers, rows


def _records_to_table(records: Sequence[Any]) -> tuple[list[str], list[list[Any]]]:
    """Flatten a list of dict records into a header row and value rows.

    Args:
        records: The records.

    Returns:
        ``(headers, rows)``, headers in first-seen order.

    Raises:
        ValueError: If an element is not an object.
    """
    headers: list[str] = []
    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"record {i} is not an object")
        for key in record:
            if key not in headers:
                headers.append(str(key))
    return headers, [[record.get(h) for h in headers] for record in records]


def _read_json(text: str) -> tuple[list[str], list[list[Any]]]:
    """Read a JSON list of records.

    Args:
        text: The decoded file.

    Returns:
        ``(headers, rows)``.

    Raises:
        ValueError: If the JSON is invalid or is not a list of objects.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if isinstance(payload, dict):
        for key in ("transactions", "edges", "records", "data"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError(
            "expected a JSON list of transaction objects, or an object holding one under "
            "'transactions', 'edges' or 'records'"
        )
    return _records_to_table(payload)


def _read_graphml(text: str) -> tuple[list[str], list[list[Any]]]:
    """Read a GraphML file whose edges are transactions.

    Edge ``<data>`` elements become columns; ``source`` and ``target`` are the edge
    endpoints unless the data already names them. Parsing uses the standard library on a
    local file the user chose to analyse; DTDs and entities are rejected outright.

    Args:
        text: The decoded file.

    Returns:
        ``(headers, rows)``.

    Raises:
        ValueError: If the XML is invalid, uses a DTD, or has no edges.
    """
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("GraphML files with a DTD or entity declarations are not accepted")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"invalid GraphML: {exc}") from exc

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    key_names: dict[str, str] = {}
    for element in root.iter():
        if local(element.tag) == "key":
            key_names[element.get("id", "")] = element.get("attr.name") or element.get("id", "")

    records: list[dict[str, Any]] = []
    for element in root.iter():
        if local(element.tag) != "edge":
            continue
        record: dict[str, Any] = {"source": element.get("source"), "target": element.get("target")}
        for datum in element:
            if local(datum.tag) == "data":
                name = key_names.get(datum.get("key", ""), datum.get("key", ""))
                record[name] = (datum.text or "").strip()
        records.append(record)
    if not records:
        raise ValueError("the GraphML file contains no <edge> elements")
    return _records_to_table(records)


# ---------------------------------------------------------------- parsing ---


def _map_columns(headers: list[str], report: ValidationReport) -> dict[str, int]:
    """Map file headers onto canonical columns.

    Args:
        headers: Headers as spelled in the file, duplicates preserved.
        report: Receives notices about ignored, duplicate and missing columns.

    Returns:
        Canonical column to header position. May contain the generic ``amount`` and
        ``currency`` keys, which the caller expands.
    """
    mapping: dict[str, int] = {}
    account_positions: list[int] = []
    for position, header in enumerate(headers):
        name = _normalise(header)
        if name == "account":
            account_positions.append(position)
            continue
        canonical = _REVERSE_ALIASES.get(name)
        if canonical is None:
            report.columns_ignored.append(header)
            report.add("info", f"column {header!r} is not used and was ignored", column=header)
            continue
        if canonical == "is_laundering":
            report.columns_ignored.append(header)
            report.add(
                "info",
                f"column {header!r} was ignored: uploaded files are analysed unlabelled, "
                "and a label is never used as a feature or shown as a prediction input",
                column=header,
            )
            continue
        if canonical in mapping:
            report.add(
                "warning",
                f"column {header!r} duplicates {headers[mapping[canonical]]!r}; "
                "the first one is used",
                column=header,
            )
            continue
        mapping[canonical] = position
        report.columns_mapped[canonical] = header

    # The AMLworld header spells both account columns "Account"; position decides.
    for position in account_positions:
        if "src_account" not in mapping:
            mapping["src_account"] = position
            report.columns_mapped["src_account"] = headers[position]
        elif "dst_account" not in mapping:
            mapping["dst_account"] = position
            report.columns_mapped["dst_account"] = headers[position]
        else:
            report.columns_ignored.append(headers[position])
            report.add("warning", f"extra column {headers[position]!r} ignored")
    return mapping


def _expand_generic(mapping: dict[str, int], headers: list[str], report: ValidationReport) -> None:
    """Expand a single ``amount`` / ``currency`` column to both sides, with a notice.

    Args:
        mapping: Mutated in place.
        headers: Headers as spelled in the file.
        report: Receives the notices.
    """
    pairs = (
        ("amount", "amount_received", "amount_paid"),
        ("currency", "receiving_currency", "payment_currency"),
    )
    for generic, received, paid in pairs:
        if generic in mapping:
            for target in (received, paid):
                if target not in mapping:
                    mapping[target] = mapping[generic]
                    report.columns_mapped[target] = headers[mapping[generic]]
            report.add(
                "info",
                f"single {generic!r} column {headers[mapping[generic]]!r} is used for both "
                "the paid and the received side (no conversion is applied)",
            )
            continue
        # Only one side present: mirror it, and say so.
        for present, absent in ((received, paid), (paid, received)):
            if present in mapping and absent not in mapping:
                mapping[absent] = mapping[present]
                report.columns_mapped[absent] = headers[mapping[present]]
                report.add(
                    "warning",
                    f"no {absent.replace('_', ' ')} column; {headers[mapping[present]]!r} is "
                    "used for both sides (no conversion is applied)",
                )


def _parse_timestamp(value: Any) -> datetime:
    """Parse one timestamp cell.

    Args:
        value: The cell.

    Returns:
        A naive datetime. Timezone-aware values are converted to UTC then made naive.

    Raises:
        ValueError: If the cell is empty or matches no accepted layout.
    """
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError("timestamp is empty")
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        for layout in _TIMESTAMP_FORMATS:
            try:
                parsed = datetime.strptime(text, layout)
                break
            except ValueError:
                continue
    if parsed is None:
        raise ValueError(
            f"timestamp {text!r} is not understood; use e.g. 2022/09/01 00:20 or "
            "2022-09-01T00:20:00"
        )
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def _parse_amount(value: Any) -> float:
    """Parse one amount cell.

    Args:
        value: The cell.

    Returns:
        A finite, non-negative float.

    Raises:
        ValueError: If the cell is empty, not a number, not finite or negative.
    """
    if isinstance(value, bool):
        raise ValueError("amount is not a number")
    if isinstance(value, int | float):
        number = float(value)
    else:
        text = str(value).strip().replace(",", "") if value is not None else ""
        if not text:
            raise ValueError("amount is empty")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"amount {text!r} is not a number") from exc
    if not math.isfinite(number):
        raise ValueError("amount is not finite")
    if number < 0:
        raise ValueError(f"amount {number} is negative")
    return number


def _text(value: Any) -> str:
    """Return a stripped string for a cell.

    Args:
        value: The cell.

    Returns:
        The text, empty for None. Integral floats lose their ``.0``.
    """
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def parse_transactions(  # noqa: PLR0911, PLR0912, PLR0915 -- one linear validate-then-build pass; splitting it would scatter the report plumbing
    data: str | bytes | Path,
    *,
    fmt: str | None = None,
    name: str = "",
    skip_invalid_rows: bool = False,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ParsedUpload:
    """Parse and validate a transaction file.

    Args:
        data: File contents (text or bytes), or a path to read.
        fmt: ``"csv"``, ``"json"`` or ``"graphml"``. Detected from ``name`` and the
            content when omitted.
        name: File name, used for format detection and display.
        skip_invalid_rows: Drop bad rows (reported as warnings) instead of failing the
            whole upload.
        max_rows: Reject files with more data rows than this.

    Returns:
        The parse result. ``graph`` is None whenever the report has errors; this function
        never raises on bad content, only on an unreadable path.

    Raises:
        OSError: If ``data`` is a path that cannot be read.
    """
    report = ValidationReport()
    if isinstance(data, Path):
        name = name or data.name
        data = data.read_bytes()
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
    source = name or "upload"

    chosen = fmt or _detect_format(text, name)
    readers = {"csv": _read_csv, "json": _read_json, "graphml": _read_graphml}
    if chosen not in readers:
        report.add("error", f"unknown format {chosen!r}; expected csv, json or graphml")
        return ParsedUpload(None, report, source)
    try:
        headers, rows = readers[chosen](text)
    except ValueError as exc:
        report.add("error", f"could not read the file as {chosen}: {exc}")
        return ParsedUpload(None, report, source)

    report.n_rows_read = len(rows)
    if not rows:
        report.add("error", "the file has a header but no transactions")
        return ParsedUpload(None, report, source)
    if len(rows) > max_rows:
        report.add(
            "error",
            f"{len(rows)} rows exceeds the {max_rows}-row limit for interactive analysis; "
            "filter the file to the accounts and period of interest",
        )
        return ParsedUpload(None, report, source)

    mapping = _map_columns(headers, report)
    _expand_generic(mapping, headers, report)

    required = {
        "timestamp": "Timestamp (also: time, date, datetime)",
        "src_account": "sending account (Account, or: source, from_account, sender)",
        "dst_account": "receiving account (second Account, or: target, to_account, receiver)",
        "amount_received": "Amount Received / Amount Paid / amount",
        "amount_paid": "Amount Paid / Amount Received / amount",
        "receiving_currency": "Receiving Currency / Payment Currency / currency",
        "payment_currency": "Payment Currency / Receiving Currency / currency",
    }
    for key, description in required.items():
        if key not in mapping:
            report.add("error", f"missing required column: {description}")

    has_banks = "src_bank" in mapping and "dst_bank" in mapping
    if ("src_bank" in mapping) != ("dst_bank" in mapping):
        report.add(
            "warning",
            "only one of From Bank / To Bank is present; bank identities are ignored",
        )
        has_banks = False
    if not has_banks:
        report.add(
            "info",
            "no bank columns: accounts are identified by account id alone and no statement "
            "about institutions will be made",
        )
    if "payment_format" not in mapping:
        report.add("info", "no payment-format column: no statement about payment rails is made")
    if not report.ok:
        return ParsedUpload(None, report, source)

    cols: dict[str, list[Any]] = {k: [] for k in _FRAME_SCHEMA}
    accepted = 0
    for number, row in enumerate(rows, start=1):
        problems: list[str] = []

        def cell(key: str, row: list[Any] = row) -> Any:
            position = mapping.get(key)
            return row[position] if position is not None and position < len(row) else None

        entry: dict[str, Any] = {}
        try:
            entry["timestamp"] = _parse_timestamp(cell("timestamp"))
        except ValueError as exc:
            problems.append(str(exc))
        for key in ("amount_received", "amount_paid"):
            try:
                entry[key] = _parse_amount(cell(key))
            except ValueError as exc:
                problems.append(f"{report.columns_mapped[key]}: {exc}")
        for key in ("src_account", "dst_account"):
            value = _text(cell(key))
            if not value:
                problems.append(f"{report.columns_mapped[key]}: account id is empty")
            elif "|" in value:
                problems.append(f"{report.columns_mapped[key]}: account id may not contain '|'")
            entry[key] = value
        for key in ("receiving_currency", "payment_currency"):
            value = _text(cell(key))
            if not value:
                problems.append(f"{report.columns_mapped[key]}: currency is empty")
            entry[key] = value
        for key in ("src_bank", "dst_bank"):
            value = _text(cell(key)) if has_banks else ""
            if has_banks and not value:
                problems.append(f"{report.columns_mapped[key]}: bank is empty")
            elif "|" in value:
                problems.append(f"{report.columns_mapped[key]}: bank may not contain '|'")
            entry[key] = value
        fmt_value = _text(cell("payment_format")) if "payment_format" in mapping else ""
        entry["payment_format"] = fmt_value or None

        if problems:
            for problem in problems:
                report.add("error" if not skip_invalid_rows else "warning", problem, row=number)
            continue
        accepted += 1
        for key in cols:
            cols[key].append(entry.get(key))

    report.n_rows_accepted = accepted
    if skip_invalid_rows and accepted < len(rows):
        report.add("warning", f"{len(rows) - accepted} invalid row(s) were dropped")
    if accepted == 0 and report.ok:
        report.add("error", "no valid transactions remain after validation")
    if not report.ok:
        return ParsedUpload(None, report, source)

    cols["is_laundering"] = [None] * accepted
    frame = pl.DataFrame(cols, schema=_FRAME_SCHEMA)
    digest = hashlib.sha256(
        json.dumps(
            [[str(v) for v in frame.row(i)] for i in range(frame.height)], separators=(",", ":")
        ).encode()
    ).hexdigest()[:12]
    graph = build_account_graph(
        frame,
        graph_id=f"upload-{digest}",
        dataset=UPLOAD_DATASET,
        provenance={
            "source": "user_upload",
            "source_name": source,
            "format": chosen,
            "content_digest": digest,
            "n_rows": accepted,
            "has_bank_identity": has_banks,
        },
    )
    if not has_banks:
        # build_account_graph keys nodes "<bank>|<account>"; with no bank that leaves a
        # leading "|", which would be printed in every narrative.
        strip = pl.col("node_id").str.replace(r"^\|", "")
        graph.nodes = graph.nodes.with_columns(strip).drop("bank")
        graph.edges = graph.edges.with_columns(
            pl.col("src").str.replace(r"^\|", ""), pl.col("dst").str.replace(r"^\|", "")
        )
    # An upload carries no ground truth: say so in the mask, so the fact layer emits
    # sentinels for labels and typology instead of "no illicit counterparties".
    graph.availability = replace(
        AMLWORLD_AVAILABILITY,
        institution_identity=has_banks,
        node_labels=False,
        typology_ground_truth=False,
    )
    return ParsedUpload(graph, report, source)


def load_upload(path: str | Path, **kwargs: Any) -> CanonicalGraph:
    """Parse a file and return its graph, raising on any error.

    Args:
        path: The file.
        **kwargs: Forwarded to :func:`parse_transactions`.

    Returns:
        The canonical graph.

    Raises:
        UploadError: If validation finds an error; the full report is on ``.report``.
        OSError: If the file cannot be read.
    """
    parsed = parse_transactions(Path(path), **kwargs)
    if parsed.graph is None:
        raise UploadError(parsed.report)
    return parsed.graph


# ----------------------------------------------------------------- sample ---

_SAMPLE_HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format"
)


def _sample_rows() -> list[tuple[datetime, str, str, str, str, float, str, float, str, str]]:
    """Build the synthetic sample: a layering case plus ordinary background activity.

    Returns:
        Rows of ``(time, from bank, from account, to bank, to account, received,
        received ccy, paid, paid ccy, format)``, sorted by time. All identifiers are
        synthetic.
    """
    rng = random.Random(20240907)
    day = datetime(2022, 9, 5)
    hub = ("011", "8SYN0001A")
    collector = ("040", "8SYN0C011")
    rows: list[tuple[datetime, str, str, str, str, float, str, float, str, str]] = []

    def add(
        t: datetime,
        src: tuple[str, str],
        dst: tuple[str, str],
        amount: float,
        fmt: str,
        ccy: str = "US Dollar",
        received: float | None = None,
        rccy: str | None = None,
    ) -> None:
        rows.append(
            (
                t,
                src[0],
                src[1],
                dst[0],
                dst[1],
                round(received or amount, 2),
                rccy or ccy,
                round(amount, 2),
                ccy,
                fmt,
            )
        )

    # Three just-under-threshold deposits into the hub.
    for i, minutes in enumerate((0, 41, 95)):
        src = (("020", "8SYN0D01A"), ("021", "8SYN0D02B"), ("020", "8SYN0D03C"))[i]
        add(
            day.replace(hour=8) + timedelta(minutes=minutes),
            src,
            hub,
            rng.uniform(9200, 9900),
            "Wire",
        )
    # Fan-out: the hub disperses to eight fresh accounts within two hours.
    mules = [(("030", "031", "032", "033")[i % 4], f"8SYN0M{i + 1:02d}X") for i in range(8)]
    for i, mule in enumerate(mules):
        add(
            day.replace(hour=10, minute=5) + timedelta(minutes=i * 14),
            hub,
            mule,
            rng.uniform(3100, 3650),
            "ACH",
        )
    # Fan-in: the mules consolidate into one collector over the next hours.
    for i, mule in enumerate(mules):
        add(
            day.replace(hour=13) + timedelta(minutes=i * 47 + rng.randint(0, 20)),
            mule,
            collector,
            rng.uniform(2900, 3400),
            "Wire",
        )
    # The collector moves the pooled funds out the next morning.
    add(day.replace(day=6, hour=9, minute=30), collector, ("050", "8SYN0Z099"), 21500.0, "Wire")

    # Ordinary background activity between unrelated accounts, a few in Euro.
    people = [(("060", "061", "062")[i % 3], f"8SYN0P{i + 1:02d}Q") for i in range(12)]
    for _ in range(26):
        src, dst = rng.sample(people, 2)
        t = day.replace(hour=rng.randint(6, 20), minute=rng.randint(0, 59))
        if rng.random() < _EURO_SHARE:
            amount = rng.uniform(80, 900)
            add(t, src, dst, amount, "Cheque", ccy="Euro")
        else:
            add(t, src, dst, rng.uniform(15, 1800), rng.choice(("ACH", "Credit Card", "Cheque")))
    rows.sort(key=lambda r: r[0])
    return rows


def write_sample_csv(path: str | Path) -> Path:
    """Write a realistic SYNTHETIC sample upload.

    The sample is about 45 transactions: three just-under-threshold deposits into one
    account, a fan-out from it to eight fresh accounts within two hours, a fan-in of those
    accounts into a single collector over the following hours, and a large onward wire the
    next morning, over a background of ordinary activity (a few in Euro). Every identifier
    is synthetic (invariant 8) and the content is a fixed function of nothing but this
    code, so it is reproducible. The focal account to analyse is ``011|8SYN0001A``.

    Args:
        path: Destination, written atomically.

    Returns:
        The path written.

    Raises:
        OSError: If the file cannot be written.
    """
    out = Path(path)
    lines = [_SAMPLE_HEADER]
    for t, fb, fa, tb, ta, received, rccy, paid, pccy, fmt in _sample_rows():
        lines.append(
            f"{t:%Y/%m/%d %H:%M},{fb},{fa},{tb},{ta},{received:.2f},{rccy},{paid:.2f},{pccy},{fmt}"
        )
    with atomic_path(out, suffix=".csv.tmp") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
