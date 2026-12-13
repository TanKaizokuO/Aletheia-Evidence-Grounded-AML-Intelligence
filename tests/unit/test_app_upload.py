"""The upload parser: good files, bad files, and what the graph it builds says about itself."""

from __future__ import annotations

import json

import polars as pl
import pytest

from g2t_aml.app.upload import (
    UPLOAD_DATASET,
    UploadError,
    load_upload,
    parse_transactions,
    write_sample_csv,
)

GOOD_ALIASES = (
    "source,target,amount,currency,timestamp,type\n"
    "ACCT-000001,ACCT-000002,100.50,US Dollar,2022-09-01T10:00:00,Wire\n"
    "ACCT-000002,ACCT-000003,90.25,US Dollar,2022-09-01 11:30,ACH\n"
    "ACCT-000003,ACCT-000001,5,Euro,2022/09/01 12:45,Cheque\n"
)


def _errors(parsed) -> list[str]:
    return [i.message for i in parsed.report.errors]


def test_sample_round_trips_through_the_parser(tmp_path):
    path = write_sample_csv(tmp_path / "sample.csv")
    parsed = parse_transactions(path)
    assert parsed.report.ok, parsed.report.summary()
    assert parsed.graph is not None
    lines = path.read_text().strip().splitlines()
    assert parsed.report.n_rows_read == parsed.report.n_rows_accepted == len(lines) - 1
    assert 30 <= parsed.graph.num_edges <= 60
    assert parsed.graph.dataset == UPLOAD_DATASET
    assert "011|8SYN0001A" in parsed.graph.nodes["node_id"].to_list()
    # synthetic ids only (invariant 8)
    assert all("SYN" in a or "|" in a for a in parsed.graph.nodes["node_id"].to_list())
    parsed.graph.validate_referential_integrity()


def test_sample_is_byte_reproducible(tmp_path):
    a = write_sample_csv(tmp_path / "a.csv").read_bytes()
    b = write_sample_csv(tmp_path / "b.csv").read_bytes()
    assert a == b


def test_an_upload_carries_no_labels_and_says_so_in_its_mask(tmp_path):
    graph = load_upload(write_sample_csv(tmp_path / "s.csv"))
    assert graph.edges["is_laundering"].null_count() == graph.num_edges
    assert graph.availability.node_labels is False
    assert graph.availability.typology_ground_truth is False
    assert graph.label is None and graph.typology is None


def test_is_laundering_is_read_and_discarded(repo_root):
    # The real AMLworld fixture has the two-"Account" header and an Is Laundering column.
    parsed = parse_transactions(repo_root / "tests/fixtures/amlworld/HI-Small_Trans.csv")
    assert parsed.report.ok, [i.message for i in parsed.report.errors][:3]
    assert "Is Laundering" in parsed.report.columns_ignored
    assert parsed.report.columns_mapped["src_account"] == "Account"
    assert parsed.report.columns_mapped["dst_account"] == "Account"
    assert parsed.graph is not None
    assert parsed.graph.edges["is_laundering"].null_count() == parsed.graph.num_edges
    assert parsed.graph.availability.institution_identity is True


def test_friendly_aliases_without_banks(tmp_path):
    parsed = parse_transactions(GOOD_ALIASES, name="t.csv")
    assert parsed.report.ok, _errors(parsed)
    graph = parsed.graph
    assert sorted(graph.nodes["node_id"].to_list()) == ["ACCT-000001", "ACCT-000002", "ACCT-000003"]
    assert "bank" not in graph.nodes.columns
    assert graph.availability.institution_identity is False
    # one amount column feeds both sides, loudly
    assert parsed.report.columns_mapped["amount_received"] == "amount"
    assert any("no conversion" in i.message for i in parsed.report.issues)
    assert graph.edges["payment_format"].to_list() == ["Wire", "ACH", "Cheque"]


def test_json_list_and_wrapped_object():
    records = [
        {
            "source": "A1",
            "target": "B1",
            "amount": 10,
            "currency": "US Dollar",
            "timestamp": "2022-09-01 10:00",
        },
        {
            "source": "B1",
            "target": "C1",
            "amount": 9.5,
            "currency": "US Dollar",
            "timestamp": "2022-09-01 11:00",
        },
    ]
    bare = parse_transactions(json.dumps(records), name="x.json")
    wrapped = parse_transactions(json.dumps({"transactions": records}))
    assert bare.report.ok and wrapped.report.ok
    assert bare.graph.num_edges == wrapped.graph.num_edges == 2
    assert bare.graph.edges["payment_format"].null_count() == 2  # absent, not invented


def test_graphml():
    xml = """<?xml version="1.0"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="d0" for="edge" attr.name="amount" attr.type="double"/>
  <key id="d1" for="edge" attr.name="currency" attr.type="string"/>
  <key id="d2" for="edge" attr.name="timestamp" attr.type="string"/>
  <graph edgedefault="directed">
    <node id="A1"/><node id="B1"/>
    <edge source="A1" target="B1"><data key="d0">12.5</data><data key="d1">Euro</data>
      <data key="d2">2022-09-01T10:00:00</data></edge>
  </graph>
</graphml>"""
    parsed = parse_transactions(xml, name="g.graphml")
    assert parsed.report.ok, _errors(parsed)
    assert parsed.graph.edges["payment_currency"].to_list() == ["Euro"]


def test_graphml_with_a_dtd_is_refused():
    parsed = parse_transactions('<!DOCTYPE x [<!ENTITY a "b">]><graphml/>', name="g.graphml")
    assert parsed.graph is None
    assert "DTD" in _errors(parsed)[0]


def test_every_missing_column_is_reported_not_just_the_first():
    parsed = parse_transactions("foo,bar\n1,2\n", name="bad.csv")
    assert parsed.graph is None
    joined = " ".join(_errors(parsed))
    for needle in ("Timestamp", "sending account", "receiving account", "Amount", "currency"):
        assert needle in joined, needle


def test_every_bad_row_is_reported_with_its_row_number():
    text = (
        "source,target,amount,currency,timestamp\n"
        "A1,B1,10,US Dollar,2022-09-01 10:00\n"
        "A1,B1,-5,US Dollar,2022-09-01 10:00\n"
        "A1,,10,US Dollar,2022-09-01 10:00\n"
        "A1,B1,ten,US Dollar,not a date\n"
        "A|1,B1,10,US Dollar,2022-09-01 10:00\n"
        "A1,B1,10,,2022-09-01 10:00\n"
    )
    parsed = parse_transactions(text, name="bad.csv")
    assert parsed.graph is None
    rows = {i.row for i in parsed.report.errors}
    assert rows == {2, 3, 4, 5, 6}
    messages = " ".join(_errors(parsed))
    assert "negative" in messages and "empty" in messages and "not a number" in messages
    assert "not understood" in messages and "'|'" in messages
    assert parsed.report.n_rows_accepted == 1


def test_skip_invalid_rows_drops_them_and_says_so():
    text = (
        "source,target,amount,currency,timestamp\n"
        "A1,B1,10,US Dollar,2022-09-01 10:00\n"
        "A1,B1,-5,US Dollar,2022-09-01 10:00\n"
    )
    parsed = parse_transactions(text, skip_invalid_rows=True)
    assert parsed.report.ok
    assert parsed.graph.num_edges == 1
    assert any("dropped" in w.message for w in parsed.report.warnings)


@pytest.mark.parametrize(
    ("payload", "needle"),
    [
        ("", "empty"),
        ("source,target,amount,currency,timestamp\n", "no transactions"),
        ("{not json", "invalid JSON"),
        ('{"hello": 1}', "expected a JSON list"),
        ("<graphml></graphml>", "no <edge>"),
    ],
)
def test_degenerate_files_fail_with_a_clear_message(payload, needle):
    fmt = "json" if payload.startswith("{") else ("graphml" if payload.startswith("<") else None)
    parsed = parse_transactions(payload, fmt=fmt)
    assert parsed.graph is None
    assert needle in " ".join(_errors(parsed))


def test_row_limit_and_unknown_format():
    big = parse_transactions(GOOD_ALIASES, max_rows=2)
    assert big.graph is None and "limit" in _errors(big)[0]
    assert "unknown format" in _errors(parse_transactions(GOOD_ALIASES, fmt="xlsx"))[0]


def test_load_upload_raises_with_the_full_report(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(UploadError) as info:
        load_upload(path)
    assert not info.value.report.ok
    assert len(info.value.report.errors) >= 4


def test_report_serialises():
    parsed = parse_transactions("foo\n1\n")
    json.dumps(parsed.to_dict())
    assert parsed.to_dict()["graph"] is None


def test_no_bank_ids_keep_accounts_unprefixed():
    graph = parse_transactions(GOOD_ALIASES).graph
    assert not any("|" in n for n in graph.nodes["node_id"].to_list())
    assert isinstance(graph.edges["timestamp"].dtype, pl.Datetime)
