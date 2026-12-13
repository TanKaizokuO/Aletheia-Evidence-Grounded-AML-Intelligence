"""Generators and the wire protocol: a mocked inference server and a precomputed cache."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from g2t_aml.app.generation import PrecomputedGenerator, RemoteLLMGenerator, generate
from g2t_aml.app.pipeline import analyse, verify
from g2t_aml.app.protocol import (
    GENERATE_PATH,
    PROTOCOL_VERSION,
    GenerateRequest,
    GenerateResponse,
    ProtocolError,
    case_from_payload,
    case_to_payload,
)
from g2t_aml.app.results import Narrative, ScoreResult
from g2t_aml.app.upload import load_upload, write_sample_csv
from g2t_aml.corpus.factsio import load_case_facts

FOCAL = "011|8SYN0001A"


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    return load_upload(write_sample_csv(tmp_path_factory.mktemp("up") / "sample.csv"))


@pytest.fixture(scope="module")
def analysis(graph):
    class Scorer:
        name = "fixed"

        def score(self, case, seed_node):
            return ScoreResult(score=0.9, model_version="t")

    return analyse(graph, FOCAL, scorer=Scorer())


class _Server:
    """A throwaway inference server. ``behaviour`` decides the reply."""

    def __init__(self, behaviour):
        outer = self
        self.requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(
                    {"path": self.path, "body": body, "auth": self.headers.get("Authorization")}
                )
                status, payload = behaviour(body)
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def _ok(body):
    request = GenerateRequest.from_dict(body)
    return 200, GenerateResponse(
        narrative=f"Narrative from {request.system} for {request.case_id}.",
        latency_s=1.25,
        model_info={"base": "llama-3.1-8b", "adapter": "s1"},
        system=request.system,
        case_id=request.case_id,
    ).to_dict()


# ------------------------------------------------------------------ protocol ---


def test_case_payload_round_trips_and_is_json(analysis):
    payload = json.loads(json.dumps(case_to_payload(analysis.case, seed_node=FOCAL)))
    rebuilt = case_from_payload(payload)
    assert rebuilt.graph_id == analysis.case.graph_id
    assert rebuilt.availability == analysis.case.availability
    assert rebuilt.edges.columns == analysis.case.edges.columns
    assert rebuilt.edges["timestamp"].dtype == analysis.case.edges["timestamp"].dtype
    assert rebuilt.edges["amount_paid"].to_list() == analysis.case.edges["amount_paid"].to_list()
    assert rebuilt.nodes["node_id"].to_list() == analysis.case.nodes["node_id"].to_list()
    assert rebuilt.edges["is_laundering"].null_count() == rebuilt.num_edges


def test_request_and_response_round_trip():
    request = GenerateRequest(
        system="B7",
        case_id="c",
        case={"a": 1},
        facts={"b": 2},
        serialised_facts="x",
        max_new_tokens=200,
    )
    assert GenerateRequest.from_dict(request.to_dict()) == request
    response = GenerateResponse(narrative="n", latency_s=0.5, model_info={"k": 1}, system="B7")
    assert GenerateResponse.from_dict(response.to_dict()) == response


def test_protocol_refuses_bad_input():
    with pytest.raises(ProtocolError, match="unknown system"):
        GenerateRequest(system="S9", case_id="c", case={}, facts={})
    body = GenerateRequest(system="S1", case_id="c", case={}, facts={}).to_dict()
    with pytest.raises(ProtocolError, match="version"):
        GenerateRequest.from_dict({**body, "protocol_version": "0.0"})
    with pytest.raises(ProtocolError, match="missing"):
        GenerateRequest.from_dict({"protocol_version": PROTOCOL_VERSION, "system": "S1"})
    with pytest.raises(ProtocolError, match="missing"):
        GenerateResponse.from_dict({"narrative": "x"})
    with pytest.raises(ProtocolError, match="missing"):
        case_from_payload({})


# -------------------------------------------------------------------- remote ---


def test_remote_generator_posts_the_protocol_and_parses_the_reply(analysis):
    with _Server(_ok) as server:
        narrative = RemoteLLMGenerator(
            server.url + "/", "S1", api_key="k", max_new_tokens=300
        ).generate(analysis)
    assert narrative.error is None
    assert narrative.text == f"Narrative from S1 for {analysis.case_id}."
    assert narrative.method == "remote_llm" and narrative.system == "S1"
    assert narrative.precomputed is False
    assert narrative.latency_s == 1.25
    assert narrative.model_info["adapter"] == "s1" and "round_trip_s" in narrative.model_info

    (seen,) = server.requests
    assert seen["path"] == GENERATE_PATH and seen["auth"] == "Bearer k"
    request = GenerateRequest.from_dict(seen["body"])
    assert request.max_new_tokens == 300
    # the server can rebuild both halves of the input from the request alone
    case = case_from_payload(request.case)
    assert case.num_edges == analysis.case.num_edges
    facts = load_case_facts(request.facts)
    assert facts.case_id == analysis.facts.case_id


def test_the_request_never_carries_the_encoders_own_score(analysis):
    assert analysis.facts.model_signal.gnn_risk_score == 0.9  # the UI record has it ...
    request = RemoteLLMGenerator("http://unused", "B7").build_request(analysis)
    assert (
        request.facts["model_signal"]["gnn_risk_score"] is None
    )  # ... the baseline's input does not
    assert "gnn_risk_score=none" in request.serialised_facts  # D-063


def test_a_remote_narrative_can_be_verified(analysis):
    from g2t_aml.app.generation import TemplateGenerator

    text = TemplateGenerator().generate(analysis).text

    def echo(body):
        return 200, GenerateResponse(narrative=text, latency_s=0.1, system="S1").to_dict()

    with _Server(echo) as server:
        narrative = generate(analysis, RemoteLLMGenerator(server.url, "S1"))
    assert verify(analysis, narrative).zhr == 1


@pytest.mark.parametrize(
    ("behaviour", "needle"),
    [
        (lambda b: (500, {"detail": "CUDA out of memory"}), "HTTP 500"),
        (lambda b: (200, b"<html>not json</html>"), "invalid response"),
        (lambda b: (200, {"latency_s": 1.0}), "invalid response"),
        (
            lambda b: (200, GenerateResponse("", 0.1, error="adapter not loaded").to_dict()),
            "adapter not loaded",
        ),
        (lambda b: (200, GenerateResponse("   ", 0.1).to_dict()), "empty narrative"),
    ],
)
def test_server_failures_become_an_error_narrative_not_an_exception(analysis, behaviour, needle):
    with _Server(behaviour) as server:
        narrative = RemoteLLMGenerator(server.url, "S1").generate(analysis)
    assert narrative.text == "" and narrative.error and needle in narrative.error


def test_an_unreachable_server_is_reported(analysis):
    narrative = RemoteLLMGenerator("http://127.0.0.1:9", "S1", timeout_s=1).generate(analysis)
    assert narrative.text == "" and "could not reach" in narrative.error


def test_a_mistyped_system_fails_at_construction():
    with pytest.raises(ProtocolError):
        RemoteLLMGenerator("http://x", "S9")


# --------------------------------------------------------------- precomputed ---


def test_precomputed_hits_are_flagged(analysis, tmp_path):
    cache = tmp_path / "cache.jsonl"
    rows = [
        {
            "case_id": analysis.case_id,
            "system": "S1",
            "texts": ["First.", "Second."],
            "latency_s": 2.5,
            "model_info": {"seed": 42},
        },
        {"case_id": analysis.case_id, "system": "B7", "narrative": "From B7."},
        {"case_id": analysis.case_id, "system": "S1", "narrative": "Duplicate, ignored."},
    ]
    cache.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    generator = PrecomputedGenerator(cache, "S1")
    assert generator.has(analysis.case_id) and not generator.has("other-case")
    narrative = generator.generate(analysis)
    assert narrative.precomputed is True and narrative.method == "precomputed"
    assert narrative.text == "First." and narrative.system == "S1"
    assert narrative.latency_s == 2.5 and narrative.model_info == {"seed": 42}
    assert narrative.to_dict()["precomputed"] is True
    assert generate(analysis, PrecomputedGenerator(cache, "B7")).text == "From B7."


def test_precomputed_misses_report_instead_of_inventing(analysis, tmp_path):
    cache = tmp_path / "cache.jsonl"
    cache.write_text(json.dumps({"case_id": "other", "system": "S1", "narrative": "x"}) + "\n")
    miss = PrecomputedGenerator(cache, "S1").generate(analysis)
    assert miss.text == "" and miss.precomputed is True and "no precomputed S1" in miss.error
    absent = PrecomputedGenerator(tmp_path / "nope.jsonl", "S1")
    assert not absent.has("x")
    assert "no precomputed cache" in absent.generate(analysis).error


def test_generate_dispatches_through_a_registry(analysis, tmp_path):
    cache = tmp_path / "c.jsonl"
    cache.write_text(
        json.dumps({"case_id": analysis.case_id, "system": "S1", "narrative": "Hi."}) + "\n"
    )
    registry = {"S1": PrecomputedGenerator(cache, "S1")}
    assert generate(analysis, "S1", generators=registry).text == "Hi."
    assert isinstance(generate(analysis, "template"), Narrative)
