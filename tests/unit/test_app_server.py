"""The inference server's HTTP contract, in stub mode (no torch, no GPU)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from g2t_aml.app.generation import RemoteLLMGenerator  # noqa: E402
from g2t_aml.app.pipeline import NullScorer, analyse  # noqa: E402
from g2t_aml.app.protocol import (  # noqa: E402
    GENERATE_PATH,
    PROTOCOL_VERSION,
    SYSTEMS,
    GenerateRequest,
    GenerateResponse,
)
from g2t_aml.app.server import (  # noqa: E402
    StubBackend,
    _compatible_base,
    _tuned_prompt_record,
    _validate_adapter_shapes,
    create_app,
    resolve_checkpoint,
)
from g2t_aml.app.upload import load_upload, write_sample_csv  # noqa: E402

FOCAL = "011|8SYN0001A"


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    graph = load_upload(write_sample_csv(tmp_path_factory.mktemp("up") / "sample.csv"))
    analysis = analyse(graph, FOCAL, scorer=NullScorer("not needed"))
    return RemoteLLMGenerator("http://unused", "S1").build_request(analysis).to_dict()


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(StubBackend()))


def test_health_shape(client):
    data = client.get("/health").json()
    assert data["protocol_version"] == PROTOCOL_VERSION
    assert data["stub"] is True
    assert data["systems_loaded"] == list(SYSTEMS)
    assert {"device", "base_model", "checkpoints"} <= data.keys()
    assert data["load_errors"] == {}


def test_generate_round_trip(client, body):
    reply = client.post(GENERATE_PATH, json=body)
    assert reply.status_code == 200
    parsed = GenerateResponse.from_dict(reply.json())
    assert parsed.narrative.strip()
    assert parsed.system == "S1"
    assert parsed.case_id == body["case_id"]
    assert parsed.error is None
    assert parsed.model_info["stub"] is True
    assert parsed.latency_s >= 0


@pytest.mark.parametrize("system", ["S1", "B7"])
def test_tuned_prompt_rebuilds_facts_without_model_signal(body, system):
    facts = {
        **body["facts"],
        "model_signal": {**body["facts"]["model_signal"], "gnn_risk_score": 0.92},
    }
    request = GenerateRequest.from_dict(
        {**body, "system": system, "facts": facts, "serialised_facts": "caller-supplied prompt"}
    )

    record = _tuned_prompt_record(request)

    assert record["serialised_facts"] == body["serialised_facts"]
    assert "gnn_risk_score=none" in record["serialised_facts"]


def test_checkpoint_base_accepts_d120_mirror_but_not_non_instruct_weights():
    recorded = "meta-llama/Llama-3.1-8B-Instruct"
    assert _compatible_base(recorded, recorded)
    assert _compatible_base(recorded, "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit")
    assert not _compatible_base(recorded, "unsloth/Meta-Llama-3.1-8B-bnb-4bit")


@pytest.mark.parametrize(
    ("actual", "error"),
    [
        ({"q_proj.lora_A.S1.weight": (4, 8)}, r"missing.*lora_B"),
        (
            {"q_proj.lora_A.S1.weight": (8, 4), "q_proj.lora_B.S1.weight": (8, 4)},
            r"shape mismatch.*lora_A",
        ),
        (
            {"q_proj.lora_A.S1.weight": (4, 8), "q_proj.lora_B.B7.weight": (8, 4)},
            r"unexpected.*B7",
        ),
    ],
)
def test_incomplete_or_mis_shaped_adapter_is_rejected(actual, error):
    expected = {"q_proj.lora_A.S1.weight": (4, 8), "q_proj.lora_B.S1.weight": (8, 4)}
    with pytest.raises(ValueError, match=error):
        _validate_adapter_shapes(expected, actual)


def test_unknown_protocol_version_is_400(client, body):
    reply = client.post(GENERATE_PATH, json={**body, "protocol_version": "0.0"})
    assert reply.status_code == 400
    assert "protocol version" in reply.json()["error"]


def test_unknown_system_is_400(client, body):
    reply = client.post(GENERATE_PATH, json={**body, "system": "B99"})
    assert reply.status_code == 400
    assert "unknown system" in reply.json()["error"]


def test_unloaded_system_is_400(body):
    backend = StubBackend()
    backend.systems = ("B7",)
    reply = TestClient(create_app(backend)).post(GENERATE_PATH, json=body)
    assert reply.status_code == 400
    assert "not loaded" in reply.json()["error"]


def test_missing_field_and_bad_cap_are_400(client, body):
    broken = {k: v for k, v in body.items() if k != "facts"}
    assert client.post(GENERATE_PATH, json=broken).status_code == 400
    assert client.post(GENERATE_PATH, json={**body, "max_new_tokens": 0}).status_code == 400


def test_api_key_is_enforced(body):
    secured = TestClient(create_app(StubBackend(), api_key="k"))
    assert secured.post(GENERATE_PATH, json=body).status_code == 401
    ok = secured.post(GENERATE_PATH, json=body, headers={"Authorization": "Bearer k"})
    assert ok.status_code == 200


def test_resolve_checkpoint(tmp_path):
    (tmp_path / "S1_final.pt").write_bytes(b"x")
    (tmp_path / "S1_resume.pt").write_bytes(b"x")
    assert resolve_checkpoint(tmp_path, "S1").name == "S1_final.pt"
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path / "missing", "S1")
