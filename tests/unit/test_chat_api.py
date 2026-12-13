"""Offline coverage of the chat investigation workflow."""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from g2t_aml.app.chat_api import create_chat_app
from g2t_aml.app.pipeline import AppPaths, CaseSummary, analyse
from g2t_aml.app.upload import load_upload, write_sample_csv


@pytest.fixture
def client(tmp_path):
    paths = AppPaths(tmp_path, tmp_path, tmp_path, tmp_path)
    return TestClient(create_chat_app(paths, url="http://127.0.0.1:9"))


def test_upload_analysis_template_and_bundle(client, tmp_path):
    sid = client.post("/api/sessions").json()["session_id"]
    base = f"/api/sessions/{sid}"
    assert client.post(base + "/analyse", json={"account": "unknown"}).status_code == 400
    assert (
        client.post(
            base + "/upload", files={"file": ("bad.csv", b"not,a,transaction\n")}
        ).status_code
        == 400
    )
    sample = write_sample_csv(tmp_path / "sample.csv")
    response = client.post(base + "/upload", files={"file": (sample.name, sample.read_bytes())})
    assert response.status_code == 200, response.text
    account = response.json()["accounts"][0]["account"]
    response = client.post(base + "/analyse", json={"account": account})
    assert response.status_code == 200, response.text
    response = client.post(base + "/generate", json={"method": "S1"})
    assert response.status_code == 400
    assert "unreachable" in response.json()["detail"]
    response = client.post(base + "/generate", json={"method": "Template"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["narrative"]["text"]
    assert result["verification"]["n_claims"] > 0
    assert result["verification"]["n_contradicted"] == 0
    assert result["fallback"] is False
    assert client.get(base + "/verification").json() == result["verification"]
    assert client.get(base + "/graph").status_code == 200
    response = client.get(base + "/bundle")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"sar.txt", "claims.csv", "investigation.json"}
        assert result["narrative"]["text"] in archive.read("sar.txt").decode()


def test_unreachable_server_uses_only_eligible_precomputed_output(tmp_path, monkeypatch):
    graph = load_upload(write_sample_csv(tmp_path / "sample.csv"))
    account = "011|8SYN0001A"
    analysis = analyse(graph, account, source="dataset")
    case = CaseSummary(analysis.case_id, account, "suspicious", None, 1, 1)
    cache = tmp_path / "demo" / "precomputed.jsonl"
    cache.parent.mkdir()
    cache.write_text(
        json.dumps({"case_id": analysis.case_id, "system": "S1", "text": "A draft."}) + "\n"
    )
    monkeypatch.setattr("g2t_aml.app.chat_api.test_cases", lambda *args: [case])
    monkeypatch.setattr("g2t_aml.app.chat_api.load_dataset_case", lambda *args, **kwargs: analysis)
    paths = AppPaths(tmp_path, tmp_path, tmp_path, tmp_path, artifacts_dir=tmp_path)
    client = TestClient(create_chat_app(paths, url="http://127.0.0.1:9"))
    sid = client.post("/api/sessions").json()["session_id"]
    base = f"/api/sessions/{sid}"
    assert client.post(base + "/analyse", json={"case_id": case.case_id}).status_code == 200
    response = client.post(base + "/generate", json={"method": "S1"})
    assert response.status_code == 200, response.text
    assert response.json()["fallback"] is True
    assert response.json()["narrative"]["method"] == "precomputed"
    assert response.json()["narrative"]["text"] == "A draft."
