"""Method A/B agreement driver, exercised end to end against a scripted teacher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.factories import as_laundering_stream, fan_out_case

from g2t_aml.corpus.silver.api_client import ScriptedTeacher, TeacherSpec, TransientAPIError
from g2t_aml.experiments.external.method_b import run_method_b_agreement
from g2t_aml.facts.extractor import extract_facts
from g2t_aml.facts.schema import facts_to_dict

NARRATIVE = "The account sent funds to 9 counterparties."


def _row(case_id: str, split: str = "test") -> dict:
    facts = extract_facts(as_laundering_stream(fan_out_case(width=9), "fan_out"))
    payload = facts_to_dict(facts)
    payload["case_id"] = case_id
    return {
        "case_id": case_id,
        "split": split,
        "target_narrative": NARRATIVE,
        "target_slots": [],
        "generator": {"family": "test", "variant": 0},
        "facts": payload,
    }


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    path = tmp_path / "bronze.jsonl"
    rows = [_row("case-a"), _row("case-b"), _row("case-z", split="train")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _teacher(fail_case: str | None = None) -> ScriptedTeacher:
    responses = {
        "decompose": json.dumps(
            {
                "claims": [
                    {
                        "text": NARRATIVE,
                        "evidence": "sent funds to 9 counterparties",
                        "type": "numeric",
                    }
                ]
            }
        ),
        "entail": json.dumps({"verdicts": [{"index": 0, "verdict": "supported"}]}),
    }

    def respond(_prompt, case_id, kind, _attempt):
        if case_id == fail_case:
            raise TransientAPIError("overloaded")
        return responses[kind]

    return ScriptedTeacher(
        TeacherSpec(key="t", family="frontier", provider="scripted", model="m"), respond
    )


def test_writes_per_system_and_pooled_agreement(tmp_path: Path, corpus: Path):
    out = tmp_path / "run"
    gens = tmp_path / "gens.jsonl"
    gens.write_text(
        "".join(
            json.dumps({"case_id": c, "narrative": NARRATIVE}) + "\n" for c in ("case-a", "case-b")
        )
    )
    summary = run_method_b_agreement(
        _teacher(),
        {"B1": None, "B3": gens},
        corpus_path=corpus,
        out_dir=out,
        limit=10,
        max_workers=2,
    )
    agreement = json.loads((out / "agreement.json").read_text())
    assert set(agreement["per_system"]) == {"B1", "B3"}
    assert agreement["pooled"]["n_cases"] == 4
    assert agreement["per_system"]["B1"]["n_cases"] == 2  # the train case is off the slice
    assert summary.n_scored == {"B1": 2, "B3": 2}
    assert (out / "run_context.json").is_file() and (out / "summary.json").is_file()
    claims = [json.loads(line) for line in (out / "method_b_claims.jsonl").read_text().splitlines()]
    assert len(claims) == 4 and claims[0]["claims"][0]["verdict"] == "supported"
    assert (out / "errors.jsonl").read_text() == ""


def test_a_failed_teacher_call_is_logged_and_counted(tmp_path: Path, corpus: Path):
    out = tmp_path / "run"
    summary = run_method_b_agreement(
        _teacher(fail_case="case-b"),
        {"B1": None},
        corpus_path=corpus,
        out_dir=out,
        limit=10,
        max_workers=1,
    )
    errors = [json.loads(line) for line in (out / "errors.jsonl").read_text().splitlines()]
    assert [(e["system"], e["case_id"]) for e in errors] == [("B1", "case-b")]
    assert summary.n_failed == {"B1": 1}
    assert summary.n_scored == {"B1": 1}


def test_a_populated_out_dir_is_refused(tmp_path: Path, corpus: Path):
    out = tmp_path / "run"
    run_method_b_agreement(_teacher(), {"B1": None}, corpus_path=corpus, out_dir=out, limit=1)
    with pytest.raises(FileExistsError):
        run_method_b_agreement(_teacher(), {"B1": None}, corpus_path=corpus, out_dir=out, limit=1)
