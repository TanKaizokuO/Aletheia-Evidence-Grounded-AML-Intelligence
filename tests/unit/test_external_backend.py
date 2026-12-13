"""The external-callable backend: error mapping, substitution guard and caching."""

from __future__ import annotations

from pathlib import Path

import pytest

from g2t_aml.corpus.silver.api_client import (
    PermanentAPIError,
    RetryPolicy,
    TeacherSpec,
    TransientAPIError,
)
from g2t_aml.corpus.silver.prompts import RenderedPrompt
from g2t_aml.experiments.external.backend import build_external_teacher, callable_backend

MODEL = "model-alpha"


def _prompt(user: str = "describe case X") -> RenderedPrompt:
    return RenderedPrompt(
        template_name="t",
        prompt_hash="ph",
        system="be brief",
        user=user,
        rendered_hash=f"rh-{user}",
    )


def _spec() -> TeacherSpec:
    return TeacherSpec(key="k", family="frontier", provider="external_callable", model=MODEL)


def test_happy_path_strips_text_and_records_model_served() -> None:
    backend = callable_backend(lambda s, u: (f"  {s}|{u}\n", f"{MODEL}-2026"), expected_model=MODEL)
    response = backend(_spec(), _prompt())
    assert response.text == "be brief|describe case X"
    assert response.model_served == f"{MODEL}-2026"
    assert response.input_tokens == 0 and response.output_tokens == 0


def test_exception_in_call_is_transient() -> None:
    def boom(system: str, user: str) -> tuple[str, str]:
        raise ConnectionError("down")

    with pytest.raises(TransientAPIError):
        callable_backend(boom, expected_model=MODEL)(_spec(), _prompt())


def test_empty_text_is_transient() -> None:
    with pytest.raises(TransientAPIError):
        callable_backend(lambda s, u: ("  ", MODEL), expected_model=MODEL)(_spec(), _prompt())


def test_model_substitution_is_permanent(tmp_path: Path) -> None:
    teacher = build_external_teacher(
        key="k",
        family="frontier",
        model=MODEL,
        call=lambda s, u: ("text", "some-other-model"),
        cache_dir=tmp_path / "cache",
        error_log=tmp_path / "errors.jsonl",
    )
    with pytest.raises(PermanentAPIError):
        teacher.complete(_prompt(), case_id="c1", kind="baseline")


def test_second_identical_complete_is_served_from_cache(tmp_path: Path) -> None:
    calls: list[str] = []

    def call(system: str, user: str) -> tuple[str, str]:
        calls.append(user)
        return "narrative", MODEL

    teacher = build_external_teacher(
        key="k",
        family="frontier",
        model=MODEL,
        call=call,
        cache_dir=tmp_path / "cache",
        error_log=tmp_path / "errors.jsonl",
    )
    teacher.retry = RetryPolicy(max_attempts=1)
    first = teacher.complete(_prompt(), case_id="c1", kind="baseline")
    second = teacher.complete(_prompt(), case_id="c1", kind="baseline")
    assert first.from_cache is False
    assert second.from_cache is True
    assert second.text == "narrative"
    assert len(calls) == 1
