"""Adapt a caller-supplied ``(system, user) -> (text, model_served)`` function to a Teacher.

The repository has no API credentials and must not know how model calls are served. The
caller passes a stateless function; this module wraps it as the Phase 5 transport so the
response cache, retry policy, budget guard, cost tracker and error log all stay wired.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from g2t_aml.corpus.silver.api_client import (
    APITeacher,
    BudgetGuard,
    CostTracker,
    ErrorLog,
    PermanentAPIError,
    ResponseCache,
    TeacherResponse,
    TeacherSpec,
    TransientAPIError,
)
from g2t_aml.corpus.silver.prompts import RenderedPrompt

__all__ = ["CallFn", "build_external_teacher", "callable_backend"]

#: ``(system, user) -> (text, model_served)``. Must be thread-safe.
CallFn = Callable[[str, str], tuple[str, str]]

#: Prices are zero, so spend is untracked in dollars and no cap can bind.
_UNBOUND_CAP_USD = 1.0e12


def callable_backend(
    call: CallFn, *, expected_model: str
) -> Callable[[TeacherSpec, RenderedPrompt], TeacherResponse]:
    """Wrap a call function as an ``APITeacher`` transport.

    Token counts are not reported by the call function and are left 0; they are never
    estimated, so any cost derived from them is exactly zero rather than a guess.

    Args:
        call: The stateless model call, returning ``(text, model_served)``.
        expected_model: Substring that ``model_served`` must contain.

    Returns:
        A backend ``(spec, prompt) -> TeacherResponse``.

    Raises:
        TransientAPIError: (from the returned backend) If ``call`` raises or returns
            empty text.
        PermanentAPIError: (from the returned backend) If the served model does not
            contain ``expected_model``; a silent substitution would put the wrong model's
            name on every row.
    """

    def backend(_spec: TeacherSpec, prompt: RenderedPrompt) -> TeacherResponse:
        started = time.monotonic()
        try:
            text, model_served = call(prompt.system, prompt.user)
        except Exception as exc:  # the retry policy only understands TeacherError
            raise TransientAPIError(f"external call failed: {exc!r}") from exc
        latency = time.monotonic() - started
        if expected_model not in str(model_served):
            raise PermanentAPIError(
                f"requested {expected_model!r} but the call was served by {model_served!r}"
            )
        stripped = str(text).strip()
        if not stripped:
            raise TransientAPIError("external call returned empty text")
        return TeacherResponse(text=stripped, model_served=str(model_served), latency_s=latency)

    return backend


def build_external_teacher(
    *,
    key: str,
    family: str,
    model: str,
    call: CallFn,
    cache_dir: Path,
    error_log: Path,
    provider: str = "external_callable",
) -> APITeacher:
    """Build an ``APITeacher`` whose transport is a caller-supplied function.

    Args:
        key: Teacher key for provenance and the cache.
        family: ``"frontier"`` or ``"open_weights"``.
        model: Model id; also the substring ``model_served`` must contain.
        call: The stateless model call.
        cache_dir: Response cache directory.
        error_log: Error log JSONL path.
        provider: Provider label recorded in provenance.

    Returns:
        The teacher, with cache, retry, tracker and an unbinding budget guard.
    """
    spec = TeacherSpec(
        key=key,
        family=family,
        provider=provider,
        model=model,
        supports_sampling=False,
        temperature=None,
        top_p=None,
        seed=None,
        thinking=None,
        api_key_env="",
        price_in_per_mtok=0.0,
        price_out_per_mtok=0.0,
        price_cache_read_per_mtok=0.0,
    )
    tracker = CostTracker()
    return APITeacher(
        spec,
        cache=ResponseCache(Path(cache_dir)),
        tracker=tracker,
        budget=BudgetGuard(_UNBOUND_CAP_USD, tracker),
        errors=ErrorLog(Path(error_log)),
        backend=callable_backend(call, expected_model=model),
    )
