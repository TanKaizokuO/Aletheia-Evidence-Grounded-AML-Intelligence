"""Narrative generators: the local template, a remote GPU server, and a precomputed cache.

All three satisfy :class:`~g2t_aml.app.results.Generator` and return a
:class:`~g2t_aml.app.results.Narrative`. A failure is a ``Narrative`` with empty text and
``error`` set -- a UI shows it -- and never an exception that takes the page down.

The template generator is the Bronze renderer: faithful by construction, which is why it is
the floor every learned system is measured against. The remote generator sends the case,
the fact record and the serialised facts to ``POST /generate`` (see
:mod:`g2t_aml.app.protocol`); the request carries the record *without* the encoder's own
score, because the baselines were trained on records without one and serialising the score
into the no-encoder arm would stop it being one (D-063).
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from g2t_aml.app.protocol import (
    GENERATE_PATH,
    GenerateRequest,
    GenerateResponse,
    ProtocolError,
    case_to_payload,
)
from g2t_aml.app.results import Analysis, Generator, Narrative
from g2t_aml.corpus.bronze.renderer import RenderError, render_bronze, select_family
from g2t_aml.corpus.bronze.templates import FAMILIES, Family, Segment
from g2t_aml.corpus.record import BronzeNarrative
from g2t_aml.facts.schema import CaseFacts, ModelSignal, Unavailable, facts_to_dict
from g2t_aml.facts.serialiser import serialise_facts

__all__ = [
    "PrecomputedGenerator",
    "RemoteLLMGenerator",
    "TemplateGenerator",
    "generate",
    "render_template",
]

_FAMILY_LOCK = threading.Lock()

#: Typology sentences for a case whose typology was inferred from structure. The stock
#: Bronze sentences say "the source data labels this case as ...", which would be false for
#: an upload: it carries no ground truth, and the fact record says ``source="inferred"``.
#: Each carries one of the hedges the checker *requires* of an inferred typology
#: (``hedging.required_for_inferred``); without one the claim is H5 even when it is right.
_INFERRED_TYPOLOGY_PHRASINGS: tuple[str, ...] = (
    "The structure appears consistent with a {typology.label:typology} pattern, inferred "
    "from the transactions themselves rather than from any supplied label.",
    "On structure alone the case structurally resembles a {typology.label:typology} "
    "pattern; no ground-truth label was supplied.",
    "Read from the transaction graph, the activity appears consistent with a "
    "{typology.label:typology} pattern, which is an inference and not a recorded label.",
    "The activity structurally resembles a {typology.label:typology} pattern; this is "
    "derived from its shape and not from any label in the data.",
    "No label was supplied, but the shape of the activity appears consistent with a "
    "{typology.label:typology} pattern.",
)

_STRUCTURE_ONLY_SECTION: tuple[Segment, ...] = (
    Segment(
        "The {structure.n_nodes:count} accounts in scope connect at density "
        "{structure.density:density}, and no laundering typology is asserted from the "
        "data supplied.",
        required=True,
    ),
)

#: What an unlabelled amount-and-clock-bearing record must carry. ``node_labels`` is left
#: out on purpose: that is the flag the stock families demand and an upload cannot meet.
_UNLABELLED_MASK = ("monetary_amounts", "absolute_timestamps")


def _derive_unlabelled(base: Family) -> Family:
    """Derive a label-free variant of a stock Bronze family.

    The stock amount-bearing families cite ground-truth labels and require
    ``node_labels``. This keeps the family's own structural sentence, swaps the "source
    data labels this case" sentence for one that says the typology is inferred, and drops
    the label requirement. Subject, activity and basis pools are shared unchanged; their
    label slots are optional segments and fall away when the labels block is absent.

    Args:
        base: A stock family from :data:`g2t_aml.corpus.bronze.templates.FAMILIES`.

    Returns:
        The derived family, keyed ``<base>_unlabelled``.
    """
    if base.typologies:
        sections = tuple(
            (
                section[0],
                Segment(
                    _INFERRED_TYPOLOGY_PHRASINGS[i % len(_INFERRED_TYPOLOGY_PHRASINGS)],
                    required=True,
                ),
            )
            for i, section in enumerate(base.pattern_sections)
        )
    else:
        sections = (_STRUCTURE_ONLY_SECTION,)
    return dataclasses.replace(
        base,
        key=f"{base.key}_unlabelled",
        requires_mask=_UNLABELLED_MASK,
        pattern_sections=sections,
        description=f"{base.description} (unlabelled upload: typology inferred, no labels cited)",
    )


def render_template(facts: CaseFacts) -> BronzeNarrative:
    """Render the Bronze narrative for a record, labelled or not.

    A record with per-transaction labels (an AMLworld case) goes straight to
    :func:`~g2t_aml.corpus.bronze.renderer.render_bronze`. A record without them (an
    upload) cannot: every stock family that carries amounts and times also cites labels.
    For that case the renderer is given a *view* of the record whose labels block is a
    case-level sentinel (so label slots simply do not fill) and a label-free family
    derived by :func:`_derive_unlabelled`. The returned slots still resolve against the
    original record, which has the same values in every other block.

    Args:
        facts: The fact record.

    Returns:
        The narrative with its slot alignment.

    Raises:
        RenderError: If the renderer cannot describe the record.
    """
    if not isinstance(facts.labels, Unavailable) or not facts.availability.monetary_amounts:
        return render_bronze(facts)
    view = dataclasses.replace(
        facts,
        availability=dataclasses.replace(facts.availability, node_labels=True),
        labels=Unavailable("labels_not_supplied_by_the_uploaded_file"),
    )
    base = FAMILIES[select_family(view)]
    if not base.requires_mask:  # topology_only, which an amount-bearing upload never selects
        return render_bronze(view)
    derived = _derive_unlabelled(base)
    with _FAMILY_LOCK:
        FAMILIES[derived.key] = derived
        try:
            return render_bronze(view, family=derived.key)
        finally:
            FAMILIES.pop(derived.key, None)


class TemplateGenerator:
    """Deterministic Bronze template rendering, locally, with no network and no GPU.

    Attributes:
        system: ``"template"``.
    """

    system = "template"

    def generate(self, analysis: Analysis) -> Narrative:
        """Render the Bronze narrative for an analysis.

        Args:
            analysis: The investigation.

        Returns:
            The narrative; ``model_info`` records the template family and variant.
        """
        started = time.perf_counter()
        try:
            rendered = render_template(analysis.facts)
        except RenderError as exc:
            return Narrative(
                text="",
                system=self.system,
                method="template",
                error=f"the template renderer could not describe this case: {exc}",
            )
        return Narrative(
            text=rendered.text,
            system=self.system,
            method="template",
            latency_s=round(time.perf_counter() - started, 6),
            model_info={
                "renderer_version": rendered.renderer_version,
                "family": rendered.family,
                "variant": rendered.variant,
                "n_slots": len(rendered.slots),
            },
        )


class RemoteLLMGenerator:
    """Calls a GPU inference server exposing ``POST /generate``.

    Attributes:
        base_url: Server root, e.g. ``http://gpu-host:8000``.
        system: One of ``S1``, ``B7``, ``B6``, ``A1``.
        timeout_s: Socket timeout for the whole request.
    """

    def __init__(
        self,
        base_url: str,
        system: str,
        *,
        timeout_s: float = 300.0,
        api_key: str | None = None,
        max_new_tokens: int | None = None,
    ) -> None:
        """Configure the client.

        Args:
            base_url: Server root, with or without a trailing slash.
            system: The system to request.
            timeout_s: Request timeout in seconds. Generation on a 16 GB card takes
                seconds to a minute; the default is generous.
            api_key: Sent as a bearer token when given.
            max_new_tokens: Optional decoding cap forwarded to the server.

        Raises:
            ProtocolError: If ``system`` is not a known system.
        """
        # Validate eagerly: a typo in a system name should fail at construction, not on
        # the first button press in front of an audience.
        GenerateRequest(system=system, case_id="", case={}, facts={})
        self.base_url = base_url.rstrip("/")
        self.system = system
        self.timeout_s = timeout_s
        self.api_key = api_key
        self.max_new_tokens = max_new_tokens

    def build_request(self, analysis: Analysis) -> GenerateRequest:
        """Build the request for an analysis.

        Args:
            analysis: The investigation.

        Returns:
            The request. Its fact record has ``model_signal`` cleared (see module docs).
        """
        base_facts = analysis.facts.with_model_signal(ModelSignal())
        return GenerateRequest(
            system=self.system,
            case_id=analysis.case_id,
            case=case_to_payload(analysis.case, seed_node=analysis.focal_account),
            facts=facts_to_dict(base_facts),
            serialised_facts=serialise_facts(base_facts, style="compact"),
            max_new_tokens=self.max_new_tokens,
        )

    def generate(self, analysis: Analysis) -> Narrative:
        """Request a narrative from the server.

        Args:
            analysis: The investigation.

        Returns:
            The narrative, or one with ``error`` set when the server is unreachable,
            answers with an error status, or returns something that is not the protocol.
        """
        body = json.dumps(self.build_request(analysis).to_dict()).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.base_url + GENERATE_PATH, data=body, headers=headers, method="POST"
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
            parsed = GenerateResponse.from_dict(payload)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            return self._failure(f"server returned HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            return self._failure(f"could not reach the inference server at {self.base_url}: {exc}")
        except (json.JSONDecodeError, ProtocolError, ValueError) as exc:
            return self._failure(f"the inference server returned an invalid response: {exc}")

        if parsed.error or not parsed.narrative.strip():
            return self._failure(parsed.error or "the server returned an empty narrative")
        return Narrative(
            text=parsed.narrative,
            system=self.system,
            method="remote_llm",
            latency_s=parsed.latency_s,
            model_info={
                **parsed.model_info,
                "round_trip_s": round(time.perf_counter() - started, 3),
            },
        )

    def _failure(self, message: str) -> Narrative:
        """Build the failure narrative.

        Args:
            message: What went wrong.

        Returns:
            A narrative with empty text and ``error`` set.
        """
        return Narrative(text="", system=self.system, method="remote_llm", error=message)


class PrecomputedGenerator:
    """Serves narratives from a JSONL cache, flagged as precomputed.

    Each line is an object with ``case_id``, ``system`` and a narrative under one of
    ``narrative``, ``target_narrative``, ``text`` or a non-empty ``texts`` list. The first
    row for a ``(case_id, system)`` pair wins. A hit is returned with
    ``precomputed=True`` so a UI can say the text was not produced for this request.
    """

    def __init__(self, path: str | Path, system: str) -> None:
        """Bind the generator to a cache file; nothing is read yet.

        Args:
            path: The JSONL cache.
            system: The system whose narratives to serve.
        """
        self.path = Path(path)
        self.system = system
        self._cache: dict[tuple[str, str], dict[str, Any]] | None = None

    def _load(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Read the cache once.

        Returns:
            ``(case_id, system)`` to row.

        Raises:
            FileNotFoundError: If the file is absent.
        """
        if self._cache is None:
            cache: dict[tuple[str, str], dict[str, Any]] = {}
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = (str(row.get("case_id", "")), str(row.get("system", "")))
                    cache.setdefault(key, row)
            self._cache = cache
        return self._cache

    @staticmethod
    def _text_of(row: Mapping[str, Any]) -> str:
        """Pull the narrative out of a cache row.

        Args:
            row: The row.

        Returns:
            The narrative, or the empty string.
        """
        for key in ("narrative", "target_narrative", "text"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value
        texts = row.get("texts")
        if isinstance(texts, list) and texts and isinstance(texts[0], str):
            return texts[0]
        return ""

    def has(self, case_id: str) -> bool:
        """Report whether the cache holds this case for this system.

        Args:
            case_id: The case.

        Returns:
            True when a non-empty narrative is cached. False when the file is missing.
        """
        try:
            row = self._load().get((case_id, self.system))
        except FileNotFoundError:
            return False
        return row is not None and bool(self._text_of(row))

    def generate(self, analysis: Analysis) -> Narrative:
        """Look the narrative up.

        Args:
            analysis: The investigation; its ``case_id`` is the key.

        Returns:
            The cached narrative with ``precomputed=True``, or one with ``error`` set.
        """
        try:
            row = self._load().get((analysis.case_id, self.system))
        except FileNotFoundError:
            return Narrative(
                text="",
                system=self.system,
                method="precomputed",
                precomputed=True,
                error=f"no precomputed cache at {self.path}",
            )
        text = self._text_of(row) if row is not None else ""
        if not text:
            return Narrative(
                text="",
                system=self.system,
                method="precomputed",
                precomputed=True,
                error=f"no precomputed {self.system} narrative for case {analysis.case_id}",
            )
        assert row is not None
        return Narrative(
            text=text,
            system=self.system,
            method="precomputed",
            precomputed=True,
            latency_s=row.get("latency_s"),
            model_info=dict(row.get("model_info") or {}),
        )


def generate(
    analysis: Analysis,
    method: str | Generator = "template",
    *,
    generators: Mapping[str, Generator] | None = None,
) -> Narrative:
    """Produce a narrative for an analysis.

    Args:
        analysis: The investigation.
        method: ``"template"`` for the local Bronze renderer, a key into ``generators``
            (e.g. ``"S1"``), or a generator object.
        generators: Named generators the caller has configured.

    Returns:
        The narrative; ``error`` is set rather than an exception raised when a generator
        fails.

    Raises:
        KeyError: If ``method`` names no known generator.
    """
    if not isinstance(method, str):
        return method.generate(analysis)
    if method == "template":
        return TemplateGenerator().generate(analysis)
    if generators is not None and method in generators:
        return generators[method].generate(analysis)
    known = ["template", *sorted(generators or {})]
    raise KeyError(f"unknown generation method {method!r}; configured: {known}")
