"""GPU inference server for the application: ``GET /health`` and ``POST /generate``.

The wire contract lives in :mod:`g2t_aml.app.protocol` and is shared with the client
(:class:`~g2t_aml.app.generation.RemoteLLMGenerator`), so the two cannot drift. Two
backends sit behind one FastAPI app:

* :class:`StubBackend` -- renders the Bronze template from the request's fact record. No
  torch, no GPU; it exists so the HTTP contract can be exercised on a laptop. ``/health``
  reports ``stub: true`` and every response's ``model_info`` says so.
* :class:`TorchBackend` -- the real thing. The 4-bit base model is loaded **once**; S1 and
  B7 are two named LoRA adapters on that one base, selected per request with
  ``set_adapter``, and B6 is the same base with every adapter disabled. S1 additionally
  carries its fusion projector (fp32) and reads the Phase 7 encoder. Generation is greedy
  (``GenerationConfig.deterministic``) and serialised by a lock: one request at a time on a
  16 GB card.

The prompts are built by the same :class:`~g2t_aml.models.generator.prompts.PromptBuilder`
training and decoding use, and the graph tensors by the same
:func:`~g2t_aml.models.encoder.features.build_case_data`, so a served narrative is the one
``scripts/09_train_generator.py`` would have decoded for that case. B6's prompt is rendered
by :func:`~g2t_aml.experiments.baselines.generate_zero_shot` through a recording teacher,
exactly as ``scripts/09c_local_zero_shot.py`` does (D-117).

Importing this module needs FastAPI only to *build* an app; torch, transformers, peft and
torch-geometric are imported inside :meth:`TorchBackend.__init__`.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from g2t_aml.app.generation import render_template
from g2t_aml.app.protocol import (
    GENERATE_PATH,
    PROTOCOL_VERSION,
    SYSTEMS,
    GenerateRequest,
    GenerateResponse,
    ProtocolError,
    case_from_payload,
)
from g2t_aml.corpus.factsio import facts_from_dict
from g2t_aml.facts.schema import CaseFacts, ModelSignal
from g2t_aml.facts.serialiser import serialise_facts
from g2t_aml.utils.logging import get_logger

if TYPE_CHECKING:
    from g2t_aml.models.encoder.features import FeatureSpace
    from g2t_aml.models.generator.model import GeneratorConfig, Graph2TextGenerator
    from g2t_aml.models.generator.prompts import PromptBuilder

try:  # FastAPI is the optional `serve` extra; importing this module must not require it.
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool
except ImportError:  # pragma: no cover - exercised only without the extra
    FastAPI = None  # type: ignore[assignment,misc]
    Request = None  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment,misc]
    run_in_threadpool = None  # type: ignore[assignment]

__all__ = [
    "DEFAULT_MAX_NEW_TOKENS",
    "GeneratorBackend",
    "StubBackend",
    "TorchBackend",
    "create_app",
    "resolve_checkpoint",
]

#: Greedy decoding cap when the request does not set one; the evaluation default.
DEFAULT_MAX_NEW_TOKENS = 512

#: Upper bound on a request's ``max_new_tokens``. Past this a 16 GB card is better served
#: by a refusal than by an out-of-memory error that takes the server down.
MAX_ALLOWED_NEW_TOKENS = 2048

_GATED_BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
_MIRROR_BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

_LOG = get_logger("serve")


class GeneratorBackend(Protocol):
    """What :func:`create_app` needs from a backend.

    Attributes:
        systems: The systems this backend serves, in :data:`SYSTEMS` order.
    """

    systems: tuple[str, ...]

    def health(self) -> dict[str, Any]:
        """Describe the backend.

        Returns:
            The ``/health`` body.
        """
        ...

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate one narrative.

        Args:
            request: A validated request for one of :attr:`systems`.

        Returns:
            The response.
        """
        ...


def _check_request(request: GenerateRequest, systems: tuple[str, ...]) -> int:
    """Validate what the protocol cannot: availability and the decoding cap.

    Args:
        request: The parsed request.
        systems: The systems this server has loaded.

    Returns:
        The effective ``max_new_tokens``.

    Raises:
        ProtocolError: If the system is not loaded here or the cap is out of range.
    """
    if request.system not in systems:
        raise ProtocolError(
            f"system {request.system!r} is not loaded on this server; loaded: {list(systems)}"
        )
    cap = DEFAULT_MAX_NEW_TOKENS if request.max_new_tokens is None else request.max_new_tokens
    if not 1 <= cap <= MAX_ALLOWED_NEW_TOKENS:
        raise ProtocolError(f"max_new_tokens must be in [1, {MAX_ALLOWED_NEW_TOKENS}], got {cap}")
    return cap


def resolve_checkpoint(path: str | Path, system: str) -> Path:
    """Resolve a checkpoint argument that may be a file or a run directory.

    A directory is searched for ``<system>_final.pt`` (what the Phase 11 executors keep),
    then ``<system>_resume.pt``, then a single ``*.pt``.

    Args:
        path: A checkpoint file or the directory holding it.
        system: ``"S1"`` or ``"B7"``.

    Returns:
        The checkpoint file.

    Raises:
        FileNotFoundError: If nothing usable is found, or a directory is ambiguous.
    """
    root = Path(path)
    if root.is_file():
        return root
    if root.is_dir():
        for name in (f"{system}_final.pt", f"{system}_resume.pt"):
            if (root / name).is_file():
                return root / name
        found = sorted(root.glob("*.pt"))
        if len(found) == 1:
            return found[0]
        if found:
            raise FileNotFoundError(
                f"{root} holds several checkpoints and none is {system}_final.pt: "
                f"{[p.name for p in found]}; pass the file itself"
            )
    raise FileNotFoundError(f"no {system} checkpoint at {root}")


class StubBackend:
    """Serves the Bronze template for every system, with no torch and no GPU.

    Attributes:
        systems: Every system in :data:`SYSTEMS`.
    """

    def __init__(self) -> None:
        """Create the stub."""
        self.systems: tuple[str, ...] = SYSTEMS
        self._lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        """Describe the stub.

        Returns:
            The ``/health`` body; ``stub`` is true.
        """
        return {
            "protocol_version": PROTOCOL_VERSION,
            "systems_loaded": list(self.systems),
            "device": "cpu",
            "base_model": None,
            "checkpoints": {},
            "load_errors": {},
            "b6_trunk": None,
            "stub": True,
        }

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Render the template narrative for the request's fact record.

        Args:
            request: The request. Its case payload is rebuilt to prove it is well formed,
                exactly as the real backend must.

        Returns:
            The response; ``model_info["stub"]`` is true.

        Raises:
            ProtocolError: If the system, cap or case payload is invalid.
            RenderError: If the template renderer cannot describe the record.
        """
        _check_request(request, self.systems)
        started = time.perf_counter()
        try:
            case_from_payload(request.case)
            facts = facts_from_dict(request.facts)
        except ProtocolError:
            raise
        except Exception as exc:
            raise ProtocolError(f"the request's case or facts are unusable: {exc}") from exc
        with self._lock:
            rendered = render_template(facts)
        elapsed = time.perf_counter() - started
        return GenerateResponse(
            narrative=rendered.text,
            latency_s=round(elapsed, 6),
            model_info={
                "stub": True,
                "note": "template text; no model was run",
                "family": rendered.family,
                "latency_ms": round(elapsed * 1000, 3),
            },
            system=request.system,
            case_id=request.case_id,
        )


def _checkpoint_config(recorded: dict[str, Any]) -> GeneratorConfig:
    """Rehydrate the generator configuration saved by the trainer.

    Returns:
        The recorded generator configuration, including its nested specs.

    Raises:
        KeyError: If a required field is absent.
        TypeError: If a config mapping does not have the expected structure.
        ValueError: If the checkpoint does not identify its base model.
    """
    from g2t_aml.models.generator.model import GeneratorConfig, LoraConfigSpec, QuantizationSpec

    if not isinstance(recorded["base_model"], str) or not recorded["base_model"]:
        raise ValueError("generator_config does not identify a base model")
    return GeneratorConfig(
        **{
            **recorded,
            "lora": LoraConfigSpec(**recorded["lora"]),
            "quantization": QuantizationSpec(**recorded["quantization"]),
        }
    )


def _compatible_base(recorded: str, loaded: str) -> bool:
    """Return whether the loaded base is the recorded model or its D-120 mirror."""
    return recorded == loaded or (recorded, loaded) == (_GATED_BASE_MODEL, _MIRROR_BASE_MODEL)


def _validate_adapter_shapes(
    expected: Mapping[str, tuple[int, ...]], actual: Mapping[str, tuple[int, ...]]
) -> None:
    """Require a checkpoint to contain exactly the target adapter's tensors.

    Raises:
        ValueError: If tensors are missing, unexpected or have mismatched shapes.
    """
    problems = []
    if missing := expected.keys() - actual.keys():
        problems.append(f"missing {len(missing)} adapter tensors, e.g. {min(missing)}")
    if unexpected := actual.keys() - expected.keys():
        problems.append(f"unexpected {len(unexpected)} adapter tensors, e.g. {min(unexpected)}")
    for name, shape in expected.items():
        if name in actual and actual[name] != shape:
            problems.append(f"shape mismatch for {name}: expected {shape}, got {actual[name]}")
            break
    if problems:
        raise ValueError("; ".join(problems))


def _tuned_prompt_record(request: GenerateRequest) -> dict[str, str]:
    """Rebuild the tuned prompt record from typed facts as in Bronze (D-063).

    Returns:
        The case ID and compact facts, without the Phase 7 encoder's score.

    Raises:
        ProtocolError: If the request facts cannot be rebuilt or serialised.
    """
    try:
        facts = facts_from_dict(request.facts).with_model_signal(ModelSignal())
        serialised_facts = serialise_facts(facts, style="compact")
    except Exception as exc:
        raise ProtocolError(f"the request's facts could not be rebuilt: {exc}") from exc
    return {"case_id": request.case_id, "serialised_facts": serialised_facts}


def _compose_s1(config_dir: Path) -> Any:
    """Return the composed S1 Hydra config for its fusion layer."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(config_name="config", overrides=["experiment=generator_s1"])


@dataclasses.dataclass(frozen=True)
class _TunedArm:
    """A complete tuned arm, published only after its adapter and prompt are ready."""

    checkpoint: Path
    generator: Graph2TextGenerator
    prompt_builder: PromptBuilder
    feature_space: FeatureSpace | None


class TorchBackend:
    """The GPU backend: one 4-bit base, S1 and B7 as named adapters, B6 with adapters off.

    Attributes:
        systems: The systems loaded, in :data:`SYSTEMS` order.
        base_model: The base model identifier.
        device: The device the language model sits on.
        checkpoints: System to the checkpoint file it was loaded from.
        load_errors: System to the startup error that prevented it from loading.
    """

    def __init__(
        self,
        *,
        config_dir: str | Path,
        base_model: str | None = None,
        s1_checkpoint: str | Path | None = None,
        b7_checkpoint: str | Path | None = None,
        encoder_checkpoint: str | Path | None = None,
        enable_b6: bool = False,
        attn_implementation: str = "sdpa",
    ) -> None:
        """Load the requested systems, keeping those that succeed.

        Args:
            config_dir: The repository's ``configs`` directory, for the S1 fusion config.
            base_model: Shared base model override; otherwise use the first viable
                checkpoint's base model, or the mirror for standalone B6.
            s1_checkpoint: S1's checkpoint file or run directory.
            b7_checkpoint: B7's checkpoint file or run directory.
            encoder_checkpoint: The Phase 7 encoder (``<arm>_seed<N>.pt``), required by S1.
            enable_b6: Serve the untuned base model.
            attn_implementation: The shared base model's attention implementation.

        Raises:
            ValueError: If no system is requested or every requested system fails to load.
            ImportError: If torch is not installed.
        """
        if not (s1_checkpoint or b7_checkpoint or enable_b6):
            raise ValueError(
                "nothing to serve: pass --s1-checkpoint, --b7-checkpoint or --enable-b6"
            )

        import torch

        self._torch = torch
        self._lock = threading.Lock()
        self._lm: Any = None
        self._tuned_arms: dict[str, _TunedArm] = {}
        self._b6_vocabulary = None
        self.load_errors: dict[str, str] = {}

        for system, path in (("S1", s1_checkpoint), ("B7", b7_checkpoint)):
            if path is None:
                continue
            try:
                arm = self._load_tuned_arm(
                    system,
                    path,
                    Path(config_dir),
                    encoder_checkpoint,
                    base_model=base_model,
                    attn_implementation=attn_implementation,
                )
            except Exception as exc:
                self._record_load_error(system, exc)
            else:
                self._tuned_arms[system] = arm

        if enable_b6:
            try:
                from g2t_aml.facts.vocab import load_vocabulary

                vocabulary = load_vocabulary()
                self._ensure_base(base_model or _MIRROR_BASE_MODEL, attn_implementation)
            except Exception as exc:
                self._record_load_error("B6", exc)
            else:
                self._b6_vocabulary = vocabulary

        loaded = set(self._tuned_arms)
        if self._b6_vocabulary is not None:
            loaded.add("B6")
        self.systems = tuple(s for s in SYSTEMS if s in loaded)
        if not self.systems:
            errors = "; ".join(f"{system}: {error}" for system, error in self.load_errors.items())
            raise ValueError(f"no requested system loaded: {errors}")

        self.checkpoints = {s: str(arm.checkpoint) for s, arm in self._tuned_arms.items()}
        _LOG.info("serving %s on %s", list(self.systems), self.device)

    def _record_load_error(self, system: str, exc: Exception) -> None:
        """Log the active exception and retain its message without holding its traceback."""
        self.load_errors[system] = f"{type(exc).__name__}: {exc}"
        _LOG.exception("could not load %s", system)

    def _ensure_base(self, model: str, attn_implementation: str, *, inferred: bool = False) -> None:
        """Load or reuse a single shared 4-bit trunk independently of the adapters."""
        if self._lm is not None:
            if not inferred or self._tuned_arms or _compatible_base(model, self.base_model):
                return
            # An unsuccessful arm must not pin its inferred base for a later arm.
            self._lm = None
            self._tokenizer = None

        from g2t_aml.models.generator.model import (
            DEFAULT_TARGET_MODULES,
            GeneratorConfig,
            LoraConfigSpec,
            load_base_model,
        )

        # PEFT 0.12 needs an active adapter even to enter disable_adapter() for B6.
        # Seed the wrapper with one minimal adapter that is never selected for generation.
        cfg = GeneratorConfig(
            base_model=model,
            attn_implementation=attn_implementation,
            lora=LoraConfigSpec(r=1, alpha=1, target_modules=DEFAULT_TARGET_MODULES[:1]),
            gradient_checkpointing=False,
            use_fusion=False,
        )
        _LOG.info("loading base model %s", cfg.base_model)
        try:
            lm, tokenizer = load_base_model(cfg)
        except OSError:
            if not inferred or model != _GATED_BASE_MODEL:
                raise
            _LOG.exception(
                "could not load %s; trying the D-120 mirror %s", model, _MIRROR_BASE_MODEL
            )
            cfg = dataclasses.replace(cfg, base_model=_MIRROR_BASE_MODEL)
            lm, tokenizer = load_base_model(cfg)
        lm.eval()
        self.device = str(lm.get_input_embeddings().weight.device)
        self.base_model = cfg.base_model
        self._lm = lm
        self._tokenizer = tokenizer

    def _load_tuned_arm(
        self,
        system: str,
        path: str | Path,
        config_dir: Path,
        encoder_checkpoint: str | Path | None,
        *,
        base_model: str | None,
        attn_implementation: str,
    ) -> _TunedArm:
        """Build and validate one tuned arm before publishing it.

        Returns:
            The fully loaded tuned arm.

        Raises:
            FileNotFoundError: If a required checkpoint cannot be resolved.
            ValueError: If the checkpoint's config or weights do not match the arm.
            RuntimeError: If the arm's model cannot be assembled or restored.
        """
        from g2t_aml.models.generator.dataset import GraphCollator
        from g2t_aml.models.generator.model import build_generator
        from g2t_aml.models.generator.prompts import PromptBuilder

        path = resolve_checkpoint(path, system)
        payload = self._torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("arm") not in (None, system):
            raise ValueError(
                f"{path.name} is an arm {payload.get('arm')!r} checkpoint, not {system}"
            )
        gen_cfg = _checkpoint_config(payload["generator_config"])
        if gen_cfg.use_fusion != (system == "S1"):
            raise ValueError(f"{path.name} has incompatible use_fusion for {system}")

        encoder, fusion, feature_space = None, None, None
        if system == "S1":
            encoder, fusion, feature_space = self._load_encoder(config_dir, encoder_checkpoint)

        self._ensure_base(
            base_model or gen_cfg.base_model, attn_implementation, inferred=base_model is None
        )
        if not _compatible_base(gen_cfg.base_model, self.base_model):
            raise ValueError(
                f"{path.name} uses base model {gen_cfg.base_model!r}, not {self.base_model!r}"
            )
        if gen_cfg.base_model != self.base_model:
            _LOG.info(
                "%s uses %s via the D-120 mirror %s", system, gen_cfg.base_model, self.base_model
            )

        generator, _ = build_generator(
            gen_cfg, fusion=fusion, encoder=encoder, language_model=self._lm
        )
        generator.load_state_for_checkpoint(payload)
        builder = PromptBuilder(
            self._tokenizer,
            n_soft_tokens=generator.n_soft_tokens,
            soft_token_id=self._tokenizer.pad_token_id,
            text_mode=gen_cfg.text_mode,
            max_seq_len=gen_cfg.max_seq_len,
        )
        collator = (
            self._collator
            if self._tuned_arms
            else GraphCollator(pad_token_id=self._tokenizer.pad_token_id)
        )
        self._install_adapter(system, gen_cfg, payload["lm_trainable_state"], generator)
        self._collator = collator
        return _TunedArm(path, generator, builder, feature_space)

    def _load_encoder(
        self, config_dir: Path, encoder_checkpoint: str | Path | None
    ) -> tuple[Any, Any, FeatureSpace]:
        """Load the Phase 7 encoder and build the S1 fusion layer.

        Returns:
            ``(encoder, fusion, feature_space)``.

        Raises:
            ValueError: If no encoder checkpoint is specified.
            FileNotFoundError: If the specified encoder checkpoint does not exist.
        """
        if encoder_checkpoint is None:
            raise ValueError("S1 needs --encoder-checkpoint (the Phase 7 encoder it reads)")
        enc_path = Path(encoder_checkpoint)
        if not enc_path.is_file():
            raise FileNotFoundError(f"no encoder checkpoint at {enc_path}")

        from omegaconf import OmegaConf

        from g2t_aml.models.encoder.features import FeatureSpace
        from g2t_aml.models.encoder.registry import build_encoder
        from g2t_aml.models.fusion.variants import build_fusion

        enc_payload = self._torch.load(enc_path, map_location="cpu", weights_only=False)
        feature_space = FeatureSpace.from_dict(enc_payload["feature_space"])
        encoder = build_encoder(OmegaConf.create(enc_payload["encoder_config"]), feature_space)
        encoder.load_state_dict(enc_payload["state_dict"])
        fusion = build_fusion(_compose_s1(config_dir).fusion, graph_dim=encoder.hidden_dim)
        _LOG.info("loaded encoder %s", enc_path.name)
        return encoder, fusion, feature_space

    def _install_adapter(
        self,
        system: str,
        gen_cfg: GeneratorConfig,
        saved: Mapping[str, Any],
        generator: Graph2TextGenerator,
    ) -> None:
        """Install one complete adapter, rolling back if injection or loading fails.

        Raises:
            ValueError: If the adapter changes shared biases or its tensors do not match.
            RuntimeError: If PEFT cannot install or restore the adapter.
        """
        from peft import LoraConfig

        if gen_cfg.lora.bias != "none":
            raise ValueError("LoRA biases cannot be shared between independently selectable arms")
        lora = LoraConfig(
            r=gen_cfg.lora.r,
            lora_alpha=gen_cfg.lora.alpha,
            lora_dropout=gen_cfg.lora.dropout,
            target_modules=list(gen_cfg.lora.target_modules),
            init_lora_weights=False,
            task_type="CAUSAL_LM",
        )
        try:
            self._lm.add_adapter(system, lora)
            marker = f".{system}."
            expected = {
                key: tuple(param.shape)
                for key, param in self._lm.named_parameters()
                if marker in f"{key}."
            }
            # The trainer saves PEFT's `default` adapter. Appending a separator also
            # handles embedding LoRA parameters whose names end in the adapter name.
            state = {
                f"{key}.".replace(".default.", marker, 1)[:-1]: tensor
                for key, tensor in saved.items()
            }
            if len(state) != len(saved):
                raise ValueError("adapter tensor names collide after remapping from 'default'")
            _validate_adapter_shapes(expected, {key: tuple(t.shape) for key, t in state.items()})
            self._lm.load_state_dict(state, strict=False)
            generator.eval()
        except Exception:
            # PEFT 0.12 drops the config when injection raises, but can leave tensors.
            # Re-register it so delete_adapter walks every layer and removes those too.
            self._lm.peft_config.setdefault(system, lora)
            self._lm.delete_adapter(system)
            raise
        _LOG.info("loaded %s adapter (%d tensors)", system, len(state))

    def health(self) -> dict[str, Any]:
        """Describe the loaded models.

        Returns:
            The ``/health`` body.
        """
        return {
            "protocol_version": PROTOCOL_VERSION,
            "systems_loaded": list(self.systems),
            "device": self.device,
            "base_model": self.base_model,
            "checkpoints": dict(self.checkpoints),
            "load_errors": dict(self.load_errors),
            "b6_trunk": "kbit_prepared_shared" if "B6" in self.systems else None,
            "stub": False,
        }

    def _b6_prompt(self, facts: CaseFacts) -> tuple[str, str, Any]:
        """Render B6's zero-shot prompt through the baselines' own code path.

        Args:
            facts: The case's fact record.

        Returns:
            ``(system message, user message, RenderedPrompt)``.
        """
        from g2t_aml.corpus.silver.api_client import ScriptedTeacher, TeacherSpec
        from g2t_aml.experiments.baselines import generate_zero_shot

        captured: list[Any] = []

        def capture(prompt: Any, _case_id: str, _kind: str, _attempt: int) -> str:
            captured.append(prompt)
            return ""

        spec = TeacherSpec(
            key="b6-local", family="open_weights", provider="local", model=self.base_model
        )
        generate_zero_shot(
            facts, ScriptedTeacher(spec, capture), system="B6", vocabulary=self._b6_vocabulary
        )
        prompt = captured[0]
        return prompt.system, prompt.user, prompt

    def _generate_b6(self, facts: CaseFacts, cap: int) -> tuple[str, dict]:
        """Generate with every adapter disabled.

        B6 uses the same k-bit-prepared trunk as the tuned arms to avoid loading a
        second base model. Preparation can upcast non-quantised parameters, whereas
        ``scripts/09c_local_zero_shot.py`` decodes on a bare bf16 4-bit load. The
        prompt and greedy decoding policy match, but bitwise output parity is not
        guaranteed; ``/health`` identifies the served trunk.

        Args:
            facts: The fact record.
            cap: ``max_new_tokens``.

        Returns:
            ``(text, extra model_info)``.
        """
        torch = self._torch
        system, user, prompt = self._b6_prompt(facts)
        tokenizer = self._tokenizer
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad(), self._lm.disable_adapter():
            out = self._lm.generate(
                **enc,
                max_new_tokens=cap,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        row = out[0, enc["input_ids"].shape[1] :]
        return tokenizer.decode(row, skip_special_tokens=True).strip(), {
            "prompt_name": prompt.template_name,
            "prompt_hash": prompt.prompt_hash,
            "adapter": None,
        }

    def _generate_tuned(self, request: GenerateRequest, cap: int) -> tuple[str, dict]:
        """Generate with S1 or B7.

        Args:
            request: The request.
            cap: ``max_new_tokens``.

        Returns:
            ``(text, extra model_info)``.

        Raises:
            ProtocolError: If the facts cannot be rebuilt or the graph is invalid.
        """
        from g2t_aml.models.generator.inference import GenerationConfig, generate_batch

        system = request.system
        arm = self._tuned_arms[system]
        prompt = arm.prompt_builder.build(_tuned_prompt_record(request), for_training=False)
        graph = None
        if arm.feature_space is not None:
            from g2t_aml.models.encoder.features import build_case_data

            try:
                graph = build_case_data(
                    case_from_payload(request.case),
                    arm.feature_space,
                    seed_node=request.case.get("seed_node"),
                )
            except Exception as exc:
                raise ProtocolError(f"the case could not be encoded as a graph: {exc}") from exc
        self._lm.set_adapter(system)
        result = generate_batch(
            arm.generator,
            self._collator([(prompt, graph)]),
            GenerationConfig.deterministic(max_new_tokens=cap),
            tokenizer=self._tokenizer,
            device=self.device,
        )[0]
        return result.texts[0].strip(), {
            "adapter": system,
            "checkpoint": self.checkpoints[system],
            "prompt_tokens": result.prompt_length,
            "generated_tokens": result.n_generated,
            "n_facts_truncated": prompt.n_facts_truncated,
        }

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate one narrative, greedily, one request at a time.

        Args:
            request: The request.

        Returns:
            The response, with the model, adapter and checkpoint in ``model_info``.

        Raises:
            ProtocolError: If the system, cap, case or facts are invalid.
        """
        cap = _check_request(request, self.systems)
        with self._lock:
            started = time.perf_counter()
            if request.system == "B6":
                try:
                    facts = facts_from_dict(request.facts)
                except Exception as exc:
                    raise ProtocolError(f"the request's facts could not be rebuilt: {exc}") from exc
                text, extra = self._generate_b6(facts, cap)
            else:
                text, extra = self._generate_tuned(request, cap)
            elapsed = time.perf_counter() - started
        return GenerateResponse(
            narrative=text,
            latency_s=round(elapsed, 3),
            model_info={
                "stub": False,
                "base_model": self.base_model,
                "decoding": "greedy",
                "max_new_tokens": cap,
                "device": self.device,
                "latency_ms": round(elapsed * 1000, 1),
                **extra,
            },
            system=request.system,
            case_id=request.case_id,
        )


def create_app(backend: GeneratorBackend, *, api_key: str | None = None) -> Any:
    """Build the FastAPI application around a backend.

    Args:
        backend: A :class:`StubBackend` or :class:`TorchBackend`.
        api_key: When given, ``POST /generate`` requires ``Authorization: Bearer <key>``
            (what :class:`~g2t_aml.app.generation.RemoteLLMGenerator` sends).

    Returns:
        The ``FastAPI`` app. ``GET /health`` returns the backend's description;
        ``POST /generate`` answers 400 with ``{"error": ...}`` for a protocol violation
        (bad version, unknown or unloaded system, bad payload), 401 on a wrong key and 500
        when generation itself fails.

    Raises:
        ImportError: If FastAPI is not installed.
    """
    if FastAPI is None:
        raise ImportError(
            "the inference server needs FastAPI and uvicorn: `uv sync --extra serve` "
            "(or `pip install fastapi uvicorn`)"
        )
    app = FastAPI(title="Graph2Text AML inference server", version=PROTOCOL_VERSION)

    @app.get("/health")
    def health() -> Any:
        return backend.health()

    @app.post(GENERATE_PATH)
    async def generate(request: Request) -> Any:
        if api_key and request.headers.get("Authorization") != f"Bearer {api_key}":
            return JSONResponse({"error": "missing or wrong bearer token"}, status_code=401)
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "request body is not valid JSON"}, status_code=400)
        if not isinstance(body, Mapping):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
        try:
            parsed = GenerateRequest.from_dict(dict(body))
            response = await run_in_threadpool(backend.generate, parsed)
        except ProtocolError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            _LOG.exception("generation failed")
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
        return response.to_dict()

    return app
