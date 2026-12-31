"""The single boundary between Studio and Conductor Core."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import conductor_core
from conductor_core import playback
from conductor_core.config import ProviderCredentials
from conductor_core.models import Loop

from .errors import failure_message
from .logs import tracebacks_enabled
from .models import (
    AudioState,
    ErrorCategory,
    FailureCode,
    FailureInfo,
    MidiState,
    SessionManifest,
)
from .storage import SessionStore

_LOGGER = logging.getLogger(__name__)
_SECRETS = (
    re.compile(r"(?i)(?:api[_ -]?key|token|secret|password)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"\b(?:sk|key|token|ghp|xoxb)[-_][A-Za-z0-9_-]+\b"),
    # OpenAI echoes a short or mistyped key unmasked: "API key provided: abc."
    re.compile(r"(?i)(?<=api key provided: )[^\s'\"]*[^\s'\".]"),
    # URL login details (``https://user:pass@host``) and ``?key=`` query values.
    re.compile(r"(?<=//)[^/\s@'\"]+(?=@)"),
    re.compile(r"(?i)(?<=[?&]key=)[^\s&'\"]+"),
)
# Core ProviderResponseError text for a model that answered without its tool.
_MISSING_TOOL_CALL = "did not call"
# Core ProviderResponseError text for a reply cut off by the output token cap.
_OUTPUT_TOKEN_LIMIT = "output token limit"
# Pydantic's text for JSON that stops partway. Core drops the provider's own
# "hit the output limit" flag, so a reply cut off mid-JSON is the sign of it.
_CUT_OFF_REPLY = "eof while parsing"
# How an empty reply reads: Pydantic's text for OpenAI and OpenRouter, then Core's
# for Google and Ollama. Anthropic's counts as a missing tool call.
_EMPTY_REPLY = (
    "eof while parsing a value at line 1 column 0",
    "did not include any candidates",
    "did not include generated content",
    "did not include final loop content",
)
# Codes for spent balances, reached spending limits and inactive billing. OpenAI
# and Anthropic send most of them as rate limits, which waiting would not fix.
_OUT_OF_CREDIT_CODES = {
    "insufficient_quota",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "billing_not_active",
    "billing_error",
    "enforced_spend_limit_reached",
    "contract_spend_limit_reached",
}
# Anthropic can also report these as a plain bad request, and Google as a rate
# limit, known only by their text. Google's "exceeded your current quota" is left
# out because ordinary rate limits use it too.
_OUT_OF_CREDIT_TEXT = (
    "credit balance is too low",
    "specified api usage limits",
    "specified workspace api usage limits",
    "monthly spending cap",
    "prepayment credits are depleted",
)
# OpenRouter names the limit behind a 402 or 403. The first is credit briefly on
# hold for recent requests, so waiting fixes it. The rest are spent budgets.
_OPENROUTER_ON_HOLD = "openrouter_in_flight_budget"
_OPENROUTER_BUDGETS = (
    "openrouter_key_limit",
    "openrouter_guardrail_budget",
    "openrouter_workspace_budget",
)
# Diagnostic codes of a failed Core batch, raised by ``normalize_result``.
_WRONG_COUNT = "wrong_count"
_MIDI_FAILED = "midi_failed"
# Subclasses come before the classes they extend.
_PROVIDER_CODES = (
    (conductor_core.ProviderAuthenticationError, FailureCode.AUTHENTICATION),
    (conductor_core.ProviderRateLimitError, FailureCode.RATE_LIMIT),
    (conductor_core.ProviderTimeoutError, FailureCode.TIMEOUT),
    (conductor_core.ProviderConnectionError, FailureCode.CONNECTION),
    (conductor_core.ProviderContextLengthError, FailureCode.CONTEXT_LENGTH),
    (conductor_core.ProviderError, FailureCode.REQUEST),
)
# Logged diagnostics must not expose local paths. Quoted text holding a path
# separator covers subprocess arguments and other quoted paths; slashes inside
# an http(s) URL don't count, so provider messages that link to docs stay
# readable (``_PATHS`` still checks the URL text). An unquoted
# Windows, network, or POSIX path has no reliable end (spaces, commas, and
# semicolons are all valid), so it is redacted to the end of its line. A POSIX
# path starts with one or more slashes (``//nas/...`` too); only slashes
# followed by whitespace, ``:``, or ``=`` are skipped, so operators in Python's
# own messages ("for /: 'int'", "for //:", "for /=:", "3 / 4") stay readable.
_QUOTED_PATHS = re.compile(r"""(['"])([^'"]*[\\/][^'"]*)\1""")
_WEB_URLS = re.compile(r"(?i)\bhttps?://\S*")
_PATHS = re.compile(
    r"""(?:\b[A-Za-z]:[\\/]|\\\\[^\\\s]|(?<![\w:/.\\])/+(?=[^\s/:=]))[^\r\n]*"""
)


@dataclass(frozen=True)
class NormalizedBatchProgress:
    batch_id: str | None
    index: int | None
    status: str | None
    stage: str
    message: str


@dataclass(frozen=True)
class NormalizedBatchItem:
    index: int
    generation_id: str
    midi_path: str
    loop: Any
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class NormalizedBatchResult:
    batch_id: str
    items: tuple[NormalizedBatchItem, ...]
    core_version: str
    total_cost: float | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    failed_indexes: tuple[int, ...] = ()  # Returned by the model but not saved.
    missing_indexes: tuple[int, ...] = ()  # Never returned by the model.

    @property
    def generation_ids(self) -> tuple[str | None, ...]:
        # Preserve slot positions so retries target the right Core generation.
        ids: list[str | None] = [None] * (
            len(self.items) + len(self.failed_indexes) + len(self.missing_indexes)
        )
        for item in self.items:
            ids[item.index] = item.generation_id
        return tuple(ids)


@dataclass(frozen=True)
class AdapterFailure:
    failure: FailureInfo
    diagnostic: str
    total_cost: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


BatchOutcome = NormalizedBatchResult | AdapterFailure
ProgressCallback = Callable[[NormalizedBatchProgress], None]


def ollama_model_list(*, host_address: str, request_timeout: float) -> list[str]:
    """List eligible Ollama models with a timeout per request."""
    from conductor_core.providers.ollama import get_model_list

    return get_model_list(host_address=host_address, request_timeout=request_timeout)


def ollama_model_status(
    *, model_name: str, host_address: str, request_timeout: float
) -> dict[str, Any]:
    """Inspect only the selected model through the pinned Core API."""
    from conductor_core.providers.ollama import get_model_status

    inspection = get_model_status(
        model_name=model_name,
        host_address=host_address,
        request_timeout=request_timeout,
    )
    if inspection is None:
        return {
            "model_capabilities": None,
            "error": "Ollama model is no longer installed. Refresh models.",
        }
    if inspection.error is not None:
        return {
            "model_capabilities": None,
            "error": "Ollama model inspection failed. Refresh models to retry.",
        }
    return {"model_capabilities": inspection.capabilities, "error": None}


def expanded_loop_notes(loop: Any) -> list[tuple[int, Any]]:
    """Return Core's ``(bar, note)`` pairs for a loop, chord tones included.

    ``loop`` is a Core ``Loop`` or its JSON dump. Raises ``ValueError`` (or
    pydantic's subclass of it) when the payload is not a valid Core loop.
    Expansion warnings are dropped: the batch already recorded them per slot.
    """
    parsed = loop if isinstance(loop, Loop) else Loop.model_validate(loop)
    return parsed.expanded_notes(on_warning=lambda _message: None)


def _path_free(error: BaseException) -> str:
    """Return error text for logs with local paths replaced by ``[path]``."""
    if isinstance(error, OSError) and error.strerror:
        # Build from errno and strerror so no filename can reach the text.
        text = error.strerror
        if error.errno is not None:
            text = f"[Errno {error.errno}] {text}"
        return f"{text}: [path]" if error.filename is not None else text
    text = _QUOTED_PATHS.sub(_redact_quoted_path, str(error))
    return _PATHS.sub("[path]", text)


def _redact_quoted_path(match: re.Match[str]) -> str:
    quote, inner = match.groups()
    if re.search(r"[\\/]", _WEB_URLS.sub("", inner)):
        return f"{quote}[path]{quote}"
    return match[0]


def _safe(value: Any, limit: int = 500) -> str:
    text = str(value) if value is not None else ""
    for pattern in _SECRETS:
        text = pattern.sub("[redacted]", text)
    return " ".join(text.split())[:limit]


def _accounting(result: Any) -> dict[str, Any]:
    """Read cost and token usage from a Core batch result, failed or not."""
    metadata = getattr(result, "metadata", None)
    usage = getattr(metadata, "usage", None)
    return {
        "total_cost": getattr(metadata, "cost", None),
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def diagnostic(error: BaseException) -> str:
    """Return the redacted, path-free error text that is safe to log."""
    return f"{type(error).__name__}: {_safe(_path_free(error), 1000)}"


def _http_status(error: BaseException) -> int | None:
    """Return the HTTP status on the SDK error that Core wrapped, if any."""
    cause = error.__cause__
    # Google's SDK calls the status ``code``; the others use ``status_code``.
    for name in ("status_code", "code"):
        if isinstance(value := getattr(cause, name, None), int):
            return value
    return None


def _openrouter_limit(error: BaseException) -> object:
    """Return the name of the OpenRouter limit that was hit, if it sent one."""
    body = getattr(error.__cause__, "body", None)
    metadata = body.get("metadata") if isinstance(body, dict) else None
    return metadata.get("limit_source") if isinstance(metadata, dict) else None


def _out_of_credit(error: conductor_core.ProviderError) -> bool:
    cause, detail = error.__cause__, str(error).lower()
    # OpenAI names the cause in ``code`` or ``type``, Anthropic in ``error_code``.
    codes = {str(getattr(cause, name, "")) for name in ("code", "type", "error_code")}
    return (
        _http_status(error) == 402
        or _openrouter_limit(error) in _OPENROUTER_BUDGETS
        or not codes.isdisjoint(_OUT_OF_CREDIT_CODES)
        or any(text in detail for text in _OUT_OF_CREDIT_TEXT)
    )


def _provider_code(error: conductor_core.ProviderError) -> FailureCode:
    if isinstance(error, conductor_core.ProviderResponseError):
        detail = str(error).lower()
        if any(text in detail for text in _EMPTY_REPLY):
            return FailureCode.EMPTY_REPLY
        if _OUTPUT_TOKEN_LIMIT in detail or _CUT_OFF_REPLY in detail:
            return FailureCode.OUTPUT_LIMIT
        if _MISSING_TOOL_CALL in detail:
            return FailureCode.NO_TOOL_CALL
        return FailureCode.BAD_RESPONSE
    if _openrouter_limit(error) == _OPENROUTER_ON_HOLD:
        return FailureCode.RATE_LIMIT
    if _out_of_credit(error):
        return FailureCode.OUT_OF_CREDIT
    # Core already treats a 403 from Google and Ollama as an access problem. OpenAI
    # sends it for unsupported regions, which a new key would not fix.
    if error.provider in {"Anthropic", "OpenRouter"} and _http_status(error) == 403:
        return FailureCode.AUTHENTICATION
    return next(code for kind, code in _PROVIDER_CODES if isinstance(error, kind))


def _failure(error: BaseException, provider: str) -> AdapterFailure:
    name, detail = type(error).__name__.lower(), str(error).lower()
    code = None
    if isinstance(error, conductor_core.ProviderError):
        code = _provider_code(error)
        # A response error means the provider answered, but without usable music.
        category = (
            ErrorCategory.VALIDATION
            if isinstance(error, conductor_core.ProviderResponseError)
            else ErrorCategory.PROVIDER
        )
        message = failure_message(code, provider)
    elif any(
        x in name or x in detail
        for x in (
            "credential",
            "authentication",
            "unauthorized",
            "rate limit",
            "ratelimit",
            "timeout",
        )
    ):
        category, message = ErrorCategory.PROVIDER, "Provider request failed."
    elif isinstance(error, ValueError) and _MIDI_FAILED in detail:
        category, message = ErrorCategory.MIDI, "MIDI processing failed."
    elif isinstance(error, ValueError) and _WRONG_COUNT in detail:
        category, code = ErrorCategory.VALIDATION, FailureCode.BAD_RESPONSE
        message = failure_message(code, provider)
    elif isinstance(error, TypeError):
        # A TypeError is a Studio, Core, or dependency bug, not a settings problem.
        category, message = (
            ErrorCategory.CORE,
            "Studio or Conductor Core hit an internal error.",
        )
    elif isinstance(error, ValueError):
        category, message = (
            ErrorCategory.VALIDATION,
            "Conductor Core rejected the generation batch.",
        )
    elif isinstance(error, OSError) or "storage" in name or "file" in name:
        category, message = (
            ErrorCategory.STORAGE,
            "Studio could not store the generated MIDI.",
        )
    elif "midi" in name:
        category, message = ErrorCategory.MIDI, "MIDI processing failed."
    elif "core" in name:
        category, message = ErrorCategory.CORE, "Conductor Core failed."
    else:
        category, message = ErrorCategory.UNKNOWN, "Generation failed."
    return AdapterFailure(
        FailureInfo(category=category, message=message, code=code), diagnostic(error)
    )


class CoreAdapter:
    def __init__(
        self,
        session_root: str | Path,
        provider_credentials: ProviderCredentials | None = None,
        *,
        credentials: ProviderCredentials | None = None,
        engine_factory: Callable[[Any], Any] | None = None,
        default_soundfont_path: str | Path | None = None,
    ) -> None:
        self.session_root = Path(session_root).resolve()
        self.provider_credentials = (
            provider_credentials or credentials or ProviderCredentials()
        )
        self.engine_factory = engine_factory
        self.default_soundfont_path = default_soundfont_path
        self.last_diagnostic: str | None = None
        self._engine: Any | None = None

    @staticmethod
    def core_version() -> str:
        return version("conductor-core")

    @property
    def core_root(self) -> Path:
        return self.session_root / "core" / "generations"

    def build_engine(self) -> Any:
        config = conductor_core.EngineConfig(
            artifact_root=self.core_root,
            provider_credentials=self.provider_credentials,
            default_soundfont_path=self.default_soundfont_path,
            max_generations=None,
        )
        self._engine = (
            conductor_core.LoopGenerationEngine(config=config)
            if self.engine_factory is None
            else self.engine_factory(config)
        )
        return self._engine

    def build_request(self, manifest: SessionManifest) -> Any:
        settings = manifest.settings
        kwargs = {
            "key": settings.key,
            "scale": settings.scale,
            "description": settings.prompt,
            "model": settings.model,
            "provider": settings.provider,
            "count": settings.variation_count,
            "use_thinking": settings.extended_thinking,
            "effort": settings.effort,
            "render_audio": False,
        }
        if settings.effective_temperature is not None:
            kwargs["temperature"] = settings.effective_temperature
        if settings.ollama_num_ctx is not None:
            kwargs["ollama_num_ctx"] = settings.ollama_num_ctx
        return conductor_core.VariationGenerationRequest(**kwargs)

    @staticmethod
    def normalize_progress(event: Any, count: int) -> NormalizedBatchProgress:
        batch_id = getattr(event, "batch_id", None)
        index = getattr(event, "variation_index", None)
        status = getattr(event, "status", None)
        if batch_id is not None and (
            not isinstance(batch_id, str) or not batch_id.strip()
        ):
            raise ValueError("invalid batch progress ID")
        if index is not None and (type(index) is not int or index not in range(count)):
            raise ValueError("invalid batch progress index")
        if status not in {
            None,
            "started",
            "persisting",
            "complete",
            "partial",
            "failed",
        }:
            raise ValueError("invalid batch progress status")
        if index is not None and status is None:
            raise ValueError("item progress requires status")
        return NormalizedBatchProgress(
            batch_id.strip() if batch_id else None,
            index,
            status,
            _safe(getattr(event, "stage", "generation"), 100),
            _safe(getattr(event, "message", "")),
        )

    def _core_reference(self, value: Any, kind: str) -> str:
        """Return a Core artifact path relative to the session, if contained."""
        raw = Path(str(value))
        base = self.core_root.resolve()
        unresolved = raw if raw.is_absolute() else base / raw
        if unresolved.is_symlink():
            raise ValueError(f"Core returned an unsafe {kind} path")
        candidate = unresolved.resolve()
        try:
            candidate.relative_to(base)
            relative = candidate.relative_to(self.session_root)
        except (OSError, ValueError) as error:
            raise ValueError(f"Core returned an unsafe {kind} path") from error
        if not candidate.is_file():
            raise ValueError(f"Core returned a missing {kind} file")
        return relative.as_posix()

    def normalize_result(self, result: Any, count: int) -> NormalizedBatchResult:
        if result.status not in {"complete", "partial"}:
            if any(item.code == "save_failed" for item in result.diagnostics):
                raise OSError("Core could not save any variations")
            details = "; ".join(
                f"{item.code}: {item.message}" for item in result.diagnostics
            )
            raise ValueError(f"Core returned no saved variations: {details}")
        metadata, items = result.metadata, tuple(result.items)
        if metadata.requested_count != count:
            raise ValueError("Core returned the wrong variation count")
        # Core keeps a short batch and drops extras beyond the requested count.
        kept_count = min(metadata.received_count, count)
        missing = tuple(range(kept_count, count))
        failed = tuple(f.index for f in result.failures)
        saved = tuple(item.index for item in items)
        if (
            not saved
            or bool(failed or missing) != (result.status == "partial")
            or sorted(saved + failed) != list(range(kept_count))
            or saved != tuple(sorted(saved))
        ):
            raise ValueError("Core returned invalid variation indexes")
        ids = tuple(_safe(item.generation.id, 200) for item in items)
        if any(not value for value in ids) or len(set(ids)) != len(items):
            raise ValueError("Core returned invalid generation IDs")
        batch_id = _safe(metadata.batch_id, 200)
        if not batch_id:
            raise ValueError("Core returned an invalid batch ID")
        normalized = tuple(
            NormalizedBatchItem(
                item.index,
                generation_id,
                self._core_reference(item.generation.midi_path, "MIDI"),
                item.loop,
                tuple(filter(None, (_safe(w) for w in item.warnings))),
            )
            for item, generation_id in zip(items, ids, strict=True)
        )
        return NormalizedBatchResult(
            batch_id,
            normalized,
            self.core_version(),
            failed_indexes=failed,
            missing_indexes=missing,
            **_accounting(result),
        )

    def generate_batch(
        self,
        manifest: SessionManifest,
        progress_callback: ProgressCallback | None = None,
    ) -> BatchOutcome:
        count = manifest.settings.variation_count

        def forward(event: Any) -> None:
            if progress_callback:
                progress_callback(self.normalize_progress(event, count))

        result = None
        try:
            engine = self._engine or self.build_engine()
            result = engine.generate_variations(
                self.build_request(manifest), progress_callback=forward
            )
            return self.normalize_result(result, count)
        except Exception as error:
            # A rejected result still came from a charged request; keep its usage.
            outcome = replace(
                _failure(error, manifest.settings.provider), **_accounting(result)
            )
            self.last_diagnostic = outcome.diagnostic
            # Log only the redacted diagnostic, never request payloads.
            _LOGGER.warning(
                "Generation batch failed (%s): %s",
                outcome.failure.category.value,
                outcome.diagnostic,
                exc_info=tracebacks_enabled(),
            )
            return outcome

    def render_audio(self, manifest: SessionManifest, slot_id: str) -> str | None:
        slot = manifest.slot(slot_id)
        if slot.midi is not MidiState.READY or not slot.artifacts.midi:
            return self._unavailable(slot, "MIDI is not available for audio rendering.")
        midi = self._contained_file(slot.artifacts.midi)
        if midi is None:
            return self._unavailable(
                slot, "The saved MIDI artifact is unavailable for audio rendering."
            )
        ready, message = self.audio_readiness()
        if not ready:
            return self._unavailable(slot, message)
        slot.audio.state = AudioState.RENDERING
        committed = False
        try:
            generation_id = manifest.batch.generation_ids[int(slot_id) - 1]
            if generation_id is None:
                raise ValueError("Missing generation ID for saved MIDI")
            engine = self._engine or self.build_engine()
            metadata = engine.render_audio(generation_id)
            committed = True
            relative = self._core_reference(metadata.audio_path, "audio")
            slot.artifacts.audio = relative
            slot.audio.state, slot.audio.failure, slot.audio.retryable = (
                AudioState.READY,
                None,
                False,
            )
            return relative
        except Exception as error:
            if committed:
                # Core already removed the previous MP3, so keep no reference to it.
                slot.artifacts.audio = None
            self.last_diagnostic = diagnostic(error)
            _LOGGER.warning(
                "Audio rendering failed for slot %s: %s",
                slot_id,
                self.last_diagnostic,
                exc_info=tracebacks_enabled(),
            )
            slot.audio.state = AudioState.FAILED
            slot.audio.failure = FailureInfo(
                category=ErrorCategory.AUDIO,
                message="Audio rendering failed; MIDI is still available.",
            )
            slot.audio.retryable = True
            return None

    rerender_audio = render_audio
    rerender = render_audio

    def _contained_file(self, relative: str) -> Path | None:
        try:
            candidate = SessionStore._contained(
                self.session_root / Path(relative), self.session_root, must_exist=True
            )
            return candidate if candidate.is_file() else None
        except (OSError, ValueError, RuntimeError):
            return None

    @staticmethod
    def _unavailable(slot: Any, message: str) -> None:
        slot.audio.state = AudioState.UNAVAILABLE
        slot.audio.failure = FailureInfo(category=ErrorCategory.AUDIO, message=message)
        slot.audio.retryable = False
        return

    def audio_readiness(self) -> tuple[bool, str]:
        return _playback_readiness(self.default_soundfont_path)

    @staticmethod
    def system_audio_readiness() -> tuple[bool, str]:
        return _playback_readiness(None)


def _playback_readiness(soundfont: str | Path | None) -> tuple[bool, str]:
    try:
        if soundfont is None:
            soundfont = playback.get_default_soundfont()
        available, detail = playback.is_playback_available(soundfont)
    except Exception:
        return (
            False,
            "Audio playback is unavailable. Check FluidSynth, FFmpeg, and the SoundFont setup.",
        )
    if available:
        return True, "Audio playback is ready."
    lowered = str(detail or "").lower()
    if "fluidsynth" in lowered and "ffmpeg" in lowered:
        return (
            False,
            "Audio unavailable — install FluidSynth and FFmpeg and ensure both are on PATH.",
        )
    if "fluidsynth" in lowered:
        return (
            False,
            "Audio unavailable — install FluidSynth and ensure it is on PATH. MIDI is ready.",
        )
    if "ffmpeg" in lowered:
        return (
            False,
            "Audio unavailable — install FFmpeg and ensure it is on PATH. MIDI is ready.",
        )
    if "soundfont" in lowered:
        return False, "Audio unavailable — configure a valid SoundFont. MIDI is ready."
    return (
        False,
        "Audio playback is unavailable. Check FluidSynth, FFmpeg, and the SoundFont setup.",
    )


__all__ = [
    "AdapterFailure",
    "BatchOutcome",
    "CoreAdapter",
    "NormalizedBatchItem",
    "NormalizedBatchProgress",
    "NormalizedBatchResult",
]
