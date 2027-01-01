"""Gradio presentation and testable Studio handlers."""

import base64
import html
import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .catalog import DEFAULT_PROVIDER, OllamaReadiness
from .credentials import SUPPORTED_PROVIDERS
from .errors import (
    GENERATION_RUNNING,
    SAVE_FAILED,
    SESSION_LOST,
    START_FAILED,
    ErrorAction,
    ErrorView,
    describe_failure,
    model_not_ready,
)
from .logs import tracebacks_enabled
from .models import (
    DEFAULT_VARIATIONS,
    MAX_VARIATIONS,
    MIN_VARIATIONS,
    MidiState,
    SessionManifest,
    SessionSettings,
    SlotState,
    VariantSlot,
)
from .session_cards import (
    CARD_JS,
    FAVORITES_JS,
    FAVORITES_TEMPLATE,
    HISTORY_JS,
    HISTORY_TEMPLATE,
    VARIANT_TEMPLATE,
    cover_slot,
    favorite_card,
    session_card,
    variant_card,
)
from .storage import ContainmentError, SessionBusyError, StorageError

_LOGGER = logging.getLogger(__name__)
DEFAULT_TEMPERATURE = 0.7
DEFAULT_PROMPT = "a rhythmic sad pop piano"
# Ollama context window presets.  The default sends no ``num_ctx`` so the
# server's own setting (OLLAMA_CONTEXT_LENGTH or the Modelfile) applies.
OLLAMA_DEFAULT_CONTEXT = "default"
CONTEXT_WINDOW_PRESETS = (1024, 4096, 16384, 65536, 262144)
CONTEXT_WINDOW_CHOICES = (
    ("Ollama default", OLLAMA_DEFAULT_CONTEXT),
    *((f"{size:,}", str(size)) for size in CONTEXT_WINDOW_PRESETS),
)
_UNSET = object()
_CSS = """
/* Every Studio color has a light and a dark value here. Light mode is warm paper,
   with no pure white behind text. "html:root" outranks the light Gradio theme, so the
   names below without "studio" replace Gradio's own white and gray. */
html:root {
  --studio-ink:#efeae1; --studio-surface:#f9f6f0; --studio-panel:#f5f1e9; --studio-line:#dbd3c5; --studio-muted:#57534e; --studio-control:#57534e;
  --studio-selected:#e3e8ee; --studio-selected-line:#2563eb; --studio-selected-text:#3f3f46; --studio-selected-title:#18181b;
  --studio-star:#854d0e; --studio-roll:#f4ede1; --studio-tab:#b93c0a;
  --studio-error:#fef2f2; --studio-error-line:#dc2626; --studio-error-text:#7f1d1d; --studio-error-title:#7f1d1d; --studio-error-note:#991b1b;
  /* Piano rolls are drawn in dark colors. This turns them into soft clay notes on cream. */
  --studio-roll-filter:invert(1) hue-rotate(167deg) contrast(.82) saturate(1.12) sepia(.43) hue-rotate(10deg) brightness(1.04);
  --body-background-fill:var(--studio-ink); --background-fill-primary:var(--studio-surface); --background-fill-secondary:var(--studio-panel);
  --block-background-fill:var(--studio-surface); --block-label-background-fill:var(--studio-surface); --panel-background-fill:var(--studio-panel);
  --input-background-fill:var(--studio-surface); --input-background-fill-focus:var(--studio-surface); --input-background-fill-hover:var(--studio-surface);
  --checkbox-background-color:var(--studio-surface); --checkbox-background-color-focus:var(--studio-surface); --checkbox-background-color-hover:var(--studio-surface);
  --checkbox-label-background-fill:var(--studio-surface); --checkbox-label-background-fill-hover:var(--studio-panel); --checkbox-label-background-fill-selected:var(--studio-surface);
  --border-color-primary:var(--studio-line); --block-border-color:var(--studio-line); --block-label-border-color:var(--studio-line); --panel-border-color:var(--studio-line);
  --input-border-color:var(--studio-line); --input-border-color-hover:var(--studio-line); --checkbox-label-border-color:var(--studio-line);
  --body-text-color-subdued:var(--studio-muted); --block-title-text-color:var(--studio-muted); --block-label-text-color:var(--studio-muted); --block-info-text-color:var(--studio-muted);
  --button-secondary-background-fill:#e4dccf; --button-secondary-background-fill-hover:#d9cfbf; --button-secondary-border-color:#e4dccf;
  --button-primary-background-fill:#ea580c; --button-primary-background-fill-hover:#c2410c;
  --button-cancel-background-fill:#b91c1c; --button-cancel-background-fill-hover:#991b1b;
}
.dark {
  --studio-ink:#10141d; --studio-panel:#171d29; --studio-line:#344156; --studio-muted:#aeb9ca; --studio-control:#bbbbc2;
  --studio-selected:#263c59; --studio-selected-line:#91bfff; --studio-selected-text:#dbe6f5; --studio-selected-title:#fff;
  --studio-star:#ffd166; --studio-roll:#1a1a2e; --studio-tab:var(--color-accent);
  --studio-error:#351d25; --studio-error-line:#d97070; --studio-error-text:#fff0f0; --studio-error-title:#fff; --studio-error-note:#e5bcc4;
  --studio-roll-filter:none;
}
:is(.piano-roll .js-plotly-plot, .loop-card svg) { filter:var(--studio-roll-filter); }
:is(#favorite-audio, #history-audio, .variant-audio) { --neutral-400:var(--studio-control); }
body { background:var(--studio-ink); }
#app-title h1 { text-align:center; }
[role=tab][aria-selected=true] { color:var(--studio-tab) !important; }
#variant-grid { display:grid !important; grid-template-columns: repeat(2,minmax(0,1fr)) !important; gap:1rem; padding:.5rem; align-items:start; }
#variant-grid > .variant-card { width:100% !important; min-width:0 !important; flex:none !important; }
.variant-card { min-width:0 !important; border:1px solid var(--studio-line); border-radius:14px; padding:1rem; background:var(--studio-panel); }
.piano-roll .modebar { left:2px !important; right:auto !important; top:2px !important; display:flex; flex-direction:column; }
.piano-roll .modebar-group { display:flex !important; flex-direction:column !important; padding:0 !important; }
.piano-roll .modebar-btn { width:20px !important; height:20px !important; padding:2px !important; }
.piano-roll .modebar-btn svg { width:14px; height:14px; }
.accounting { color:var(--studio-muted); font-size:.9rem; }
.error-card { padding:1rem !important; gap:.8rem !important; border:1px solid var(--studio-error-line); border-left-width:4px; border-radius:10px; background:var(--studio-error); color:var(--studio-error-text); overflow-wrap:anywhere; }
/* Gradio pads and colors HTML blocks itself; these need extra specificity to win. */
.error-card div.html-container { padding:0; }
.error-card .error-text strong { display:block; color:var(--studio-error-title); font-size:1.1rem; }
.error-card .error-text p { margin:.25rem 0 0; color:var(--studio-error-text); }
.error-text { display:flex; flex-wrap:wrap; justify-content:space-between; gap:.8rem 2rem; }
.error-card .error-text .error-note { margin:0; align-self:flex-start; white-space:nowrap; padding-left:1rem; border-left:1px solid var(--studio-error-line); color:var(--studio-error-note); font-size:.9rem; }
.error-card button.secondary { align-self:flex-start; width:auto; }
.delete-error { display:flex; gap:.8rem; padding:1rem; border:1px solid var(--studio-error-line); border-left-width:4px; border-radius:10px; background:var(--studio-error); color:var(--studio-error-text); overflow-wrap:anywhere; }
.delete-error-icon { flex:none; font-size:1.3rem; font-weight:700; }
.delete-error strong { display:block; margin-bottom:.35rem; font-size:1rem; }
.delete-error p { margin:0; font-size:.95rem; line-height:1.5; }
.prose .delete-error :is(strong, p, span) { color:var(--studio-error-text); }
.thinking-toggle { display:flex; flex-direction:column; gap:var(--spacing-lg); }
.thinking-toggle .info-text { order:-1; margin:0; color:var(--block-title-text-color); font-size:var(--block-title-text-size); font-weight:var(--block-title-text-weight); }
.thinking-toggle .checkbox-container { border:1px solid var(--input-border-color); border-radius:var(--input-radius); background:var(--input-background-fill); padding:var(--input-padding); box-shadow:var(--input-shadow); cursor:pointer; }
@media (max-width:820px) { #variant-grid { grid-template-columns:minmax(0,1fr) !important; } }
.library-layout { display:flex !important; flex-direction:row !important; align-items:flex-start; gap:1rem; }
.library-main { min-width:0 !important; flex:3 !important; }
.library-sidebar { min-width:240px !important; flex:1 !important; flex-wrap:nowrap !important; border:1px solid var(--studio-line); border-radius:14px; padding:.7rem; }
.dark .library-sidebar { color-scheme:dark; }
#history-layout .history-filters { display:flex; flex-wrap:wrap; align-items:center; gap:.5rem; margin-bottom:.8rem; }
.library-layout .history-chip { width:auto; max-width:100%; border:1px solid var(--border-color-primary); border-radius:99px; padding:.3rem .8rem; background-color:var(--block-background-fill); color:var(--body-text-color); font-size:.85rem; line-height:1.4; cursor:pointer; }
.library-layout select.history-chip { padding-right:2.2rem; }
.library-layout .session-list { display:grid; gap:.7rem; max-height:520px; overflow-y:auto; padding:3px; }
.library-layout .variant-strip { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.5rem; padding:3px; }
.library-layout .loop-card { display:block; min-width:0; border:1px solid var(--border-color-primary); border-radius:10px; padding:.5rem; background:var(--block-background-fill); color:color-mix(in srgb, var(--body-text-color) 75%, transparent); font-size:.78rem; line-height:1.5; text-align:left; cursor:pointer; }
.library-layout .loop-card:hover { border-color:#6f8fbd; }
.library-layout [aria-pressed=true] { border-color:var(--studio-selected-line); background:var(--studio-selected); color:var(--studio-selected-text); }
.library-layout .loop-card[aria-pressed=true] { box-shadow:0 0 0 1px var(--studio-selected-line); }
.library-layout :is(.loop-card, .history-chip):focus-visible { outline:2px solid var(--body-text-color); outline-offset:1px; }
.loop-card svg, .card-blank { display:block; width:100%; height:88px; border-radius:5px; background:var(--studio-roll); }
.variant-strip svg, .variant-strip .card-blank { height:56px; }
.card-blank { display:grid; place-items:center; color:var(--studio-muted); }
.card-model, .card-prompt { display:block; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.card-model { margin-top:.4rem; color:var(--body-text-color); font-size:.85rem; font-weight:700; }
[aria-pressed=true] .card-model { color:var(--studio-selected-title); }
.card-variant { white-space:nowrap; font-weight:600; }
.card-line { display:flex; justify-content:space-between; gap:.4rem; }
.card-star { color:var(--studio-star); white-space:nowrap; }
.card-empty { grid-column:1/-1; margin:0; padding:1rem 0; color:color-mix(in srgb, var(--body-text-color) 75%, transparent); }
#favorite-actions { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); align-items:stretch; gap:.8rem; }
#favorite-actions > * { width:100%; min-width:0; height:auto; padding-inline:.5rem; }
:is(#favorite-actions, #variant-grid) .midi-action { background:#2563eb; color:#fff; }
.midi-action { flex-wrap:nowrap !important; }
.midi-action::before { content:""; flex:none; width:1.1em; height:1.1em; margin-right:.45em; background:currentColor; mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3v12m-5-5 5 5 5-5M4 20h16'/%3E%3C/svg%3E") center/contain no-repeat; }
:is(#favorite-actions, #variant-grid) .midi-action:hover:not(:disabled) { background:#1d4ed8; }
#variant-grid .star-action { box-shadow:inset 0 0 0 1px #d99a1c; background:transparent; color:var(--studio-star); }
#variant-grid .star-action:hover:not(:disabled) { background:color-mix(in srgb, #d99a1c 20%, transparent); }
:is(#favorite-actions, #variant-grid) .star-action.starred { box-shadow:none; background:#f5b82e; color:#2b1c00; }
:is(#favorite-actions, #variant-grid) .star-action.starred:hover:not(:disabled) { background:#ffcb52; }
.settings-card { border:1px solid var(--border-color-primary); border-radius:14px; padding:1rem !important; background:var(--block-background-fill); }
.settings-feedback { border-left:3px solid var(--color-accent); padding-left:.8rem; overflow-wrap:anywhere; }
#settings-cards { align-items:stretch; gap:1rem; }
@media (max-width:600px) { .library-layout { flex-direction:column-reverse !important; } :is(.library-main, .library-sidebar) { width:100% !important; } .library-layout .session-list { max-height:330px; } #favorite-actions { grid-template-columns:repeat(2,minmax(0,1fr)); } }
"""


@dataclass(frozen=True)
class CardView:
    slot_id: str
    title: str
    status: str
    progress: str
    audio_path: str | None
    midi_path: str | None
    metadata: str
    warning: str
    favorite: bool
    audio_retry_visible: bool
    favorite_enabled: bool = False
    piano_roll: Any = None


@dataclass(frozen=True)
class AppView:
    session_id: str | None
    cards: tuple[CardView, ...]
    generate_enabled: bool = True
    notice: str = ""
    accounting: str = "Cost unavailable"
    error: ErrorView | None = None
    cards_visible: bool = True


@dataclass(frozen=True)
class LibraryView:
    history_cards: tuple[dict[str, Any], ...] = ()
    notice: str = ""
    deletion_failed: bool = False
    session_gone: bool = False


@dataclass(frozen=True)
class PeekView:
    """One loop of a saved session, previewed without opening the session."""

    title: str = "Select a session to preview it."
    card: CardView | None = None
    variants: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class FavoritesView:
    cards: tuple[dict[str, Any], ...]
    selection: str | None
    card: CardView | None
    title: str = "No favorite loops yet."
    notice: str = ""


def favorite_eligible(manifest: SessionManifest, slot: VariantSlot, store: Any) -> bool:
    """A favorite can be added only when its saved MIDI remains accessible."""
    if slot.state is not SlotState.SUCCEEDED or slot.midi is not MidiState.READY:
        return False
    if not slot.artifacts.midi:
        return False
    try:
        store.artifact_path(manifest.session_id, slot.artifacts.midi)
    except (ContainmentError, StorageError, OSError):
        return False
    return True


@dataclass(frozen=True)
class ControlView:
    model_choices: tuple[str, ...]
    model_value: str | None
    mode: str
    temperature_value: float
    requested_temperature: float
    temperature_visible: bool
    temperature_interactive: bool
    thinking_visible: bool
    thinking_value: bool
    effort_choices: tuple[str, ...]
    effort_value: str | None
    effort_visible: bool
    notice: str = ""
    context_visible: bool = False


def _empty_card(slot_id: str) -> CardView:
    return CardView(
        slot_id,
        f"Variant {int(slot_id)}",
        "Waiting",
        "Queued",
        None,
        None,
        "Parameters will appear here.",
        "",
        False,
        False,
    )


def _blank_view(
    enabled: bool, notice: str = "", error: ErrorView | None = None
) -> AppView:
    """Results with no session, used when the displayed session is gone."""
    return AppView(
        None,
        tuple(_empty_card(s) for s in VariantSlot.SLOT_IDS[:DEFAULT_VARIATIONS]),
        enabled,
        notice,
        error=error,
        cards_visible=error is None,
    )


def _slot_metadata(manifest: SessionManifest) -> str:
    settings = manifest.settings
    controls = []
    if settings.effort:
        controls.append(f"effort {settings.effort}")
    elif settings.extended_thinking:
        controls.append("thinking")
    if settings.effective_temperature is not None:
        controls.append(f"temperature {settings.effective_temperature:g}")
    if settings.ollama_num_ctx is not None:
        controls.append(f"context {settings.ollama_num_ctx:,}")
    return " · ".join(
        [settings.provider, settings.model, *(controls or ["model defaults"])]
    )


def _context_window(value: Any) -> int | None:
    """Map a context preset to ``num_ctx``; the default preset sends none."""
    if value in (None, "", OLLAMA_DEFAULT_CONTEXT):
        return None
    for size in CONTEXT_WINDOW_PRESETS:
        if value == str(size):
            return size
    raise ValueError(f"unknown context window preset: {value!r}")


def _card_view(
    manifest: SessionManifest,
    slot: VariantSlot,
    published: dict[str, Path | None],
    store: Any | None = None,
) -> CardView:
    from .services import audio_retry_allowed

    progress = slot.progress
    fraction = (
        f" · {round(progress.fraction * 100):d}%"
        if progress and progress.fraction is not None
        else ""
    )
    status = {
        SlotState.QUEUED: "Queued",
        SlotState.GENERATING: "Generating variations",
        SlotState.PROCESSING_MIDI: "Processing MIDI",
        SlotState.SUCCEEDED: "Ready",
        SlotState.FAILED: "Failed",
        SlotState.INTERRUPTED: "Interrupted",
    }[slot.state]
    warnings = [*slot.warnings]
    if slot.audio.failure:
        warnings.append(slot.audio.failure.message)
    figure = None
    if store is not None and slot.artifacts.loop:
        try:
            from .piano_roll import build_loop_figure

            loop_path = store.artifact_path(manifest.session_id, slot.artifacts.loop)
            figure = build_loop_figure(
                json.loads(loop_path.read_text(encoding="utf-8"))
            )
        except (StorageError, OSError, ValueError, TypeError, AttributeError):
            warnings.append(
                "Interactive piano roll unavailable; showing saved image if available."
            )
    if figure is None and published.get("piano_roll"):
        with suppress(OSError, ValueError):
            import plotly.graph_objects as go

            encoded = base64.b64encode(published["piano_roll"].read_bytes()).decode(
                "ascii"
            )
            figure = go.Figure(go.Image(source=f"data:image/png;base64,{encoded}"))
            figure.update_layout(
                height=220,
                margin={"l": 0, "r": 0, "t": 0, "b": 0},
                xaxis={"visible": False},
                yaxis={"visible": False},
            )
    unavailable = [
        label
        for kind, label, ref in (
            ("piano_roll", "piano roll", slot.artifacts.piano_roll),
            ("audio", "audio preview", slot.artifacts.audio),
            ("midi", "MIDI", slot.artifacts.midi),
        )
        if ref and not published.get(kind) and (kind != "piano_roll" or figure is None)
    ]
    if unavailable:
        warnings.append(f"Unavailable: {', '.join(unavailable)}.")
    return CardView(
        slot.slot_id,
        f"Variant {int(slot.slot_id)}",
        status,
        f"{progress.message if progress and progress.message else status}{fraction}",
        str(published["audio"]) if published.get("audio") else None,
        str(published["midi"]) if published.get("midi") else None,
        _slot_metadata(manifest),
        "\n".join(dict.fromkeys(warnings)),
        slot.favorite,
        audio_retry_allowed(store, manifest.session_id, slot)
        if store is not None
        else slot.audio_retryable,
        slot.favorite or bool(store and favorite_eligible(manifest, slot, store)),
        figure,
    )


def _accounting(manifest: SessionManifest) -> str:
    batch = manifest.batch
    parts = [
        f"Cost ${batch.total_cost:.6f}"
        if batch.total_cost is not None
        else "Cost unavailable"
    ]
    for label, value in (
        ("Input", batch.input_tokens),
        ("Output", batch.output_tokens),
        ("Total", batch.total_tokens),
    ):
        if value is not None:
            parts.append(f"{label} {value:,} tokens")
    return " · ".join(parts)


def _view_for_manifest(
    manifest: SessionManifest,
    *,
    store: Any | None = None,
    generate_enabled: bool | None = None,
    notice: str = "",
    can_generate: bool = False,
) -> AppView:
    cards = []
    failure = manifest.batch.failure
    for slot in manifest.slots:
        published = _slot_paths(store, manifest, slot)
        cards.append(_card_view(manifest, slot, published, store))
    return AppView(
        manifest.session_id,
        tuple(cards),
        manifest.terminal if generate_enabled is None else generate_enabled,
        notice,
        _accounting(manifest),
        describe_failure(failure, manifest.settings, can_generate=can_generate)
        if failure
        else None,
        # A failed batch has nothing to play, so its empty cards only hide the error.
        failure is None,
    )


def _slot_paths(
    store: Any, manifest: SessionManifest, slot: VariantSlot
) -> dict[str, Path | None]:
    """Resolve available manifest artifacts directly beneath the session root."""
    paths: dict[str, Path | None] = {"piano_roll": None, "audio": None, "midi": None}
    if store is not None:
        for kind in paths:
            reference = getattr(slot.artifacts, kind)
            if reference:
                with suppress(ContainmentError, OSError, AttributeError):
                    paths[kind] = store.artifact_path(manifest.session_id, reference)
    return paths


def _library_view(service: Any) -> LibraryView:
    store = getattr(service, "store", None)
    return LibraryView(tuple(session_card(store, m) for m in service.history()))


def _audio_retry_notice(error: Exception) -> str:
    from .services import ActiveSessionError

    if isinstance(error, ActiveSessionError):
        return "Another generation is running. Retry audio when it finishes."
    if isinstance(error, ValueError):
        return "Audio retry needs saved MIDI and a failed, unavailable, interrupted, or missing preview."
    if isinstance(error, ContainmentError):
        return "The saved MIDI file is missing, so audio cannot be retried."
    return "Audio retry could not start. Check the local audio tools."


class StudioController:
    def __init__(self, service: Any, catalog: Any, credentials: Any) -> None:
        self.service, self.catalog, self.credentials = (
            service,
            catalog,
            credentials,
        )

    def _view(
        self,
        manifest: SessionManifest,
        *,
        enabled: bool,
        notice: str = "",
        can_generate: bool = False,
    ) -> AppView:
        return _view_for_manifest(
            manifest,
            store=self.service.store,
            generate_enabled=enabled,
            notice=notice,
            can_generate=can_generate,
        )

    @staticmethod
    def validate_prompt(prompt: str) -> str | None:
        return (
            None
            if isinstance(prompt, str) and prompt.strip()
            else "Enter a description before generating."
        )

    def _settings(
        self,
        prompt: str,
        key: str,
        scale: str,
        provider: str,
        model: str,
        temperature: float,
        requested_temperature: float,
        thinking: bool,
        effort: str | None,
        context_window: Any = None,
        variation_count: int = DEFAULT_VARIATIONS,
    ) -> SessionSettings:
        capability = self.catalog.lookup(provider, model)
        if not capability.available:
            raise ValueError(capability.error or "The selected model is not ready.")
        thinking, effort = capability.reasoning(thinking, effort)
        # The slider holds the user's choice unless it shows a fixed thinking
        # temperature; the requested state keeps the choice in that case.
        requested = (
            requested_temperature
            if _fixes_temperature(capability, thinking)
            else temperature
        )
        return SessionSettings(
            prompt=prompt,
            variation_count=variation_count,
            key=key,
            scale=scale,
            provider=provider,
            model=model,
            requested_temperature=requested
            if capability.temperature_supported
            else None,
            effective_temperature=capability.effective_temperature(requested, thinking),
            extended_thinking=thinking,
            effort=effort,
            ollama_num_ctx=_context_window(context_window)
            if provider == "Ollama"
            else None,
        )

    def _stream_session(
        self, session_id: str, initial: SessionManifest
    ) -> Iterator[AppView]:
        yield self._view(initial, enabled=False)
        shown = initial
        while self.service.active_session_id == session_id:
            event = next(self.service.events(session_id, timeout=0.25), None)
            if event is None:
                continue
            # Each event contains the full session. Skip snapshots that became
            # stale while Gradio was rendering the previous set of cards.
            latest = event.manifest
            for pending in self.service.events(session_id, timeout=0):
                latest = pending.manifest
            if latest != shown:
                shown = latest
                yield self._view(shown, enabled=False)
        final = self.service.wait(session_id)
        if not final.terminal:
            # Neither the result nor its failure could be saved.
            raise StorageError("session ended without a saved result")
        yield self._view(final, enabled=True, can_generate=True)

    def generate(
        self,
        prompt: str,
        key: str,
        scale: str,
        provider: str,
        model: str,
        temperature: float,
        requested_temperature: float,
        thinking: bool,
        effort: str | None,
        context_window: Any = None,
        variation_count: int = DEFAULT_VARIATIONS,
    ) -> Iterator[AppView]:
        from .core_adapter import diagnostic
        from .services import ActiveSessionError

        if error := self.validate_prompt(prompt):
            yield _blank_view(True, error)
            return
        manifest = None
        try:
            capability = self.catalog.lookup(provider, model)
            if not capability.available:
                yield _blank_view(True, error=model_not_ready(capability.error))
                return
            manifest = self.service.create_session(
                self._settings(
                    prompt,
                    key,
                    scale,
                    provider,
                    model,
                    temperature,
                    requested_temperature,
                    thinking,
                    effort,
                    context_window,
                    variation_count,
                )
            )
            yield from self._stream_session(manifest.session_id, manifest)
        except ActiveSessionError:
            yield _blank_view(True, error=GENERATION_RUNNING)
        except Exception as error:
            if manifest is not None:
                shown = SESSION_LOST
            elif isinstance(error, (OSError, StorageError)):
                shown = SAVE_FAILED
            else:
                shown = START_FAILED
            _LOGGER.warning(
                "%s %s",
                shown.message,
                diagnostic(error),
                exc_info=tracebacks_enabled(),
            )
            yield _blank_view(True, error=shown)

    def retry_audio(self, session_id: str, slot_id: str) -> Iterator[AppView]:
        try:
            yield from self._stream_session(
                session_id, self.service.retry_audio(session_id, slot_id)
            )
        except Exception as error:
            enabled = not self.service.generation_active
            try:
                manifest = self.service.store.load(session_id)
            except (StorageError, ContainmentError, OSError):
                # Another tab may have deleted this session.
                yield _blank_view(
                    enabled, "This session is no longer available. Open History."
                )
                return
            yield self._view(
                manifest, enabled=enabled, notice=_audio_retry_notice(error)
            )

    def toggle_favorite(self, session_id: str | None, slot_id: str) -> AppView:
        from .services import ActiveSessionError

        notice = ""
        try:
            if not session_id or self.service.generation_active:
                raise ValueError("No available session")
            manifest = self.service.store.load(session_id)
            slot = manifest.slot(slot_id)
            if not slot.favorite and not favorite_eligible(
                manifest, slot, self.service.store
            ):
                raise ValueError("MIDI unavailable")
            manifest = self.service.set_favorite(session_id, slot_id)
        except (
            ValueError,
            KeyError,
            StorageError,
            ContainmentError,
            ActiveSessionError,
            OSError,
        ):
            notice = "This loop cannot be favorited right now. Refresh the library and try again."
            try:
                manifest = self.service.store.load(session_id) if session_id else None
            except (StorageError, ContainmentError, OSError):
                manifest = None
        if manifest is None:
            return _blank_view(not self.service.generation_active, notice)
        return self._view(
            manifest, enabled=not self.service.generation_active, notice=notice
        )

    def favorites_view(
        self,
        selection: str | None = None,
        previous: tuple[str, ...] = (),
        *,
        entering: bool = False,
        notice: str = "",
    ) -> FavoritesView:
        favorites = self.service.favorites()
        identities = tuple(f"{m.session_id}|{slot}" for m, slot in favorites)
        if entering:
            selection = None
        if selection not in identities:
            if selection in previous:
                old_index = previous.index(selection)
                selection = next(
                    (item for item in previous[old_index + 1 :] if item in identities),
                    None,
                ) or next(
                    (
                        item
                        for item in reversed(previous[:old_index])
                        if item in identities
                    ),
                    None,
                )
            selection = (
                selection if selection in identities else next(iter(identities), None)
            )
        if selection is None:
            return FavoritesView((), None, None, notice=notice)
        manifest, slot_id = favorites[identities.index(selection)]
        slot = manifest.slot(slot_id)
        published = _slot_paths(self.service.store, manifest, slot)
        card = _card_view(manifest, slot, published, self.service.store)
        return FavoritesView(
            tuple(
                favorite_card(
                    self.service.store, m, m.slot(item), current=identity == selection
                )
                for (m, item), identity in zip(favorites, identities, strict=True)
            ),
            selection,
            card,
            f"### {manifest.title} · Variant {int(slot_id)}\n{manifest.created_at:%Y-%m-%d %H:%M} · {_slot_metadata(manifest)}",
            notice,
        )

    def reopen(self, session_id: str) -> AppView:
        return self._view(
            self.service.store.load(session_id),
            enabled=not self.service.generation_active,
        )

    def history(self) -> LibraryView:
        return _library_view(self.service)

    def peek(self, session_id: str | None, slot_id: str | None = None) -> PeekView:
        """Preview one saved loop, defaulting to the one on the session's card."""
        if not session_id:
            return PeekView()
        store = self.service.store
        try:
            manifest = store.load(session_id)
        except (StorageError, OSError):
            return PeekView("That session is unavailable.")
        slot = manifest.slot(slot_id) if slot_id else cover_slot(manifest)
        published = _slot_paths(store, manifest, slot)
        return PeekView(
            f"### {manifest.title}\n{manifest.created_at:%Y-%m-%d %H:%M} · "
            f"{manifest.settings.key} {manifest.settings.scale} · "
            f"{_slot_metadata(manifest)}",
            _card_view(manifest, slot, published, store),
            tuple(variant_card(store, session_id, item) for item in manifest.slots),
        )

    def delete_session(self, session_id: str) -> LibraryView:
        from .services import ActiveSessionError

        deletion_failed = False
        session_gone = False
        try:
            self.service.delete_session(session_id)
        except (ActiveSessionError, SessionBusyError):
            notice = "This session is still working. Try again when it finishes."
        except ContainmentError:
            notice = "This session was already deleted or is missing."
            session_gone = True
        except StorageError:
            notice = "Could not delete this session."
            deletion_failed = True
        else:
            notice = ""
        return replace(
            _library_view(self.service),
            notice=notice,
            deletion_failed=deletion_failed,
            session_gone=session_gone,
        )

    @staticmethod
    def audio_status() -> str:
        from .core_adapter import CoreAdapter

        ready, message = CoreAdapter.system_audio_readiness()
        return (
            "**Tools ready** · MIDI works without audio previews."
            if ready
            else f"**Unavailable** · {message}\n\nMIDI still works."
        )

    def cloud_credentials_status(self) -> str:
        """Show credential sources without implying provider authentication."""
        names = {
            "openai": "OpenAI",
            "anthropic": "Anthropic",
            "google": "Gemini",
            "openrouter": "OpenRouter",
        }
        statuses = self.credentials.statuses()
        sources: dict[str, list[str]] = {}
        for provider, name in names.items():
            sources.setdefault(statuses[provider].label(), []).append(name)
        return "\n\n".join(
            f"**{source}**\n\n" + "\n".join(f"- {name}" for name in providers)
            for source, providers in sources.items()
        )

    def save_credentials(
        self,
        openai: str,
        anthropic: str,
        google: str,
        ollama: str,
        openrouter: str = "",
    ) -> None:
        for provider, value in (
            ("openai", openai),
            ("anthropic", anthropic),
            ("google", google),
            ("openrouter", openrouter),
            ("ollama", ollama),
        ):
            # Blank fields keep the current value; use Clear to remove overrides.
            if value and value.strip():
                self.credentials.set_override(provider, value)

    def clear_credentials(self) -> None:
        for provider in SUPPORTED_PROVIDERS:
            self.credentials.clear_override(provider)

    def clear_ollama_host(self) -> None:
        """Restore the environment/default host without clearing cloud keys."""
        self.credentials.clear_override("ollama")

    def control_view(
        self,
        provider: str,
        model: str | None = None,
        *,
        previous_mode: str | None = None,
        requested_temperature: float = DEFAULT_TEMPERATURE,
        thinking: bool = False,
        effort: str | None = None,
    ) -> ControlView:
        """Derive controls from Core metadata for the selected model.

        ``requested_temperature`` is the user's last freely chosen value; it is
        kept across models and shown unless the model fixes the temperature
        while thinking.
        """
        choices, capability = self.catalog.select_model(provider, model)
        selected = capability.model if capability else None
        if capability is None or not capability.available:
            return ControlView(
                choices,
                selected,
                "temperature",
                requested_temperature,
                requested_temperature,
                False,
                False,
                False,
                False,
                (),
                None,
                False,
                notice=capability.error if capability else "",
                context_visible=provider == "Ollama",
            )
        mode, efforts = capability.control_mode, tuple(capability.effort_choices)
        # The toggle state carries over only between models that offer it; an
        # effort carries over when the new model offers the same level.
        thinking = thinking and previous_mode == mode == "thinking"
        effort = effort if effort in efforts else (efforts[0] if efforts else None)
        locked = _temperature_locked(capability, thinking, effort)
        return ControlView(
            choices,
            selected,
            mode,
            capability.thinking_fixed_temperature if locked else requested_temperature,
            requested_temperature,
            capability.temperature_supported,
            not locked,
            mode == "thinking",
            thinking,
            efforts,
            effort,
            mode == "effort",
            context_visible=provider == "Ollama",
        )

    def temperature_locked(
        self, provider: str, model: str, thinking: bool, effort: str | None = None
    ) -> bool:
        """Whether the slider shows a fixed thinking temperature, not a choice."""
        try:
            capability = self.catalog.lookup(provider, model)
        except Exception:
            return False
        return _temperature_locked(capability, thinking, effort)

    def refresh_ollama(self, host: str) -> tuple[OllamaReadiness, str]:
        # Discover models on the same host generation will use: a typed host
        # becomes the in-memory override, otherwise the saved override or
        # environment value applies.
        if host and host.strip():
            self.credentials.set_override("ollama", host)
        readiness = self.catalog.refresh_ollama(self.credentials.resolve("ollama"))
        notice = (
            f"Ollama ready · {len(readiness.models)} model(s) discovered."
            if readiness.available
            else f"Ollama unavailable: {readiness.error or 'check the configured host.'}"
        )
        return readiness, f"{notice} · Host: {readiness.host}"


def _temperature_locked(capability: Any, thinking: bool, effort: str | None) -> bool:
    """Whether the UI choice makes Core send the model's fixed temperature."""
    try:
        use_thinking, _ = capability.reasoning(thinking, effort)
    except ValueError:  # a level left over from the previous model
        return False
    return _fixes_temperature(capability, use_thinking)


def _fixes_temperature(capability: Any, use_thinking: bool) -> bool:
    return (
        use_thinking
        and capability.temperature_supported
        and capability.thinking_fixed_temperature is not None
    )


def _update(value: Any = _UNSET, **kwargs: Any) -> Any:
    import gradio as gr

    if value is not _UNSET:
        kwargs["value"] = value
    return gr.update(**kwargs)


def _piano_roll_value(figure: Any) -> Any:
    """Show the blank grid in place of a missing roll so plots never collapse."""
    if figure is not None:
        return figure
    from .piano_roll import empty_piano_roll

    return empty_piano_roll()


def _error_values(error: ErrorView | None) -> list[Any]:
    """Return updates for the error card: its text, then one button."""
    if error is None:
        return [
            _update(visible=False),
            "",
            *[_update(visible=False)] * len(ErrorAction),
        ]
    next_step = f"<p>{html.escape(error.next_step)}</p>" if error.next_step else ""
    note = (
        '<p class="error-note">See terminal for full error.</p>' if error.logged else ""
    )
    return [
        _update(visible=True),
        f'<div class="error-text" role="alert"><div><strong>{html.escape(error.message)}'
        f"</strong>{next_step}</div>{note}</div>",
        *(_update(visible=action is error.action) for action in ErrorAction),
    ]


def _view_values(view: AppView) -> list[Any]:
    values: list[Any] = []
    # Gradio requires fixed outputs. Clear unused players when a smaller batch opens.
    for index, slot_id in enumerate(VariantSlot.SLOT_IDS):
        visible = index < len(view.cards)
        card = view.cards[index] if visible else _empty_card(slot_id)
        values.extend(
            [
                f"### {card.title} · {card.status}",
                _update(
                    card.progress,
                    visible=card.status != "Ready" and card.progress != card.status,
                ),
                _update(card.warning, visible=bool(card.warning)),
                _piano_roll_value(card.piano_roll) if visible else None,
                card.audio_path,
                _update(card.midi_path, visible=bool(card.midi_path)),
                _update(
                    "★ Favorited" if card.favorite else "☆ Favorite",
                    elem_classes=["star-action", *(["starred"] * card.favorite)],
                    interactive=view.generate_enabled and card.favorite_enabled,
                ),
                _update(
                    "Retry audio",
                    visible=card.audio_retry_visible,
                    interactive=view.generate_enabled,
                ),
                _update(visible=visible),
            ]
        )
    return [
        *values,
        _update(view.cards[0].metadata, visible=bool(view.session_id)),
        view.session_id,
        view.notice,
        _update(
            view.accounting,
            visible=view.cards_visible or view.accounting != AppView.accounting,
        ),
        _update(visible=view.cards_visible),
        *_error_values(view.error),
        _update(interactive=view.generate_enabled),
    ]


def _audio_retry_callback(
    controller: StudioController, slot_id: str
) -> Callable[[str], Iterator[list[Any]]]:
    # Gradio streams only when the callback itself is a generator function.
    def retry(session_id: str) -> Iterator[list[Any]]:
        for view in controller.retry_audio(session_id, slot_id):
            yield [*_view_values(view), f"{session_id}|{slot_id}"]

    return retry


def _favorites_values(view: FavoritesView) -> tuple[Any, ...]:
    card = view.card
    return (
        _update(cards=list(view.cards)),
        view.selection,
        tuple(item["id"] for item in view.cards),
        view.title,
        _update(card.warning if card else "", visible=bool(card and card.warning)),
        _piano_roll_value(card.piano_roll if card else None),
        card.audio_path if card else None,
        _update(
            card.midi_path if card else None,
            interactive=bool(card and card.midi_path),
        ),
        _update(interactive=bool(card)),
        _update(interactive=bool(card)),
        view.notice,
        card.audio_path if card else None,
        _update(visible=bool(card and card.audio_retry_visible)),
    )


def _control_values(view: ControlView) -> tuple[Any, ...]:
    return (
        _update(choices=list(view.model_choices), value=view.model_value),
        _update(
            view.temperature_value,
            visible=view.temperature_visible,
            interactive=view.temperature_interactive,
        ),
        view.requested_temperature,
        _update(view.thinking_value, visible=view.thinking_visible),
        _update(
            choices=list(view.effort_choices),
            value=view.effort_value,
            visible=view.effort_visible,
        ),
        view.mode,
        _update(visible=view.context_visible),
    )


def _build_card(gr: Any, slot_id: str) -> dict[str, Any]:
    with gr.Column(
        elem_classes=["variant-card"],
        key=f"card-{slot_id}",
        min_width=0,
        visible=int(slot_id) <= DEFAULT_VARIATIONS,
    ) as column:
        status = gr.Markdown(f"### Variant {int(slot_id)} · Waiting")
        progress = gr.Markdown("Queued")
        warning = gr.Markdown(visible=False)
        # A blank grid makes Gradio load Plotly while the page is idle, so
        # the first variant's roll draws without that delay.
        image = gr.Plot(
            value=_piano_roll_value(None),
            label=f"Piano roll for Variant {int(slot_id)}",
            show_label=False,
            elem_classes=["piano-roll"],
        )
        audio = gr.Audio(
            type="filepath",
            interactive=False,
            loop=True,
            buttons=["download"],
            label=f"Audio preview for Variant {int(slot_id)}",
            elem_id=f"variant-audio-{slot_id}",
            elem_classes=["variant-audio"],
        )
        audio.play(
            fn=None,
            js=_exclusive_audio_js(f"variant-audio-{slot_id}"),
            queue=False,
            api_visibility="private",
        )
        with gr.Row():
            midi = gr.DownloadButton(
                "Download MIDI", visible=False, size="sm", elem_classes=["midi-action"]
            )
            favorite, audio_retry = (
                gr.Button(
                    "☆ Favorite",
                    size="sm",
                    interactive=False,
                    elem_classes=["star-action"],
                ),
                gr.Button("Retry audio", size="sm", visible=False),
            )
    return {
        "column": column,
        "status": status,
        "progress": progress,
        "warning": warning,
        "image": image,
        "audio": audio,
        "midi": midi,
        "favorite": favorite,
        "audio_retry": audio_retry,
    }


def _exclusive_audio_js(player_id: str) -> str:
    """Restart the selected preview and pause others, including shadow DOM media."""
    return """() => {
        const updateAudio = (root, restart) => {
            root.querySelectorAll("audio").forEach(audio => {
                if (restart) audio.currentTime = 0;
                else audio.pause();
            });
            root.querySelectorAll("*").forEach(element => {
                if (element.shadowRoot) updateAudio(element.shadowRoot, restart);
            });
        };
        document.querySelectorAll("#variant-grid .variant-audio, #favorite-audio, #history-audio").forEach(player => {
            updateAudio(player, player.id === "SELECTED");
        });
        return [];
    }""".replace("SELECTED", player_id)


_PAUSE_AUDIO_JS = """(...args) => {
    const pause = root => {
        root.querySelectorAll('audio').forEach(audio => audio.pause());
        root.querySelectorAll('*').forEach(element => {
            if (element.shadowRoot) pause(element.shadowRoot);
        });
    };
    pause(document);
    return args;
}"""

# Plotly cannot measure a roll in a hidden tab, so a roll misses any window
# resize until its tab is back on screen.
_RESIZE_ROLLS_JS = """() => {
    setTimeout(() => window.dispatchEvent(new Event("resize")), 50);
    return [];
}"""


def create_app(
    service: Any | None = None,
    catalog: Any | None = None,
    credentials: Any | None = None,
) -> Any:
    """Create the fixed-topology Studio Blocks app without launching a server."""
    import gradio as gr

    credentials = credentials or getattr(service, "credentials", None)
    if credentials is None:
        from .credentials import CredentialStore

        credentials = CredentialStore()
    catalog = catalog or getattr(service, "catalog", None)
    if catalog is None:
        from .catalog import ModelCatalog

        catalog = ModelCatalog()
    if service is None:
        from .services import StudioService

        service = StudioService(catalog=catalog, credentials=credentials)
    if hasattr(service, "recover"):
        service.recover()
    controller = StudioController(
        service,
        catalog,
        credentials,
    )
    providers = tuple(catalog.providers())
    provider_value = (
        DEFAULT_PROVIDER
        if DEFAULT_PROVIDER in providers
        else (providers[0] if providers else None)
    )
    controls = (
        controller.control_view(provider_value)
        if provider_value
        else ControlView(
            (),
            None,
            "temperature",
            0.7,
            0.7,
            False,
            False,
            False,
            False,
            (),
            None,
            False,
        )
    )

    with gr.Blocks(title="Conductor Studio", analytics_enabled=False) as app:
        with gr.Column():
            gr.Markdown("# Conductor Studio", elem_id="app-title")
            active_session = gr.State(None)
            favorite_selection = gr.State(None)
            favorite_order = gr.State(())
            favorite_audio_path = gr.State(None)
            peek_loaded = gr.State(None)
            audio_retry_selection = gr.State(None)
            control_mode = gr.State(controls.mode)
            requested_temperature = gr.State(controls.requested_temperature)
            with gr.Tabs(selected="generate") as tabs:
                with gr.Tab("Generate", id="generate"):
                    # Musical loop parameters on the left, generation
                    # parameters on the right, side by side.
                    with gr.Row(elem_id="generation-controls"):
                        with gr.Column(scale=1, elem_id="loop-controls"):
                            gr.Markdown("## Loop Parameters")
                            key = gr.Dropdown(
                                [
                                    "C",
                                    "C#",
                                    "D",
                                    "D#",
                                    "E",
                                    "F",
                                    "F#",
                                    "G",
                                    "G#",
                                    "A",
                                    "A#",
                                    "B",
                                ],
                                value="C",
                                label="Key",
                            )
                            scale = gr.Dropdown(
                                ["Major", "Minor"], value="Major", label="Scale"
                            )
                            prompt = gr.Textbox(
                                value=DEFAULT_PROMPT,
                                label="Description",
                                lines=1,
                                placeholder="A warm four-bar synth motif...",
                            )
                            variation_count = gr.Slider(
                                MIN_VARIATIONS,
                                MAX_VARIATIONS,
                                value=DEFAULT_VARIATIONS,
                                step=1,
                                precision=0,
                                label="Variations",
                            )
                        with gr.Column(scale=1, elem_id="model-controls"):
                            gr.Markdown("## Generation Parameters")
                            provider = gr.Dropdown(
                                providers, value=provider_value, label="Provider"
                            )
                            model = gr.Dropdown(
                                controls.model_choices,
                                value=controls.model_value,
                                label="Model",
                            )
                            temperature = gr.Slider(
                                0.0,
                                1.0,
                                value=controls.temperature_value,
                                step=0.1,
                                label="Temperature",
                                visible=controls.temperature_visible,
                                interactive=controls.temperature_interactive,
                            )
                            thinking = gr.Checkbox(
                                value=controls.thinking_value,
                                visible=controls.thinking_visible,
                                label="Extended thinking",
                                info="Reasoning",
                                elem_classes=["thinking-toggle"],
                            )
                            effort = gr.Dropdown(
                                controls.effort_choices,
                                value=controls.effort_value,
                                visible=controls.effort_visible,
                                label="Reasoning effort",
                                # A model pick can reach the server twice, both
                                # carrying the previous model's level after the
                                # first has replaced the choices. Accept it here;
                                # control_view replaces a level the model lacks,
                                # and reasoning() refuses one at generation.
                                allow_custom_value=True,
                            )
                            with gr.Accordion(
                                "Advanced Settings",
                                open=False,
                                visible=controls.context_visible,
                            ) as advanced_settings:
                                context_window = gr.Dropdown(
                                    list(CONTEXT_WINDOW_CHOICES),
                                    value=OLLAMA_DEFAULT_CONTEXT,
                                    label="Ollama Context Size",
                                )
                    generate = gr.Button("Generate Variations", variant="primary")
                    notice = gr.Markdown()
                    # Opening a saved session switches here and fills this same surface.
                    with gr.Column(elem_id="results"):
                        with gr.Column(
                            visible=False, elem_classes=["error-card"]
                        ) as error_card:
                            error_text = gr.HTML()
                            # One button per action keeps each click handler fixed;
                            # a view shows at most one of them.
                            error_buttons = {
                                action: gr.Button(
                                    action.value, size="md", visible=False
                                )
                                for action in ErrorAction
                            }
                        session_metadata = gr.Markdown(visible=False)
                        with gr.Column() as batch_cards:
                            gr.Markdown(
                                "Piano rolls · 4 bars · sixteenth-note resolution · color intensity follows velocity"
                            )
                            with gr.Row(elem_id="variant-grid") as variant_grid:
                                cards = [
                                    _build_card(gr, slot)
                                    for slot in VariantSlot.SLOT_IDS
                                ]
                        accounting = gr.Markdown(
                            "Cost unavailable", elem_classes=["accounting"]
                        )
                with (
                    gr.Tab("History", id="history") as history_tab,
                    gr.Row(elem_id="history-layout", elem_classes=["library-layout"]),
                ):
                    with gr.Column(elem_classes=["library-main"], scale=3):
                        peek_title = gr.Markdown(PeekView().title)
                        peek_warning = gr.Markdown(visible=False)
                        peek_image = gr.Plot(
                            value=_piano_roll_value(None),
                            label="Session piano roll",
                            show_label=False,
                            elem_classes=["piano-roll"],
                        )
                        peek_audio = gr.Audio(
                            type="filepath",
                            interactive=False,
                            loop=True,
                            buttons=["download"],
                            label="Session audio preview",
                            elem_id="history-audio",
                        )
                        peek_audio.play(
                            fn=None,
                            js=_exclusive_audio_js("history-audio"),
                            queue=False,
                            api_visibility="private",
                        )
                        peek_variant = gr.HTML(
                            label="Session variants",
                            html_template=VARIANT_TEMPLATE,
                            js_on_load=CARD_JS,
                            apply_default_css=False,
                            padding=False,
                            cards=[],
                        )
                        with gr.Row():
                            open_history = gr.Button(
                                "Open session", variant="primary", interactive=False
                            )
                            delete = gr.Button(
                                "Delete session permanently",
                                variant="stop",
                                interactive=False,
                            )
                        history_notice = gr.HTML()
                    with gr.Column(elem_classes=["library-sidebar"], scale=1):
                        gr.Markdown("### Saved sessions")
                        # The value is the selected session ID.
                        history_choice = gr.HTML(
                            label="Saved sessions",
                            html_template=HISTORY_TEMPLATE,
                            js_on_load=HISTORY_JS,
                            apply_default_css=False,
                            padding=False,
                            elem_id="history-sessions",
                            cards=[],
                        )
                with (
                    gr.Tab("Favorites", id="favorites") as favorites_tab,
                    gr.Row(elem_classes=["library-layout"]),
                ):
                    with gr.Column(elem_classes=["library-main"], scale=3):
                        favorite_title = gr.Markdown("No favorite loops yet.")
                        favorite_warning = gr.Markdown(visible=False)
                        favorite_image = gr.Plot(
                            value=_piano_roll_value(None),
                            label="Favorite piano roll",
                            show_label=False,
                            elem_classes=["piano-roll"],
                        )
                        favorite_audio = gr.Audio(
                            type="filepath",
                            interactive=False,
                            loop=True,
                            buttons=["download"],
                            label="Favorite audio preview",
                            elem_id="favorite-audio",
                        )
                        favorite_audio.play(
                            fn=None,
                            js=_exclusive_audio_js("favorite-audio"),
                            queue=False,
                            api_visibility="private",
                        )
                        with gr.Row(elem_id="favorite-actions"):
                            source_session = gr.Button(
                                "Open session",
                                variant="primary",
                                interactive=False,
                            )
                            favorite_midi = gr.DownloadButton(
                                "Download MIDI",
                                interactive=False,
                                elem_classes=["midi-action"],
                            )
                            unfavorite = gr.Button(
                                "★ Unfavorite",
                                interactive=False,
                                elem_classes=["star-action", "starred"],
                            )
                            favorite_audio_retry = gr.Button(
                                "Retry audio", visible=False
                            )
                            refresh_media = gr.Button("Refresh media")
                        favorite_notice = gr.Markdown()
                    with gr.Column(elem_classes=["library-sidebar"], scale=1):
                        gr.Markdown("### Favorite loops")
                        # The value is the selected loop's "session|slot" ID.
                        favorite_choice = gr.HTML(
                            label="Favorite loops",
                            html_template=FAVORITES_TEMPLATE,
                            js_on_load=FAVORITES_JS,
                            apply_default_css=False,
                            padding=False,
                            elem_id="favorite-loops",
                            cards=[],
                        )
                with gr.Tab("Settings", id="settings"):
                    with gr.Row(elem_id="settings-cards"):
                        with gr.Column(min_width=280, elem_classes=["settings-card"]):
                            gr.Markdown("### Cloud providers")
                            credential_notice = gr.Markdown(
                                controller.cloud_credentials_status(),
                                elem_id="cloud-credential-status",
                            )
                            with gr.Accordion(
                                "Change API keys", open=False
                            ) as api_keys:
                                openai_secret = gr.Textbox(
                                    type="password", label="OpenAI API key"
                                )
                                anthropic_secret = gr.Textbox(
                                    type="password", label="Anthropic API key"
                                )
                                google_secret = gr.Textbox(
                                    type="password", label="Gemini API key"
                                )
                                openrouter_secret = gr.Textbox(
                                    type="password", label="OpenRouter API key"
                                )
                                save_credentials = gr.Button(
                                    "Save keys in memory", variant="primary"
                                )
                        with gr.Column(min_width=280, elem_classes=["settings-card"]):
                            gr.Markdown("### Ollama")
                            ollama_notice = gr.Markdown(
                                "Discovery has not run yet.",
                                elem_id="ollama-status",
                                elem_classes=["settings-feedback"],
                            )
                            ollama_host = gr.Textbox(
                                label="Ollama host",
                                placeholder="http://localhost:11434",
                            )
                            with gr.Row():
                                save_host = gr.Button("Save host", variant="primary")
                                default_host = gr.Button("Use default")
                                refresh_ollama = gr.Button("Refresh models")
                    with gr.Column(elem_classes=["settings-card"]):
                        gr.Markdown("### Audio previews")
                        gr.Markdown(controller.audio_status(), elem_id="audio-status")
                    clear_credentials = gr.Button("Clear session overrides")
                    gr.Markdown("Resets keys and host to environment/default values.")

        card_outputs = [
            card[name]
            for card in cards
            for name in (
                "status",
                "progress",
                "warning",
                "image",
                "audio",
                "midi",
                "favorite",
                "audio_retry",
                "column",
            )
        ]
        app_outputs = [
            *card_outputs,
            session_metadata,
            active_session,
            notice,
            accounting,
            batch_cards,
            error_card,
            error_text,
            *error_buttons.values(),
            generate,
        ]

        def generate_event(*values: Any) -> Iterator[list[Any]]:
            for view in controller.generate(*values):
                yield _view_values(view)

        generation_inputs = [
            prompt,
            key,
            scale,
            provider,
            model,
            temperature,
            requested_temperature,
            thinking,
            effort,
            context_window,
            variation_count,
        ]
        generate_event_handle = generate.click(
            generate_event,
            generation_inputs,
            app_outputs,
            concurrency_limit=1,
            concurrency_id="generation",
            api_visibility="private",
            show_progress="full",
            show_progress_on=variant_grid,
        )
        prompt_event_handle = prompt.submit(
            generate_event,
            generation_inputs,
            app_outputs,
            concurrency_limit=1,
            concurrency_id="generation",
            api_visibility="private",
            show_progress="full",
            show_progress_on=variant_grid,
        )
        generate_again_handle = error_buttons[ErrorAction.GENERATE_AGAIN].click(
            generate_event,
            generation_inputs,
            app_outputs,
            concurrency_limit=1,
            concurrency_id="generation",
            api_visibility="private",
            show_progress="full",
            show_progress_on=variant_grid,
        )
        error_buttons[ErrorAction.OPEN_SETTINGS].click(
            lambda: (
                gr.Tabs(selected="settings"),
                _update(open=True),
            ),
            None,
            [tabs, api_keys],
            api_visibility="private",
            queue=False,
        )
        favorite_outputs = [
            favorite_choice,
            favorite_selection,
            favorite_order,
            favorite_title,
            favorite_warning,
            favorite_image,
            favorite_audio,
            favorite_midi,
            unfavorite,
            source_session,
            favorite_notice,
            favorite_audio_path,
            favorite_audio_retry,
        ]

        def history_update(view: LibraryView | None = None) -> dict[str, Any]:
            """Refresh the cards; the browser drops a selection that is gone.

            Leaving the value out keeps a card the user clicked while this
            request was running.
            """
            return _update(cards=list((view or controller.history()).history_cards))

        def refreshed_favorites(
            selected: str | None,
            previous: tuple[str, ...],
            audio_path: str | None = None,
            *,
            entering: bool = False,
            notice: str = "",
            preserve_audio: bool = False,
        ) -> tuple[Any, ...]:
            view = controller.favorites_view(
                selected, previous, entering=entering, notice=notice
            )
            values = list(_favorites_values(view))
            if entering:
                for card in values[0]["cards"]:
                    if card["current"]:
                        card["replaces"] = selected
                        # The browser ignores cards identical to the last ones,
                        # so make every entry count as a change.
                        card["entry"] = time.time_ns()
            idle = not controller.service.generation_active
            values[8] = _update(interactive=bool(view.card) and idle)
            values[12]["interactive"] = idle
            if (
                preserve_audio
                and view.selection == selected
                and view.card is not None
                and view.card.audio_path is not None
                and view.card.audio_path == audio_path
            ):
                values[6] = _skip()
            return tuple(values)

        def favorite_card_event(
            session: str | None,
            selected: str | None,
            previous: tuple[str, ...],
            audio_path: str | None,
            slot: str,
        ) -> tuple[Any, ...]:
            view = controller.toggle_favorite(session, slot)
            return (
                *_view_values(view),
                *refreshed_favorites(
                    selected,
                    previous,
                    audio_path,
                    notice=view.notice,
                    preserve_audio=True,
                ),
                history_update(),
            )

        audio_retry_handles = []
        for index, slot_id in enumerate(VariantSlot.SLOT_IDS):
            cards[index]["favorite"].click(
                lambda session, selected, previous, audio_path, slot=slot_id: (
                    favorite_card_event(session, selected, previous, audio_path, slot)
                ),
                [
                    active_session,
                    favorite_selection,
                    favorite_order,
                    favorite_audio_path,
                ],
                [*app_outputs, *favorite_outputs, history_choice],
                api_visibility="private",
                concurrency_limit=1,
                concurrency_id="library",
            )
            audio_retry_handles.append(
                cards[index]["audio_retry"].click(
                    _audio_retry_callback(controller, slot_id),
                    active_session,
                    [*app_outputs, audio_retry_selection],
                    concurrency_limit=1,
                    concurrency_id="generation",
                    api_visibility="private",
                )
            )

        control_inputs = [
            provider,
            model,
            control_mode,
            requested_temperature,
            thinking,
            effort,
        ]
        control_outputs = [
            model,
            temperature,
            requested_temperature,
            thinking,
            effort,
            control_mode,
            advanced_settings,
        ]

        def current_controls(
            selected_provider: str,
            selected_model: str | None,
            previous: str,
            requested: float,
            think: bool,
            selected_effort: str | None,
        ) -> tuple[Any, ...]:
            view = controller.control_view(
                selected_provider,
                selected_model,
                previous_mode=previous,
                requested_temperature=requested,
                thinking=think,
                effort=selected_effort,
            )
            return (*_control_values(view), view.notice)

        def provider_controls(
            selected_provider: str,
            previous: str,
            requested: float,
            think: bool,
        ) -> tuple[Any, ...]:
            # The outgoing model/effort can be invalid as choices are replaced.
            return current_controls(
                selected_provider, None, previous, requested, think, None
            )

        provider.input(
            provider_controls,
            [provider, control_mode, requested_temperature, thinking],
            [*control_outputs, ollama_notice],
            api_visibility="private",
        )
        model.input(
            current_controls,
            control_inputs,
            [*control_outputs, ollama_notice],
            api_visibility="private",
        )

        def reasoning_temperature(*values: Any) -> Any:
            # Turning thinking on, or choosing an effort other than ``none``,
            # can lock temperature to the model's fixed value.
            return current_controls(*values)[1]

        for reasoning_control in (thinking, effort):
            reasoning_control.input(
                reasoning_temperature,
                control_inputs,
                temperature,
                api_visibility="private",
            )
        temperature.input(
            lambda value, selected_provider, selected_model, enabled, level: (
                gr.skip()
                if controller.temperature_locked(
                    selected_provider, selected_model, enabled, level
                )
                else value
            ),
            [temperature, provider, model, thinking, effort],
            requested_temperature,
            api_visibility="private",
        )

        def refresh_library(
            selected: str | None,
            previous: tuple[str, ...],
            audio_path: str | None = None,
            *,
            entering: bool = False,
        ) -> tuple[Any, ...]:
            return (
                history_update(),
                *refreshed_favorites(
                    selected,
                    previous,
                    audio_path,
                    entering=entering,
                    preserve_audio=not entering,
                ),
            )

        app.load(
            lambda: refresh_library(None, (), entering=True),
            None,
            [history_choice, *favorite_outputs],
            api_visibility="private",
        )
        for handle in (
            generate_event_handle,
            prompt_event_handle,
            generate_again_handle,
        ):
            handle.then(
                refresh_library,
                [
                    favorite_selection,
                    favorite_order,
                    favorite_audio_path,
                ],
                [history_choice, *favorite_outputs],
                api_visibility="private",
                concurrency_limit=1,
                concurrency_id="library",
            )

        def refresh_after_audio_retry(
            selected: str | None,
            previous: tuple[str, ...],
            audio_path: str | None,
            retried: str | None,
        ) -> tuple[Any, ...]:
            # Reload a replacement at the same path only for the retried loop.
            # Other favorites keep their loaded source and uninterrupted playback.
            return refresh_library(
                selected,
                previous,
                None if selected == retried else audio_path,
            )

        for handle in audio_retry_handles:
            handle.then(
                refresh_after_audio_retry,
                [
                    favorite_selection,
                    favorite_order,
                    favorite_audio_path,
                    audio_retry_selection,
                ],
                [history_choice, *favorite_outputs],
                api_visibility="private",
                concurrency_limit=1,
                concurrency_id="library",
            )

        def open_history_event(selected: str | None) -> tuple[Any, ...]:
            if not selected:
                return (
                    *([_skip()] * len(app_outputs)),
                    *([_skip()] * 2),
                    "Select a saved session.",
                )
            try:
                return (
                    *_view_values(controller.reopen(selected)),
                    history_update(),
                    gr.Tabs(selected="generate"),
                    "",
                )
            except (StorageError, ContainmentError, OSError):
                return (
                    *([_skip()] * len(app_outputs)),
                    history_update(),
                    _skip(),
                    "That session is unavailable. History was refreshed.",
                )

        open_history.click(
            open_history_event,
            history_choice,
            [*app_outputs, history_choice, tabs, history_notice],
            js=_PAUSE_AUDIO_JS,
            api_visibility="private",
        ).then(
            fn=None,
            inputs=history_notice,
            # A notice means nothing opened, so keep it in view.
            js="""notice => {
                if (!notice) document.getElementById("results")
                    .scrollIntoView({behavior: "smooth"});
            }""",
            api_visibility="private",
        )

        def show_peek(
            selected: str | None,
            variant: str | None,
            loaded: tuple[Any, ...] | None,
        ) -> tuple[Any, ...]:
            # Keep the chosen variant only while its session stays selected.
            owner, _, slot_id = (variant or "").partition("|")
            chosen = bool(selected) and owner == selected
            view = controller.peek(selected, slot_id if chosen else None)
            card = view.card
            variants = _update(cards=list(view.variants))
            # Echoing a chosen variant back could undo a newer click on another.
            if not (chosen and card):
                variants["value"] = f"{selected}|{card.slot_id}" if card else None
            key = (
                (selected, card.slot_id, card.audio_path, card.piano_roll is not None)
                if card
                else None
            )
            # Refreshing the same loop must not interrupt its playback.
            unchanged = key is not None and key == tuple(loaded or ())
            return (
                view.title,
                _update(
                    card.warning if card else "", visible=bool(card and card.warning)
                ),
                _skip()
                if unchanged
                else _piano_roll_value(card.piano_roll if card else None),
                _skip() if unchanged else card.audio_path if card else None,
                variants,
                _update(interactive=bool(card)),
                _update(interactive=bool(card)),
                key,
            )

        peek_inputs = [history_choice, peek_variant, peek_loaded]
        peek_outputs = [
            peek_title,
            peek_warning,
            peek_image,
            peek_audio,
            peek_variant,
            open_history,
            delete,
            peek_loaded,
        ]
        for peek_event, js in (
            (history_choice.change, _PAUSE_AUDIO_JS),
            (history_choice.refresh, None),
            (peek_variant.input, _PAUSE_AUDIO_JS),
        ):
            peek_event(
                show_peek,
                peek_inputs,
                peek_outputs,
                js=js,
                api_visibility="private",
                show_progress="hidden",
                concurrency_limit=1,
                concurrency_id="library",
                trigger_mode="always_last",
            )

        def select_favorite(
            selected: str, previous: tuple[str, ...]
        ) -> tuple[Any, ...]:
            values = list(refreshed_favorites(selected, previous))
            # The browser already highlights this card.
            if values[1] == selected and values[2] == tuple(previous):
                values[0] = _skip()
            return tuple(values)

        favorite_choice.input(
            select_favorite,
            [favorite_choice, favorite_order],
            favorite_outputs,
            js=_PAUSE_AUDIO_JS,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
            trigger_mode="always_last",
        )

        def unfavorite_event(
            selected: str | None,
            previous: tuple[str, ...],
            session: str | None,
            chosen: str | None,
        ) -> tuple[Any, ...]:
            from .services import ActiveSessionError

            if chosen != selected:
                values = [_skip()] * len(favorite_outputs)
                values[10] = (
                    "Wait for the selected loop to finish loading, then try again."
                )
                return (*values, *([_skip()] * len(app_outputs)), _skip())

            notice = "No favorite loop is selected."
            if selected and "|" in selected:
                source_id, slot_id = selected.split("|", 1)
                try:
                    current = controller.service.store.load(source_id)
                    if (
                        current.slot(slot_id).favorite
                        and not controller.service.generation_active
                    ):
                        controller.service.set_favorite(source_id, slot_id, False)
                        notice = "Favorite removed."
                    else:
                        notice = "This favorite changed. The collection was refreshed."
                except (
                    ValueError,
                    KeyError,
                    StorageError,
                    ContainmentError,
                    ActiveSessionError,
                    OSError,
                ) as error:
                    if isinstance(error, ActiveSessionError):
                        notice = (
                            "Another session is working. Try again when it finishes."
                        )
                    else:
                        notice = "This favorite is unavailable. The collection was refreshed."
            batch_values: list[Any] = [_skip()] * len(app_outputs)
            if session and selected and selected.split("|", 1)[0] == session:
                with suppress(StorageError, ContainmentError):
                    batch_values = _view_values(controller.reopen(session))
            return (
                *refreshed_favorites(selected, previous, notice=notice),
                *batch_values,
                history_update(),
            )

        unfavorite.click(
            unfavorite_event,
            [
                favorite_selection,
                favorite_order,
                active_session,
                favorite_choice,
            ],
            [*favorite_outputs, *app_outputs, history_choice],
            js=_PAUSE_AUDIO_JS,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        )

        def retry_favorite_audio(
            selected: str | None, chosen: str | None
        ) -> Iterator[tuple[Any, ...]]:
            # Audio-only: reuses the History retry path, which never calls an LLM.
            # Only the retried identity and notice are written here, so the
            # follow-up refresh reads whatever the user selected meanwhile.
            if chosen != selected or not selected or "|" not in selected:
                yield (
                    None,
                    "Wait for the selected loop to finish loading, then try again.",
                    _skip(),
                    _skip(),
                )
                return
            yield (
                _skip(),
                _skip(),
                _update(interactive=False),
                _update(interactive=False),
            )
            source_id, slot_id = selected.split("|", 1)
            notice = ""
            try:
                for view in controller.retry_audio(source_id, slot_id):
                    notice = view.notice
            except (StorageError, ContainmentError, OSError):
                notice = "This favorite is unavailable. The collection was refreshed."
            yield selected, notice, _skip(), _skip()

        def refresh_after_favorite_retry(
            selected: str | None,
            previous: tuple[str, ...],
            audio_path: str | None,
            retried: str | None,
            session: str | None,
        ) -> tuple[Any, ...]:
            values = list(
                refresh_after_audio_retry(selected, previous, audio_path, retried)
            )
            values[11] = _skip()  # keep the retry notice
            batch: list[Any] = [_skip()] * len(app_outputs)
            # Update History cards only if they still show the retried session.
            if retried and session == retried.split("|", 1)[0]:
                with suppress(StorageError, ContainmentError, OSError):
                    batch = _view_values(controller.reopen(session))
            return (*values, *batch)

        favorite_audio_retry.click(
            retry_favorite_audio,
            [favorite_selection, favorite_choice],
            [audio_retry_selection, favorite_notice, unfavorite, favorite_audio_retry],
            js=_PAUSE_AUDIO_JS,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="generation",
        ).then(
            refresh_after_favorite_retry,
            [
                favorite_selection,
                favorite_order,
                favorite_audio_path,
                audio_retry_selection,
                active_session,
            ],
            [history_choice, *favorite_outputs, *app_outputs],
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        )

        def refresh_favorite_media(
            selected: str | None, previous: tuple[str, ...]
        ) -> tuple[Any, ...]:
            # Reload the manifest and recheck files restored on disk. No
            # audio_path is passed, so the player reloads instead of keeping a
            # stale source.
            return refreshed_favorites(selected, previous)

        refresh_media.click(
            refresh_favorite_media,
            [favorite_selection, favorite_order],
            favorite_outputs,
            js=_PAUSE_AUDIO_JS,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        )

        def open_source_event(
            selected: str | None, previous: tuple[str, ...], chosen: str | None
        ) -> tuple[Any, ...]:
            if chosen != selected:
                values = [_skip()] * len(favorite_outputs)
                values[10] = (
                    "Wait for the selected loop to finish loading, then try again."
                )
                return (*([_skip()] * 3), *values)

            if selected and "|" in selected:
                source_id, slot_id = selected.split("|", 1)
                view = controller.peek(source_id, slot_id)
                if view.card:
                    return (
                        {**history_update(), "value": source_id},
                        # Favorites and variants share IDs, so History shows
                        # this loop first. An unopened History tab cannot draw
                        # a value without its cards.
                        _update(value=selected, cards=list(view.variants)),
                        gr.Tabs(selected="history"),
                        *refreshed_favorites(selected, previous),
                    )
            return (
                *([_skip()] * 3),
                *refreshed_favorites(
                    selected,
                    previous,
                    notice="The source session is unavailable. The collection was refreshed.",
                ),
            )

        source_session.click(
            open_source_event,
            [favorite_selection, favorite_order, favorite_choice],
            [history_choice, peek_variant, tabs, *favorite_outputs],
            js=_PAUSE_AUDIO_JS,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        ).then(
            # If History already shows this session, only its variant changed,
            # which fires no event of its own.
            show_peek,
            peek_inputs,
            peek_outputs,
            api_visibility="private",
            show_progress="hidden",
            concurrency_limit=1,
            concurrency_id="library",
        )

        tabs.select(None, js=_PAUSE_AUDIO_JS, api_visibility="private")
        # Unlike select, change also fires when Open session switches the tab.
        tabs.change(None, js=_RESIZE_ROLLS_JS, api_visibility="private")
        favorites_tab.select(
            lambda chosen, previous: refreshed_favorites(
                chosen, previous, entering=True
            ),
            [favorite_choice, favorite_order],
            favorite_outputs,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        )
        history_tab.select(
            history_update,
            None,
            history_choice,
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        )

        def delete_event(
            selected: str | None,
            displayed: str | None,
            favorite: str | None,
            previous: tuple[str, ...],
        ) -> tuple[Any, ...]:
            view = controller.delete_session(selected)
            # Reconcile the displayed session even if another tab deleted it.
            results_values: list[Any] = [_skip()] * len(app_outputs)
            if (
                selected
                and selected == displayed
                and (not view.notice or view.session_gone)
            ):
                results_values = _view_values(
                    _blank_view(not controller.service.generation_active)
                )
            notice = view.notice
            if view.deletion_failed:
                notice = (
                    '<div class="delete-error" role="alert">'
                    '<span class="delete-error-icon" aria-hidden="true">!</span>'
                    "<div><strong>Couldn't finish deleting this session</strong>"
                    "<p>Some files may already be removed. Close any app using this "
                    "session's files, then try deleting it again.</p></div></div>"
                )
            return (
                history_update(view),
                *refreshed_favorites(favorite, previous, notice=view.notice),
                notice,
                *results_values,
            )

        def clear_history_notice() -> str:
            return ""

        history_choice.input(
            clear_history_notice,
            outputs=history_notice,
            api_visibility="private",
            queue=False,
        )

        delete.click(
            delete_event,
            [history_choice, active_session, favorite_selection, favorite_order],
            [history_choice, *favorite_outputs, history_notice, *app_outputs],
            api_visibility="private",
            concurrency_limit=1,
            concurrency_id="library",
        )
        ollama_outputs = [provider, *control_outputs, ollama_notice, credential_notice]
        credential_outputs = [
            *ollama_outputs,
            openai_secret,
            anthropic_secret,
            google_secret,
            openrouter_secret,
            ollama_host,
        ]
        save_credentials.click(
            lambda a, b, c, d, current: (
                *_credential_values(
                    controller,
                    lambda: controller.save_credentials(a, b, c, "", d),
                    current,
                ),
                _update(""),
                _update(""),
                _update(""),
                _update(""),
                _skip(),
            ),
            [
                openai_secret,
                anthropic_secret,
                google_secret,
                openrouter_secret,
                provider,
            ],
            credential_outputs,
            api_visibility="private",
        )
        save_host.click(
            lambda host, current: _credential_values(
                controller,
                lambda: controller.save_credentials("", "", "", host),
                current,
            ),
            [ollama_host, provider],
            ollama_outputs,
            api_visibility="private",
        )
        default_host.click(
            lambda current: (
                *_credential_values(controller, controller.clear_ollama_host, current),
                _update(""),
            ),
            provider,
            [*ollama_outputs, ollama_host],
            api_visibility="private",
        )
        clear_credentials.click(
            lambda current: (
                *_credential_values(controller, controller.clear_credentials, current),
                _update(""),
                _update(""),
                _update(""),
                _update(""),
                _update(""),
            ),
            provider,
            credential_outputs,
            api_visibility="private",
        )
        refresh_ollama.click(
            lambda host, current: _ollama_values(controller, host, current, True),
            [ollama_host, provider],
            ollama_outputs,
            api_visibility="private",
        )
        # Discovery is a local, non-billable status check; run it on page load
        # so Ollama appears without a manual refresh.  Never switch providers.
        app.load(
            lambda current: _ollama_values(controller, "", current, False),
            provider,
            ollama_outputs,
            api_visibility="private",
        )
    app.queue(default_concurrency_limit=1)
    return app


def _ollama_values(
    controller: StudioController, host: str, current: str | None, select: bool
) -> tuple[Any, ...]:
    """Update the provider list and, when it changes, every dependent control.

    Returning the complete control set in one event avoids chained provider and
    model change events validating a stale effort value against new choices.
    """
    ollama, notice = controller.refresh_ollama(host)
    providers = tuple(controller.catalog.providers())
    if select and ollama.models:
        selected, controls = "Ollama", controller.control_view("Ollama")
    elif current in providers:
        selected, controls = current, None
    else:
        selected = providers[0] if providers else None
        controls = controller.control_view(selected) if selected else None
    control_values = _control_values(controls) if controls else (_skip(),) * 7
    if controls and controls.notice:
        notice = controls.notice
    return (
        _update(choices=list(providers), value=selected),
        *control_values,
        notice,
        controller.cloud_credentials_status(),
    )


def _credential_values(
    controller: StudioController,
    change: Callable[[], None],
    current: str | None,
) -> tuple[Any, ...]:
    """Apply a Settings credential change, rediscovering Ollama if its host moved.

    Generation reads the host from the credential store, so the model list and
    capability cache must follow it.  Returns values for the Ollama outputs.
    """
    before = controller.credentials.resolve("ollama")
    change()
    status = controller.cloud_credentials_status()
    if controller.credentials.resolve("ollama") == before:
        return (*(_skip(),) * 9, status)
    return _ollama_values(controller, "", current, current == "Ollama")


def _skip() -> Any:
    import gradio as gr

    return gr.skip()


__all__ = [
    "AppView",
    "CardView",
    "ControlView",
    "LibraryView",
    "StudioController",
    "create_app",
]
