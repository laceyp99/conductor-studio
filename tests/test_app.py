from __future__ import annotations

import asyncio
import inspect
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conductor_studio.app import (
    _CSS,
    AppView,
    StudioController,
    _audio_retry_callback,
    _card_view,
    _control_values,
    _credential_values,
    _empty_card,
    _ollama_values,
    _slot_metadata,
    _view_for_manifest,
    _view_values,
    create_app,
)
from conductor_studio.catalog import ModelCapability, ModelCatalog
from conductor_studio.credentials import CredentialStore
from conductor_studio.models import (
    AudioInfo,
    AudioState,
    ErrorCategory,
    FailureInfo,
    MidiState,
    SessionSettings,
    SlotState,
)
from conductor_studio.services import ActiveSessionError, StudioService
from conductor_studio.storage import (
    ContainmentError,
    SessionBusyError,
    SessionStore,
    StorageError,
)
from conductor_studio.variation import create_manifest


def test_provider_switch_does_not_preprocess_outgoing_dropdown_values(tmp_path):
    from gradio.state_holder import SessionState

    catalog = ModelCatalog(
        ollama_list_loader=lambda **_: ["qwen3.5:4b"],
        ollama_model_loader=lambda **_: {"model_capabilities": {}},
    )
    catalog.refresh_ollama()
    credentials = CredentialStore(environment={})
    service = SimpleNamespace(
        store=SimpleNamespace(studio_root=tmp_path),
        credentials=credentials,
        history=list,
        favorites=list,
    )
    app = create_app(service=service, catalog=catalog, credentials=credentials)
    config = app.get_config_file()
    components = {
        component["props"].get("label"): component["id"]
        for component in config["components"]
        if component["props"].get("label")
    }
    for label in (
        "Provider",
        "Model",
        "Temperature",
        "Extended thinking",
        "Reasoning effort",
    ):
        events = [
            event
            for dependency in config["dependencies"]
            for target, event in dependency["targets"]
            if target == components[label]
        ]
        assert events == ["input"]
    provider_handler = next(
        dependency
        for dependency in config["dependencies"]
        if any(
            tuple(target) == (components["Provider"], "input")
            for target in dependency["targets"]
        )
    )
    assert components["Model"] not in provider_handler["inputs"]
    assert components["Reasoning effort"] not in provider_handler["inputs"]

    async def switch_providers():
        state = SessionState(app)
        for provider in ("Ollama", "Google", "Anthropic", "Ollama"):
            # Process Gradio's real input validation and per-session choice updates.
            result = await app.process_api(
                provider_handler["id"], [provider, None, None, False], state=state
            )
            model = result["data"][0]
            assert model["value"] == catalog.models(provider)[0].model
            assert model["value"] in [value for _, value in model["choices"]]

    asyncio.run(switch_providers())


def test_repeated_model_switch_tolerates_the_outgoing_effort(tmp_path):
    from gradio.state_holder import SessionState

    catalog = ModelCatalog()
    credentials = CredentialStore(environment={})
    service = SimpleNamespace(
        store=SimpleNamespace(studio_root=tmp_path),
        credentials=credentials,
        history=list,
        favorites=list,
    )
    app = create_app(service=service, catalog=catalog, credentials=credentials)
    config = app.get_config_file()
    ids = {
        component["props"].get("label"): component["id"]
        for component in config["components"]
    }

    def handler(label):
        return next(
            dependency["id"]
            for dependency in config["dependencies"]
            if any(
                tuple(target) == (ids[label], "input")
                for target in dependency["targets"]
            )
        )

    async def pick_model_twice():
        state = SessionState(app)
        await app.process_api(
            handler("Provider"), ["Anthropic", None, 0.7, False], state=state
        )
        sonnet = ["Anthropic", "claude-sonnet-4-6", "effort", 0.7, False, "low"]
        await app.process_api(handler("Model"), sonnet, state=state)
        # The browser can deliver one model pick twice, both carrying the
        # effort chosen for the previous model.
        haiku = ["Anthropic", "claude-haiku-4-5", "effort", 0.7, False, "none"]
        for _ in range(2):
            result = await app.process_api(handler("Model"), haiku, state=state)
            effort = result["data"][4]
            assert effort["choices"] == []
            assert effort["visible"] is False

    asyncio.run(pick_model_twice())


class _Catalog:
    def select_model(self, provider, preferred=None):
        models = self.models(provider)
        choices = tuple(item.model for item in models)
        selected = preferred if preferred in choices else next(iter(choices), None)
        return choices, next((item for item in models if item.model == selected), None)

    def providers(self):
        return ("OpenAI",)

    def models(self, provider):
        return ()


def test_create_app_has_batch_controls_variable_cards_and_no_provider_retry(
    tmp_path: Path,
):
    import gradio as gr

    class Service:
        class Store:
            studio_root = tmp_path

        store = Store()
        credentials = CredentialStore(environment={})

        def history(self):
            return []

        def favorites(self):
            return []

    app = create_app(
        service=Service(), catalog=_Catalog(), credentials=Service.credentials
    )
    config = app.get_config_file()
    cards = [
        component
        for component in config["components"]
        if "variant-card" in component.get("props", {}).get("elem_classes", [])
    ]
    labels = [
        component.get("props", {}).get("label") for component in config["components"]
    ]
    button_values = [
        component.get("props", {}).get("value")
        for component in config["components"]
        if component.get("type") == "button"
    ]

    assert len(cards) == 8
    assert [card["props"]["visible"] for card in cards] == [True] * 4 + [False] * 4
    variations = next(
        c for c in config["components"] if c["props"].get("label") == "Variations"
    )
    assert variations["type"] == "slider"
    assert [
        variations["props"][k] for k in ("minimum", "maximum", "step", "value")
    ] == [2, 8, 1, 4]
    assert all(component["props"]["min_width"] == 0 for component in cards)
    assert "grid-template-columns: repeat(2" in _CSS
    assert {
        "Description",
        "Provider",
        "Model",
        "Variations",
        "Temperature",
        "Extended thinking",
        "Reasoning effort",
        "Ollama Context Size",
    }.issubset(labels)
    prompt = next(
        component
        for component in config["components"]
        if component.get("props", {}).get("label") == "Description"
    )
    assert prompt["props"]["value"] == "a rhythmic sad pop piano"
    context = next(
        component
        for component in config["components"]
        if component.get("props", {}).get("label") == "Ollama Context Size"
    )
    assert context["props"]["value"] == "default"
    assert [tuple(choice) for choice in context["props"]["choices"]] == [
        ("Ollama default", "default"),
        ("1,024", "1024"),
        ("4,096", "4096"),
        ("16,384", "16384"),
        ("65,536", "65536"),
        ("262,144", "262144"),
    ]
    advanced = next(
        component
        for component in config["components"]
        if component.get("type") == "accordion"
    )
    assert advanced["props"]["label"] == "Advanced Settings"
    assert advanced["props"]["open"] is False
    prompt_lines = next(
        component["props"]["lines"]
        for component in config["components"]
        if component.get("props", {}).get("label") == "Description"
    )
    assert prompt_lines == 1
    slider = next(
        component
        for component in config["components"]
        if component.get("props", {}).get("label") == "Temperature"
    )
    assert (
        slider["props"]["minimum"],
        slider["props"]["maximum"],
        slider["props"]["step"],
        slider["props"]["value"],
    ) == (0.0, 1.0, 0.1, 0.7)
    assert "Retry" not in button_values
    # All cards plus the selected favorite.
    assert button_values.count("Retry audio") == len(cards) + 1
    assert "Generate Variations" in button_values
    generate = next(
        component
        for component in config["components"]
        if component["type"] == "button"
        and component["props"]["value"] == "Generate Variations"
    )
    variant_grid = next(
        component
        for component in config["components"]
        if component["props"].get("elem_id") == "variant-grid"
    )
    for target in ((generate["id"], "click"), (prompt["id"], "submit")):
        (handler,) = [
            dependency
            for dependency in config["dependencies"]
            if target in map(tuple, dependency["targets"])
        ]
        assert variations["id"] in handler["inputs"]
        assert handler["show_progress"] == "full"
        assert handler["show_progress_on"] == [variant_grid["id"]]
    audio_players = [
        component for component in config["components"] if component["type"] == "audio"
    ]
    assert len(audio_players) == len(cards) + 1
    assert {player["props"]["elem_id"] for player in audio_players} == {
        *(f"variant-audio-{slot:02d}" for slot in range(1, 9)),
        "favorite-audio",
    }
    for player in audio_players:
        assert player["props"]["loop"] is True
        if player["props"]["elem_id"].startswith("variant-audio-"):
            assert "variant-audio" in player["props"]["elem_classes"]
        (play_handler,) = [
            dependency
            for dependency in config["dependencies"]
            if any(
                tuple(target) == (player["id"], "play")
                for target in dependency["targets"]
            )
        ]
        assert play_handler["backend_fn"] is False
        assert play_handler["queue"] is False
        assert play_handler["inputs"] == []
        assert play_handler["outputs"] == []
        assert play_handler["js"]
        assert player["props"]["elem_id"] in play_handler["js"]
        assert player["props"]["autoplay"] is False
    component_by_elem_id = {
        component["props"]["elem_id"]: component["id"]
        for component in config["components"]
        if component.get("props", {}).get("elem_id")
    }
    labels_by_id = {
        component["id"]: component.get("props", {}).get("label")
        for component in config["components"]
    }

    def find_layout(node, target):
        if node["id"] == target:
            return node
        for child in node.get("children", []):
            if found := find_layout(child, target):
                return found
        return None

    def labelled(node):
        # Gradio may wrap inputs in form containers; keep document order.
        if label := labels_by_id.get(node["id"]):
            return [label]
        return [
            label for child in node.get("children", []) for label in labelled(child)
        ]

    def column_labels(elem_id):
        return labelled(find_layout(config["layout"], component_by_elem_id[elem_id]))

    controls_row = find_layout(
        config["layout"], component_by_elem_id["generation-controls"]
    )
    assert [child["id"] for child in controls_row["children"]] == [
        component_by_elem_id["loop-controls"],
        component_by_elem_id["model-controls"],
    ]
    assert column_labels("loop-controls") == [
        "Key",
        "Scale",
        "Description",
        "Variations",
    ]
    assert column_labels("model-controls") == [
        "Provider",
        "Model",
        "Temperature",
        "Extended thinking",
        "Reasoning effort",
        "Advanced Settings",
    ]
    component_by_id = {component["id"]: component for component in config["components"]}
    shell_children = config["layout"]["children"][0]["children"]
    tabs_id = next(
        child["id"]
        for child in shell_children
        if component_by_id[child["id"]]["type"] == "tabs"
    )
    results_id = next(
        child["id"]
        for child in shell_children
        if component_by_id[child["id"]].get("props", {}).get("elem_id") == "results"
    )
    assert tabs_id != results_id
    (visibility,) = [
        dependency
        for dependency in config["dependencies"]
        if (tabs_id, "select") in map(tuple, dependency["targets"])
        and dependency["outputs"] == [results_id]
    ]
    assert visibility["collects_event_data"]

    async def switch_tabs():
        for index, tab in enumerate(("settings", "generate", "favorites", "history")):
            event = gr.EventData(
                app.blocks[tabs_id], {"id": tab, "index": index, "value": tab.title()}
            )
            result = await app.process_api(visibility["id"], [], event_data=event)
            assert result["data"][0]["visible"] is (tab in {"generate", "history"})

    asyncio.run(switch_tabs())


def test_create_app_opens_on_the_newest_google_model(tmp_path: Path):
    class Catalog(_Catalog):
        def lookup(self, provider, model):
            return next(item for item in self.models(provider) if item.model == model)

        def providers(self):
            return ("OpenAI", "Google")

        def models(self, provider):
            return (
                (_capability("gemini-new"), _capability("gemini-old"))
                if provider == "Google"
                else (_capability("gpt"),)
            )

    class Service:
        class Store:
            studio_root = tmp_path

        store = Store()

        def history(self):
            return []

        def favorites(self):
            return []

    config = create_app(
        service=Service(), catalog=Catalog(), credentials=CredentialStore({})
    ).get_config_file()
    values = {
        component["props"].get("label"): component["props"].get("value")
        for component in config["components"]
        if component.get("type") == "dropdown"
    }
    assert (values["Provider"], values["Model"]) == ("Google", "gemini-new")


@pytest.mark.parametrize("count", [2, 5, 8])
def test_session_controls_visible_cards_and_clears_unused_media(count):
    controller = StudioController(object(), _ControlCatalog(), object())
    settings = controller._settings(
        "motif",
        "C",
        "Major",
        "OpenAI",
        "temp-a",
        0.7,
        0.7,
        False,
        None,
        variation_count=count,
    )
    manifest = create_manifest(settings, core_version="test")
    values = _view_values(_view_for_manifest(manifest))
    assert len(values) == 8 * 9 + 6
    assert [update["visible"] for update in values[8:-6:9]] == [True] * count + [
        False
    ] * (8 - count)
    for offset in range(count * 9, 8 * 9, 9):
        assert values[offset + 4] is None
        assert values[offset + 5]["visible"] is False


def test_card_updates_condense_ready_status_and_preserve_progress_and_warnings():
    cards = tuple(_empty_card(slot) for slot in ("01", "02", "03", "04"))
    cards = (
        replace(
            cards[0],
            status="Ready",
            progress="Rendering complete",
            metadata="OpenAI · test · temperature 0.7",
            warning="Audio unavailable; MIDI is ready.",
        ),
        replace(cards[1], status="Processing MIDI", progress="Writing MIDI · 50%"),
        *cards[2:],
    )
    values = _view_values(AppView("session", cards))
    assert values[0] == "### Variant 1 · Ready"
    assert values[1]["visible"] is False
    assert values[2]["visible"] is True
    assert values[2]["value"] == cards[0].warning
    assert values[10]["visible"] is True
    assert values[10]["value"] == "Writing MIDI · 50%"
    assert values[-6]["value"] == cards[0].metadata
    assert values[-6]["visible"] is True


class _RetryService:
    """Retry-only service double; batch generation must never be called."""

    def __init__(self, manifest, error=None, move_error=None):
        self.manifest, self.error, self.move_error = manifest, error, move_error
        self.store = SimpleNamespace(load=lambda session_id: self.manifest)
        self.active_session_id = None
        self.generation_active = False
        self.retries = []
        self.deleted = []

    def retry_audio(self, session_id, slot_id):
        self.retries.append((session_id, slot_id))
        if self.error:
            raise self.error
        return self.manifest

    def wait(self, session_id):
        return self.manifest

    def delete_session(self, session_id):
        if self.move_error:
            raise self.move_error
        self.deleted.append(session_id)

    def history(self):
        return []

    def favorites(self):
        return []

    def create_session(self, settings):
        pytest.fail("audio retry must not generate a batch")


def _retry_manifest():
    return create_manifest(
        SessionSettings(prompt="motif", provider="OpenAI", model="test"),
        core_version="0.5.3",
    )


def test_audio_retry_callback_streams_its_own_slot_without_generation():
    manifest = _retry_manifest()
    service = _RetryService(manifest)
    controller = StudioController(service, _Catalog(), object())

    for slot in ("01", "02", "03", "04"):
        callback = _audio_retry_callback(controller, slot)
        assert inspect.isgeneratorfunction(callback)
        updates = list(callback(manifest.session_id))
        assert len(updates) == 2
        assert all(len(update) == 8 * 9 + 7 for update in updates)
        assert all(update[-1] == f"{manifest.session_id}|{slot}" for update in updates)
    assert service.retries == [
        (manifest.session_id, s) for s in ("01", "02", "03", "04")
    ]


@pytest.mark.parametrize(
    ("error", "notice"),
    [
        (ActiveSessionError("busy"), "Another generation is running"),
        (ValueError("audio is not in a retryable state"), "needs saved MIDI"),
        (
            ContainmentError("artifact is not a regular file"),
            "saved MIDI file is missing",
        ),
        (OSError("disk"), "Check the local audio tools"),
    ],
)
def test_audio_retry_rejections_explain_the_reason(error, notice):
    manifest = _retry_manifest()
    controller = StudioController(
        _RetryService(manifest, error=error), _Catalog(), object()
    )
    (view,) = controller.retry_audio(manifest.session_id, "01")
    assert notice in view.notice
    assert view.generate_enabled


@pytest.mark.parametrize(
    ("error", "notice"),
    [
        (None, ""),
        (ActiveSessionError("busy"), "still working"),
        (SessionBusyError("rendering"), "still working"),
        (ContainmentError("C:/private/path"), "already deleted or is missing"),
        (StorageError("C:/private/path"), "Could not delete this session."),
    ],
)
def test_delete_reports_refusals_in_the_library_notice(error, notice, tmp_path: Path):
    manifest = _retry_manifest()
    service = _RetryService(manifest, move_error=error)
    view = StudioController(service, _Catalog(), object()).delete_session(
        manifest.session_id
    )
    assert notice in view.notice if notice else view.notice == ""
    assert "private" not in view.notice
    assert service.deleted == ([] if error else [manifest.session_id])


def _terminal_store(tmp_path: Path):
    store = SessionStore(tmp_path / "studio")
    manifest = _retry_manifest()
    manifest.batch.batch_id = "batch-1"
    manifest.batch.generation_ids = [f"generation-{i}" for i in range(4)]
    for i, slot in enumerate(manifest.slots):
        slot.artifacts.midi = f"core/generations/generation-{i}/loop.mid"
        slot.midi = MidiState.READY
        slot.state = SlotState.SUCCEEDED
    manifest.refresh_status()
    store.create(manifest)
    service = StudioService(store=store, credentials=CredentialStore(environment={}))
    controller = StudioController(service, _Catalog(), object())
    return store, manifest, controller


def test_deleting_the_same_session_twice_reports_it_as_missing(tmp_path: Path):
    store, manifest, controller = _terminal_store(tmp_path)

    assert controller.delete_session(manifest.session_id).notice == ""
    second = controller.delete_session(manifest.session_id)
    assert second.notice == "This session was already deleted or is missing."
    assert str(tmp_path) not in second.notice
    assert not store.session_dir(manifest.session_id).exists()


def test_delete_filesystem_failure_shows_notice_and_keeps_session(
    tmp_path: Path, monkeypatch
):
    store, manifest, controller = _terminal_store(tmp_path)

    def locked(source):
        raise PermissionError(13, "Access is denied", str(source))

    (store.session_dir(manifest.session_id) / "variants").mkdir()
    monkeypatch.setattr("conductor_studio.storage.shutil.rmtree", locked)
    view = controller.delete_session(manifest.session_id)

    assert view.notice == "Could not delete this session."
    assert store.load(manifest.session_id).session_id == manifest.session_id


def test_controller_prompt_validation_and_masked_credential_status():
    assert StudioController.validate_prompt("  ")
    assert StudioController.validate_prompt("a motif") is None
    credentials = CredentialStore(environment={"OPENAI_API_KEY": "present"})
    status = StudioController(
        object(), _Catalog(), credentials
    ).cloud_credentials_status()
    assert "Environment" in status
    assert "present" not in status


def test_card_offers_retry_for_unavailable_audio_once_midi_is_saved():
    manifest = create_manifest(
        SessionSettings(prompt="motif", provider="OpenAI", model="test"),
        core_version="0.5.3",
    )
    slot = manifest.slot("01")
    slot.midi = MidiState.READY
    blank = {"piano_roll": None, "audio": None, "midi": None}
    slot.audio = AudioInfo(
        state=AudioState.UNAVAILABLE,
        failure=FailureInfo(
            category=ErrorCategory.AUDIO,
            message="Audio unavailable — install FluidSynth. MIDI is ready.",
        ),
        retryable=False,
    )
    card = _card_view(manifest, slot, blank)
    assert "install FluidSynth" in card.warning
    assert card.audio_retry_visible is False  # no saved MIDI to render
    slot.artifacts.midi = "core/generations/gen-0/loop.mid"
    # The persisted flag predates repairable readiness and must not hide retry.
    assert _card_view(manifest, slot, blank).audio_retry_visible is True


def test_card_offers_retry_only_when_ready_audio_file_is_missing(tmp_path):
    manifest = create_manifest(
        SessionSettings(prompt="motif", provider="OpenAI", model="test"),
        core_version="0.5.3",
    )
    slot = manifest.slot("01")
    slot.state, slot.midi = SlotState.SUCCEEDED, MidiState.READY
    slot.artifacts.midi = "core/generations/gen-0/loop.mid"
    slot.artifacts.audio = "core/generations/gen-0/audio.mp3"
    slot.audio = AudioInfo(state=AudioState.READY)
    files = {slot.artifacts.midi: tmp_path / "loop.mid"}

    def artifact_path(session_id, reference):
        if reference not in files:
            raise ContainmentError("missing")
        return files[reference]

    store = SimpleNamespace(artifact_path=artifact_path)
    lost = {"piano_roll": None, "audio": None, "midi": files[slot.artifacts.midi]}
    card = _card_view(manifest, slot, lost, store)
    assert card.audio_retry_visible is True
    assert "Unavailable: audio preview." in card.warning

    files[slot.artifacts.audio] = tmp_path / "audio.mp3"
    playable = {**lost, "audio": files[slot.artifacts.audio]}
    assert _card_view(manifest, slot, playable, store).audio_retry_visible is False


@pytest.mark.parametrize("state", [AudioState.READY, AudioState.FAILED])
def test_card_hides_retry_when_saved_midi_is_missing(state):
    manifest = create_manifest(
        SessionSettings(prompt="motif", provider="OpenAI", model="test"),
        core_version="0.5.3",
    )
    slot = manifest.slot("01")
    slot.state, slot.midi = SlotState.SUCCEEDED, MidiState.READY
    slot.artifacts.midi = "core/generations/gen-0/loop.mid"
    slot.artifacts.audio = "core/generations/gen-0/audio.mp3"
    slot.audio = AudioInfo(
        state=state,
        failure=None
        if state is AudioState.READY
        else FailureInfo(category=ErrorCategory.AUDIO, message="failed"),
    )

    def artifact_path(session_id, reference):
        raise ContainmentError("missing")

    store = SimpleNamespace(artifact_path=artifact_path)
    blank = {"piano_roll": None, "audio": None, "midi": None}
    card = _card_view(manifest, slot, blank, store)
    assert card.audio_retry_visible is False
    assert "MIDI" in card.warning


def _capability(
    model,
    mode="temperature",
    efforts=(),
    *,
    temp=True,
    fixed=None,
    off=None,
    provider="Any",
):
    return ModelCapability(
        provider=provider,
        model=model,
        display_name=model,
        thinking_supported=mode != "temperature",
        effort_options=tuple(efforts),
        min_thinking_budget=None,
        max_thinking_budget=None,
        always_on_adaptive_thinking=False,
        temperature_supported=temp,
        control_mode=mode,
        rpm=None,
        thinking_off=off or (None if mode == "temperature" else "disabled"),
        thinking_fixed_temperature=fixed,
    )


class _ControlCatalog(_Catalog):
    def __init__(self):
        self.items = {
            "temp-a": _capability("temp-a"),
            "temp-b": _capability("temp-b"),
            # Reasoning cannot be turned off: levels only, no temperature.
            "effort": _capability(
                "effort", "effort", ("low", "high"), temp=False, off="lowest_effort"
            ),
            # Reasoning can be turned off; thinking fixes temperature at 1.0.
            "switchable": _capability(
                "switchable", "effort", ("low", "high"), fixed=1.0, off="disabled"
            ),
            # Core already reports a ``none`` level for turning reasoning off.
            "none-first": _capability(
                "none-first", "effort", ("none", "low"), temp=False, off="disabled"
            ),
            "budget": _capability("budget", "thinking", fixed=1.0),
            "toggle": _capability("toggle", "thinking"),
            "always": _capability("always", "always_on", off="lowest_effort"),
        }

    def models(self, provider):
        return tuple(self.items.values())

    def lookup(self, provider, model):
        return self.items[model]


class _OllamaCatalog(_Catalog):
    def __init__(self, models=()):
        self.hosts = []
        self.discovered = tuple(models)

    def providers(self):
        return ("OpenAI", "Ollama") if self.discovered else ("OpenAI",)

    def models(self, provider):
        if provider == "Ollama":
            return tuple(
                _capability(model, provider="Ollama") for model in self.discovered
            )
        return (
            _capability(
                "gpt-5", "effort", ("low", "high"), temp=False, off="lowest_effort"
            ),
        )

    def lookup(self, provider, model):
        return next(item for item in self.models(provider) if item.model == model)

    def refresh_ollama(self, host):
        self.hosts.append(host)
        return SimpleNamespace(
            available=bool(self.discovered),
            models=self.discovered,
            error=None,
            host=host or "http://localhost:11434",
        )


def test_ollama_refresh_discovers_on_the_generation_host():
    catalog = _OllamaCatalog()
    credentials = CredentialStore(
        environment={"OLLAMA_API_HOST_ADDRESS": "http://env-host:11434"}
    )
    controller = StudioController(object(), catalog, credentials)

    controller.refresh_ollama("")
    credentials.set_override("ollama", "http://saved-host:11434")
    controller.refresh_ollama("  ")
    controller.refresh_ollama(" http://typed-host:11434 ")

    assert catalog.hosts == [
        "http://env-host:11434",
        "http://saved-host:11434",
        "http://typed-host:11434",
    ]
    assert credentials.provider_credentials().ollama_host == "http://typed-host:11434"


def test_ollama_refresh_selects_ollama_with_complete_temperature_controls():
    controller = StudioController(
        object(), _OllamaCatalog(["llama3"]), CredentialStore(environment={})
    )
    provider, model, _, _, _, effort, mode, advanced, notice, _ = _ollama_values(
        controller, "", "OpenAI", True
    )

    assert provider["choices"] == ["OpenAI", "Ollama"]
    assert provider["value"] == "Ollama"
    assert model["value"] == "llama3"
    assert effort["choices"] == []
    assert effort["value"] is None
    assert effort["visible"] is False
    assert mode == "temperature"
    assert advanced["visible"] is True
    assert "1 model" in notice


def test_failed_ollama_inspection_hides_controls_and_blocks_generation(tmp_path):
    error = (
        "Ollama model inspection failed (ProviderTimeoutError). Refresh Ollama models."
    )

    class Catalog(_OllamaCatalog):
        def lookup(self, provider, model):
            return replace(
                super().lookup(provider, model), available=False, error=error
            )

        def select_model(self, provider, preferred=None):
            return self.discovered, self.lookup(provider, self.discovered[0])

    catalog = Catalog(["thinker"])
    credentials = CredentialStore(environment={})
    store = SessionStore(tmp_path / "studio")
    service = StudioService(store=store, catalog=catalog, credentials=credentials)
    controller = StudioController(service, catalog, credentials)

    controls = controller.control_view("Ollama", "thinker")
    assert not controls.temperature_visible
    assert not controls.thinking_visible
    assert not controls.effort_visible
    assert controls.notice == error
    assert _ollama_values(controller, "", "Ollama", True)[-2] == error

    views = list(
        controller.generate(
            "piano", "C", "major", "Ollama", "thinker", 0.7, 0.7, False, None
        )
    )
    assert len(views) == 1
    assert views[0].notice == error
    assert not store.history()
    with pytest.raises(ValueError, match="not ready"):
        service.create_session(
            SessionSettings(prompt="piano", provider="Ollama", model="thinker")
        )
    assert service.active_session_id is None


def test_temperature_survives_switching_through_failed_ollama_inspection():
    class Catalog(_OllamaCatalog):
        def lookup(self, provider, model):
            capability = super().lookup(provider, model)
            return (
                replace(capability, available=False, error="Inspection failed.")
                if model == "failed"
                else capability
            )

        def select_model(self, provider, preferred=None):
            selected = preferred or self.discovered[0]
            return self.discovered, self.lookup(provider, selected)

    controller = StudioController(
        object(),
        Catalog(["working", "failed"]),
        CredentialStore(environment={}),
    )
    working = controller.control_view("Ollama", "working", requested_temperature=0.3)
    failed = controller.control_view(
        "Ollama", "failed", requested_temperature=_control_values(working)[2]
    )
    restored = controller.control_view(
        "Ollama", "working", requested_temperature=_control_values(failed)[2]
    )

    assert not failed.temperature_visible
    assert restored.temperature_visible
    assert restored.temperature_value == 0.3
    assert restored.requested_temperature == 0.3


def test_ollama_page_load_adds_provider_without_switching_or_touching_controls():
    import gradio as gr

    controller = StudioController(
        object(), _OllamaCatalog(["llama3"]), CredentialStore(environment={})
    )
    provider, *controls, _, _ = _ollama_values(controller, "", "OpenAI", False)

    assert provider["value"] == "OpenAI"
    assert all(value == gr.skip() for value in controls)


def test_unavailable_ollama_falls_back_from_a_stale_ollama_selection():
    controller = StudioController(
        object(), _OllamaCatalog(), CredentialStore(environment={})
    )
    provider, model, *_ = _ollama_values(controller, "", "Ollama", True)

    assert provider["value"] == "OpenAI"
    assert model["value"] == "gpt-5"


def test_saving_blank_fields_keeps_overrides_and_shows_the_ollama_host():
    credentials = CredentialStore(environment={})
    controller = StudioController(
        object(), ModelCatalog(ollama_list_loader=lambda **_: []), credentials
    )
    assert credentials.statuses()["ollama"].source == "unset"
    controller.save_credentials("sk-first", "", "", "")
    controller.save_credentials("", "", "", "http://user:pw@gpu-box:11434/")
    readiness, notice = controller.refresh_ollama("")
    status = controller.cloud_credentials_status()

    assert credentials.resolve("openai") == "sk-first"
    assert readiness.host == "http://gpu-box:11434"
    assert "Host: http://gpu-box:11434" in notice
    assert "sk-first" not in status
    assert "pw" not in notice


def test_saving_or_clearing_the_ollama_host_rediscovers_on_the_generation_host():
    models = {"http://host-a:11434": ["alpha"], "http://host-b:11434": ["beta"]}
    calls = []

    def list_models(*, host_address, **_):
        calls.append(("list", host_address))
        return models[host_address]

    def inspect(*, model_name, host_address, **_):
        calls.append(("show", host_address, model_name))
        return {"model_capabilities": {}}

    catalog = ModelCatalog(ollama_list_loader=list_models, ollama_model_loader=inspect)
    credentials = CredentialStore(
        environment={"OLLAMA_API_HOST_ADDRESS": "http://host-a:11434"}
    )
    controller = StudioController(object(), catalog, credentials)
    _ollama_values(controller, "", "Ollama", True)
    assert calls[-1] == ("show", "http://host-a:11434", "alpha")

    def save(host):
        return lambda: controller.save_credentials("", "", "", host)

    provider, model, *_ = _credential_values(
        controller, save("http://host-b:11434"), "Ollama"
    )
    assert model["value"] == "beta"
    assert calls[-2:] == [
        ("list", "http://host-b:11434"),
        ("show", "http://host-b:11434", "beta"),
    ]
    assert catalog.lookup("Ollama", "beta").available
    assert credentials.provider_credentials().ollama_host == "http://host-b:11434"

    # Reasoning edits reuse the newly discovered host's capabilities.
    before = list(calls)
    controller.control_view("Ollama", "beta", thinking=True)
    controller.control_view("Ollama", "beta", thinking=False)
    assert calls == before

    # An unchanged host or a cloud-only change leaves discovery alone.
    before = list(calls)
    _credential_values(controller, save("http://host-b:11434"), "Ollama")
    _credential_values(
        controller, lambda: controller.save_credentials("sk", "", "", ""), "Ollama"
    )
    assert calls == before

    # Clearing falls back to the environment host; a cloud selection is kept.
    provider, model, *_, status = _credential_values(
        controller, controller.clear_credentials, "OpenAI"
    )
    assert provider["value"] == "OpenAI"
    assert calls[-1] == ("list", "http://host-a:11434")
    assert catalog.ollama_status().models == ("alpha",)
    assert status == (
        "**Not configured**\n\n- OpenAI\n- Anthropic\n- Gemini\n- OpenRouter"
    )
    assert credentials.resolve("ollama") == "http://host-a:11434"


@pytest.mark.parametrize("unreachable", [False, True], ids=["empty", "unreachable"])
def test_host_change_drops_stale_ollama_controls_when_discovery_fails(unreachable):
    def list_models(*, host_address, **_):
        if host_address == "http://host-a:11434":
            return ["alpha"]
        if unreachable:
            raise ConnectionError("offline")
        return []

    catalog = ModelCatalog(
        ollama_list_loader=list_models,
        ollama_model_loader=lambda **_: {"model_capabilities": {}},
    )
    credentials = CredentialStore(
        environment={"OLLAMA_API_HOST_ADDRESS": "http://host-a:11434"}
    )
    controller = StudioController(object(), catalog, credentials)
    _ollama_values(controller, "", "Ollama", True)

    provider, model, *_ = _credential_values(
        controller,
        lambda: controller.save_credentials("", "", "", "http://host-b:11434"),
        "Ollama",
    )

    assert provider["value"] != "Ollama"
    assert "Ollama" not in provider["choices"]
    assert model["value"] != "alpha"
    assert catalog.ollama_status().models == ()
    assert credentials.resolve("ollama") == "http://host-b:11434"


def test_settings_cards_save_keys_and_host_independently(tmp_path):
    import asyncio

    from gradio.state_holder import SessionState

    class Service:
        def history(self):
            return []

        def favorites(self):
            return []

    calls = []

    def list_models(*, host_address, **_):
        calls.append(host_address)
        return ["local"]

    credentials = CredentialStore(environment={"OPENAI_API_KEY": "environment-key"})
    catalog = ModelCatalog(
        ollama_list_loader=list_models,
        ollama_model_loader=lambda **_: {"model_capabilities": {}},
    )
    service = Service()
    service.store = type("Store", (), {"studio_root": tmp_path})()
    app = create_app(service=service, catalog=catalog, credentials=credentials)
    config = app.get_config_file()
    components = {item["id"]: item for item in config["components"]}
    accordion = next(
        item
        for item in components.values()
        if item["props"].get("label") == "Change API keys"
    )
    assert accordion["props"]["open"] is False

    def handler(label):
        button = next(
            item
            for item in components.values()
            if item["type"] == "button" and item["props"]["value"] == label
        )
        return next(
            item
            for item in config["dependencies"]
            if (button["id"], "click") in map(tuple, item["targets"])
        )

    async def exercise():
        state = SessionState(app)
        host = handler("Save host")
        result = await app.process_api(
            host["id"], ["http://new-host:11434", "OpenAI"], state=state
        )
        assert calls == ["http://new-host:11434"]
        assert "1 model" in result["data"][-2]
        assert "new-host" in result["data"][-2]
        assert credentials.resolve("openai") == "environment-key"
        keys = handler("Save keys in memory")
        saved = await app.process_api(
            keys["id"], ["temporary-key", "", "", "router-key", "OpenAI"], state=state
        )
        assert credentials.resolve("openai") == "temporary-key"
        assert credentials.resolve("openrouter") == "router-key"
        assert credentials.resolve("ollama") == "http://new-host:11434"
        assert calls == ["http://new-host:11434"]
        assert "Session override" in saved["data"][9]
        assert "temporary-key" not in str(saved["data"])
        assert "router-key" not in str(saved["data"])
        assert all(value["value"] == "" for value in saved["data"][10:14])
        reset = handler("Use default")
        await app.process_api(reset["id"], ["OpenAI"], state=state)
        assert credentials.resolve("ollama") is None
        assert credentials.resolve("openai") == "temporary-key"
        assert calls == ["http://new-host:11434", "http://localhost:11434"]

    asyncio.run(exercise())


def test_control_transitions_preserve_only_supported_values():
    controller = StudioController(object(), _ControlCatalog(), object())
    direct = controller.control_view(
        "Any", "temp-b", previous_mode="temperature", requested_temperature=1.4
    )
    effort = controller.control_view(
        "Any", "effort", previous_mode="temperature", effort="medium"
    )
    effort_to_effort = controller.control_view(
        "Any", "effort", previous_mode="effort", effort="high"
    )
    returned = controller.control_view(
        "Any", "temp-a", previous_mode="effort", requested_temperature=1.4
    )
    toggle = controller.control_view(
        "Any", "budget", previous_mode="temperature", thinking=True
    )

    assert direct.temperature_value == 1.4
    assert direct.context_visible is False
    assert effort.effort_value == "low"
    assert effort.effort_visible is True
    assert effort.thinking_visible is False
    assert effort.temperature_visible is False
    assert effort_to_effort.effort_value == "high"
    assert returned.temperature_value == 1.4
    assert toggle.thinking_value is False


def test_added_none_effort_turns_reasoning_off_and_frees_temperature():
    controller = StudioController(object(), _ControlCatalog(), object())
    off = controller.control_view(
        "Any", "switchable", previous_mode="effort", requested_temperature=0.4
    )
    on = controller.control_view(
        "Any",
        "switchable",
        previous_mode="effort",
        requested_temperature=0.4,
        effort="high",
    )
    settings_off = controller._settings(
        "motif", "C", "Major", "Any", "switchable", 0.4, 0.4, False, "none"
    )
    settings_on = controller._settings(
        "motif", "C", "Major", "Any", "switchable", 1.0, 0.4, False, "high"
    )

    assert off.thinking_visible is False
    assert off.effort_choices == ("none", "low", "high")
    assert (off.effort_visible, off.effort_value) == (True, "none")
    assert (off.temperature_value, off.temperature_interactive) == (0.4, True)
    assert (on.temperature_value, on.temperature_interactive) == (1.0, False)
    assert on.requested_temperature == 0.4
    assert controller.temperature_locked("Any", "switchable", False, "high")
    assert not controller.temperature_locked("Any", "switchable", False, "none")
    # ``none`` is Studio's stand-in for Core's thinking-off switch.
    assert (settings_off.extended_thinking, settings_off.effort) == (False, None)
    assert settings_off.effective_temperature == 0.4
    assert (settings_on.extended_thinking, settings_on.effort) == (True, "high")
    assert settings_on.requested_temperature == 0.4
    assert settings_on.effective_temperature == 1.0


def test_core_none_effort_is_sent_as_an_effort():
    controller = StudioController(object(), _ControlCatalog(), object())
    view = controller.control_view("Any", "none-first")
    settings = controller._settings(
        "motif", "C", "Major", "Any", "none-first", 0.7, 0.7, False, "none"
    )

    assert view.effort_choices == ("none", "low")
    assert (settings.extended_thinking, settings.effort) == (True, "none")


def test_effort_only_models_always_think_without_temperature():
    controller = StudioController(object(), _ControlCatalog(), object())
    settings = controller._settings(
        "motif", "C", "Major", "Any", "effort", 0.7, 0.7, False, "high"
    )

    assert settings.extended_thinking is True
    assert settings.effort == "high"
    assert settings.requested_temperature is None
    assert settings.effective_temperature is None


def test_thinking_without_fixed_temperature_keeps_temperature_user_controlled():
    controller = StudioController(object(), _ControlCatalog(), object())
    view = controller.control_view(
        "Any",
        "toggle",
        previous_mode="thinking",
        requested_temperature=1.4,
        thinking=True,
    )
    from_temperature = controller.control_view(
        "Any",
        "toggle",
        previous_mode="temperature",
        requested_temperature=1.2,
        thinking=True,
    )
    settings = controller._settings(
        "motif", "C", "Major", "Ollama", "toggle", 1.4, 1.4, True, None, "16384"
    )

    assert view.thinking_visible is True
    assert view.thinking_value is True
    assert view.temperature_value == 1.4
    assert view.temperature_interactive is True
    assert controller.temperature_locked("Any", "toggle", True) is False
    assert from_temperature.temperature_value == 1.2
    assert from_temperature.thinking_value is False
    assert settings.extended_thinking is True
    assert settings.effective_temperature == 1.4
    assert settings.effort is None
    assert settings.ollama_num_ctx == 16384


def test_fixed_thinking_temperature_disables_slider():
    controller = StudioController(object(), _ControlCatalog(), object())
    view = controller.control_view(
        "Any",
        "budget",
        previous_mode="thinking",
        requested_temperature=1.3,
        thinking=True,
    )
    assert view.temperature_visible is True
    assert view.temperature_interactive is False
    assert view.temperature_value == 1.0
    assert view.requested_temperature == 1.3
    assert controller.temperature_locked("Any", "budget", True) is True
    assert controller.temperature_locked("Any", "budget", False) is False


def test_always_on_reasoning_offers_no_toggle_and_always_thinks():
    controller = StudioController(object(), _ControlCatalog(), object())
    view = controller.control_view("Any", "always", thinking=True)
    settings = controller._settings(
        "motif", "C", "Major", "Any", "always", 0.5, 0.5, False, None
    )

    assert (view.thinking_visible, view.effort_visible) == (False, False)
    assert (view.temperature_visible, view.temperature_interactive) == (True, True)
    assert (settings.extended_thinking, settings.effort) == (True, None)
    assert settings.effective_temperature == 0.5


@pytest.mark.parametrize("invalid", ["8192", "0", "16,384", 16384])
def test_context_window_accepts_only_presets(invalid):
    controller = StudioController(object(), _ControlCatalog(), object())
    with pytest.raises(ValueError, match="context window preset"):
        controller._settings(
            "motif", "C", "Major", "Ollama", "temp-a", 0.7, 0.7, False, None, invalid
        )


def test_context_window_is_ollama_only_and_default_sends_nothing():
    controller = StudioController(object(), _ControlCatalog(), object())
    cloud = controller._settings(
        "motif", "C", "Major", "Any", "temp-a", 0.7, 0.7, False, None, "16384"
    )
    blank = controller._settings(
        "motif", "C", "Major", "Ollama", "temp-a", 0.7, 0.7, False, None, "default"
    )

    assert cloud.ollama_num_ctx is None
    assert blank.ollama_num_ctx is None


def test_slot_metadata_lists_every_sent_control():
    manifest = create_manifest(
        SessionSettings(
            prompt="motif",
            provider="Ollama",
            model="qwen",
            requested_temperature=0.4,
            effective_temperature=0.4,
            extended_thinking=True,
            effort="high",
            ollama_num_ctx=16384,
        ),
        core_version="0.6.0",
    )
    no_controls = create_manifest(
        SessionSettings(
            prompt="motif",
            provider="Anthropic",
            model="claude",
            requested_temperature=None,
            effective_temperature=None,
        ),
        core_version="0.6.0",
    )

    assert _slot_metadata(manifest) == (
        "Ollama · qwen · effort high · temperature 0.4 · context 16,384"
    )
    assert _slot_metadata(no_controls) == "Anthropic · claude · model defaults"


def test_accounting_is_session_level_and_omits_unavailable_fields():
    manifest = create_manifest(
        SessionSettings(prompt="motif", provider="OpenAI", model="test"),
        core_version="0.5.3",
    )
    manifest.batch.total_cost = 0.012
    manifest.batch.input_tokens = 10
    view = _view_for_manifest(manifest)
    assert view.accounting == "Cost $0.012000 · Input 10 tokens"
    assert view.batch_error == ""


def test_stream_skips_superseded_snapshots_and_finishes_with_saved_session():
    manifest = _retry_manifest()
    changed = manifest.model_copy(deep=True)
    changed.title = "Changed"
    service = _RetryService(manifest)
    service.active_session_id = manifest.session_id

    stale = manifest.model_copy(update={"title": "Superseded"})
    queued = deque(
        SimpleNamespace(manifest=saved.model_copy(deep=True))
        for saved in (manifest, stale, changed)
        for _slot in saved.slots
    )

    def events(session_id, *, timeout=None):
        while queued:
            yield queued.popleft()
        service.active_session_id = None

    service.events = events
    controller = StudioController(service, _Catalog(), object())
    rendered = []
    controller._view = lambda m, **_: rendered.append(m.title)
    list(controller.retry_audio(manifest.session_id, "01"))
    assert rendered == [manifest.title, "Changed", manifest.title]
