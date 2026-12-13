"""Offline regression coverage for the individual-loop favorites flow."""

from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import pytest

from conductor_studio.app import (
    StudioController,
    _view_values,
    create_app,
    favorite_eligible,
)
from conductor_studio.credentials import CredentialStore
from conductor_studio.models import (
    MAX_VARIATIONS,
    AudioInfo,
    AudioState,
    ErrorCategory,
    FailureInfo,
    MidiState,
    SessionManifest,
    SessionSettings,
    SlotState,
)
from conductor_studio.piano_roll import empty_piano_roll
from conductor_studio.services import ActiveSessionError, StudioService
from conductor_studio.storage import SessionStore, StorageError

CARD_OUTPUTS = MAX_VARIATIONS * 9
APP_OUTPUTS = CARD_OUTPUTS + 6


def saved_session(store, day, favorite_slots=("01", "03")):
    manifest = SessionManifest.create(
        SessionSettings(prompt=f"Loop set {day}", provider="OpenAI", model="test"),
        core_version="test",
        session_id=f"202610{day:02d}-120000_fixture1",
        now=datetime(2026, 10, day, 12, tzinfo=UTC),
    )
    manifest.batch.batch_id = "batch"
    manifest.batch.generation_ids = [f"gen-{i}" for i in range(4)]
    for i, slot in enumerate(manifest.slots):
        slot.state = SlotState.SUCCEEDED
        slot.midi = MidiState.READY
        slot.artifacts.midi = f"core/generations/gen-{i}/loop.mid"
        slot.favorite = slot.slot_id in favorite_slots
    manifest.refresh_status()
    store.create(manifest)
    for slot in manifest.slots:
        path = store.session_dir(manifest.session_id) / slot.artifacts.midi
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"MThd")
    return manifest


@pytest.fixture
def favorites(tmp_path):
    store = SessionStore(tmp_path / "studio")
    older = saved_session(store, 1)
    newer = saved_session(store, 2)
    service = StudioService(store=store, credentials=CredentialStore(environment={}))
    controller = StudioController(
        service,
        object(),
        service.credentials,
    )
    return controller, store, older, newer


def identity(manifest, slot):
    return f"{manifest.session_id}|{slot}"


def test_collection_orders_by_session_and_open_selects_top(favorites):
    controller, _, older, newer = favorites
    view = controller.favorites_view(entering=True)
    assert [value for _, value in view.choices] == [
        identity(newer, "01"),
        identity(newer, "03"),
        identity(older, "01"),
        identity(older, "03"),
    ]
    assert view.selection == identity(newer, "01")
    assert view.card.slot_id == "01"
    assert "Loop set 2" in view.choices[0][0]
    assert "Variant 1" in view.choices[0][0]
    assert "2026-10-02" in view.choices[0][0]


def test_refresh_keeps_identity_but_tab_entry_selects_top(favorites):
    controller, _, older, newer = favorites
    selected = identity(older, "03")
    initial = controller.favorites_view(selected)
    assert initial.selection == selected
    assert controller.favorites_view(selected, initial.choices).selection == selected
    assert controller.favorites_view(
        selected, initial.choices, entering=True
    ).selection == identity(newer, "01")


def test_unfavorite_selects_next_then_previous_then_empty(favorites):
    controller, store, older, newer = favorites
    current = controller.favorites_view(identity(newer, "03"))
    controller.toggle_favorite(newer.session_id, "03")
    updated = controller.favorites_view(current.selection, current.choices)
    assert updated.selection == identity(older, "01")
    current = controller.favorites_view(identity(older, "03"))
    controller.toggle_favorite(older.session_id, "03")
    updated = controller.favorites_view(current.selection, current.choices)
    assert updated.selection == identity(older, "01")
    for manifest, slot in store.favorites():
        store.set_favorite(manifest.session_id, slot, False)
    empty = controller.favorites_view(updated.selection, updated.choices)
    assert empty.selection is None
    assert empty.card is None
    assert "No favorite loops yet." in empty.notice


def test_delete_removes_source_favorites_and_clears_stale_selection(favorites):
    controller, _, older, newer = favorites
    before = controller.favorites_view(identity(newer, "01"))
    controller.delete_session(newer.session_id)
    after = controller.favorites_view(before.selection, before.choices)
    assert after.selection == identity(older, "01")
    assert all(newer.session_id not in value for _, value in after.choices)
    assert controller.reopen(older.session_id).session_id == older.session_id


def test_star_persists_only_one_variation_and_refreshes_collection(favorites):
    controller, store, _, newer = favorites
    before = controller.favorites_view(identity(newer, "01"))
    controller.toggle_favorite(newer.session_id, "02")
    after = controller.favorites_view(before.selection, before.choices)
    assert after.selection == before.selection
    assert identity(newer, "02") in [value for _, value in after.choices]
    assert [slot.favorite for slot in store.load(newer.session_id).slots] == [
        True,
        True,
        True,
        False,
    ]


def test_no_session_and_blank_prompt_cannot_enable_favorites(favorites):
    controller, _, _, _ = favorites
    (view,) = controller.generate(
        " ", "C", "Major", "OpenAI", "test", 0.7, 0.7, False, None
    )
    assert view.session_id is None
    assert view.generate_enabled
    assert all(
        _view_values(view)[index * 9 + 6]["interactive"] is False for index in range(4)
    )
    rejected = controller.toggle_favorite(None, "01")
    assert rejected.notice
    assert rejected.session_id is None


def test_startup_failure_cannot_enable_favorites(favorites):
    controller, _, _, _ = favorites
    # An unavailable catalog/settings lookup fails before any Core request.
    (view,) = controller.generate(
        "motif", "C", "Major", "OpenAI", "test", 0.7, 0.7, False, None
    )
    assert view.session_id is None
    assert view.notice
    assert all(
        _view_values(view)[index * 9 + 6]["interactive"] is False for index in range(4)
    )


def test_missing_midi_blocks_star_but_allows_unfavorite(favorites):
    controller, store, _, newer = favorites
    manifest = store.load(newer.session_id)
    assert favorite_eligible(manifest, manifest.slot("02"), store)
    store.artifact_path(newer.session_id, manifest.slot("02").artifacts.midi).unlink()
    assert not favorite_eligible(manifest, manifest.slot("02"), store)
    rejected = controller.toggle_favorite(newer.session_id, "02")
    assert rejected.notice
    assert not store.load(newer.session_id).slot("02").favorite
    store.artifact_path(newer.session_id, manifest.slot("01").artifacts.midi).unlink()
    missing = controller.favorites_view(identity(newer, "01"))
    assert missing.card is not None
    assert missing.card.midi_path is None
    assert missing.notice or missing.card.warning
    controller.toggle_favorite(newer.session_id, "01")
    assert not store.load(newer.session_id).slot("01").favorite


@pytest.mark.parametrize(
    ("kind", "label"),
    [("piano_roll", "piano roll"), ("audio", "audio preview"), ("midi", "MIDI")],
)
def test_media_warnings_match_history_and_favorites_without_hiding_usable_files(
    favorites, kind, label
):
    controller, store, _, newer = favorites
    manifest = store.load(newer.session_id)
    slot = manifest.slot("01")
    slot.artifacts.piano_roll = "variants/01/piano-roll.png"
    slot.artifacts.audio = "variants/01/preview.mp3"
    slot.audio = AudioInfo(state=AudioState.READY)
    store.save(manifest)
    for ref in (slot.artifacts.piano_roll, slot.artifacts.audio):
        path = store.session_dir(newer.session_id) / ref
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"offline media fixture")
    broken_ref = getattr(slot.artifacts, kind)
    store.artifact_path(newer.session_id, broken_ref).unlink()

    history_card = controller.reopen(newer.session_id).cards[0]
    favorite_card = controller.favorites_view(identity(newer, "01")).card
    assert history_card.warning == favorite_card.warning == f"Unavailable: {label}."
    for media_kind, field in (
        ("piano_roll", "piano_roll"),
        ("audio", "audio_path"),
        ("midi", "midi_path"),
    ):
        assert bool(getattr(history_card, field)) is (media_kind != kind)
        assert bool(getattr(favorite_card, field)) is (media_kind != kind)
    assert history_card.favorite_enabled
    assert favorite_card.favorite_enabled
    assert store.load(newer.session_id).slot("01").favorite


def test_stale_identity_and_invalid_slot_fail_gracefully(favorites):
    controller, _, _, newer = favorites
    rejected = controller.toggle_favorite(newer.session_id, "99")
    assert rejected.notice
    assert controller.toggle_favorite("missing", "01").notice
    refreshed = controller.favorites_view("missing|99")
    assert refreshed.selection == identity(newer, "01")


def test_busy_service_refuses_favorite_mutations(favorites):
    controller, store, _, newer = favorites
    controller.service._active_session_id = newer.session_id
    with pytest.raises(ActiveSessionError):
        controller.service.set_favorite(newer.session_id, "02", True)
    assert controller.toggle_favorite(newer.session_id, "02").notice
    assert not store.load(newer.session_id).slot("02").favorite


def test_favorite_selection_is_per_browser(favorites):
    controller, _, older, newer = favorites
    first_browser = controller.favorites_view(identity(older, "03"))
    second_browser = controller.favorites_view(identity(newer, "01"))
    assert first_browser.selection != second_browser.selection
    assert controller.favorites_view(
        first_browser.selection, first_browser.choices
    ).selection == identity(older, "03")


def build_app(controller):
    class Catalog:
        def providers(self):
            return ()

        def models(self, provider):
            return ()

    return create_app(service=controller.service, catalog=Catalog())


def callback(app, name):
    return next(
        fn.fn for fn in app.fns.values() if getattr(fn.fn, "__name__", None) == name
    )


def test_source_callback_loads_history_and_handles_deleted_source(favorites):
    controller, _, _, newer = favorites
    app = build_app(controller)
    view = controller.favorites_view(identity(newer, "03"))
    order = tuple(value for _, value in view.choices)
    result = callback(app, "open_source_event")(view.selection, order, view.selection)
    assert result[CARD_OUTPUTS + 1] == newer.session_id
    assert result[APP_OUTPUTS]["value"] == newer.session_id
    assert result[APP_OUTPUTS + 1].selected == "history"
    assert result[APP_OUTPUTS + 2]["visible"] is True
    controller.delete_session(newer.session_id)
    stale = callback(app, "open_source_event")(view.selection, order, view.selection)
    assert "unavailable" in stale[APP_OUTPUTS + 13]
    assert newer.session_id not in stale[APP_OUTPUTS + 4]


def test_stale_sidebar_click_reconciles_visible_selection(favorites):
    controller, store, older, newer = favorites
    app = build_app(controller)
    view = controller.favorites_view(identity(newer, "03"))
    order = tuple(value for _, value in view.choices)
    store.set_favorite(newer.session_id, "03", False)
    result = callback(app, "select_favorite")(view.selection, order)
    assert result[0]["value"] == identity(older, "01")
    assert result[1] == identity(older, "01")
    assert view.selection not in result[2]


def test_refresh_clears_audio_that_disappeared_and_preserves_history_selection(
    favorites,
):
    controller, store, _, newer = favorites
    manifest = store.load(newer.session_id)
    slot = manifest.slot("01")
    slot.artifacts.audio = "variants/01/preview.mp3"
    store.save(manifest)
    audio = store.session_dir(newer.session_id) / slot.artifacts.audio
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"ID3")
    app = build_app(controller)
    selected = identity(newer, "01")
    view = controller.favorites_view(selected)
    order = tuple(value for _, value in view.choices)
    assert view.card.audio_path
    refresh = callback(app, "refresh_library")
    preserved = refresh(selected, order, newer.session_id, view.card.audio_path)
    assert preserved[0]["value"] == newer.session_id
    assert preserved[7] == {"__type__": "update"}  # unchanged audio source
    audio.unlink()
    missing = refresh(selected, order, "missing")
    assert missing[0]["value"] is None
    assert missing[7] is None
    assert "audio preview" in missing[5]["value"]
    assert missing[12] is None
    audio.write_bytes(b"ID3")
    restored = refresh(selected, order, newer.session_id, missing[12])
    assert restored[7] == view.card.audio_path
    assert restored[12] == view.card.audio_path


def test_unfavorite_callback_refreshes_sidebar_batch_labels_and_history(favorites):
    controller, store, _, newer = favorites
    app = build_app(controller)
    selected = identity(newer, "01")
    view = controller.favorites_view(selected)
    order = tuple(value for _, value in view.choices)
    result = callback(app, "unfavorite_event")(
        selected, order, newer.session_id, newer.session_id, selected
    )
    assert not store.load(newer.session_id).slot("01").favorite
    assert result[1] == identity(newer, "03")
    assert result[13 + 6]["value"] == "\u2606 Favorite"
    assert result[-1]["value"] == newer.session_id
    assert newer.session_id in [value for _, value in result[-1]["choices"]]


def test_pending_sidebar_selection_cannot_remove_or_open_the_previous_loop(favorites):
    controller, store, older, newer = favorites
    app = build_app(controller)
    selected = identity(newer, "01")
    chosen = identity(older, "03")
    order = tuple(value for _, value in controller.favorites_view(selected).choices)
    result = callback(app, "unfavorite_event")(
        selected, order, newer.session_id, newer.session_id, chosen
    )
    assert store.load(newer.session_id).slot("01").favorite
    assert store.load(older.session_id).slot("03").favorite
    assert "finish loading" in result[10]
    assert all(value == {"__type__": "update"} for value in result[13:])
    source = callback(app, "open_source_event")(selected, order, chosen)
    assert all(value == {"__type__": "update"} for value in source[: APP_OUTPUTS + 3])
    assert "finish loading" in source[APP_OUTPUTS + 13]
    # Once the latest choice settles, actions operate on that exact loop.
    settled = callback(app, "select_favorite")(chosen, order)
    source = callback(app, "open_source_event")(settled[1], settled[2], chosen)
    assert source[CARD_OUTPUTS + 1] == older.session_id
    callback(app, "unfavorite_event")(
        settled[1], settled[2], newer.session_id, newer.session_id, chosen
    )
    assert not store.load(older.session_id).slot("03").favorite
    assert store.load(newer.session_id).slot("01").favorite


@pytest.mark.parametrize("succeeds", [True, False])
def test_retry_completion_refreshes_favorite_opened_during_audio_work(
    favorites, succeeds
):
    controller, store, _, newer = favorites
    manifest = store.load(newer.session_id)
    manifest.slot("01").audio = AudioInfo(
        state=AudioState.FAILED,
        retryable=True,
        failure=FailureInfo(
            category=ErrorCategory.AUDIO, message="Offline fixture failure"
        ),
    )
    store.save(manifest)
    gate = Event()

    class Adapter:
        def render_audio(self, manifest, slot_id):
            if not gate.wait(5):
                raise RuntimeError("test did not release the audio retry")
            if not succeeds:
                raise RuntimeError("offline render failure")
            slot = manifest.slot(slot_id)
            slot.artifacts.audio = f"variants/{slot_id}/preview.mp3"
            path = store.session_dir(manifest.session_id) / slot.artifacts.audio
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"ID3")
            slot.audio = AudioInfo(state=AudioState.READY)

    controller.service.adapter_factory = lambda *args: Adapter()
    app = build_app(controller)
    selected = identity(newer, "01")
    order = tuple(value for _, value in controller.favorites_view(selected).choices)
    stream = callback(app, "retry")(newer.session_id)
    try:
        initial = next(stream)
        busy = callback(app, "refresh_library")(selected, order, newer.session_id)
        assert busy[7] is None
        assert busy[9]["interactive"] is False
    finally:
        gate.set()
        list(stream)

    config = app.get_config_file()
    retry = next(
        dep
        for dep in config["dependencies"]
        if getattr(app.fns[dep["id"]].fn, "__name__", None) == "retry"
    )
    completion = next(
        dep for dep in config["dependencies"] if dep["trigger_after"] == retry["id"]
    )
    refreshed = app.fns[completion["id"]].fn(
        selected, order, newer.session_id, None, initial[-1]
    )
    assert refreshed[2] == selected
    assert refreshed[9]["interactive"] is True
    if succeeds:
        assert refreshed[7] == controller.favorites_view(selected).card.audio_path
        assert refreshed[12] == refreshed[7]
    else:
        assert refreshed[7] is None
        assert "Audio rendering failed" in refreshed[5]["value"]


@pytest.mark.parametrize("retry_target", ["selected", "other_slot", "other_session"])
def test_audio_completion_preserves_other_loops_but_reloads_the_retried_loop(
    favorites, retry_target
):
    controller, store, older, newer = favorites
    manifest = store.load(newer.session_id)
    slot = manifest.slot("01")
    slot.artifacts.audio = "variants/01/preview.mp3"
    slot.audio = AudioInfo(state=AudioState.READY)
    store.save(manifest)
    audio = store.session_dir(newer.session_id) / slot.artifacts.audio
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"ID3")
    app = build_app(controller)
    selected = identity(newer, "01")
    view = controller.favorites_view(selected)
    order = tuple(value for _, value in view.choices)
    retried = {
        "selected": selected,
        "other_slot": identity(newer, "03"),
        "other_session": identity(older, "01"),
    }[retry_target]
    if retry_target == "selected":
        replacement = audio.with_name("preview-retry.mp3")
        replacement.write_bytes(b"ID3 replacement")
        slot.artifacts.audio = "variants/01/preview-retry.mp3"
        store.save(manifest)
        audio.unlink()
    refreshed = callback(app, "refresh_after_audio_retry")(
        selected, order, older.session_id, view.card.audio_path, retried
    )
    assert refreshed[2] == selected
    assert refreshed[9]["interactive"] is True
    if retry_target == "selected":
        assert refreshed[7] != view.card.audio_path
        assert Path(refreshed[7]).read_bytes() == b"ID3 replacement"
        assert not Path(view.card.audio_path).exists()
    else:
        assert refreshed[7] == {"__type__": "update"}


@pytest.mark.parametrize("user_stayed", [True, False])
def test_favorite_retry_recovers_unavailable_audio_without_generation(
    favorites, user_stayed
):
    controller, store, older, newer = favorites
    manifest = store.load(newer.session_id)
    manifest.slot("01").audio = AudioInfo(
        state=AudioState.UNAVAILABLE,
        retryable=False,
        failure=FailureInfo(
            category=ErrorCategory.AUDIO, message="Audio unavailable fixture"
        ),
    )
    store.save(manifest)
    calls = []

    class Adapter:
        def generate_batch(self, *args):
            pytest.fail("favorite audio retry must not generate a batch")

        def render_audio(self, manifest, slot_id):
            calls.append(slot_id)
            slot = manifest.slot(slot_id)
            slot.artifacts.audio = f"variants/{slot_id}/preview.mp3"
            path = store.session_dir(manifest.session_id) / slot.artifacts.audio
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"ID3")
            slot.audio = AudioInfo(state=AudioState.READY)

    controller.service.adapter_factory = lambda *args: Adapter()
    app = build_app(controller)
    selected = identity(newer, "01")
    view = controller.favorites_view(selected)
    assert view.card.audio_retry_visible
    order = tuple(value for _, value in view.choices)
    retry = callback(app, "retry_favorite_audio")
    busy, (retried, notice, *_) = retry(selected, selected)
    assert busy[2]["interactive"] is False
    assert (calls, retried, notice) == (["01"], selected, "")
    # The user may move on while audio renders; the refresh uses current state.
    current = selected if user_stayed else identity(older, "01")
    session = newer.session_id if user_stayed else older.session_id
    refreshed = callback(app, "refresh_after_favorite_retry")(
        current, order, None, None, retried, session
    )
    assert refreshed[2] == current
    assert refreshed[9]["interactive"] is True
    if user_stayed:
        assert refreshed[7] == controller.favorites_view(selected).card.audio_path
        assert refreshed[13]["visible"] is False
        assert "Ready" in refreshed[14]
    else:
        assert refreshed[14] == {"__type__": "update"}
    # A sidebar choice that has not settled must not retry the previous loop.
    (pending,) = retry(selected, identity(older, "01"))
    assert pending[0] is None
    assert "finish loading" in pending[1]
    assert calls == ["01"]


def test_refresh_media_republishes_restored_midi_and_keeps_selection(favorites):
    controller, store, older, _ = favorites
    selected = identity(older, "03")
    midi = store.session_dir(older.session_id) / older.slot("03").artifacts.midi
    midi.unlink()
    app = build_app(controller)
    order = tuple(value for _, value in controller.favorites_view(selected).choices)
    refresh = callback(app, "refresh_favorite_media")
    missing = refresh(selected, order)
    assert missing[1] == selected
    assert missing[7]["visible"] is False
    assert "MIDI" in missing[4]["value"]
    midi.write_bytes(b"MThd")
    restored = refresh(selected, order)
    assert restored[1] == selected
    assert restored[7]["visible"] is True
    assert restored[4]["visible"] is False


def test_ui_event_wiring_refreshes_libraries_after_generation_and_mutations(favorites):
    controller, _, _, _ = favorites
    app = build_app(controller)
    config = app.get_config_file()
    ids = {c["props"].get("elem_id"): c["id"] for c in config["components"]}
    sidebar = next(c for c in config["components"] if c["type"] == "radio")
    selection = next(
        dep
        for dep in config["dependencies"]
        if getattr(app.fns[dep["id"]].fn, "__name__", None) == "select_favorite"
    )
    assert selection["trigger_mode"] == "always_last"
    for name in ("unfavorite_event", "open_source_event"):
        action = next(
            dep
            for dep in config["dependencies"]
            if getattr(app.fns[dep["id"]].fn, "__name__", None) == name
        )
        assert action["inputs"][-1] == sidebar["id"]
    assert sidebar["id"] in [
        output for dep in config["dependencies"] for output in dep["outputs"]
    ]
    assert not any(
        c["props"].get("label") == "Favorite variants" for c in config["components"]
    )
    refreshes = [
        dep
        for dep in config["dependencies"]
        if getattr(app.fns[dep["id"]].fn, "__name__", None)
        in {"refresh_library", "refresh_after_audio_retry"}
    ]
    assert len(refreshes) == MAX_VARIATIONS + 2  # retries, generate button and submit
    assert all(dep["trigger_after"] is not None for dep in refreshes)
    retry_dependencies = [
        dep
        for dep in config["dependencies"]
        if getattr(app.fns[dep["id"]].fn, "__name__", None) == "retry"
    ]
    assert len(retry_dependencies) == MAX_VARIATIONS
    for retry in retry_dependencies:
        refresh = next(dep for dep in refreshes if dep["trigger_after"] == retry["id"])
        assert sidebar["id"] in refresh["outputs"]
        assert len(refresh["inputs"]) == 5
        # The refresh consumes the retried identity captured by the generator,
        # independently from the active History session or favorite selection.
        assert refresh["inputs"][-1] == retry["outputs"][-1]
    for component in config["components"]:
        if component["type"] == "button" and component["props"].get("value") in {
            "\u2606 Favorite",
            "\u2605 Unfavorite",
            "Delete session permanently",
        }:
            event = next(
                dep
                for dep in config["dependencies"]
                if (component["id"], "click") in map(tuple, dep["targets"])
            )
            assert sidebar["id"] in event["outputs"]
    assert "favorites-sidebar" in ids
    assert "favorites-main" in ids


def test_deleting_the_displayed_session_clears_results_and_artifacts(favorites):
    controller, store, older, newer = favorites
    manifest = store.load(newer.session_id)
    artifacts = manifest.slot("01").artifacts
    artifacts.audio = "variants/01/preview.mp3"
    artifacts.piano_roll = "variants/01/piano-roll.png"
    store.save(manifest)
    for relative in (artifacts.audio, artifacts.piano_roll):
        path = store.session_dir(newer.session_id) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"media")
    app = build_app(controller)
    card = controller.reopen(newer.session_id).cards[0]
    session_dir = store.session_dir(newer.session_id)
    assert card.piano_roll is not None
    assert card.audio_path
    assert card.midi_path
    other = controller.reopen(older.session_id).cards[0].midi_path

    delete = callback(app, "delete_event")
    results = delete(newer.session_id, newer.session_id, None, ())[15:]

    assert (
        results[CARD_OUTPUTS + 1] is None
    )  # active_session no longer names the deleted session
    assert results[3] == empty_piano_roll()  # piano roll shows the blank grid
    assert results[4] is None  # audio player unloads, stopping playback
    assert results[5]["value"] is None
    assert results[5]["visible"] is False
    assert not session_dir.exists()
    for relative in (artifacts.audio, artifacts.piano_roll, artifacts.midi):
        assert not (session_dir / relative).exists()
    assert Path(other).is_file()


def test_deleting_another_session_keeps_the_displayed_results(favorites):
    controller, _, older, newer = favorites
    delete = callback(build_app(controller), "delete_event")
    results = delete(older.session_id, newer.session_id, None, ())[15:]
    assert all(value == {"__type__": "update"} for value in results)


@pytest.mark.parametrize("display_deleted", [True, False])
def test_stale_delete_reconciles_only_the_deleted_display(favorites, display_deleted):
    controller, store, older, newer = favorites
    delete = callback(build_app(controller), "delete_event")
    displayed = newer.session_id if display_deleted else older.session_id
    # Another browser tab removes the session after this tab loaded it.
    store.delete_session(newer.session_id)

    values = delete(newer.session_id, displayed, None, ())

    assert values[0]["value"] is None
    assert newer.session_id not in {value for _, value in values[0]["choices"]}
    assert values[14] == "This session was already deleted or is missing."
    results = values[15:]
    if display_deleted:
        assert results[CARD_OUTPUTS + 1] is None
        assert results[3] == empty_piano_roll()
        assert results[4] is None
        assert results[5]["value"] is None
        assert results[5]["visible"] is False
    else:
        assert all(value == {"__type__": "update"} for value in results)


def test_failed_delete_keeps_selection_and_shows_retry_banner(favorites, monkeypatch):
    controller, store, _, newer = favorites
    app = build_app(controller)
    delete = callback(app, "delete_event")

    def fail_delete(session_id):
        raise StorageError("private filesystem details")

    with monkeypatch.context() as patch:
        patch.setattr(controller.service, "delete_session", fail_delete)
        failed = delete(newer.session_id, newer.session_id, None, ())

    assert failed[0]["value"] == newer.session_id
    assert 'role="alert"' in failed[14]
    assert "Couldn't finish deleting" in failed[14]
    assert "Some files may already be removed" in failed[14]
    assert "try deleting it again" in failed[14]
    assert "private filesystem details" not in failed[14]
    assert all(value == {"__type__": "update"} for value in failed[15:])
    assert store.load(newer.session_id)

    retried = delete(newer.session_id, newer.session_id, None, ())
    assert retried[0]["value"] is None
    assert retried[14] == ""
    assert retried[15:][CARD_OUTPUTS + 1] is None
    assert not store.session_dir(newer.session_id).exists()


def test_history_selection_clears_previous_notice(favorites):
    controller, _, _, _ = favorites
    app = build_app(controller)
    clear = callback(app, "clear_history_notice")
    assert clear() == ""
    config = app.get_config_file()
    dropdown = next(
        component
        for component in config["components"]
        if component["props"].get("label") == "Saved sessions"
    )
    dependency = next(
        dependency
        for dependency in config["dependencies"]
        if (dropdown["id"], "input") in map(tuple, dependency["targets"])
    )
    delete_dependency = next(
        dependency
        for dependency in config["dependencies"]
        if dependency.get("api_name") == "delete_event"
    )
    assert dependency["outputs"] == [delete_dependency["outputs"][14]]


def test_audio_retry_for_a_deleted_session_shows_unavailable(favorites):
    controller, _, _, newer = favorites
    controller.delete_session(newer.session_id)
    (view,) = controller.retry_audio(newer.session_id, "01")
    assert view.session_id is None
    assert "no longer available" in view.notice
    assert view.generate_enabled


@pytest.mark.parametrize("payload", ['{"bars": []}', "{broken", None])
def test_saved_roll_in_results_and_favorites(favorites, payload):
    from conductor_studio.app import _favorites_values
    from conductor_studio.piano_roll import render_loop

    controller, store, _, manifest = favorites
    manifest = store.load(manifest.session_id)
    slot = manifest.slot("01")
    slot.artifacts.piano_roll = "variants/01/piano-roll.png"
    slot.artifacts.loop = "variants/01/loop.json" if payload is not None else None
    directory = store.session_dir(manifest.session_id) / "variants/01"
    render_loop({"bars": []}, directory / "piano-roll.png")
    if payload is not None:
        (directory / "loop.json").write_text(payload, encoding="utf-8")
    store.save(manifest)

    results = controller.reopen(manifest.session_id)
    favorite = controller.favorites_view(identity(manifest, "01"))
    result_plot = _view_values(results)[3]
    favorite_plot = _favorites_values(favorite)[5]
    assert result_plot.to_json() == favorite_plot.to_json()
    import gradio as gr

    serialized = gr.Plot().postprocess(result_plot)
    assert serialized.type == "plotly"
    if payload == '{"bars": []}':
        assert any(
            a.text == "No notes in this loop" for a in result_plot.layout.annotations
        )
    else:
        assert result_plot.data[0].type == "image"
        assert result_plot.data[0].source.startswith("data:image/png;base64,")
    assert ("Interactive piano roll unavailable" in results.cards[0].warning) == (
        payload == "{broken"
    )


def test_piano_roll_components_are_interactive_plots(favorites):
    controller, _, _, _ = favorites
    config = build_app(controller).get_config_file()
    rolls = [
        component
        for component in config["components"]
        if "piano-roll" in component["props"].get("elem_classes", [])
    ]
    assert len(rolls) == MAX_VARIATIONS + 1
    assert all(component["type"] == "plot" for component in rolls)
    assert all(component["props"]["show_label"] is False for component in rolls)
    # A figure at page load makes Gradio load Plotly before the first variant.
    assert all(component["props"]["value"] is not None for component in rolls)


def test_missing_png_does_not_warn_when_interactive_roll_is_available(favorites):
    controller, store, _, manifest = favorites
    manifest = store.load(manifest.session_id)
    slot = manifest.slot("01")
    slot.artifacts.piano_roll = "variants/01/missing.png"
    slot.artifacts.loop = "variants/01/loop.json"
    path = store.session_dir(manifest.session_id) / slot.artifacts.loop
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"bars": []}', encoding="utf-8")
    store.save(manifest)

    view = controller.reopen(manifest.session_id)
    assert view.cards[0].piano_roll is not None
    assert "Unavailable: piano roll" not in view.cards[0].warning
