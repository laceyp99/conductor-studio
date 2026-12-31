"""History cards and the session viewer built from saved sessions."""

import json
import shutil
from datetime import UTC, datetime

import pytest

from conductor_studio.app import create_app
from conductor_studio.credentials import CredentialStore
from conductor_studio.models import SessionManifest, SessionSettings
from conductor_studio.piano_roll import build_loop_figure, loop_thumbnail
from conductor_studio.services import StudioService
from conductor_studio.session_cards import cover_slot, session_card
from conductor_studio.storage import SessionStore


def _loop(pitch):
    note = {
        "pitch": pitch,
        "octave": 4,
        "velocity": 90,
        "time": {"start_beat": 1, "duration": 4},
    }
    return {
        f"Bar_{number}": {"num": number, "notes": [note] if number == 1 else []}
        for number in range(1, 5)
    }


def _save(store, day, *, prompt="same prompt", loops=("01", "02"), stars=()):
    manifest = SessionManifest.create(
        SessionSettings(prompt=prompt, provider="OpenRouter", model="maker/loop-1"),
        core_version="test",
        session_id=f"202610{day:02d}-120000_fixture1",
        now=datetime(2026, 10, day, 12, tzinfo=UTC),
    )
    for slot in manifest.slots:
        slot.favorite = slot.slot_id in stars
        if slot.slot_id in loops:
            slot.artifacts.loop = f"variants/{slot.slot_id}/loop.json"
    store.create(manifest)
    for index, slot_id in enumerate(loops):
        path = (
            store.session_dir(manifest.session_id) / "variants" / slot_id / "loop.json"
        )
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(_loop("CDEFGAB"[index])), encoding="utf-8")
    return manifest


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "studio")


@pytest.fixture
def callbacks(store):
    service = StudioService(store=store, credentials=CredentialStore(environment={}))
    app = create_app(service=service, credentials=service.credentials)
    return {getattr(fn.fn, "__name__", None): fn.fn for fn in app.fns.values()}


def test_card_shows_the_starred_loop_and_what_sets_the_session_apart(store):
    plain = session_card(store, _save(store, 1))
    starred = session_card(store, _save(store, 2, stars=("02", "03")))

    # Variants 1 and 2 hold different notes, so their thumbnails differ.
    assert loop_thumbnail(_loop("C")) in plain["html"]
    assert loop_thumbnail(_loop("D")) in starred["html"]
    assert (plain["starred"], starred["starred"]) == (False, True)
    assert "★ 2" in starred["html"]
    assert ">loop-1<" in plain["html"]
    assert "C Major · 2026-10-01" in plain["html"]


def test_card_escapes_prompt_and_survives_a_missing_loop(store):
    manifest = _save(store, 1, prompt='<img src=x onerror="1">')
    (store.session_dir(manifest.session_id) / "variants/01/loop.json").unlink()
    card = session_card(store, manifest)
    assert "<img" not in card["html"]
    assert "No preview" in card["html"]


def test_cover_prefers_a_star_then_the_first_saved_loop(store):
    assert cover_slot(_save(store, 1, loops=("03", "04"))).slot_id == "03"
    assert cover_slot(_save(store, 2, stars=("04",))).slot_id == "04"
    assert cover_slot(_save(store, 3, loops=())).slot_id == "01"


def test_thumbnail_matches_the_interactive_roll():
    loop = _loop("C")
    (color,) = build_loop_figure(loop).data[0].marker.color
    assert f'fill="{color}"' in loop_thumbnail(loop)
    assert 'fill="rgb(' not in loop_thumbnail({})  # no notes, only the grid


def test_peek_follows_the_card_then_keeps_the_chosen_variant(store, callbacks):
    show_peek = callbacks["show_peek"]
    first = _save(store, 1, stars=("02",))
    second = _save(store, 2)

    title, _, roll, _, variants, open_, delete, loaded = show_peek(
        first.session_id, None, None
    )
    ids = [f"{first.session_id}|{slot.slot_id}" for slot in first.slots]
    assert "same prompt" in title
    assert roll is not None
    assert variants["value"] == ids[1]
    assert [card["id"] for card in variants["cards"]] == ids
    assert open_["interactive"] is delete["interactive"] is True

    chosen = show_peek(first.session_id, ids[0], loaded)
    assert chosen[-1][:2] == (first.session_id, "01")
    # Sending the choice back could undo a newer click on another variant.
    assert "value" not in chosen[4]
    # Refreshing the same loop leaves its roll and player untouched.
    refreshed = show_peek(first.session_id, ids[0], chosen[-1])
    assert refreshed[2] == refreshed[3] == {"__type__": "update"}
    # Another session starts from its own cover, even when an overlapping event
    # already loaded it and this one still carries the previous variant.
    other = show_peek(second.session_id, ids[3], refreshed[-1])
    assert other[4]["value"] == f"{second.session_id}|01"
    late = show_peek(second.session_id, ids[3], other[-1])
    assert late[4]["value"] == f"{second.session_id}|01"


def test_peek_clears_for_no_selection_and_reports_a_deleted_session(store, callbacks):
    show_peek = callbacks["show_peek"]
    manifest = _save(store, 1)
    loaded = show_peek(manifest.session_id, None, None)[-1]
    shutil.rmtree(store.session_dir(manifest.session_id))
    for selected, message in ((manifest.session_id, "unavailable"), (None, "Select")):
        title, _, _, audio, variants, open_, delete, state = show_peek(
            selected, f"{manifest.session_id}|01", loaded
        )
        assert message in title
        assert (audio, state) == (None, None)
        assert (variants["value"], variants["cards"]) == (None, [])
        assert open_["interactive"] is delete["interactive"] is False


def test_open_session_shows_its_results_under_generate(store, callbacks):
    open_session = callbacks["open_history_event"]
    manifest = _save(store, 1)

    *_, tabs, results, notice = open_session(manifest.session_id)
    assert (tabs.selected, results["visible"], notice) == ("generate", True, "")

    shutil.rmtree(store.session_dir(manifest.session_id))
    *_, tabs, results, notice = open_session(manifest.session_id)
    assert tabs == results == {"__type__": "update"}  # stay on History
    assert "unavailable" in notice
