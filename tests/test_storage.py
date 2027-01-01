import json
import os
import threading
from datetime import UTC, datetime

import pytest

from conductor_studio.models import (
    AudioState,
    MidiState,
    SessionManifest,
    SessionSettings,
    SlotState,
)
from conductor_studio.storage import (
    ContainmentError,
    ManifestError,
    SessionBusyError,
    SessionStore,
    StorageError,
    UnsupportedSchemaError,
)


def make_manifest(session_id="20260829-120000_abcd1234") -> SessionManifest:
    return SessionManifest.create(
        SessionSettings(prompt="fixture", provider="openai", model="test"),
        core_version="0.5.3",
        session_id=session_id,
        now=datetime(2026, 8, 29, 12, tzinfo=UTC),
    )


def complete(manifest: SessionManifest) -> None:
    manifest.batch.batch_id = "batch-1"
    manifest.batch.generation_ids = [f"generation-{i}" for i in range(4)]
    for i, slot in enumerate(manifest.slots):
        slot.artifacts.midi = f"core/generations/generation-{i}/loop.mid"
        slot.midi = MidiState.READY
        slot.state = SlotState.SUCCEEDED
    manifest.refresh_status()


def test_save_load_and_previous_manifest(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    manifest.status = "running"
    saved = store.save(manifest)
    previous = json.loads(
        (store.session_dir(manifest.session_id) / "session.previous.json").read_text()
    )
    assert previous["status"] == "queued"
    assert saved.session_id == manifest.session_id


def test_save_waits_for_a_history_read(tmp_path, monkeypatch) -> None:
    # Windows refuses to replace a file while another thread has it open.
    store = SessionStore(tmp_path)
    manifest = store.create(make_manifest())
    read_manifest = store._read_manifest
    reading, saved = threading.Event(), threading.Event()

    def slow_read(path, expected_id):
        if threading.current_thread() is reader:
            with path.open("rb"):
                reading.set()
                saved.wait(0.3)
        return read_manifest(path, expected_id)

    monkeypatch.setattr(store, "_read_manifest", slow_read)
    reader = threading.Thread(target=store.history)
    reader.start()
    try:
        assert reading.wait(5)
        manifest.slot("01").favorite = True
        store.save(manifest)
    finally:
        saved.set()
        reader.join()
    assert store.load(manifest.session_id).slot("01").favorite


def test_corrupt_current_recovers_previous(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    manifest.status = "running"
    store.save(manifest)
    (store.session_dir(manifest.session_id) / "session.json").write_text("{not json")
    assert store.load(manifest.session_id).status.value == "queued"


@pytest.mark.parametrize("damaged", ["[]", "null", "{}", '{"schema_version": "1"}'])
def test_malformed_manifest_shape_recovers_previous(tmp_path, damaged) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    manifest.status = "running"
    store.save(manifest)
    (store.session_dir(manifest.session_id) / "session.json").write_text(damaged)
    assert store.load(manifest.session_id).status.value == "queued"
    assert [item.session_id for item in store.history()] == [manifest.session_id]
    recovered = store.recover_startup()
    assert [item.status.value for item in recovered] == ["interrupted"]


def test_future_schema_is_not_recovered_or_rewritten(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    store.save(manifest)
    current = store.session_dir(manifest.session_id) / "session.json"
    current.write_text('{"schema_version": 2}')
    with pytest.raises(UnsupportedSchemaError):
        store.load(manifest.session_id)
    assert store.recover_startup() == []
    assert current.read_text() == '{"schema_version": 2}'


def test_recovery_interrupts_batch_and_automatic_audio_atomically(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    for slot in manifest.slots:
        slot.state = SlotState.GENERATING
    manifest.status = "running"
    manifest.slots[1].audio.state = AudioState.RENDERING
    store.create(manifest)
    assert len(store.recover_startup()) == 1
    loaded = store.load(manifest.session_id)
    assert all(slot.state is SlotState.INTERRUPTED for slot in loaded.slots)
    assert loaded.slots[1].audio.state is AudioState.INTERRUPTED
    assert loaded.batch.failure.category.value == "interrupted"
    assert "Start a new session" in loaded.batch.failure.message


@pytest.mark.parametrize(
    "batch_directory", ["core/variations", "core/generations/variations"]
)
def test_history_favorites_and_delete_removes_complete_session_tree(
    tmp_path, batch_directory
) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    complete(manifest)
    store.create(manifest)
    session = store.session_dir(manifest.session_id, must_exist=True)
    expected = [
        "core/generations/generation-0/loop.mid",
        f"{batch_directory}/batch-1/variation.json",
        "variants/01/piano-roll.png",
    ]
    for relative in expected:
        path = session / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"artifact")
    store.set_favorite(manifest.session_id, "02", True)
    assert [(item.session_id, slot) for item, slot in store.favorites()] == [
        (manifest.session_id, "02")
    ]
    store.delete_session(manifest.session_id)
    assert not session.exists()
    assert store.history() == []
    assert not (store.studio_root / "trash").exists()


@pytest.mark.parametrize("session_id", ["../outside", "", "C:/outside"])
def test_delete_rejects_unsafe_session_ids(tmp_path, session_id):
    store = SessionStore(tmp_path)
    with pytest.raises(ContainmentError, match="invalid session ID"):
        store.delete_session(session_id)


def test_delete_failure_has_safe_message_and_keeps_session(tmp_path, monkeypatch):
    store = SessionStore(tmp_path)
    manifest = make_manifest()
    complete(manifest)
    store.create(manifest)
    session = store.session_dir(manifest.session_id)
    audio = session / "variants" / "01" / "preview.mp3"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"locked audio")
    original_unlink = os.unlink

    def fail(path, *args, **kwargs):
        if str(path).endswith("preview.mp3"):
            raise PermissionError("sensitive local path")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr("os.unlink", fail)
    with pytest.raises(StorageError, match=r"^could not delete session$"):
        store.delete_session(manifest.session_id)
    assert store.load(manifest.session_id).terminal
    assert [item.session_id for item in store.history()] == [manifest.session_id]
    assert audio.is_file()
    monkeypatch.undo()
    store.delete_session(manifest.session_id)
    assert not session.exists()


def test_recovery_interrupts_audio_without_invalidating_completed_midi(
    tmp_path,
) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    complete(manifest)
    manifest.slots[0].audio.state = AudioState.RENDERING
    store.create(manifest)
    store.recover_startup()
    loaded = store.load(manifest.session_id)
    assert all(slot.state is SlotState.SUCCEEDED for slot in loaded.slots)
    assert loaded.slots[0].audio.state is AudioState.INTERRUPTED
    assert loaded.slots[0].audio.retryable is True
    assert loaded.slots[0].audio.failure.category.value == "interrupted"
    assert loaded.batch.failure is None
    assert store.recover_startup() == []


def test_foreign_session_entries_do_not_block_history_or_recovery(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()  # queued, so startup recovery interrupts it
    store.create(manifest)
    (store.sessions_root / "notes").mkdir()
    (store.sessions_root / "20260829-120001_nomanifest").mkdir()
    if os.name == "nt":
        import _winapi

        # Junctions need no elevation and are not reported by is_symlink().
        outside = tmp_path / "outside"
        outside.mkdir()
        _winapi.CreateJunction(
            str(outside), str(store.sessions_root / "20260829-120002_junction")
        )
    assert [item.session_id for item in store.history()] == [manifest.session_id]
    assert [item.session_id for item in store.recover_startup()] == [
        manifest.session_id
    ]


def test_core_generation_media_must_be_regular_and_contained(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    session = store.session_dir(manifest.session_id, must_exist=True)
    midi = session / "core/generations/generation-0/loop.mid"
    midi.parent.mkdir(parents=True)
    midi.write_bytes(b"MIDI")
    audio = midi.with_name("loop-20261121_052351_451614.mp3")
    audio.write_bytes(b"ID3")
    for path in (midi, audio):
        relative = path.relative_to(session).as_posix()
        assert store.artifact_path(manifest.session_id, relative) == path
    for relative in (
        "../session.json",
        "core/variations/batch/loop.mid",
        "core/generations/generation-0/metadata.json",
        str(midi),
    ):
        with pytest.raises(ContainmentError):
            store.artifact_path(manifest.session_id, relative)
    directory = session / "core/generations/generation-0/not-a-file.mid"
    directory.mkdir()
    with pytest.raises(ContainmentError):
        store.artifact_path(
            manifest.session_id, "core/generations/generation-0/not-a-file.mid"
        )


def test_core_generation_midi_rejects_symlink_escape(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    session = store.session_dir(manifest.session_id, must_exist=True)
    outside = tmp_path / "outside.mid"
    outside.write_bytes(b"MIDI")
    link = session / "core/generations/generation-0/loop.mid"
    link.parent.mkdir(parents=True)
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ContainmentError):
        store.artifact_path(
            manifest.session_id, "core/generations/generation-0/loop.mid"
        )


def test_cannot_delete_active_session_or_load_invalid_pair(tmp_path) -> None:
    store = SessionStore(tmp_path / "studio")
    manifest = make_manifest()
    store.create(manifest)
    with pytest.raises(StorageError):
        store.delete_session(manifest.session_id)
    session = store.session_dir(manifest.session_id)
    complete(manifest)
    manifest.slots[2].audio.state = AudioState.RENDERING
    store.save(manifest)
    with pytest.raises(SessionBusyError, match="rendering audio"):
        store.delete_session(manifest.session_id)
    assert store.load(manifest.session_id).terminal
    (session / "session.json").write_text("bad")
    (session / "session.previous.json").write_text("bad")
    with pytest.raises(ManifestError):
        store.load(manifest.session_id)
