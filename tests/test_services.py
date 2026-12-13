import os
import threading
from pathlib import Path

import pytest

from conductor_studio import logs
from conductor_studio.core_adapter import (
    AdapterFailure,
    NormalizedBatchItem,
    NormalizedBatchProgress,
    NormalizedBatchResult,
)
from conductor_studio.logs import DebugFormatter
from conductor_studio.models import (
    AudioInfo,
    AudioState,
    ErrorCategory,
    FailureInfo,
    MidiState,
    SessionSettings,
    SlotState,
)
from conductor_studio.services import (
    DERIVED_WARNING,
    ActiveSessionError,
    StudioService,
)
from conductor_studio.storage import ContainmentError, SessionStore


def settings(**changes):
    return SessionSettings(
        prompt="steady pulse", provider="OpenAI", model="test-model", **changes
    )


def test_favorite_write_is_blocked_during_background_work(tmp_path):
    store = SessionStore(tmp_path / "studio")
    service = StudioService(store=store)
    service._active_session_id = "active-session"
    # The busy check must happen before touching storage, even for a stale ID.
    with pytest.raises(ActiveSessionError, match="favorites cannot change"):
        service.set_favorite("stale-session", "01", True)


class FakeAdapter:
    def __init__(self, root, credentials, *, outcome=None, gate=None):
        self.root = Path(root)
        self.outcome = outcome
        self.gate = gate
        self.batch_calls = 0
        self.audio_calls = []

    def generate_batch(self, manifest, callback):
        self.batch_calls += 1
        callback(
            NormalizedBatchProgress("batch", None, "started", "generation", "working")
        )
        callback(
            NormalizedBatchProgress(
                "batch", 1, "persisting", "midi", "provider wording"
            )
        )
        if self.outcome:
            return self.outcome
        items = []
        for i in range(manifest.settings.variation_count):
            midi = self.root / "core" / "generations" / f"gen-{i}" / "loop.mid"
            midi.parent.mkdir(parents=True, exist_ok=True)
            midi.write_bytes(b"MThd")
            items.append(
                NormalizedBatchItem(
                    i,
                    f"gen-{i}",
                    midi.relative_to(self.root).as_posix(),
                    {"notes": []},
                    (),
                )
            )
        return NormalizedBatchResult("batch", tuple(items), "1", 1.25, 2, 3, 5)

    def render_audio(self, manifest, slot_id):
        self.audio_calls.append(slot_id)
        if self.gate:
            self.gate.wait(3)
        slot = manifest.slot(slot_id)
        path = f"variants/{slot_id}/preview.mp3"
        output = self.root / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"ID3")
        slot.artifacts.audio = path
        slot.audio = AudioInfo(state=AudioState.READY)


def make_service(tmp_path, **kwargs):
    adapters = []

    def factory(root, credentials):
        adapter = FakeAdapter(root, credentials, **kwargs)
        adapters.append(adapter)
        return adapter

    return StudioService(
        store=SessionStore(tmp_path / "studio"),
        adapter_factory=factory,
        renderer=lambda loop, path: path,
    ), adapters


def test_one_call_queued_first_and_atomic_publication(tmp_path):
    store = SessionStore(tmp_path / "studio")
    observed = []
    adapters = []

    def factory(root, credentials):
        observed.append(store.load(Path(root).name).slots[0].state)
        adapter = FakeAdapter(root, credentials)
        adapters.append(adapter)
        return adapter

    service = StudioService(
        store=store, adapter_factory=factory, renderer=lambda loop, path: path
    )
    created = service.create_session(settings())
    result = service.wait(created.session_id)
    assert observed == [SlotState.QUEUED]
    assert adapters[0].batch_calls == 1
    assert result.batch.generation_ids == ["gen-0", "gen-1", "gen-2", "gen-3"]
    assert all(
        s.state is SlotState.SUCCEEDED and s.midi is MidiState.READY
        for s in result.slots
    )


@pytest.mark.parametrize("count", [2, 8])
def test_progress_and_publication_never_show_partial_slot_states(tmp_path, count):
    service, _ = make_service(tmp_path)
    events = []
    created = service.create_session(
        settings(variation_count=count), on_event=events.append
    )
    result = service.wait(created.session_id)
    assert result.batch.generation_ids == [f"gen-{i}" for i in range(count)]
    assert all(slot.audio.state is AudioState.READY for slot in result.slots)
    assert events
    assert all(len({s.state for s in e.manifest.slots}) == 1 for e in events)
    processing = [e for e in events if e.state is SlotState.PROCESSING_MIDI]
    assert processing
    assert all(
        event.progress.message == f"Processing MIDI 2 of {count}"
        for event in processing
    )


def test_unconsumed_runs_release_their_worker_and_events(tmp_path):
    # A UI stream may be abandoned without ever calling wait(); each run must
    # still retire its worker thread and queued manifest snapshots.
    service, _ = make_service(tmp_path)
    for _ in range(2):
        created = service.create_session(settings(), on_event=lambda e: None)
        for _ in range(3000):
            if not service.generation_active:
                break
            threading.Event().wait(0.001)
        assert not service.generation_active
    assert (service._executors, service._events, service._callbacks) == ({}, {}, {})
    workers = [t for t in threading.enumerate() if t.name.startswith("studio-run")]
    for worker in workers:
        worker.join(3)
    assert not any(worker.is_alive() for worker in workers)
    assert list(service.events(created.session_id, timeout=0.001)) == []


def test_batch_failure_is_atomic(tmp_path):
    failure = AdapterFailure(
        FailureInfo(
            category=ErrorCategory.PROVIDER, message="Provider request failed."
        ),
        "detail",
    )
    service, adapters = make_service(tmp_path, outcome=failure)
    created = service.create_session(settings())
    result = service.wait(created.session_id)
    assert adapters[0].batch_calls == 1
    assert not result.batch.generation_ids
    assert all(s.state is SlotState.FAILED for s in result.slots)
    assert result.batch.total_cost is None


def test_batch_failure_persists_reported_accounting(tmp_path):
    failure = AdapterFailure(
        FailureInfo(
            category=ErrorCategory.VALIDATION,
            message="The generation batch was invalid.",
        ),
        "detail",
        total_cost=0.12,
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
    )
    service, adapters = make_service(tmp_path, outcome=failure)
    result = service.wait(service.create_session(settings()).session_id)
    assert adapters[0].batch_calls == 1
    assert (result.batch.batch_id, result.batch.generation_ids) == (None, [])
    assert all(s.midi is not MidiState.READY for s in result.slots)
    assert (
        result.batch.total_cost,
        result.batch.input_tokens,
        result.batch.output_tokens,
        result.batch.total_tokens,
    ) == (0.12, 10, 20, 30)


def test_generation_save_fault_is_logged_and_fails_the_batch(
    tmp_path, monkeypatch, caplog
):
    service, adapters = make_service(tmp_path)
    save = service.store.save

    def publish_denied(manifest):
        if manifest.batch.generation_ids:
            raise OSError(28, "No space left", "C:/private/session.json")
        return save(manifest)

    monkeypatch.setattr(service.store, "save", publish_denied)
    with caplog.at_level("WARNING", logger="conductor_studio"):
        result = service.wait(service.create_session(settings()).session_id)

    assert result.batch.failure.category is ErrorCategory.STORAGE
    assert [adapter.batch_calls for adapter in adapters] == [1]
    assert len(caplog.records) == 1
    assert "No space left" in caplog.text
    assert "private" not in caplog.text


def test_active_lock_includes_all_concurrent_audio(tmp_path):
    gate = threading.Event()
    service, adapters = make_service(tmp_path, gate=gate)
    created = service.create_session(settings())
    while len(adapters[0].audio_calls) < 4:
        threading.Event().wait(0.001)
    with pytest.raises(ActiveSessionError):
        service.create_session(settings())
    gate.set()
    result = service.wait(created.session_id)
    assert sorted(adapters[0].audio_calls) == ["01", "02", "03", "04"]
    assert all(s.audio.state is AudioState.READY for s in result.slots)
    assert service.active_session_id is None


@pytest.mark.parametrize(
    ("state", "retryable"),
    [
        (AudioState.FAILED, True),
        # Saved before audio tools were repaired; the old flag must not block.
        (AudioState.UNAVAILABLE, False),
    ],
)
def test_audio_retry_does_not_call_provider(tmp_path, state, retryable):
    service, adapters = make_service(tmp_path)
    created = service.create_session(settings())
    result = service.wait(created.session_id)
    slot = result.slot("01")
    slot.artifacts.audio = None
    slot.audio = AudioInfo(
        state=state,
        failure=FailureInfo(category=ErrorCategory.AUDIO, message="failed"),
        retryable=retryable,
    )
    service.store.save(result)
    service.retry_audio(created.session_id, "01")
    retried = service.wait(created.session_id)
    assert adapters[-1].batch_calls == 0
    assert adapters[-1].audio_calls == ["01"]
    assert retried.slot("01").audio.state is AudioState.READY


def test_audio_rendering_is_persisted_and_interruption_can_be_retried(tmp_path):
    service, _ = make_service(tmp_path)
    created = service.create_session(settings())
    completed = service.wait(created.session_id)
    completed.slot("02").audio = AudioInfo(
        state=AudioState.FAILED,
        failure=FailureInfo(category=ErrorCategory.AUDIO, message="failed"),
        retryable=True,
    )
    service.store.save(completed)

    gate = threading.Event()
    rendering = threading.Event()
    adapters = []

    class PausedAdapter(FakeAdapter):
        def render_audio(self, manifest, slot_id):
            rendering.set()
            super().render_audio(manifest, slot_id)

    def factory(root, credentials):
        adapter = PausedAdapter(root, credentials, gate=gate)
        adapters.append(adapter)
        return adapter

    service.adapter_factory = factory
    try:
        service.retry_audio(created.session_id, "02")
        assert rendering.wait(3)
        assert (
            service.store.load(created.session_id).slot("02").audio.state
            is AudioState.RENDERING
        )
    finally:
        gate.set()
        service.wait(created.session_id)

    manifest = service.store.load(created.session_id)
    manifest.slot("02").audio = AudioInfo(state=AudioState.RENDERING)
    service.store.save(manifest)
    recovered = SessionStore(service.store.studio_root).recover_startup()
    assert len(recovered) == 1
    interrupted = service.store.load(created.session_id).slot("02")
    assert interrupted.midi is MidiState.READY
    assert interrupted.audio.state is AudioState.INTERRUPTED
    assert interrupted.audio.retryable

    service.retry_audio(created.session_id, "02")
    retried = service.wait(created.session_id)
    assert retried.slot("02").audio.state is AudioState.READY
    assert [adapter.batch_calls for adapter in adapters] == [0, 0]
    assert [adapter.audio_calls for adapter in adapters] == [["02"], ["02"]]


def test_session_cannot_be_deleted_while_audio_retry_renders(tmp_path):
    gate = threading.Event()
    service, _ = make_service(tmp_path)
    created = service.create_session(settings())
    completed = service.wait(created.session_id)
    completed.slot("03").audio = AudioInfo(
        state=AudioState.FAILED,
        failure=FailureInfo(category=ErrorCategory.AUDIO, message="failed"),
        retryable=True,
    )
    service.store.save(completed)
    service.adapter_factory = lambda root, credentials: FakeAdapter(
        root, credentials, gate=gate
    )
    try:
        service.retry_audio(created.session_id, "03")
        with pytest.raises(ActiveSessionError):
            service.delete_session(created.session_id)
    finally:
        gate.set()
        service.wait(created.session_id)
    assert service.store.load(created.session_id).slot("03").audio.state is (
        AudioState.READY
    )
    service.delete_session(created.session_id)
    assert not service.store.session_dir(created.session_id).exists()
    with pytest.raises(ContainmentError, match="outside managed root"):
        service.retry_audio(created.session_id, "03")
    assert not service.store.session_dir(created.session_id).exists()


def test_ready_audio_with_a_missing_file_re_renders_without_provider(tmp_path):
    service, adapters = make_service(tmp_path)
    created = service.create_session(settings())
    ready = service.wait(created.session_id).slot("01")
    preview = service.store.artifact_path(created.session_id, ready.artifacts.audio)
    preview.unlink()
    service.retry_audio(created.session_id, "01")
    service.wait(created.session_id)
    assert (adapters[-1].batch_calls, adapters[-1].audio_calls) == (0, ["01"])
    assert preview.is_file()


def test_retry_with_missing_preview_and_midi_reports_the_midi(tmp_path):
    service, adapters = make_service(tmp_path)
    created = service.create_session(settings())
    ready = service.wait(created.session_id).slot("01")
    for reference in (ready.artifacts.audio, ready.artifacts.midi):
        service.store.artifact_path(created.session_id, reference).unlink()
    with pytest.raises(ContainmentError):
        service.retry_audio(created.session_id, "01")
    assert len(adapters) == 1  # no render was started


def test_audio_retry_rejects_ready_audio_with_a_state_reason(tmp_path):
    service, adapters = make_service(tmp_path)
    created = service.create_session(settings())
    service.wait(created.session_id)
    with pytest.raises(ValueError, match="not in a retryable state"):
        service.retry_audio(created.session_id, "01")
    assert [sorted(adapter.audio_calls) for adapter in adapters] == [
        ["01", "02", "03", "04"]
    ]


@pytest.mark.parametrize(
    ("fault", "faulted"),
    [
        (lambda s: s.artifacts.loop is not None, "derived"),
        (lambda s: s.audio.state is AudioState.RENDERING, "audio"),
        (lambda s: s.audio.state is AudioState.READY, "saved-on-retry"),
    ],
    ids=["derived-save", "audio-start-save", "audio-result-save"],
)
def test_post_publication_save_fault_keeps_midi_and_audio_recoverable(
    tmp_path, monkeypatch, caplog, fault, faulted
):
    service, adapters = make_service(tmp_path)
    save = service.store.save
    tripped = []

    def flaky_save(manifest):
        if not tripped and fault(manifest.slot("01")):
            tripped.append(True)
            raise OSError("disk briefly unavailable")
        return save(manifest)

    monkeypatch.setattr(service.store, "save", flaky_save)
    with caplog.at_level("WARNING", logger="conductor_studio"):
        created = service.create_session(settings())
        result = service.wait(created.session_id)

    assert tripped
    assert len(caplog.records) == 1
    assert result.batch.failure is None
    assert all(s.midi is MidiState.READY for s in result.slots)
    assert all(s.audio.state is AudioState.READY for s in result.slots[1:])
    first = result.slot("01")
    if faulted == "derived":
        assert first.artifacts.loop is None
        assert first.warnings == [
            "Piano-roll rendering failed; MIDI is still available."
        ]
        assert first.audio.state is AudioState.READY
        return
    if faulted == "saved-on-retry":
        # A one-time fault after a successful render keeps the real result.
        assert first.audio.state is AudioState.READY
        assert first.artifacts.audio
        assert [adapter.batch_calls for adapter in adapters] == [1]
        return
    assert first.audio.state is AudioState.FAILED
    assert first.audio.retryable
    service.retry_audio(created.session_id, "01")
    retried = service.wait(created.session_id)
    assert retried.slot("01").audio.state is AudioState.READY
    assert [adapter.batch_calls for adapter in adapters] == [1, 0]


class NewPathAdapter(FakeAdapter):
    """Writes each render under a new name, as Core's audio commit does."""

    def render_audio(self, manifest, slot_id):
        super().render_audio(manifest, slot_id)
        path = f"variants/{slot_id}/preview-retry.mp3"
        (self.root / path).write_bytes(b"ID3")
        manifest.slot(slot_id).artifacts.audio = path


def test_audio_retry_final_save_fault_keeps_the_rendered_reference(
    tmp_path, monkeypatch, caplog
):
    service, _ = make_service(tmp_path)
    created = service.create_session(settings())
    completed = service.wait(created.session_id)
    previous = completed.slot("03").artifacts.audio
    retry_adapters = []

    def factory(root, credentials):
        retry_adapters.append(NewPathAdapter(root, credentials))
        return retry_adapters[-1]

    service.adapter_factory = factory
    completed.slot("03").audio = AudioInfo(
        state=AudioState.FAILED,
        failure=FailureInfo(category=ErrorCategory.AUDIO, message="failed"),
        retryable=True,
    )
    service.store.save(completed)
    save = service.store.save
    tripped = []

    def ready_save_denied(manifest):
        if manifest.slot("03").audio.state is AudioState.READY:
            tripped.append(True)
            raise PermissionError(13, "Permission denied", "C:/private/manifest.json")
        return save(manifest)

    monkeypatch.setattr(service.store, "save", ready_save_denied)
    with caplog.at_level("WARNING", logger="conductor_studio"):
        service.retry_audio(created.session_id, "03")
        result = service.wait(created.session_id)

    # The result save and its one retry both fail, then the fallback lands.
    assert len(tripped) == 2
    assert len(caplog.records) == 1
    assert "private" not in caplog.text
    slot = result.slot("03")
    assert slot.audio.state is AudioState.FAILED
    assert slot.audio.retryable
    # Core removes the replaced file, so the fallback must keep the new one.
    assert slot.artifacts.audio == "variants/03/preview-retry.mp3" != previous
    assert [adapter.batch_calls for adapter in retry_adapters] == [0]
    service.delete_session(created.session_id)


def test_unexpected_worker_error_is_logged_and_releases_the_session(tmp_path, caplog):
    service, _ = make_service(tmp_path)

    def work():
        raise RuntimeError("worker broke reading C:/private/loop.json")

    # A DEBUG level alone (no --debug) must not attach a raw traceback.
    with caplog.at_level("DEBUG", logger="conductor_studio"):
        with service._state_lock:
            service._start("session", work)
            executor = service._executors["session"]
        executor.shutdown(wait=True)

    assert [record.levelname for record in caplog.records] == ["ERROR"]
    assert "worker broke" in caplog.text
    assert "private" not in caplog.text
    assert service._active_session_id is None
    assert not caplog.records[0].exc_info  # tracebacks need --debug


def test_debug_worker_error_logs_package_relative_redacted_traceback(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(logs, "_tracebacks", True)
    service, _ = make_service(tmp_path)

    def work():
        try:
            raise FileNotFoundError(2, "No such file", "C:/private/loop.json")
        except OSError as error:
            raise RuntimeError("worker broke") from error

    with caplog.at_level("DEBUG", logger="conductor_studio"):
        with service._state_lock:
            service._start("session", work)
            executor = service._executors["session"]
        executor.shutdown(wait=True)

    [record] = caplog.records
    trace = DebugFormatter().formatException(record.exc_info)
    lines = trace.splitlines()
    assert "  conductor_studio/services.py:" in trace
    assert lines[0].endswith(" in run")
    assert "Caused by:" in lines
    assert "FileNotFoundError: [Errno 2] No such file: [path]" in lines
    assert "private" not in trace
    assert str(Path(__file__).parent) not in trace
    assert ":\\" not in trace
    assert ":/" not in trace


def test_derived_files_are_not_written_through_a_linked_variants_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()

    def factory(root, credentials):
        link = Path(root) / "variants"
        if os.name == "nt":
            import _winapi

            # Junctions need no elevation and are not reported by is_symlink().
            _winapi.CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(outside, target_is_directory=True)
        return FakeAdapter(root, credentials)

    def renderer(loop, path):
        path.write_bytes(b"PNG")
        return path

    service = StudioService(
        store=SessionStore(tmp_path / "studio"),
        adapter_factory=factory,
        renderer=renderer,
    )
    result = service.wait(service.create_session(settings()).session_id)

    assert not list(outside.rglob("loop.json"))
    assert not list(outside.rglob("piano-roll.png"))
    for slot in result.slots:
        assert slot.midi is MidiState.READY
        assert slot.artifacts.loop is None
        assert slot.artifacts.piano_roll is None
        assert DERIVED_WARNING in slot.warnings
