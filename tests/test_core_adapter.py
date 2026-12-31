import logging
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace

import pytest
from conductor_core import (
    ProgressEvent,
    ProviderContextLengthError,
    ProviderCredentials,
    ProviderRequestError,
    ProviderResponseError,
    VariationUsage,
    routing,
)
from conductor_core.models import Bar, Loop, Note, TimeInformation

from conductor_studio.core_adapter import (
    AdapterFailure,
    CoreAdapter,
    NormalizedBatchResult,
    ollama_model_list,
)
from conductor_studio.models import (
    AudioState,
    ErrorCategory,
    SessionManifest,
    SessionSettings,
)
from conductor_studio.services import StudioService
from conductor_studio.storage import SessionStore
from conductor_studio.variation import create_manifest


def _manifest(count=4):
    settings = SessionSettings(
        prompt="pulse",
        variation_count=count,
        key="D",
        scale="Minor",
        provider="OpenAI",
        model="gpt-4.1",
        requested_temperature=0.3,
        effective_temperature=0.3,
    )
    return create_manifest(settings, core_version="0.5.3")


def _result(root, indexes=(0, 1, 2, 3), received=4, status="complete"):
    items = []
    for index in indexes:
        midi = root / f"gen_{index}" / "loop.mid"
        midi.parent.mkdir(parents=True, exist_ok=True)
        midi.write_bytes(b"MThd")
        generation = SimpleNamespace(id=f"gen-{index}", midi_path=str(midi))
        items.append(
            SimpleNamespace(
                index=index,
                loop={"bars": 4},
                warnings=(f"warning {index}",),
                generation=generation,
            )
        )
    usage = SimpleNamespace(input_tokens=10, output_tokens=20, total_tokens=30)
    metadata = SimpleNamespace(
        batch_id="batch-1",
        requested_count=4,
        received_count=received,
        cost=0.12,
        usage=usage,
    )
    return SimpleNamespace(
        status=status,
        metadata=metadata,
        items=tuple(items),
        failures=(),
        diagnostics=(),
    )


@pytest.mark.parametrize("count", [2, 4, 8])
def test_batch_request_engine_config_progress_and_accounting(tmp_path, count):
    configs, progress = [], []

    class Engine:
        def __init__(self, config):
            configs.append(config)

        def generate_variations(self, request, progress_callback):
            assert (request.count, request.render_audio, request.temperature) == (
                count,
                False,
                0.3,
            )
            progress_callback(
                ProgressEvent("variations", "Started", batch_id="batch-1")
            )
            progress_callback(
                ProgressEvent(
                    "midi",
                    "One",
                    batch_id="batch-1",
                    variation_index=count - 1,
                    status="complete",
                )
            )
            result = _result(
                Path(configs[0].artifact_root), indexes=range(count), received=count
            )
            result.metadata.requested_count = count
            return result

    adapter = CoreAdapter(
        tmp_path,
        ProviderCredentials(openai_api_key="memory-only"),
        engine_factory=Engine,
    )
    outcome = adapter.generate_batch(_manifest(count), progress.append)
    assert isinstance(outcome, NormalizedBatchResult)
    assert Path(configs[0].artifact_root) == tmp_path / "core" / "generations"
    assert configs[0].max_generations is None
    assert configs[0].provider_credentials.openai_api_key == "memory-only"
    assert [(p.batch_id, p.index, p.status) for p in progress] == [
        ("batch-1", None, None),
        ("batch-1", count - 1, "complete"),
    ]
    assert outcome.generation_ids == tuple(f"gen-{i}" for i in range(count))
    assert outcome.items[0].midi_path == "core/generations/gen_0/loop.mid"
    assert outcome.items[0].warnings == ("warning 0",)
    assert outcome.total_cost == 0.12
    assert (outcome.input_tokens, outcome.output_tokens, outcome.total_tokens) == (
        10,
        20,
        30,
    )


@pytest.mark.parametrize(
    "event",
    [
        {"batch_id": " "},
        {"variation_index": True, "status": "persisting"},
        {"variation_index": 4, "status": "persisting"},
        {"variation_index": 0},
        {"status": "unknown"},
    ],
)
def test_invalid_batch_progress_is_rejected(event):
    with pytest.raises(ValueError, match="progress"):
        CoreAdapter.normalize_progress(SimpleNamespace(**event), count=4)


def test_wrong_count_indexes_missing_and_unsafe_paths_are_rejected(tmp_path):
    adapter, root = CoreAdapter(tmp_path), tmp_path / "core" / "generations"
    for result in (
        _result(root, indexes=(), received=0, status="failed"),
        _result(root, indexes=(0, 1, 1, 3)),
        _result(root, indexes=(1, 0, 2, 3)),
    ):
        with pytest.raises(ValueError, match=r"no saved variations|indexes"):
            adapter.normalize_result(result, 4)
    with pytest.raises(ValueError, match="wrong variation count"):
        adapter.normalize_result(_result(root), 2)
    missing = _result(root)
    Path(missing.items[0].generation.midi_path).unlink()
    with pytest.raises(ValueError, match="missing"):
        adapter.normalize_result(missing, 4)
    escaped = _result(root)
    outside = tmp_path.parent / "outside.mid"
    outside.write_bytes(b"MThd")
    escaped.items[0].generation.midi_path = str(outside)
    with pytest.raises(ValueError, match="unsafe"):
        adapter.normalize_result(escaped, 4)


@pytest.mark.parametrize("problem", ["wrong_count", "missing_midi"])
def test_rejected_batch_keeps_core_accounting(tmp_path, problem):
    calls = []

    class Engine:
        def __init__(self, config):
            self.root = Path(config.artifact_root)

        def generate_variations(self, request, progress_callback):
            calls.append(request)
            if problem == "wrong_count":
                return _result(self.root, indexes=(), received=0, status="failed")
            result = _result(self.root)
            Path(result.items[0].generation.midi_path).unlink()
            return result

    outcome = CoreAdapter(tmp_path, engine_factory=Engine).generate_batch(_manifest())
    assert isinstance(outcome, AdapterFailure)
    assert len(calls) == 1
    assert (
        outcome.total_cost,
        outcome.input_tokens,
        outcome.output_tokens,
        outcome.total_tokens,
    ) == (0.12, 10, 20, 30)


def test_symlinked_midi_is_rejected(tmp_path):
    root = tmp_path / "core" / "generations"
    result = _result(root)
    original = Path(result.items[0].generation.midi_path)
    target = original.with_name("target.mid")
    original.replace(target)
    try:
        original.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ValueError, match="unsafe"):
        CoreAdapter(tmp_path).normalize_result(result, 4)


_MESSAGES = [
    {"role": "system", "content": "system prompt"},
    {"role": "user", "content": "user prompt"},
    {"role": "assistant", "content": "reasoning"},
    {"role": "assistant", "content": "output"},
]


def _fake_provider(monkeypatch, *, cost=None, usage=None, returned=4):
    """Replace only the provider call, so the real Core engine and store run."""
    note = Note(
        pitch="C",
        octave=4,
        velocity=90,
        time=TimeInformation(start_beat=1, duration=4),
    )
    loop = Loop(
        Bar_1=Bar(num=1, notes=[note]),
        Bar_2=Bar(num=2, notes=[]),
        Bar_3=Bar(num=3, notes=[]),
        Bar_4=Bar(num=4, notes=[]),
    )
    monkeypatch.setattr(
        routing,
        "generate_variations",
        lambda **_: routing.VariationProviderResult(
            variations=(loop,) * returned,
            provider="OpenAI",
            messages=_MESSAGES,
            usage=usage,
            cost=cost,
        ),
    )


def test_core_records_keep_provider_messages_without_absolute_paths(
    tmp_path, monkeypatch
):
    _fake_provider(monkeypatch)
    adapter = CoreAdapter(tmp_path)
    outcome = adapter.generate_batch(_manifest())

    assert isinstance(outcome, NormalizedBatchResult), adapter.last_diagnostic
    assert (outcome.input_tokens, outcome.output_tokens, outcome.total_tokens) == (
        None,
        None,
        None,
    )
    records = list(tmp_path.rglob("*.json"))
    assert len(records) == 5
    for record in records:
        assert tmp_path.name not in record.read_text(encoding="utf-8")
    history = adapter._engine.store.list_variation_history()
    assert history.diagnostics == ()
    assert len(history.records[0].generations) == 4
    assert list(history.records[0].manifest.messages) == _MESSAGES


def test_context_length_error_explains_how_to_recover(tmp_path):
    class Engine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback):
            raise ProviderContextLengthError(
                "Ollama", "qwen", prompt_tokens=900, output_tokens=3100
            )

    outcome = CoreAdapter(tmp_path, engine_factory=Engine).generate_batch(_manifest())
    assert isinstance(outcome, AdapterFailure)
    assert outcome.failure.category is ErrorCategory.PROVIDER
    assert "ran out of context" in outcome.failure.message
    assert "Ollama context window" in outcome.failure.message


@pytest.mark.parametrize(
    ("error", "category", "message"),
    [
        (
            ProviderResponseError(
                "Anthropic", "model m did not call the build_MIDI_variations tool."
            ),
            ErrorCategory.VALIDATION,
            "did not call the MIDI tool",
        ),
        (
            ProviderResponseError(
                "OpenAI", "model output is not a valid VariationCollection: ..."
            ),
            ErrorCategory.VALIDATION,
            "did not contain the requested number of valid variations",
        ),
        (
            ProviderResponseError(
                "OpenRouter",
                "did not include parsed VariationCollection content: the model "
                "reached its output token limit before answering. Lower the "
                "effort or turn thinking off",
            ),
            ErrorCategory.VALIDATION,
            "Lower or turn off thinking",
        ),
        (
            TimeoutError("api_key=sk-super-secret provider payload"),
            ErrorCategory.PROVIDER,
            "Provider request failed",
        ),
        (
            TypeError("unexpected keyword argument 'betas'"),
            ErrorCategory.CORE,
            "Studio or Conductor Core hit an internal error",
        ),
        (
            ProviderRequestError("Anthropic", "overloaded", operation="request"),
            ErrorCategory.PROVIDER,
            "could not complete the request",
        ),
        (
            ValueError("Unsupported OpenAI reasoning effort: max"),
            ErrorCategory.VALIDATION,
            "Conductor Core rejected",
        ),
    ],
)
def test_batch_failures_are_specific_and_logged(
    tmp_path, caplog, error, category, message
):
    class Engine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback):
            raise error

    with caplog.at_level(logging.WARNING, logger="conductor_studio"):
        outcome = CoreAdapter(tmp_path, engine_factory=Engine).generate_batch(
            _manifest()
        )
    assert isinstance(outcome, AdapterFailure)
    assert outcome.failure.category is category
    assert message in outcome.failure.message
    assert "sk-super-secret" not in outcome.failure.message
    assert "sk-super-secret" not in outcome.diagnostic
    assert [r.getMessage() for r in caplog.records] == [
        f"Generation batch failed ({category.value}): {outcome.diagnostic}"
    ]


_LOCAL_PATHS = (
    r"C:\Users\pat\studio\gen.mid",
    "/home/pat/gen.mid",
    "/home/pat/My Music/gen.mid",
    r"C:\Users\Pat Lacey\studio\gen.mid",
    r"C:\Users\Lacey, Pat\studio\gen.mid",
    "/home/pat/a;b/gen.mid",
    "//nas/music/gen.mid",
    "//home/pat/gen.mid",
    "/@scope/pat/gen.mid",
    r"\\nas\music\studio\gen.mid",
)


@pytest.mark.parametrize(
    ("error", "diagnostic"),
    [
        *(
            (
                PermissionError(13, "Permission denied", path),
                "PermissionError: [Errno 13] Permission denied: [path]",
            )
            for path in _LOCAL_PATHS
        ),
        # Core's playback error carries the path unquoted.
        *(
            (
                FileNotFoundError(f"MIDI file not found: {path}"),
                "FileNotFoundError: MIDI file not found: [path]",
            )
            for path in _LOCAL_PATHS
        ),
        (
            CalledProcessError(
                1,
                [
                    "fluidsynth",
                    r"C:\Program Files\GM.sf2",
                    "/home/pat/My Music/gen.mid",
                ],
            ),
            "CalledProcessError: Command '['fluidsynth', '[path]', '[path]']' "
            "returned non-zero exit status 1.",
        ),
        # Division operators in Python's own messages are not POSIX paths.
        *(
            (
                TypeError(
                    f"unsupported operand type(s) for {op}: 'int' and 'NoneType'"
                ),
                f"TypeError: unsupported operand type(s) for {op}: 'int' and 'NoneType'",
            )
            for op in ("/", "//", "/=", "//=")
        ),
        (
            TypeError("unsupported operand type(s) for /: 'int' in /home/pat/gen.mid"),
            "TypeError: unsupported operand type(s) for /: 'int' in [path]",
        ),
        (
            TypeError(
                "unsupported operand type(s) for //: 'int' in //home/pat/gen.mid"
            ),
            "TypeError: unsupported operand type(s) for //: 'int' in [path]",
        ),
        # A docs link in a provider message is not a local path.
        (
            RuntimeError(
                "Error code: 401 - {'message': 'Incorrect API key provided: "
                "sk-inval***-123. You can find your API key at "
                "https://platform.openai.com/account/api-keys.'}"
            ),
            "RuntimeError: Error code: 401 - {'message': 'Incorrect API key "
            "provided: [redacted]. You can find your API key at "
            "https://platform.openai.com/account/api-keys.'}",
        ),
        (
            RuntimeError("bad file 'see https://example.com/a for /home/pat/gen.mid'"),
            "RuntimeError: bad file '[path]'",
        ),
        (
            RuntimeError("bad url 'https://x.com/a?f=/home/pat/gen.mid'"),
            "RuntimeError: bad url 'https://x.com/a?f=[path]",
        ),
        # A readable URL still hides credentials it carries.
        (
            RuntimeError(
                "failed for 'http://pat:hunter2@ollama.lan:11434/api/chat' and "
                "'https://x.com/v1?key=AIzaSyA1b2c3&alt=json'"
            ),
            "RuntimeError: failed for 'http://[redacted]@ollama.lan:11434/api/chat' "
            "and 'https://x.com/v1?key=[redacted]&alt=json'",
        ),
    ],
)
def test_logged_diagnostic_omits_local_paths(tmp_path, caplog, error, diagnostic):
    class Engine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback):
            raise error

    with caplog.at_level(logging.WARNING, logger="conductor_studio"):
        outcome = CoreAdapter(tmp_path, engine_factory=Engine).generate_batch(
            _manifest()
        )
    assert outcome.diagnostic == diagnostic
    assert "gen.mid" not in caplog.text


def test_wrong_count_failure_logs_core_diagnostic_without_secrets(tmp_path, caplog):
    class Engine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback):
            result = _result(Path(tmp_path), indexes=(), received=0, status="failed")
            result.diagnostics = (
                SimpleNamespace(
                    code="wrong_count",
                    message="Provider returned 0 variations; expected 4. api_key=sk-x1",
                ),
            )
            return result

    with caplog.at_level(logging.WARNING, logger="conductor_studio"):
        outcome = CoreAdapter(tmp_path, engine_factory=Engine).generate_batch(
            _manifest()
        )
    assert (
        "did not contain the requested number of valid variations"
        in outcome.failure.message
    )
    assert "Provider returned 0 variations" in caplog.text
    assert "sk-x1" not in caplog.text


def test_request_sends_context_window_and_thinking_temperature(tmp_path):
    adapter = CoreAdapter(tmp_path)
    ollama = create_manifest(
        SessionSettings(
            prompt="pulse",
            provider="Ollama",
            model="qwen",
            requested_temperature=0.4,
            effective_temperature=0.4,
            extended_thinking=True,
            ollama_num_ctx=8192,
        ),
        core_version="0.6.0",
    )
    fixed = create_manifest(
        SessionSettings(
            prompt="pulse",
            provider="Anthropic",
            model="claude-sonnet-4-6",
            requested_temperature=0.4,
            effective_temperature=1.0,
            extended_thinking=True,
            effort="high",
        ),
        core_version="0.6.0",
    )

    ollama_request = adapter.build_request(ollama)
    fixed_request = adapter.build_request(fixed)
    assert (ollama_request.ollama_num_ctx, ollama_request.temperature) == (8192, 0.4)
    assert (ollama_request.provider, fixed_request.provider) == ("Ollama", "Anthropic")
    assert ollama_request.use_thinking is True
    assert fixed_request.ollama_num_ctx is None
    assert (fixed_request.effort, fixed_request.temperature) == ("high", 1.0)


def _renderable_session(tmp_path, monkeypatch):
    _fake_provider(monkeypatch)
    adapter = CoreAdapter(tmp_path, default_soundfont_path="x.sf2")
    outcome = adapter.generate_batch(_manifest())
    assert isinstance(outcome, NormalizedBatchResult), adapter.last_diagnostic

    class Playback:
        @staticmethod
        def resolve_soundfont(value):
            return value

        @staticmethod
        def midi_to_mp3(midi_path, output_path, soundfont_name):
            Path(output_path).write_bytes(b"ID3")
            return output_path

    monkeypatch.setattr(
        "conductor_core.playback.resolve_soundfont", Playback.resolve_soundfont
    )
    monkeypatch.setattr("conductor_core.playback.midi_to_mp3", Playback.midi_to_mp3)
    monkeypatch.setattr(
        "conductor_core.playback.is_playback_available", lambda _: (True, "")
    )
    data = _manifest().model_dump(mode="python")
    data["batch"].update(
        batch_id=outcome.batch_id, generation_ids=list(outcome.generation_ids)
    )
    for slot_data, item in zip(data["slots"], outcome.items, strict=True):
        slot_data.update(state="succeeded", midi="ready")
        slot_data["artifacts"]["midi"] = item.midi_path
    data["status"] = "completed"
    return adapter, outcome, SessionManifest.model_validate(data)


# A re-render must also work when the user already deleted the previous MP3.
@pytest.mark.parametrize("delete_first", [False, True])
def test_audio_render_commits_through_core_with_a_new_name_each_time(
    tmp_path, monkeypatch, delete_first
):
    adapter, outcome, manifest = _renderable_session(tmp_path, monkeypatch)
    slot = manifest.slot("04")

    first = adapter.render_audio(manifest, "04")
    if delete_first:
        (tmp_path / first).unlink()
    second = adapter.render_audio(manifest, "04")

    generation = (tmp_path / outcome.items[3].midi_path).parent
    assert first is not None, adapter.last_diagnostic
    assert second is not None, adapter.last_diagnostic
    assert first != second
    assert (tmp_path / second).parent == generation
    assert not (tmp_path / first).exists()
    assert [path.name for path in generation.glob("*.mp3")] == [Path(second).name]
    assert slot.artifacts.audio == second
    assert slot.audio.state is AudioState.READY
    record = adapter._engine.store.get_generation(outcome.generation_ids[3])
    assert Path(record.audio_path).name == Path(second).name
    assert record.soundfont == "x.sf2"


def test_failed_check_after_audio_commit_drops_the_removed_reference(
    tmp_path, monkeypatch
):
    adapter, _, manifest = _renderable_session(tmp_path, monkeypatch)
    slot = manifest.slot("04")
    first = adapter.render_audio(manifest, "04")
    assert first is not None, adapter.last_diagnostic

    def reject(path, kind):
        raise ValueError("unexpected audio path")

    monkeypatch.setattr(adapter, "_core_reference", reject)

    assert adapter.render_audio(manifest, "04") is None
    assert not (tmp_path / first).exists()
    assert slot.artifacts.audio is None
    assert slot.audio.state is AudioState.FAILED
    assert slot.audio.retryable is True


def test_audio_readiness_prevents_render(tmp_path, monkeypatch):
    adapter, _, manifest = _renderable_session(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "conductor_core.playback.is_playback_available",
        lambda soundfont: (False, "FluidSynth missing"),
    )
    monkeypatch.setattr(
        adapter._engine, "render_audio", lambda *_: pytest.fail("must not render")
    )
    slot = manifest.slot("01")
    assert adapter.render_audio(manifest, "01") is None
    assert slot.audio.state is AudioState.UNAVAILABLE
    assert "FluidSynth" in slot.audio.failure.message


def test_ollama_model_list_passes_timeout(monkeypatch):
    from conductor_core.providers import ollama

    def listing(**kwargs):
        assert kwargs == {"host_address": "http://ollama", "request_timeout": 1.25}
        return ["a", "b"]

    monkeypatch.setattr(ollama, "get_model_list", listing)
    assert ollama_model_list(host_address="http://ollama", request_timeout=1.25) == [
        "a",
        "b",
    ]


@pytest.mark.parametrize("result", ["success", "missing", "failed"])
def test_ollama_inspection_normalizes_core_records(monkeypatch, result):
    from conductor_core.errors import ProviderError
    from conductor_core.providers import ollama

    from conductor_studio.core_adapter import ollama_model_status

    capabilities = {"extended_thinking": False}
    record = {
        "success": ollama.OllamaModelInspection("m", capabilities, None),
        "missing": None,
        "failed": ollama.OllamaModelInspection(
            "m", None, ProviderError("Ollama", "private token=secret")
        ),
    }[result]

    def inspect(**kwargs):
        assert kwargs == {
            "model_name": "m",
            "host_address": "http://ollama",
            "request_timeout": 1.25,
        }
        return record

    monkeypatch.setattr(ollama, "get_model_status", inspect)
    status = ollama_model_status(
        model_name="m", host_address="http://ollama", request_timeout=1.25
    )
    assert status["model_capabilities"] == (
        capabilities if result == "success" else None
    )
    assert bool(status["error"]) == (result != "success")
    assert "secret" not in str(status)


def test_short_batch_keeps_returned_loops_and_marks_the_rest(tmp_path, monkeypatch):
    _fake_provider(monkeypatch, cost=0.25, returned=3)

    def factory(root, credentials):
        adapter = CoreAdapter(root, credentials)
        engine = adapter.build_engine()
        finalize = engine.store.finalize_generation
        indexes = iter(range(3))

        def save(**kwargs):
            if next(indexes) == 1:
                raise OSError("disk full")
            return finalize(**kwargs)

        monkeypatch.setattr(engine.store, "finalize_generation", save)
        monkeypatch.setattr(adapter, "audio_readiness", lambda: (False, "No audio"))
        return adapter

    store = SessionStore(tmp_path)
    service = StudioService(store=store, adapter_factory=factory)
    session = service.create_session(_manifest().settings)
    service.wait(session.session_id)

    saved = store.load(session.session_id)
    assert saved.status == "partial"
    assert saved.batch.total_cost == 0.25
    assert [bool(value) for value in saved.batch.generation_ids] == [
        True,
        False,
        True,
        False,
    ]
    assert saved.slot("02").warnings == ["Core could not save this variation."]
    assert saved.slot("04").warnings == ["The model did not return this variation."]


def test_extra_variations_are_dropped_without_failing_the_batch(tmp_path, monkeypatch):
    _fake_provider(monkeypatch, returned=5)
    outcome = CoreAdapter(tmp_path).generate_batch(_manifest())
    assert isinstance(outcome, NormalizedBatchResult)
    assert [item.index for item in outcome.items] == [0, 1, 2, 3]
    assert outcome.failed_indexes == outcome.missing_indexes == ()


def test_unconvertible_loops_are_reported_as_midi_failures(tmp_path, monkeypatch):
    _fake_provider(monkeypatch)

    def fail(*_):
        raise ValueError("bad note")

    monkeypatch.setattr("conductor_core.engine.loop_to_midi", fail)
    outcome = CoreAdapter(tmp_path).generate_batch(_manifest())
    assert isinstance(outcome, AdapterFailure)
    assert outcome.failure.category is ErrorCategory.MIDI


@pytest.mark.parametrize("fail_all", [False, True])
def test_save_failures_preserve_slot_positions_and_accounting(
    tmp_path, monkeypatch, fail_all
):
    _fake_provider(
        monkeypatch,
        cost=0.25,
        usage=VariationUsage(input_tokens=12, output_tokens=25, total_tokens=37),
    )
    rendered = []

    def factory(root, credentials):
        adapter = CoreAdapter(root, credentials)
        engine = adapter.build_engine()
        finalize = engine.store.finalize_generation
        indexes = iter(range(4))

        def save(**kwargs):
            if next(indexes) == 1 or fail_all:
                raise OSError("disk full")
            return finalize(**kwargs)

        def render(generation_id):
            rendered.append(generation_id)
            raise RuntimeError("no audio device")

        monkeypatch.setattr(engine.store, "finalize_generation", save)
        monkeypatch.setattr(engine, "render_audio", render)
        monkeypatch.setattr(adapter, "audio_readiness", lambda: (True, ""))
        return adapter

    store = SessionStore(tmp_path)
    service = StudioService(store=store, adapter_factory=factory)
    events = []
    session = service.create_session(_manifest().settings, on_event=events.append)
    service.wait(session.session_id)
    progress = [e.state for e in events if e.slot_id == "01" and e.progress]
    assert "generating" not in progress[progress.index("processing_midi") :]

    saved = store.load(session.session_id)
    assert saved.batch.total_cost == 0.25
    assert (
        saved.batch.input_tokens,
        saved.batch.output_tokens,
        saved.batch.total_tokens,
    ) == (12, 25, 37)
    if fail_all:
        assert saved.status == "failed"
        assert saved.batch.failure.category is ErrorCategory.STORAGE
        assert not rendered
        return
    assert saved.status == "partial"
    assert [slot.state for slot in saved.slots] == [
        "succeeded",
        "failed",
        "succeeded",
        "succeeded",
    ]
    assert saved.batch.generation_ids[1] is None
    assert saved.slot("02").artifacts.midi is None
    assert sorted(rendered) == sorted(g for g in saved.batch.generation_ids if g)
    with pytest.raises(ValueError, match="retryable"):
        service.retry_audio(saved.session_id, "02")
    service.retry_audio(saved.session_id, "03")
    service.wait(saved.session_id)
    assert rendered[-1] == saved.batch.generation_ids[2]
