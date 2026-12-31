"""Each failure explains itself and offers a safe next step."""

import conductor_core
import pytest
from conductor_core.providers._output import validate_output
from conductor_core.providers._variations import VariationCollection
from conductor_core.providers.google import process_output
from google.genai.types import GenerateContentResponse

from conductor_studio.app import (
    StudioController,
    _view_for_manifest,
    _view_values,
    create_app,
)
from conductor_studio.catalog import ModelCatalog
from conductor_studio.core_adapter import CoreAdapter
from conductor_studio.credentials import CredentialStore
from conductor_studio.errors import ErrorAction, describe_failure
from conductor_studio.models import (
    ErrorCategory,
    FailureCode,
    FailureInfo,
    SessionManifest,
    SessionSettings,
)
from conductor_studio.services import StudioService
from conductor_studio.storage import SessionStore, StorageError


def _manifest(provider="Google"):
    # Core rejects unknown cloud models before the engine runs.
    models, _ = ModelCatalog().select_model(provider)
    model = models[0] if models else "local-model"
    return SessionManifest.create(
        SessionSettings(prompt="motif", provider=provider, model=model),
        core_version="test",
    )


def _fail(tmp_path, error, provider="Google"):
    class Engine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback):
            raise error

    manifest = _manifest(provider)
    outcome = CoreAdapter(tmp_path, engine_factory=Engine).generate_batch(manifest)
    # Round-trip through JSON, as a session reopened from disk would.
    failure = FailureInfo.model_validate_json(outcome.failure.model_dump_json())
    return failure, manifest.settings


@pytest.mark.parametrize(
    ("kind", "provider", "message", "action"),
    [
        ("Authentication", "Google", "Google rejected", ErrorAction.OPEN_SETTINGS),
        ("RateLimit", "OpenAI", "OpenAI is limiting", ErrorAction.GENERATE_AGAIN),
        ("Timeout", "Google", "took too long", ErrorAction.GENERATE_AGAIN),
        ("Connection", "Google", "not reach Google", ErrorAction.GENERATE_AGAIN),
        ("Connection", "Ollama", "not reach Ollama", ErrorAction.OPEN_SETTINGS),
        ("Authentication", "Ollama", "refused access", ErrorAction.OPEN_SETTINGS),
        ("ContextLength", "Ollama", "out of context", None),
    ],
)
def test_core_errors_name_the_problem_and_one_action(
    tmp_path, kind, provider, message, action
):
    error = getattr(conductor_core, f"Provider{kind}Error")(provider, "secret payload")
    failure, settings = _fail(tmp_path, error, provider)
    view = describe_failure(failure, settings, can_generate=True)
    assert message in view.message
    assert view.next_step
    assert view.action is action
    assert "secret payload" not in f"{view} {failure}"


def test_output_limit_points_at_generation_parameters(tmp_path):
    error = conductor_core.ProviderResponseError(
        "OpenRouter", "the model reached its output token limit"
    )
    view = describe_failure(*_fail(tmp_path, error), can_generate=True)
    assert "Generation Parameters" in view.next_step
    assert view.action is None


class _SdkError(Exception):
    """Stands in for a provider SDK error, which Core keeps as the cause."""

    def __init__(self, **fields):
        super().__init__("sdk")
        self.__dict__.update(fields)


def _wrapped(kind, provider, message="rejected", **fields):
    error = getattr(conductor_core, f"Provider{kind}Error")(provider, message)
    error.__cause__ = _SdkError(**fields)
    return error


@pytest.mark.parametrize(
    ("error", "message", "action"),
    [
        (
            _wrapped("Request", "OpenRouter", status_code=402),
            "out of credit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (_wrapped("Request", "Google", code=402), "credit", ErrorAction.OPEN_SETTINGS),
        (
            _wrapped("RateLimit", "OpenAI", status_code=429, type="insufficient_quota"),
            "out of credit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped(
                "Request",
                "Anthropic",
                "Your credit balance is too low to access the API.",
                status_code=400,
            ),
            "out of credit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped(
                "Request",
                "Anthropic",
                "You have reached your specified API usage limits.",
                status_code=400,
            ),
            "spending limit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped(
                "Request",
                "Anthropic",
                "You have reached your specified workspace API usage limits.",
                status_code=400,
            ),
            "spending limit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped(
                "RateLimit",
                "Google",
                "Your project has exceeded its monthly spending cap.",
                code=429,
            ),
            "spending limit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped(
                "RateLimit",
                "Google",
                "Your prepayment credits are depleted.",
                code=429,
            ),
            "spending limit",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped(
                "RateLimit",
                "Google",
                "You exceeded your current quota.",
                code=429,
            ),
            "limiting requests",
            ErrorAction.GENERATE_AGAIN,
        ),
        (
            _wrapped("RateLimit", "OpenAI", status_code=429, type="requests"),
            "limiting requests",
            ErrorAction.GENERATE_AGAIN,
        ),
        (
            _wrapped("Request", "OpenRouter", status_code=403),
            "rejected the API key",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped("Request", "Anthropic", status_code=403),
            "rejected the API key",
            ErrorAction.OPEN_SETTINGS,
        ),
        (
            _wrapped("Request", "OpenAI", status_code=403),
            "could not complete",
            ErrorAction.GENERATE_AGAIN,
        ),
        (
            _wrapped("Request", "OpenRouter", status_code=500),
            "could not complete",
            ErrorAction.GENERATE_AGAIN,
        ),
    ],
)
def test_account_problems_lead_to_settings(tmp_path, error, message, action):
    failure, settings = _fail(tmp_path, error, error.provider)
    view = describe_failure(failure, settings, can_generate=True)
    assert message in view.message
    assert view.action is action


@pytest.mark.parametrize(
    ("provider", "field", "code"),
    [
        ("OpenAI", "code", "credit_balance_exhausted"),
        ("OpenAI", "code", "organization_spend_limit_exceeded"),
        ("OpenAI", "code", "project_spend_limit_exceeded"),
        ("OpenAI", "code", "api_key_spend_limit_exceeded"),
        ("OpenAI", "code", "organization_usage_limit_exceeded"),
        ("OpenAI", "code", "billing_not_active"),
        ("Anthropic", "type", "billing_error"),
        ("Anthropic", "error_code", "enforced_spend_limit_reached"),
        ("Anthropic", "error_code", "contract_spend_limit_reached"),
    ],
)
def test_billing_codes_sent_as_rate_limits_lead_to_settings(
    tmp_path, provider, field, code
):
    error = _wrapped("RateLimit", provider, status_code=429, **{field: code})
    view = describe_failure(*_fail(tmp_path, error, provider), can_generate=True)
    assert "spending limit" in view.message
    assert view.action is ErrorAction.OPEN_SETTINGS


def test_open_settings_button_opens_the_key_fields(tmp_path):
    controller, _ = _controller(tmp_path, None)
    app = create_app(controller.service, controller.catalog, controller.credentials)
    (button,) = (
        key
        for key, block in app.blocks.items()
        if getattr(block, "value", None) == ErrorAction.OPEN_SETTINGS
    )
    (handler,) = (fn for fn in app.fns.values() if (button, "click") in fn.targets)
    tabs, _, api_keys = handler.fn()
    assert tabs.selected == "settings"
    assert api_keys["open"] is True
    assert handler.outputs[2].label == "Change API keys"


@pytest.mark.parametrize(
    ("reply", "message", "action"),
    [
        (
            '{"variations": [{"Bar_1": {"num"',
            "output token limit",
            None,
        ),
        ('{"variations": 1}', "did not contain", ErrorAction.GENERATE_AGAIN),
        ("", "empty reply", ErrorAction.GENERATE_AGAIN),
    ],
)
def test_only_a_reply_cut_off_partway_blames_the_output_limit(
    tmp_path, reply, message, action
):
    with pytest.raises(conductor_core.ProviderResponseError) as caught:
        validate_output("OpenAI", VariationCollection, reply)
    view = describe_failure(*_fail(tmp_path, caught.value), can_generate=True)
    assert message in view.message
    assert view.action is action


@pytest.mark.parametrize("parts", [None, [], [{"text": ""}]])
def test_empty_google_reply_is_named(tmp_path, parts):
    candidates = [] if parts is None else [{"content": {"parts": parts}}]
    with pytest.raises(conductor_core.ProviderResponseError) as caught:
        process_output(GenerateContentResponse(candidates=candidates))
    view = describe_failure(*_fail(tmp_path, caught.value), can_generate=True)
    assert "empty reply" in view.message


def test_reopened_session_never_offers_a_new_request(tmp_path):
    error = conductor_core.ProviderTimeoutError("Google", "slow")
    view = describe_failure(*_fail(tmp_path, error), can_generate=False)
    assert "took too long" in view.message
    assert view.action is None
    assert not view.logged


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Core returned invalid variation indexes"),
        TypeError("unexpected keyword argument 'timeout'"),
        KeyError("bug"),
        OSError("disk full"),
    ],
)
def test_errors_without_a_known_cause_offer_no_button(tmp_path, error):
    failed = _generate(_controller(tmp_path, error)[0])
    assert failed.error.message
    assert failed.error.action is None


def test_failure_saved_before_codes_still_loads_with_its_message():
    failure = FailureInfo.model_validate(
        {"category": "provider", "message": "Provider request failed."}
    )
    view = describe_failure(failure, _manifest().settings, can_generate=True)
    assert view.message == "Provider request failed."


def test_error_card_escapes_text_and_replaces_empty_cards():
    manifest = _manifest()
    manifest.batch.failure = FailureInfo(
        category=ErrorCategory.UNKNOWN, message="<img src=x>"
    )
    view = _view_for_manifest(manifest, can_generate=True)
    assert not view.cards_visible
    rendered = "".join(value for value in _view_values(view) if isinstance(value, str))
    assert "&lt;img src=x&gt;" in rendered
    assert "<img" not in rendered


def _controller(tmp_path, error):
    """A controller whose one provider call raises; ``calls`` counts the calls."""
    calls = []

    class Engine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback):
            calls.append(request)
            raise error

    catalog, credentials = ModelCatalog(), CredentialStore(environment={})
    service = StudioService(
        store=SessionStore(tmp_path),
        catalog=catalog,
        credentials=credentials,
        adapter_factory=lambda root, keys: CoreAdapter(
            root, keys, engine_factory=Engine
        ),
    )
    return StudioController(service, catalog, credentials), calls


def _generate(controller):
    view = controller.control_view("Google")
    *_, last = controller.generate(
        "motif",
        "C",
        "Major",
        "Google",
        view.model_value,
        view.temperature_value,
        view.requested_temperature,
        view.thinking_value,
        view.effort_value,
    )
    return last


def test_only_a_live_failure_offers_a_new_paid_request(tmp_path):
    controller, calls = _controller(
        tmp_path, conductor_core.ProviderTimeoutError("Google", "slow")
    )
    failed = _generate(controller)
    assert failed.error.action is ErrorAction.GENERATE_AGAIN
    reopened = controller.reopen(failed.session_id)
    assert reopened.error.message == failed.error.message
    assert reopened.error.action is None
    assert len(calls) == 1


def test_storage_error_while_saving_offers_no_button(tmp_path, monkeypatch):
    controller, _ = _controller(tmp_path, None)

    class Adapter:
        def generate_batch(self, manifest, callback):
            raise StorageError("manifest is locked")

    monkeypatch.setattr(controller.service, "adapter_factory", lambda *_: Adapter())
    error = _generate(controller).error
    assert "could not save" in error.message
    assert "charged" in error.next_step
    assert error.action is None

    # History explains it the same way.
    (saved,) = controller.service.store.history()
    assert saved.batch.failure.code is FailureCode.SESSION_NOT_SAVED


def test_unwritable_sessions_folder_says_nothing_was_sent(tmp_path, monkeypatch):
    controller, calls = _controller(tmp_path, None)

    def refuse(manifest):
        raise PermissionError("denied")

    monkeypatch.setattr(controller.service.store, "create", refuse)
    error = _generate(controller).error
    assert "nothing was sent" in error.message
    assert error.action is None
    assert calls == []


def test_unreadable_result_points_to_history_without_a_button(tmp_path, monkeypatch):
    controller, calls = _controller(
        tmp_path, conductor_core.ProviderTimeoutError("Google", "slow")
    )
    wait = controller.service.wait

    def unreadable(session_id):
        wait(session_id)
        raise StorageError("unreadable")

    monkeypatch.setattr(controller.service, "wait", unreadable)
    error = _generate(controller).error
    assert "History" in error.next_step
    assert error.action is None
    assert len(calls) == 1


def test_full_disk_points_to_history_without_a_button(tmp_path, monkeypatch):
    controller, calls = _controller(
        tmp_path, conductor_core.ProviderTimeoutError("Google", "slow")
    )

    store = controller.service.store
    create = store.create

    def full(manifest):
        raise OSError("No space left on device")

    def create_then_fill_disk(manifest):
        created = create(manifest)
        monkeypatch.setattr(store, "save", full)
        return created

    monkeypatch.setattr(store, "create", create_then_fill_disk)
    error = _generate(controller).error
    assert "History" in error.next_step
    assert error.action is None
    assert len(calls) == 1
