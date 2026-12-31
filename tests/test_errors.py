"""Each failure explains itself and offers a safe next step."""

import conductor_core
import pytest

from conductor_studio.app import _view_for_manifest, _view_values
from conductor_studio.catalog import ModelCatalog
from conductor_studio.core_adapter import CoreAdapter
from conductor_studio.errors import ErrorAction, describe_failure
from conductor_studio.models import (
    ErrorCategory,
    FailureInfo,
    SessionManifest,
    SessionSettings,
)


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
        ("ContextLength", "Ollama", "out of context", ErrorAction.CHANGE_MODEL),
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


def test_output_limit_points_at_model_settings(tmp_path):
    error = conductor_core.ProviderResponseError(
        "OpenRouter", "the model reached its output token limit"
    )
    view = describe_failure(*_fail(tmp_path, error), can_generate=True)
    assert view.action is ErrorAction.CHANGE_MODEL


def test_reopened_session_never_offers_a_new_request(tmp_path):
    error = conductor_core.ProviderTimeoutError("Google", "slow")
    view = describe_failure(*_fail(tmp_path, error), can_generate=False)
    assert "took too long" in view.message
    assert view.action is None
    assert not view.logged


@pytest.mark.parametrize("category", [ErrorCategory.CORE, ErrorCategory.STORAGE])
def test_errors_a_new_request_cannot_fix_offer_no_button(category):
    failure = FailureInfo(category=category, message="It broke.")
    view = describe_failure(failure, _manifest().settings, can_generate=True)
    assert view.message == "It broke."
    assert view.action is None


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
