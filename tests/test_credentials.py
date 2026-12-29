from conductor_studio.credentials import CredentialStore


def test_environment_fallback_and_source_status_without_value() -> None:
    store = CredentialStore(
        {
            "OPENAI_API_KEY": "env-openai-secret",
            "GEMINI_API_KEY": " ",
        }
    )

    assert store.resolve("openai") == "env-openai-secret"
    status = store.status("openai")
    assert status.configured is True
    assert status.source == "environment"
    assert "env-openai-secret" not in repr(status)
    assert "env-openai-secret" not in str(status.as_dict())
    assert store.status("google").source == "unset"


def test_override_clear_restores_environment_and_maps_to_core() -> None:
    store = CredentialStore(
        {
            "OPENAI_API_KEY": "environment-value",
            "OLLAMA_API_HOST_ADDRESS": "http://localhost:11434",
        }
    )

    store.set_override("openai", "session-value")
    assert store.status("openai").source == "override"
    assert store.provider_credentials().openai_api_key == "session-value"

    store.clear_override("openai")
    credentials = store.as_core_credentials()
    assert credentials.openai_api_key == "environment-value"
    assert credentials.ollama_host == "http://localhost:11434"


def test_blank_override_clears_and_diagnostics_are_redacted() -> None:
    store = CredentialStore({"ANTHROPIC_API_KEY": "environment-secret"})
    store.set("anthropic", "override-secret")
    store.set("anthropic", " ")
    diagnostics = store.redacted_diagnostics()
    assert diagnostics["anthropic"]["source"] == "environment"
    assert "secret" not in str(diagnostics)


def test_generation_keeps_its_credential_snapshot_when_settings_change(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "first")
    store = CredentialStore()
    first = store.provider_credentials()
    store.set_override("openai", "session")
    second = store.provider_credentials()

    monkeypatch.setenv("OPENAI_API_KEY", "updated")
    store.clear_override("openai")
    assert first.openai_api_key == "first"
    assert second.openai_api_key == "session"
    assert store.provider_credentials().openai_api_key == "updated"


def test_exact_provider_environment_mapping() -> None:
    store = CredentialStore(
        {
            "OPENAI_API_KEY": "o",
            "ANTHROPIC_API_KEY": "a",
            "GEMINI_API_KEY": "g",
            "OLLAMA_API_HOST_ADDRESS": "h",
        }
    )
    credentials = store.get_provider_credentials()
    assert credentials.openai_api_key == "o"
    assert credentials.anthropic_api_key == "a"
    assert credentials.google_api_key == "g"
    assert credentials.ollama_host == "h"
