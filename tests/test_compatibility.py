"""Executable contract checks for the pinned Conductor Core revision."""

from dataclasses import fields
from inspect import signature

import conductor_core
import pytest
from conductor_core import music, playback

from conductor_studio.catalog import DEFAULT_PROVIDER, ModelCatalog


def test_core_public_contract_is_available() -> None:
    request_fields = {field.name for field in fields(conductor_core.GenerationRequest)}
    assert {
        "key",
        "scale",
        "description",
        "model",
        "provider",
        "temperature",
        "use_thinking",
        "effort",
        "render_audio",
        "ollama_num_ctx",
    } <= request_fields
    assert "seed" not in request_fields

    result_fields = {field.name for field in fields(conductor_core.GenerationResult)}
    assert {
        "generation_id",
        "loop",
        "midi_path",
        "audio_path",
        "warnings",
    } <= result_fields


def test_core_variation_contract_is_available() -> None:
    request_fields = [
        field.name for field in fields(conductor_core.VariationGenerationRequest)
    ]
    assert request_fields == [
        "key",
        "scale",
        "description",
        "model",
        "provider",
        "count",
        "temperature",
        "use_thinking",
        "effort",
        "prompt_override",
        "render_audio",
        "soundfont_path",
        "ollama_num_ctx",
    ]

    batch_fields = list(conductor_core.VariationBatchResult.model_fields)
    assert batch_fields == ["metadata", "items", "failures", "status", "diagnostic"]

    item_fields = list(conductor_core.VariationResult.model_fields)
    assert item_fields == ["index", "loop", "generation", "warnings"]
    generation_fields = set(conductor_core.GenerationMetadata.model_fields)
    assert {"id", "midi_path", "audio_path"} <= generation_fields

    progress_fields = [field.name for field in fields(conductor_core.ProgressEvent)]
    assert progress_fields == [
        "stage",
        "message",
        "detail",
        "batch_id",
        "variation_index",
        "status",
    ]

    metadata_fields = set(conductor_core.VariationBatchMetadata.model_fields)
    assert {
        "batch_id",
        "requested_count",
        "received_count",
        "usage",
        "cost",
    } <= metadata_fields
    assert list(conductor_core.VariationUsage.model_fields) == [
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ]

    method_signature = signature(
        conductor_core.LoopGenerationEngine.generate_variations
    )
    assert list(method_signature.parameters) == [
        "self",
        "request",
        "progress_callback",
    ]
    assert (
        method_signature.parameters["request"].annotation
        is conductor_core.VariationGenerationRequest
    )
    assert method_signature.return_annotation is conductor_core.VariationBatchResult


def test_core_ollama_discovery_contract_matches_studio_loaders(monkeypatch) -> None:
    from conductor_core.providers import ollama
    from conductor_core.providers.ollama import (
        OllamaModelInspection,
        get_model_list,
        get_model_status,
        variations_gen,
    )

    assert list(signature(get_model_list).parameters) == [
        "host_address",
        "request_timeout",
    ]
    assert list(signature(get_model_status).parameters) == [
        "model_name",
        "host_address",
        "request_timeout",
    ]
    assert {"name", "capabilities", "error"} <= {
        field.name for field in fields(OllamaModelInspection)
    }

    def offline(**_):
        raise conductor_core.ProviderConnectionError("Ollama", "offline")

    monkeypatch.setattr(ollama, "initialize_ollama_client", offline)
    with pytest.raises(conductor_core.ProviderConnectionError):
        get_model_status("m", host_address="http://ollama", request_timeout=0.1)
    assert {"use_thinking", "effort", "model_capabilities"} <= set(
        signature(variations_gen).parameters
    )


def test_core_context_length_error_is_a_provider_request_error() -> None:
    error = conductor_core.ProviderContextLengthError("Ollama", "m", prompt_tokens=5)
    assert isinstance(error, conductor_core.ProviderRequestError)
    assert (error.model, error.prompt_tokens) == ("m", 5)


def test_core_reports_unusable_model_output_as_a_response_error() -> None:
    error = conductor_core.ProviderResponseError("OpenAI", "did not call the tool")
    assert isinstance(error, conductor_core.ProviderRequestError)
    assert not isinstance(error, conductor_core.ProviderContextLengthError)


def test_core_metadata_and_offline_resources_load() -> None:
    model_info = music.get_model_info()
    assert isinstance(model_info.get("models"), dict)
    assert {"OpenAI", "Anthropic", "Google", "OpenRouter"} <= set(model_info["models"])
    # Studio reads these 0.6.0 reasoning fields; the real catalog must parse.
    thinking = [
        config
        for models in model_info["models"].values()
        for config in models.values()
        if config.get("extended_thinking")
    ]
    assert all(
        config["thinking_off"] in {"disabled", "lowest_effort"} for config in thinking
    )
    assert ModelCatalog(ollama_list_loader=lambda **_: []).models()
    assert playback.get_default_soundfont()


def test_pinned_metadata_yields_the_expected_reasoning_controls() -> None:
    catalog = ModelCatalog(ollama_list_loader=lambda **_: [])
    modes = {
        (item.provider, item.model): item.control_mode for item in catalog.models()
    }
    assert modes["OpenAI", "gpt-5.1"] == "effort"
    for model in (
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-opus-4-6",
    ):
        claude = catalog.lookup("Anthropic", model)
        assert claude.control_mode == "effort"
        assert claude.effort_choices[0] == "none"
        assert claude.reasoning(False, "none") == (False, None)
    assert modes["Anthropic", "claude-haiku-4-5"] == "thinking"
    assert modes["OpenRouter", "qwen/qwen3.8-flash"] == "thinking"
    deepseek = catalog.lookup("OpenRouter", "deepseek/deepseek-v4.1-flash")
    assert deepseek.effort_choices[0] == "none"
    assert deepseek.rpm is None
    # Always-on models cannot switch reasoning off, so they get no ``none``.
    assert "none" not in catalog.lookup("Anthropic", "claude-opus-5-5").effort_choices
    assert catalog.lookup("OpenAI", "gpt-5.1").effort_choices[0] == "none"
    # Core lists each provider's newest model first; the UI opens on it.
    assert catalog.models(DEFAULT_PROVIDER)[0].model == "gemini-helium"


def test_core_engine_supports_unlimited_isolated_storage(tmp_path) -> None:
    config = conductor_core.EngineConfig.from_defaults(
        artifact_root=tmp_path / "slot",
        max_generations=None,
    )
    engine = conductor_core.LoopGenerationEngine(config=config)
    assert engine.config.artifact_root == tmp_path / "slot"
    assert engine.config.max_generations is None
