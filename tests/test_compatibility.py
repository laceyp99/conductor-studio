"""Executable contract checks for the pinned Conductor Core revision."""

import conductor_core
from conductor_core import music, playback

from conductor_studio.catalog import DEFAULT_PROVIDER, ModelCatalog


def test_core_metadata_and_offline_resources_load() -> None:
    model_info = music.get_model_info()
    assert isinstance(model_info.get("models"), dict)
    assert {"OpenAI", "Anthropic", "Google", "OpenRouter"} <= set(model_info["models"])
    thinking = [
        config
        for models in model_info["models"].values()
        for config in models.values()
        if config.get("extended_thinking")
    ]
    assert thinking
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
