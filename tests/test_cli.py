import logging
import os
from pathlib import Path

import gradio as gr
import pytest
from gradio.data_classes import _StaticFiles

from conductor_studio import cli, logs
from conductor_studio.app import _CSS


@pytest.fixture(autouse=True)
def isolate_static_paths(monkeypatch):
    monkeypatch.setattr(_StaticFiles, "all_paths", [])


@pytest.fixture(autouse=True)
def restore_studio_logger(monkeypatch):
    monkeypatch.setattr(logs, "_tracebacks", False)
    logger = logging.getLogger("conductor_studio")
    saved = logger.handlers[:], logger.level, logger.propagate
    yield
    logger.handlers[:], logger.level, logger.propagate = saved


class FakeApp:
    def __init__(self) -> None:
        self.analytics_enabled = True
        self.launch_kwargs = None

    def launch(self, **kwargs):
        self.launch_kwargs = kwargs


def test_main_launches_localhost_with_contained_file_policy(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("CONDUCTOR_HOME", str(tmp_path))
    monkeypatch.delenv("GRADIO_ANALYTICS_ENABLED", raising=False)
    fake = FakeApp()
    observed = {}

    def create_app():
        observed["analytics"] = os.environ.get("GRADIO_ANALYTICS_ENABLED")
        return fake

    monkeypatch.setattr("conductor_studio.app.create_app", create_app)

    cli.main(["--host", "127.0.0.1", "--port", "9876"])

    assert fake.analytics_enabled is False
    assert observed["analytics"] == "False"
    assert "GRADIO_ANALYTICS_ENABLED" not in os.environ
    policy = {
        "server_name": "127.0.0.1",
        "server_port": 9876,
        "share": False,
        "enable_monitoring": False,
        "allowed_paths": [str((tmp_path / "studio" / "sessions").resolve())],
        "blocked_paths": [
            str(gr.utils.get_upload_folder()),
        ],
    }
    assert {key: fake.launch_kwargs[key] for key in policy} == policy
    assert f"<style>{_CSS}</style>" in fake.launch_kwargs["head"]
    sessions = tmp_path / "studio" / "sessions"
    assert sessions.is_dir()
    assert sessions.resolve() in _StaticFiles.all_paths


def test_failed_launch_restores_existing_analytics_setting(monkeypatch, tmp_path):
    monkeypatch.setenv("CONDUCTOR_HOME", str(tmp_path))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "True")

    def fail():
        assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
        raise RuntimeError("app construction failed")

    monkeypatch.setattr("conductor_studio.app.create_app", fail)
    with pytest.raises(RuntimeError, match="app construction failed"):
        cli.main([])
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "True"


def test_network_opt_in_emits_unavoidable_warning(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv("CONDUCTOR_HOME", str(tmp_path))
    fake = FakeApp()
    monkeypatch.setattr("conductor_studio.app.create_app", lambda: fake)

    cli.main(["--host", "0.0.0.0", "--allow-network"])

    assert "no authentication" in capsys.readouterr().err
    assert fake.launch_kwargs["share"] is False


def test_debug_flag_prints_studio_tracebacks_without_paths(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv("CONDUCTOR_HOME", str(tmp_path))
    monkeypatch.setattr("conductor_studio.app.create_app", FakeApp)

    cli.main(["--debug"])

    def broken_step():
        raise RuntimeError("step broke")

    logger = logging.getLogger("conductor_studio.services")
    try:
        broken_step()
    except RuntimeError:
        logger.warning("Generation failed: step broke", exc_info=True)

    err = capsys.readouterr().err
    assert "Generation failed: step broke" in err
    assert "test_cli.py:" in err
    assert " in broken_step" in err
    assert str(Path(__file__).parent) not in err
    assert logging.getLogger("conductor_studio").propagate is False
