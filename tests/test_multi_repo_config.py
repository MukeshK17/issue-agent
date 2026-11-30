"""Unit tests for multi-repository configuration resolution and loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataset.config import ConfigurationError, load_config, resolve_config_path


def test_resolve_default_marimo_config() -> None:
    path = resolve_config_path()
    assert path == Path("configs/marimo.toml")
    cfg = load_config()
    assert cfg.repository.repo == "marimo"
    assert cfg.repository.owner == "marimo-team"


def test_resolve_and_load_flask_config() -> None:
    path = resolve_config_path("flask")
    assert path == Path("configs/flask.toml")
    cfg = load_config("flask")
    assert cfg.repository.repo == "flask"
    assert cfg.repository.owner == "pallets"
    assert cfg.paths.source_prefix == "src/flask/"
    assert cfg.paths.test_prefix == "tests/"
    assert cfg.is_python_source("src/flask/app.py")
    assert not cfg.is_python_source("tests/test_basic.py")
    assert cfg.is_python_test("tests/test_basic.py")


def test_resolve_custom_path(tmp_path: Path) -> None:
    custom_toml = tmp_path / "custom.toml"
    custom_toml.write_text(
        """
[repository]
owner = "my-org"
repo = "my-repo"
default_branch = "dev"

[paths]
source_prefix = "pkg/"
test_prefix = "tests/"
data_dir = "data/custom"
""",
        encoding="utf-8",
    )
    resolved = resolve_config_path(custom_toml)
    assert resolved == custom_toml
    cfg = load_config(custom_toml)
    assert cfg.repository.owner == "my-org"
    assert cfg.repository.repo == "my-repo"
    assert cfg.repository.default_branch == "dev"


def test_resolve_non_existent_config() -> None:
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config("non_existent_repo_name_1234")


def test_resolve_empty_string() -> None:
    with pytest.raises(ConfigurationError, match="Configuration path cannot be empty"):
        resolve_config_path("   ")
