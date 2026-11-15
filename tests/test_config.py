"""Unit tests for dataset/config.py."""

from pathlib import Path

import pytest

from dataset.config import RepoConfig, load_config


def test_load_config_default() -> None:
    config = load_config()
    assert isinstance(config, RepoConfig)
    assert config.repository.owner == "marimo-team"
    assert config.repository.repo == "marimo"
    assert config.paths.source_prefix == "marimo/"
    assert config.paths.test_prefix == "tests/"
    assert config.test_runner.command == "pytest"
    assert config.filters.max_files == 5
    assert 123 in config.filters.placeholders


def test_load_config_example() -> None:
    config = load_config(Path("configs/example.toml"))
    assert config.repository.owner == "example-owner"
    assert config.paths.source_prefix == "src/"
    assert config.paths.test_prefix == "tests/"


def test_config_path_helpers() -> None:
    config = load_config()
    assert config.is_python_test("tests/test_core.py") is True
    assert config.is_python_test("marimo/core.py") is False
    assert config.is_python_source("marimo/server/api.py") is True
    assert config.is_python_source("tests/test_api.py") is False


def test_load_config_nonexistent() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/nonexistent.toml"))