"""Unit tests for dataset/config.py."""

from pathlib import Path

import pytest

from dataset.config import (
    ConfigurationError,
    FilterSettings,
    PathSettings,
    RepoConfig,
    RepositorySettings,
    TestRunnerSettings,
    load_config,
)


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


def test_load_config_rich() -> None:
    config = load_config(Path("configs/rich.toml"))
    assert config.repository.owner == "Textualize"
    assert config.repository.repo == "rich"
    assert config.repository.default_branch == "master"
    assert config.paths.source_prefix == "rich/"
    assert config.paths.test_prefix == "tests/"
    assert config.paths.data_dir == "data/rich"
    assert config.test_runner.command == "pytest"
    assert config.test_runner.python_version == "3.12"
    assert config.is_python_source("rich/console.py") is True
    assert config.is_python_test("tests/test_console.py") is True


def test_all_toml_configs_valid() -> None:
    configs_dir = Path("configs")
    toml_files = list(configs_dir.glob("*.toml"))
    assert len(toml_files) >= 3
    for toml_path in toml_files:
        config = load_config(toml_path)
        assert isinstance(config, RepoConfig)
        assert config.repository.owner
        assert config.repository.repo
        assert config.paths.source_prefix.endswith("/")
        assert config.paths.test_prefix.endswith("/")


def test_config_path_helpers() -> None:
    config = load_config()
    assert config.is_python_test("tests/test_core.py") is True
    assert config.is_python_test("marimo/core.py") is False
    assert config.is_python_source("marimo/server/api.py") is True
    assert config.is_python_source("tests/test_api.py") is False


def test_load_config_nonexistent() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/nonexistent.toml"))


def test_load_config_empty_path() -> None:
    with pytest.raises(ConfigurationError, match="Configuration path cannot be empty"):
        load_config("")
    with pytest.raises(ConfigurationError, match="Configuration path cannot be empty"):
        load_config("   ")
    with pytest.raises(FileNotFoundError):
        load_config(Path(""))


def test_validation_empty_path_prefixes() -> None:
    with pytest.raises(ConfigurationError, match="paths.source_prefix"):
        PathSettings(source_prefix="", test_prefix="tests/", data_dir="data")

    with pytest.raises(ConfigurationError, match="paths.test_prefix"):
        PathSettings(source_prefix="src/", test_prefix="  ", data_dir="data")


def test_validation_repository_settings() -> None:
    with pytest.raises(ConfigurationError, match="repository.owner"):
        RepositorySettings(owner="", repo="repo")

    with pytest.raises(ConfigurationError, match="repository.repo"):
        RepositorySettings(owner="owner", repo="")


def test_validation_test_runner_settings() -> None:
    with pytest.raises(ConfigurationError, match="test_runner.timeout"):
        TestRunnerSettings(timeout=-1)

    with pytest.raises(ConfigurationError, match="test_runner.timeout"):
        TestRunnerSettings(timeout=0)

    with pytest.raises(ConfigurationError, match="test_runner.command"):
        TestRunnerSettings(command="")


def test_validation_filter_settings() -> None:
    with pytest.raises(ConfigurationError, match="filters.max_files"):
        FilterSettings(max_files=-5)

    with pytest.raises(ConfigurationError, match="filters.max_files"):
        FilterSettings(max_files=0)

    with pytest.raises(ConfigurationError, match="filters.placeholders"):
        FilterSettings(placeholders=["invalid"])  # type: ignore[list-item]


def test_load_config_missing_sections(tmp_path: Path) -> None:
    toml_path = tmp_path / "invalid.toml"
    toml_path.write_text("[repository]\nowner='a'\nrepo='b'\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Missing or invalid \\[paths\\]"):
        load_config(toml_path)
