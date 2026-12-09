"""Repository configuration schema and loader.

Defines typed configuration dataclasses and loads repository-specific settings from TOML files.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when repository configuration is invalid."""


@dataclass
class RepositorySettings:
    """Core repository identity and default branch settings."""

    owner: str
    repo: str
    default_branch: str = "main"

    def __post_init__(self) -> None:
        if not isinstance(self.owner, str) or not self.owner.strip():
            raise ConfigurationError("repository.owner must be a non-empty string")
        if not isinstance(self.repo, str) or not self.repo.strip():
            raise ConfigurationError("repository.repo must be a non-empty string")
        if not isinstance(self.default_branch, str) or not self.default_branch.strip():
            raise ConfigurationError("repository.default_branch must be a non-empty string")


@dataclass
class PathSettings:
    """Path prefixes and local data directories for the repository."""

    source_prefix: str
    test_prefix: str
    data_dir: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_prefix, str) or not self.source_prefix.strip():
            raise ConfigurationError("paths.source_prefix must be a non-empty string")
        if not isinstance(self.test_prefix, str) or not self.test_prefix.strip():
            raise ConfigurationError("paths.test_prefix must be a non-empty string")
        if not isinstance(self.data_dir, str) or not self.data_dir.strip():
            raise ConfigurationError("paths.data_dir must be a non-empty string")


@dataclass
class TestRunnerSettings:
    """Test runner execution settings, environment parameters, and timeouts."""

    __test__ = False

    command: str = "pytest"
    python_version: str = "3.13"
    default_groups: list[str] = field(default_factory=lambda: ["test"])
    optional_groups: list[str] = field(default_factory=lambda: ["test-optional"])
    timeout: int = 900
    sync_deps: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command.strip():
            raise ConfigurationError("test_runner.command must be a non-empty string")
        if not isinstance(self.python_version, str) or not self.python_version.strip():
            raise ConfigurationError("test_runner.python_version must be a non-empty string")
        if not isinstance(self.timeout, int) or isinstance(self.timeout, bool) or self.timeout <= 0:
            raise ConfigurationError("test_runner.timeout must be a positive integer")
        if not isinstance(self.default_groups, list) or not all(isinstance(g, str) for g in self.default_groups):
            raise ConfigurationError("test_runner.default_groups must be a list of strings")
        if not isinstance(self.optional_groups, list) or not all(isinstance(g, str) for g in self.optional_groups):
            raise ConfigurationError("test_runner.optional_groups must be a list of strings")


@dataclass
class FilterSettings:
    """Triage filtering thresholds and template issue suppression."""

    max_files: int = 5
    placeholders: list[int] = field(default_factory=lambda: [123])

    def __post_init__(self) -> None:
        if not isinstance(self.max_files, int) or isinstance(self.max_files, bool) or self.max_files <= 0:
            raise ConfigurationError("filters.max_files must be a positive integer")
        if not isinstance(self.placeholders, list) or not all(
            isinstance(p, int) and not isinstance(p, bool) for p in self.placeholders
        ):
            raise ConfigurationError("filters.placeholders must be a list of integers")


@dataclass
class RepoConfig:
    """Complete per-repository configuration."""

    repository: RepositorySettings
    paths: PathSettings
    test_runner: TestRunnerSettings = field(default_factory=TestRunnerSettings)
    filters: FilterSettings = field(default_factory=FilterSettings)

    def is_python_test(self, path: str) -> bool:
        """Return True if path matches the test path prefix and ends in .py."""
        return path.startswith(self.paths.test_prefix) and path.endswith(".py")

    def is_python_source(self, path: str) -> bool:
        """Return True if path matches the source path prefix and ends in .py."""
        return path.startswith(self.paths.source_prefix) and path.endswith(".py")


def resolve_config_path(repo_or_path: Path | str | None = None) -> Path:
    """Resolve repository name or config file path to a valid Path.

    If given a simple name (e.g. 'flask' or 'marimo'), checks configs/<name>.toml.
    If given a direct path, checks that path directly.
    Defaults to configs/marimo.toml.
    """
    if repo_or_path is None:
        return Path("configs/marimo.toml")

    candidate = Path(repo_or_path)
    if candidate.is_file():
        return candidate

    # Try matching configs/<name>.toml
    named_candidate = Path("configs") / f"{repo_or_path}.toml"
    if named_candidate.is_file():
        return named_candidate

    if isinstance(repo_or_path, str) and not repo_or_path.strip():
        raise ConfigurationError("Configuration path cannot be empty")

    return candidate


def load_config(config_path: Path | str | None = None) -> RepoConfig:
    """Load and parse repository TOML configuration file."""
    if isinstance(config_path, str) and not config_path.strip():
        raise ConfigurationError("Configuration path cannot be empty")

    path = resolve_config_path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("rb") as f:
        data: dict[str, Any] = tomllib.load(f)

    if not isinstance(data, dict):
        raise ConfigurationError("Configuration file must contain TOML tables")

    repo_data = data.get("repository")
    if not isinstance(repo_data, dict):
        raise ConfigurationError("Missing or invalid [repository] section in configuration")

    paths_data = data.get("paths")
    if not isinstance(paths_data, dict):
        raise ConfigurationError("Missing or invalid [paths] section in configuration")

    runner_data = data.get("test_runner", {})
    if not isinstance(runner_data, dict):
        raise ConfigurationError("Invalid [test_runner] section in configuration")

    filters_data = data.get("filters", {})
    if not isinstance(filters_data, dict):
        raise ConfigurationError("Invalid [filters] section in configuration")

    try:
        repository = RepositorySettings(**repo_data)
        paths = PathSettings(**paths_data)
        test_runner = TestRunnerSettings(**runner_data)
        filters = FilterSettings(**filters_data)
    except TypeError as e:
        raise ConfigurationError(f"Invalid configuration parameters: {e}") from e

    return RepoConfig(
        repository=repository,
        paths=paths,
        test_runner=test_runner,
        filters=filters,
    )
