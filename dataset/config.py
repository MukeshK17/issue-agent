"""Repository configuration schema and loader.

Defines typed configuration dataclasses and loads repository-specific settings from TOML files.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RepositorySettings:
    """Core repository identity and default branch settings."""

    owner: str
    repo: str
    default_branch: str = "main"


@dataclass
class PathSettings:
    """Path prefixes and local data directories for the repository."""

    source_prefix: str
    test_prefix: str
    data_dir: str


@dataclass
class TestRunnerSettings:
    """Test runner execution settings, environment parameters, and timeouts."""

    command: str = "pytest"
    python_version: str = "3.13"
    default_groups: list[str] = field(default_factory=lambda: ["test"])
    optional_groups: list[str] = field(default_factory=lambda: ["test-optional"])
    timeout: int = 900


@dataclass
class FilterSettings:
    """Triage filtering thresholds and template issue suppression."""

    max_files: int = 5
    placeholders: list[int] = field(default_factory=lambda: [123])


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


def load_config(config_path: Path | str | None = None) -> RepoConfig:
    """Load and parse repository TOML configuration file."""
    path = Path(config_path) if config_path else Path("configs/marimo.toml")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("rb") as f:
        data = tomllib.load(f)

    return RepoConfig(
        repository=RepositorySettings(**data.get("repository", {})),
        paths=PathSettings(**data.get("paths", {})),
        test_runner=TestRunnerSettings(**data.get("test_runner", {})),
        filters=FilterSettings(**data.get("filters", {})),
    )
