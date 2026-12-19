"""__version__ must match the package metadata (release-please updates both, see release-please-config.json)."""
import importlib.metadata
import tomllib
from pathlib import Path

import saddletag as st

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert st.__version__ == project["version"]


def test_version_matches_installed_metadata():
    assert st.__version__ == importlib.metadata.version("saddletag")


def test_version_matches_lockfile():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (pkg,) = [p for p in lock["package"] if p["name"] == "saddletag"]
    assert st.__version__ == pkg["version"]
