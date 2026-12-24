"""__version__ must match the package metadata (release-please updates both, see release-please-config.json)."""
import importlib.metadata
import json
import tomllib
from pathlib import Path

import pytest

import saddletag as st

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert st.__version__ == project["version"]


def test_version_matches_installed_metadata():
    # An editable install keeps the version of the day it was installed, so it goes stale when the source moves on.
    # That says nothing about the source: skip then. A normal install (a wheel) must always match.
    dist = importlib.metadata.distribution("saddletag")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    url = json.loads(dist.read_text("direct_url.json") or "{}")
    if url.get("dir_info", {}).get("editable") and dist.version != project["version"]:
        pytest.skip(f"stale editable install ({dist.version}, source {project['version']}): run `uv sync` to refresh it")
    assert st.__version__ == dist.version


def test_version_matches_lockfile():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (pkg,) = [p for p in lock["package"] if p["name"] == "saddletag"]
    assert st.__version__ == pkg["version"]
