"""Shared fixtures: load the numbered pipeline script and skip DB tests without Neo4j."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def cleaning():
    """The cleaning script as a module (its file name starts with a digit, so no plain import)."""
    spec = importlib.util.spec_from_file_location("clean_and_merge", ROOT / "scripts/01_clean_and_merge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def graph():
    """Skip the test when Neo4j is unreachable or the graph has not been loaded."""
    from src.db import close_driver, get_driver, run_read

    try:
        get_driver().verify_connectivity()
        loaded = run_read("MATCH (d:Drug) RETURN count(d) AS n")[0]["n"] > 0
    except Exception as exc:
        pytest.skip(f"Neo4j is not reachable: {exc}")
    if not loaded:
        pytest.skip("Neo4j is running but empty - run scripts/02_load_neo4j.py first")
    yield
    close_driver()
