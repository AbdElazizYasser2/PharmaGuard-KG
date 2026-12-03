"""Neo4j connection settings and the two query helpers used by the project."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase, RoutingControl

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j123")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


@lru_cache(maxsize=1)
def get_driver() -> Driver:
    """Return the single Driver shared by the whole process."""
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD),
        connection_timeout=5,
    )


def close_driver() -> None:
    """Close the shared driver (used by scripts and tests on shutdown)."""
    if get_driver.cache_info().currsize:
        get_driver().close()
        get_driver.cache_clear()


def run_read(query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run a parameterised read query and return the rows as plain dicts."""
    records, _, _ = get_driver().execute_query(
        query,
        parameters_=params or {},
        database_=NEO4J_DATABASE,
        routing_=RoutingControl.READ,
    )
    return [dict(r) for r in records]


def run_write(query: str, params: dict[str, Any] | None = None) -> None:
    """Run a parameterised write query."""
    get_driver().execute_query(
        query,
        parameters_=params or {},
        database_=NEO4J_DATABASE,
        routing_=RoutingControl.WRITE,
    )
