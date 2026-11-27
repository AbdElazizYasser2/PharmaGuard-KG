"""Shared Neo4j driver and query helper following Chapter 5 best practices."""

from __future__ import annotations
from dotenv import load_dotenv

import os
from functools import lru_cache
from typing import Any

from neo4j import Driver, GraphDatabase, RoutingControl

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j123")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


@lru_cache(maxsize=1)
def get_driver() -> Driver:
    """Return a singleton Neo4j Driver instance for the application lifetime."""
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def run_read(query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Execute a parameterized read-only Cypher query and return list of dicts."""
    driver = get_driver()
    records, _, _ = driver.execute_query(
        query,
        parameters_=params or {},
        database_=NEO4J_DATABASE,
        routing_=RoutingControl.READ,
    )
    return [dict(r) for r in records]


def run_write(query: str, params: dict[str, Any] | None = None) -> None:
    """Execute a parameterized write Cypher query."""
    driver = get_driver()
    driver.execute_query(
        query,
        parameters_=params or {},
        database_=NEO4J_DATABASE,
        routing_=RoutingControl.WRITE,
    )
