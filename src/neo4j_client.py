from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .config import Neo4jConfig


class Neo4jClient:
    def __init__(self, config: Neo4jConfig):
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise ImportError("Package 'neo4j' is required when Neo4j mode is enabled.") from exc

        self.config = config
        self.driver = GraphDatabase.driver(
            config.uri,
            auth=(config.user, config.password),
        )

    def close(self) -> None:
        self.driver.close()

    def run(self, query: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        kwargs = {}
        if self.config.database:
            kwargs["database"] = self.config.database
        with self.driver.session(**kwargs) as session:
            result = session.run(query, dict(params or {}))
            return [record.data() for record in result]

    def ping(self) -> bool:
        self.run("RETURN 1 AS ping")
        return True

    def __enter__(self) -> "Neo4jClient":
        self.ping()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
