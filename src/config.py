from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):  # type: ignore[no-redef]
        return False


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str | None = None


@dataclass(frozen=True)
class PipelinePaths:
    root: Path = ROOT_DIR
    model_dir: Path = ROOT_DIR / "model"
    boosting_model_dir: Path = ROOT_DIR / "model" / "output model Boosting"
    gnn_model_path: Path = ROOT_DIR / "model" / "gnn_model.pkl"
    mining_result_dir: Path = ROOT_DIR / "mining-result"
    output_dir: Path = ROOT_DIR / "output"

    @property
    def cached_nodes_path(self) -> Path:
        return self.boosting_model_dir / "cached_nodes_df.pkl"

    @property
    def cached_rels_path(self) -> Path:
        return self.boosting_model_dir / "cached_rels_features.pkl"

    @property
    def boosting_model_path(self) -> Path:
        return self.boosting_model_dir / "ensemble_models.pkl"

    @property
    def boosting_cached_output_path(self) -> Path:
        return self.boosting_model_dir / "final_output.csv"

    @property
    def trust_output_path(self) -> Path:
        return self.output_dir / "trust_scores_output.csv"

    @property
    def boosting_output_path(self) -> Path:
        return self.output_dir / "boosting_predictions.csv"

    @property
    def gnn_output_path(self) -> Path:
        return self.output_dir / "gnn_predictions.csv"

    @property
    def results_dir(self) -> Path:
        return self.output_dir / "demo_results"

    @property
    def neo4j_nodes_path(self) -> Path:
        return self.output_dir / "neo4j_account_features.csv"


def load_neo4j_config(root: Path = ROOT_DIR) -> Neo4jConfig:
    load_dotenv(root / ".env")
    return Neo4jConfig(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        user=os.getenv("NEO4J_USER", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", ""),
        database=os.getenv("NEO4J_DATABASE") or None,
    )


def ensure_output_dirs(paths: PipelinePaths) -> None:
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
