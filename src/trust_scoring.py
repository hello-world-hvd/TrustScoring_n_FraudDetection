from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelinePaths, load_neo4j_config
from .neo4j_client import Neo4jClient


GRAPH_NAME = "aml_graph"
TRUST_SCORE_WEIGHTS = {
    "trustrank_w": 0.00,
    "pagerank_w": 0.20,
    "anti_trustrank_w": 0.80,
}
CREDIT_SCORE_MIN = 300
CREDIT_SCORE_MAX = 900


def _percentile_normalize(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    min_value = series.min()
    output = pd.Series(0.0, index=series.index)
    mask = series > min_value
    if mask.any():
        output[mask] = series[mask].rank(pct=True, method="min")
    return output


def _hybrid_normalize(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    return np.log1p(series.clip(lower=0)).rank(pct=True)


def compute_trust_score(
    df_pagerank: pd.DataFrame,
    df_trustrank: pd.DataFrame,
    df_anti_trustrank: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    weights = weights or TRUST_SCORE_WEIGHTS

    df = df_trustrank[["id", "trustrank", "label"]].copy()
    df = df.merge(df_pagerank[["id", "pagerank"]], on="id", how="left")
    df = df.merge(df_anti_trustrank[["id", "anti_trustrank"]], on="id", how="left")

    for col in ["trustrank", "pagerank", "anti_trustrank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["pagerank_norm"] = _hybrid_normalize(df["pagerank"])
    df["trustrank_norm"] = _percentile_normalize(df["trustrank"])
    df["anti_trustrank_norm"] = _percentile_normalize(df["anti_trustrank"])

    df["trust_score_raw"] = (
        weights["trustrank_w"] * df["trustrank_norm"]
        - weights["pagerank_w"] * df["pagerank_norm"]
        - weights["anti_trustrank_w"] * df["anti_trustrank_norm"]
    )
    raw = df["trust_score_raw"]
    df["trust_score"] = (raw - raw.min()) / (raw.max() - raw.min()) if raw.max() > raw.min() else 0.5
    df["credit_score"] = (
        CREDIT_SCORE_MIN + df["trust_score"] * (CREDIT_SCORE_MAX - CREDIT_SCORE_MIN)
    ).round(0).astype(int)

    p25 = df["trust_score"].quantile(0.25)
    p50 = df["trust_score"].quantile(0.50)
    p75 = df["trust_score"].quantile(0.75)
    df["trust_level"] = np.select(
        [df["trust_score"] >= p75, df["trust_score"] >= p50, df["trust_score"] >= p25],
        ["HIGH", "MEDIUM", "LOW"],
        default="VERY_LOW",
    )
    df["credit_level"] = df["credit_score"].apply(
        lambda cs: "Excellent"
        if cs >= 750
        else "Good"
        if cs >= 650
        else "Fair"
        if cs >= 550
        else "Poor"
        if cs >= 450
        else "Very Poor"
    )
    return df.sort_values("credit_score", ascending=False).reset_index(drop=True)


def load_cached_trust_scores(paths: PipelinePaths) -> pd.DataFrame:
    import joblib

    if not paths.cached_nodes_path.exists():
        raise FileNotFoundError(f"Missing cached node features: {paths.cached_nodes_path}")

    print(f"[Trust] Loading cached trust fields: {paths.cached_nodes_path}")
    nodes = joblib.load(paths.cached_nodes_path)
    columns = [
        "account_id",
        "label",
        "pagerank",
        "trustrank",
        "anti_trustrank",
        "trust_score",
        "credit_score",
        "trust_level",
        "credit_level",
        "community_id",
        "in_degree",
        "out_degree",
        "total_sent",
        "total_received",
        "unique_senders",
        "unique_receivers",
    ]
    available = [col for col in columns if col in nodes.columns]
    df = nodes[available].copy().rename(columns={"account_id": "id"})
    for col in ["pagerank", "trustrank", "anti_trustrank", "trust_score"]:
        if col not in df.columns:
            df[col] = 0.0
    if "credit_score" not in df.columns:
        df["credit_score"] = (CREDIT_SCORE_MIN + df["trust_score"] * 600).round().astype(int)
    if "trust_level" not in df.columns:
        df["trust_level"] = pd.cut(
            df["trust_score"],
            bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
            labels=["VERY_LOW", "LOW", "MEDIUM", "HIGH"],
        ).astype(str)
    df["pagerank_norm"] = _hybrid_normalize(df["pagerank"])
    df["trustrank_norm"] = _percentile_normalize(df["trustrank"])
    df["anti_trustrank_norm"] = _percentile_normalize(df["anti_trustrank"])
    return df


def _update_labels(conn: Neo4jClient, batch_size: int = 10000) -> None:
    print("[Trust] Updating Account.label from laundering transfers...")
    update_query = """
        MATCH (src:Account)-[r:TRANSFER]->(dst:Account)
        WHERE r.is_laundering = 1 AND id(r) > $last_rel_id
        WITH src, dst, r
        ORDER BY id(r)
        LIMIT $batch_size
        SET src.label = 1, dst.label = 1
        RETURN count(r) AS processed, coalesce(max(id(r)), $last_rel_id) AS next_last_rel_id
    """
    last_rel_id = -1
    total = 0
    while True:
        records = conn.run(update_query, {"batch_size": batch_size, "last_rel_id": last_rel_id})
        processed = records[0]["processed"] if records else 0
        if not processed:
            break
        total += processed
        last_rel_id = records[0]["next_last_rel_id"]
        print(f"  processed relationships: {total:,}")

    normal = conn.run("""
        MATCH (a:Account)
        WHERE a.label IS NULL
        SET a.label = 0
        RETURN count(a) AS updated
    """)
    print(f"  normal labels filled: {normal[0]['updated'] if normal else 0:,}")


def _create_projection(conn: Neo4jClient, graph_name: str = GRAPH_NAME) -> None:
    exists = conn.run("CALL gds.graph.exists($graphName) YIELD exists RETURN exists", {"graphName": graph_name})
    if exists and exists[0]["exists"]:
        conn.run("CALL gds.graph.drop($graphName) YIELD graphName", {"graphName": graph_name})
    result = conn.run(
        """
        CALL gds.graph.project(
            $graphName,
            { Account: { properties: ['label'] } },
            { TRANSFER: { orientation: 'NATURAL', properties: { amount: { defaultValue: 1.0 } } } }
        )
        YIELD graphName, nodeCount, relationshipCount
        RETURN graphName, nodeCount, relationshipCount
        """,
        {"graphName": graph_name},
    )
    if result:
        row = result[0]
        print(f"[Trust] Projection {row['graphName']}: {row['nodeCount']:,} nodes, {row['relationshipCount']:,} rels")


def _run_pagerank(conn: Neo4jClient, id_property: str, graph_name: str = GRAPH_NAME) -> pd.DataFrame:
    print("[Trust] Running PageRank...")
    conn.run(
        """
        CALL gds.pageRank.write(
            $graphName,
            {
                maxIterations: 300,
                dampingFactor: 0.85,
                tolerance: 1e-7,
                relationshipWeightProperty: 'amount',
                writeProperty: 'pagerank'
            }
        )
        YIELD nodePropertiesWritten
        RETURN nodePropertiesWritten
        """,
        {"graphName": graph_name},
    )
    return pd.DataFrame(
        conn.run(
            "MATCH (a:Account) RETURN a[$id_property] AS id, a.pagerank AS pagerank, a.label AS label",
            {"id_property": id_property},
        )
    )


def _sample_seed_ids(
    conn: Neo4jClient,
    label: int,
    max_count: int,
    id_property: str,
    clean_only: bool = False,
) -> list[str]:
    if clean_only:
        query = """
            MATCH (a:Account {label: 0})
            WHERE NOT EXISTS { MATCH (a)-[:TRANSFER]-(fraud:Account {label: 1}) }
            RETURN a[$id_property] AS id
        """
        records = conn.run(query, {"id_property": id_property})
        if len(records) < max_count // 2:
            records = conn.run(
                "MATCH (a:Account {label: 0}) RETURN a[$id_property] AS id",
                {"id_property": id_property},
            )
    else:
        records = conn.run(
            "MATCH (a:Account {label: $label}) RETURN a[$id_property] AS id",
            {"label": label, "id_property": id_property},
        )

    ids = [row["id"] for row in records]
    return random.sample(ids, min(max_count, len(ids))) if ids else []


def _run_personalized_pagerank(
    conn: Neo4jClient,
    seed_ids: list[str],
    write_property: str,
    id_property: str,
    graph_name: str = GRAPH_NAME,
) -> pd.DataFrame:
    if not seed_ids:
        records = conn.run(
            "MATCH (a:Account) RETURN a[$id_property] AS id, a.label AS label",
            {"id_property": id_property},
        )
        df = pd.DataFrame(records)
        df[write_property] = 0.0
        return df
    conn.run(
        f"""
        MATCH (a:Account)
        WHERE a[$id_property] IN $ids
        WITH collect(a) AS sources
        CALL gds.pageRank.write(
            $graphName,
            {{
                maxIterations: 100,
                dampingFactor: 0.85,
                tolerance: 1e-6,
                sourceNodes: sources,
                writeProperty: '{write_property}'
            }}
        )
        YIELD nodePropertiesWritten
        RETURN nodePropertiesWritten
        """,
        {"graphName": graph_name, "ids": seed_ids, "id_property": id_property},
    )
    return pd.DataFrame(
        conn.run(
            f"MATCH (a:Account) RETURN a[$id_property] AS id, a.{write_property} AS {write_property}, a.label AS label",
            {"id_property": id_property},
        )
    )


def run_trust_scoring(
    paths: PipelinePaths,
    use_neo4j: bool = True,
    fallback_to_cache: bool = True,
) -> pd.DataFrame:
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    if use_neo4j:
        try:
            t0 = time.time()
            with Neo4jClient(load_neo4j_config(paths.root)) as conn:
                from .neo4j_features import detect_account_id_property, export_account_features, load_neo4j_feature_trust_scores

                id_property = detect_account_id_property(conn)
                print(f"[Trust] Using Account id property: {id_property}")
                _update_labels(conn)
                _create_projection(conn)
                df_pr = _run_pagerank(conn, id_property=id_property)
                print("[Trust] Running TrustRank...")
                tr_seeds = _sample_seed_ids(conn, label=0, max_count=5000, id_property=id_property, clean_only=True)
                df_tr = _run_personalized_pagerank(conn, tr_seeds, "trustrank", id_property=id_property)
                print("[Trust] Running Anti-TrustRank...")
                atr_seeds = _sample_seed_ids(conn, label=1, max_count=5000, id_property=id_property)
                df_atr = _run_personalized_pagerank(conn, atr_seeds, "anti_trustrank", id_property=id_property)

                df = compute_trust_score(df_pr, df_tr, df_atr)
                _write_trust_scores_to_neo4j(conn, df, id_property=id_property)
                export_account_features(paths)
            print(f"[Trust] Neo4j scoring completed in {time.time() - t0:.1f}s")
        except Exception as exc:
            if not fallback_to_cache:
                raise
            print(f"[Trust] Neo4j scoring unavailable ({exc}). Falling back to Neo4j exported/base node scores.")
            try:
                from .neo4j_features import export_account_features, load_neo4j_feature_trust_scores

                export_account_features(paths)
                df = load_neo4j_feature_trust_scores(paths)
            except Exception as fallback_exc:
                print(f"[Trust] Neo4j fallback unavailable ({fallback_exc}). Falling back to old cached node scores.")
                df = load_cached_trust_scores(paths)
    else:
        df = load_cached_trust_scores(paths)

    df.to_csv(paths.trust_output_path, index=False)
    print(f"[Trust] Saved: {paths.trust_output_path} ({len(df):,} rows)")
    return df


def _write_trust_scores_to_neo4j(
    conn: Neo4jClient,
    df: pd.DataFrame,
    id_property: str,
    batch_size: int = 5000,
) -> None:
    cols = [
        "id",
        "trust_score",
        "credit_score",
        "trust_level",
        "credit_level",
        "pagerank_norm",
        "trustrank_norm",
        "anti_trustrank_norm",
    ]
    available = [col for col in cols if col in df.columns]
    rows = df[available].to_dict("records")
    query = """
        UNWIND $rows AS row
        MATCH (a:Account)
        WHERE a[$id_property] = row.id
        SET a.trust_score = row.trust_score,
            a.credit_score = row.credit_score,
            a.trust_level = row.trust_level,
            a.credit_level = row.credit_level,
            a.pagerank_norm = row.pagerank_norm,
            a.trustrank_norm = row.trustrank_norm,
            a.anti_trustrank_norm = row.anti_trustrank_norm
    """
    for start in range(0, len(rows), batch_size):
        conn.run(query, {"rows": rows[start : start + batch_size], "id_property": id_property})
