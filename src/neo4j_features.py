from __future__ import annotations

import pandas as pd

from .config import PipelinePaths, load_neo4j_config
from .neo4j_client import Neo4jClient
from .trust_scoring import CREDIT_SCORE_MAX, CREDIT_SCORE_MIN, _hybrid_normalize, _percentile_normalize


ID_PROPERTY_CANDIDATES = ("account_id", "id", "AccountID")


def detect_account_id_property(conn: Neo4jClient) -> str:
    records = conn.run("MATCH (a:Account) RETURN keys(a) AS keys LIMIT 1")
    if not records:
        raise ValueError("Neo4j does not contain any :Account node.")
    keys = set(records[0]["keys"])
    for candidate in ID_PROPERTY_CANDIDATES:
        if candidate in keys:
            return candidate
    raise ValueError(f"Cannot find account id property. Available Account keys: {sorted(keys)}")


def export_account_features(paths: PipelinePaths) -> pd.DataFrame:
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    with Neo4jClient(load_neo4j_config(paths.root)) as conn:
        id_property = detect_account_id_property(conn)
        print(f"[Neo4j] Exporting Account features using id property: {id_property}")
        query = """
            MATCH (a:Account)
            RETURN
                a[$id_property] AS account_id,
                a[$id_property] AS id,
                elementId(a) AS node_id,
                a.label AS label,
                a.bank_id AS bank_id,
                a.entity_id AS entity_id,
                a.avg_tx_amount AS avg_tx_amount,
                a.avg_time_gap AS avg_time_gap,
                a.avg_tx_per_day AS avg_tx_per_day,
                a.in_degree AS in_degree,
                a.out_degree AS out_degree,
                a.total_sent AS total_sent,
                a.total_received AS total_received,
                a.unique_senders AS unique_senders,
                a.unique_receivers AS unique_receivers,
                a.pagerank AS pagerank,
                a.trustrank AS trustrank,
                a.anti_trustrank AS anti_trustrank,
                a.trust_score AS trust_score,
                a.credit_score AS credit_score,
                a.trust_level AS trust_level,
                a.credit_level AS credit_level,
                a.community_id AS community_id
        """
        df = pd.DataFrame(conn.run(query, {"id_property": id_property}))

    if df.empty:
        raise ValueError("Neo4j Account export returned 0 rows.")

    numeric_cols = [
        "label",
        "avg_tx_amount",
        "avg_time_gap",
        "avg_tx_per_day",
        "in_degree",
        "out_degree",
        "total_sent",
        "total_received",
        "unique_senders",
        "unique_receivers",
        "pagerank",
        "trustrank",
        "anti_trustrank",
        "trust_score",
        "credit_score",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "label" in df.columns:
        df["label"] = df["label"].fillna(0).astype(int)
    df["account_id"] = df["account_id"].astype(str)
    df["id"] = df["id"].astype(str)

    df.to_csv(paths.neo4j_nodes_path, index=False)
    print(f"[Neo4j] Saved: {paths.neo4j_nodes_path} ({len(df):,} rows)")
    return df


def load_neo4j_feature_trust_scores(paths: PipelinePaths) -> pd.DataFrame:
    if paths.neo4j_nodes_path.exists():
        df = pd.read_csv(paths.neo4j_nodes_path)
    else:
        df = export_account_features(paths)

    if "id" not in df.columns:
        df = df.rename(columns={"account_id": "id"})
    for col in ["pagerank", "trustrank", "anti_trustrank", "trust_score"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if df["trust_score"].eq(0).all() and not df["pagerank"].eq(0).all():
        tmp = pd.DataFrame(
            {
                "id": df["id"],
                "label": df.get("label", 0),
                "pagerank": df["pagerank"],
                "trustrank": df["trustrank"],
                "anti_trustrank": df["anti_trustrank"],
            }
        )
        tmp["pagerank_norm"] = _hybrid_normalize(tmp["pagerank"])
        tmp["trustrank_norm"] = _percentile_normalize(tmp["trustrank"])
        tmp["anti_trustrank_norm"] = _percentile_normalize(tmp["anti_trustrank"])
        raw = -0.2 * tmp["pagerank_norm"] - 0.8 * tmp["anti_trustrank_norm"]
        tmp["trust_score"] = (raw - raw.min()) / (raw.max() - raw.min()) if raw.max() > raw.min() else 0.5
        df["trust_score"] = tmp["trust_score"]

    if "credit_score" not in df.columns or df["credit_score"].isna().all():
        df["credit_score"] = (
            CREDIT_SCORE_MIN + df["trust_score"] * (CREDIT_SCORE_MAX - CREDIT_SCORE_MIN)
        ).round().astype(int)
    else:
        df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce").fillna(0)
        missing_credit = df["credit_score"].eq(0)
        df.loc[missing_credit, "credit_score"] = (
            CREDIT_SCORE_MIN + df.loc[missing_credit, "trust_score"] * (CREDIT_SCORE_MAX - CREDIT_SCORE_MIN)
        ).round()
        df["credit_score"] = df["credit_score"].astype(int)

    if "trust_level" not in df.columns or df["trust_level"].isna().all():
        df["trust_level"] = pd.cut(
            df["trust_score"],
            bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
            labels=["VERY_LOW", "LOW", "MEDIUM", "HIGH"],
        ).astype(str)
    if "credit_level" not in df.columns or df["credit_level"].isna().all():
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

    df["pagerank_norm"] = _hybrid_normalize(df["pagerank"])
    df["trustrank_norm"] = _percentile_normalize(df["trustrank"])
    df["anti_trustrank_norm"] = _percentile_normalize(df["anti_trustrank"])
    keep = [
        "id",
        "label",
        "pagerank",
        "trustrank",
        "anti_trustrank",
        "trust_score",
        "credit_score",
        "trust_level",
        "credit_level",
        "pagerank_norm",
        "trustrank_norm",
        "anti_trustrank_norm",
        "community_id",
        "in_degree",
        "out_degree",
        "total_sent",
        "total_received",
        "unique_senders",
        "unique_receivers",
    ]
    return df[[col for col in keep if col in df.columns]]
