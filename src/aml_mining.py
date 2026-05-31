from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelinePaths, load_neo4j_config
from .neo4j_client import Neo4jClient


WEIGHTS_WITH_GNN = {"boosting": 0.35, "gnn": 0.30, "trust": 0.35}
WEIGHTS_NO_GNN = {"boosting": 0.55, "trust": 0.45}
SUSPICIOUS_THRESHOLD = 0.55
MIN_CRITERIA = 2
MIN_FAN_TARGETS = 3
MIN_FAN_SOURCES = 3
MIN_INTERMEDIARIES = 2
MIN_BIPARTITE_SOURCES = 2
MIN_BIPARTITE_TARGETS = 2
MAX_CYCLE_LENGTH = 4
MIN_STACK_LENGTH = 3
MAX_STACK_LENGTH = 3
MOTIF_RESULT_LIMIT = 200
MOTIF_NAMES = (
    "fanout",
    "fanin",
    "cycle",
    "gather_scatter",
    "scatter_gather",
    "stack",
    "bipartite",
)
MOTIF_COLUMNS = {
    "fanout": ["source_id", "seed_ids", "num_targets", "target_ids", "total_amount", "tx_count"],
    "fanin": ["target_id", "seed_ids", "num_sources", "source_ids", "total_amount", "tx_count"],
    "cycle": ["start_node", "cycle_len", "node_chain", "amounts", "total_flow"],
    "gather_scatter": [
        "hub_id",
        "seed_ids",
        "num_sources",
        "source_ids",
        "num_targets",
        "target_ids",
        "incoming_amount",
        "outgoing_amount",
        "incoming_tx_count",
        "outgoing_tx_count",
        "out_in_ratio",
    ],
    "scatter_gather": [
        "source_id",
        "destination_id",
        "seed_groups",
        "num_mid",
        "intermediaries",
        "scatter_amount",
        "gather_amount",
        "gather_scatter_ratio",
    ],
    "stack": ["start_node", "end_node", "seed_ids", "stack_len", "node_chain", "amounts", "timestamps", "total_flow"],
    "bipartite": [
        "anchor_source_id",
        "seed_ids",
        "num_sources",
        "source_ids",
        "num_targets",
        "target_ids",
        "cross_tx_count",
        "cross_amount",
        "density_proxy",
    ],
    "transaction_evidence": [
        "source_id",
        "target_id",
        "amount",
        "timestamp",
        "payment_format",
        "is_laundering",
    ],
}


def load_model_outputs(paths: PipelinePaths, include_gnn: bool = True) -> tuple[pd.DataFrame, bool]:
    trust = pd.read_csv(paths.trust_output_path)
    boost = pd.read_csv(paths.boosting_output_path)
    if "account_id" in boost.columns:
        boost = boost.rename(columns={"account_id": "id"})

    df = trust.merge(boost[["id", "fraud_probability", "prediction"]], on="id", how="outer")
    has_gnn = include_gnn and paths.gnn_output_path.exists()
    if has_gnn:
        gnn = pd.read_csv(paths.gnn_output_path)
        if "account_id" in gnn.columns:
            gnn = gnn.rename(columns={"account_id": "id"})
        if "fraud_prob" in gnn.columns and "gnn_fraud_prob" not in gnn.columns:
            gnn = gnn.rename(columns={"fraud_prob": "gnn_fraud_prob"})
        if "prediction" in gnn.columns and "gnn_prediction" not in gnn.columns:
            gnn = gnn.rename(columns={"prediction": "gnn_prediction"})
        if "gnn_prediction" in gnn.columns:
            fraud_rate = pd.to_numeric(gnn["gnn_prediction"], errors="coerce").fillna(0).mean()
            if fraud_rate > 0.50:
                print(
                    f"[AML] Warning: GNN predicted fraud rate is {fraud_rate:.1%}. "
                    "Keeping GNN in the ensemble because GNN mode was requested."
                )
        cols = ["id", "gnn_fraud_prob"] + (["gnn_prediction"] if "gnn_prediction" in gnn.columns else [])
        df = df.merge(gnn[cols], on="id", how="outer")

    df["fraud_probability"] = pd.to_numeric(df["fraud_probability"], errors="coerce").fillna(0.0)
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce").fillna(0).astype(int)
    df["trust_score"] = pd.to_numeric(df.get("trust_score", 0.5), errors="coerce").fillna(0.5)
    if has_gnn:
        df["gnn_fraud_prob"] = pd.to_numeric(df["gnn_fraud_prob"], errors="coerce").fillna(0.0)
        if "gnn_prediction" in df.columns:
            df["gnn_prediction"] = pd.to_numeric(df["gnn_prediction"], errors="coerce").fillna(0).astype(int)
    return df, has_gnn


def compute_suspicious_score(df: pd.DataFrame, has_gnn: bool) -> pd.DataFrame:
    df = df.copy()
    has_trust = df["trust_score"].notna()
    if has_gnn:
        has_gnn_prob = df["gnn_fraud_prob"] > 0
        mask_all = has_trust & has_gnn_prob
        mask_bt = has_trust & ~has_gnn_prob
        mask_bg = ~has_trust & has_gnn_prob
        mask_b = ~has_trust & ~has_gnn_prob
        df.loc[mask_all, "suspicious_score"] = (
            WEIGHTS_WITH_GNN["boosting"] * df.loc[mask_all, "fraud_probability"]
            + WEIGHTS_WITH_GNN["gnn"] * df.loc[mask_all, "gnn_fraud_prob"]
            + WEIGHTS_WITH_GNN["trust"] * (1 - df.loc[mask_all, "trust_score"])
        )
        df.loc[mask_bt, "suspicious_score"] = (
            WEIGHTS_NO_GNN["boosting"] * df.loc[mask_bt, "fraud_probability"]
            + WEIGHTS_NO_GNN["trust"] * (1 - df.loc[mask_bt, "trust_score"])
        )
        df.loc[mask_bg, "suspicious_score"] = (
            0.55 * df.loc[mask_bg, "fraud_probability"] + 0.45 * df.loc[mask_bg, "gnn_fraud_prob"]
        )
        df.loc[mask_b, "suspicious_score"] = df.loc[mask_b, "fraud_probability"]
    else:
        df["suspicious_score"] = (
            WEIGHTS_NO_GNN["boosting"] * df["fraud_probability"]
            + WEIGHTS_NO_GNN["trust"] * (1 - df["trust_score"])
        )
    df["suspicious_score"] = pd.to_numeric(df["suspicious_score"], errors="coerce").fillna(0.0)
    return df


def identify_suspicious_nodes(df: pd.DataFrame, has_gnn: bool) -> pd.DataFrame:
    df = df.copy()
    c1 = df["suspicious_score"] >= SUSPICIOUS_THRESHOLD
    c2 = df["prediction"] == 1
    c3 = df.get("trust_level", pd.Series("", index=df.index)).eq("VERY_LOW")
    c4 = pd.to_numeric(df.get("anti_trustrank_norm", 0.0), errors="coerce").fillna(0.0) >= 0.7
    criteria = c1.astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int)
    if has_gnn:
        if "gnn_prediction" in df.columns:
            c5 = df["gnn_prediction"] == 1
        else:
            c5 = df["gnn_fraud_prob"] >= 0.5
        criteria += c5.astype(int)
    df["criteria_met"] = criteria
    df["is_suspicious"] = df["criteria_met"] >= MIN_CRITERIA
    df["risk_level"] = pd.cut(
        df["criteria_met"],
        bins=[-1, 1, 2, 3, 99],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
    ).astype(str)
    return df.sort_values("suspicious_score", ascending=False).reset_index(drop=True)


def _records_to_df(records: list[dict], columns: list[str] | None = None) -> pd.DataFrame:
    if records:
        return pd.DataFrame(records)
    return pd.DataFrame(columns=columns or [])


def _hashable_cell(value: object) -> object:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def _drop_duplicates_safe(df: pd.DataFrame) -> pd.DataFrame:
    try:
        return df.drop_duplicates()
    except TypeError:
        dedupe_keys = df.apply(lambda col: col.map(_hashable_cell))
        return df.loc[~dedupe_keys.duplicated()].reset_index(drop=True)


def detect_motifs_neo4j(suspicious_ids: list[str], limit_nodes: int = 300, batch_size: int = 30) -> dict[str, pd.DataFrame]:
    """
    Detect motifs for suspicious accounts with Neo4j.
    Processes accounts in batches to avoid memory exhaustion.
    
    Args:
        suspicious_ids: List of account IDs to check for motifs
        limit_nodes: Maximum number of accounts to process (default 300)
        batch_size: Number of accounts to process per Neo4j transaction (default 30)
    """
    ids = suspicious_ids[:limit_nodes]
    if not ids:
        return {}
    
    motifs: dict[str, pd.DataFrame] = {}
    
    # Split into batches to avoid Neo4j memory exhaustion
    num_batches = (len(ids) + batch_size - 1) // batch_size
    print(f"[AML] Processing {len(ids)} suspicious nodes in {num_batches} batches (batch_size={batch_size})")
    
    batch_motifs = {key: [] for key in [*MOTIF_NAMES, "transaction_evidence"]}
    
    for batch_idx in range(num_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(ids))
        batch_ids = ids[batch_start:batch_end]
        print(f"[AML] Processing batch {batch_idx + 1}/{num_batches} ({len(batch_ids)} accounts)...")
        
        try:
            batch_result = _detect_motifs_batch(batch_ids)
            for key, df in batch_result.items():
                if not df.empty:
                    batch_motifs[key].append(df)
        except Exception as e:
            print(f"[AML] Warning: Batch {batch_idx + 1} failed: {e}. Continuing with other batches...")
            continue
    
    # Combine batch results
    for key in batch_motifs:
        if batch_motifs[key]:
            motifs[key] = pd.concat(batch_motifs[key], ignore_index=True)
            # Remove duplicates and keep top results
            if not motifs[key].empty:
                motifs[key] = _drop_duplicates_safe(motifs[key]).head(MOTIF_RESULT_LIMIT)
    
    return motifs


def _detect_motifs_batch(batch_ids: list[str]) -> dict[str, pd.DataFrame]:
    """Process a single batch of suspicious accounts."""
    motifs: dict[str, pd.DataFrame] = {}
    with Neo4jClient(load_neo4j_config()) as conn:
        from .neo4j_features import detect_account_id_property

        id_property = detect_account_id_property(conn)
        prop = f"`{id_property}`"
        conn.run(f"CREATE INDEX account_id_lookup IF NOT EXISTS FOR (a:Account) ON (a.{prop})")
        common_params = {
            "ids": batch_ids,
            "minFanTargets": MIN_FAN_TARGETS,
            "minFanSources": MIN_FAN_SOURCES,
            "minMid": MIN_INTERMEDIARIES,
            "minBipartiteSources": MIN_BIPARTITE_SOURCES,
            "minBipartiteTargets": MIN_BIPARTITE_TARGETS,
            "limit": MOTIF_RESULT_LIMIT,
        }
        queries = {
            "fanout":
                f"""
                UNWIND $ids AS sid
                MATCH (seed:Account {{{prop}: sid}})
                MATCH (seed)-[:TRANSFER*0..1]-(a:Account)
                WITH DISTINCT a, collect(DISTINCT seed.{prop}) AS seed_ids
                MATCH (a)-[t:TRANSFER]->(b:Account)
                WITH a, seed_ids,
                     count(DISTINCT b) AS num_targets,
                     collect(DISTINCT b.{prop})[..20] AS target_ids,
                     sum(t.amount) AS total_amount,
                     count(t) AS tx_count
                WHERE num_targets >= $minFanTargets
                RETURN a.{prop} AS source_id,
                       seed_ids,
                       num_targets, target_ids, total_amount, tx_count
                ORDER BY num_targets DESC
                LIMIT $limit
                """,
            "fanin":
                f"""
                UNWIND $ids AS sid
                MATCH (seed:Account {{{prop}: sid}})
                MATCH (seed)-[:TRANSFER*0..1]-(a:Account)
                WITH DISTINCT a, collect(DISTINCT seed.{prop}) AS seed_ids
                MATCH (b:Account)-[t:TRANSFER]->(a)
                WITH a, seed_ids,
                     count(DISTINCT b) AS num_sources,
                     collect(DISTINCT b.{prop})[..20] AS source_ids,
                     sum(t.amount) AS total_amount,
                     count(t) AS tx_count
                WHERE num_sources >= $minFanSources
                RETURN a.{prop} AS target_id,
                       seed_ids,
                       num_sources, source_ids, total_amount, tx_count
                ORDER BY num_sources DESC
                LIMIT $limit
                """,
            "cycle":
                f"""
                UNWIND $ids AS sid
                MATCH path = (a:Account {{{prop}: sid}})-[:TRANSFER*2..{MAX_CYCLE_LENGTH}]->(a)
                WITH a, path, length(path) AS cycle_len,
                     [n IN nodes(path) | n.{prop}] AS node_chain,
                     [r IN relationships(path) | r.amount] AS amounts
                WITH a, path, cycle_len, node_chain, amounts,
                     nodes(path)[0..size(nodes(path))-1] AS unique_cycle_nodes
                WHERE all(i IN range(0, size(unique_cycle_nodes)-1)
                          WHERE single(j IN range(0, size(unique_cycle_nodes)-1)
                                       WHERE unique_cycle_nodes[j] = unique_cycle_nodes[i]))
                RETURN a.{prop} AS start_node, cycle_len, node_chain, amounts,
                       reduce(s=0.0, x IN amounts | s + coalesce(x, 0.0)) AS total_flow
                ORDER BY total_flow DESC
                LIMIT $limit
                """,
            "gather_scatter":
                f"""
                UNWIND $ids AS sid
                MATCH (seed:Account {{{prop}: sid}})
                MATCH (seed)-[:TRANSFER*0..1]-(hub:Account)
                WITH DISTINCT hub, collect(DISTINCT seed.{prop}) AS seed_ids
                OPTIONAL MATCH (src:Account)-[tin:TRANSFER]->(hub)
                WITH hub, seed_ids,
                     count(DISTINCT src) AS num_sources,
                     collect(DISTINCT src.{prop})[..20] AS source_ids,
                     sum(tin.amount) AS incoming_amount,
                     count(tin) AS incoming_tx_count
                OPTIONAL MATCH (hub)-[tout:TRANSFER]->(dst:Account)
                WITH hub, seed_ids, num_sources, source_ids, incoming_amount, incoming_tx_count,
                     count(DISTINCT dst) AS num_targets,
                     collect(DISTINCT dst.{prop})[..20] AS target_ids,
                     sum(tout.amount) AS outgoing_amount,
                     count(tout) AS outgoing_tx_count
                WHERE num_sources >= $minFanSources AND num_targets >= $minFanTargets
                RETURN hub.{prop} AS hub_id,
                       seed_ids,
                       num_sources, source_ids,
                       num_targets, target_ids,
                       incoming_amount, outgoing_amount,
                       incoming_tx_count, outgoing_tx_count,
                       CASE
                         WHEN incoming_amount IS NULL OR incoming_amount = 0 THEN NULL
                         ELSE outgoing_amount / incoming_amount
                       END AS out_in_ratio
                ORDER BY (num_sources + num_targets) DESC
                LIMIT $limit
                """,
            "scatter_gather":
                f"""
                UNWIND $ids AS sid
                MATCH (anchor:Account {{{prop}: sid}})
                WITH DISTINCT anchor, collect(DISTINCT anchor.{prop}) AS seed_ids
                CALL (anchor) {{
                    MATCH (anchor)-[t1:TRANSFER]->(mid:Account)-[t2:TRANSFER]->(dst:Account)
                    RETURN anchor AS src, mid, dst, t1, t2
                    UNION
                    MATCH (src:Account)-[t1:TRANSFER]->(anchor)-[t2:TRANSFER]->(dst:Account)
                    RETURN src, anchor AS mid, dst, t1, t2
                    UNION
                    MATCH (src:Account)-[t1:TRANSFER]->(mid:Account)-[t2:TRANSFER]->(anchor)
                    RETURN src, mid, anchor AS dst, t1, t2
                }}
                WITH src, mid, dst, t1, t2, seed_ids
                WHERE src <> dst AND src <> mid AND mid <> dst
                WITH src, dst,
                     collect(DISTINCT mid.{prop})[..20] AS intermediaries,
                     collect(DISTINCT seed_ids)[..20] AS seed_groups,
                     count(DISTINCT mid) AS num_mid,
                     sum(t1.amount) AS scatter_amount,
                     sum(t2.amount) AS gather_amount
                WHERE num_mid >= $minMid
                RETURN src.{prop} AS source_id,
                       dst.{prop} AS destination_id,
                       seed_groups,
                       num_mid, intermediaries, scatter_amount, gather_amount,
                       CASE
                         WHEN scatter_amount IS NULL OR scatter_amount = 0 THEN NULL
                         ELSE gather_amount / scatter_amount
                       END AS gather_scatter_ratio
                ORDER BY num_mid DESC
                LIMIT $limit
                """,
            "stack":
                f"""
                UNWIND $ids AS sid
                MATCH (seed:Account {{{prop}: sid}})
                MATCH (seed)-[:TRANSFER*0..1]-(start:Account)
                WITH DISTINCT start, collect(DISTINCT seed.{prop}) AS seed_ids
                MATCH path = (start)-[:TRANSFER*{MIN_STACK_LENGTH}..{MAX_STACK_LENGTH}]->(end_node:Account)
                WHERE start <> end_node
                  AND all(n IN nodes(path) WHERE single(m IN nodes(path) WHERE m = n))
                WITH start, end_node, path, length(path) AS stack_len,
                     seed_ids,
                     [n IN nodes(path) | n.{prop}] AS node_chain,
                     [r IN relationships(path) | r.amount] AS amounts,
                     [r IN relationships(path) | r.timestamp] AS timestamps
                RETURN start.{prop} AS start_node,
                       end_node.{prop} AS end_node,
                       seed_ids,
                       stack_len, node_chain, amounts, timestamps,
                       reduce(s=0.0, x IN amounts | s + coalesce(x, 0.0)) AS total_flow
                ORDER BY stack_len DESC, total_flow DESC
                LIMIT $limit
                """,
            "bipartite":
                f"""
                UNWIND $ids AS sid
                MATCH (seed:Account {{{prop}: sid}})
                MATCH (seed)-[:TRANSFER*0..1]-(left:Account)
                WITH DISTINCT left, collect(DISTINCT seed.{prop}) AS seed_ids
                MATCH (left)-[:TRANSFER]->(target:Account)<-[t:TRANSFER]-(source:Account)
                WHERE source <> target AND source <> left
                WITH left, seed_ids,
                     collect(DISTINCT source.{prop})[..30] + [left.{prop}] AS source_ids,
                     collect(DISTINCT target.{prop})[..30] AS target_ids,
                     count(DISTINCT source) + 1 AS num_sources,
                     count(DISTINCT target) AS num_targets,
                     count(t) AS cross_tx_count,
                     sum(t.amount) AS cross_amount
                WHERE num_sources >= $minBipartiteSources AND num_targets >= $minBipartiteTargets
                RETURN left.{prop} AS anchor_source_id,
                       seed_ids,
                       num_sources, source_ids,
                       num_targets, target_ids,
                       cross_tx_count, cross_amount,
                       toFloat(cross_tx_count) / toFloat(num_sources * num_targets) AS density_proxy
                ORDER BY density_proxy DESC, cross_tx_count DESC
                LIMIT $limit
                """,
        }
        for name, query in queries.items():
            motifs[name] = _records_to_df(conn.run(query, common_params), columns=MOTIF_COLUMNS.get(name))
            print(f"[AML] Motif {name}: {len(motifs[name])} rows")
        print("[AML] Extracting transaction evidence...")
        motifs["transaction_evidence"] = _records_to_df(
            _extract_transactions(conn, batch_ids, id_property=id_property),
            columns=MOTIF_COLUMNS["transaction_evidence"],
        )
        print(f"[AML] Transaction evidence: {len(motifs['transaction_evidence'])} rows")
    return motifs


def _extract_transactions(conn: Neo4jClient, ids: list[str], id_property: str) -> list[dict]:
    prop = f"`{id_property}`"
    return conn.run(
        f"""
        UNWIND $ids AS sid
        MATCH (seed:Account {{{prop}: sid}})
        MATCH (seed)-[t:TRANSFER]-(other:Account)
        WITH startNode(t) AS src, endNode(t) AS dst, t
        RETURN src.{prop} AS source_id,
               dst.{prop} AS target_id,
               t.amount AS amount,
               t.timestamp AS timestamp,
               t.payment_format AS payment_format,
               properties(t)["is_laundering"] AS is_laundering
        LIMIT 5000
        """,
        {"ids": ids},
    )


def load_mining_result_fallback(paths: PipelinePaths) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    mapping = {
        "classified_accounts": paths.mining_result_dir / "classified_fraud_accounts.csv",
        "cycles": paths.mining_result_dir / "suspicious_cycles.csv",
        "risk_scoring": paths.mining_result_dir / "final_risk_scoring.csv",
        "node_features": paths.mining_result_dir / "node_features.csv",
    }
    for name, path in mapping.items():
        if path.exists():
            result[name] = pd.read_csv(path)
    return result


def _build_offline_transaction_evidence(df: pd.DataFrame, fallback: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    if "classified_accounts" in fallback:
        cls = fallback["classified_accounts"].rename(columns={"Suspicious_Account": "id"})
        rows.append(cls.merge(df, on="id", how="left"))
    if "risk_scoring" in fallback:
        risk = fallback["risk_scoring"].rename(columns={"AccountID": "id"})
        rows.append(risk.merge(df, on="id", how="left"))
    if not rows:
        return pd.DataFrame()
    evidence = pd.concat(rows, ignore_index=True, sort=False)
    evidence["evidence_source"] = "mining-result"
    return evidence


def save_reports(
    paths: PipelinePaths,
    df: pd.DataFrame,
    has_gnn: bool,
    motifs: dict[str, pd.DataFrame] | None = None,
    fallback: dict[str, pd.DataFrame] | None = None,
) -> None:
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    suspicious = df[df["is_suspicious"]].copy()
    cols = [
        "id",
        "suspicious_score",
        "risk_level",
        "criteria_met",
        "fraud_probability",
        "prediction",
        "trust_score",
        "trust_level",
        "credit_score",
        "anti_trustrank_norm",
    ]
    if has_gnn:
        cols.extend(["gnn_fraud_prob", "gnn_prediction"])
    available = [col for col in cols if col in suspicious.columns]
    suspicious[available].to_csv(paths.results_dir / "suspicious_nodes.csv", index=False)
    df[[col for col in cols if col in df.columns]].to_csv(paths.results_dir / "all_scores.csv", index=False)

    motif_counts = {name: 0 for name in MOTIF_NAMES}
    for name, data in (motifs or {}).items():
        if data is None:
            continue
        if name == "transaction_evidence":
            data.to_csv(paths.results_dir / "transaction_evidence.csv", index=False)
            motif_counts[name] = int(len(data))
            continue
        if name in MOTIF_NAMES:
            data.to_csv(paths.results_dir / f"motif_{name}.csv", index=False)
            motif_counts[name] = int(len(data))

    if "transaction_evidence" not in (motifs or {}):
        evidence = _build_offline_transaction_evidence(df, fallback or {})
        if not evidence.empty:
            evidence.to_csv(paths.results_dir / "transaction_evidence.csv", index=False)
            motif_counts["offline_evidence"] = int(len(evidence))

    summary = {
        "accounts_scored": int(len(df)),
        "suspicious_nodes": int(len(suspicious)),
        "critical_nodes": int((df["risk_level"] == "CRITICAL").sum()),
        "high_nodes": int((df["risk_level"] == "HIGH").sum()),
        "has_gnn": bool(has_gnn),
        "motif_counts": motif_counts,
        "top_suspicious": suspicious[available].head(10).to_dict("records"),
    }
    (paths.results_dir / "demo_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[AML] Saved reports to: {paths.results_dir}")


def run_aml_analysis(
    paths: PipelinePaths,
    use_neo4j: bool = True,
    limit_motif_nodes: int = 300,
    include_gnn: bool = True,
) -> pd.DataFrame:
    print("[AML] Loading model outputs...")
    df, has_gnn = load_model_outputs(paths, include_gnn=include_gnn)
    df = compute_suspicious_score(df, has_gnn)
    df = identify_suspicious_nodes(df, has_gnn)
    suspicious_ids = df.loc[df["is_suspicious"], "id"].astype(str).tolist()
    print(f"[AML] Suspicious nodes: {len(suspicious_ids):,}/{len(df):,}")

    motifs = {}
    fallback = {}
    if use_neo4j and suspicious_ids:
        try:
            motifs = detect_motifs_neo4j(suspicious_ids, limit_nodes=limit_motif_nodes)
        except Exception as exc:
            print(f"[AML] Neo4j motif detection unavailable ({exc}). Using mining-result fallback.")
            fallback = load_mining_result_fallback(paths)
    else:
        fallback = load_mining_result_fallback(paths)

    save_reports(paths, df, has_gnn=has_gnn, motifs=motifs, fallback=fallback)
    return df
