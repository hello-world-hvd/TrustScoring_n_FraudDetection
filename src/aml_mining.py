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


def _records_to_df(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records) if records else pd.DataFrame()


def detect_motifs_neo4j(suspicious_ids: list[str], limit_nodes: int = 300) -> dict[str, pd.DataFrame]:
    ids = suspicious_ids[:limit_nodes]
    if not ids:
        return {}
    motifs: dict[str, pd.DataFrame] = {}
    with Neo4jClient(load_neo4j_config()) as conn:
        from .neo4j_features import detect_account_id_property

        id_property = detect_account_id_property(conn)
        prop = f"`{id_property}`"
        conn.run(f"CREATE INDEX account_id_lookup IF NOT EXISTS FOR (a:Account) ON (a.{prop})")
        queries = {
            "fanout": (
                f"""
                UNWIND $ids AS sid
                MATCH (a:Account {{{prop}: sid}})-[t:TRANSFER]->(b:Account)
                WITH a, count(DISTINCT b) AS num_targets, collect(DISTINCT b.{prop})[..20] AS target_ids,
                     sum(t.amount) AS total_amount, count(t) AS tx_count
                WHERE num_targets >= 5
                RETURN a.{prop} AS source_id, num_targets, target_ids, total_amount, tx_count
                ORDER BY num_targets DESC
                """,
                {},
            ),
            "fanin": (
                f"""
                UNWIND $ids AS sid
                MATCH (b:Account)-[t:TRANSFER]->(a:Account {{{prop}: sid}})
                WITH a, count(DISTINCT b) AS num_sources, collect(DISTINCT b.{prop})[..20] AS source_ids,
                     sum(t.amount) AS total_amount, count(t) AS tx_count
                WHERE num_sources >= 5
                RETURN a.{prop} AS target_id, num_sources, source_ids, total_amount, tx_count
                ORDER BY num_sources DESC
                """,
                {},
            ),
            "cycle": (
                f"""
                UNWIND $ids AS sid
                MATCH path = (a:Account {{{prop}: sid}})-[:TRANSFER*2..3]->(a)
                WITH a, path, length(path) AS cycle_len,
                     [n IN nodes(path) | n.{prop}] AS node_chain,
                     [r IN relationships(path) | r.amount] AS amounts
                RETURN a.{prop} AS start_node, cycle_len, node_chain, amounts,
                       reduce(s=0.0, x IN amounts | s + x) AS total_flow
                ORDER BY total_flow DESC LIMIT 500
                """,
                {},
            ),
            "scatter_gather": (
                f"""
                UNWIND $ids AS sid
                MATCH (src:Account {{{prop}: sid}})-[t1:TRANSFER]->(mid:Account)-[t2:TRANSFER]->(dst:Account)
                WHERE src <> dst AND src <> mid AND mid <> dst
                WITH src, dst, collect(DISTINCT mid.{prop})[..20] AS intermediaries,
                     count(DISTINCT mid) AS num_mid, sum(t1.amount) AS scatter_amount, sum(t2.amount) AS gather_amount
                WHERE num_mid >= 3
                RETURN src.{prop} AS source, dst.{prop} AS destination, num_mid, intermediaries, scatter_amount, gather_amount
                ORDER BY num_mid DESC LIMIT 300
                """,
                {},
            ),
        }
        for name, (query, extra) in queries.items():
            motifs[name] = _records_to_df(conn.run(query, {"ids": ids, **extra}))
        motifs["transactions"] = _records_to_df(_extract_transactions(conn, ids, id_property=id_property))
    return motifs


def _extract_transactions(conn: Neo4jClient, ids: list[str], id_property: str) -> list[dict]:
    prop = f"`{id_property}`"
    return conn.run(
        f"""
        UNWIND $ids AS sid
        MATCH (src:Account {{{prop}: sid}})-[t:TRANSFER]->(dst:Account)
        RETURN src.{prop} AS source_id,
               dst.{prop} AS target_id,
               t.amount AS amount,
               t.timestamp AS timestamp,
               t.payment_format AS payment_format,
               t.is_laundering AS is_laundering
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

    motif_counts = {}
    for name, data in (motifs or {}).items():
        if data is not None and not data.empty:
            data.to_csv(paths.results_dir / f"motif_{name}.csv", index=False)
            motif_counts[name] = int(len(data))

    if "transactions" not in (motifs or {}):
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
