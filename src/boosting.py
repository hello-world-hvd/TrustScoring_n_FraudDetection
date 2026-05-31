from __future__ import annotations

import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import PipelinePaths


def _build_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "community_id" in df.columns:
        df["community_id"] = LabelEncoder().fit_transform(df["community_id"].astype(str))
    if "trust_level" in df.columns:
        order = {"VERY_LOW": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "VERY_HIGH": 4}
        df["trust_level_encoded"] = df["trust_level"].map(order).fillna(-1).astype(int)
    if "credit_level" in df.columns:
        order = {"Very Poor": 0, "Poor": 1, "Fair": 2, "Good": 3, "Excellent": 4}
        df["credit_level_encoded"] = df["credit_level"].map(order).fillna(-1).astype(int)
    for col in ["trust_score", "trustrank", "pagerank", "anti_trustrank", "simrank"]:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)
    return df


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tx_ratio"] = df["total_sent"] / (df["total_received"] + 1)
    df["avg_amount_per_day"] = df["total_sent"] / (df.get("active_days", 1) + 1)
    if "avg_tx_amount" in df.columns:
        df["z_score_amount"] = (
            (df["avg_tx_amount"] - df["avg_tx_amount"].mean())
            / (df["avg_tx_amount"].std() + 1e-5)
        )
    if "trust_score" in df.columns and "out_degree" in df.columns:
        df["trust_x_out_degree"] = df["trust_score"] * df["out_degree"]
    if "anti_trustrank" in df.columns and "pagerank" in df.columns:
        df["risk_density"] = df["anti_trustrank"] / (df["pagerank"] + 1e-8)
    if "out_degree" in df.columns and "in_degree" in df.columns:
        df["degree_ratio"] = df["out_degree"] / (df["in_degree"] + 1)
    if "total_sent" in df.columns and "out_degree" in df.columns:
        df["avg_sent_per_tx"] = df["total_sent"] / (df["out_degree"] + 1)
    if "total_received" in df.columns and "in_degree" in df.columns:
        df["avg_recv_per_tx"] = df["total_received"] / (df["in_degree"] + 1)
    if "total_sent" in df.columns and "total_received" in df.columns:
        df["net_flow"] = df["total_sent"] - df["total_received"]
        df["net_flow_ratio"] = df["net_flow"] / (df["total_sent"] + df["total_received"] + 1)
    if "unique_receivers" in df.columns and "unique_senders" in df.columns:
        df["scatter_score"] = df["unique_receivers"] / (df["unique_senders"] + 1)
    return df


def _prepare_x(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=["account_id", "node_id", "label", "bank_id"], errors="ignore")
    X = X.select_dtypes(include=["int64", "float64", "float32", "int32"]).copy()
    for col in X.select_dtypes(include=["float64"]).columns:
        X[col] = X[col].astype("float32")
    for col in X.select_dtypes(include=["int64"]).columns:
        X[col] = X[col].astype("int32")
    X.columns = [str(col) for col in X.columns]
    return X


def _align_x_to_model(X: pd.DataFrame, models: list) -> pd.DataFrame:
    feature_names = None
    for model in models:
        if hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
            break
        booster = getattr(model, "booster_", None)
        if booster is not None:
            try:
                feature_names = list(booster.feature_name())
                break
            except Exception:
                pass
    if not feature_names:
        return X

    aligned = X.copy()
    for col in feature_names:
        if col not in aligned.columns:
            aligned[col] = 0
    aligned = aligned[feature_names]
    aligned.columns = [str(col) for col in aligned.columns]
    return aligned


def _normalize_cached_output(path: str | bytes | "PathLike[str]", output_path: str | bytes | "PathLike[str]") -> pd.DataFrame:
    df = pd.read_csv(path)
    if "account_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "account_id"})
    if "fraud_probability" not in df.columns:
        raise ValueError(f"Boosting output must contain fraud_probability: {path}")
    if "prediction" not in df.columns:
        df["prediction"] = (df["fraud_probability"] >= 0.5).astype(int)
    df[["account_id", "fraud_probability", "prediction"]].to_csv(output_path, index=False)
    return df[["account_id", "fraud_probability", "prediction"]]


def run_boosting(paths: PipelinePaths, recompute: bool = False, use_neo4j_features: bool = False) -> pd.DataFrame:
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    if not recompute and not use_neo4j_features:
        source = paths.boosting_cached_output_path
        if not source.exists():
            source = paths.boosting_output_path
        if source.exists():
            print(f"[Boosting] Using cached predictions: {source}")
            if source.resolve() != paths.boosting_output_path.resolve():
                shutil.copyfile(source, paths.boosting_output_path)
            return _normalize_cached_output(paths.boosting_output_path, paths.boosting_output_path)

    source_path = paths.neo4j_nodes_path if use_neo4j_features and paths.neo4j_nodes_path.exists() else paths.cached_nodes_path
    source_name = "Neo4j exported features" if source_path == paths.neo4j_nodes_path else "cached features"
    print(f"[Boosting] Recomputing predictions from {source_name} and ensemble model...")
    if not source_path.exists():
        raise FileNotFoundError(f"Missing cached nodes: {paths.cached_nodes_path}")
    if not paths.boosting_model_path.exists():
        raise FileNotFoundError(f"Missing boosting model: {paths.boosting_model_path}")

    if source_path.suffix.lower() == ".csv":
        df = pd.read_csv(source_path)
    else:
        df = joblib.load(source_path)
    if "account_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "account_id"})
    df["account_id"] = df["account_id"].astype(str).str.strip()
    df = _build_graph_features(df)

    if not use_neo4j_features and paths.cached_rels_path.exists():
        rels = joblib.load(paths.cached_rels_path)
        df = df.merge(rels, on="node_id", how="left").fillna(0)

    df = _feature_engineering(df)
    X = _prepare_x(df)
    artifact = joblib.load(paths.boosting_model_path)
    lgb_models = artifact["lgb_models"]
    rf_models = artifact["rf_models"]
    threshold = float(artifact["threshold"])
    X = _align_x_to_model(X, [*lgb_models, *rf_models])

    lgb_probs = np.mean([model.predict_proba(X)[:, 1] for model in lgb_models], axis=0)
    rf_probs = np.mean([model.predict_proba(X)[:, 1] for model in rf_models], axis=0)
    probabilities = (lgb_probs + rf_probs) / 2
    result = pd.DataFrame(
        {
            "account_id": df["account_id"].values,
            "fraud_probability": probabilities,
            "prediction": (probabilities > threshold).astype(int),
        }
    )
    result.to_csv(paths.boosting_output_path, index=False)
    print(f"[Boosting] Saved: {paths.boosting_output_path} ({len(result):,} rows)")
    return result
