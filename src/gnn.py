from __future__ import annotations

import pickle
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PipelinePaths

warnings.filterwarnings("ignore")

try:
    from torch_geometric.nn import GATConv, SAGEConv

    HAS_PYG = True
except Exception:
    HAS_PYG = False


class FraudGNN(nn.Module):
    def __init__(self, in_dim: int = 19, hidden: int = 128, heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.proj = nn.Linear(in_dim, hidden)
        self.bn0 = nn.BatchNorm1d(hidden)
        if HAS_PYG:
            self.sage1 = SAGEConv(hidden, hidden)
            self.sage2 = SAGEConv(hidden, hidden)
            self.gat1 = GATConv(hidden, hidden // heads, heads=heads, concat=True, add_self_loops=False)
            self.gat2 = GATConv(hidden, hidden // heads, heads=heads, concat=True, add_self_loops=False)
        self.bn_s = nn.BatchNorm1d(hidden)
        self.bn_g = nn.BatchNorm1d(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        h = F.relu(self.bn0(self.proj(x)))
        if HAS_PYG and edge_index is not None:
            s = F.relu(self.sage1(h, edge_index))
            s = F.dropout(s, p=self.dropout, training=self.training)
            s = self.bn_s(self.sage2(s, edge_index))
            g = F.elu(self.gat1(h, edge_index))
            g = F.dropout(g, p=self.dropout, training=self.training)
            g = self.bn_g(self.gat2(g, edge_index))
        else:
            s = self.bn_s(h)
            g = self.bn_g(h)
        return self.head(torch.cat([s, g, self.mlp(x)], dim=1))


def _safe_load_artifact(model_path) -> dict:
    with open(model_path, "rb") as f:
        return pickle.load(f)


def _load_model(paths: PipelinePaths, device: torch.device) -> tuple[FraudGNN, dict]:
    if not paths.gnn_model_path.exists():
        raise FileNotFoundError(f"Missing GNN model: {paths.gnn_model_path}")
    artifact = _safe_load_artifact(paths.gnn_model_path)
    cfg = artifact.get("model_config", {})
    model = FraudGNN(
        in_dim=int(cfg.get("in_dim", 19)),
        hidden=int(cfg.get("hidden", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.5)),
    )
    state = artifact["model_state_dict"]
    compatible_state = {k: v for k, v in state.items() if k in model.state_dict()}
    model.load_state_dict(compatible_state, strict=False)
    model.to(device).eval()
    return model, artifact


def _encoder_map(encoder) -> dict[str, int]:
    if encoder is None:
        return {}
    return {str(cls): i for i, cls in enumerate(encoder.classes_)}


def _build_feature_matrix(nodes: pd.DataFrame, artifact: dict) -> np.ndarray:
    n = len(nodes)
    in_dim = int(artifact.get("model_config", {}).get("in_dim", 19))
    X = np.zeros((n, in_dim), dtype=np.float32)

    def col(name: str, default: float = 0.0) -> np.ndarray:
        if name in nodes.columns:
            return pd.to_numeric(nodes[name], errors="coerce").fillna(default).astype(np.float32).values
        return np.full(n, default, dtype=np.float32)

    in_degree = col("in_degree")
    out_degree = col("out_degree")
    unique_senders = col("unique_senders")
    unique_receivers = col("unique_receivers")
    total_sent = col("total_sent")
    total_received = col("total_received")

    X[:, 0] = in_degree
    X[:, 1] = out_degree
    X[:, 2] = unique_senders
    X[:, 3] = unique_receivers
    X[:, 4] = total_sent
    X[:, 5] = total_received
    X[:, 6] = total_sent / (total_received + 1e-6)
    X[:, 7] = out_degree / (in_degree + 1e-6)
    X[:, 8] = total_sent / (out_degree + 1)
    X[:, 9] = total_received / (in_degree + 1)
    X[:, 10] = unique_senders / (unique_receivers + 1e-6)
    X[:, 11] = np.log1p(np.clip(total_sent, 0, None))
    X[:, 12] = np.log1p(np.clip(total_received, 0, None))
    X[:, 13] = np.log1p(np.clip(X[:, 8], 0, None))
    X[:, 14] = np.log1p(np.clip(X[:, 9], 0, None))

    if in_dim > 15:
        X[:, 15] = col("fraud_nb_count")
    if in_dim > 16:
        X[:, 16] = col("fraud_nb_ratio")
    if in_dim > 17:
        bank_map = _encoder_map(artifact.get("le_bank"))
        X[:, 17] = nodes.get("bank_id", pd.Series(["0"] * n)).astype(str).map(bank_map).fillna(0).values
    if in_dim > 18:
        entity_map = _encoder_map(artifact.get("le_entity"))
        X[:, 18] = nodes.get("entity_id", pd.Series([""] * n)).astype(str).map(entity_map).fillna(0).values

    scaler = artifact.get("feature_scaler")
    cont_indices = [idx for idx in artifact.get("cont_col_indices", []) if idx < in_dim]
    if scaler is not None and cont_indices:
        X[:, cont_indices] = scaler.transform(X[:, cont_indices])
    return X


def _load_nodes(paths: PipelinePaths) -> pd.DataFrame:
    if paths.neo4j_nodes_path.exists():
        nodes = pd.read_csv(paths.neo4j_nodes_path)
        if "account_id" not in nodes.columns and "id" in nodes.columns:
            nodes = nodes.rename(columns={"id": "account_id"})
        return nodes
    if not paths.cached_nodes_path.exists():
        raise FileNotFoundError(f"Missing cached node features: {paths.cached_nodes_path}")
    nodes = joblib.load(paths.cached_nodes_path)
    if "account_id" not in nodes.columns and "id" in nodes.columns:
        nodes = nodes.rename(columns={"id": "account_id"})
    return nodes


def _normalize_existing(path, output_path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "account_id" in df.columns and "id" not in df.columns:
        df = df.rename(columns={"account_id": "id"})
    if "fraud_prob" in df.columns and "gnn_fraud_prob" not in df.columns:
        df = df.rename(columns={"fraud_prob": "gnn_fraud_prob"})
    if "fraud_probability" in df.columns and "gnn_fraud_prob" not in df.columns:
        df = df.rename(columns={"fraud_probability": "gnn_fraud_prob"})
    if "prediction" in df.columns and "gnn_prediction" not in df.columns:
        df = df.rename(columns={"prediction": "gnn_prediction"})
    if "gnn_prediction" not in df.columns:
        df["gnn_prediction"] = (df["gnn_fraud_prob"] >= 0.5).astype(int)
    out = df[["id", "gnn_fraud_prob", "gnn_prediction"]]
    out.to_csv(output_path, index=False)
    return out


def run_gnn(paths: PipelinePaths, recompute: bool = False, batch_size: int = 50000) -> pd.DataFrame:
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    if paths.gnn_output_path.exists() and not recompute:
        print(f"[GNN] Using cached predictions: {paths.gnn_output_path}")
        return _normalize_existing(paths.gnn_output_path, paths.gnn_output_path)

    candidate = paths.output_dir / "fraud_predictions_v3.csv"
    if candidate.exists() and not recompute:
        print(f"[GNN] Normalizing existing GNN CSV: {candidate}")
        shutil.copyfile(candidate, paths.gnn_output_path)
        return _normalize_existing(paths.gnn_output_path, paths.gnn_output_path)

    if not HAS_PYG:
        raise ImportError(
            "torch_geometric is required to recompute the trained GNN. "
            "Install torch_geometric or provide a precomputed GNN CSV at output/gnn_predictions.csv."
        )

    print("[GNN] Running inference from model/gnn_model.pkl...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, artifact = _load_model(paths, device)
    nodes = _load_nodes(paths)
    X = _build_feature_matrix(nodes, artifact)

    threshold = float(artifact.get("threshold", 0.5))
    probs = np.zeros(len(nodes), dtype=np.float32)
    for start in range(0, len(nodes), batch_size):
        end = min(start + batch_size, len(nodes))
        xb = torch.tensor(X[start:end], dtype=torch.float32, device=device)
        with torch.no_grad():
            if HAS_PYG:
                local_n = end - start
                edge_index = torch.arange(local_n, device=device).repeat(2, 1)
                logits = model(xb, edge_index)
            else:
                logits = model(xb, None)
            probs[start:end] = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        print(f"  [GNN] {end:,}/{len(nodes):,}")

    result = pd.DataFrame(
        {
            "id": nodes["account_id"].astype(str).values,
            "gnn_fraud_prob": probs,
            "gnn_prediction": (probs >= threshold).astype(int),
        }
    )
    result.to_csv(paths.gnn_output_path, index=False)
    print(f"[GNN] Saved: {paths.gnn_output_path} ({len(result):,} rows)")
    return result
