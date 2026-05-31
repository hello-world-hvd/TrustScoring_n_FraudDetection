from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT_DIR / "output" / "demo_results"
MINING_DIR = ROOT_DIR / "mining-result"

SCORES_FILE = DEMO_DIR / "all_scores.csv"
SUSPICIOUS_FILE = DEMO_DIR / "suspicious_nodes.csv"
SUMMARY_FILE = DEMO_DIR / "demo_summary.json"
FANIN_FILE = DEMO_DIR / "motif_fanin.csv"
CYCLE_FILE = DEMO_DIR / "motif_cycle.csv"
TX_EVIDENCE_FILE = DEMO_DIR / "transaction_evidence.csv"
LEGACY_MOTIF_TX_FILE = DEMO_DIR / "motif_transactions.csv"
FINAL_RISK_FILE = MINING_DIR / "final_risk_scoring.csv"
MOTIF_FILES = {
    "Fan-in": DEMO_DIR / "motif_fanin.csv",
    "Fan-out": DEMO_DIR / "motif_fanout.csv",
    "Cycle": DEMO_DIR / "motif_cycle.csv",
    "Gather-Scatter": DEMO_DIR / "motif_gather_scatter.csv",
    "Scatter-Gather": DEMO_DIR / "motif_scatter_gather.csv",
    "Stack": DEMO_DIR / "motif_stack.csv",
    "Bipartite": DEMO_DIR / "motif_bipartite.csv",
}

RISK_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"]
RISK_COLORS = {
    "CRITICAL": "#991b1b",
    "HIGH": "#dc2626",
    "MEDIUM": "#d97706",
    "LOW": "#059669",
    "UNKNOWN": "#64748b",
}

MOTIF_LIBRARY = {
    "Fan-in": {
        "color": "#dc2626",
        "summary": "Nhiều tài khoản nguồn chuyển tiền vào một tài khoản đích.",
        "risk": "Gom tiền, layering hoặc tài khoản trung gian nhận tiền từ nhiều nguồn.",
    },
    "Fan-out": {
        "color": "#ea580c",
        "summary": "Một tài khoản chia nhỏ tiền sang nhiều tài khoản nhận.",
        "risk": "Tách dòng tiền để né ngưỡng kiểm soát hoặc phân tán dấu vết.",
    },
    "Cycle": {
        "color": "#0891b2",
        "summary": "Tiền đi vòng qua nhiều tài khoản rồi quay lại điểm đầu.",
        "risk": "Tạo vòng giao dịch nhằm che nguồn gốc và làm nhiễu luồng tiền.",
    },
    "Gather-Scatter": {
        "color": "#0f766e",
        "summary": "Nhiều nguồn gom vào một hub, sau đó hub phân tán ra nhiều đích.",
        "risk": "Tài khoản trung tâm đóng vai trò mixer hoặc clearing account.",
    },
    "Scatter-Gather": {
        "color": "#2563eb",
        "summary": "Một nguồn phân tán qua nhiều lớp trung gian rồi gom về một đích.",
        "risk": "Layering nhiều nhánh trước khi hợp nhất tiền ở tài khoản cuối.",
    },
    "Stack": {
        "color": "#4f46e5",
        "summary": "Dòng tiền đi tuyến tính qua nhiều lớp tài khoản.",
        "risk": "Xếp lớp giao dịch để tăng khoảng cách giữa nguồn và đích.",
    },
    "Bipartite": {
        "color": "#be123c",
        "summary": "Một nhóm nguồn giao dịch chéo với một nhóm đích.",
        "risk": "Cụm tài khoản phối hợp, tạo nhiều cạnh bất thường giữa hai nhóm.",
    },
}


st.set_page_config(
    page_title="AML Demo Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background: #f6f8fb; }
    h1, h2, h3 { letter-spacing: 0; }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #164e63 58%, #0f766e 100%);
        border-radius: 8px;
        padding: 26px 28px;
        color: white;
        margin-bottom: 18px;
        border: 1px solid rgba(255,255,255,0.16);
    }
    .hero h1 { margin: 0 0 8px 0; font-size: 2rem; }
    .hero p { margin: 0; color: #dbeafe; max-width: 860px; }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #dbe3ee;
        border-radius: 8px;
        padding: 15px 16px;
        min-height: 96px;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { color: #64748b; font-size: 0.82rem; font-weight: 700; text-transform: uppercase; }
    .kpi-value { color: #0f172a; font-size: 1.65rem; font-weight: 800; margin-top: 5px; }
    .kpi-sub { color: #64748b; font-size: 0.85rem; margin-top: 2px; }
    .motif-card {
        background: #ffffff;
        border: 1px solid #dbe3ee;
        border-left: 5px solid var(--accent);
        border-radius: 8px;
        padding: 14px 15px;
        margin-bottom: 12px;
    }
    .motif-title { font-weight: 800; color: #0f172a; margin-bottom: 4px; }
    .motif-text { color: #475569; font-size: 0.9rem; line-height: 1.35; }
    .risk-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        color: white;
        font-weight: 800;
        font-size: 0.8rem;
    }
    .panel {
        background: #ffffff;
        border: 1px solid #dbe3ee;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .small-muted { color: #64748b; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def parse_list(value: object) -> list[str]:
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return [text]
    if isinstance(parsed, (list, tuple, set)):
        return [str(item) for item in parsed]
    return [str(parsed)]


def fmt_number(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    if abs(float(value)) >= 1000:
        return f"{float(value):,.{digits}f}"
    return f"{float(value):.{digits}f}"


def shorten(value: str, size: int = 12) -> str:
    value = str(value)
    if len(value) <= size:
        return value
    return f"{value[:6]}...{value[-4:]}"


def normalize_account(raw: str) -> str:
    return raw.strip()


@st.cache_data(show_spinner=False)
def load_summary() -> dict:
    if SUMMARY_FILE.exists():
        return json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
    return {}


@st.cache_data(show_spinner=False)
def load_scores(limit: int | None = None) -> pd.DataFrame:
    columns = [
        "id",
        "suspicious_score",
        "risk_level",
        "criteria_met",
        "fraud_probability",
        "prediction",
        "trust_score",
        "trust_level",
        "credit_score",
        "gnn_fraud_prob",
        "gnn_prediction",
    ]
    df = pd.read_csv(SCORES_FILE, usecols=lambda col: col in columns, nrows=limit)
    return df.sort_values("suspicious_score", ascending=False)


@st.cache_data(show_spinner=False)
def load_suspicious(limit: int = 5000) -> pd.DataFrame:
    return pd.read_csv(SUSPICIOUS_FILE, nrows=limit)


@st.cache_data(show_spinner=False)
def load_fanin() -> pd.DataFrame:
    if not FANIN_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(FANIN_FILE)
    df["source_list"] = df["source_ids"].apply(parse_list)
    return df


@st.cache_data(show_spinner=False)
def load_cycle() -> pd.DataFrame:
    if not CYCLE_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(CYCLE_FILE)
    df["node_list"] = df["node_chain"].apply(parse_list)
    df["amount_list"] = df["amounts"].apply(parse_list)
    return df


@st.cache_data(show_spinner=False)
def load_transactions() -> pd.DataFrame:
    frames = []
    for path in (TX_EVIDENCE_FILE, LEGACY_MOTIF_TX_FILE):
        if path.exists():
            frame = pd.read_csv(path)
            frame["evidence_file"] = path.name
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_final_risk() -> pd.DataFrame:
    if not FINAL_RISK_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(FINAL_RISK_FILE)


def add_edge(
    edges: list[dict],
    source: str,
    target: str,
    motif: str,
    amount: float | None = None,
    timestamp: object | None = None,
    payment_format: object | None = None,
):
    edges.append(
        {
            "source": str(source),
            "target": str(target),
            "motif": motif,
            "amount": amount,
            "timestamp": timestamp,
            "payment_format": payment_format,
        }
    )


def find_account_score(account_id: str, preview_scores: pd.DataFrame) -> pd.DataFrame:
    if not account_id:
        return pd.DataFrame()
    match = preview_scores[preview_scores["id"].astype(str).str.lower() == account_id.lower()]
    if not match.empty:
        return match
    return pd.read_csv(SCORES_FILE).query("id == @account_id")


def find_motifs(account_id: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fanin = load_fanin()
    cycle = load_cycle()
    tx = load_transactions()
    final_risk = load_final_risk()

    fanin_match = pd.DataFrame()
    if not fanin.empty:
        fanin_match = fanin[
            (fanin["target_id"].astype(str) == account_id)
            | fanin["source_list"].apply(lambda items: account_id in items)
        ].copy()

    cycle_match = pd.DataFrame()
    if not cycle.empty:
        cycle_match = cycle[cycle["node_list"].apply(lambda items: account_id in items)].copy()

    tx_match = pd.DataFrame()
    if not tx.empty and {"source_id", "target_id"}.issubset(tx.columns):
        tx_match = tx[
            (tx["source_id"].astype(str) == account_id)
            | (tx["target_id"].astype(str) == account_id)
        ].copy()

    risk_match = pd.DataFrame()
    if not final_risk.empty and "AccountID" in final_risk.columns:
        risk_match = final_risk[final_risk["AccountID"].astype(str) == account_id].copy()

    return fanin_match, cycle_match, tx_match, risk_match


def infer_fanout(account_id: str, tx: pd.DataFrame, min_targets: int = 3) -> pd.DataFrame:
    if tx.empty or not {"source_id", "target_id"}.issubset(tx.columns):
        return pd.DataFrame()
    outgoing = tx[tx["source_id"].astype(str) == account_id].copy()
    if outgoing["target_id"].nunique() < min_targets:
        return pd.DataFrame()
    return outgoing


def motif_labels(
    fanin: pd.DataFrame,
    cycle: pd.DataFrame,
    fanout: pd.DataFrame,
    risk_match: pd.DataFrame,
) -> list[str]:
    labels = set()
    if not fanin.empty:
        labels.add("Fan-in")
    if not cycle.empty:
        labels.add("Cycle")
    if not fanout.empty:
        labels.add("Fan-out")
    if not risk_match.empty and "Fraud_Type" in risk_match.columns:
        labels.update(risk_match["Fraud_Type"].dropna().astype(str).unique().tolist())
    return sorted(labels)


def build_evidence_edges(
    fanin: pd.DataFrame,
    cycle: pd.DataFrame,
    fanout: pd.DataFrame,
    tx_match: pd.DataFrame,
) -> pd.DataFrame:
    edges: list[dict] = []

    for _, row in fanin.head(3).iterrows():
        total = pd.to_numeric(row.get("total_amount"), errors="coerce")
        sources = row.get("source_list", [])[:20]
        amount = None if pd.isna(total) or not sources else float(total) / len(sources)
        for source in sources:
            add_edge(edges, source, row["target_id"], "Fan-in", amount)

    for _, row in cycle.head(5).iterrows():
        nodes = row.get("node_list", [])
        amounts = row.get("amount_list", [])
        for idx, (source, target) in enumerate(zip(nodes, nodes[1:])):
            amount = None
            if idx < len(amounts):
                amount = pd.to_numeric(amounts[idx], errors="coerce")
            add_edge(edges, source, target, "Cycle", amount)

    for _, row in fanout.head(25).iterrows():
        add_edge(
            edges,
            row["source_id"],
            row["target_id"],
            "Fan-out",
            pd.to_numeric(row.get("amount"), errors="coerce"),
            row.get("timestamp"),
            row.get("payment_format"),
        )

    for _, row in tx_match.head(25).iterrows():
        add_edge(
            edges,
            row["source_id"],
            row["target_id"],
            "Direct evidence",
            pd.to_numeric(row.get("amount"), errors="coerce"),
            row.get("timestamp"),
            row.get("payment_format"),
        )

    if not edges:
        return pd.DataFrame(columns=["source", "target", "motif", "amount", "timestamp", "payment_format"])

    return pd.DataFrame(edges).drop_duplicates(subset=["source", "target", "motif", "amount"]).reset_index(drop=True)


def synthetic_edges(motif: str) -> pd.DataFrame:
    templates = {
        "Fan-in": [("A01", "HUB", 5200), ("A02", "HUB", 4300), ("A03", "HUB", 3900), ("A04", "HUB", 6100)],
        "Fan-out": [("HUB", "B01", 1800), ("HUB", "B02", 1750), ("HUB", "B03", 2100), ("HUB", "B04", 1900)],
        "Cycle": [("A01", "A02", 2400), ("A02", "A03", 2380), ("A03", "A04", 2370), ("A04", "A01", 2360)],
        "Gather-Scatter": [
            ("A01", "HUB", 3200),
            ("A02", "HUB", 2900),
            ("A03", "HUB", 4100),
            ("HUB", "B01", 2500),
            ("HUB", "B02", 2700),
            ("HUB", "B03", 3000),
        ],
        "Scatter-Gather": [
            ("SRC", "M01", 1800),
            ("SRC", "M02", 1900),
            ("SRC", "M03", 1700),
            ("M01", "DST", 1750),
            ("M02", "DST", 1880),
            ("M03", "DST", 1660),
        ],
        "Stack": [("A01", "A02", 5000), ("A02", "A03", 4920), ("A03", "A04", 4860), ("A04", "A05", 4800)],
        "Bipartite": [
            ("L01", "R01", 900),
            ("L01", "R02", 850),
            ("L02", "R01", 980),
            ("L02", "R03", 910),
            ("L03", "R02", 870),
            ("L03", "R03", 940),
        ],
    }
    rows = [
        {"source": source, "target": target, "motif": motif, "amount": amount, "timestamp": None, "payment_format": "Demo"}
        for source, target, amount in templates[motif]
    ]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_motif_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def motif_file_to_edges(motif: str) -> tuple[pd.DataFrame, str] | None:
    df = load_motif_csv(MOTIF_FILES[motif])
    if df.empty:
        return None

    row = df.iloc[0]
    edges: list[dict] = []
    if motif == "Fan-in":
        target = row["target_id"]
        sources = parse_list(row.get("source_ids"))[:10]
        amount = pd.to_numeric(row.get("total_amount"), errors="coerce")
        amount = None if pd.isna(amount) or not sources else float(amount) / len(sources)
        for source in sources:
            add_edge(edges, source, target, motif, amount)
    elif motif == "Fan-out":
        source = row["source_id"]
        targets = parse_list(row.get("target_ids"))[:10]
        amount = pd.to_numeric(row.get("total_amount"), errors="coerce")
        amount = None if pd.isna(amount) or not targets else float(amount) / len(targets)
        for target in targets:
            add_edge(edges, source, target, motif, amount)
    elif motif == "Cycle":
        nodes = parse_list(row.get("node_chain"))
        amounts = parse_list(row.get("amounts"))
        for idx, (source, target) in enumerate(zip(nodes, nodes[1:])):
            amount = pd.to_numeric(amounts[idx], errors="coerce") if idx < len(amounts) else None
            add_edge(edges, source, target, motif, amount)
    elif motif == "Gather-Scatter":
        hub = row["hub_id"]
        sources = parse_list(row.get("source_ids"))[:8]
        targets = parse_list(row.get("target_ids"))[:8]
        in_amount = pd.to_numeric(row.get("incoming_amount"), errors="coerce")
        out_amount = pd.to_numeric(row.get("outgoing_amount"), errors="coerce")
        for source in sources:
            add_edge(edges, source, hub, motif, None if pd.isna(in_amount) or not sources else float(in_amount) / len(sources))
        for target in targets:
            add_edge(edges, hub, target, motif, None if pd.isna(out_amount) or not targets else float(out_amount) / len(targets))
    elif motif == "Scatter-Gather":
        source = row["source_id"]
        target = row["destination_id"]
        mids = parse_list(row.get("intermediaries"))[:10]
        scatter = pd.to_numeric(row.get("scatter_amount"), errors="coerce")
        gather = pd.to_numeric(row.get("gather_amount"), errors="coerce")
        for mid in mids:
            add_edge(edges, source, mid, motif, None if pd.isna(scatter) or not mids else float(scatter) / len(mids))
            add_edge(edges, mid, target, motif, None if pd.isna(gather) or not mids else float(gather) / len(mids))
    elif motif == "Stack":
        nodes = parse_list(row.get("node_chain"))
        amounts = parse_list(row.get("amounts"))
        for idx, (source, target) in enumerate(zip(nodes, nodes[1:])):
            amount = pd.to_numeric(amounts[idx], errors="coerce") if idx < len(amounts) else None
            add_edge(edges, source, target, motif, amount)
    elif motif == "Bipartite":
        sources = parse_list(row.get("source_ids"))[:8]
        targets = parse_list(row.get("target_ids"))[:5]
        amount = pd.to_numeric(row.get("cross_amount"), errors="coerce")
        edge_count = max(len(sources) * len(targets), 1)
        for source in sources:
            for target in targets:
                add_edge(edges, source, target, motif, None if pd.isna(amount) else float(amount) / edge_count)

    if not edges:
        return None
    return pd.DataFrame(edges), f"Mẫu thật từ {MOTIF_FILES[motif].name}"


def real_or_example_edges(motif: str, transactions: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    real_edges = motif_file_to_edges(motif)
    if real_edges is not None:
        return real_edges

    if motif == "Fan-in":
        fanin = load_fanin()
        if not fanin.empty:
            row = fanin.iloc[0]
            edges: list[dict] = []
            sources = row.get("source_list", [])[:8]
            total = pd.to_numeric(row.get("total_amount"), errors="coerce")
            amount = None if pd.isna(total) or not sources else float(total) / len(sources)
            for source in sources:
                add_edge(edges, source, row["target_id"], "Fan-in", amount)
            return pd.DataFrame(edges), "Mẫu thật từ motif_fanin.csv"

    if motif == "Cycle":
        cycle = load_cycle()
        if not cycle.empty:
            row = cycle.iloc[0]
            edges: list[dict] = []
            nodes = row.get("node_list", [])
            amounts = row.get("amount_list", [])
            for idx, (source, target) in enumerate(zip(nodes, nodes[1:])):
                amount = pd.to_numeric(amounts[idx], errors="coerce") if idx < len(amounts) else None
                add_edge(edges, source, target, "Cycle", amount)
            return pd.DataFrame(edges), "Mẫu thật từ motif_cycle.csv"

    if motif == "Fan-out" and not transactions.empty:
        counts = transactions.groupby("source_id")["target_id"].nunique().sort_values(ascending=False)
        candidates = counts[counts >= 3]
        if not candidates.empty:
            source = candidates.index[0]
            sample = transactions[transactions["source_id"] == source].head(8).copy()
            sample["source"] = sample["source_id"]
            sample["target"] = sample["target_id"]
            sample["motif"] = "Fan-out"
            return sample[["source", "target", "motif", "amount", "timestamp", "payment_format"]], "Mẫu suy ra từ transaction_evidence.csv"

    return synthetic_edges(motif), "Ví dụ minh họa cấu trúc motif"


def draw_graph(
    edges: pd.DataFrame,
    focus_nodes: set[str] | None = None,
    accent: str = "#2563eb",
    height: float = 4.6,
    show_edge_labels: bool = True,
):
    focus_nodes = focus_nodes or set()
    graph = nx.DiGraph()
    for _, row in edges.iterrows():
        graph.add_edge(str(row["source"]), str(row["target"]), motif=row.get("motif", ""), amount=row.get("amount"))

    if graph.number_of_nodes() == 0:
        st.info("Không có cạnh giao dịch để trực quan hóa.")
        return

    fig, ax = plt.subplots(figsize=(8.8, height), facecolor="white")
    pos = nx.spring_layout(graph, seed=11, k=0.95)
    node_colors = [accent if node in focus_nodes else "#e2e8f0" for node in graph.nodes]
    node_edges = ["#0f172a" if node in focus_nodes else "#64748b" for node in graph.nodes]
    node_sizes = [860 if node in focus_nodes else 520 for node in graph.nodes]

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        edgecolors=node_edges,
        linewidths=1.2,
        node_size=node_sizes,
        alpha=0.96,
        ax=ax,
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        edge_color="#475569",
        arrows=True,
        arrowsize=13,
        width=1.5,
        connectionstyle="arc3,rad=0.08",
        ax=ax,
    )
    labels = {node: node if node in focus_nodes else shorten(node) for node in graph.nodes}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8, font_weight="bold", font_color="#0f172a", ax=ax)

    if show_edge_labels:
        edge_labels = {}
        for source, target, data in graph.edges(data=True):
            amount = data.get("amount")
            label = data.get("motif", "")
            if amount is not None and not pd.isna(amount):
                label = f"{label}\n${float(amount):,.0f}"
            edge_labels[(source, target)] = label
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, ax=ax)

    ax.set_axis_off()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def render_kpi(label: str, value: str, subtext: str):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_account_card(account: pd.Series):
    risk = str(account.get("risk_level", "UNKNOWN"))
    color = RISK_COLORS.get(risk, RISK_COLORS["UNKNOWN"])
    st.markdown(
        f"""
        <div class="panel">
            <div class="small-muted">Tài khoản đang kiểm tra</div>
            <h3 style="margin: 4px 0 10px 0;">{account.get("id", "-")}</h3>
            <span class="risk-pill" style="background:{color};">{risk}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Suspicious score", fmt_number(account.get("suspicious_score"), 3))
    c2.metric("Trust score", fmt_number(account.get("trust_score"), 4), account.get("trust_level", ""))
    c3.metric("Boosting fraud prob", fmt_number(account.get("fraud_probability"), 3), f"Pred {account.get('prediction', '-')}")
    c4.metric("GNN fraud prob", fmt_number(account.get("gnn_fraud_prob"), 3), f"Pred {account.get('gnn_prediction', '-')}")


summary = load_summary()
scores_preview = load_scores(limit=10000)
suspicious_preview = load_suspicious()
transactions = load_transactions()

with st.sidebar:
    st.header("Tra cứu tài khoản")
    default_account = str(scores_preview.iloc[0]["id"]) if not scores_preview.empty else ""
    account_id = normalize_account(
        st.text_input("Nhập mã tài khoản", value=default_account, placeholder="VD: 5464_80B9A58F0")
    )
    suggestions = scores_preview["id"].head(12).astype(str).tolist()
    selected = st.selectbox("Top suspicious", options=[""] + suggestions)
    if selected:
        account_id = selected
    st.markdown("---")
    st.caption("Nguồn dữ liệu demo")
    st.code(str(DEMO_DIR.relative_to(ROOT_DIR)), language="text")

st.markdown(
    """
    <div class="hero">
        <h1>AML Investigation Dashboard</h1>
        <p>Demo chấm điểm rủi ro, phân loại Boosting/GNN và trực quan hóa motif giao dịch bất thường để hỗ trợ phân tích hậu kiểm.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi_cols = st.columns(5)
with kpi_cols[0]:
    render_kpi("Accounts scored", f"{summary.get('accounts_scored', len(scores_preview)):,}", "Tài khoản đã chấm điểm")
with kpi_cols[1]:
    render_kpi("Suspicious nodes", f"{summary.get('suspicious_nodes', len(suspicious_preview)):,}", "Tài khoản trong watchlist")
with kpi_cols[2]:
    render_kpi("High risk", f"{summary.get('high_nodes', 0):,}", "Mức rủi ro cao")
with kpi_cols[3]:
    render_kpi("Fan-in motifs", f"{summary.get('motif_counts', {}).get('fanin', 0):,}", "Motif gom tiền")
with kpi_cols[4]:
    render_kpi("Cycle motifs", f"{summary.get('motif_counts', {}).get('cycle', 0):,}", "Motif vòng tiền")

tab_dashboard, tab_investigate, tab_motifs, tab_data = st.tabs(
    ["Dashboard", "Tra cứu motif", "Thư viện motif", "Bảng dữ liệu"]
)

with tab_dashboard:
    st.subheader("Tổng quan rủi ro và mô hình")
    left, right = st.columns([1.35, 1])
    with left:
        display_cols = [
            "id",
            "suspicious_score",
            "risk_level",
            "trust_score",
            "trust_level",
            "fraud_probability",
            "gnn_fraud_prob",
            "criteria_met",
        ]
        st.dataframe(
            scores_preview[display_cols].head(25),
            width="stretch",
            hide_index=True,
            column_config={
                "suspicious_score": st.column_config.ProgressColumn("Suspicious", min_value=0, max_value=1),
                "trust_score": st.column_config.ProgressColumn("Trust", min_value=0, max_value=1),
                "fraud_probability": st.column_config.ProgressColumn("Boosting", min_value=0, max_value=1),
                "gnn_fraud_prob": st.column_config.ProgressColumn("GNN", min_value=0, max_value=1),
            },
        )

    with right:
        risk_counts = (
            suspicious_preview["risk_level"]
            .fillna("UNKNOWN")
            .value_counts()
            .reindex(RISK_ORDER)
            .dropna()
            .reset_index()
        )
        risk_counts.columns = ["risk_level", "count"]
        st.bar_chart(risk_counts, x="risk_level", y="count", color="#0f766e", width="stretch")

        st.markdown("#### Luồng demo")
        st.markdown(
            """
            1. Nạp kết quả scoring và prediction.
            2. Xác định tài khoản nghi vấn bằng Trust Score, Boosting và GNN.
            3. Tra cứu tài khoản trong các file motif/evidence.
            4. Trực quan hóa graph và xuất CSV bằng chứng.
            """
        )

    st.markdown("#### Coverage motif trong dashboard")
    card_cols = st.columns(4)
    for idx, (name, meta) in enumerate(MOTIF_LIBRARY.items()):
        with card_cols[idx % 4]:
            st.markdown(
                f"""
                <div class="motif-card" style="--accent:{meta["color"]};">
                    <div class="motif-title">{name}</div>
                    <div class="motif-text">{meta["summary"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_investigate:
    st.subheader("Kiểm tra tài khoản trong motif rửa tiền")
    if not account_id:
        st.info("Nhập mã tài khoản để bắt đầu tra cứu.")
    else:
        score_match = find_account_score(account_id, scores_preview)
        fanin_match, cycle_match, tx_match, risk_match = find_motifs(account_id)
        fanout_match = infer_fanout(account_id, transactions)
        labels = motif_labels(fanin_match, cycle_match, fanout_match, risk_match)
        evidence_edges = build_evidence_edges(fanin_match, cycle_match, fanout_match, tx_match)

        if not score_match.empty:
            render_account_card(score_match.iloc[0])
        else:
            st.warning("Không tìm thấy tài khoản này trong bảng điểm tổng hợp.")

        status_cols = st.columns(4)
        status_cols[0].metric("Motif phát hiện", len(labels))
        status_cols[1].metric("Fan-in rows", len(fanin_match))
        status_cols[2].metric("Cycle rows", len(cycle_match))
        status_cols[3].metric("Evidence tx", len(tx_match) + len(fanout_match))

        if labels:
            st.success("Tài khoản xuất hiện trong motif nghi vấn: " + ", ".join(labels))
        else:
            st.info("Chưa thấy tài khoản này trong các motif/evidence hiện có.")

        graph_col, detail_col = st.columns([1.25, 1])
        with graph_col:
            st.markdown("#### Mạng lưới giao dịch liên quan")
            draw_graph(evidence_edges, focus_nodes={account_id}, accent="#dc2626", height=5.4)
        with detail_col:
            st.markdown("#### Tóm tắt motif")
            summary_rows = [
                {"Loại": "Fan-in", "Số dòng": len(fanin_match), "Ý nghĩa": MOTIF_LIBRARY["Fan-in"]["summary"]},
                {"Loại": "Fan-out", "Số dòng": len(fanout_match), "Ý nghĩa": MOTIF_LIBRARY["Fan-out"]["summary"]},
                {"Loại": "Cycle", "Số dòng": len(cycle_match), "Ý nghĩa": MOTIF_LIBRARY["Cycle"]["summary"]},
            ]
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

            if not risk_match.empty:
                st.markdown("#### Risk scoring từ mining-result")
                st.dataframe(risk_match.head(20), hide_index=True, width="stretch")

        st.markdown("#### Bảng giao dịch/bằng chứng trong mạng")
        if evidence_edges.empty:
            st.info("Không có transaction evidence để hiển thị.")
        else:
            evidence_view = evidence_edges.copy()
            if "timestamp" in evidence_view.columns:
                evidence_view["timestamp"] = evidence_view["timestamp"].astype(str)
            st.dataframe(evidence_view, hide_index=True, width="stretch")
            st.download_button(
                "Tải CSV bằng chứng",
                data=evidence_view.to_csv(index=False).encode("utf-8"),
                file_name=f"evidence_{account_id}.csv",
                mime="text/csv",
            )

with tab_motifs:
    st.subheader("Thư viện graph ví dụ theo từng loại gian lận")
    st.caption("Fan-in và Cycle ưu tiên lấy mẫu thật từ file motif. Các pattern chưa có file riêng sẽ dùng graph minh họa cấu trúc để phục vụ demo.")

    selected_motif = st.selectbox("Chọn motif để xem chi tiết", list(MOTIF_LIBRARY.keys()))
    selected_edges, selected_source = real_or_example_edges(selected_motif, transactions)
    meta = MOTIF_LIBRARY[selected_motif]
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(f"#### {selected_motif}")
        st.caption(selected_source)
        draw_graph(selected_edges, accent=meta["color"], height=5.3)
    with right:
        st.markdown(
            f"""
            <div class="motif-card" style="--accent:{meta["color"]};">
                <div class="motif-title">{selected_motif}</div>
                <div class="motif-text"><b>Mô tả:</b> {meta["summary"]}</div>
                <div class="motif-text" style="margin-top:8px;"><b>Rủi ro nghiệp vụ:</b> {meta["risk"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(selected_edges, hide_index=True, width="stretch")

    st.markdown("#### Toàn bộ 7 graph motif")
    motif_items = list(MOTIF_LIBRARY.items())
    for row_start in range(0, len(motif_items), 2):
        cols = st.columns(2)
        for col, (name, item_meta) in zip(cols, motif_items[row_start : row_start + 2]):
            with col:
                edges, source_label = real_or_example_edges(name, transactions)
                st.markdown(f"##### {name}")
                st.caption(source_label)
                draw_graph(edges, accent=item_meta["color"], height=3.7, show_edge_labels=False)

with tab_data:
    st.subheader("Dữ liệu đầu vào demo")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Suspicious nodes")
        st.dataframe(suspicious_preview.head(100), hide_index=True, width="stretch")
    with c2:
        st.markdown("#### Transaction evidence")
        st.dataframe(transactions.head(100), hide_index=True, width="stretch")
