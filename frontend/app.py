from pathlib import Path
import json

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "output"
DEMO_DIR = OUTPUT_DIR / "demo_results"


def load_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_data() -> dict:
    data = {
        "trust": load_csv(OUTPUT_DIR / "trust_scores_output.csv"),
        "boosting": load_csv(OUTPUT_DIR / "boosting_predictions.csv"),
        "gnn": load_csv(OUTPUT_DIR / "gnn_predictions.csv"),
        "features": load_csv(OUTPUT_DIR / "neo4j_account_features.csv"),
        "cycle": load_csv(DEMO_DIR / "motif_cycle.csv"),
        "fanin": load_csv(DEMO_DIR / "motif_fanin.csv"),
        "transactions": load_csv(DEMO_DIR / "motif_transactions.csv"),
        "suspicious": load_csv(DEMO_DIR / "suspicious_nodes.csv"),
        "evidence": load_csv(DEMO_DIR / "transaction_evidence.csv"),
    }
    summary_path = DEMO_DIR / "demo_summary.json"
    if summary_path.exists():
        data["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        data["summary"] = {}
    return data


@st.cache_data
def build_master_table(data: dict) -> pd.DataFrame:
    trust = data["trust"].copy()
    boosting = data["boosting"].copy()
    gnn = data["gnn"].copy()
    features = data["features"].copy()

    if trust.empty and boosting.empty and gnn.empty and features.empty:
        return pd.DataFrame()

    master = trust if not trust.empty else pd.DataFrame()

    if not boosting.empty:
        master = master.merge(boosting, left_on="id", right_on="account_id", how="outer")

    if not gnn.empty:
        if "id" in master.columns:
            master = master.merge(gnn, on="id", how="outer")
        else:
            master = master.merge(gnn, left_on="account_id", right_on="id", how="outer")

    if not features.empty:
        master = master.merge(
            features,
            left_on="id",
            right_on="account_id",
            how="outer",
            suffixes=("", "_feat"),
        )

    if "account_id" not in master.columns:
        master["account_id"] = master.get("id")
    else:
        master["account_id"] = master["account_id"].fillna(master.get("id"))

    numeric_columns = [
        "trust_score",
        "fraud_probability",
        "gnn_fraud_prob",
        "pagerank",
        "credit_score",
        "total_sent",
        "total_received",
    ]
    for col in numeric_columns:
        if col in master.columns:
            master[col] = pd.to_numeric(master[col], errors="coerce")

    return master


def prepare_transaction_graph(transactions: pd.DataFrame, account_id: str, hops: int = 2) -> nx.DiGraph:
    if transactions.empty or not account_id:
        return nx.DiGraph()

    edges = transactions.copy()
    edges["source_id"] = edges["source_id"].astype(str)
    edges["target_id"] = edges["target_id"].astype(str)
    selected = str(account_id)

    neighborhood = {selected}
    for _ in range(hops):
        local_edges = edges[edges["source_id"].isin(neighborhood) | edges["target_id"].isin(neighborhood)]
        neighborhood |= set(local_edges["source_id"]) | set(local_edges["target_id"])

    sub_edges = edges[edges["source_id"].isin(neighborhood) | edges["target_id"].isin(neighborhood)]
    G = nx.DiGraph()
    for _, row in sub_edges.iterrows():
        src = str(row["source_id"])
        tgt = str(row["target_id"])
        amount = float(row["amount"]) if pd.notna(row.get("amount")) else 0.0
        if G.has_edge(src, tgt):
            G[src][tgt]["amount"] += amount
            G[src][tgt]["count"] += 1
        else:
            G.add_edge(src, tgt, amount=amount, count=1, timestamp=str(row.get("timestamp", "")))

    for node in G.nodes:
        G.nodes[node]["degree"] = G.in_degree(node) + G.out_degree(node)
    return G


def build_network_figure(G: nx.DiGraph, master: pd.DataFrame, selected_account: str, suspicious_ids: set) -> go.Figure:
    pos = nx.spring_layout(G, seed=42, k=0.5, iterations=80)
    edge_x = []
    edge_y = []
    for src, tgt, _ in G.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1, color="#888"),
        hoverinfo="none",
        mode="lines",
    )

    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []
    for node in G.nodes:
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        row = master[master["account_id"].astype(str) == str(node)]
        trust = row["trust_score"].iloc[0] if not row.empty and "trust_score" in row.columns else None
        fraud = row["fraud_probability"].iloc[0] if not row.empty and "fraud_probability" in row.columns else None
        gnn = row["gnn_fraud_prob"].iloc[0] if not row.empty and "gnn_fraud_prob" in row.columns else None
        hover = f"<b>{node}</b>"
        if trust is not None:
            hover += f"<br>Trust score: {trust:.4f}"
        if fraud is not None:
            hover += f"<br>Boosting fraud prob: {fraud:.4f}"
        if gnn is not None:
            hover += f"<br>GNN fraud prob: {gnn:.4f}"
        node_text.append(hover)

        if node == selected_account:
            node_color.append("red")
            node_size.append(30)
        elif node in suspicious_ids:
            node_color.append("orange")
            node_size.append(22)
        else:
            node_color.append("blue")
            node_size.append(16)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        hoverinfo="text",
        textposition="top center",
        marker=dict(
            showscale=False,
            color=node_color,
            size=node_size,
            line_width=1,
        ),
        text=[str(node) for node in G.nodes],
        hovertext=node_text,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="closest",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def get_suspicious_accounts(data: dict) -> list[str]:
    if data["suspicious"].empty or "id" not in data["suspicious"].columns:
        return []
    return sorted(data["suspicious"]["id"].astype(str).unique().tolist())


def find_motif_patterns(account_id: str, data: dict) -> list[str]:
    if not account_id:
        return []

    patterns = set()
    account_id = str(account_id)
    if not data["cycle"].empty:
        if data["cycle"].apply(lambda r: account_id in str(r.get("node_chain", "")), axis=1).any():
            patterns.add("Cycle")
    if not data["fanin"].empty:
        if "target_id" in data["fanin"].columns and data["fanin"]["target_id"].astype(str).isin([account_id]).any():
            patterns.add("Fan-in")
    if not data["transactions"].empty:
        tx = data["transactions"]
        if tx[tx["source_id"].astype(str) == account_id].shape[0] > 0:
            patterns.add("Fan-out")
        if tx[tx["target_id"].astype(str) == account_id].shape[0] > 0:
            patterns.add("Fan-in")
    return sorted(patterns)


def render_step_1(data: dict) -> None:
    st.header("Bước 1: Nhập dữ liệu giao dịch")
    st.write(
        "Người dùng có thể tải lên tập giao dịch mới hoặc chọn tập mẫu hiện có để kiểm tra tính rủi ro và truy vết motif AML."
    )

    with st.expander("Các file dữ liệu đầu vào hiện có"):
        st.write("- output/trust_scores_output.csv")
        st.write("- output/boosting_predictions.csv")
        st.write("- output/gnn_predictions.csv")
        st.write("- output/demo_results/motif_transactions.csv")
        st.write("- output/demo_results/suspicious_nodes.csv")
        st.write("- output/demo_results/transaction_evidence.csv")

    uploaded = st.file_uploader(
        "Tải lên file giao dịch CSV mới",
        type=["csv"],
        help="Nếu có dữ liệu mới, chọn file giao dịch để xem trước. Không bắt buộc.",
    )
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.success("Đã tải file thành công. Xem trước dữ liệu:")
            st.dataframe(df.head(10))
            st.write(f"Số dòng: {len(df)}")
        except Exception as exc:
            st.error(f"Không thể đọc file CSV: {exc}")

    suspicious_ids = get_suspicious_accounts(data)
    if suspicious_ids:
        st.subheader("Danh sách tài khoản nghi vấn mẫu")
        st.write(
            "Chọn một tài khoản nghi ngờ bên dưới để chuyển sang bước truy vết đồ thị."
        )
        cols = st.columns(3)
        for idx, account in enumerate(suspicious_ids[:9]):
            if cols[idx % 3].button(f"{account}", key=f"step1_{account}"):
                st.session_state["selected_suspicious_account"] = account
                st.session_state["page_selection"] = "4. Truy vết Neo4j"
                st.experimental_rerun()


def render_step_2(data: dict, master: pd.DataFrame) -> None:
    st.header("Bước 2: Tính Trust Score và phân loại mức độ rủi ro")
    st.write(
        "Trust Score dùng để đánh giá sơ bộ độ tin cậy của từng tài khoản. Những tài khoản có điểm thấp sẽ được đưa vào danh sách theo dõi." 
    )

    summary = data.get("summary", {})
    cols = st.columns(4)
    cols[0].metric("Tài khoản đã score", summary.get("accounts_scored", "—"))
    cols[1].metric("Tài khoản nghi vấn", summary.get("suspicious_nodes", "—"))
    cols[2].metric("Motif Fan-in", summary.get("motif_counts", {}).get("fanin", "—"))
    cols[3].metric("Motif Cycle", summary.get("motif_counts", {}).get("cycle", "—"))

    if master.empty:
        st.info("Không có dữ liệu master để hiển thị. Vui lòng kiểm tra các file đầu vào.")
        return

    if "trust_score" in master.columns:
        st.subheader("Phân phối Trust Score")
        st.bar_chart(master["trust_score"].dropna().clip(0, 1).value_counts(bins=20).sort_index())
        threshold = st.slider("Ngưỡng Trust Score theo dõi", 0.0, 1.0, 0.4, 0.01)
        low_trust = master[master["trust_score"] <= threshold].copy()
        st.markdown(f"**Tài khoản có Trust Score ≤ {threshold}**: {len(low_trust)} tài khoản")
        st.dataframe(low_trust[[col for col in ["account_id", "trust_score", "fraud_probability", "gnn_fraud_prob"] if col in low_trust.columns]].head(30))
    else:
        st.warning("Không tìm thấy cột trust_score trong dữ liệu.")


def render_step_3(data: dict, master: pd.DataFrame) -> None:
    st.header("Bước 3: Dự đoán gian lận bằng mô hình Boosting / GNN")
    st.write(
        "Kết quả dự đoán được hiển thị dưới dạng bảng gồm xác suất gian lận, nhãn dự đoán và mức độ rủi ro."
    )

    if master.empty:
        st.info("Không có dữ liệu master để hiển thị. Vui lòng kiểm tra các file đầu vào.")
        return

    if "fraud_probability" not in master.columns and "gnn_fraud_prob" not in master.columns:
        st.warning("Không tìm thấy kết quả mô hình Boosting/GNN trong dữ liệu.")
        return

    if "prediction" not in master.columns:
        master["prediction"] = master.get("fraud_probability", pd.Series(dtype=float)).apply(lambda x: 1 if pd.notna(x) and x >= 0.5 else 0)

    def risk_level(row: pd.Series) -> str:
        fraud = row.get("fraud_probability", 0.0)
        gnn = row.get("gnn_fraud_prob", 0.0)
        if pd.notna(gnn) and gnn >= 0.8:
            return "Cao"
        if pd.notna(fraud) and fraud >= 0.5:
            return "Trung bình"
        return "Thấp"

    master = master.assign(
        risk_level=master.apply(risk_level, axis=1),
        fraud_probability=master.get("fraud_probability", pd.NA),
        gnn_fraud_prob=master.get("gnn_fraud_prob", pd.NA),
    )

    columns_show = [col for col in ["account_id", "trust_score", "fraud_probability", "gnn_fraud_prob", "prediction", "risk_level"] if col in master.columns]
    st.dataframe(master[columns_show].sort_values(by=[col for col in ["fraud_probability", "gnn_fraud_prob"] if col in master.columns], ascending=False).head(40))

    st.subheader("Tài khoản bị gán nhãn nghi vấn")
    suspected = master[(master["prediction"] == 1) | (master["risk_level"].isin(["Cao", "Trung bình"]))].copy()
    st.dataframe(suspected[[col for col in columns_show if col in suspected.columns]].head(40))

    suspicious_ids = get_suspicious_accounts(data)
    if suspicious_ids:
        st.markdown("**Chuyển sang bước truy vết cho một tài khoản nghi vấn**")
        cols = st.columns(3)
        for idx, account in enumerate(suspicious_ids[:9]):
            if cols[idx % 3].button(f"{account}", key=f"step3_{account}"):
                st.session_state["selected_suspicious_account"] = account
                st.session_state["page_selection"] = "4. Truy vết Neo4j"
                st.experimental_rerun()


def render_step_4(data: dict, master: pd.DataFrame) -> None:
    st.header("Bước 4: Truy vết trên đồ thị Neo4j")
    st.write(
        "Tìm kiếm các mẫu Fan-in, Fan-out và Cycle trên dữ liệu motif để xác định luồng tiền bất thường."
    )

    suspicious_ids = get_suspicious_accounts(data)
    if not suspicious_ids:
        st.info("Không tìm thấy tài khoản nghi ngờ trong dữ liệu.")
        return

    selected_account = st.session_state.get("selected_suspicious_account", suspicious_ids[0])
    account_id = st.selectbox(
        "Chọn tài khoản nghi ngờ",
        options=suspicious_ids,
        index=suspicious_ids.index(selected_account) if selected_account in suspicious_ids else 0,
        key="network_account_select",
    )
    st.session_state["selected_suspicious_account"] = account_id

    patterns = find_motif_patterns(account_id, data)
    if patterns:
        st.success(f"Tài khoản được phát hiện trong pattern: {', '.join(patterns)}")
    else:
        st.warning("Tài khoản chưa xuất hiện trong dữ liệu motif hiện có.")

    with st.expander("Chi tiết motif liên quan"):
        if not data["cycle"].empty:
            cycle_hits = data["cycle"].loc[data["cycle"].apply(lambda r: account_id in str(r.get("node_chain", "")), axis=1)]
            if not cycle_hits.empty:
                st.markdown("**Cycle chứa tài khoản**")
                st.dataframe(cycle_hits.head(10))
        if not data["fanin"].empty:
            fanin_hits = data["fanin"].loc[data["fanin"].astype(str).apply(lambda r: account_id in r, axis=1)]
            if not fanin_hits.empty:
                st.markdown("**Fan-in liên quan**")
                st.dataframe(fanin_hits.head(10))
        if not data["transactions"].empty:
            tx_hits = data["transactions"].loc[
                (data["transactions"]["source_id"].astype(str) == account_id) |
                (data["transactions"]["target_id"].astype(str) == account_id)
            ]
            if not tx_hits.empty:
                st.markdown("**Giao dịch liên quan**")
                st.dataframe(tx_hits.head(10))

    hops = st.slider("Số bậc lan truyền trong đồ thị", 1, 3, 2)
    G = prepare_transaction_graph(data["transactions"], account_id, hops=hops)
    if G.number_of_nodes() == 0:
        st.info("Không tìm thấy đồ thị giao dịch liên quan với tài khoản này.")
        return

    fig = build_network_figure(G, master, account_id, set(suspicious_ids))
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")

    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.subheader("Các nút chính trong đồ thị")
        node_rows = []
        for node in G.nodes:
            row = master[master["account_id"].astype(str) == node]
            node_rows.append(
                {
                    "account_id": node,
                    "degree": int(G.in_degree(node) + G.out_degree(node)),
                    "trust_score": float(row["trust_score"].iloc[0]) if not row.empty and "trust_score" in row.columns else None,
                    "fraud_probability": float(row["fraud_probability"].iloc[0]) if not row.empty and "fraud_probability" in row.columns else None,
                }
            )
        st.dataframe(pd.DataFrame(node_rows).sort_values(by="degree", ascending=False).head(20))
    with right:
        st.subheader("Luồng giao dịch chính")
        edge_rows = []
        for src, tgt, data_edge in G.edges(data=True):
            edge_rows.append(
                {
                    "source_id": src,
                    "target_id": tgt,
                    "amount": data_edge.get("amount", 0.0),
                    "count": data_edge.get("count", 0),
                }
            )
        st.dataframe(pd.DataFrame(edge_rows).sort_values(by="amount", ascending=False).head(30))


def render_step_5(data: dict) -> None:
    st.header("Bước 5: Xuất bằng chứng và tổng hợp kết quả")
    st.write(
        "Kết quả truy vết được xuất ra CSV để hỗ trợ chuyên viên phân tích đánh giá và ra quyết định."
    )

    if not data["evidence"].empty:
        st.subheader("Bảng evidence tổng hợp")
        st.dataframe(data["evidence"].head(20))
        csv = data["evidence"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Tải evidence CSV",
            data=csv,
            file_name="transaction_evidence.csv",
            mime="text/csv",
        )
    else:
        st.info("Không có dữ liệu evidence để xuất.")

    if not data["suspicious"].empty:
        st.subheader("Danh sách tài khoản nghi vấn")
        st.dataframe(data["suspicious"].head(20))
        csv = data["suspicious"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Tải suspicious_nodes CSV",
            data=csv,
            file_name="suspicious_nodes.csv",
            mime="text/csv",
        )


def main() -> None:
    st.set_page_config(
        page_title="AML Demo Frontend",
        page_icon="⚠️",
        layout="wide",
    )

    data = load_data()
    master = build_master_table(data)
    if "selected_suspicious_account" not in st.session_state:
        st.session_state["selected_suspicious_account"] = ""

    page = st.sidebar.selectbox(
        "Chọn bước demo",
        [
            "1. Nhập dữ liệu",
            "2. Trust Score",
            "3. Boosting / GNN",
            "4. Truy vết Neo4j",
            "5. Xuất bằng chứng",
        ],
        index=[
            "1. Nhập dữ liệu",
            "2. Trust Score",
            "3. Boosting / GNN",
            "4. Truy vết Neo4j",
            "5. Xuất bằng chứng",
        ].index(st.session_state.get("page_selection", "1. Nhập dữ liệu")),
        key="page_selection",
    )

    st.sidebar.markdown("---")
    st.sidebar.write("Dữ liệu đầu ra hiện có:")
    st.sidebar.write("- output/trust_scores_output.csv")
    st.sidebar.write("- output/boosting_predictions.csv")
    st.sidebar.write("- output/gnn_predictions.csv")
    st.sidebar.write("- output/demo_results/motif_transactions.csv")
    st.sidebar.write("- output/demo_results/suspicious_nodes.csv")
    st.sidebar.write("- output/demo_results/transaction_evidence.csv")

    if page == "1. Nhập dữ liệu":
        render_step_1(data)
    elif page == "2. Trust Score":
        render_step_2(data, master)
    elif page == "3. Boosting / GNN":
        render_step_3(data, master)
    elif page == "4. Truy vết Neo4j":
        render_step_4(data, master)
    elif page == "5. Xuất bằng chứng":
        render_step_5(data)


if __name__ == "__main__":
    main()
