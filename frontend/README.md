# Frontend Demo

Đây là frontend demo cho dự án AML & Trust Scoring.

## Mục tiêu

- Hiển thị luồng demo theo kịch bản: nhập dữ liệu, tính Trust Score, dự đoán Boosting/GNN, truy vết Neo4j và xuất bằng chứng.
- Hiển thị bảng Trust Score và phân loại gian lận.
- Tìm kiếm tài khoản theo `account_id`.
- Lọc tài khoản theo mức rủi ro và xác suất fraud.
- Trực quan hóa motif AML và bằng chứng giao dịch.
- Khi chọn tài khoản nghi ngờ, hiển thị mạng lưới giao dịch liên quan và kiểm tra các pattern Fan-in/Fan-out/Cycle.
- Xuất CSV evidence để sử dụng trong phân tích hậu kiểm.

## Chạy demo

1. Cài đặt thư viện cần thiết:

```bash
pip install -r requirements.txt
```

2. Chạy ứng dụng Streamlit:

```bash
streamlit run frontend/app.py
```

3. Mở trình duyệt theo URL hiển thị trên terminal.

## Dữ liệu sử dụng

- `output/trust_scores_output.csv`
- `output/boosting_predictions.csv`
- `output/gnn_predictions.csv`
- `output/neo4j_account_features.csv`
- `output/demo_results/demo_summary.json`
- `output/demo_results/motif_cycle.csv`
- `output/demo_results/motif_fanin.csv`
- `output/demo_results/motif_transactions.csv`
- `output/demo_results/suspicious_nodes.csv`
- `output/demo_results/transaction_evidence.csv`
