# Integrated AML Pipeline

Pipeline trong thư mục này gom các phần chính của dự án:

1. `trust_scoring.py`: tính hoặc nạp TrustScore, PageRank, TrustRank, AntiTrustRank.
2. `boosting.py`: nạp output Boosting có sẵn hoặc recompute từ `model/output model Boosting`.
3. `gnn.py`: chuẩn hóa GNN prediction có sẵn hoặc recompute bằng `model/gnn_model.pkl`.
4. `aml_mining.py`: hợp nhất Trust + Boosting + GNN, chọn node nghi vấn, truy vết motif và transaction evidence.
5. `pipeline.py`: CLI chạy end-to-end theo `script_demo.txt`.

## Chạy demo nhanh không cần Neo4j

```powershell
python -m src.pipeline --no-neo4j --skip-gnn
```

Lệnh này dùng cache/model sẵn có và xuất kết quả vào:

- `output/trust_scores_output.csv`
- `output/boosting_predictions.csv`
- `output/demo_results/all_scores.csv`
- `output/demo_results/suspicious_nodes.csv`
- `output/demo_results/transaction_evidence.csv`
- `output/demo_results/demo_summary.json`

## Chạy với Neo4j

Tạo `.env` ở thư mục root:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

Sau đó chạy:

```powershell
python -m src.pipeline --skip-gnn
```

Khi Neo4j bật, pipeline sẽ:

- cập nhật label account từ `TRANSFER.is_laundering`;
- tạo GDS projection `aml_graph`;
- ghi `pagerank`, `trustrank`, `anti_trustrank`, `trust_score` về Neo4j;
- truy vết đủ 7 motif AML: `fan-in`, `fan-out`, `cycle`, `gather-scatter`, `scatter-gather`, `stack`, `bipartite`;
- xuất các file `output/demo_results/motif_<name>.csv` và `transaction_evidence.csv`.

## GNN

Model GNN huấn luyện bằng `torch_geometric`. Để recompute GNN đúng kiến trúc:

```powershell
python -m src.pipeline --no-neo4j --skip-trust --skip-boosting --recompute-gnn
```

Nếu máy chưa cài `torch_geometric`, hãy dùng `--skip-gnn` hoặc đặt file prediction đã tính sẵn vào:

```text
output/gnn_predictions.csv
```

Schema cần có:

```text
id,gnn_fraud_prob,gnn_prediction
```
