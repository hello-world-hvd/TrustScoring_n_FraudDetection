# AML Frontend Demo

Dashboard demo bằng Streamlit cho kịch bản phân tích AML:

- chấm điểm rủi ro tài khoản bằng Trust Score;
- hiển thị dự đoán Boosting/GNN;
- tra cứu tài khoản trong các file motif/evidence;
- trực quan hóa mạng giao dịch nghi vấn;
- xuất bảng bằng chứng CSV cho phân tích hậu kiểm;
- hiển thị thư viện graph ví dụ cho 7 loại gian lận: Fan-in, Fan-out, Cycle, Gather-Scatter, Scatter-Gather, Stack, Bipartite.

## Chạy demo

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

Hoặc chạy từ thư mục gốc repo:

```bash
venv\Scripts\streamlit.exe run frontend\app.py --server.port 8501
```

Ứng dụng đọc dữ liệu từ:

```text
../output/demo_results/
../mining-result/
```

Tài khoản gợi ý để demo nhanh: `5464_80B9A58F0`.
