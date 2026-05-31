# Khắc phục lỗi Neo4j Memory Pool Out of Memory

## Lỗi gốc

```
Neo4j motif detection unavailable ({neo4j_code: Neo.TransientError.General.MemoryPoolOutOfMemoryError}
{message: The allocation of an extra 2.0 MiB would use more than the limit 1.0 GiB. Currently using 1022.5 MiB.
dbms.memory.transaction.total.max threshold reached})
```

**Nguyên nhân**: Khi xử lý quá nhiều tài khoản nghi ngờ (500 accounts) trong một transaction, Neo4j đã vượt quá limit 1.0 GiB cho transaction memory.

---

## Giải pháp

### 1. **Sử dụng Batching (Khuyến nghị)**

Batching logic đã được thêm vào `src/aml_mining.py`. Pipeline sẽ tự động chia tài khoản thành các batch nhỏ (mặc định 50 tài khoản/batch).

**Chạy lại pipeline với giới hạn nhỏ hơn:**

```bash
# Giới hạn 300 tài khoản, chia thành batch 50 cái
python -m src.pipeline --skip-trust --recompute-gnn --gnn-batch-size 100000 --limit-motif-nodes 300

# Hoặc giới hạn 100 tài khoản (nhanh hơn)
python -m src.pipeline --skip-trust --recompute-gnn --gnn-batch-size 100000 --limit-motif-nodes 100
```

**Ưu điểm:**

- Tự động xử lý ngay
- Không cần cấu hình Neo4j
- Kết quả giống nhau nhưng memory-safe

---

### 2. **Tăng Neo4j Transaction Memory Limit (Tùy chọn)**

Nếu muốn xử lý nhiều tài khoản hơn trong một lần, tăng memory limit của Neo4j:

**Cách 1: Chỉnh `neo4j.conf` (nếu Neo4j được cài cục bộ)**

Tìm file `neo4j.conf` (thường ở `%NEO4J_HOME%\conf\neo4j.conf` trên Windows):

```conf
# Tăng transaction memory limit từ 1G lên 2G
dbms.memory.transaction.total.max=2G
```

Sau đó khởi động lại Neo4j.

**Cách 2: Chỉnh khi khởi chạy Neo4j**

```bash
neo4j --dbms.memory.transaction.total.max=2G
```

---

### 3. **Giảm số lượng tài khoản cần xử lý**

Nếu không muốn dùng batching, giảm `--limit-motif-nodes`:

```bash
# Chỉ xử lý 100 tài khoản nghi ngờ hàng đầu
python -m src.pipeline --skip-trust --recompute-gnn --limit-motif-nodes 100
```

---

## Cài đặt được khuyến nghị

Để đạt cân bằng tốt giữa coverage và performance:

```bash
python -m src.pipeline \
  --skip-trust \
  --recompute-gnn \
  --gnn-batch-size 100000 \
  --limit-motif-nodes 200
```

- Xử lý **200 tài khoản nghi ngờ** (coverage tốt)
- Chia thành batch **50 tài khoản** mỗi transaction (memory-safe)
- Thời gian chạy: ~5-10 phút (tuỳ cấu hình Neo4j)

---

## Theo dõi tiến độ

Pipeline sẽ in log chi tiết:

```
[AML] Processing 200 suspicious nodes in 4 batches (batch_size=50)
[AML] Processing batch 1/4 (50 accounts)...
[AML] Motif fanout: 50 rows
[AML] Motif fanin: 48 rows
...
[AML] Processing batch 2/4 (50 accounts)...
```

---

## Tóm tắt các tùy chọn

| Tùy chọn                | Lệnh                                  | Ghi chú                         |
| ----------------------- | ------------------------------------- | ------------------------------- |
| Chạy nhanh, memory-safe | `--limit-motif-nodes 100`             | Chỉ 100 accounts, 2 batch       |
| Cân bằng                | `--limit-motif-nodes 200`             | 200 accounts, 4 batch           |
| Đầy đủ nhưng chậm       | `--limit-motif-nodes 500` + Neo4j 2GB | 500 accounts, 10 batch, cần 2GB |

---

## Thêm tài liệu

- [Neo4j Memory Management](https://neo4j.com/docs/operations-manual/current/performance/memory-configuration/)
- [Batching in Cypher](https://neo4j.com/docs/cypher-manual/current/clauses/unwind/)
