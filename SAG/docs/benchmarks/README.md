# SAG Monthly Benchmark Archive (`SAG/docs/benchmarks/`)

Thư mục này là **kho lưu trữ chính thức theo phiên bản hàng tháng (Monthly Versioned Benchmark Registry)** của hệ thống **SAG (Structured Augmented Generation)**.

Do mỗi chu kỳ đánh giá toàn diện (7 bộ dữ liệu × 8 hệ thống đối chiếu trên GPU chuyên dụng Modal `NVIDIA L40S`) tốn nhiều giờ GPU và công sức kiểm toán forensic, nhóm duy trì quy ước **chạy chuẩn hóa 1 lần / tháng** và đóng gói mỗi đợt chạy thành một thư mục bất biến độc lập `vX.Y_YYYY-MM/` để:
1. Theo dõi chính xác tiến bộ hoặc hồi quy (regression) của SAG qua từng tháng trên **cùng 1 tập chuẩn cố định**.
2. Giữ nguyên vẹn toàn bộ số liệu, chứng chỉ SHA-256, sơ đồ quy trình/thuật toán và dữ liệu đối chiếu với các kiến trúc RAG / GraphRAG / HippoRAG / RAPTOR.
3. Bảo đảm tính trung thực khoa học và khả năng tái lập 100% phục vụ bảo vệ Đồ án Tốt nghiệp (DATN) và kiểm toán kỹ thuật.

---

## Lịch sử phiên bản đo đạc (Monthly Release Ledger)

| Phiên bản | Thời điểm | Phần cứng & Stack cố định | Phạm vi đo | Kết quả cốt lõi (`SAG_prod`) | Trạng thái xác minh | Tài liệu chi tiết |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`v2.0_2026-12`** *(Baseline #1)* | `2026-12-20` | Modal `NVIDIA L40S` (48GB) · `Qwen3-Embedding-0.6B` · `bge-reranker-v2-m3` · `Qwen2.5-7B-Instruct` (`temp=0.0`) | **7 datasets × 8 systems** (`885` docs, `326` Qs, `3,008` raw rows) | Macro `nDCG@5 = 80.45%` · Hard-4 `67.86%` · **Cit F1 `#1 = 54.57%`** · **Multi-Doc Cit F1 `+12.57pp` vs S3 ($p=0.0010$)** · **E2E p95 `#1 = 3.26s`** · **`0` Ingest LLM tokens** · **`0L / 49` pairs** | **`VERIFIED 100%`** (`0` lỗi, `0` sai lệch) | [v2.0_2026-12/README.md](./v2.0_2026-12/README.md) |
| *`v2.1_2027-01` (Dự kiến)* | *`2027-01`* | *Cùng stack `L40S` + dự kiến bổ sung Stress-Test chiều sâu (Bridge Multi-Hop + Conflict $n \ge 100$) & Phase B Judge 24B+* | *7 bộ chuẩn + Deep Stress-Test* | *Chưa chạy* | *Planned* | Theo [SOP hàng tháng](./v2.0_2026-12/02_MONTHLY_TESTING_RUNBOOK_SOP.md) |

---

## Quy ước đặt tên & Nguyên tắc bất biến giữa các tháng

1. **Đặt tên thư mục phiên bản:** `v<major>.<minor>_<YYYY-MM>/` (ví dụ `v2.0_2026-12/`, `v2.1_2027-01/`). Không bao giờ ghi đè thư mục của tháng cũ.
2. **Bất biến phần cứng & mô hình:** Chỉ so sánh trực tiếp 2 phiên bản tháng khi chạy trên cùng GPU (`NVIDIA L40S`), cùng bộ Embedder/Reranker/Generator, cùng `top_k=5`, cùng công thức Fixed-K BEIR/MTEB (`flexible_k=False`). Nếu nâng cấp model hoặc GPU, phải ghi rõ vào bảng chuyển đổi và không trộn thẳng bảng cũ.
3. **Liên kết dữ liệu thô:**
   - Dữ liệu thô đầy đủ (`raw_measurements/*.jsonl`, `audit_*.jsonl`, ~29 MB) của `v2.0_2026-12` được lưu trên repository `DATN-SPRING2027/Dataset` (PR #25: `reports/benchmark_v2/`) và trên Modal Volume `sag-benchmark-v2-results`.
   - Repository `SAG` lưu trọn bộ báo cáo kỹ thuật đầy đủ, SOP hàng tháng, 5 sơ đồ HTML/SVG trực quan tương tác, và bản chụp dữ liệu tổng hợp đã chứng thực (`metrics/`).
