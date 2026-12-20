# SAG Monthly Benchmark Release — `v2.0_2026-12`

- **Phiên bản kiểm thử:** `v2.0_2026-12` (Đợt đo đạc chuẩn hóa đầu tiên — Zero-Leakage Same-Hardware Baseline)
- **Ngày hoàn tất & kiểm toán:** `2026-12-20` (UTC)
- **Mã nguồn liên kết:**
  - SAG Production Fix PR: `DATN-SPRING2027/sag-laya-integration` **PR #108** (`fix/Tai-routing-tree-quality-gates` — CI PASS 100%)
  - Dataset Benchmark v2 & Full Raw Data PR: `DATN-SPRING2027/Dataset` **PR #25** (`feat/Tai-clean-benchmark-v2` — CI PASS 100%)
- **Chứng chỉ xác minh 100%:** `verified_100pct: true` — **3,008 / 3,008** lượt truy vấn thô tái tính độc lập, **`0` lỗi**, **`0` vi phạm bất biến độ trễ**, **`0` sai lệch số học**.

---

## Điều hướng nhanh (Quick Navigation)

### 1. Tài liệu báo cáo & Quy trình chuẩn (SOP)
- **[01_FULL_BENCHMARK_TESTING_REPORT.md](./01_FULL_BENCHMARK_TESTING_REPORT.md)** — Báo cáo kỹ thuật đầy đủ toàn diện: công thức sửa lỗi, phần cứng cố định, kiến trúc 8 hệ thống, ma trận 7×8 đầy đủ, bằng chứng phân tầng Flat vs Deep (`+12.57pp` Multi-Doc Cit F1, $p=0.0010$), phân tích `S3_hybrid_rerank` vs `SAG_prod`, Ablation Study, 4 bản sửa lỗi SAG production, kiểm toán forensic và ranh giới trung thực.
- **[02_MONTHLY_TESTING_RUNBOOK_SOP.md](./02_MONTHLY_TESTING_RUNBOOK_SOP.md)** — Sổ tay vận hành quy trình kiểm thử định kỳ 1 lần/tháng (Pre-flight, Modal `L40S` commands, chống strawman, kiểm toán 100% offline, ngưỡng chặn hồi quy cho phiên bản `v2.1_2027-01`).

### 2. Bộ 5 Sơ đồ & Phòng thí nghiệm tương tác chuẩn kỹ thuật (`diagrams/` — Mở trực tiếp bằng trình duyệt)
1. **[01_testing_pipeline_architecture.html](./diagrams/01_testing_pipeline_architecture.html)** — Sơ đồ kiến trúc quy trình kiểm thử hàng tháng & hạ tầng Modal `NVIDIA L40S` loopback (bấm vào từng khối để xem thông số kỹ thuật chi tiết).
2. **[02_rag_graphrag_sag_algorithms.html](./diagrams/02_rag_graphrag_sag_algorithms.html)** — Sơ đồ 4 tab so sánh chi tiết thuật toán của toàn bộ **8 hệ thống** (`S0/S4/S2/S3` Classical & Advanced RAG · `S5/S6/S7` GraphRAG/HippoRAG 2/RAPTOR · `SAG_prod` Zero-LLM-Ingest · Bảng đánh đổi kiến trúc).
3. **[03_scoring_verification_algorithm.html](./diagrams/03_scoring_verification_algorithm.html)** — **Sơ đồ chuyên biệt minh họa Thuật toán Chấm điểm & Kiểm toán 5 tầng** (Fixed-K BEIR/MTEB, Nhánh Refusal/Inline Citation, Bất biến độ trễ, Paired Bootstrap 2,000 mẫu, kèm **Ví dụ tính toán từng bước Worked Trace** so sánh trực diện với lỗi `flexible_k` cũ).
4. **[04_benchmark_results_dataviz.html](./diagrams/04_benchmark_results_dataviz.html)** — Bảng biểu đồ dữ liệu thực đo (Macro vs Hard-4 `nDCG@5`, biểu đồ đảo chiều **Flat vs Deep Crossover**, đường biên **Pareto Efficiency**, và **Heatmap 7×8** kèm bảng số liệu ẩn/hiện).
5. **[05_scoring_geometry_interactive_lab.html](./diagrams/05_scoring_geometry_interactive_lab.html)** — **Phòng thí nghiệm Vật lý & Hình học tương tác cho Thuật toán Chấm điểm** (Đòn bẩy logarit `nDCG@5` & bẫy cưa khung `flexible_k`, Bản đồ đường đồng mức núi `F1`, Tứ diện 3D bất biến độ trễ & Đường đua p95 L40S, Mưa hạt `Sign-Flip` 2,000 lần, và Đa giác 5 trục cho toàn bộ 8 hệ thống thật).

### 3. Dữ liệu chứng thực đi kèm (`metrics/`)
- [`metrics/master_summary.csv`](./metrics/master_summary.csv) — 56 dòng dữ liệu phẳng (7 datasets × 8 systems).
- [`metrics/flat_vs_deep_breakdown.json`](./metrics/flat_vs_deep_breakdown.json) — Phân tách 319 câu hỏi theo `|G|=1` vs `|G|≥2`, `single_hop`, `multi_hop`, `contradiction`, `Hard-4` kèm Paired Bootstrap p-value.
- [`metrics/sag_ablation_retrievalci_v0.json`](./metrics/sag_ablation_retrievalci_v0.json) — Dữ liệu Ablation Study (`S1_dense`, `SAG_base`, `SAG_graph_tree`/`SAG_prod`, `SAG_full`).
- [`metrics/verification_100pct_certificate.json`](./metrics/verification_100pct_certificate.json) — Chứng chỉ tái tính độc lập 3,008 dòng JSONL.
- [`metrics/master_forensic_audit.json`](./metrics/master_forensic_audit.json) — Chứng chỉ đồng nhất phần cứng, mô hình và cổng chống rò rỉ.
