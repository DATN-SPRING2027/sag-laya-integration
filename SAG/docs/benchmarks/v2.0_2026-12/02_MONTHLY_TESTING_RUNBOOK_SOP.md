# Sổ Tay Quy Trình Kiểm Thử Định Kỳ Hàng Tháng (Monthly Benchmark SOP)

- **Áp dụng từ phiên bản:** `v2.0_2026-12` trở đi
- **Chu kỳ thực hiện:** **1 lần / tháng** (vào cuối chu kỳ phát triển hoặc trước mỗi mốc bảo vệ / phát hành lớn)
- **Hạ tầng chuẩn:** Modal Dedicated GPU `NVIDIA L40S` (48GB VRAM), Profile `ptttai123`, Volume `sag-benchmark-v2-results`

---

## Giai đoạn 1 — Pre-Flight & Đóng băng phiên bản (Offline, ~10 phút)

Trước khi tiêu tốn bất kỳ phút GPU nào, bắt buộc hoàn tất 5 chốt kiểm soát sau:

1. **Đóng băng Commit SHA & Worktree cô lập:**
   - Tạo worktree sạch cho `Dataset` và `sag-laya-integration` từ `origin/main` mới nhất (tuyệt đối không chạy trực tiếp trên nhánh dirty).
   - Ghi lại 2 mã commit SHA vào biểu mẫu của tháng mới `vX.Y_YYYY-MM`.
2. **Chạy Unit Test & Lint toàn bộ khung đo đạc:**
   ```powershell
   cd <Dataset-worktree>
   $env:SAG_ROOT = '<SAG-worktree>\SAG'
   ruff check --select E,F,I,UP,B --ignore E501 benchmark_v2/
   pytest -q benchmark_v2/tests/ test_benchmark_credibility_gates.py test_benchmark_quality.py
   ```
3. **Chạy Cổng Chống Rò Rỉ (Anti-Leakage Gate) trên cả 7 dataset:**
   ```powershell
   python -c "
   from pathlib import Path
   from benchmark_v2.data.loader import SUPPORTED_DATASETS, load_clean_dataset
   from benchmark_v2.data.anti_leakage import run_anti_leakage_gate
   for k in SUPPORTED_DATASETS:
       ds = load_clean_dataset(k, dataset_root=Path('.'))
       cert = run_anti_leakage_gate(ds)
       assert cert.passed, f'{k} failed anti-leakage'
       print(k, len(ds.documents), len(ds.questions), ds.corpus_sha256[:16])
   "
   ```
   - **Điều kiện dừng (Hard Gate):** Nếu bất kỳ bộ nào `leak_ok != True` hoặc `corpus_sha256` đổi ngoài ý muốn so với tháng trước → **DỪNG NGAY**, điều tra nguyên nhân trước khi lên GPU.
4. **Kiểm tra Model & Config Pinning:**
   - Embedder: `Qwen/Qwen3-Embedding-0.6B`
   - Reranker: `BAAI/bge-reranker-v2-m3`
   - Generator: `Qwen/Qwen2.5-7B-Instruct` (`temperature=0.0`, `seed=42`, `max_model_len=16384`)
   - Protocol: `top_k=5`, `warmup_queries=3`, `flexible_k_used=False`, `post_hoc_harness_filtering=False`, `cache_replay_used=False`.
   - Production SAG (`SAG_prod`): `knowledge_worker_enabled=True`, `search_tree_route_min_docs=0`, `decision_provider="disabled"`, `conflict_resolution_job_enabled=False`.

---

## Giai đoạn 2 — Chạy Pilot & Kiểm toán chống Strawman (Modal `L40S`, ~35 phút)

**Tuyệt đối không phóng song song cả 7 bộ ngay từ đầu.** Luôn chạy **Pilot trên 1 bộ chuẩn (`retrievalci_v0`) hoặc 1 bộ khó (`org1_northstar`)** trước:

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:BENCH_MODAL_GPU = 'L40S'
$env:BENCH_SAG_SRC_ROOT = '<SAG-worktree>\SAG\apps\api'

python -m modal run benchmark_v2/modal_runner/modal_app.py `
  --dataset org1_northstar `
  --systems S0_bm25,S4_vanilla_rag,S2_hybrid_rrf,S3_hybrid_rerank,S5_graphrag,S6_hipporag_ppr,S7_raptor_tree,SAG_prod `
  --top-k 5 --warmup-queries 3 --latency-repeats 1 --no-enable-judge `
  --run-id vX_Y_org1_northstar
```

**Checklist kiểm toán Pilot bắt buộc (Anti-Strawman Gate):**
- [ ] `errors == 0` trên mọi hệ thống.
- [ ] `S5_graphrag` và `S6_hipporag_ppr` có `fallback_windows / extraction_windows < 3%` (nếu cao hơn → kiểm tra `max_tokens` cắt cụt JSON hoặc prompt ngay!).
- [ ] `SAG_prod` có `llm_tokens == 0` lúc nạp và kiểm tra log `tree_published` / `tree_status`.
- [ ] `0` vi phạm bất biến độ trễ (`0 <= retrieval_latency_ms <= first_token_ms <= latency_ms`).

---

## Giai đoạn 3 — Chạy Song Song Toàn Bộ Các Dataset Còn Lại (Modal `L40S`, ~25 phút)

Sau khi Pilot vượt 100% checklist trên, phóng song song các bộ còn lại (`retrievalci_v0` với `--latency-repeats 2`; `vn_mteb`, `wixqa_enterprise`, `org2_nova`, `org3_cloudops`, `org4_mediflow` với `--latency-repeats 1`):

```powershell
foreach ($ds in @('vn_mteb','wixqa_enterprise','org2_nova','org3_cloudops','org4_mediflow')) {
  Start-Process powershell -ArgumentList "-NoExit","-Command","
    cd '<Dataset-worktree>';
    `$env:PYTHONUTF8='1'; `$env:PYTHONIOENCODING='utf-8';
    `$env:BENCH_MODAL_GPU='L40S';
    `$env:BENCH_SAG_SRC_ROOT='<SAG-worktree>\SAG\apps\api';
    python -m modal run benchmark_v2/modal_runner/modal_app.py --dataset $ds --systems S0_bm25,S4_vanilla_rag,S2_hybrid_rrf,S3_hybrid_rerank,S5_graphrag,S6_hipporag_ppr,S7_raptor_tree,SAG_prod --top-k 5 --warmup-queries 3 --latency-repeats 1 --no-enable-judge --run-id final_$ds
  "
}
```

---

## Giai đoạn 4 — Tải Dữ Liệu Thô, Tái Xác Minh 100% & Kiểm Soát Hồi Quy (Offline, ~10 phút)

1. **Tải toàn bộ `raw_measurements/` và `audit_*.jsonl` từ Modal Volume:**
   ```powershell
   foreach ($ds in @('final_retrievalci_v0','final_vn_mteb','final_wixqa_enterprise','final_org1_northstar','final_org2_nova','final_org3_cloudops','final_org4_mediflow')) {
     python -m modal volume get sag-benchmark-v2-results "$ds/raw_measurements" "reports/benchmark_v2/$ds/" --force
   }
   ```
2. **Tổng hợp báo cáo Master 7×8 & Chạy xác minh độc lập 100%:**
   ```powershell
   python benchmark_v2/aggregate_master.py --reports-root reports/benchmark_v2 --output-dir reports/benchmark_v2
   python benchmark_v2/verify_100pct_accuracy.py
   python benchmark_v2/build_detailed_report.py
   ```
   - **Bắt buộc:** `verification_100pct_certificate.json` phải đạt `"verified_100pct": true`, `"total_errors": 0`, `"total_latency_invariant_violations": 0`, `"failure_count": 0`.
3. **Ngưỡng chặn hồi quy so với phiên bản tháng trước (`v2.0_2026-12` Baseline):**

| Tiêu chí Regression Gate | Baseline `v2.0_2026-12` | Ngưỡng cảnh báo / Chặn |
| :--- | --: | :--- |
| `SAG_prod` Macro `nDCG@5` (7 bộ) | `80.45%` | Không được tụt quá `-1.5pp` (`< 78.95%`) |
| `SAG_prod` Hard-4 `nDCG@5` (`org1–4`) | `67.86%` | Không được tụt quá `-2.0pp` (`< 65.86%`) |
| `SAG_prod` Multi-Doc `Cit F1` (`|G|≥2`) | `54.76%` | Phải duy trì vượt có ý nghĩa thống kê `S3` ($p < 0.05$) |
| `SAG_prod` số trận thua `0L` vs 7 đối thủ | `0L / 49` | Không được phát sinh trận thua mới có ý nghĩa thống kê |
| `SAG_prod` Ingest LLM Tokens | `0` | Bắt buộc giữ nguyên **`0`** |
| `SAG_prod` Avg E2E p95 Latency | `3,259 ms` | Không được tăng quá `+20%` (`> 3,910 ms`) |
| `SAG_prod` Active Leiden Tree Rate | `6 / 7` datasets | Không được thấp hơn `6 / 7` (mục tiêu tháng sau: `7 / 7`) |

---

## Giai đoạn 5 — Đóng Gói Phiên Bản Tháng & Mở PR

1. Tạo thư mục mới `SAG/docs/benchmarks/vX.Y_YYYY-MM/` (không xóa hoặc ghi đè `v2.0_2026-12/`).
2. Lưu `01_FULL_BENCHMARK_TESTING_REPORT.md`, `02_MONTHLY_TESTING_RUNBOOK_SOP.md`, bản chụp `metrics/`, và cập nhật bộ 5 sơ đồ HTML trong `diagrams/` (kiểm tra hiển thị trực quan trên trình duyệt, 0 lỗi console, 0 chồng chéo nhãn).
3. Cập nhật bảng lịch sử trong `SAG/docs/benchmarks/README.md`.
4. Commit lên nhánh riêng `docs/<Owner>-benchmark-vX-Y-YYYY-MM`, push và mở PR, xác nhận GitHub Actions CI xanh 100%.

---

## Phụ lục — Kế hoạch mở rộng Phase B (Cross-Family Judge) & Stress-Test Chiều Sâu (`v2.1_2027-01`)

1. **Chấm bổ sung Phase B LLM Judge (không cần chạy lại Phase A):** Dùng model Cross-Family từ 24B trở lên (ví dụ `Mistral-Small-24B` / `Llama-3.3-70B` / frontier API) chấm trực tiếp trên các file `raw_measurements/*_pass1.jsonl` đã lưu, bổ sung 3 cột `Faithfulness`, `Relevance`, `Correctness (1–5)` và Pairwise A/B mù hai chiều.
2. **Bổ sung 2 Stress-Test Chiều Sâu ở `v2.1_2027-01`:**
   - **True Bridge Multi-Hop ($n \ge 100$):** Câu hỏi chỉ chứa thực thể A, tài liệu 1 nối A → B, tài liệu 2 chứa đáp án gắn với B (không chứa từ khóa A) để đo tách biệt `Bridge-Hop Recall@5` giữa `DenseGraph + Propagation v2` của SAG và tìm kiếm phẳng 1 bước của `S3_hybrid_rerank`.
   - **Temporal / Superseded Conflict Governance ($n \ge 100$):** Mở rộng nhóm `contradiction` từ $n=26$ lên $n \ge 100$ cặp tài liệu trùng từ vựng khác trạng thái (`APPROVED` vs `SUPERSEDED`/`DRAFT`) để kiểm định thống kê $p < 0.01$ cho `Active-Authority Rank-1 Rate`.
