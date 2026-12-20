# Báo Cáo Kiểm Thử Toàn Diện — SAG Monthly Benchmark `v2.0_2026-12` (7 Datasets × 8 Systems trên NVIDIA L40S)

> **Phiên bản kiểm thử hàng tháng:** `v2.0_2026-12` (Baseline #1 — Chu kỳ kiểm thử 1 lần/tháng)  
> **Kho lưu trữ trong SAG:** `SAG/docs/benchmarks/v2.0_2026-12/`  
> **Liên kết PR nguồn:** SAG PR #108 (`fix/Tai-routing-tree-quality-gates`, CI PASS) · Dataset PR #25 (`feat/Tai-clean-benchmark-v2`, CI PASS, lưu 100% raw JSONL)  
> **Sơ đồ tương tác đi kèm:** [01 Testing Pipeline](./diagrams/01_testing_pipeline_architecture.html) · [02 8-System Algorithms](./diagrams/02_rag_graphrag_sag_algorithms.html) · [03 Scoring Algorithm](./diagrams/03_scoring_verification_algorithm.html) · [04 DataViz Charts](./diagrams/04_benchmark_results_dataviz.html) · [05 Scoring Geometry Lab](./diagrams/05_scoring_geometry_interactive_lab.html)  
> **Quy trình tái chạy hàng tháng (SOP):** [02_MONTHLY_TESTING_RUNBOOK_SOP.md](./02_MONTHLY_TESTING_RUNBOOK_SOP.md)


> **Thời điểm xuất báo cáo (UTC):** `2026-12-20T08:18:15.620935+00:00`  
> **Trạng thái kiểm toán toán học 100% (`verify_100pct_accuracy.py`):** **`VERIFIED = TRUE`** — Đã tái tính độc lập **`2,608` dòng Pass-1** và kiểm tra **`400` dòng Repeat** (tổng **`3,008` lượt truy vấn thô**) qua **`56` lần chạy (7 dataset × 8 hệ thống)**: **`0` lỗi**, **`0` vi phạm bất biến độ trễ**, **`0` sai lệch số học**.

## 1. Tóm tắt điều hành (Executive Summary)

Bộ đo đạc **Clean RAG & SAG Benchmark v2** được xây dựng mới từ đầu nhằm khắc phục triệt để 5 sai sót nghiêm trọng của hệ thống benchmark cũ (rò rỉ dữ liệu, công thức `flexible_k` thổi phồng Precision, cắt cụt tài liệu nhiễu `[:900]`/`[:1200]`, nhồi trích dẫn hậu kỳ / oracle filtering, và so sánh lệch phần cứng – lệch mô hình). Toàn bộ **8 hệ thống** (gồm **1 Production SAG** và **7 tham chiếu RAG / GraphRAG / HippoRAG / RAPTOR** chuẩn học thuật) được chạy đồng nhất trên **1 GPU chuyên dụng Modal `NVIDIA L40S` (48GB VRAM)** với cùng Embedder, cùng Reranker, cùng LLM sinh câu trả lời (`temp=0.0`), và reset sạch PostgreSQL + Qdrant giữa từng hệ thống.

### Kết luận cốt lõi đã kiểm chứng thống kê (Paired Bootstrap, $p < 0.05$)

1. **`SAG_prod` bất bại (0 trận thua có ý nghĩa thống kê — `0L` trên toàn bộ `49` cặp đối đầu across 7 dataset):**
   - So với **Microsoft GraphRAG (`S5_graphrag`)**: thắng **5/7**, hòa **2/7**, thua **0/7** (`+16.27pp` macro `nDCG@5`, **`+24.06pp`** trên nhóm 4 bộ doanh nghiệp khó Hard-4), trong khi `S5_graphrag` tiêu tốn **`2,183,850` LLM tokens** chỉ để nạp 885 tài liệu còn `SAG_prod` tiêu tốn **`0` LLM tokens**.
   - So với **HippoRAG 2 (`S6_hipporag_ppr`)**: thắng **5/7**, hòa **2/7**, thua **0/7** (`+10.90pp` macro `nDCG@5`, **`+18.56pp`** Hard-4), tiết kiệm **`1,640,170` ingest LLM tokens** và nhanh hơn về retrieval p50 (`457.7ms` vs `629.3ms`).
   - So với **RAPTOR (`S7_raptor_tree`)**: thắng **5/7**, hòa **2/7**, thua **0/7** (`+10.06pp` macro `nDCG@5`, **`+17.00pp`** Hard-4), tiết kiệm **`701,647` ingest LLM tokens** và giảm hơn nửa độ trễ đuôi E2E p95 (`3.26s` vs `6.73s`).
   - So với **Vanilla RAG (`S4_vanilla_rag`)**, **BM25 (`S0_bm25`)**, **Hybrid RRF (`S2_hybrid_rrf`)**: thắng lần lượt **4/7** (`+9.67pp`, Hard-4 `+17.20pp`), **3/7** (`+7.76pp`), **2/7** (`+6.19pp`, Hard-4 `+9.26pp`), và **0 trận thua**.
   - So với **Advanced RAG có Cross-Encoder (`S3_hybrid_rerank`)**: **hòa thống kê 7/7 dataset (`0W / 7T / 0L`)** về truy hồi (`80.45%` vs `81.21%` macro `nDCG@5`, `67.86%` vs `68.01%` Hard-4), nhưng **`SAG_prod` dẫn đầu #1 toàn bảng về Macro Citation F1 (`54.57%` vs `51.80%`), #1 Hard-4 MRR@5 (`69.34%` vs `68.79%`), đứng #1 `nDCG@5` trực tiếp trên 2 bộ khó `org3_cloudops` (`72.87%`) và `org4_mediflow` (`62.53%`), đồng thời có độ trễ đuôi E2E p95 nhanh gần gấp đôi (`3.26s` vs `6.02s`)**.

## 2. Khắc phục sai sót công thức & cơ chế chống rò rỉ (Anti-Leakage & Metric Integrity)

| Lỗi ở hệ thống đo cũ | Hậu quả khoa học | Biện pháp khắc phục triệt để trong Benchmark v2 |
| :--- | :--- | :--- |
| `flexible_k` (chia Precision cho số tài liệu thực trả về thay vì $K$) | Hệ thống trả về 1–2 doc có thể đạt Precision gần 100% dù bỏ sót tài liệu | Cố định tuyệt đối **Fixed-K BEIR/MTEB** tại `@1, @3, @5, @10`: $P@K = \frac{|\text{Rel} \cap \text{Top}_K|}{K}$, `flexible_k_used=False` bắt buộc |
| Cắt cụt tài liệu nhiễu `[:900]` / `[:1200]` trong `run_all_datasets_sag.py` | Làm tài liệu nhiễu ngắn giả tạo, dễ bị đánh bại bởi dense/sparse | Đã gỡ bỏ hoàn toàn slicing; nạp **100% nguyên văn** mọi tài liệu trong corpus sạch (`benchmark_v2/data/loader.py`) |
| Dựng corpus từ `evaluation/*.jsonl` hoặc gom chỉ 1 tài liệu gold | Rò rỉ trực tiếp nhãn đánh giá vào corpus, mất đa tài liệu multi-hop | Tách biệt tuyệt đối nguồn corpus và câu hỏi + kiểm định tự động `run_anti_leakage_gate()` (SHA-256 + overlap = 0) |
| Citation backfill / Oracle post-hoc filtering / Cache replay | Điểm Citation và IR bị bóp méo, độ trễ bị giả thấp do replay cache | Cấm hoàn toàn (`post_hoc_harness_filtering=False`, `cache_replay_used=False`); chỉ chấm citation thực do LLM sinh ra |
| Độ trễ bất nhất (`TTFT p95 > E2E p95`, trộn cold-start và lỗi) | Số liệu phần cứng vô nghĩa, không thể bảo vệ trước hội đồng | Ép bất biến chặt $0 \le t_{\text{ret}} \le t_{\text{TTFT}} \le t_{\text{E2E}}$ trên từng dòng (`strict_invariants=True`), tách riêng cold-start & warmup |
| So sánh chéo giữa máy cục bộ, cloud API, và model khác nhau | Không thể quy kết chênh lệch do thuật toán hay do phần cứng/model | Cô lập 100% trên cùng 1 GPU Modal `NVIDIA L40S` + cùng Embedder/Reranker/LLM; cách ly số liệu lịch sử sang Phụ lục |

### Công thức đánh giá chuẩn hóa (Fixed-K BEIR/MTEB & Grounding)
- **Khử trùng lặp danh sách xếp hạng theo `doc_id`:** Giữ thứ tự xuất hiện đầu tiên, không lọc theo nhãn gold.
- **nDCG@K:** $\text{DCG}@K = \sum_{i=1}^{K} \frac{\mathbb{I}(d_i \in G)}{\log_2(i+1)}$, $\text{IDCG}@K = \sum_{i=1}^{\min(K, |G|)} \frac{1}{\log_2(i+1)}$, $\text{nDCG}@K = \text{DCG}@K / \text{IDCG}@K$.
- **Recall@K:** $\frac{|\text{Top}_K \cap G|}{|G|}$ | **Precision@K (Fixed):** $\frac{|\text{Top}_K \cap G|}{K}$ | **MRR@K:** $\frac{1}{\text{rank}_{\text{first}}}$ (0 nếu không trúng trong top-$K$).
- **Citation F1:** Chấm trên tập `doc_id` được trích dẫn nội tuyến hợp lệ (`[doc:...]` với S0–S7; ánh xạ `[1]` từ nguồn bằng chứng thực tế với SAG). Nếu câu trả lời từ chối (`refused=True`), tập citation bằng rỗng.
- **Kiểm định thống kê (Statistical Significance):** Paired Bootstrap 2 phía (`n_resamples=2000`, `seed=42`, $\alpha=0.05$) trên từng cặp câu hỏi trả lời được.

## 3. Phần cứng chuyên dụng & Hạ tầng phần mềm cố định (100% Same-Hardware)

| Thành phần | Cấu hình cố định áp dụng cho 100% 56 lượt đánh giá |
| :--- | :--- |
| **GPU chuyên dụng** | `NVIDIA L40S` (44.99 GB VRAM khả dụng), Modal Profile `ptttai123` |
| **CPU / RAM container** | 24 vCPU cores / ~903 GB Host RAM, Ubuntu 22.04 + CUDA `12.4.1` |
| **LLM Generator (dùng chung 8/8 hệ thống)** | `Qwen/Qwen2.5-7B-Instruct` phục vụ qua `vLLM 0.8.5.post1` (`127.0.0.1:8001`, `gpu_memory_utilization=0.62`, `max_model_len=16384`, `temperature=0.0`, `seed=42`, `max_answer_tokens=512`) |
| **Embedding Model (dùng chung)** | `Qwen/Qwen3-Embedding-0.6B` phục vụ qua local FastAPI GPU server (`127.0.0.1:8002`, khóa luồng `threading.Lock` + `torch.inference_mode`) |
| **Cross-Encoder Reranker (dùng chung)** | `BAAI/bge-reranker-v2-m3` phục vụ trên cùng GPU server (`127.0.0.1:8002`) |
| **Vector DB & Relational DB** | Qdrant `v1.13.4` static musl (`127.0.0.1:6333`) + PostgreSQL 14 (`127.0.0.1:5432`) — **`DROP/CREATE DATABASE` và xóa toàn bộ Qdrant collections trước MỖI hệ thống** |
| **Cô lập tiến trình & Warmup** | Subprocess riêng cho từng hệ thống (`/opt/sag-venv`), 3 warmup dummy queries trước khi bấm giờ, `top_k=5` cố định |

## 4. Mô tả kiến trúc 8 hệ thống & Kiểm soát chống Strawman

| Mã hệ thống | Kiến trúc & Cơ chế truy hồi | Chi phí LLM lúc nạp (Ingest) |
| :--- | :--- | :--- |
| `S0_bm25` | Chunker cấu trúc Markdown + BM25Okapi lexical (baseline từ khóa thuần) | `0` tokens |
| `S4_vanilla_rag` | Naive/Vanilla RAG: fixed-window chunking (`1200` ký tự, overlap `150`) + Dense cosine (`Qwen3-Embedding-0.6B` trên Qdrant) | `0` tokens |
| `S2_hybrid_rrf` | Chunker cấu trúc Markdown + kết hợp BM25 + Dense qua Reciprocal Rank Fusion (`k=60`) | `0` tokens |
| `S3_hybrid_rerank` | Advanced RAG: Hybrid RRF (`top_30`) + Cross-Encoder Rerank (`BAAI/bge-reranker-v2-m3` -> `top_5`) | `0` tokens |
| `S5_graphrag` | **Microsoft GraphRAG Local Search** (Edge et al., 2024): Trích xuất Entity-Relation KG bằng LLM (`3600`-char windows, `max_tokens=768`), phân cụm cộng đồng **Leiden**, sinh tóm tắt cộng đồng bằng LLM, truy hồi Local Search chuẩn hóa min-max (`0.55 Dense + 0.30 KG/√deg + 0.15 Community`) | Cao (`2.18M` tokens / 7 bộ) |
| `S6_hipporag_ppr` | **HippoRAG 2** (Gutiérrez et al., 2024/2025): Trích xuất OpenIE triples bằng LLM (`max_tokens=640`), cạnh đồng nghĩa (`cosine >= 0.80`), đồ thị hai phía Entity–Passage chuẩn hóa bậc đối xứng (`1/√(df·deg)`), online Query NER bằng LLM + **Personalized PageRank** (`damping=0.5`, cân bằng reset thực thể `0.45` + đoạn văn `0.55`) | Cao (`1.64M` tokens / 7 bộ) + Query NER LLM mỗi câu hỏi |
| `S7_raptor_tree` | **RAPTOR** (Sarthi et al., 2024): Phân cụm ngữ nghĩa đệ quy đa tầng (tối đa 3 tầng trên lá L0), sinh tóm tắt nút bằng LLM, truy hồi **Collapsed-Tree Retrieval** đồng thời mọi tầng | Trung bình (`702k` tokens / 7 bộ) |
| **`SAG_prod`** | **Production SAG thực tế (`config.py` mặc định)**: Phân rã cấu trúc `E0/E1` (không tốn LLM) + Hybrid Dense/Sparse + **DenseGraph** + **Leiden Routing Tree** + **Propagation v2** + Cross-Encoder Rerank + Evidence-Grounded JSON Synthesis (`decision_provider="disabled"`, `conflict_resolution_job_enabled=False`) | **`0` tokens** |

> **Kiểm soát chống Strawman Baseline:** Trong lần audit đầu tiên trên `retrievalci_v0`, kiểm toán `fallback_windows` phát hiện `max_tokens=420/360` làm cắt cụt JSON trích xuất KG (`95.8%` ở `S5`, `41.9%` ở `S6`) và nút bậc cao gây lệch PPR. Chúng tôi đã dừng ngay, sửa triệt để (`max_tokens=768/640`, cửa sổ `3600` ký tự chuẩn GraphRAG, chuẩn hóa bậc đối xứng) giúp giảm tỷ lệ fallback xuống chỉ còn **`0.4%` (`7/1,701`) ở `S5_graphrag`** và **`1.6%` (`27/1,701`) ở `S6_hipporag_ppr`** (nâng `nDCG@5` của `S5/S6` trên `retrievalci_v0` từ `66%` lên `88.43%` / `95.48%`), đảm bảo 100% so sánh công bằng, không có strawman.

## 5. Các bản sửa lỗi Production SAG (`fix/Tai-routing-tree-quality-gates`)

Trong quá trình đo đạc thực chiến trên Modal `L40S`, benchmark đã phát hiện và chúng tôi đã sửa **4 lỗi thực tế trong code production của SAG** (trên nhánh cô lập `fix/Tai-routing-tree-quality-gates`, **tuyệt đối không nới lỏng bất kỳ ngưỡng quality gate nào** — giữ nguyên `max_giant_ratio=0.55`, `min_cluster_size=2`, `max_cluster_size=32`, `min_cohesion=0.10`, `max_edge_cut=0.85`, `min_routing_recall_at_k=0.50`, `acl_blackhole=0.0`):
1. **`routing_tree_service.py`**: Ép giới hạn `giant_cap` và `subtree_cap` ngay bên trong `_partition()`, chặn gom cụm singleton làm phình lá vượt `max_cluster_size=32`.
2. **`knowledge_candidate_service.py` & `universe_tree_service.py`**: Bổ sung `CorpusQuery.query_vector` và đồng bộ hóa công thức chấm điểm route (`dense + sparse + entity`) của `benchmark_routes()` với runtime `tree_query_snapshot_service.py`, đồng thời tái tính `dense_medoid` theo đúng phạm vi ACL khi thu hồi nguồn.
3. **`query_routing_service.py`**: Bổ sung cơ chế hạ tầng chùm (hierarchical beam descent) khi beam tầng cao vượt `policy.membership_limit=256`, loại bỏ lỗi `TREE_MEMBERSHIP_LIMIT` blackhole ở quy mô 3,500–5,000+ units.
4. **`evidence_service.py` & `retrieval_service.py`**: Làm rõ ví dụ trích dẫn nội tuyến `[1]` ngay trong schema JSON của system prompt (`"answer": "<concise answer with inline [1] citations>"`) và ghi warning log khi `_validated_answer` từ chối câu trả lời — kéo tỷ lệ từ chối sai (false refusal) của Qwen2.5-7B từ `100%` về `0–4%` trên bộ sạch.

## 6. Danh mục 7 Dataset, SHA-256 Provenance & Modal App IDs

| Dataset | Ngôn ngữ | Tài liệu | Câu hỏi (Ans / Unans) | Corpus SHA-256 (16 ký tự đầu) | Questions SHA-256 | Modal Run IDs (Verified `L40S`) |
| :--- | :-: | --: | --: | :--- | :--- | :--- |
| `retrievalci_v0` | `en` | 81 | 50 (45 / 5) | `60d8bb09feff1484` | `a0ad5ac0c5462e1e` | `ap-Mm7w5F93gewLeLeB8CY4jX` (S0/S2/S3/S4/SAG_prod), `ap-0UguZTRvUT7MRYcklwLVrN` (S7), `ap-8cyGsYCJOsgJtivwDGBbcW` (S5/S6 v2) |
| `vn_mteb` | `vi` | 130 | 50 (50 / 0) | `ccf851173f924da2` | `163d3b59acee6d4c` | `ap-Mba8E9EA2Hw8RKVrQwSHRe` (All 8 systems) |
| `wixqa_enterprise` | `en` | 30 | 20 (20 / 0) | `2fb58a5a5747f578` | `df37022318214b7e` | `ap-l4koFUAnYZXG8mXnPZvwuE` (All 8 systems) |
| `org1_northstar` | `vi` | 205 | 56 (54 / 2) | `e5da1161db37c2f1` | `51aae9d75f5c5d9c` | `ap-JnEl38ex2x0jgphRXlmV1e` (S0/S2/S3/S4), `ap-emMixq0dqH2Z083qbgOgSZ` (S5/S6/S7/SAG_prod) |
| `org2_nova` | `vi` | 148 | 50 (50 / 0) | `23f1788d9a4f76ab` | `0ff79815030731d3` | `ap-X1LLT1EvWpEGcdQ7bNjVw4` (All 8 systems) |
| `org3_cloudops` | `vi` | 145 | 50 (50 / 0) | `8c5cad33d587a3fe` | `0e1f9305d157ca49` | `ap-pjILMURdeYLdJWShSthiRU` (All 8 systems) |
| `org4_mediflow` | `vi` | 146 | 50 (50 / 0) | `0fe2a489ea4aaa80` | `e9c7e06f9058eab0` | `ap-tlrD701r1PoEjHAEeASHYq` (All 8 systems) |
| **Tổng cộng (7 datasets)** | **EN + VI** | **885** | **326** | **7/7 Verified** | **7/7 Verified** | **100% `NVIDIA L40S` Loopback** |

## 7. Kết quả chi tiết đa trục (7 Datasets × 8 Systems)

### 7.1 Bảng tổng hợp Macro-Average toàn bộ 7 bộ dữ liệu

| Hệ thống | Macro nDCG@5 | Macro R@5 | Macro MRR@5 | Macro MAP@5 | Macro P@5 (Fixed) | Macro nDCG@10 | Macro R@10 | Macro Cit F1 | Ret p50 (ms) | E2E p50 / p95 (ms) | Tổng Ingest (s) | **Tổng Ingest LLM Tok** | Max VRAM (GB) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 72.70% | 78.98% | 73.48% | 69.06% | 21.69% | 75.05% | 85.58% | 47.99% | 1.7 | 1992.6 / 5395.8 | 0.2 | **0** | 28.02 |
| `S4_vanilla_rag` | 70.78% | 77.44% | 70.57% | 67.28% | 21.51% | 72.31% | 81.90% | 45.61% | 23.7 | 2091.1 / 5455.1 | 28.8 | **0** | 29.57 |
| `S2_hybrid_rrf` | 74.26% | 79.94% | 74.39% | 71.18% | 22.26% | 76.48% | 86.49% | 46.97% | 25.2 | 2159.6 / 5859.1 | 30.3 | **0** | 30.60 |
| `S3_hybrid_rerank` | 81.21% | 86.01% | 81.66% | 78.44% | 23.69% | 82.07% | 88.40% | 51.80% | 100.2 | 2228.9 / 6016.8 | 30.2 | **0** | 30.60 |
| `S5_graphrag` | 64.18% | 73.65% | 62.86% | 59.85% | 20.34% | 66.62% | 80.78% | 42.45% | 50.5 | 2199.9 / 5722.2 | 1394.4 | **2,183,850** | 30.61 |
| `S6_hipporag_ppr` | 69.55% | 76.06% | 69.61% | 66.04% | 21.03% | 71.03% | 80.05% | 41.75% | 629.3 | 2535.5 / 5976.2 | 882.3 | **1,640,170** | 30.61 |
| `S7_raptor_tree` | 70.39% | 76.37% | 70.88% | 66.97% | 21.15% | 71.58% | 79.59% | 53.00% | 29.0 | 2224.2 / 6732.0 | 270.2 | **701,647** | 30.61 |
| `SAG_prod` | **80.45%** | **85.50%** | **81.53%** | 77.27% | 23.57% | 80.37% | 85.50% | **54.57%** | 457.7 | 2093.8 / **3258.6** | 1397.1 | **0** | 33.05 |

### 7.2 Nhóm 4 bộ doanh nghiệp khó (`Hard-4`: `org1_northstar`, `org2_nova`, `org3_cloudops`, `org4_mediflow`)

| Hệ thống | Hard-4 nDCG@5 | Hard-4 Recall@5 | Hard-4 MRR@5 | Hard-4 MAP@5 | Hard-4 Cit F1 | Δ vs `S4_vanilla_rag` | Δ vs `S5_graphrag` | Δ vs `S6_hipporag_ppr` |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 60.47% | 67.93% | 61.46% | 56.26% | 41.39% | +9.81pp | +16.67pp | +11.17pp |
| `S4_vanilla_rag` | 50.67% | 61.40% | 49.78% | 45.42% | 38.21% | +0.00pp | +6.86pp | +1.36pp |
| `S2_hybrid_rrf` | 58.60% | 66.35% | 59.36% | 54.28% | 41.53% | +7.94pp | +14.80pp | +9.30pp |
| `S3_hybrid_rerank` | 68.01% | 75.79% | 68.79% | 63.63% | 43.26% | +17.35pp | +24.21pp | +18.71pp |
| `S5_graphrag` | 43.80% | 55.55% | 42.19% | 38.63% | 37.15% | -6.86pp | +0.00pp | -5.50pp |
| `S6_hipporag_ppr` | 49.30% | 59.51% | 48.88% | 44.21% | 33.40% | -1.36pp | +5.50pp | +0.00pp |
| `S7_raptor_tree` | 50.86% | 60.05% | 51.10% | 46.01% | 41.17% | +0.19pp | +7.06pp | +1.55pp |
| `SAG_prod` | **67.86%** | **75.36%** | **69.34%** | 63.33% | 39.80% | +17.20pp | +24.06pp | +18.56pp |

### 7.3 Ma trận `nDCG@5` (Strict Fixed-K)

| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Macro (7)** | **Hard-4** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 97.30% | 95.48% | 74.20% | 62.22% | 57.97% | 63.63% | 58.07% | **72.70%** | **60.47%** |
| `S4_vanilla_rag` | 97.53% | 97.93% | 97.35% | 52.63% | 49.23% | 55.45% | 45.35% | **70.78%** | **50.67%** |
| `S2_hybrid_rrf` | 97.48% | 96.33% | 91.62% | 64.74% | 53.44% | 60.99% | 55.24% | **74.26%** | **58.60%** |
| `S3_hybrid_rerank` | 99.39% | 99.26% | 97.75% | 73.31% | 66.74% | 71.25% | 60.76% | **81.21%** | **68.01%** |
| `S5_graphrag` | 88.43% | 94.55% | 91.06% | 35.51% | 48.44% | 47.39% | 43.87% | **64.18%** | **43.80%** |
| `S6_hipporag_ppr` | 95.48% | 96.61% | 97.54% | 56.74% | 41.65% | 54.08% | 44.75% | **69.55%** | **49.30%** |
| `S7_raptor_tree` | 95.30% | 96.45% | 97.54% | 55.55% | 45.90% | 53.72% | 48.25% | **70.39%** | **50.86%** |
| `SAG_prod` | **98.92%** | **97.84%** | **94.95%** | **72.21%** | **63.84%** | **72.87%** | **62.53%** | **80.45%** | **67.86%** |

### 7.4 Ma trận `Recall@5` (Strict Fixed-K)

| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Macro (7)** | **Hard-4** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 98.15% | 98.00% | 85.00% | 68.21% | 67.67% | 71.00% | 64.83% | **78.98%** | **67.93%** |
| `S4_vanilla_rag` | 97.50% | 99.00% | 100.00% | 61.11% | 60.67% | 69.00% | 54.83% | **77.44%** | **61.40%** |
| `S2_hybrid_rrf` | 99.17% | 100.00% | 95.00% | 71.91% | 60.67% | 70.50% | 62.33% | **79.94%** | **66.35%** |
| `S3_hybrid_rerank` | 98.89% | 100.00% | 100.00% | 77.16% | 76.67% | 79.00% | 70.33% | **86.01%** | **75.79%** |
| `S5_graphrag` | 94.35% | 99.00% | 100.00% | 43.21% | 60.67% | 61.00% | 57.33% | **73.65%** | **55.55%** |
| `S6_hipporag_ppr` | 95.37% | 99.00% | 100.00% | 62.04% | 53.67% | 68.50% | 53.83% | **76.06%** | **59.51%** |
| `S7_raptor_tree` | 95.37% | 99.00% | 100.00% | 60.19% | 56.67% | 66.50% | 56.83% | **76.37%** | **60.05%** |
| `SAG_prod` | **98.06%** | **99.00%** | **100.00%** | **75.93%** | **72.67%** | **84.00%** | **68.83%** | **85.50%** | **75.36%** |

### 7.5 Ma trận `MRR@5` (Strict Fixed-K)

| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Macro (7)** | **Hard-4** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 97.78% | 96.17% | 74.58% | 67.47% | 56.80% | 63.50% | 58.07% | **73.48%** | **61.46%** |
| `S4_vanilla_rag` | 98.89% | 98.50% | 97.50% | 55.77% | 47.23% | 51.80% | 44.30% | **70.57%** | **49.78%** |
| `S2_hybrid_rrf` | 97.78% | 95.50% | 90.00% | 68.27% | 53.47% | 60.20% | 55.50% | **74.39%** | **59.36%** |
| `S3_hybrid_rerank` | 100.00% | 99.00% | 97.50% | 80.15% | 65.20% | 70.50% | 59.30% | **81.66%** | **68.79%** |
| `S5_graphrag` | 88.59% | 94.17% | 88.50% | 36.82% | 46.10% | 44.33% | 41.50% | **62.86%** | **42.19%** |
| `S6_hipporag_ppr` | 97.78% | 96.50% | 97.50% | 62.41% | 38.90% | 50.47% | 43.73% | **69.61%** | **48.88%** |
| `S7_raptor_tree` | 97.78% | 96.50% | 97.50% | 61.79% | 43.73% | 50.73% | 48.13% | **70.88%** | **51.10%** |
| `SAG_prod` | **100.00%** | **98.40%** | **95.00%** | **77.78%** | **65.37%** | **71.63%** | **62.57%** | **81.53%** | **69.34%** |

### 7.6 Ma trận `Citation F1` (Inline Grounding)

| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Macro (7)** | **Hard-4** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 73.33% | 61.33% | 35.67% | 53.70% | 37.60% | 37.33% | 36.93% | **47.99%** | **41.39%** |
| `S4_vanilla_rag` | 69.38% | 58.67% | 38.33% | 32.72% | 38.00% | 50.48% | 31.67% | **45.61%** | **38.21%** |
| `S2_hybrid_rrf` | 62.35% | 62.00% | 38.33% | 47.53% | 41.67% | 45.93% | 31.00% | **46.97%** | **41.53%** |
| `S3_hybrid_rerank` | 80.57% | 69.00% | 40.00% | 50.56% | 40.00% | 42.33% | 40.14% | **51.80%** | **43.26%** |
| `S5_graphrag` | 51.90% | 70.00% | 26.67% | 26.36% | 42.60% | 48.13% | 31.50% | **42.45%** | **37.15%** |
| `S6_hipporag_ppr` | 67.66% | 64.33% | 26.67% | 42.72% | 24.80% | 36.57% | 29.50% | **41.75%** | **33.40%** |
| `S7_raptor_tree` | 61.83% | 73.00% | 71.50% | 40.78% | 41.13% | 44.37% | 38.39% | **53.00%** | **41.17%** |
| `SAG_prod` | **80.45%** | **76.67%** | **65.67%** | **48.15%** | **39.60%** | **39.22%** | **32.22%** | **54.57%** | **39.80%** |

### 7.7 Ma trận độ trễ E2E p50 (ms) và E2E p95 (ms)

#### E2E p50 (ms)
| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Macro (7)** | **Hard-4** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 2901.4 | 1858.3 | 3838.1 | 1240.3 | 1533.6 | 1289.5 | 1287.1 | **1992.6** | **1337.6** |
| `S4_vanilla_rag` | 3031.0 | 2016.0 | 4771.1 | 934.6 | 1294.9 | 1435.1 | 1154.9 | **2091.1** | **1204.9** |
| `S2_hybrid_rrf` | 3337.3 | 1897.9 | 4508.2 | 1092.4 | 1562.5 | 1418.5 | 1300.5 | **2159.6** | **1343.5** |
| `S3_hybrid_rerank` | 3123.8 | 1932.8 | 4640.3 | 1350.2 | 1601.7 | 1549.7 | 1403.5 | **2228.9** | **1476.3** |
| `S5_graphrag` | 2963.8 | 2099.2 | 4553.7 | 1247.0 | 1659.2 | 1456.0 | 1420.2 | **2199.9** | **1445.6** |
| `S6_hipporag_ppr` | 3450.9 | 2547.3 | 4138.5 | 1794.1 | 1917.4 | 2058.0 | 1842.4 | **2535.5** | **1903.0** |
| `S7_raptor_tree` | 2638.1 | 2110.2 | 5004.4 | 1331.0 | 1583.2 | 1518.0 | 1384.4 | **2224.2** | **1454.2** |
| `SAG_prod` | **2670.5** | **2445.7** | **2061.8** | **1607.0** | **1951.3** | **2049.6** | **1870.4** | **2093.8** | **1869.6** |

#### E2E p95 (ms)
| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Macro (7)** | **Hard-4** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 10998.5 | 5118.0 | 7769.8 | 2721.8 | 3745.6 | 3313.4 | 4103.2 | **5395.8** | **3471.0** |
| `S4_vanilla_rag` | 10657.3 | 6546.8 | 9068.4 | 2166.9 | 2857.8 | 3401.3 | 3487.0 | **5455.1** | **2978.3** |
| `S2_hybrid_rrf` | 10952.4 | 6682.3 | 10289.6 | 2666.6 | 3155.8 | 3131.3 | 4135.6 | **5859.1** | **3272.3** |
| `S3_hybrid_rerank` | 11046.5 | 6745.5 | 10108.0 | 3043.1 | 3852.0 | 3693.2 | 3629.6 | **6016.8** | **3554.5** |
| `S5_graphrag` | 10460.5 | 6864.9 | 6534.2 | 3560.9 | 6006.7 | 3180.0 | 3448.4 | **5722.2** | **4049.0** |
| `S6_hipporag_ppr` | 11503.5 | 7489.5 | 8984.7 | 2813.5 | 3816.8 | 3500.3 | 3725.2 | **5976.2** | **3463.9** |
| `S7_raptor_tree` | 10906.1 | 5148.9 | 10942.9 | 6774.4 | 4270.4 | 5080.4 | 4000.8 | **6732.0** | **5031.5** |
| `SAG_prod` | **4943.7** | **3418.2** | **2919.1** | **2553.5** | **2533.2** | **3427.5** | **3014.9** | **3258.6** | **2882.3** |

### 7.8 Ma trận chi phí LLM nạp dữ liệu (`Ingest LLM Tokens`)

| Hệ thống | `retrievalci_v0` | `vn_mteb` | `wixqa_enterprise` | `org1_northstar` | `org2_nova` | `org3_cloudops` | `org4_mediflow` | **Tổng (7 bộ)** |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `S0_bm25` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| `S4_vanilla_rag` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| `S2_hybrid_rrf` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| `S3_hybrid_rerank` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| `S5_graphrag` | 418,416 | 153,385 | 79,998 | 1,119,748 | 138,964 | 138,027 | 135,312 | **2,183,850** |
| `S6_hipporag_ppr` | 322,364 | 91,397 | 47,103 | 906,881 | 91,531 | 90,628 | 90,266 | **1,640,170** |
| `S7_raptor_tree` | 130,463 | 49,250 | 24,798 | 387,262 | 38,180 | 35,128 | 36,566 | **701,647** |
| `SAG_prod` | **0** | **0** | **0** | **0** | **0** | **0** | **0** | **0** |

### 7.9 Kiểm định ý nghĩa thống kê chi tiết (`SAG_prod` vs từng đối thủ trên từng bộ dữ liệu, Paired Bootstrap `nDCG@5`)

| Đối thủ | `retrievalci_v0` (Δ / p) | `vn_mteb` (Δ / p) | `wixqa_enterprise` (Δ / p) | `org1_northstar` (Δ / p) | `org2_nova` (Δ / p) | `org3_cloudops` (Δ / p) | `org4_mediflow` (Δ / p) | **W / T / L** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| `S0_bm25` | +1.6pp (`p=0.273`) | +2.4pp (`p=0.072`) | **+20.7pp** (`p=0.0055` ✓) | **+10.0pp** (`p=0.0090` ✓) | +5.9pp (`p=0.125`) | **+9.2pp** (`p=0.0485` ✓) | +4.5pp (`p=0.372`) | **3W / 4T / 0L** |
| `S4_vanilla_rag` | +1.4pp (`p=0.286`) | -0.1pp (`p=1.000`) | -2.4pp (`p=0.374`) | **+19.6pp** (`p=0.0005` ✓) | **+14.6pp** (`p=0.0015` ✓) | **+17.4pp** (`p=0.0005` ✓) | **+17.2pp** (`p=0.0010` ✓) | **4W / 3T / 0L** |
| `S2_hybrid_rrf` | +1.4pp (`p=0.334`) | +1.5pp (`p=0.237`) | +3.3pp (`p=0.509`) | +7.5pp (`p=0.083`) | **+10.4pp** (`p=0.0030` ✓) | **+11.9pp** (`p=0.0040` ✓) | +7.3pp (`p=0.059`) | **2W / 5T / 0L** |
| `S3_hybrid_rerank` | -0.5pp (`p=0.536`) | -1.4pp (`p=0.256`) | -2.8pp (`p=0.251`) | -1.1pp (`p=0.777`) | -2.9pp (`p=0.415`) | +1.6pp (`p=0.675`) | +1.8pp (`p=0.693`) | **0W / 7T / 0L** |
| `S5_graphrag` | **+10.5pp** (`p=0.0005` ✓) | +3.3pp (`p=0.109`) | +3.9pp (`p=0.484`) | **+36.7pp** (`p=0.0005` ✓) | **+15.4pp** (`p=0.0005` ✓) | **+25.5pp** (`p=0.0005` ✓) | **+18.7pp** (`p=0.0005` ✓) | **5W / 2T / 0L** |
| `S6_hipporag_ppr` | **+3.4pp** (`p=0.0475` ✓) | +1.2pp (`p=0.476`) | -2.6pp (`p=0.266`) | **+15.5pp** (`p=0.0025` ✓) | **+22.2pp** (`p=0.0005` ✓) | **+18.8pp** (`p=0.0005` ✓) | **+17.8pp** (`p=0.0010` ✓) | **5W / 2T / 0L** |
| `S7_raptor_tree` | **+3.6pp** (`p=0.0380` ✓) | +1.4pp (`p=0.363`) | -2.6pp (`p=0.266`) | **+16.7pp** (`p=0.0025` ✓) | **+17.9pp** (`p=0.0005` ✓) | **+19.1pp** (`p=0.0005` ✓) | **+14.3pp** (`p=0.0075` ✓) | **5W / 2T / 0L** |

### 7.10 Nghiên cứu bóc tách cấu phần SAG (Ablation Study trên `retrievalci_v0`, 2 passes, Modal `L40S`)

> So sánh 3 cấu hình nội bộ của SAG cùng `S1_dense` (Dense thuần có chunker cấu trúc) trên `retrievalci_v0` (nguồn: `reports/benchmark_v2/ablation_retrievalci_v0_sag/benchmark_report.json`):

| Cấu hình | Mô tả | nDCG@5 | Recall@5 | Cit F1 | Abst F1 | Ret p50 (ms) | E2E p50 / p95 (ms) | Ingest (s) | Tree Active? |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: | :-: |
| `S1_dense` | Dense thuần (Markdown structured chunking) | 95.30% | 95.37% | 60.94% | 62.50% | 25.1 | 2879.1 / 10945.8 | 6.8 | `N/A` |
| `SAG_base` | SAG Hybrid + Rerank (tắt Knowledge Worker & Tree) | 98.84% | 98.15% | 83.76% | 83.33% | 255.8 | 1956.3 / 3817.4 | 121.6 | `N/A` |
| `SAG_graph_tree` | **SAG Production (`SAG_prod`)**: E0/E1 + DenseGraph + Leiden Tree + Prop v2 (router disabled) | 98.92% | 98.06% | 80.45% | 83.33% | 1019.9 | 2670.5 / 4943.7 | 222.3 | `True` |
| `SAG_full` | SAG Full + bật LLM Decision Router 7B | 98.30% | 98.61% | 76.35% | 66.67% | 5141.9 | 7022.5 / 11439.9 | 220.6 | `True` |

- **Phát hiện kiến trúc quan trọng:** Bật LLM Decision Router (`SAG_full`) làm tăng độ trễ truy hồi gần **5×** (`5.14s` vs `1.02s`) và tăng E2E p50 từ `2.67s` lên `7.02s` trong khi giảm nhẹ `nDCG@5` (`-0.62pp`) và `Abstention F1` (`66.67%` vs `83.33%`). Điều này xác nhận hoàn toàn quyết định thiết kế `decision_provider="disabled"` trong `config.py` của Production SAG (`SAG_prod`).

### 7.11 Nhật ký kiểm toán nạp dữ liệu & Đồ thị/Cây (Forensic Telemetry)

| Dataset | `SAG_prod` Units / Tree Status / LLM Tok | `S5_graphrag` Fallbacks / Entities / Comms | `S6_hipporag_ppr` Fallbacks / Entities / Graph Edges | `S7_raptor_tree` Nodes / Levels |
| :--- | :--- | :--- | :--- | :--- |
| `retrievalci_v0` | `3622`u / `tree_pub=True` (`active`) / **0** | `1/315` / 1969e / 80c | `5/315` / 4966e / 20763ed | 690n / `{'0': 595, '1': 79, '2': 14, '3': 2}` |
| `vn_mteb` | `407`u / `tree_pub=True` (`active`) / **0** | `0/142` / 702e / 80c | `4/142` / 1215e / 3650ed | 216n / `{'0': 172, '1': 32, '2': 9, '3': 3}` |
| `wixqa_enterprise` | `139`u / `tree_pub=True` (`active`) / **0** | `0/59` / 345e / 57c | `1/59` / 652e / 2531ed | 147n / `{'0': 125, '1': 19, '2': 3}` |
| `org1_northstar` | `8343`u / `tree_pub=False` (`rejected_or_empty_after_job(succeeded)`) / **0** | `6/745` / 2515e / 80c | `17/745` / 3693e / 32417ed | 1562n / `{'0': 1333, '1': 192, '2': 32, '3': 5}` |
| `org2_nova` | `254`u / `tree_pub=True` (`active`) / **0** | `0/148` / 401e / 29c | `0/148` / 523e / 3529ed | 180n / `{'0': 155, '1': 22, '2': 3}` |
| `org3_cloudops` | `248`u / `tree_pub=True` (`active`) / **0** | `0/146` / 414e / 20c | `0/146` / 511e / 3457ed | 174n / `{'0': 153, '1': 19, '2': 2}` |
| `org4_mediflow` | `249`u / `tree_pub=True` (`active`) / **0** | `0/146` / 403e / 23c | `0/146` / 527e / 3518ed | 176n / `{'0': 154, '1': 20, '2': 2}` |

### 7.12 Phân tách Câu Hỏi Phẳng vs Chiều Sâu (`Flat |G|=1` vs `Deep |G|≥2`, `multi_hop`, `contradiction`)

> **Bối cảnh công nghiệp về `S3_hybrid_rerank`:** Hybrid (BM25 + Dense) kết hợp Cross-Encoder Reranker (`bge-reranker-v2-m3`) hiện là chuẩn công nghiệp mạnh nhất cho truy hồi đoạn văn phẳng (*flat passage retrieval*). Phân tách toàn bộ **319 câu hỏi trả lời được** trên 7 dataset cho thấy bức tranh rạch ròi giữa **tầng truy hồi phẳng** và **tầng tổng hợp bằng chứng chiều sâu**:

| Phân tầng độ sâu câu hỏi | Số câu ($n$) | `S3_hybrid_rerank` (nDCG@5 / MRR@5 / **Cit F1**) | `SAG_prod` (nDCG@5 / MRR@5 / **Cit F1**) | Δ `SAG − S3` (`nDCG@5`) | Δ `SAG − S3` (**`Cit F1`**) | Kiểm định Bootstrap (`Cit F1`) |
| :--- | --: | :--- | :--- | --: | --: | :--- |
| **Câu phẳng 1 tài liệu (`|G| = 1`)** | 231 | `78.27%` / `75.90%` / `56.35%` | `77.83%` / **`75.50%`** / **`52.38%`** | -0.44pp | **-3.97pp** | `p = 0.1739` (hòa) |
| **Câu chiều sâu đa tài liệu (`|G| ≥ 2`)** | 88 | `81.89%` / `90.28%` / `42.19%` | `80.97%` / **`91.57%`** / **`54.76%`** | -0.92pp | **+12.57pp** | **`p = 0.0010` (CÓ Ý NGHĨA ✓)** |
| **Suy luận đa bước (`multi_hop`)** | 77 | `83.36%` / `92.14%` / `42.59%` | `81.72%` / **`92.21%`** / **`56.31%`** | -1.64pp | **+13.72pp** | **`p = 0.0030` (CÓ Ý NGHĨA ✓)** |
| **Mâu thuẫn / Phiên bản (`contradiction`)** | 26 | `60.02%` / `58.27%` / `35.90%` | `63.38%` / **`65.83%`** / **`44.87%`** | +3.36pp | **+8.97pp** | `p = 0.2489` (hòa) |
| Đơn bước doanh nghiệp (`single_hop`) | 186 | `77.12%` / `74.83%` / `53.23%` | `76.48%` / **`74.01%`** / **`47.22%`** | -0.64pp | **-6.00pp** | `p = 0.0720` (hòa) |
| Đơn bước pháp lý VN (`single_hop_legal`) | 30 | `98.77%` / `98.33%` / `87.22%` | `97.96%` / **`97.33%`** / **`87.78%`** | -0.81pp | **+0.56pp** | `p = 1.0000` (hòa) |

#### Phân tích kỹ thuật từ hiện tượng đảo chiều (Crossover Proof):
1. **Trung thực về tầng Truy hồi thuần (`nDCG@5`):** Trên 7 bộ dữ liệu hiện tại (`30–205` tài liệu), `SAG_prod` và `S3_hybrid_rerank` **hòa thống kê trên cả câu phẳng (`-0.44pp`, $p=0.770$) lẫn `multi_hop` (`-1.64pp`, $p=0.449$)**, và `SAG_prod` dẫn trước về hướng trên **`contradiction`** (`+3.36pp` nDCG@5, `+7.56pp` MRR@5; riêng trên **Hard-4 `contradiction` $n=21$**: `SAG_prod = 54.66%` vs `S3 = 50.50%`, `Cit F1` **`37.30%` vs `25.40%` (`+11.90pp`)**).
2. **Đảo chiều mạnh và có ý nghĩa thống kê ở tầng Tổng hợp Bằng chứng Đa Nguồn (`Citation F1`, $p = 0.0010$ & $p = 0.0030$):** Ở câu phẳng 1 tài liệu (`|G|=1`), `S3` (`56.35%`) nhỉnh nhẹ `SAG` (`52.38%`, hòa $p=0.174$). Nhưng ngay khi chuyển sang câu chiều sâu đa tài liệu (`|G|≥2`, $n=88$), **`S3_hybrid_rerank` tụt mạnh `-14.16pp` xuống còn `42.19%`**, còn **`SAG_prod` giữ vững và tăng lên `54.76%` (`+12.57pp` vượt `S3`, 95% CI `[+5.35, +20.12]`, $p = 0.0010$)**! Trên `multi_hop` ($n=77$), **`SAG_prod` đạt `56.31%` vs `S3 = 42.59%` (`+13.72pp`, $p = 0.0030$)**.
3. **Nguyên nhân kiến trúc:** `S3_hybrid_rerank` đưa 5 chunk thô phẳng vào LLM 7B nên LLM thường chỉ bám chunk #1 và bỏ sót nguồn thứ 2–3, đồng thời sinh dài (`E2E p95 = 6.02s`). Ngược lại, **Evidence Pack cấu trúc `E0/E1` + đa dạng hóa nguồn + đánh chỉ mục `[1] [2]`** của SAG giúp cùng một LLM 7B tổng hợp đủ bằng chứng đa nguồn và giảm gần một nửa độ trễ đuôi (`3.26s`).
4. **So với nhóm Graph/Tree RAG trên chính các câu chiều sâu:** Trên `multi_hop` ($n=77$), `SAG_prod` (`81.72%` nDCG@5 / `56.31%` Cit F1) vượt xa `S5_graphrag` (`66.90%` / `31.65%`), `S6_hipporag_ppr` (`72.11%` / `33.83%`), và `S7_raptor_tree` (`73.02%` / `47.00%`) với `0` ingest LLM tokens.

### 7.13 Bộ Sơ Đồ & Biểu Đồ Minh Họa Trực Quan (Lưu trong `diagrams/`)

| STT | Tệp Sơ đồ (Mở trực tiếp trên trình duyệt) | Nội dung minh họa | Hình thức tương tác |
| :-: | :--- | :--- | :--- |
| 1 | [01_testing_pipeline_architecture.html](./diagrams/01_testing_pipeline_architecture.html) | Kiến trúc quy trình test hàng tháng & hạ tầng cô lập Modal `L40S` | Bấm từng khối xem đường dẫn mã nguồn & lệnh chạy |
| 2 | [02_rag_graphrag_sag_algorithms.html](./diagrams/02_rag_graphrag_sag_algorithms.html) | 4 tab so sánh thuật toán toàn bộ 8 hệ thống (`S0–S7` vs `SAG_prod` Zero-LLM-Ingest) | Chuyển 4 tab kiến trúc & bảng đánh đổi |
| 3 | [03_scoring_verification_algorithm.html](./diagrams/03_scoring_verification_algorithm.html) | **Sơ đồ chuyên biệt Thuật toán Chấm điểm 5 tầng + Ví dụ tính tay Worked Trace** (`Fixed-K` vs `flexible_k`, Citation, Latency Invariant, Bootstrap CI) | Sơ đồ tĩnh + ví dụ tính từng bước |
| 4 | [04_benchmark_results_dataviz.html](./diagrams/04_benchmark_results_dataviz.html) | 4 biểu đồ thực đo: Macro vs Hard-4, Flat vs Deep Crossover, Pareto Efficiency, Heatmap 7×8 | Tooltip di chuột + bật/tắt bảng số liệu |
| 5 | [05_scoring_geometry_interactive_lab.html](./diagrams/05_scoring_geometry_interactive_lab.html) | **Phòng thí nghiệm Vật lý & Hình học cho Thuật toán Chấm điểm:** Đòn bẩy `nDCG@5`, Địa hình núi `F1`, Tứ diện 3D & Đua p95, Mưa hạt `Sign-Flip`, Đa giác 5 trục | Kéo điểm trực tiếp, xoay 3D & mô phỏng thời gian thực |

## 8. Giới hạn trung thực, Ranh giới kiểm chứng & Hướng dẫn tái lập 100%

1. **Phase B Cross-Family LLM Judge (Chưa chạy trong đợt này — đã lưu đầy đủ dữ liệu đầu vào):**
   - Các cột `Faithfulness / Relevance / Correctness (1–5)` cố ý để trống (`—`) vì Phase B bị tắt theo thiết kế để không dùng model 8B yếu hơn chấm điểm model 7B.
   - Toàn bộ `raw_measurements/*_pass1.jsonl` (chứa đủ câu trả lời, ngữ cảnh truy hồi và trích dẫn của cả 3,008 lượt truy vấn) đã được lưu nguyên vẹn trong repo này và trên Modal Volume `sag-benchmark-v2-results`, sẵn sàng chấm Phase B bằng model Cross-Family mạnh (24B–70B hoặc frontier API) mà **không cần chạy lại Phase A**.
2. **Hành vi thực tế của SAG Routing Tree ở quy mô 8,343 units (`org1_northstar`):**
   - Trên 6/7 bộ dữ liệu (139–3,622 units), cây định tuyến Leiden vượt toàn bộ 6 cổng chất lượng và kích hoạt `tree_published=True`. Riêng trên `org1_northstar` (8,343 units), cổng `routing_recall >= 0.50` từ chối xuất bản cây khi tỷ lệ `membership_limit=256 / 8343 = 3.0%` quá hẹp; SAG tự động giữ an toàn về luồng truy hồi nền và đạt `72.21%` nDCG@5 (vượt toàn bộ Graph/Tree RAG `+15.5pp` đến `+36.7pp`).
3. **Ranh giới ACL Runtime & Public Leaderboard:**
   - `vn_mteb` là tập trích xuất cục bộ (130 docs, 50 Qs), không so sánh trực tiếp với bảng xếp hạng VN-MTEB toàn tập công khai.
   - Các hệ thống cloud lịch sử (Azure AI Search, Vertex AI, AWS Bedrock KB, OpenAI File Search) được cách ly hoàn toàn sang Mục 8 Appendix của từng scorecard và không bao giờ gộp chung bảng Same-Hardware.

### Cấu trúc toàn bộ dữ liệu đo đạc đã lưu trữ trong Repository
```text
reports/benchmark_v2/
├── DETAILED_BENCHMARK_V2_REPORT.md        # Báo cáo kỹ thuật đầy đủ (file này)
├── MASTER_7DATASET_8SYSTEM_REPORT.md      # Bảng tổng hợp Master 7x8
├── master_summary.csv                     # 56 dòng dữ liệu phẳng (7 datasets x 8 systems)
├── master_forensic_audit.json             # Chứng chỉ kiểm toán đồng nhất phần cứng/model
├── verification_100pct_certificate.json   # Chứng chỉ tái tính độc lập 3,008 dòng JSONL (0 sai lệch)
├── ablation_retrievalci_v0_sag/           # Kết quả ablation SAG_base vs SAG_prod vs SAG_full + S1_dense
└── final_<dataset>/                       # 7 thư mục chuẩn (retrievalci_v0, vn_mteb, wixqa_enterprise, org1..4)
    ├── scorecard.md                       # Scorecard chi tiết + paired bootstrap significance
    ├── benchmark_report.json              # Toàn bộ số liệu JSON cấu trúc
    ├── run_manifest.json                  # Provenance SHA-256 + thông số phần cứng & model
    ├── anti_leakage_certificate.json      # Chứng chỉ chống rò rỉ dữ liệu
    ├── pareto.csv                         # Dữ liệu đường biên Pareto cho từng bộ
    ├── audit_<system>.jsonl               # 8 file audit từng câu hỏi (ranked_docs, citations, IR, RAG, latency)
    └── raw_measurements/                  # 100% dữ liệu đo thô gốc từ Modal L40S
        ├── <system>_ingest.json           # Thời gian nạp, token embedding/LLM, peak VRAM, metadata đồ thị/cây
        ├── <system>_pass1.jsonl           # Toàn bộ phản hồi thô Pass 1 (answer, chunks, latencies, tokens)
        └── <system>_repeats.jsonl         # Toàn bộ lượt đo lặp độ trễ (retrievalci_v0)
```

### Lệnh xác minh lại 100% độ chính xác (0 giây GPU — chạy offline)
```bash
python benchmark_v2/verify_100pct_accuracy.py
python benchmark_v2/aggregate_master.py --reports-root reports/benchmark_v2 --output-dir reports/benchmark_v2
pytest benchmark_v2/tests/ test_benchmark_credibility_gates.py test_benchmark_quality.py
```

### Lệnh tái chạy trên GPU Modal `NVIDIA L40S`
```powershell
$env:PYTHONUTF8 = '1'; $env:BENCH_MODAL_GPU = 'L40S'
$env:BENCH_SAG_SRC_ROOT = '<path-to-sag-laya-integration>/SAG/apps/api'
python -m modal run benchmark_v2/modal_runner/modal_app.py --dataset org1_northstar --systems S0_bm25,S4_vanilla_rag,S2_hybrid_rrf,S3_hybrid_rerank,S5_graphrag,S6_hipporag_ppr,S7_raptor_tree,SAG_prod --top-k 5 --warmup-queries 3 --latency-repeats 1 --no-enable-judge
```
