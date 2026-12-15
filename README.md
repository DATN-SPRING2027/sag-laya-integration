# Continuum AI — SAG Knowledge Runtime (Extended Fork of Zleap-AI/SAG)

> **ATTRIBUTION & ARCHITECTURE NOTICE (Wave 3.5 — `2026-12-14`):**
> - Repository này là bản mở rộng **Continuum AI** phát triển trên nền mã nguồn mở **`Zleap-AI/SAG`** (`v1.8.7`, MIT License; Wu et al., `arXiv:2606.15971`).
> - **Laya Local Router (`laya_router.py`, `api/v1/laya.py`, `SAG_ENABLE_LAYA`, `SAG_LAYA_*`) đã được loại bỏ vĩnh viễn** theo [`SAG/docs/adr-remove-laya-and-r2.md`](SAG/docs/adr-remove-laya-and-r2.md). Thư mục `laya/` ở gốc chỉ là bản lưu trữ lịch sử không còn kết nối vào runtime.
> - Định tuyến truy vấn sử dụng `SAG/apps/api/sag_api/services/decision_router.py` với **mặc định `decision_provider="disabled"`** (`sag_api/core/config.py`); SiliconFlow `Kev-4b` là chế độ opt-in qua Settings/env.
> - Stack lưu trữ duy nhất của Continuum AI runtime là **PostgreSQL 16 (`sag` schema) + Qdrant v1.14+ (Dense + BM25 Sparse Hybrid) + Redis 7.2** (không dùng Neo4j, LanceDB, pgvector, MySQL, hay Elasticsearch). Xem hướng dẫn chi tiết tại [`SAG/README.md`](SAG/README.md).

Luồng xử lý kiến thức hiện hành của Continuum AI SAG:

```text
Upload tài liệu (DATN_BE Outbox / Project Document API)
  → SAG tạo Document / DocumentVersion (knowledge_eligible server-authoritative) / Job (32-char new_id)
  → Worker parse → Semantic DP chunk → Qdrant Hybrid (Dense + BM25) + FOUNDATION (0 LLM core ingest)
  → Bi-Temporal Supersession + Selective Conflict Resolution (W35-05)
  → Hybrid Search + Pre-ANN App SQL/Qdrant ACL & Eligibility Gate (W35-01) + MDP v2 (W35-04)
  → Grounded Synthesis + Windowed Claim Critic (W35-06/07) + In-Flight Revocation Guard (W35-02/08)
```

## Cấu trúc

```text
.
├── SAG/       # Ứng dụng RAG chính: FastAPI API/worker (Python 3.12+) và web UI
├── laya/      # Bản lưu trữ lịch sử độc lập (không còn dùng trong runtime)
├── scripts/   # Script hỗ trợ workspace
└── tasks/     # Kế hoạch ở cấp workspace
```

## Chạy SAG

Xem hướng dẫn đầy đủ trong [SAG/README.md](SAG/README.md). Các thành phần chính nằm ở:

- API & Worker: `SAG/apps/api` (PostgreSQL 16 + Qdrant v1.14+ + Redis 7.2)
- Web UI: `SAG/apps/web`
- Decision Router (mặc định `disabled`, opt-in SiliconFlow `Kev-4b`): `SAG/apps/api/sag_api/services/decision_router.py`
- Kế hoạch triển khai: `SAG/tasks/plan.md`
- Checklist: `SAG/tasks/todo.md`

## Quy tắc repository

- Không commit API key, `.env`, database local, `node_modules`, `.venv` hoặc model checkpoint.
- Không sửa trực tiếp model artifact; tải model theo hướng dẫn local.
- Mỗi thay đổi nên có test phù hợp ở API hoặc web trước khi commit.
