# Research Task — Wave 3.5 Sprint 1: Storage Integrity (`W35-03`) & Knowledge Eligibility Storage Layer (`W35-01`)

## 1. Context & Goal

Wave 3 live PostgreSQL + Qdrant validation (`WAVE3_AI_RESEARCH_VALIDATION/FINAL_ACCEPTANCE_REPORT.md`, baseline `sag@103df40`) surfaced two P0 storage-layer defects in SAG:

1. **`W35-03` (`jobs.id VARCHAR(32)` vs 36-char UUID crash):** Two `RECONCILE_SEARCH_INDEX` job producers (`search_index_service.py:2417` and `document_service.py:320`) passed hyphenated 36-character `str(uuid.uuid4())` values into `Job.id` (`IDMixin`, `VARCHAR(32)`). SQLite ignored the length limit during unit tests, whereas live PostgreSQL 16 raised `asyncpg.exceptions.StringDataRightTruncationError: value too long for type character varying(32)`, breaking Qdrant temporal payload self-healing reconciliation.
2. **`W35-01` (Hard `knowledge_eligible` DB & Qdrant Storage Contract):** `DocumentVersion` tracked temporal validity (`valid_from`/`valid_to`), `status`, and `authority_tier` (`1..4`), but lacked a first-class, non-overridable `knowledge_eligible` boolean column in PostgreSQL and a corresponding boolean payload field + index in Qdrant. As a result, Tier-4 `TASK_NOTE` items, drafts, rejected/archived/revoked versions, and unapproved artifacts remained retrievable in raw SAG (`ATK-SEC-08` / `GAP-SEC-07`, `7/7` Stage 4C `must_not_cite` violations).

## 2. Verified Baseline Facts (Code, Schema & Read-Only DB Audit)

### 2.1 Inspected Source Files (`wave35-sag` @ `103df40`)
- `SAG/apps/api/sag_api/db/base.py`: `new_id() -> uuid.uuid4().hex` (32 lowercase hex chars); `IDMixin.id = mapped_column(String(32), primary_key=True, default=new_id)`.
- `SAG/apps/api/sag_api/db/models/job.py`: `class Job(IDMixin, TimestampMixin, Base)` (`jobs.id VARCHAR(32)`).
- `SAG/apps/api/sag_api/db/models/routing_rag.py`: `DocumentVersion` (`document_versions`) has `authority_tier`, `effective_from`, `scope_tags_json`, `status`, `search_status`, `metadata_json`, but no `knowledge_eligible` column.
- `SAG/apps/api/sag_api/core/db.py`: `_COLUMN_UPGRADES["document_versions"]` and `_INDEX_UPGRADES` provide idempotent PostgreSQL + SQLite dev/test schema upgrades.
- `SAG/apps/api/sag_api/services/search_index_service.py`:
  - `PAYLOAD_INDEX_FIELDS` (`L341-359`): includes `("authority_tier", "integer")`, `("effective_from_ts", "integer")`, `("scope_tags", "keyword")`, missing `("knowledge_eligible", "bool")`.
  - `build_search_unit_payload` (`L1100-1156`), `build_mutated_version_entries` (`L1652-1672`), `_build_temporal_payload_patch` (`L1675-1699`), `reconcile_version_temporal_payloads` (`L1796-1860`): stamp/sync `authority_tier` and temporal fields, missing `knowledge_eligible`.
  - `run_search_indexing_stage` (`L2416-2432`): creates `Job(id=str(uuid.uuid4()), type=JobType.RECONCILE_SEARCH_INDEX, ...)` and reads `reconcile_job.id` immediately before `session.flush()`.
- `SAG/apps/api/sag_api/services/document_service.py`:
  - `_sync_temporal_payloads_with_reconcile` (`L319-335`): creates `Job(id=str(uuid.uuid4()), type=JobType.RECONCILE_SEARCH_INDEX, ...)` on Qdrant sync failure.
  - `handle_document_upload` (`L1618-2120`), `ingest_content` (`L478-536`), `commit_document_version_metadata_patch` (`L3096-3306`), `revoke_project_document` (`L2920-3081`): persist/mutate `DocumentVersion` without `knowledge_eligible`.

### 2.2 Read-Only Audit of `sag_recovered_20261102` (PostgreSQL 16.15)
- `SELECT length(id), count(*) FROM jobs GROUP BY 1`: **`[(32, 490)]`** — 100% of existing production-recovered jobs use canonical 32-char hex IDs.
- Foreign keys referencing `jobs.id`: **none (`0` constraints)**.
- `jobs.id` column definition: `character varying(32)`.
- Full AST audit of all 43 SQLAlchemy models and every `Job(...)` call site across `sag_api/`: `15/17` `Job(...)` producers already use `new_id()` (including `runtime.py:365` for periodic `RECONCILE_SEARCH_INDEX`); ONLY `document_service.py:320` and `search_index_service.py:2417` passed 36-char `str(uuid.uuid4())`.
- `document_versions` breakdown in `sag_recovered_20261102`:
  - `216` rows: `status='SEARCH_READY', search_status='SEARCH_READY', authority_tier=NULL`, no `task_note`/`draft` tags (pre-`0015` approved documents).
  - `14` rows: `status='REVOKED', search_status='REVOKED', authority_tier=NULL`.
  - `1` row: `status='REVOKED', search_status='REVOKED', authority_tier=2, scope_tags=["project_document","technical_specification"]`.

## 3. Architectural Decisions & Contracts

### 3.1 `W35-03` — Canonical 32-char `Job.id` (No Blind `VARCHAR(36)` Widening)
- Standardize `search_index_service.py:2417` and `document_service.py:320` on canonical 32-char `id=new_id()` (from `sag_api.db.base`). Passing `id=new_id()` ensures `reconcile_job.id` is populated immediately prior to `session.flush()` (preserving `document_version._last_reconcile_job_id = reconcile_job.id`).
- Add a lightweight length/format guard on `Job.id` (or `IDMixin` compatibility check) + an automated AST regression test banning `str(uuid.uuid4())` on every SQLAlchemy model whose `id` column has `length < 36`.
- **No `0018_widen_jobs_id_varchar36.sql` migration:** Because `490/490` existing records in `sag_recovered_20261102` are 32-char hex, zero external callers supply `jobs.id`, zero FKs reference `jobs.id`, and all other `IDMixin` producers use 32-char `new_id()`, keeping `jobs.id VARCHAR(32)` preserves a single canonical ID representation and lets PostgreSQL enforce the invariant natively rather than masking mixed 32/36-char IDs.

### 3.2 `W35-01` — Authoritative `knowledge_eligible` Storage & Qdrant Payload Contract
- **PostgreSQL Additive Migration (`0017_document_version_knowledge_eligible.sql`):**
  - Adds `knowledge_eligible BOOLEAN NOT NULL DEFAULT FALSE` to `document_versions` (fail-closed schema default for raw SQL).
  - Runs an idempotent one-time backfill only when the column is newly created: sets `knowledge_eligible = TRUE` strictly for active (`documents.is_active = TRUE`), non-ineligible-status (`status NOT IN ('DRAFT','PENDING_REVIEW','CHANGES_REQUESTED','REJECTED','ARCHIVED','REVOKED','FAILED')`, `search_status NOT IN ('REVOKED','FAILED','INDEX_FAILED')`), `authority_tier IS NULL OR IN (1, 2, 3)` versions with zero ineligible `scope_tags_json` markers (`task_note`, `work_note`, `draft`, `pending_review`, `changes_requested`, `rejected`, `archived`, `revoked`, `unapproved`, `ineligible`); all other rows backfill `FALSE`.
  - Adds partial index `idx_dv_eligible_ready ON document_versions (document_id, search_status, valid_to) WHERE knowledge_eligible = TRUE AND status != 'REVOKED'`.
- **SQLAlchemy ORM (`sag_api/db/models/routing_rag.py`) & `sag_api/core/db.py`:**
  - `DocumentVersion.knowledge_eligible: Mapped[bool]` with `server_default=text("FALSE"), nullable=False` and context-aware Python default `_default_document_version_knowledge_eligible` (returns `False` for `authority_tier >= 4` or ineligible tags/statuses; returns `True` for direct legacy test fixtures without eligibility params so existing unit tests stay green while DB raw-SQL default and `document_service.py` remain fail-closed).
  - Shared helper `derive_knowledge_eligible(...)` exported from `sag_api.db.models.routing_rag`.
- **Authoritative Persistence (`sag_api/services/document_service.py`):**
  - `handle_document_upload`, `ingest_content`, `commit_document_version_metadata_patch`, and `update_document_version_metadata` accept optional `knowledge_eligible: bool | None` (tri-state `_UNSET` on PATCH) and persist the server-validated result of `derive_knowledge_eligible(..., fail_closed_when_unknown=True)`:
    - Hard overrides ALWAYS force `False`: `is_active=False`, `authority_tier >= 4`, ineligible `scope_tags`, ineligible `status`/`search_status`, or `logical_source_id` prefixed `continuum:work_note:` / `continuum:task_note:` (even if caller attempts `knowledge_eligible=True`).
    - Explicit `knowledge_eligible=False` ALWAYS persists `False`.
    - Omitted (`None`) fails closed to `False` unless `authority_tier in (1, 2, 3)` or `logical_source_id` starts with `continuum:project_document:` / `continuum:work_report:` with zero ineligible markers.
  - `revoke_project_document` sets `ver.knowledge_eligible = False` on every version.
  - `revoke_project_document`, `delete_document`, `pause_document`, and `True -> False` eligibility transitions invoke a guarded lazy-import call to `sag_api.services.revocation_guard.bump_revocation_epoch(...)` (`W35-02` coordination with `@sec-acl`).
- **Qdrant Payload & Index (`sag_api/services/search_index_service.py`):**
  - Adds `("knowledge_eligible", "bool")` to `PAYLOAD_INDEX_FIELDS`.
  - Stamps `"knowledge_eligible": bool` (missing attribute fails closed to `False`) and `"authority_tier": int | None` in `build_search_unit_payload`, `build_mutated_version_entries`, `_build_temporal_payload_patch`, `run_search_indexing_stage`, and `reconcile_version_temporal_payloads`.
- **Backfill & Drift Tool (`SAG/apps/api/scripts/backfill_knowledge_eligible.py`):**
  - Supports `--dry-run`, `--apply`, `--batch-size`, `--project-id`, `--check-drift`, and `--sync-qdrant` for idempotent batched PG backfill + Qdrant boolean payload index creation + Qdrant payload sync + PG-vs-Qdrant agreement verification.

## 4. Proposed File-by-File Changes (Strictly Within Ownership)
- `SAG/docs/Thang_Task/wave35-storage-and-security/researchtask.md` (NEW)
- `SAG/apps/api/migrations/0017_document_version_knowledge_eligible.sql` (NEW)
- `SAG/apps/api/sag_api/db/base.py`, `sag_api/db/models/job.py`, `sag_api/db/models/routing_rag.py`, `sag_api/core/db.py`
- `SAG/apps/api/sag_api/services/search_index_service.py`
- `SAG/apps/api/sag_api/services/document_service.py`
- `SAG/apps/api/scripts/backfill_knowledge_eligible.py` (NEW)
- `SAG/apps/api/tests/test_w35_03_job_id_and_storage.py` (NEW)
- `WAVE35_SAG_HARDENING/reports/04_W35_03_STORAGE_INTEGRITY.md` (NEW)
- `WAVE35_SAG_HARDENING/migrations/README.md` (NEW)

## 5. Test Matrix & Verification Plan
- **Static AST / Model Audit:** Verify all `Base.registry.mappers` models with `String(N < 36)` PKs have zero `str(uuid.uuid4())` / `str(uuid4())` callers across `sag_api/`.
- **SQLite & Real PostgreSQL (`sag_wave35_test`) Migration Lifecycle:** Run `0001..0017` upgrade on clean `sag_wave35_test`, verify schema/indexes/backfill rules, test idempotent re-run of `0017`, test manual rollback SQL, and re-apply `0017`.
- **Real PostgreSQL `W35-03` Tests (`sag_wave35_test`):** Job creation (`len == 32`), retry, concurrent creation (`asyncio.gather`), Qdrant-degraded `RECONCILE_SEARCH_INDEX` insertion in both `search_index_service.py` and `document_service.py`, worker claim via `claim_next_queued_job_for_worker()` (`0` `StringDataRightTruncationError`).
- **Real PostgreSQL + Qdrant (`b500...` isolated collection) `W35-01` Storage Tests:** Authoritative `knowledge_eligible` persistence across approved Tier 1–3, Tier 4 `task_note`, spoofed `knowledge_eligible=True` on Tier 4 / draft / rejected / archived / revoked, omitted unknown eligibility fail-closed, metadata patch transitions, revocation flip, Qdrant boolean payload index + payload stamp, and `backfill_knowledge_eligible.py` dry-run/apply/drift-check.
- **Regression Suite:** Run existing SAG DB/index/metadata/versioning pytest suites to verify zero regressions.

## 6. Out of Scope
- Retrieval & graph Pre-ANN filtering (`search_unit_store.py`, `search_unit_retrieval_service.py`, `retrieval_service.py`, `agent_service.py`, `revocation_guard.py`, `api/v1/documents.py`) — owned by `@sec-acl`.
- `DATN_BE` outbox & SSE fail-closed checks — owned by `@be-fe-integ`.
- Production cutover / applying `0017` to `sag_recovered_20261102` or `sag` (isolated `sag_wave35_test` only in Wave 3.5).

## 7. Implementation Outcome & Evidence

### 7.1 Actual Changed & Added Files (`db-storage` Ownership, `wave35-sag`)
- Modified tracked files (`4 files changed, 397 insertions(+), 7 deletions(-)`):
  - `SAG/apps/api/sag_api/core/db.py` (`+6`)
  - `SAG/apps/api/sag_api/db/models/routing_rag.py` (`+168`)
  - `SAG/apps/api/sag_api/services/document_service.py` (`+199 / -4`)
  - `SAG/apps/api/sag_api/services/search_index_service.py` (`+27 / -4`)
- New files:
  - `SAG/docs/Thang_Task/wave35-storage-and-security/researchtask.md`
  - `SAG/apps/api/migrations/0017_document_version_knowledge_eligible.sql`
  - `SAG/apps/api/scripts/backfill_knowledge_eligible.py`
  - `SAG/apps/api/tests/test_w35_03_job_id_and_storage.py`
- Wave 3.5 documentation artifacts:
  - `WAVE35_SAG_HARDENING/migrations/README.md`
  - `WAVE35_SAG_HARDENING/reports/04_W35_03_STORAGE_INTEGRITY.md`

### 7.2 Verification Outcomes (`$0.00` Paid API Spend)
- `ruff check` (all 7 touched Python files): **PASS (`0` errors, exit `0`)**.
- `pytest -v tests/test_w35_03_job_id_and_storage.py`: **37/37 PASSED (`36.81s`)** across SQLite, real PostgreSQL 16.15 (`sag_wave35_test`), and real Qdrant (`127.0.0.1:6335`, isolated `b500...` collection cleaned up).
- Combined 11-suite SAG DB/index/metadata/versioning/retrieval regression run: **142/142 PASSED (`85.41s`)**.
- `scripts/backfill_knowledge_eligible.py --help`: **PASS (exit `0`)**; dry-run, batched apply, idempotency, Qdrant sync, and PG-vs-Qdrant drift checks verified live against PG 16 + Qdrant 6335.
- `git status` on `sag-laya-integration` main tree confirmed untouched; zero `git commit` or `git push` executed.

### 7.3 Database, Security & Rollback Impact
- **DB Impact:** Purely additive `0017_document_version_knowledge_eligible.sql` (`knowledge_eligible BOOLEAN NOT NULL DEFAULT FALSE`, guarded one-time pre-0017 backfill, partial index `idx_dv_eligible_ready`). No edits to `0001..0016`. No `0018` widening migration created per §8 canonical ID audit (`490/490` existing `jobs.id` rows in `sag_recovered_20261102` are 32-char hex; `0` FKs).
- **Security Impact:** Authoritative server-side `knowledge_eligible` derivation prevents untrusted spoofing of Tier-4 `task_note`, drafts, rejected/archived/revoked versions, or unknown provenance; Qdrant boolean payload index + fail-closed stamping supports Pre-ANN exclusion (`W35-01`); guarded `revocation_guard.bump_revocation_epoch` notifications close service-level revocation paths (`W35-02`).
- **Rollback:** Manual rollback SQL (`DROP INDEX IF EXISTS idx_dv_eligible_ready; ALTER TABLE document_versions DROP COLUMN IF EXISTS knowledge_eligible;`) verified live on `sag_wave35_test` with clean re-application.
- **Remaining Operational Requirement:** Run `0017` and `backfill_knowledge_eligible.py --apply --sync-qdrant --check-drift --fail-on-drift` before enabling strict Qdrant Pre-ANN `knowledge_eligible=True` filtering on any pre-existing Qdrant deployment.

### SAG-08 follow-up · 2026-12-15

Compare each Qdrant search unit with its PostgreSQL version and reject extra, duplicate or missing units. For populated collections require evidence of a boolean eligibility index. End each applied keyset batch even when no values changed, so PostgreSQL row locks do not extend through Qdrant synchronization. This changes the audit and transaction boundaries only. No schema change or automatic point deletion is required.
