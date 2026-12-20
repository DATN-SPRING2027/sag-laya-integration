# Research Task — Wave 3.5 Sprint 2: Conflict Resolution Job Redesign & Canonical Lock Hardening (`W35-05`)

## 1. Context & Goal

Wave 3 live PostgreSQL 16 + Qdrant validation (`WAVE3_AI_RESEARCH_VALIDATION/FINAL_ACCEPTANCE_REPORT.md` & `WAVE3.5_SAG_HARDENING_BACKLOG.md` `W35-05`, baseline `wave35-sag` with verified Sprint 1 `C1` storage/eligibility/revocation fixes) surfaced three coupled reliability and cost-amplification failures in the asynchronous Conflict Resolution & ingestion promotion pipeline:

1. **`sources FOR UPDATE` PostgreSQL Deadlock (`SQLSTATE 40P01`):**
   - `sag_api/jobs/tasks.py:906-972` mutates `DocumentVersion` + `Document` (via `sync_document_token_usage` at `L928` and `UPDATE documents` at `L953`) **before** calling `SELECT sources.id ... FOR UPDATE` at `L972`. Because `documents.source_id` has an FK to `sources.id`, updating `Document` acquires a PostgreSQL `FOR KEY SHARE` lock on `sources(id=source.id)`. When 2+ concurrent document promotions (or uploads/revocations) in the same `Source` both hold `FOR KEY SHARE` and then attempt to upgrade to `FOR UPDATE` on `Source`, PostgreSQL raises `DeadlockDetectedError` (`40P01`).
   - `sag_api/services/document_service.py` exhibits the same inverted order in `handle_document_upload` (`L1843-2244`: locks/inserts `Document` then `UPDATE Source`), `create_document_from_upload` (`L502-512`), `reprocess_document` (`L717-740`), `delete_document` (`L1243-1321`), and `revoke_project_document` (`L3085-3204`: locks `Document -> DocumentVersion -> KnowledgeConflictResolution`, then updates `Source`), plus `DocumentVersion` locks ordered by `version_no` rather than `id`.
2. **`uq_kcr_project_pair` `UniqueViolationError` Race:**
   - `sag_api/services/knowledge_conflict_service.py:1614-1767` (`persist_conflict_decisions`) performs a non-atomic `SELECT existing_row` followed by `session.add(row); await session.flush()` with no advisory lock, no PostgreSQL `ON CONFLICT (project_id, pair_key) DO UPDATE`, and no SAVEPOINT fallback. Concurrent symmetric `CONFLICT_RESOLUTION` jobs on `(Doc A, Doc B)` compute the identical `pair_key` and crash with `UniqueViolationError` on `uq_kcr_project_pair`.
3. **LLM Classifier Timeout, Unfiltered Candidate Volume & Cost Amplification:**
   - `sag_api/core/config.py:410-412` defaults `conflict_classifier_batch_size=8`, `conflict_classifier_max_text_chars=1500`, `conflict_classifier_timeout_seconds=20.0`, sending up to `~24 KB` bilingual prose per LLM call under a `20s` hard timeout with no batch-splitting retry.
   - Stage 2A (`discover_conflict_candidates`, `_list_active_cross_document_version_ids`, `_verify_live_document_gate`) does not yet filter `DocumentVersion.knowledge_eligible = True` (`W35-01`), normalized duplicate text pairs, same-lineage superseded pairs, or low-overlap unrelated pairs prior to invoking the LLM classifier, nor does `tasks.py:638` skip enqueuing conflict jobs for `knowledge_eligible=False` documents.

**Goal:** Redesign the Conflict Resolution job and lock hierarchy across Stages A–D while keeping `conflict_resolution_job_enabled = True` (never disabling conflict detection), preserving every Sprint 1 `C1` (`W35-01`/`W35-02`/`W35-03`) invariant and all HITL-locked (`_is_human_hitl_locked`) human decisions.

---

## 2. Verified Baseline Facts (Full Lock Graph & Code Audit)

### 2.1 Audited `.with_for_update()` & Implicit Lock Sites (`wave35-sag`)
| File & Line(s) | Current Lock / Write Sequence | Risk Assessment | Required `W35-05` Alignment |
|---|---|---|---|
| `jobs/tasks.py:906-1031` (`process_document` promotion) | `DocumentVersion` + `Document` (`sync_document_token_usage`, `L928`) → `UPDATE Document` (`L953`, takes `FOR KEY SHARE` on `Source`) → `SELECT Source FOR UPDATE` (`L972`) → `UPDATE Source` (`L987`) → `DocumentVersion` (`L1017`). Also calls `engine_manager.get_sag_embedding` inside lock (`L1001`). | **CRITICAL DEADLOCK:** `FOR KEY SHARE -> FOR UPDATE` upgrade cycle on `Source` under concurrent promotions/uploads. | Compute `vec_identity` before DB locks; acquire `Source (id ASC) FOR UPDATE` FIRST, then `Document (id ASC) FOR UPDATE`, then `DocumentVersion (id ASC) FOR UPDATE`, then perform updates; wrap promotion commit in bounded jittered `40P01` retry (max 3). |
| `jobs/tasks.py:1208-1257` (`delete_document_task`) | Deletes `KnowledgeConflictResolution` → deletes `Document` → `_refresh_source_counts` (`UPDATE Source`). | Inverted `KCR -> Document -> Source` order. | Lock `Source (id ASC) FOR UPDATE` before `Document`/`KCR` deletion. |
| `services/document_service.py:237-250` (`_recompute_document_temporal_intervals`) | `DocumentVersion` locked with `ORDER BY version_no ASC FOR UPDATE`. | Non-canonical ordering vs `id ASC`. | Lock `DocumentVersion` with `ORDER BY DocumentVersion.id ASC FOR UPDATE`, then sort by `version_no` in memory. |
| `services/document_service.py:502-521` (`create_document_from_upload`) | `INSERT Document` (`FOR KEY SHARE` on `Source`) → `UPDATE Source`. | `FOR KEY SHARE -> FOR NO KEY UPDATE` on `Source`. | Acquire `Source (id ASC) FOR UPDATE` before inserting `Document`. |
| `services/document_service.py:717-795` (`reprocess_document`) | `UPDATE Document` → `_refresh_source_counts` (`UPDATE Source`) → `DocumentVersion`. | Inverted `Document -> Source` when `restart_from_scratch=True`. | Lock `Source (id ASC) FOR UPDATE` before `UPDATE Document` when `restart_from_scratch=True`. |
| `services/document_service.py:1243-1323` (`delete_document` metadata_only) | `UPDATE Document` → `DELETE KCR` → `DELETE Document` → `_refresh_source_counts` (`UPDATE Source`). | Inverted `Document -> KCR -> Source`. | Lock `Source (id ASC) FOR UPDATE` before `UPDATE Document`. |
| `services/document_service.py:1839-2260` (`handle_document_upload`) | `Document FOR UPDATE` (`L1850`) → `INSERT Document` / `DocumentVersion FOR UPDATE` (`L1884`) → `UPDATE Source` (`L2239`). Only retries `IntegrityError`, not `40P01`. | **CRITICAL DEADLOCK** under concurrent uploads + promotions into same `Source`. | Write content-addressed snapshot file before lock or keep minimal; lock `Source (id ASC) FOR UPDATE` FIRST inside transaction before `Document (id ASC) FOR UPDATE` → `DocumentVersion`; wrap outer transaction in bounded jittered `40P01` retry (max 3). |
| `services/document_service.py:3083-3206` (`revoke_project_document`) | `Document FOR UPDATE` (`L3093/3106`) → `DocumentVersion ORDER BY version_no FOR UPDATE` (`L3120`) → `handle_document_revoked_conflicts` (mutates `KCR`) → `_refresh_source_counts` (`UPDATE Source`, `L3203`). | **CRITICAL DEADLOCK:** Inverted `Document -> DocumentVersion -> KCR -> Source` order vs `Source -> Document`. | Resolve `(doc_id, source_id)` via unlocked lookup first; then lock `Source (id ASC) FOR UPDATE` → `Document (id ASC) FOR UPDATE` → `DocumentVersion (id ASC) FOR UPDATE` → `KCR (pair_key ASC) FOR UPDATE`; wrap in `40P01` retry. |
| `services/document_service.py:3304-3480` (`commit_document_version_metadata_patch`) | `Document FOR UPDATE` (`L3312`) → `DocumentVersion FOR UPDATE` (`L3329..3352`) → `_recompute_document_temporal_intervals` → `reevaluate_resolutions_after_metadata_update` (`KCR`). Does not mutate `Source`. | Forward DAG (`2 -> 3 -> 4`); `_recompute_document_temporal_intervals` needs `DocumentVersion.id ASC`. | Align `_recompute_document_temporal_intervals` + KCR `ORDER BY pair_key ASC`. |
| `services/search_index_service.py:2355` (read-only audit — NOT modified) | `Document FOR UPDATE` → `resolve_temporal_supersedes` (`DocumentVersion`). No `Source` mutation. | Forward DAG (`2 -> 3`). Safe without modification. | Read-only audit verified; file untouched per ownership. |
| `services/knowledge_conflict_service.py:1614-1834` (`persist_conflict_decisions`) | Non-atomic `SELECT` then `INSERT/UPDATE KCR` with unsorted `pair_key`; implicit FK `FOR KEY SHARE` on `Document`/`DocumentVersion` during `INSERT KCR`. | **CRITICAL RACE (`uq_kcr_project_pair`)** + potential AB-BA with concurrent `revoke_project_document`. | Lock involved `Document (id ASC) FOR KEY SHARE` → `DocumentVersion (id ASC) FOR KEY SHARE` (verifying live active & `knowledge_eligible=True`), then PG `pg_advisory_xact_lock(hashtextextended(project_id || ':' || pair_key, 0))` sorted by `pair_key ASC`, then PG native `INSERT ... ON CONFLICT (project_id, pair_key) DO UPDATE ... WHERE <not_hitl_locked>` + SAVEPOINT fallback. |
| `services/knowledge_conflict_service.py:3132` (`_load_and_authorize_resolution_for_update`) | Locks single `KCR` row (`4`), unlocked reads only for `Document`/`DocumentVersion`/`SourceProjectMapping`. | Leaf (`4`) in DAG. Safe. | Preserved intact. |

### 2.2 Baseline Pytest & Infrastructure Check
- Isolated PostgreSQL 16.15 (`sag_wave35_test`): reachable (`55` tables initialized).
- Baseline conflict test run (`test_conflict_resolution_phase2.py`, `test_p2_conflicts_api.py`, `test_p2b_conflicts_web_api.py`): `36/37` passed (`1` SQLite temp-file sort error on 5000-row cap test under non-ASCII `%TEMP%`, to be verified with ASCII `TMP`).
- Identified `test_migration_0015_temporal_and_conflicts.py:871-872` asserting legacy defaults (`batch_size=8`, `timeout=20.0`); escalated to `@coordinator` for ownership guidance.

---

## 3. Architectural Design (Stages A–D)

### 3.1 Stage D — Canonical Lock Order & Deadlock Retry
- **Global Lock Hierarchy (Strict DAG):**
  1. `Source` (`ORDER BY Source.id ASC FOR UPDATE`)
  2. `Document` (`ORDER BY Document.id ASC FOR UPDATE`, or `FOR KEY SHARE` for conflict persistence read-verification)
  3. `DocumentVersion` (`ORDER BY DocumentVersion.id ASC FOR UPDATE`, or `FOR KEY SHARE` for conflict persistence read-verification)
  4. `KnowledgeConflictResolution` (`pg_advisory_xact_lock(hashtextextended(project_id || ':' || pair_key, 0))` + `ORDER BY KnowledgeConflictResolution.pair_key ASC FOR UPDATE`)
- **Deadlock Detection & Retry Helper:**
  - Detect PostgreSQL `SQLSTATE 40P01` (`orig.sqlstate == "40P01"` or `DeadlockDetectedError` in exception cause chain).
  - Bounded jittered retry: `max_attempts = 3`, delay `random.uniform(0.05, 0.20) * attempt`, clean `await session.rollback()` before re-executing the transaction unit.

### 3.2 Atomic Duplicate-Key Safe Persistence & Mid-Flight Revocation Guard
- Sort actionable decisions deterministically by `pair_key ASC` and deduplicate in-batch duplicates (preferring non-degraded / higher confidence).
- **Live Revocation & Eligibility Recheck Under `FOR KEY SHARE`:**
  - Before writing any `KCR` rows, load involved `Document` (`ORDER BY id ASC FOR KEY SHARE`) and `DocumentVersion` (`ORDER BY id ASC FOR KEY SHARE`) rows (for persisted DB rows).
  - If either side is now inactive, deleted, `REVOKED`/`FAILED`, temporally expired (`valid_to <= now`), or `knowledge_eligible=False`:
    - Never persist a new `ACTIVE`/`PENDING_REVIEW`/`DISMISSED_SCOPED` conflict.
    - If an existing `KCR` row for `pair_key` is still open (`ACTIVE`/`PENDING_REVIEW`/`NEEDS_REVALIDATION`) and its winner became revoked/inactive/ineligible, transition it cleanly to `REVOKED_WINNER` (removing `SUPERSEDES` edges); if its loser became revoked while `PENDING_REVIEW`, transition to `DISMISSED_SCOPED`.
- **PostgreSQL Atomic Upsert (`uq_kcr_project_pair`):**
  - Acquire `SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))` in ascending `pair_key` order (64-bit hash key `f"{project_id}:{pair_key}"`).
  - Execute PostgreSQL `insert(KnowledgeConflictResolution).values(...).on_conflict_do_update(index_elements=["project_id", "pair_key"], set_={...}, where=<not_human_hitl_locked>).returning(KnowledgeConflictResolution.id)`.
  - SQL HITL guard strictly matches `_is_human_hitl_locked(row)`: NEVER overwrites `resolution_mode = 'MANUAL_HITL'` OR `(resolution_mode = 'KEEP_BOTH_SCOPED' AND resolved_by IS NOT NULL AND btrim(resolved_by) <> '' AND resolved_by NOT LIKE 'system:%')`.
- **SQLite / Edge SAVEPOINT Fallback:**
  - Wrap each row upsert in `async with session.begin_nested():` so any `IntegrityError` rolls back only the nested SAVEPOINT, reloads the committed row by `(project_id, pair_key)`, enforces `_is_human_hitl_locked`, and updates safely without poisoning the enclosing batch transaction.
- **Lifecycle Cascade Alignment:**
  - `handle_document_revoked_conflicts`, `reconcile_resolutions_after_version_ready`, and `reevaluate_resolutions_after_metadata_update` order `KCR` locks by `KnowledgeConflictResolution.pair_key.asc()` with `.with_for_update()`.

### 3.3 Stage A — Deterministic Pre-Screening Before LLM Classifier
- Exported pure/deterministic helper `screen_conflict_candidates(candidates, *, now_utc=None, min_lexical_overlap=..., high_cosine_bypass=...) -> tuple[list[ConflictCandidate], ConflictPrescreenStats]`:
  1. **Ineligible (`W35-01`):** Exclude any candidate where `new_version.knowledge_eligible` or `existing_version.knowledge_eligible` is `False` (also enforced in SQL `_list_active_cross_document_version_ids`, Qdrant `must` filter, `_verify_live_document_gate`, Phase D target verification, and `tasks.py:638` enqueue guard).
  2. **Revoked / Inactive / Expired:** Exclude any candidate with `status in _BLOCKED_VERSION_STATUSES`, `search_status not in _READY_SEARCH_STATUSES`, or `valid_to <= now_utc`.
  3. **Exact / Normalized Duplicate Text:** Normalize both passages (NFKC, casefold, strip formatting/punctuation/whitespace collapse); exclude when normalized text or normalized token sequence is identical (preserving any pair where even 1 digit or polarity word differs).
  4. **Same-Lineage Superseded Historical Pairs:** Exclude when `new_document_id == existing_document_id`, `new_version.supersedes_id == existing_version_id`, `existing_version.supersedes_id == new_version_id`, or both documents share the same `logical_source_id`.
  5. **Low-Overlap Unrelated Pairs:** When `cosine_similarity < conflict_prescreen_high_cosine_bypass` (default `0.86`) AND `detect_semantic_signals(...)` finds no contradiction/supersession signal:
     - Same-script passages: exclude when meaningful non-stopword content tokens (with 4-char prefix stem matching for words `>= 5` chars) have `< 2` shared tokens OR overlap coefficient `< conflict_prescreen_min_lexical_overlap` (default `0.12`).
     - Cross-lingual passages (e.g., Vietnamese vs ASCII English): fail-open (preserve candidate) unless `cosine_similarity < 0.78` AND `0` shared tokens/numbers/codes so bilingual conflicts are never dropped.
- Attach `prescreen_stats` onto `ResolveDocumentConflictsResult.to_payload_dict()` for structured observability.

### 3.4 Stages B–C — Tuned Config & Adaptive Batch-Splitting LLM Classifier
- **`core/config.py` (preserving `conflict_resolution_job_enabled: bool = True`):**
  - `conflict_classifier_batch_size: int = Field(default=3, ge=1, le=20)` (was `8`)
  - `conflict_classifier_timeout_seconds: float = Field(default=45.0, ge=2.0, le=180.0)` (was `20.0`)
  - `conflict_classifier_max_text_chars: int = Field(default=900, ge=200, le=10_000)` (was `1500`)
  - `conflict_classifier_max_concurrency: int = Field(default=2, ge=1, le=8)` (NEW)
  - `conflict_classifier_split_retry_backoff_seconds: float = Field(default=0.25, ge=0.0, le=10.0)` (NEW)
  - `conflict_prescreen_min_lexical_overlap: float = Field(default=0.12, ge=0.0, le=1.0)` (NEW)
  - `conflict_prescreen_high_cosine_bypass: float = Field(default=0.86, ge=0.5, le=1.0)` (NEW)
  - *(Plus any MDP v2 config fields requested by `@retrieval-opt` as sole Sprint 2 writer of `core/config.py`.)*
- **Adaptive Batch-Splitting Retry (`classify_conflict_candidates`):**
  - Execute batches of size `batch_size` (default `3`).
  - If a multi-pair batch (`len(batch) > 1`) hits `TimeoutError` (or `classifier_invalid_json` / transient provider failure):
    - Wait bounded backoff (`conflict_classifier_split_retry_backoff_seconds`), then split into single-pair (`batch=1`) retries **once** (no infinite recursion) guarded by `asyncio.Semaphore(conflict_classifier_max_concurrency)`.
    - Pairs whose `batch=1` retry succeeds return normal `degraded_fallback=False` decisions!
    - Any pair whose `batch=1` retry still fails/times out (or an initial `len(batch) == 1` failure) fails closed to `_fallback_classify_candidate(..., reason=...)` (`degraded_fallback=True` -> `PENDING_REVIEW / UNRESOLVED`, NEVER `ACTIVE / AUTO_POLICY`).
  - Partial batch failure (e.g., 2 valid items + 1 missing/malformed item in a `batch=3` response): keep the 2 valid LLM items and run 1 single-pair retry for the missing/malformed item (failing closed only if the retry also fails).
  - Record structured split-retry & token-usage telemetry cleanly under `component="conflict_classifier"` (kept separate from `0`-LLM-token core indexing).

---

## 4. Proposed File-by-File Changes (Strictly Within Ownership)
- `SAG/docs/Thang_Task/wave35-conflict-redesign/researchtask.md` (NEW — this record)
- `SAG/apps/api/sag_api/core/config.py`
- `SAG/apps/api/sag_api/jobs/tasks.py`
- `SAG/apps/api/sag_api/services/document_service.py`
- `SAG/apps/api/sag_api/services/knowledge_conflict_service.py`
- `SAG/apps/api/tests/test_w35_05_conflict_redesign.py` (NEW)
- `WAVE35_SAG_HARDENING/reports/06_W35_05_CONFLICT_JOB_REDESIGN.md` (NEW)

## 5. Test Matrix & Acceptance Checklist
- [x] Stage A deterministic screening: excludes `knowledge_eligible=False`, revoked/inactive/expired, exact & normalized duplicates, same-lineage superseded pairs, and low-overlap unrelated pairs; preserves genuine EN/VI/bilingual contradictions; measured `75.0%` reduction (`9/12` filtered, `3/3` genuine conflicts preserved) on realistic multi-doc fixture (`test_stage_a_prescreen_realistic_multidoc_reduction_and_contradiction_recall`).
- [x] Stage B–C adaptive classifier: `conflict_resolution_job_enabled=True`; tuned defaults (`batch_size=3`, `max_text_chars=900`, `timeout=45.0s`); `batch=3` timeout splits into `batch=1` once with bounded concurrency (`<= 2`) and recovers cleanly; partial batch failure preserves valid pairs and recovers/fails-closed missing pair; persistent timeout fails closed to `PENDING_REVIEW / UNRESOLVED` (NEVER `ACTIVE / AUTO_POLICY`).
- [x] Stage D real PostgreSQL 16 (`sag_wave35_test`, ephemeral isolated schema) 8-way concurrent document upload + 8-way concurrent `tasks.process_document` promotion into the same `Source`: **`0` `DeadlockDetectedError`** and exact `Source.document_count == 8`, `chunk_count`, `event_count` consistency (`test_pg16_8way_concurrent_upload_and_promotion_zero_deadlocks`).
- [x] Real PostgreSQL 16 (`sag_wave35_test`) 6-way concurrent symmetric `(Doc A, Doc B)` / `(Doc B, Doc A)` conflict persistence: **`0` `UniqueViolationError` on `uq_kcr_project_pair`**, **`0` `DeadlockDetectedError`**, exact `1` `KnowledgeConflictResolution` row and `1` `SUPERSEDES` edge (`test_pg16_concurrent_symmetric_conflict_jobs_zero_unique_violation`).
- [x] Real PostgreSQL 16 HITL human-resolution preservation (`MANUAL_HITL` and human `KEEP_BOTH_SCOPED`) verified under both 4-way concurrent retries and direct PostgreSQL `INSERT ... ON CONFLICT ... WHERE` SQL probe (`test_pg16_hitl_preservation_under_concurrent_retries_and_sql_on_conflict_guard`).
- [x] Worker restart / job redelivery idempotency + mid-flight revocation during conflict processing + concurrent `revoke_project_document` vs `persist_conflict_decisions` race verified on real PG 16 (`0` deadlocks, `0` stale conflicts persisted, open winner-revoked conflict expired to `REVOKED_WINNER`).
- [x] Existing SAG conflict, migration, metadata, versioning, ingestion, supersession, and Sprint 1 (`W35-01`/`W35-02`/`W35-03`) pytest suites pass with `0` regressions.

## 6. Out of Scope
- `propagation_engine.py`, `search_unit_retrieval_service.py` (owned by `@retrieval-opt`).
- `search_unit_store.py`, `revocation_guard.py`, `retrieval_service.py`, `agent_service.py`, `claim_repair_service.py`, `search_index_service.py`, `migrations/0001..0017`.
- Any paid DeepSeek API calls (`$0.00` policy `DEC-W35-001`) or edits to `sag-laya-integration` main tree.

## 7. Implementation Outcome & Verification

### 7.1 Actual Changed & Added Files (`ingest-conflict` Ownership, `wave35-sag`)
- Modified tracked files (delta vs Sprint 1 `C1` snapshot):
  - `SAG/apps/api/sag_api/core/config.py` (`+23 / -3` — W35-05 conflict defaults + 13 dev-tuned W35-04 MDP v2 fields requested by `@retrieval-opt` in `#93`)
  - `SAG/apps/api/sag_api/jobs/tasks.py` (`+199 / -127`)
  - `SAG/apps/api/sag_api/services/document_service.py` (`+302 / -107`; all Sprint 1 `W35-01`/`W35-03` edits preserved 100%)
  - `SAG/apps/api/sag_api/services/knowledge_conflict_service.py` (`+1277 / -325`)
  - `SAG/apps/api/tests/test_migration_0015_temporal_and_conflicts.py` (`+2 / -2` — ONLY lines 871-872 default-value assertions updated per coordinator approval `#86`)
- New files:
  - `SAG/docs/Thang_Task/wave35-conflict-redesign/researchtask.md`
  - `SAG/apps/api/tests/test_w35_05_conflict_redesign.py` (13 unit + real PG 16 concurrency/deadlock/atomic-upsert tests)
  - `WAVE35_SAG_HARDENING/reports/06_W35_05_CONFLICT_JOB_REDESIGN.md`

### 7.2 Verification Outcomes (`$0.00` Paid API Spend)
- `uvx ruff check` across all 6 touched Python files: **PASS (`0` errors, `RUFF_EXIT=0`)**.
- `pytest -v tests/test_w35_05_conflict_redesign.py`: **`13/13 PASSED` (`85.10s`)** across SQLite and real PostgreSQL 16.15 (`sag_wave35_test`, ephemeral isolated schemas cleaned up on teardown).
- Existing conflict & migration regression suites (`test_conflict_resolution_phase2.py`, `test_migration_0015_temporal_and_conflicts.py`, `test_p2_conflicts_api.py`, `test_p2b_conflicts_web_api.py`, `test_wave3a_trees_conflict_temporal_ecce.py`, `test_triad_rework_fixes.py`, excluding 1 pre-existing sandboxed Windows SQLite 5000-row temp-sort test verified failing identically on baseline before any W35-05 edit): **`118/118 PASSED` (`30.75s`)**.
- Existing document, versioning, ingestion, supersession & Sprint 1 suites (`test_p1_document_metadata_api.py`, `test_p3_versioning_and_cleanup.py`, `test_canonical_ingestion_readiness.py`, `test_p2_unit_supersession_overlay.py`, `test_unit_supersession_retrieval_phase2.py`, `test_w35_03_job_id_and_storage.py`, `test_w35_01_02_eligibility_and_revocation.py`): **`150/150 PASSED` (`289.25s`)**.
- Isolation verified: `sag-laya-integration` main tree untouched; zero `git commit` / `git push`; `sag_wave35_test.public` verified clean (`0` leftover test rows).

### 7.3 Database, Configuration, Security & Rollback Impact
- **DB Impact:** Zero schema or migration changes (`migrations/0001..0017` untouched). Uses native PostgreSQL 16 `FOR UPDATE`, `FOR KEY SHARE`, 64-bit `pg_advisory_xact_lock(hashtextextended(..., 0))`, and `INSERT ... ON CONFLICT (project_id, pair_key) DO UPDATE ... WHERE <not_human_hitl_locked>`.
- **Config Impact:** `conflict_resolution_job_enabled` remains `True`. Defaults tuned to `conflict_classifier_batch_size=3`, `conflict_classifier_max_text_chars=900`, `conflict_classifier_timeout_seconds=45.0`; added `conflict_classifier_max_concurrency=2`, `conflict_classifier_split_retry_backoff_seconds=0.25`, `conflict_prescreen_min_lexical_overlap=0.12`, `conflict_prescreen_high_cosine_bypass=0.86`. All env-var overridable.
- **Security & Governance Impact:** Hard `knowledge_eligible=True` enforcement across discovery, Qdrant filter, enqueue, and Phase D prevents Tier-4 Task Notes/drafts from triggering or superseding approved conflicts; SQL-level HITL lock guard guarantees human decisions are never overwritten; degraded fallback remains strictly fail-closed (`PENDING_REVIEW / UNRESOLVED`).
- **Rollback:** Instant env-var rollback (`SAG_CONFLICT_CLASSIFIER_BATCH_SIZE=8`, `SAG_CONFLICT_CLASSIFIER_TIMEOUT_SECONDS=20.0`, or emergency `SAG_CONFLICT_RESOLUTION_JOB_ENABLED=false`) without schema rollback.
- **Remaining Operational Verification:** Live DeepSeek-V3.2 Enterprise-4 timeout-rate measurement (`< 2%` target) awaits paid API approval (`DEC-W35-001`, Sprint 4 `W35-09`).

