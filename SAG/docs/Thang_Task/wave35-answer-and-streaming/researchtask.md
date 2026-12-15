# Wave 3.5 Sprint 3 Research Task — Answer Intelligence, Canonical Refusal & Secure Progressive Streaming (`W35-06`, `W35-07`, `W35-08`)

**Task Folder:** `SAG/docs/Thang_Task/wave35-answer-and-streaming/researchtask.md`  
**Worktree:** `.local/worktrees/wave35-sag` (on top of verified Sprint 1 `C1` `W35-01/02/03` + Sprint 2 `C2` `W35-04/05`)  
**Owner:** Agent 05 + 06 (`answer-stream`, Answer Intelligence & Streaming Engineer)  
**Date:** `2026-12-14`  
**Governance References:** `AGENTS.md`, `.agents/rules/05-repository-specific-workflow.md`, `WAVE3_AI_RESEARCH_VALIDATION/WAVE3.5_SAG_HARDENING_BACKLOG.md`, `WAVE35_SAG_HARDENING/coordination/DECISION_LOG.md` (`DEC-W35-001`, `DEC-W35-004`), `WAVE35_SAG_HARDENING/coordination/FILE_OWNERSHIP.md`

---

## 1. Scope & Problem Statement (Verified Code + Wave 3 Live Evidence)

This task implements Sprint 3 SAG-side hardening across three tightly coupled workstreams with **$0.00 paid API spend** (`DEC-W35-001`) while preserving **100%** of Sprint 1 (`knowledge_eligible`, Pre-ANN ACL, `revocation_guard`, `new_id()`) and Sprint 2 (`W35-04` MDP v2, `W35-05` Conflict Job) changes:

1. **`W35-06` — Adaptive Claim Critic & Windowed Fast-Pass (`claim_repair_service.py`, `agent_service.py`, `core/config.py`)**
   - **Wave 3 Baseline Evidence (`EXP-E2E-STAGE4C-LIVE-20261213`):** Claim Critic improved strict citation precision (`+3.87 pp`) and `>=4` correctness pass rate (`+4.0 pp`) with `0.00%` contradiction rate, but added **`+6,425 ms` mean / `+5,404 ms` p50 E2E latency** (`17,268 ms` vs `11,864 ms` in `A11_NoClaimCritic`) and `+24.5%` generation cost.
   - **Root Cause Verified on Real `45` Wave 3 Transcripts (`30` `Agent_Full` + `15` `A13_NoGear2Escalation`):** `can_fast_pass_claim_audit()` (`claim_repair_service.py:1030-1177`) fired **`0 / 45` (`0.0%`)** due to five compounding defects confirmed by offline replay:
     1. `L1064`: passed `evidence_meta_by_n={}` (empty) to `run_deterministic_pre_audit()`, flagging legitimate cited document/artifact codes and effective years (`DOC-PAY-ADR-003` -> `'003'`, `ADR-015` -> `'015'`, `2026`) as `suspect_numbers` on **`15 / 17`** suspect-number rejections.
     2. `L1106`: `if len(cited_ns) > 1: return False` rejected every clause citing 2+ passages (`[1][2]`, `11` clauses).
     3. `L1131-1138`: `clause_negs != passage_negs` compared a 1-line answer clause against ALL negation tokens across the entire 500-token evidence chunk (`27 / 45` rows).
     4. `L1140-1147`: `clause_dirs != passage_dirs` compared directional/comparative words against the ENTIRE passage (`30 / 45` rows).
     5. `L1162`: rigid `0.70` raw surface-word overlap rejected natural bilingual paraphrases (e.g., `CLD-EVAL-036`: `0.53` and `0.63` overlap despite 100% numeric & code grounding).
     6. *(Historical Wave 3 note)*: `34 / 45` raw Wave 3 rows also carried spurious `conflict_status="ACTIVE_CONFLICT"` stamps caused by Wave 3's `83.2%` conflict-job timeout bug (fixed in Sprint 2 `W35-05`). `has_risky_evidence_metadata()` MUST remain 100% strict (NEVER bypassed).

2. **`W35-07` — Canonical `answer_status` / `answer_disposition` & Search `FRR` Reduction (`claim_repair_service.py`, `retrieval_service.py`, `evidence_service.py`, `agent_service.py`)**
   - **Bug A — Agent Cited-Abstention Misclassification:** `claim_repair_service.py:676` (`looks_like_pure_refusal = absence_count >= 1 and substantive_cited_count == 0`) leaves `answer_status="answered"` whenever an honest abstention cites retrieved documents to explain what is missing (`qst_0481`, `qst_0482`, `qst_0484` in `Agent_Full` -> `API AbstF1 = 0.500` vs `Prose AbstF1 = 0.909`).
   - **Bug B — Search `32.46%` False Refusal Rate (`37 / 114` on `B6`):**
     - `22 / 37` (`59.5%`) failed closed with `no_answer_reason="weak_evidence"` at `retrieval_service.py:2127, 2339` solely because the LLM returned `{"answerability": "answered", "answer": "..."}` without `[n]` brackets and Search lacked deterministic citation attachment.
     - `15 / 37` (`40.5%`) failed closed with `no_answer_reason="insufficient_evidence"` (and caused `VER-GOV-01` & `VER-GOV-06` to over-refuse despite Rank `#1` active approved document retrieval) due to overly cautious prompt framing in `evidence_service.py:449-476`.

3. **`W35-08` — Secure Progressive Streaming & Latency Instrumentation (`retrieval_service.py`, `agent_service.py`, `api/v1/search.py`, `core/config.py`)**
   - **Wave 3 Baseline Evidence (`17_PERFORMANCE_PROFILING.md`):** `streaming_progressive_enabled=False` buffers 100% of tokens until post-gen verification (`TTFVAD p50 = 5,601 ms` Search `B6`, `17,265 ms` Agent `Agent_Full` — only `0.8–3.1 ms` before E2E), with no non-sensitive progress phase events and no separation between `first_progress_ms`, `first_raw_provider_token_ms`, `first_verified_answer_ms`, `e2e_ms`, and `cancellation_ms`.
   - **Non-Negotiable Security Mandate (`DEC-W35-004` §10.3 & §19):** NEVER emit raw unverified LLM text before mandatory authorization + verification; NEVER treat client-side `replace` as a security recall mechanism.

---

## 2. Current Code Flow & Existing Contracts Verified

- **Claim Pre-Audit, Fast-Pass & Critic:** `SAG/apps/api/sag_api/services/claim_repair_service.py`
  - `run_deterministic_pre_audit()` (`L540-684`), `can_fast_pass_claim_audit()` (`L1030-1177`), `_run_claim_critic()` (`L1341-1431`), `audit_and_repair_grounded_answer()` (`L1571-1793`).
- **Search Synthesis & Streaming:** `SAG/apps/api/sag_api/services/retrieval_service.py` (`L1854-2370`) & `SAG/apps/api/sag_api/api/v1/search.py` (`L486-556`, `L682-858`) & `SAG/apps/api/sag_api/services/evidence_service.py` (`L440-587`).
  - Sprint 1 `W35-02` hooks verified intact: `_verify_post_gen_search_authorization()` (`retrieval_service.py:1929`), `principal=principal, session=None` (`search.py:688-689, 765-766, 817-818`), and `revoked_in_flight` clearing of `sections`/`citations`/`exploration_id` (`search.py:493-545, 697-722`).
- **Agent Chat Unified Runtime:** `SAG/apps/api/sag_api/services/agent_service.py` (`L3588-5037`).
  - Sprint 1 `W35-02` hooks verified intact: `is_version_or_project_revoked` (`L3865`), post-gen `verify_live_evidence_authorization` (`L4734-4855`).
- **Cross-Repo Contract Confirmed with `@be-fe-integ` (`#102` / `#103`):**
  - Agent SSE: additive `event: stream.progress` (`phase`, `label`, `elapsed_ms`), verified `message.delta` (`verified: true`, `verification_tier`), additive `run.completed` fields (`answer_disposition`, `abstention_explanation`, `revoked_by_security_guard`, `timings`, extended `verification`).
  - Search SSE: additive `event: progress` (`phase`, `label`, `elapsed_ms`), verified `summary.delta` (`verified: true`, `verification_tier`), additive `stats` fields on `SearchResponse` (`stats.timings`, `stats.answer_disposition`, `stats.revoked_by_security_guard`, `stats.citation_repair`). Zero edits to `schemas/search.py`.

---

## 3. Security & ACL Boundary Analysis

1. **Pre-Retrieval / Pre-Stream Barrier (Unchanged from Sprint 1):** Pre-ANN Qdrant `knowledge_eligible=True` + SQL `_load_current_ready_versions_checked` + `_verify_selection_scope` run strictly before any LLM prompt assembly.
2. **Zero Unverified Text on Wire (`DEC-W35-004`):**
   - Default `streaming_progressive_enabled: bool = False` buffers all answer prose until full verification + live PostgreSQL authorization recheck pass.
   - Opt-in `streaming_progressive_enabled=True` releases ONLY complete sentences after pre-stream ACL/eligibility/version + zero risky metadata (`ACTIVE_CONFLICT`/`is_superseded`) + live `is_version_or_project_revoked` check + deterministic Tier-0/Tier-1 sentence verification (`verify_progressive_sentence_block`). On any failure or escalation signal, streaming falls back cleanly to buffered verified release.
3. **Mid-Stream Revocation Abort:** Detecting revocation via `is_version_or_project_revoked` during streaming immediately aborts the upstream provider generator (`handle.cancel()` / `aclose()`), discards buffered content, skips DB persistence of revoked text, records `cancellation_ms`, and emits terminal `no_answer` + `source_revoked_in_flight` + `revoked_by_security_guard=True` + `citations=[]`.
4. **Non-Sensitive Progress Events:** Progress frames emit only whitelisted generic phase enum keys and fixed generic labels — never document titles, source names, snippets, or hidden thoughts.
5. **Fast-Pass Tier-0 Invariants (NEVER Bypassed):** Risky metadata (`ACTIVE_CONFLICT`, `is_superseded`), invalid/missing citations, session citations `[S#]`, fabricated numbers/versions/codes, inverted negation, inverted comparators/direction, single-letter label swaps, asymmetric relation inversions (`A depends on B` vs `B depends on A`), ungrounded comma-split predicate tails, continuous CJK/Thai/Khmer scripts, and meta-absence refusals ALWAYS fail Fast-Pass and escalate to Tier-2 Claim Critic or fail-closed refusal.

---

## 4. Proposed File-by-File Changes (Strict Ownership)

| File | Planned Changes |
|---|---|
| `SAG/apps/api/sag_api/core/config.py` | Add rollback-safe Sprint 3 flags (preserving all Sprint 2 flags): `claim_fast_pass_max_citations_per_clause=3`, `claim_fast_pass_min_overlap=0.48`, `search_citation_repair_enabled=True`, `search_synthesis_prompt_version="v2"`, `streaming_progress_events_enabled=True` (keep `streaming_progressive_enabled=False` safe default). |
| `SAG/apps/api/sag_api/services/claim_repair_service.py` | (1) `FastPassDecision` + windowed sentence-aligned `evaluate_fast_pass_claim_audit()` / `can_fast_pass_claim_audit()` (safe doc-code/year metadata extraction, `<=3` multi-cite union grounding, `±1` sentence window negation/directional parity, diacritic/stem-aware overlap + predicate-tail anti-hallucination guard, 100% numeric/version/code/label grounding, asymmetric binary relation inversion check); (2) `verify_progressive_sentence_block()` for `W35-08`; (3) `AnswerDispositionResult` + `classify_answer_disposition()` + extended `_META_ABSENCE_RE` + Critic JSON `answer_disposition` support; (4) `attach_deterministic_citations()` for Search `weak_evidence` recovery. |
| `SAG/apps/api/sag_api/services/evidence_service.py` | Calibrate `_search_prompt_messages()` (`v2` default, `v1` rollback) with 3-way grounding rubric ensuring active single-version documents (`VER-GOV-01`, `VER-GOV-06`) answer cleanly with `[n]` citations without loosening unanswerable abstention. |
| `SAG/apps/api/sag_api/services/retrieval_service.py` | (1) Integrate `attach_deterministic_citations()` before `weak_evidence` discard when `search_citation_repair_enabled=True` (fail closed if ungroundable); (2) Add non-sensitive `progress` updates (`emit_progress` opt-in for SSE route), verified sentence-block progressive streaming from JSON `"answer"` when `streaming_progressive_enabled=True` + zero risky metadata, immediate upstream `aclose()` abort on mid-stream revocation with `cancellation_ms`, and strict monotonic `timings` + `answer_disposition` + `revoked_by_security_guard`. |
| `SAG/apps/api/sag_api/api/v1/search.py` | Emit `event: progress` (`searching_knowledge`, `selecting_evidence`, `generating_answer`, `verifying_answer`), verified `summary.delta` metadata, and attach `timings`, `answer_disposition`, `revoked_by_security_guard`, `citation_repair` into `SearchResponse.stats` (preserving Sprint 1 `F-02` hooks 100%). |
| `SAG/apps/api/sag_api/services/agent_service.py` | (1) Wire `evaluate_fast_pass_claim_audit()` telemetry into `verification_meta`; (2) Wire `classify_answer_disposition()` across both Fast-Pass and Critic paths so `cited_abstention` sets `answer_status="no_answer"`, `no_answer_reason="insufficient_evidence"`, optional non-revoked `abstention_explanation`; (3) Emit non-sensitive `stream.progress` events, enforce `DEC-W35-004` verified sentence-block streaming when `streaming_progressive_enabled=True` (holding unverified fragments and falling back to buffered on escalation), abort upstream immediately via `handle.cancel()` + skip DB persistence on mid-stream revocation, and emit monotonic `timings` + `revoked_by_security_guard`. |
| `SAG/apps/api/tests/test_w35_06_07_08_critic_refusal_streaming.py` | Comprehensive deterministic `$0.00` test suite covering `W35-06` (incl. all 4 §17 adversarial cases + 45-row Wave 3 replay assertions), `W35-07` (incl. `qst_0481/0482/0484` replay, genuine partial answers, Search citation attachment & fail-closed ungrounded rejection, `VER-GOV-01/06` prompt calibration), and `W35-08` (progress non-leakage, safe default buffered mode, opt-in verified sentence-block streaming, mid-stream revocation abort + cancellation timing + zero DB persistence, timing monotonicity invariants). |

---

## 5. Out-of-Scope & Known Gaps

- **Out of Scope:** Live paid LLM runs (`DeepSeek-V3.2` / `Qwen3-30B-A3B` — deferred to `W35-09` pending paid API approval per `DEC-W35-001`), DB schema migrations, Qdrant/MDP v2 changes, `DATN_BE`/`DATN_FE` edits (owned by `@be-fe-integ`).
- **Known Legacy Test Conflict Noted to `@coordinator` (`#104`):** `test_p1_grounding_search.py:151` (pre-`W35-07` uncited rejection on a grounded sentence) and `test_full_audit_remediation.py:411` (pre-`DEC-W35-004` raw unverified fragment streaming) are outside our strict file ownership; awaiting coordinator instruction on whether to update in-place or hand off.
- **Note on Acceptance Scope:** Passing mock/deterministic/offline-replay tests proves code correctness, safety invariants, and regression coverage at `$0.00`, NOT live production LLM latency/quality acceptance (which remains gated on `W35-09` live holdout execution).

---

## 6. Acceptance Checklist

- [x] `W35-06`: Windowed Fast-Pass activates on real clean Wave 3 transcripts (`0/45` -> `3/45 (6.7%)` / `3/39 (7.7%)` on clean post-`W35-05` Agent hard-slice, `0/45` on raw `ACTIVE_CONFLICT`-stamped Wave 3 metadata proving 100% strict Tier-0 safety, and `5/77 (6.5%) -> 14/77 (18.2%)` = `2.8x` on `B6` grounded answers), `0%` false fast-pass on contradicted/unanswerable/risky rows, and all 4 §17 adversarial cases pass with positive twins.
- [x] `W35-07`: `classify_answer_disposition()` classifies `qst_0481`, `qst_0482`, `qst_0484` as `cited_abstention` (`answer_status="no_answer"`, `no_answer_reason="insufficient_evidence"`, `API AbstF1: 0.500 -> 0.909`) with `0/25` false abstentions on genuine partial/answerable rows; Search deterministic citation attachment recovers `45/77 (58.4%)` bracket-stripped `B6` answers while failing closed on fabricated/flipped/inverted drafts.
- [x] `W35-08`: Zero unverified confidential text emitted on wire (`DEC-W35-004`), non-sensitive `progress`/`stream.progress` events verified leak-free (preserving frozen `/search/stream` BFF SSE set by default via `search_stream_progress_events_enabled=False`), mid-stream revocation aborts upstream generator/handle with `cancellation_ms >= 0` and skips DB persistence, timing monotonicity `0 <= retrieval_ms <= first_verified_answer_ms <= e2e_ms` strictly verified.
- [x] `ruff check` (`0` errors across all 9 modified/new Python files), `git diff --check` (`exit=0`), and full 18-suite `pytest` regression (`271 passed, 0 failed`, including `test_w35_06_07_08_critic_refusal_streaming.py` `20/20`, Sprint 1 `test_w35_01_02` `19/19`, Sprint 2 `W35-03/04/05`, and coordinator-approved `#105` updates to `test_p1_grounding_search.py` and `test_full_audit_remediation.py`).
- [x] Reports `07_W35_06_ADAPTIVE_CLAIM_CRITIC.md`, `08_W35_07_ANSWER_STATUS_AND_REFUSAL.md`, `09_W35_08_SECURE_STREAMING.md` written and `researchtask.md` updated with actual outcomes.

---

## 7. Actual Verification Outcomes (`$0.00` Paid Spend)

- **Worktree:** `F:\LEARN KÌ 8\ĐATN\.local\worktrees\wave35-sag` (`0` commits, `0` pushes, main `sag-laya-integration` untouched)
- **Modified / Added Owned Files:**
  - `SAG/docs/Thang_Task/wave35-answer-and-streaming/researchtask.md` (NEW)
  - `SAG/apps/api/sag_api/core/config.py`
  - `SAG/apps/api/sag_api/services/claim_repair_service.py`
  - `SAG/apps/api/sag_api/services/evidence_service.py`
  - `SAG/apps/api/sag_api/services/retrieval_service.py`
  - `SAG/apps/api/sag_api/services/agent_service.py`
  - `SAG/apps/api/sag_api/api/v1/search.py`
  - `SAG/apps/api/tests/test_w35_06_07_08_critic_refusal_streaming.py` (NEW — 20 tests)
  - Coordinator-approved `#105` surgical legacy test updates: `SAG/apps/api/tests/test_p1_grounding_search.py:151-174` & `SAG/apps/api/tests/test_full_audit_remediation.py:410-431`
- **Reports Written:**
  - `WAVE35_SAG_HARDENING/reports/07_W35_06_ADAPTIVE_CLAIM_CRITIC.md`
  - `WAVE35_SAG_HARDENING/reports/08_W35_07_ANSWER_STATUS_AND_REFUSAL.md`
  - `WAVE35_SAG_HARDENING/reports/09_W35_08_SECURE_STREAMING.md`
- **Checks Executed:**
  - `uv tool run ruff check` (all 9 modified/new Python files): **All checks passed (`0` errors)**
  - `git diff --check`: **PASS (`exit=0`)**
  - `pytest` (18 suites): **`271 passed, 0 failed`** (`59.97s`)
- **Deferred Scope:** Live paid LLM latency p50/p95 and live Search `FRR` acceptance remain scoped to `W35-09` (`DEC-W35-001`).
