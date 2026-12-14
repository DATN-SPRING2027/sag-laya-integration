# Research Task — Wave 3.5 Sprint 2: MDP v2, `soft_bipartite` & Adaptive Retrieval Optimization (`W35-04`)

## 1. Context & Objective

Wave 3 live retrieval & ablation benchmarks (`WAVE3_AI_RESEARCH_VALIDATION/08_ABLATION_STUDY.md`, `FINAL_ACCEPTANCE_REPORT.md` §2.1 & §3.2, baseline `sag@103df40` = `C0`) exposed a structural Top-5 vs. Top-10 trade-off in Multi-Data Propagation Engine v2 (`MDP v2`):

- **At `K = 5`:** Zeroing `soft_bipartite` (`A07b`) tied `B6/A00` on `EvCov@5` (`0.6508` vs `0.6508`) while improving Core-7 micro `Recall@5` by `+0.57 pp` (`0.8184` vs `0.8127`), `MRR@5` (`0.7843` vs `0.7824`), `nDCG@5` (`0.7655` vs `0.7618`), `MH_frac@5` (`0.7801` vs `0.7604`), and `MH_all@5` by `+2.25 pp` (`0.5955` vs `0.5730`). On Policy D (`n=278`), `B6` = `0.8406` vs `A07b` = `0.8457`. On the enterprise `dev` split (`n=126` Policy D), `A07b` led `C0` by `+1.19 pp` `R@5` (`0.7524` vs `0.7405`), `+1.19 pp` `R@10` (`0.8204` vs `0.8085`), and `+9.53 pp` `MH_all@5` (`0.1905` vs `0.0952`).
- **At `K = 10`:** Full `B6/A00` retained `+1.30 pp` `EvCov@10` (`0.6845` vs `0.6715`) and `+1.12 pp` `MH_all@10` (`0.6742` vs `0.6629`) over `A07b`, proving legitimate entity bridges add real recall in ranks `6–10`.
- **High-Precision Channel Winner (`A07d`):** Zeroing `artifact_2hop` caused a statistically significant drop of `-1.12 pp` `Recall@5` (`95% CI [+0.0027, +0.0226]`, $p_{\text{raw}}=0.0273$) and `-0.67 pp` `nDCG@5` ($p_{\text{raw}}=0.0075$), yet `_DEFAULT_CHANNEL_WEIGHTS` currently weights `artifact_2hop` (`0.75`) BELOW `soft_bipartite` (`1.00`).
- **Temporal & Authority Reranking (`A09`):** Single largest Holm–Bonferroni significant ranking component (`+2.16 pp` `nDCG@5`, $p_{\text{HB}}=0.0136$) — MUST be preserved intact.

**Goal of `W35-04`:** Separate Sprint 1 `C1` (`W35-01` hard `knowledge_eligible=True` eligibility gate) impact from retrieval algorithm impact, then design and tune (`split == "dev"` ONLY — NEVER holdout `split == "test"`) configurable MDP v2 calibration and adaptive Fast/Deep retrieval mechanisms that eliminate standalone `soft_bipartite` Top-5 anchor displacement while preserving `EvCov@10`, `MH_all@10`, `artifact_2hop`, `A09`, and 100% of Sprint 1 security/ACL/eligibility/cache invariants.

---

## 2. Verified Current Flow & Root-Cause Code Diagnosis (`wave35-sag` Sprint 1 `C1` Base)

### 2.1 Inspected Source Files & Callers
- `SAG/apps/api/sag_api/services/propagation_engine.py`:
  - `L123-128` (`_DEFAULT_CHANNEL_WEIGHTS`): `{"directed_typed": 1.20, "soft_bipartite": 1.00, "bm25_residual": 0.85, "artifact_2hop": 0.75}`.
  - `L142-156` (`PropagationKU`) & `L260, L437` (`ScopePropagationGraph.ku_authority`): already stores `authority_tier: int` per passage, yet `run_soft_bipartite_propagation` (`L961-1213`) NEVER applies authority-tier damping.
  - `L714-776` (`assess_coverage_gap`): computes `uncovered_idf_ratio`, `propagation_intents` (`CAUSAL`, `IMPACT`, `LINEAGE`, `AUTHORITY`), and `distinct_seed_docs`. Branch `L765-767` (`single_seed_doc_breadth`: `distinct_seed_docs < 2 and requested_limit >= 3 and len(q_tokens) >= 3`) fires full MDP v2 expansion even on simple, single-hop queries already well-covered (`uncovered_idf_ratio ≈ 0`) by their top-1 authoritative document!
  - `L1077-1213` (`run_soft_bipartite_propagation`):
    - Marks `strong_bridge_passages.add(t_idx)` on any SINGLE exact entity bridge with `doc_df <= 5 and novelty >= 1.4` (`L1108-1109`) or any soft-alias bridge (`L1128`).
    - Normalizes `ppr_norm = cross_ppr / max_ppr` and `flow_norm = cross_flow / max_flow` (`L1178-1179`), then sets `is_strong_bridge = (p_idx in strong_bridge_passages or final_score >= 0.85)` (`L1208`). Because the top cross-doc passage almost always has `base_score ≈ 1.0 >= 0.85`, **standalone `soft_bipartite` auto-promotes its `#1` candidate to `is_strong_bridge=True` unconditionally**.
  - `L1334-1398` (`fuse_propagated_channels`): computes weighted RRF across channels and normalizes `norm_score = raw_rrf / max_rrf`. Crucially, when ONLY `soft_bipartite` fires, lowering `w_soft_bipartite` cancels out in `raw_rrf / max_rrf == 1.0`, proving channel re-weighting alone cannot cap standalone `soft_bipartite` displacement.
- `SAG/apps/api/sag_api/services/search_unit_retrieval_service.py`:
  - `L2023`: passes `authority_tier=int(ver.authority_tier or 4)` when building `PropagationKU`, inadvertently tagging legacy approved `authority_tier=None` versions as Tier 4 instead of neutral Tier 2 (contrasting with `retrieval_service.py:603` where `None` is neutral).
  - `L2868-3045` (`_expand_multi_hop_sections`):
    - Calls `fuse_propagated_channels(channel_results, seed_version_ids=seed_version_ids, limit=max(limit * 2, 12))` (`L3029`) WITHOUT passing configurable channel weights.
    - Calibrates `fused_v2` candidates (`L3034-3039`) as `top_anchor_score * (0.82 + 0.12 * cand.score)` whenever `cand.is_strong_bridge or cand.score >= 0.70` — injecting standalone `soft_bipartite` candidates at up to **`0.94 × top_anchor_score`**, displacing direct Stage-1 hybrid matches in ranks `1–5`.
  - `L4655-4708` (`_retrieve_search_unit_sections` adaptive trigger): evaluates `quick_gap = assess_coverage_gap(...)` and passes `force_v2_channels=run_v2_full` into `_expand_multi_hop_sections`, without separating Fast Path (simple, well-covered single-hop queries) from Deep Path (multi-hop, multi-entity/artifact, causal/impact/lineage/temporal, or genuine coverage gap).
  - `L4784-4858` (Stage-2 merge):
    - In `boosted_fused` (`L4804-4811`), ANY Stage-1 pool candidate touched by a propagated candidate with `exp_score >= 0.82 * top_seed_score` receives an extra `+0.08` bonus up to `hop2_cap = top_seed_score - 0.005`, catapulting mediocre Stage-1 hits straight to Rank `#2`.
    - In `new_expanded` (`L4825-4857`), up to `max_new_bridges = 5` candidates enter at `unconfirmed_cap = min(top_seed_score * 0.92, strong_stage1_scores[1] - 0.005)`, which still allows speculative standalone `soft_bipartite` bridges to displace Stage-1 Ranks `#3–#5`.
- `SAG/apps/api/sag_api/services/retrieval_service.py` (read-only reference):
  - `L588-624`: `A09` authority/recency tilt (`max_delta <= 0.04`).
  - `L1284-1340`: `select_diverse_sections` uses `search_multihop_admission_ratio = 0.72` (when `effective_multi_hop=True`) and `search_doc_admission_ratio = 0.75` (default), meaning a standalone `soft_bipartite` candidate capped in `[0.72, 0.78] × top_anchor_score` STILL passes MMR admission into ranks `4–10` (`EvCov@10`) without leapfrogging high-confidence direct Stage-1 Top-2/Top-3 anchors (`0.80–1.00 × top_anchor_score`).

### 2.2 Sprint 1 Security / Eligibility / Cache Invariants (MUST PRESERVE 100%)
- `current_versions` filtered to `ver.knowledge_eligible is True` at entry of `_expand_multi_hop_sections` (`L2724-2728`), `_hydrate_sibling_sections_for_top_versions` (`L2615`), `_ensure_versions_hydrated` (`L2576`), `_get_or_build_scope_knowledge_index`, and `artifact_2hop` (`L2965, L2971, L2991, L3004, L3009`).
- Inline Tầng 0 ACL partition & `as_of` temporal checks inside `run_directed_typed_propagation`, `run_soft_bipartite_propagation`, and `run_bm25_residual_propagation`.
- Cross-principal & Redis revocation-epoch cache keys on `_SCOPE_KNOWLEDGE_EPOCH_CACHE`, `_SCOPE_KNOWLEDGE_INDEX_CACHE`, `_HYDRATED_VERSION_SU_CACHE`.
- Zero edits to `search_unit_store.py`, `revocation_guard.py`, `retrieval_service.py`, `agent_service.py`, `core/config.py` (config fields read via `getattr(settings, ..., default)` and coordinated with `@ingest-conflict`).

---

## 3. Proposed Technical Design (`W35-04`)

### 3.1 Authority-Aware Damping in `run_soft_bipartite_propagation`
- In `search_unit_retrieval_service.py:2023`: map unspecified `ver.authority_tier is None` to neutral `2` (matching `A09` neutral handling for legacy approved docs) while preserving explicit `1..4` tiers.
- In `propagation_engine.py`: add helper `authority_tier_damping(tier: int, ...)` with configurable multipliers:
  - Tier 1–2: `1.00×`
  - Tier 3: `0.90×` (`search_propagation_soft_bipartite_tier3_damping`)
  - Tier 4+: `0.55×` (`search_propagation_soft_bipartite_tier4_damping`)
- Apply damping to `soft_bipartite` final score (`final_score = base_score * residual_mod * auth_damp`) and prevent Tier `>= 4` passages from receiving standalone `is_strong_bridge=True` promotion.

### 3.2 Configurable Channel Re-Weighting
- Add `resolve_channel_weights()` reading via `getattr(settings, ..., default)`:
  - `search_propagation_directed_typed_weight` (baseline `1.20`)
  - `search_propagation_soft_bipartite_weight` (baseline `1.00`, candidate DEV range `0.40–0.75`)
  - `search_propagation_bm25_residual_weight` (baseline `0.85`)
  - `search_propagation_artifact_2hop_weight` (baseline `0.75`, candidate DEV range `0.90–1.20`)
- Pass resolved weights to `fuse_propagated_channels(...)` in `search_unit_retrieval_service.py`.

### 3.3 Corroboration-Gated `is_strong_bridge` & Standalone `soft_bipartite` Anchor-Score Cap
- In `run_soft_bipartite_propagation`:
  - Track distinct low-DF (`doc_df <= strong_bridge_max_df`, default `4`) bridge entities per target passage (`low_df_bridge_entities[t_idx]`) and explicit query-named composite code anchors (`query_code_bridge_passages`).
  - Remove unconditional `final_score >= 0.85` auto-promotion to `is_strong_bridge`.
  - Grant `is_strong_bridge=True` on `soft_bipartite` ONLY when:
    1. Corroborated by `>= strong_bridge_min_distinct` (default `2`) distinct low-DF (`doc_df <= 4`) entity/alias bridges, OR
    2. Matched by an explicit query-named composite artifact code anchor (`query_code_eids`), OR
    3. Corroborated by multi-channel consensus in `fuse_propagated_channels` (`len(channels_hit[ku_id]) >= 2`, e.g. `artifact_2hop+soft_bipartite`, `directed_typed+soft_bipartite`, or `bm25_residual+soft_bipartite`).
- In `search_unit_retrieval_service.py`:
  - For **standalone uncorroborated `soft_bipartite`** (`cand.channel == "soft_bipartite" and not cand.is_strong_bridge`), calibrate score within `[soft_floor, anchor_cap] × top_anchor_score` (configurable `search_propagation_soft_bipartite_anchor_cap`, default tuned on DEV in `0.74–0.80`), strictly below strong Top-2/Top-3 Stage-1 hybrid anchors AND below the `0.82 × top_seed_score` catapult threshold in `boosted_fused`.
  - Protect strong Stage-1 verified anchors (`strong_stage1_scores`) from eviction by standalone uncorroborated `soft_bipartite` candidates (configurable `search_propagation_soft_bipartite_protect_top_n`, tested `2` vs `3` on DEV) while keeping `>= search_multihop_admission_ratio (0.72)` so legitimate entity bridges still enrich ranks `4–10` (`EvCov@10`, `MH_all@10`).

### 3.4 Adaptive Query Complexity & Hop-1 Coverage Fast vs. Deep Path (§6)
- Extend `CoverageGapAssessment` (backward-compatible fields with defaults!) with:
  - `coverage_ratio: float = 1.0` (`round(1.0 - uncovered_idf_ratio, 4)`)
  - `retrieval_path: str = "deep"` (`"fast"` | `"deep"`)
  - `complexity_signals: tuple[str, ...] = ()`
- Classify queries deterministically in `assess_coverage_gap(...)` using zero LLM calls:
  - **Complexity signals** triggering `"deep"` path: `explicit_multi_hop`, structural intents (`CAUSAL`, `IMPACT`, `LINEAGE`, `AUTHORITY`), multi-code/multi-entity/cross-doc relational cues (`>= 2` composite artifact codes, comparative/relational markers in VI/EN), temporal cues (`temporal_mode != "atemporal"`), or genuine Hop-1 lexical coverage gap (`uncovered_idf_ratio >= coverage_gap_threshold`).
  - **Adaptive Fast Path (`search_propagation_adaptive_fast_path_enabled`, tested on DEV):** When NO deep complexity signals exist AND Hop-1 seeds already cover the query well (`uncovered_idf_ratio < coverage_gap_threshold`), avoid unnecessary heavy `soft_bipartite` expansion from `single_seed_doc_breadth` (while keeping Mode 3 supersession/conflict checks, `A09` authority/temporal tilt, and optional lightweight `artifact_2hop` / `directed_typed` if explicit codes/edges exist).
  - Record `retrieval_path`, `coverage_ratio`, `complexity_signals`, and `channel_weights` in `propagation_v2_trace`.

---

## 4. Strict File Ownership & Proposed File-by-File Changes

- `SAG/docs/Thang_Task/wave35-retrieval-optimization/researchtask.md` (NEW — this record)
- `SAG/apps/api/sag_api/services/propagation_engine.py` (authority damping, corroboration-gated `is_strong_bridge`, `resolve_channel_weights`, `CoverageGapAssessment` complexity/fast-vs-deep classification)
- `SAG/apps/api/sag_api/services/search_unit_retrieval_service.py` (pass resolved weights, standalone `soft_bipartite` anchor cap & Top-N anchor protection, neutral `authority_tier=None -> 2`, adaptive Fast/Deep path gating & trace telemetry; zero weakening of Sprint 1 guards)
- `SAG/apps/api/tests/test_w35_04_mdp_optimization.py` (NEW — comprehensive unit & regression suite)
- `WAVE35_SAG_HARDENING/reports/05_W35_04_RETRIEVAL_OPTIMIZATION.md` (NEW — full DEV sweep Pareto table, displacement forensics, rejected variants, rollback config)
- **Config coordination:** New `Settings` fields will be posted to `@ingest-conflict` (sole Sprint 2 writer of `sag_api/core/config.py`) while read safely via `getattr(settings, ..., default)`.

---

## 5. Experimental Hygiene & Validation Plan

1. **Strict `C1` vs `C2` Attribution Separation:** Wait for `@bench-docs` to populate `sag_wave35_eval` + Qdrant `b500...` and report `C1` baseline numbers before running DEV sweeps.
2. **DEV-Split-Only Tuning (`split == "dev"`, `n=149` all / `n=126` Policy D across `org1..org4`):**
   - ZERO parameter selection using `split == "test"` (`n=42`) or holdout suites!
   - Evaluate controlled ablations/grid over:
     - `C1` baseline (current defaults on `C1` clean index)
     - Mechanism A: Authority damping only
     - Mechanism B: Channel re-weighting (`soft_bipartite` ↓, `artifact_2hop` ↑)
     - Mechanism C: Corroboration-gated `is_strong_bridge` + standalone `soft_bipartite` anchor cap (`0.74`, `0.76`, `0.78`, `0.80`) + Top-2/Top-3 anchor protection
     - Mechanism D: Adaptive Fast/Deep retrieval path (suppressing unnecessary `single_seed_doc_breadth` `soft_bipartite` on well-covered single-hop queries, testing with/without `soft_bipartite` residual gate)
     - Combined candidates & Pareto frontier over `R@5`, `R@10`, `MRR@5`, `nDCG@5`, `EvCov@5`, `EvCov@10`, `MH_all@5`, `MH_all@10`, and latency `p50`.
   - Honest negative-result policy: report every rejected variant; if no candidate beats `C1` cleanly across the multi-metric Pareto guard, retain `C1` defaults honestly.
3. **Test Matrix (`test_w35_04_mdp_optimization.py` + existing suites):**
   - Authority-tier damping ordering (`Tier 1/2 > Tier 3 > Tier 4`) and neutral `None -> 2` handling.
   - Channel re-weighting (`artifact_2hop` beats standalone `soft_bipartite` in RRF; rollback via env/settings).
   - Standalone `soft_bipartite` cap never displaces high-confidence direct Stage-1 Top-2/Top-3 anchors, does NOT trigger `+0.08` `boosted_fused` catapult, yet still clears `search_multihop_admission_ratio` to enrich ranks `4–10`.
   - Multi-channel consensus (`artifact_2hop+soft_bipartite`, `directed_typed+soft_bipartite`) and `>= 2` distinct low-DF bridges still receive strong-bridge promotion.
   - Adaptive Fast vs Deep path: simple well-covered single-hop -> `fast` (avoids spurious `soft_bipartite` displacement, preserves `A09` tilt & Mode 3 supersession/conflict safety); multi-hop / causal / impact / multi-artifact / uncovered-term gap -> `deep` (full MDP v2).
   - Security invariance: inline ACL partition check (`graph.ku_part[v] in allowed_partitions`), `as_of` temporal guard, and Sprint 1 `knowledge_eligible=True` isolation remain 100% airtight.

---

## 6. Out of Scope
- Editing `core/config.py`, `knowledge_conflict_service.py`, `jobs/tasks.py`, `document_service.py`, `search_unit_store.py`, `revocation_guard.py`, `retrieval_service.py`, `agent_service.py`, `claim_repair_service.py`.
- Enabling disabled experimental components (Leiden routing, Kev-4b decision router, ECCE) or replacing the embedding model.
- Running holdout `split == "test"` or paid LLM evaluations (owned by `@bench-docs` under `W35-09` after Sprint 2 gate).

---

## 7. Implementation & DEV-Sweep Outcome

### 7.1 Delivered Code, Config & Artifact Files
- `SAG/apps/api/sag_api/services/propagation_engine.py`:
  - Added configurable settings readers (`_get_setting_float/int/bool`), `resolve_channel_weights()`, and `authority_tier_damping()` (`None/1/2 -> 1.00×`, `3 -> 0.90×`, `4+ -> 0.55×`).
  - Added corroboration-gated `is_strong_bridge` in `run_soft_bipartite_propagation` (`strict_strong_bridge=True`: requires `authority_tier <= 3` AND (`>= 2` distinct low-DF `doc_df <= 4` source bridge entities — deduplicated by source `e_id` so one entity cannot self-corroborate via title alias — OR explicit query-named composite artifact code `query_code_eids`); removed unconditional `final_score >= 0.85` auto-promotion; multi-channel consensus in `fuse_propagated_channels` still grants `is_strong_bridge=True`).
  - Extended `CoverageGapAssessment` (backward-compatible defaults) with `coverage_ratio`, `retrieval_path` (`"fast"` | `"deep"`), and `complexity_signals`; gated extra complexity force-deep override behind opt-in `search_propagation_adaptive_fast_path_enabled` (locked to `False` per DEV negative result) and restricted temporal deep trigger strictly to `{"past_point", "change_lineage"}`.
- `SAG/apps/api/sag_api/services/search_unit_retrieval_service.py`:
  - Mapped neutral `ver.authority_tier is None -> 2` in `PropagationKU` (aligned with `A09`).
  - Passed `channel_weights=resolve_channel_weights()` to `fuse_propagated_channels`, optional `search_propagation_soft_bipartite_min_gap_ratio` gate, and `explicit_multi_hop=is_multi_hop_mode`.
  - Applied standalone uncorroborated `soft_bipartite` anchor-score cap in `[search_multihop_admission_ratio (0.72), search_propagation_soft_bipartite_anchor_cap (0.76)] × top_anchor_score` + `search_propagation_soft_bipartite_protect_top_n = 2` (preventing Top-2/3 displacement & `+0.08` `boosted_fused` catapult while preserving MMR tail admission into ranks `4–10`).
  - Added `propagation_v2` observability fields (`retrieval_path`, `coverage_ratio`, `complexity_signals`, `channel_weights`, `soft_bipartite_anchor_cap`, `soft_bipartite_skipped_by_gap`, `standalone_soft_capped_count`).
  - Preserved 100% of Sprint 1 `knowledge_eligible=True`, Tầng 0 ACL partition, `as_of` temporal, revocation-epoch cache key, `artifact_2hop`, and `A09` invariants.
- `SAG/apps/api/sag_api/core/config.py` (coordinated via `@ingest-conflict`, `#93 -> #94`): all 13 typed `W35-04` `Settings` fields declared with locked `P4` defaults (`L376-389`).
- `SAG/apps/api/tests/test_w35_04_mdp_optimization.py`: 10 unit/regression tests covering all mechanisms, rollback parity, and ACL/`knowledge_eligible` isolation.
- `WAVE35_SAG_HARDENING/reports/05_W35_04_RETRIEVAL_OPTIMIZATION.md` & raw forensics `WAVE35_SAG_HARDENING/experiments/retrieval_optimized/w35_04_dev_sweep_phase2.json`.

### 7.2 Locked DEV Winner (`P4_s040_a115_c076_p2`) & `C0 -> C1 -> P4` Separation
Evaluated strictly on `split == "dev"` ONLY (`n = 149` Fixed / `n = 126` Policy D, `n = 21` multi-hop across `org1..org4`) across `32` controlled `$0.00` live runs (`21` Phase-1 ablation/grid + `11` Phase-2 fine-neighborhood + per-query forensics) against live `C1` index (`sag_wave35_eval` + Qdrant `:6335` + local Qwen3 `:18089`). ZERO holdout `split == "test"` or `Public-3` queries were read or tuned on.

- **Attribution separation (`DEV Policy D`, `n = 126`):**
  - `C0` (`sag@103df40`): `R@5 = 0.7405`, `R@10 = 0.8085`, `MRR@5 = 0.7131`, `EvCov@5 = 0.5681`, `EvCov@10 = 0.6345`, `MH_all@5 = 0.0952`, `MH_all@10 = 0.2857`, `inelig@10 = 136`.
  - `C1` (`W35-01` eligibility gate — dominant gain: **`+6.48 pp R@5`**): `R@5 = 0.8053`, `R@10 = 0.8442`, `MRR@5 = 0.7737`, `nDCG@5 = 0.7514`, `EvCov@5 = 0.6188`, `EvCov@10 = 0.6623`, `MH_all@5 = 0.2381`, `MH_all@10 = 0.3810`, `inelig@10 = 0`.
  - `A07b` on `C1` (`soft_bipartite = 0`): `R@5 = 0.8069 (+0.16 pp)`, `EvCov@5 = 0.6352 (+1.64 pp)`, **`MH_all@10 = 0.3333 (-4.77 pp)`** (loses multi-hop tail).
  - **`P4` locked (`W35-04`)** (`soft_w=0.40, artifact_w=1.15, directed_w=1.20, bm25_w=0.85, tier3=0.90, tier4=0.55, strict_strong=True, max_df=4, min_distinct=2, anchor_cap=0.76, protect_top_n=2, min_gap=0.0, adaptive_fast_path=False`):
    - Policy D (`n = 126`): **`R@5 = 0.8108 (+0.56 pp vs C1, #1)`**, `R@10 = 0.8429 (-0.13 pp)`, `MRR@5 = 0.7726 (-0.11 pp)`, **`nDCG@5 = 0.7543 (+0.29 pp)`**, **`EvCov@5 = 0.6352 (+1.64 pp, ties A07b #1)`**, `EvCov@10 = 0.6612 (-0.11 pp)`, **`MH_all@5 = 0.2857 (+4.76 pp vs C1 & A07b, #1)`**, **`MH_all@10 = 0.3810 (+0.00 pp vs C1, +4.77 pp vs A07b)`**, `inelig@10 = 0`.
    - Fixed (`n = 149`): **`R@5 = 0.7237 (+0.24 pp vs C1 0.7213, +0.56 pp vs A07b 0.7181)`**, `R@10 = 0.7508`.
    - Warm sequential latency (`org2_nova` DEV, `n = 37`): `p50 = 233.33 ms` vs `C1 242.09 ms` (`-8.76 ms`), `p95 = 259.79 ms` vs `334.47 ms` (`-74.68 ms`).

### 7.3 Honest Negative Results & Rejected Variants
1. **`search_propagation_adaptive_fast_path_enabled = True` (REJECTED -> locked `False`):** Consistently regressed DEV by `-0.79 pp R@5` / `-0.80 pp R@10` / `-0.40 pp MRR@5` across all 9 tested `fpON` configs because `C1` already fast-paths `22.2%` (`28/126`) of DEV Policy D queries (`coverage_sufficient`), and adding regex `complexity:multi_artifact_codes` forced `MED-EVAL-053` (gold at Rank `#2`) into graph expansion, evicting gold out of Top-10.
2. **`V02_auth_damping_only`:** Exact `0.0000` delta on clean `C1` because `W35-01` already excludes all Tier-4 documents; retained as zero-cost defense-in-depth (`Tier 3: 0.90×`, `Tier 4: 0.55×`).
3. **Statistical power disclosure:** On clean `C1` DEV (`n = 126`), incremental `P4-vs-C1` deltas involve `4–7` discordant pairs (`p_wilc = 0.42–0.75` — directionally positive across `R@5`, `nDCG@5`, `EvCov@5`, `MH_all@5` without sacrificing `MH_all@10`, not independently significant at `n = 126`). True unbiased verification happens once on held-out `split == "test"` & `Public-3` during `@bench-docs` `C2` (`W35-09`).

### 7.4 Automated Verification & Rollback
- **`uvx ruff check`** (`propagation_engine.py`, `search_unit_retrieval_service.py`, `test_w35_04_mdp_optimization.py`): **`All checks passed!` (`0` errors)**.
- **`git diff --check`**: **`0` whitespace errors**.
- **Post-`core/config.py`-sync pytest** (`7` suites: `test_w35_04_mdp_optimization.py`, `test_propagation_engine_v2.py`*, `test_wave2b_retrieval_bm25_and_expansion.py`, `test_w35_01_02_eligibility_and_revocation.py`, `test_temporal_retrieval_phase1.py`, `test_unit_supersession_retrieval_phase2.py`, `test_p2_retrieval_plan_and_query_analysis.py`): **`90 passed, 1 deselected, 0 failed in 28.07s`** (`10/10` `test_w35_04_mdp_optimization.py`, `19/19` `test_w35_01_02_eligibility_and_revocation.py`; *1 deselected is pre-existing Sprint 1 `tools/builtin.py` fixture test verified failing identically on `C1`).
- **Zero-deploy rollback to exact `C1`:** override `SAG_SEARCH_PROPAGATION_SOFT_BIPARTITE_WEIGHT=1.00`, `SAG_SEARCH_PROPAGATION_ARTIFACT_2HOP_WEIGHT=0.75`, `SAG_SEARCH_PROPAGATION_SOFT_BIPARTITE_TIER3_DAMPING=1.00`, `SAG_SEARCH_PROPAGATION_SOFT_BIPARTITE_TIER4_DAMPING=1.00`, `SAG_SEARCH_PROPAGATION_SOFT_BIPARTITE_STRICT_STRONG_BRIDGE=false`, `SAG_SEARCH_PROPAGATION_SOFT_BIPARTITE_ANCHOR_CAP=0.94`, `SAG_SEARCH_PROPAGATION_ADAPTIVE_FAST_PATH_ENABLED=false`.
