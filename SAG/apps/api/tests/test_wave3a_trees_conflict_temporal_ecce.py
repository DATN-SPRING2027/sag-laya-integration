"""Wave 3A TDD tests:
- CH-09 (S06-019, V2-MISS-03, DUP-14): Incremental tree checksum unification & rebuild visibility
- CH-11 (V2-MISS-02, V2-MISS-06, S07-010, S07-011, S07-014): Conflict fail-closed governance, polarity & cosine settings
- CH-13 (S07-001, S07-002): Knowledge gap question validator (CJK/Thai/paraphrase/JSON/URL) & token cap
- S07-003..009: Temporal date parser early-year & sub-year/fiscal cues
- S08-001..005, V2-MISS-04, V2-MISS-05: Session context ECCE fast-path, questions, temporal modes, ledger, submodular, embedder & extractor
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_api.core.config import Settings, settings
from sag_api.db.base import Base
from sag_api.db.models import (
    CanonicalBlock,
    Document,
    DocumentVersion,
    KnowledgeConflictResolution,
    KnowledgeEvidence,
    KnowledgeGap,
    KnowledgeQualityAssessment,
    ProjectSearchState,
    SearchUnit,
    Source,
    SourceProjectMapping,
    TreeManifest,
)
from sag_api.db.models.conflict_resolution import compute_conflict_pair_key
from sag_api.enums import (
    ConflictResolutionMode,
    ConflictResolutionStatus,
    ConflictSubtype,
    DocumentStatus,
    SourceStatus,
)
from sag_api.generation.llm import LLMClient
from sag_api.services import (
    dedup_and_temporal_service,
    incremental_tree_service,
    knowledge_conflict_service,
    knowledge_gap_question_service,
    temporal_date_parser,
    tree_publish_service,
    universe_tree_service,
)
from sag_api.services.routing_tree_service import (
    KnowledgeUnitInput,
    TreeBuildConfig,
    build_routing_snapshot,
)
from sag_api.services.session_context import (
    IncrementalSessionIndex,
    build_ecce_context_pack,
)
from sag_api.services.session_context import extractor as sc_extractor
from sag_api.services.session_context import runtime as sc_runtime
from sag_api.services.session_context import substrate as sc_substrate
from sag_api.services.tree_publish_service import SearchUnitAssignment, prepare_tree_candidate

T_JAN = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
T_JUN = datetime(2025, 6, 1, 0, 0, 0, tzinfo=UTC)
T_NOW = datetime(2025, 10, 1, 0, 0, 0, tzinfo=UTC)
VALID_TO_FOREVER = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def _make_sqlite_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_fk(dbapi_conn, _record) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


# ---------------------------------------------------------------------------
# 1. CH-09: Incremental Tree Checksum Unification & Visibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ch09_compute_manifest_checksum_unifies_lineage_events_with_publish_and_incremental():
    assert hasattr(tree_publish_service, "compute_manifest_checksum"), (
        "tree_publish_service must export canonical compute_manifest_checksum"
    )
    cfg = TreeBuildConfig(
        min_cluster_size=1,
        min_partition_units=1,
        max_giant_ratio=1.0,
        min_cohesion=0.0,
        max_edge_cut=1.0,
        min_routing_recall_at_k=0.0,
    )
    base_units = [
        KnowledgeUnitInput(
            unit_id=f"ku-{i}",
            tenant_id="t1",
            project_id="p1",
            security_partition_id="part-a",
            dense=(1.0, 0.0, float(i) * 0.01),
            sparse=(("policy", 1.0),),
            entities=("policy",),
        )
        for i in range(4)
    ]
    base_snapshot = build_routing_snapshot(base_units, [], config=cfg)

    refreshed = incremental_tree_service._refresh_incremental_snapshot(
        base_snapshot,
        base_snapshot.roots,
        tuple(base_units),
        [],
        delta_unit_ids=set(),
        config=cfg,
        lineage_events=[{"type": "SPLIT_FROM", "from": "n0", "to": "n1"}],
    )
    manifest = refreshed.manifest
    assert manifest.get("lineage_events") == [{"type": "SPLIT_FROM", "from": "n0", "to": "n1"}]

    # Canonical checksum must match regardless of lineage_events metadata
    assert tree_publish_service.compute_manifest_checksum(manifest) == manifest["checksum"]
    ok, reason = await incremental_tree_service.verify_inactive_slot_manifest(refreshed, "SLOT_B")
    assert ok is True, f"verify_inactive_slot_manifest failed: {reason}"

    assignments = [
        SearchUnitAssignment(
            knowledge_unit_ids=(u.unit_id,),
            search_unit_id=f"su-{idx}",
            source_id="src-1",
            document_version_id="ver-1",
            partition_id="part-a",
        )
        for idx, u in enumerate(base_units)
    ]
    # prepare_tree_candidate must NOT raise PublishVerificationError when lineage_events is present
    prepared = prepare_tree_candidate(refreshed, assignments)
    assert prepared.checksum == tree_publish_service.compute_manifest_checksum(prepared.manifest)


@pytest.mark.asyncio
async def test_ch09_universe_tree_incremental_settings_and_warning_visibility(monkeypatch, caplog):
    # Settings must expose configurable delta ratio & min delta
    fresh = Settings(_env_file=None)
    assert fresh.universe_tree_incremental_max_delta_ratio == pytest.approx(0.15)
    assert fresh.universe_tree_incremental_min_delta == 24

    engine, factory = await _make_sqlite_factory()
    try:
        async with factory() as session:
            session.add(
                TreeManifest(
                    tree_version="tree-v1",
                    project_id="p1",
                    config_version="v1",
                    node_count=1,
                    leaf_count=1,
                    max_leaf_size=2,
                    giant_ratio=0.5,
                    routing_recall_at_k=1.0,
                    escape_win_rate=0.0,
                    acl_blackhole_rate=0.0,
                    status="ACTIVE",
                    checksum="chk-1",
                    manifest_json={"unit_ids": ["u1", "u2"]},
                )
            )
            session.add(
                ProjectSearchState(
                    project_id="p1",
                    active_tree_version="tree-v1",
                    active_routing_slot="SLOT_A",
                    active_search_epoch=1,
                )
            )
            await session.commit()

            # 1) Lower min_delta=1 and max_delta_ratio=0.0 -> 2 new units must exceed max_delta=1 and skip cleanly
            monkeypatch.setattr(settings, "universe_tree_incremental_min_delta", 1)
            monkeypatch.setattr(settings, "universe_tree_incremental_max_delta_ratio", 0.0)
            called = False

            def _should_not_run(*_a, **_kw):
                nonlocal called
                called = True
                raise AssertionError("Should have respected configured min_delta=1")

            monkeypatch.setattr(
                incremental_tree_service, "reconstruct_snapshot_from_manifest", _should_not_run
            )
            units_4 = [SimpleNamespace(id=f"u{i}") for i in range(1, 5)]
            res_skip = await universe_tree_service._try_incremental_tree_update(
                session,
                engine_manager=SimpleNamespace(),
                tenant_id="t1",
                project_id="p1",
                units=units_4,
                config=TreeBuildConfig(),
            )
            assert res_skip is None
            assert called is False

            # 2) On exception (e.g. PublishVerificationError), log MUST be WARNING with exc_info
            monkeypatch.setattr(settings, "universe_tree_incremental_min_delta", 10)

            def _raise_verify(*_a, **_kw):
                raise tree_publish_service.PublishVerificationError("checksum mismatch simulated")

            monkeypatch.setattr(
                incremental_tree_service, "reconstruct_snapshot_from_manifest", _raise_verify
            )
            with caplog.at_level(logging.WARNING, logger="sag.universe_tree"):
                res_err = await universe_tree_service._try_incremental_tree_update(
                    session,
                    engine_manager=SimpleNamespace(),
                    tenant_id="t1",
                    project_id="p1",
                    units=units_4,
                    config=TreeBuildConfig(),
                )
            assert res_err is None
            warning_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert warning_records, "Expected WARNING log on incremental tree update failure"
            assert any(r.exc_info is not None for r in warning_records)
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# 2. CH-11: Knowledge Conflict Fail-Closed Governance & Polarity/Cosine Calibration
# ---------------------------------------------------------------------------


async def _seed_conflict_pair(session, *, tag: str, new_text: str, ex_text: str):
    out = []
    for prefix, text, tier, eff in (
        ("new", new_text, 1, T_JUN),
        ("ex", ex_text, 2, T_JAN),
    ):
        uid_tag = f"{prefix}-{tag}"
        src = Source(id=f"src-{uid_tag}", name=f"Src {uid_tag}", sag_source_config_id=f"cfg-{uid_tag}", status=SourceStatus.ACTIVE)
        session.add(src)
        await session.flush()
        session.add(
            SourceProjectMapping(
                id=f"spm-{uid_tag}",
                source_id=src.id,
                organization_id="t-w3a",
                project_id="p-w3a",
                state="CONFIRMED",
                mapping_version=1,
                confirmed_at=T_JAN,
                confirmed_by="admin",
                approval_ref=f"appr-{uid_tag}",
            )
        )
        doc = Document(
            id=f"doc-{uid_tag}",
            tenant_id="t-w3a",
            project_id="p-w3a",
            source_id=src.id,
            logical_source_id=f"logical-{uid_tag}",
            filename=f"{uid_tag}.md",
            storage_path=f"/tmp/{uid_tag}.md",
            status=DocumentStatus.READY,
            is_active=True,
        )
        session.add(doc)
        await session.flush()
        ver = DocumentVersion(
            id=f"ver-{uid_tag}",
            document_id=doc.id,
            version_no=1,
            file_hash=_sha256(f"file-{uid_tag}"),
            authority_tier=tier,
            effective_from=eff,
            observed_at=T_JAN,
            valid_from=T_JAN,
            valid_to=VALID_TO_FOREVER,
            status="READY",
            search_status="SEARCH_READY",
            search_ready_at=T_JAN,
            metadata_json={"security_partition_id": "part-a"},
        )
        session.add(ver)
        await session.flush()
        blk = CanonicalBlock(
            id=f"blk-{uid_tag}",
            document_version_id=ver.id,
            ordinal=1,
            block_type="paragraph",
            page_from=1,
            page_to=1,
            section_path="Policy",
            normalized_text=text,
            content_hash=_sha256(text),
        )
        session.add(blk)
        await session.flush()
        su = SearchUnit(
            id=f"su-{uid_tag}",
            document_version_id=ver.id,
            block_from_id=blk.id,
            block_to_id=blk.id,
            security_partition_id="part-a",
            content_hash=_sha256(text),
            token_count=max(1, len(text.split())),
            page_from=1,
            page_to=1,
            section_path="Policy",
            text_snapshot=text,
        )
        session.add(su)
        await session.flush()
        out.append((doc, ver, su))
    (n_doc, n_ver, n_su), (e_doc, e_ver, e_su) = out
    pk = compute_conflict_pair_key(n_ver.id, n_su.id, e_ver.id, e_su.id)
    return knowledge_conflict_service.ConflictCandidate(
        pair_id=f"pair-{tag}",
        pair_key=pk,
        cosine_similarity=0.76,
        new_document_id=n_doc.id,
        new_document_name=n_doc.filename,
        new_version_id=n_ver.id,
        new_version=n_ver,
        new_unit_id=n_su.id,
        new_content_hash=n_su.content_hash,
        new_section_path="Policy",
        new_text=new_text,
        new_security_partition_id="part-a",
        existing_document_id=e_doc.id,
        existing_document_name=e_doc.filename,
        existing_version_id=e_ver.id,
        existing_version=e_ver,
        existing_unit_id=e_su.id,
        existing_content_hash=e_su.content_hash,
        existing_section_path="Policy",
        existing_text=ex_text,
        existing_security_partition_id="part-a",
    )


@pytest.mark.asyncio
async def test_ch11_degraded_fallback_supports_is_persisted_pending_review_never_dropped():
    engine, factory = await _make_sqlite_factory()
    try:
        async with factory() as session:
            cand_sup = await _seed_conflict_pair(
                session,
                tag="deg-sup",
                new_text="All contractors must sign the updated NDA form before onboarding.",
                ex_text="Contractors are exempt from signing NDA documentation during trial.",
            )
            cand_persp = await _seed_conflict_pair(
                session,
                tag="deg-persp",
                new_text="Engineering roadmap prioritizes self-hosted deployment models.",
                ex_text="Product strategy focuses exclusively on managed cloud SaaS.",
            )
            await session.commit()

            decisions = [
                knowledge_conflict_service.ClassifiedConflictDecision(
                    candidate=cand_sup,
                    conflict_subtype=ConflictSubtype.SUPPORTS_OR_EQUIVALENT,
                    confidence=0.0,
                    winner="NONE",
                    scope_difference_summary=None,
                    reason="Degraded deterministic fallback (classifier_timeout): no structural signal",
                    degraded_fallback=True,
                ),
                knowledge_conflict_service.ClassifiedConflictDecision(
                    candidate=cand_persp,
                    conflict_subtype=ConflictSubtype.DIFFERENT_PERSPECTIVE,
                    confidence=0.0,
                    winner="NONE",
                    scope_difference_summary=None,
                    reason="Degraded deterministic fallback (classifier_timeout)",
                    degraded_fallback=True,
                ),
            ]
            summary = await knowledge_conflict_service.persist_conflict_decisions(
                session,
                tenant_id="t-w3a",
                project_id="p-w3a",
                security_partition_id="part-a",
                decisions=decisions,
                now_utc=T_NOW,
            )
            await session.commit()

            assert summary.pending_review == 2
            assert summary.ignored_non_conflicts == 0
            assert summary.auto_superseded == 0

            rows = (
                await session.scalars(
                    select(KnowledgeConflictResolution).where(
                        KnowledgeConflictResolution.project_id == "p-w3a"
                    )
                )
            ).all()
            assert len(rows) == 2
            for row in rows:
                assert row.degraded_fallback is True
                assert row.status == ConflictResolutionStatus.PENDING_REVIEW.value
                assert row.resolution_mode == ConflictResolutionMode.UNRESOLVED.value
                assert row.effective_valid_to is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ch11_scoped_exception_min_cosine_defaults_to_conflict_vector_min_cosine(monkeypatch):
    engine, factory = await _make_sqlite_factory()
    try:
        async with factory() as session:
            cand = await _seed_conflict_pair(
                session,
                tag="scoped-76",
                new_text="VN office employees get 15 annual leave days per year.",
                ex_text="US office employees get 20 annual leave days per year.",
            )
            # cosine_similarity is 0.76 -> >= 0.72 (conflict_vector_min_cosine), < old hardcoded 0.80
            await session.commit()

            decision = knowledge_conflict_service.ClassifiedConflictDecision(
                candidate=cand,
                conflict_subtype=ConflictSubtype.SCOPED_EXCEPTION,
                confidence=0.92,
                winner="NONE",
                scope_difference_summary="VN vs US office",
                reason="Distinct geographic scope",
                degraded_fallback=False,
            )
            summary = await knowledge_conflict_service.persist_conflict_decisions(
                session,
                tenant_id="t-w3a",
                project_id="p-w3a",
                security_partition_id="part-a",
                decisions=[decision],
                now_utc=T_NOW,
            )
            await session.commit()
            assert summary.dismissed_scoped == 1
            assert summary.ignored_non_conflicts == 0

            # Raising settings.conflict_scoped_exception_min_cosine to 0.85 ignores cos=0.76
            cand2 = await _seed_conflict_pair(
                session,
                tag="scoped-override",
                new_text="APAC office employees get 15 annual leave days per year.",
                ex_text="EU office employees get 25 annual leave days per year.",
            )
            await session.commit()
            monkeypatch.setattr(settings, "conflict_scoped_exception_min_cosine", 0.85)
            decision2 = knowledge_conflict_service.ClassifiedConflictDecision(
                candidate=cand2,
                conflict_subtype=ConflictSubtype.SCOPED_EXCEPTION,
                confidence=0.92,
                winner="NONE",
                scope_difference_summary="APAC vs EU office",
                reason="Distinct geographic scope",
                degraded_fallback=False,
            )
            summary2 = await knowledge_conflict_service.persist_conflict_decisions(
                session,
                tenant_id="t-w3a",
                project_id="p-w3a",
                security_partition_id="part-a",
                decisions=[decision2],
                now_utc=T_NOW,
            )
            assert summary2.dismissed_scoped == 0
            assert summary2.ignored_non_conflicts == 1
    finally:
        await engine.dispose()


def test_ch11_detect_semantic_signals_vn_permission_pairs_and_long_paraphrase_hunks():
    # S07-010: "được phép" vs "bị cấm" & "được quyền" vs "bị từ chối"
    contra1, _, _ = dedup_and_temporal_service.detect_semantic_signals(
        "Nhân viên được phép làm việc từ xa mỗi tuần.",
        "Nhân viên bị cấm làm việc từ xa mỗi tuần.",
    )
    assert contra1 is True

    contra2, _, _ = dedup_and_temporal_service.detect_semantic_signals(
        "Nhân viên được quyền truy cập dữ liệu khách hàng.",
        "Nhân viên bị từ chối truy cập dữ liệu khách hàng.",
    )
    assert contra2 is True

    # Double negation equivalence must still NOT falsely contradict
    contra_dbl, _, _ = dedup_and_temporal_service.detect_semantic_signals(
        "Nhân viên không được phép làm việc từ xa mỗi tuần.",
        "Nhân viên bị cấm làm việc từ xa mỗi tuần.",
    )
    assert contra_dbl is False

    # S07-011: Paraphrased contradiction with >= 4 tokens in the diff hunk
    contra_long, _, _ = dedup_and_temporal_service.detect_semantic_signals(
        "All engineering contractors are strictly allowed to access staging logs.",
        "All engineering contractors are explicitly prohibited from accessing staging logs.",
    )
    assert contra_long is True

    contra_long_vn, _, _ = dedup_and_temporal_service.detect_semantic_signals(
        "Nhân viên toàn thời gian hoàn toàn được phép chia sẻ tài liệu ra bên ngoài.",
        "Nhân viên toàn thời gian nghiêm ngặt bị cấm chia sẻ tài liệu ra bên ngoài.",
    )
    assert contra_long_vn is True


@pytest.mark.asyncio
async def test_ch11_dedup_tier4_semantic_min_cosine_configurable(monkeypatch):
    fresh = Settings(_env_file=None)
    assert fresh.dedup_semantic_min_cosine == pytest.approx(0.90)

    curr = SimpleNamespace(
        id="b-curr",
        document_version_id="v2",
        document_id="doc-2",
        block_type="paragraph",
        normalized_text="Alpha beta gamma delta epsilon zeta eta theta.",
        content_hash="h-curr",
        dedup_signature_json=None,
    )
    prior = SimpleNamespace(
        id="b-prior",
        document_version_id="v1",
        document_id="doc-1",
        block_type="paragraph",
        normalized_text="Completely different wording talking about another aspect.",
        content_hash="h-prior",
        dedup_signature_json=None,
    )
    # Cosine similarity = 0.85 (between 0.80 and 0.90)
    vec_curr = [1.0, 0.0, 0.0, 0.0]
    vec_prior = [0.85, 0.52678268764, 0.0, 0.0]
    embeddings = {"b-curr": vec_curr, "b-prior": vec_prior}

    sigs = {
        "b-curr": dedup_and_temporal_service.compute_minhash_signature(
            dedup_and_temporal_service.tokenize_for_minhash(curr.normalized_text)
        ),
        "b-prior": dedup_and_temporal_service.compute_minhash_signature(
            dedup_and_temporal_service.tokenize_for_minhash(prior.normalized_text)
        ),
    }

    # With default 0.90, 0.85 does NOT trigger semantic match
    monkeypatch.setattr(settings, "dedup_semantic_min_cosine", 0.90)
    _, cands_strict = dedup_and_temporal_service._dedup_candidates(
        [curr], [prior], sigs, embeddings, "v2"
    )
    assert cands_strict == []

    # With configured 0.82, 0.85 DOES trigger Tier 4 semantic match
    monkeypatch.setattr(settings, "dedup_semantic_min_cosine", 0.82)
    _, cands_relaxed = dedup_and_temporal_service._dedup_candidates(
        [curr], [prior], sigs, embeddings, "v2"
    )
    assert len(cands_relaxed) == 1
    assert cands_relaxed[0]["similarity_score"] == pytest.approx(0.85, abs=0.01)


# ---------------------------------------------------------------------------
# 3. CH-13: Knowledge Gap Question Validator & Token Cap
# ---------------------------------------------------------------------------


def test_ch13_validate_evidence_anchor_cjk_thai_paraphrase_and_json_and_urls():
    # CJK continuous script (previously crashed because regex emitted 1 whole-sentence token)
    knowledge_gap_question_service._validate_evidence_anchor(
        "令牌过期时间是多少？",
        [{"evidence_id": "ev-cjk", "quote": "系统配置了令牌过期策略，默认不自动续期。"}],
    )

    # Thai continuous script
    knowledge_gap_question_service._validate_evidence_anchor(
        "นโยบายการลาพักร้อนประจำปีมีกี่วัน?",
        [{"evidence_id": "ev-th", "quote": "เอกสารระบุนโยบายการลาพักร้อนสำหรับพนักงานประจำ"}],
    )

    # Paraphrased English question without 3 consecutive verbatim words
    knowledge_gap_question_service._validate_evidence_anchor(
        "What exact timeout governs authentication tokens?",
        [
            {
                "evidence_id": "ev-en",
                "quote": "The gateway enforces strict expiration for authentication session tokens.",
            }
        ],
    )

    # Structured JSON with valid evidence_ids allows bilingual VI<->EN without lexical overlap
    knowledge_gap_question_service._validate_evidence_anchor(
        "What is the maximum annual vacation allowance?",
        [{"evidence_id": "ev-bi", "quote": "Nhân viên chính thức có hạn mức nghỉ phép theo quy định nội bộ."}],
        cited_evidence_ids=["ev-bi"],
    )

    # Hallucinated evidence_id must fail closed
    with pytest.raises(ValueError):
        knowledge_gap_question_service._validate_evidence_anchor(
            "What is the maximum annual vacation allowance?",
            [{"evidence_id": "ev-bi", "quote": "Nhân viên chính thức có hạn mức nghỉ phép."}],
            cited_evidence_ids=["ev-hallucinated"],
        )

    # Completely ungrounded plain-text question must still fail closed
    with pytest.raises(ValueError):
        knowledge_gap_question_service._validate_evidence_anchor(
            "What is the weather in Tokyo tomorrow?",
            [{"evidence_id": "ev-1", "quote": "The upload size limit is 10 MiB."}],
        )

    # _validated_question: normalizes internal newlines & handles URLs containing '?'
    cleaned = knowledge_gap_question_service._validated_question(
        "What does https://docs.example.com/api?v=2&mode=strict\nspecify about token TTL?"
    )
    assert "\n" not in cleaned
    assert cleaned.endswith("?")

    # Multiple actual questions must still be rejected
    with pytest.raises(ValueError):
        knowledge_gap_question_service._validated_question("First question? Second question?")


@pytest.mark.asyncio
async def test_ch13_generate_question_accepts_structured_json_and_phrase_llm_uses_config_and_no_thinking(
    monkeypatch,
):
    fresh = Settings(_env_file=None)
    assert fresh.knowledge_gap_question_max_tokens == 320

    # Verify _phrase_with_configured_llm passes enable_thinking=False via complete_with_options & configurable max_tokens
    captured: list[dict] = []

    async def _fake_complete_with_options(self, messages, **kwargs):
        captured.append({"messages": messages, **kwargs})
        return '{"question": "What is the exact token TTL?", "evidence_ids": ["ev-1"]}'

    monkeypatch.setattr(LLMClient, "complete_with_options", _fake_complete_with_options)
    monkeypatch.setattr(settings, "knowledge_gap_question_max_tokens", 360)
    monkeypatch.setattr(settings, "llm_api_key", "sk-test")

    out = await knowledge_gap_question_service._phrase_with_configured_llm('{"gap": "ttl"}')
    assert "token TTL" in out
    assert len(captured) == 1
    assert captured[0]["max_tokens"] == 360
    assert captured[0]["enable_thinking"] is False

    # End-to-end generate_question_for_gap with structured JSON bilingual output
    engine, factory = await _make_sqlite_factory()
    try:
        async with factory() as session:
            src = Source(id="src-g", name="Doc", sag_source_config_id="cfg-g", status=SourceStatus.ACTIVE)
            session.add(src)
            await session.flush()
            session.add(
                SourceProjectMapping(
                    id="spm-g",
                    source_id=src.id,
                    organization_id="t-g",
                    project_id="p-g",
                    state="CONFIRMED",
                    mapping_version=1,
                    confirmed_at=T_JAN,
                    confirmed_by="admin",
                    approval_ref="appr-g",
                )
            )
            doc = Document(
                id="doc-g",
                tenant_id="t-g",
                project_id="p-g",
                source_id=src.id,
                logical_source_id="log-g",
                filename="policy.md",
                storage_path="/tmp/policy.md",
                status=DocumentStatus.READY,
                is_active=True,
            )
            session.add(doc)
            await session.flush()
            ver = DocumentVersion(
                id="ver-g",
                document_id=doc.id,
                version_no=1,
                file_hash=_sha256("policy"),
                observed_at=T_JAN,
                valid_from=T_JAN,
                valid_to=VALID_TO_FOREVER,
                status="READY",
                knowledge_status="DATA_READY",
                search_status="SEARCH_READY",
                search_ready_at=T_JAN,
                metadata_json={"security_partition_id": "part-a"},
            )
            session.add(ver)
            await session.flush()
            blk = CanonicalBlock(
                id="blk-g1",
                document_version_id=ver.id,
                ordinal=0,
                block_type="paragraph",
                page_from=1,
                page_to=1,
                section_path="Policy",
                source_anchor="sec-1",
                normalized_text="Nhân viên có hạn mức nghỉ phép theo quy định.",
                content_hash=_sha256("Nhân viên có hạn mức nghỉ phép theo quy định."),
            )
            session.add(blk)
            await session.flush()

            from sag_api.services import knowledge_service

            built_units = await knowledge_service.rebuild_knowledge_version(
                session,
                ver.id,
                extra_entities=(),
                dense_by_block_id={"blk-g1": [1.0, 0.0]},
            )
            ku = built_units[0]
            ev = await session.scalar(
                select(KnowledgeEvidence).where(KnowledgeEvidence.unit_id == ku.id).limit(1)
            )
            assert ev is not None
            ev_quote = ev.payload_json["quote"]
            ev_locator = ev.payload_json.get("source_anchor") or ev.payload_json.get("locator")
            assessment = KnowledgeQualityAssessment(
                id="ka-g",
                tenant_id="t-g",
                project_id="p-g",
                security_partition_id="part-a",
                tree_version="tree-g",
                as_of=T_NOW,
                metric_definition_version="v1",
                scoring_formula_version="v1",
                config_version="v1",
                config_checksum="chk-cfg",
                input_checksum="chk-in",
                assessment_checksum="chk-ka",
                config_json={},
                input_snapshot_json={},
                metrics_json={},
                reason_codes_json={},
            )
            gap = KnowledgeGap(
                id="gap-g1",
                assessment_id=assessment.id,
                node_id="node-1",
                eligible=True,
                priority=0.8,
                metrics_json={},
                reason_codes_json=["MISSING_DETAIL"],
                evidence_refs_json=[
                    {
                        "evidence_id": ev.id,
                        "unit_id": ku.id,
                        "source_id": src.id,
                        "quote": ev_quote,
                        "locator": ev_locator,
                    }
                ],
                checksum="chk-gap",
            )
            session.add(assessment)
            await session.flush()
            session.add(gap)
            await session.commit()

            async def _bilingual_json_adapter(prompt_json: str) -> str:
                payload = json.loads(prompt_json)
                ev_id = payload["evidence"][0]["evidence_id"]
                return json.dumps(
                    {
                        "question": "What is the exact number of annual leave days?",
                        "evidence_ids": [ev_id],
                    }
                )

            q = await knowledge_gap_question_service.generate_question_for_gap(
                session,
                gap.id,
                phrase=_bilingual_json_adapter,
            )
            assert q is not None
            assert q.question_text == "What is the exact number of annual leave days?"
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# 4. Temporal Date Parser Fixes (S07-003..009)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # S07-003: early-year cues MUST NOT resolve to Dec 31, 2025!
        ("Chính sách đầu 2025 là gì?", datetime(2025, 3, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Chính sách đầu năm 2025 là gì?", datetime(2025, 3, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("What was the rule in early 2025?", datetime(2025, 3, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Policy at the start of 2025", datetime(2025, 3, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        # Natural sub-year & fiscal cues
        ("Báo cáo nửa đầu 2025", datetime(2025, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Báo cáo nửa đầu năm 2025", datetime(2025, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Revenue in H1 2025", datetime(2025, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Báo cáo nửa cuối 2025", datetime(2025, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Revenue in H2 2025", datetime(2025, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Chính sách giữa 2025", datetime(2025, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Chính sách giữa năm 2025", datetime(2025, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Metrics in mid 2025", datetime(2025, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Budget for FY2025", datetime(2025, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Budget for FY 2025", datetime(2025, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        # Additional natural year cues
        ("Quy định áp dụng từ 2024", datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Policy since 2024", datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Policy effective from 2024", datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
        ("Kế hoạch giai đoạn 2024", datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
    ],
)
def test_s07_003_temporal_parser_early_year_and_natural_cues(query: str, expected: datetime):
    parsed = temporal_date_parser.extract_as_of_datetime(query)
    assert parsed == expected, f"Query {query!r} parsed as {parsed!r}, expected {expected!r}"


def test_s07_003_false_positive_guards_still_hold_for_new_cues():
    for bad in ("from 2024 users", "từ 2024 VNĐ", "early 2025 USD", "since 2024 MB"):
        assert temporal_date_parser.extract_as_of_datetime(bad) is None


# ---------------------------------------------------------------------------
# 5. Session Context ECCE / Zero-Mem (S08-001..005, V2-MISS-04, V2-MISS-05)
# ---------------------------------------------------------------------------


def _make_stub_extractor_llm(turn_specs: dict[str, dict]):
    async def _complete(messages, **_kwargs):
        payload = json.loads(messages[1]["content"])
        items = []
        for t in payload["turns"]:
            spec = turn_specs[t["turn_id"]]
            items.append(
                {
                    "turn_id": t["turn_id"],
                    "epistemic_status": spec.get("epistemic_status", "FACT"),
                    "topic_slot_key": spec.get("topic_slot_key"),
                    "is_anaphoric_or_short": spec.get("is_anaphoric_or_short", False),
                    "is_interrogative": spec.get("is_interrogative", t["content"].rstrip().endswith("?")),
                    "entities": spec.get("entities", []),
                    "superseded_entities": spec.get("superseded_entities", []),
                }
            )
        return json.dumps({"turns": items}, ensure_ascii=False)

    return SimpleNamespace(configured=True, complete=_complete)


@pytest.mark.asyncio
async def test_s08_001_short_session_verbatim_fast_path_and_configurable_recent_budget():
    sc_extractor.clear_turn_extraction_cache()
    idx = IncrementalSessionIndex("thr-s08-001")
    # 5 turns totalling ~600 tokens inside a 4000-token budget (no superseded turns)
    chunk_text = " ".join(f"architecture_requirement_{i}" for i in range(70))
    msgs = [
        {"id": f"m{i}", "role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}: {chunk_text}", "created_at": i * 60}
        for i in range(5)
    ]
    await idx.append_messages(msgs)
    total_toks = sum(t.token_count for t in idx.turns)
    assert 350 <= total_toks <= 2000

    pack = await build_ecce_context_pack(
        idx,
        query="Summarize all 5 turns.",
        budget_tokens=4000,
        route_decision={"memory_scope": "session_history", "temporal_mode": "atemporal"},
    )
    assert pack.selected_turn_ids == ["m0", "m1", "m2", "m3", "m4"]
    assert pack.audit_trace.view_weights == {"short_verbatim": 1.0}
    assert len(pack.history_messages) == 5

    # When over budget, compaction honors keep_recent_default and settings.session_context_recent_budget_ratio
    fresh = Settings(_env_file=None)
    assert fresh.session_context_recent_budget_ratio == pytest.approx(0.35)
    idx_long = IncrementalSessionIndex("thr-s08-001-long")
    long_msgs = [
        {
            "id": f"lm{i}",
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Long turn {i}: " + (" ".join(f"w{i}_{j}" for j in range(25))),
            "created_at": i * 60,
        }
        for i in range(24)
    ]
    await idx_long.append_messages(long_msgs)
    pack_long = await build_ecce_context_pack(
        idx_long,
        query="Check w0_1",
        budget_tokens=1000,
        route_decision={"memory_scope": "session_history", "temporal_mode": "atemporal"},
        keep_recent_default=5,
    )
    # Must retain more than the old hardcoded 2 recent turns when budget ratio allows
    assert len(pack_long.audit_trace.recent_turn_ids) >= 3


@pytest.mark.asyncio
async def test_s08_002_user_question_turns_are_not_penalized_80_percent():
    sc_extractor.clear_turn_extraction_cache()
    idx = IncrementalSessionIndex("thr-s08-002")
    # Turn 0 is a user question stating the exact requirement; Turn 1 is a generic assistant note
    # with weaker term overlap. Under the old 0.20x question penalty, Turn 0 gets crushed below
    # Turn 1 and loses its utility_score (~5x lower) or gets dropped under tight budget.
    msgs = [
        {
            "id": "q-req",
            "role": "user",
            "content": "Can we guarantee checkout latency p99 under 80ms before October 15?",
            "created_at": 100,
        },
        {
            "id": "filler-stmt",
            "role": "assistant",
            "content": "General note about checkout latency planning.",
            "created_at": 160,
        },
    ]
    for i in range(2, 16):
        msgs.append(
            {
                "id": f"pad-{i}",
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Routine standup log {i}: " + (" ".join(f"item_{i}_{j}" for j in range(40))),
                "created_at": 200 + i * 60,
            }
        )
    await idx.append_messages(msgs)

    pack = await build_ecce_context_pack(
        idx,
        query="What is the checkout latency p99 target and October 15 deadline?",
        budget_tokens=700,
        route_decision={"memory_scope": "session_history", "temporal_mode": "atemporal"},
        keep_recent_default=2,
    )
    assert "q-req" in pack.selected_turn_ids
    q_groups = [g for g in pack.audit_trace.selected_groups if g.primary_turn_id == "q-req"]
    assert q_groups, "User question turn must be selected as a primary evidence group"
    assert q_groups[0].utility_score >= 0.50, (
        f"User question turn utility_score was crushed ({q_groups[0].utility_score:.3f}); "
        "blanket 0.20x interrogative penalty must be removed"
    )


@pytest.mark.asyncio
async def test_s08_003_superseded_turns_preserved_in_past_point_and_atemporal_filtered_in_current():
    sc_extractor.clear_turn_extraction_cache()
    idx = IncrementalSessionIndex("thr-s08-003")
    specs = {
        "t0": {
            "epistemic_status": "PROPOSED",
            "topic_slot_key": "slot:database",
            "entities": [{"surface": "MongoDB", "canonical_key": "mongodb", "soft_aliases": []}],
        },
        "t1": {
            "epistemic_status": "CONFIRMED",
            "topic_slot_key": "slot:database",
            "entities": [{"surface": "PostgreSQL", "canonical_key": "postgresql", "soft_aliases": []}],
            "superseded_entities": ["mongodb"],
        },
    }
    msgs = [
        {"id": "t0", "role": "user", "content": "Ban đầu mình dự định dùng MongoDB cho dịch vụ thanh toán.", "created_at": 100},
        {"id": "t1", "role": "user", "content": "Chốt chuyển sang PostgreSQL thay cho MongoDB cho dịch vụ thanh toán.", "created_at": 200},
    ]
    for i in range(2, 12):
        tid = f"t{i}"
        specs[tid] = {"epistemic_status": "FACT"}
        msgs.append(
            {
                "id": tid,
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Trao đổi triển khai bước {i}: " + (" ".join(f"log_{i}_{j}" for j in range(30))),
                "created_at": 300 + i * 60,
            }
        )
    await idx.append_messages(msgs, llm=_make_stub_extractor_llm(specs))
    assert idx.turns_by_id["t0"].epistemic_status == "SUPERSEDED"

    # past_point MUST retain t0 (with epistemic status metadata) so user can ask "Ban đầu mình dự định dùng gì?"
    pack_past = await build_ecce_context_pack(
        idx,
        query="Ban đầu mình dự định dùng MongoDB hay database nào?",
        budget_tokens=900,
        route_decision={"memory_scope": "session_history", "temporal_mode": "past_point", "topic_slot_key": "slot:database"},
        keep_recent_default=2,
    )
    assert "t0" in pack_past.selected_turn_ids
    assert "status=SUPERSEDED" in json.dumps(pack_past.history_messages, ensure_ascii=False)

    # atemporal MUST ALSO retain t0
    pack_atemp = await build_ecce_context_pack(
        idx,
        query="Ban đầu mình dự định dùng MongoDB hay database nào?",
        budget_tokens=900,
        route_decision={"memory_scope": "session_history", "temporal_mode": "atemporal", "topic_slot_key": "slot:database"},
        keep_recent_default=2,
    )
    assert "t0" in pack_atemp.selected_turn_ids

    # current_effective MUST still evict/replace superseded t0 with confirmed t1
    pack_curr = await build_ecce_context_pack(
        idx,
        query="Hiện tại chốt dùng database nào cho dịch vụ thanh toán?",
        budget_tokens=900,
        route_decision={"memory_scope": "session_history", "temporal_mode": "current_effective", "topic_slot_key": "slot:database"},
        keep_recent_default=2,
    )
    assert "t1" in pack_curr.selected_turn_ids
    assert "t0" not in pack_curr.selected_turn_ids


@pytest.mark.asyncio
async def test_s08_004_additive_confirmed_decisions_stay_active():
    sc_extractor.clear_turn_extraction_cache()
    idx = IncrementalSessionIndex("thr-s08-004")
    specs = {
        "db1": {
            "epistemic_status": "CONFIRMED",
            "topic_slot_key": "slot:database",
            "entities": [
                {"surface": "Auth", "canonical_key": "auth", "soft_aliases": []},
                {"surface": "Postgres", "canonical_key": "postgres", "soft_aliases": []},
            ],
        },
        "db2": {
            "epistemic_status": "CONFIRMED",
            "topic_slot_key": "slot:database",
            "entities": [
                {"surface": "Analytics", "canonical_key": "analytics", "soft_aliases": []},
                {"surface": "ClickHouse", "canonical_key": "clickhouse", "soft_aliases": []},
            ],
        },
        "p1": {
            "epistemic_status": "CONFIRMED",
            "topic_slot_key": None,
            "entities": [
                {"surface": "Minh", "canonical_key": "minh", "soft_aliases": []},
                {"surface": "PR-101", "canonical_key": "pr-101", "soft_aliases": []},
            ],
        },
        "p2": {
            "epistemic_status": "CONFIRMED",
            "topic_slot_key": None,
            "entities": [
                {"surface": "Minh", "canonical_key": "minh", "soft_aliases": []},
                {"surface": "PR-205", "canonical_key": "pr-205", "soft_aliases": []},
            ],
        },
    }
    msgs = [
        {"id": "db1", "role": "user", "content": "Confirmed: Auth uses Postgres.", "created_at": 100},
        {"id": "db2", "role": "user", "content": "Confirmed: Analytics uses ClickHouse.", "created_at": 200},
        {"id": "p1", "role": "user", "content": "Confirmed: Minh làm PR-101.", "created_at": 300},
        {"id": "p2", "role": "user", "content": "Confirmed: Minh review PR-205.", "created_at": 400},
    ]
    await idx.append_messages(msgs, llm=_make_stub_extractor_llm(specs))

    # All 4 additive CONFIRMED turns MUST stay CONFIRMED and active!
    for tid in ("db1", "db2", "p1", "p2"):
        assert idx.turns_by_id[tid].epistemic_status == "CONFIRMED", f"{tid} was falsely superseded!"
        assert idx.turns_by_id[tid].superseded_by_turn_id is None
    active_ids = {d.turn_id for d in idx.active_decisions}
    assert {"db1", "db2", "p1", "p2"}.issubset(active_ids)


@pytest.mark.asyncio
async def test_s08_005_submodular_settings_and_distinct_numeric_not_dropped_as_duplicate():
    fresh = Settings(_env_file=None)
    assert fresh.session_context_submodular_min_marginal_no_new_cov == pytest.approx(0.28)
    assert fresh.session_context_submodular_red_sim_threshold == pytest.approx(0.86)
    assert fresh.session_context_submodular_lambda_red == pytest.approx(0.45)
    assert fresh.session_context_submodular_mu_cov == pytest.approx(0.35)

    class _NearIdenticalBudgetEmbedder:
        model = "test/budget-emb"
        dim = 4

        async def batch_generate(self, texts: list[str]) -> list[list[float]]:
            vecs = []
            for t in texts:
                if "budget" in t.lower():
                    vecs.append([0.99, 0.14, 0.0, 0.0])
                else:
                    vecs.append([0.0, 0.0, 1.0, 0.0])
            return vecs

    sc_extractor.clear_turn_extraction_cache()
    idx = IncrementalSessionIndex("thr-s08-005")
    emb = _NearIdenticalBudgetEmbedder()
    msgs = [
        {"id": "b1", "role": "user", "content": "Budget 500M approved for Q3 cloud infrastructure.", "created_at": 100},
        {"id": "b2", "role": "user", "content": "Budget 550M approved for Q3 cloud infrastructure.", "created_at": 200},
    ]
    for i in range(2, 12):
        msgs.append(
            {
                "id": f"f{i}",
                "role": "assistant" if i % 2 == 0 else "user",
                "content": f"Unrelated status update {i}: " + (" ".join(f"misc_{i}_{j}" for j in range(35))),
                "created_at": 300 + i * 60,
            }
        )
    await idx.append_messages(msgs, embedder=emb)

    pack = await build_ecce_context_pack(
        idx,
        query="What is the Q3 cloud infrastructure budget?",
        budget_tokens=900,
        ablation="V5_ecce_full",
        route_decision={"memory_scope": "session_history", "temporal_mode": "atemporal"},
        embedder=emb,
        keep_recent_default=2,
    )
    assert "b1" in pack.selected_turn_ids
    assert "b2" in pack.selected_turn_ids, "Distinct numeric fact 'Budget 550M' must NEVER be dropped as duplicate of 'Budget 500M'"
    dup_rejects = [r for r in pack.audit_trace.rejected_candidates if r.reason_code == "REDUNDANT_SEMANTIC_DUPLICATE"]
    assert all(r.turn_id not in {"b1", "b2"} for r in dup_rejects)


@pytest.mark.asyncio
async def test_v2_miss_04_embedder_dimensions_timeout_signature_and_qwen3_query_prefix(monkeypatch):
    # 1. Signature includes embedding_dimensions
    e1024 = sc_runtime._ConfiguredHttpEmbedder(
        base_url="https://api.example.com/v1",
        api_key="k",
        model="Qwen/Qwen3-Embedding-4B",
        timeout=30.0,
        dimensions=1024,
    )
    e512 = sc_runtime._ConfiguredHttpEmbedder(
        base_url="https://api.example.com/v1",
        api_key="k",
        model="Qwen/Qwen3-Embedding-4B",
        timeout=30.0,
        dimensions=512,
    )
    sig_1024 = sc_substrate.compute_embedding_signature(e1024)
    sig_512 = sc_substrate.compute_embedding_signature(e512)
    assert "1024" in sig_1024
    assert "512" in sig_512
    assert sig_1024 != sig_512

    # 2. resolve_session_embedder honors settings.embedding_timeout (> 8.0) and settings.embedding_dimensions
    monkeypatch.setattr(settings, "session_context_embedding_mode", "configured_http")
    monkeypatch.setattr(settings, "embedding_base_url", "https://api.example.com/v1")
    monkeypatch.setattr(settings, "embedding_api_key", "test-key")
    monkeypatch.setattr(settings, "embedding_model", "Qwen/Qwen3-Embedding-4B")
    monkeypatch.setattr(settings, "embedding_dimensions", 1024)
    monkeypatch.setattr(settings, "embedding_timeout", 45)
    resolved = sc_runtime.resolve_session_embedder()
    assert resolved is not None
    assert resolved._timeout == pytest.approx(45.0)
    assert sc_substrate.declared_embedder_dim(resolved) == 1024

    # 3. _ConfiguredHttpEmbedder.batch_generate forwards dimensions AND applies Qwen3 query prefix when is_query=True
    captured_payloads: list[dict] = []

    def _transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": [0.1] * 4} for i in range(len(body["input"]))]},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_transport))
    monkeypatch.setattr("sag_api.core.http_client.get_pooled_http_client", lambda *_a, **_kw: mock_client)
    try:
        await resolved.batch_generate(["passage text"])
        await resolved.batch_generate(["user search query"], is_query=True)
    finally:
        await mock_client.aclose()

    assert captured_payloads[0]["dimensions"] == 1024
    assert captured_payloads[0]["input"] == ["passage text"]
    assert captured_payloads[1]["dimensions"] == 1024
    assert captured_payloads[1]["input"][0].startswith("Instruct:")
    assert captured_payloads[1]["input"][0].endswith("user search query")


@pytest.mark.asyncio
async def test_v2_miss_05_extractor_preserves_tech_versions_wires_timeout_and_downgrades_response_format(
    monkeypatch,
):
    # 1. Version-specific tech names MUST remain distinct
    k16 = sc_extractor.normalize_entity_key("PostgreSQL 16")
    k18 = sc_extractor.normalize_entity_key("PostgreSQL 18")
    assert k16 == "entity:postgresql 16"
    assert k18 == "entity:postgresql 18"
    assert k16 != k18
    assert sc_extractor.normalize_entity_key("Postgres") == "entity:postgresql"

    # 2. Downgrade detection matches "response_format" as well as "json_schema" AND honors settings.llm_timeout_ms
    sc_extractor.clear_turn_extraction_cache()
    monkeypatch.setattr(settings, "llm_structured_output_mode", "auto")
    monkeypatch.setattr(settings, "llm_timeout_ms", 12_000)

    seen_rf: list[dict | None] = []
    seen_timeouts: list[float | None] = []
    orig_wait_for = asyncio.wait_for

    async def _spy_wait_for(coro, timeout=None):
        seen_timeouts.append(timeout)
        return await orig_wait_for(coro, timeout=timeout)

    monkeypatch.setattr(sc_extractor.asyncio, "wait_for", _spy_wait_for)

    class _ResponseFormatError(RuntimeError):
        status_code = 400

    async def _flaky_complete(messages, *, response_format=None, **_kwargs):
        seen_rf.append(response_format)
        if response_format and response_format.get("type") == "json_schema":
            raise _ResponseFormatError("Invalid parameter: response_format type is not supported")
        return json.dumps(
            {
                "turns": [
                    {
                        "turn_id": "t1",
                        "epistemic_status": "FACT",
                        "topic_slot_key": None,
                        "is_anaphoric_or_short": False,
                        "is_interrogative": False,
                        "entities": [],
                        "superseded_entities": [],
                    }
                ]
            }
        )

    llm = SimpleNamespace(configured=True, complete=_flaky_complete)
    res, degraded, reason = await sc_extractor.extract_turns_structured_batch(
        [{"id": "t1", "role": "user", "content": "Upgrading PostgreSQL 16 to PostgreSQL 18."}],
        llm=llm,
        tenant_id="t-v2",
        thread_id="thr-v2",
    )
    assert degraded is False, f"Expected downgrade retry to succeed, got degraded={reason}"
    assert len(res) == 1
    assert seen_rf[0]["type"] == "json_schema"
    assert seen_rf[1] == {"type": "json_object"}
    assert seen_timeouts and all(t == pytest.approx(12.0) for t in seen_timeouts)
