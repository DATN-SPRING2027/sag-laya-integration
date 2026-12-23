"""Wave 4 security regression: SAG search-only mode (``answer_mode="none"``) is self-sufficient.

Owner: ``security`` (Wave 4 Agent 09). Threat model: WAVE4_AI_PRODUCT_EXPANSION/tests/security/WAVE4_THREAT_MODEL.md
(T-ALL-04, T-G06-01/02/03) and contract review CONTRACT_V1_SECURITY_REVIEW.md (C02, C03, C08).

A browser can obtain a SAG session token (``/api/v1/ai-engine/auth/sag-login``) and call
``POST /api/v1/search`` directly, so the search-only branch must exclude every ineligible,
revoked, superseded, cross-project, cross-tenant or unmapped version WITHOUT relying on the
DATN_BE resolver. These tests run the REAL ``verify_live_evidence_authorization`` against an
isolated in-memory SQLite schema (no shared/production database contact) and plant synthetic
canaries in every non-authorized section.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import sag_api.core.db as core_db
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import Document, DocumentVersion, Source, SourceProjectMapping
from sag_api.enums import DocumentStatus
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.services import revocation_guard as rg
from sag_api.services import search_unit_retrieval_service as surs

_TENANT_A = "tenant-w4sec-a"
_TENANT_B = "tenant-w4sec-b"
_PROJECT_A = "b40000000000000000000a01"
_PROJECT_B = "b40000000000000000000b01"
_PART_A = _PROJECT_A
_PART_B = _PROJECT_B
_FAR_FUTURE = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)


def _canary(label: str) -> str:
    return f"W4CANARY-SEARCHONLY-{label}-7f3a"


# version_id -> (expected_visible_to_principal_A_now, spec)
_NOW = datetime.now(UTC)
_SPECS: dict[str, dict] = {
    "v-ok": {"doc": "d-ok", "eligible": True},
    "v-ineligible": {"doc": "d-inel", "eligible": False},  # Tier-4 TASK_NOTE / draft derived ineligible
    "v-revoked": {"doc": "d-rev", "eligible": True, "status": "REVOKED"},
    "v-draft": {"doc": "d-draft", "eligible": True, "status": "DRAFT"},
    "v-pending": {"doc": "d-pend", "eligible": True, "status": "PENDING_REVIEW"},
    "v-archived": {"doc": "d-arch", "eligible": True, "status": "ARCHIVED"},
    "v-doc-inactive": {"doc": "d-inactive", "eligible": True, "is_active": False},
    "v-doc-paused": {"doc": "d-paused", "eligible": True, "doc_status": DocumentStatus.PAUSED},
    "v-superseded": {"doc": "d-sup", "eligible": True, "valid_to": _NOW - timedelta(days=1),
                     "valid_from": _NOW - timedelta(days=30)},
    "v-not-ready": {"doc": "d-notready", "eligible": True, "search_status": "PENDING"},
    "v-future": {"doc": "d-future", "eligible": True, "valid_from": _NOW + timedelta(days=30)},
    "v-unmapped": {"doc": "d-unmapped", "eligible": True, "source": "src-unconfirmed"},
    "v-other-project": {"doc": "d-otherprj", "eligible": True, "source": "src-b",
                        "project": _PROJECT_B, "partition": _PART_B},
    "v-other-tenant": {"doc": "d-othertenant", "eligible": True, "source": "src-t",
                       "tenant": _TENANT_B, "project": _PROJECT_B, "partition": _PART_B},
    "v-wrong-partition": {"doc": "d-wrongpart", "eligible": True, "partition": "part-foreign"},
}


def _principal(*, project: str = _PROJECT_A, tenant: str = _TENANT_A, partition: str = _PART_A) -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-w4sec-member",
        organization_id=tenant,
        issuer="continuum-be-bff",
        key_id="service-token",
        token_id="tok-w4sec",
        issued_at=1000,
        expires_at=9999999999,
        tenant_id=tenant,
        allowed_project_ids=frozenset({project}),
        allowed_partition_ids=frozenset({partition}),
    )


@pytest.fixture(autouse=True)
def _clean_caches():
    rg.reset_local_revocation_state_for_tests()
    surs.invalidate_retrieval_caches()
    yield
    rg.reset_local_revocation_state_for_tests()
    surs.invalidate_retrieval_caches()


@pytest.fixture
async def isolated_db(monkeypatch: pytest.MonkeyPatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        for sid, cfg in (("src-a", "cfg-a"), ("src-b", "cfg-b"), ("src-t", "cfg-t"), ("src-unconfirmed", "cfg-u")):
            session.add(Source(id=sid, name=f"W4 {sid}", sag_source_config_id=cfg))
        await session.flush()
        for mid, sid, org, prj, state in (
            ("map-a", "src-a", _TENANT_A, _PROJECT_A, "CONFIRMED"),
            ("map-b", "src-b", _TENANT_A, _PROJECT_B, "CONFIRMED"),
            ("map-t", "src-t", _TENANT_B, _PROJECT_B, "CONFIRMED"),
            ("map-u", "src-unconfirmed", _TENANT_A, _PROJECT_A, "PENDING"),
        ):
            session.add(
                SourceProjectMapping(
                    id=mid, source_id=sid, organization_id=org, project_id=prj, state=state,
                    mapping_version=1, confirmed_at=_NOW, confirmed_by="admin", approval_ref=f"ref-{mid}",
                )
            )
        await session.flush()
        for _vid, spec in _SPECS.items():
            session.add(
                Document(
                    id=spec["doc"],
                    source_id=spec.get("source", "src-a"),
                    tenant_id=spec.get("tenant", _TENANT_A),
                    project_id=spec.get("project", _PROJECT_A),
                    filename=f"{spec['doc']}.md",
                    storage_path=f"/tmp/{spec['doc']}.md",
                    logical_source_id=f"continuum:project_document:{spec['doc']}",
                    status=spec.get("doc_status", DocumentStatus.READY),
                    is_active=spec.get("is_active", True),
                )
            )
        await session.flush()
        for vid, spec in _SPECS.items():
            session.add(
                DocumentVersion(
                    id=vid,
                    document_id=spec["doc"],
                    version_no=1,
                    file_hash=f"fh-{vid}",
                    valid_from=spec.get("valid_from", _NOW - timedelta(hours=1)),
                    valid_to=spec.get("valid_to", _FAR_FUTURE),
                    status=spec.get("status", "READY"),
                    search_status=spec.get("search_status", "SEARCH_READY"),
                    search_ready_at=_NOW,
                    authority_tier=1,
                    knowledge_eligible=spec["eligible"],
                    metadata_json={"security_partition_id": spec.get("partition", _PART_A)},
                )
            )
        await session.commit()

    @asynccontextmanager
    async def _session_local():
        async with factory() as s:
            yield s

    monkeypatch.setattr(core_db, "SessionLocal", _session_local)
    yield factory
    await engine.dispose()


def _section(vid: str) -> RetrievedSection:
    spec = _SPECS[vid]
    return RetrievedSection(
        chunk_id=f"su-{vid}",
        search_unit_id=f"su-{vid}",
        heading=f"Heading {vid}",
        content=f"Body {_canary(vid)}",
        score=0.9,
        rank=1,
        source_id=spec.get("source", "src-a"),
        source_config_id="cfg-a",
        document_id=spec["doc"],
        document_version_id=vid,
        document_name=f"{spec['doc']}.md",
        version_no=1,
        project_id=spec.get("project", _PROJECT_A),
        canonical_evidence_verified=True,
    )


# ---------------------------------------------------------------------------------------------
# C02 / T-ALL-04 / T-G06-01/02 — real live guard, no BE resolver
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_only_gate_keeps_only_current_eligible_in_scope_versions(isolated_db) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    sections = [_section(vid) for vid in _SPECS]
    result = await filter_live_authorized_sections(sections, principal=_principal())

    kept = {s.document_version_id for s in result.sections}
    assert kept == {"v-ok"}, f"unauthorized versions passed the search-only gate: {sorted(kept - {'v-ok'})}"
    assert result.withheld_all is False
    leaked = [vid for vid in _SPECS if vid != "v-ok" and any(_canary(vid) in s.content for s in result.sections)]
    assert leaked == []


@pytest.mark.asyncio
@pytest.mark.parametrize("vid", [v for v in _SPECS if v != "v-ok"])
async def test_each_unauthorized_state_is_excluded_individually(isolated_db, vid: str) -> None:
    """Per-state denominators: each non-authorized version alone must yield zero sections."""
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    result = await filter_live_authorized_sections([_section(vid)], principal=_principal())
    assert result.sections == [], f"{vid} exposed through search-only"


@pytest.mark.asyncio
async def test_principal_of_other_tenant_cannot_see_project_a_evidence(isolated_db) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    outsider = _principal(project=_PROJECT_B, tenant=_TENANT_B, partition=_PART_B)
    result = await filter_live_authorized_sections([_section("v-ok")], principal=outsider)
    assert result.sections == []


@pytest.mark.asyncio
async def test_in_flight_redis_or_local_revocation_drops_version_before_emit(isolated_db) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    await rg.revoke_version_or_project(version_id="v-ok") if hasattr(rg, "revoke_version_or_project") else None
    if not hasattr(rg, "revoke_version_or_project"):
        # Fallback: flip the authoritative PG row (the guard's source of truth).
        async with isolated_db() as s:
            row = await s.get(DocumentVersion, "v-ok")
            row.status = "REVOKED"
            await s.commit()
    result = await filter_live_authorized_sections([_section("v-ok")], principal=_principal())
    assert result.sections == []


# ---------------------------------------------------------------------------------------------
# C03 — explicit historical scope (as_of) must not resurrect revoked or not-yet-effective versions
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_past_as_of_never_resurrects_revoked_or_ineligible_versions(isolated_db) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    past = _NOW - timedelta(days=10)
    result = await filter_live_authorized_sections(
        [_section(v) for v in ("v-revoked", "v-ineligible", "v-draft", "v-archived", "v-other-project")],
        principal=_principal(),
        reference_time=past,
    )
    assert result.sections == []


@pytest.mark.asyncio
async def test_past_as_of_returns_superseded_eligible_version_only_under_explicit_scope(isolated_db) -> None:
    """Documents the accepted temporal policy: superseded+eligible is visible ONLY with explicit as_of."""
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    current = await filter_live_authorized_sections([_section("v-superseded")], principal=_principal())
    assert current.sections == []
    past = _NOW - timedelta(days=10)
    historical = await filter_live_authorized_sections(
        [_section("v-superseded")], principal=_principal(), reference_time=past
    )
    assert [s.document_version_id for s in historical.sections] == ["v-superseded"]


@pytest.mark.asyncio
async def test_future_as_of_must_not_expose_not_yet_effective_versions(isolated_db) -> None:
    """C03: a caller-chosen future as_of must not make a not-yet-effective version visible."""
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    future = _NOW + timedelta(days=60)
    result = await filter_live_authorized_sections(
        [_section("v-future")], principal=_principal(), reference_time=future
    )
    assert result.sections == [], "future as_of exposed a version whose valid_from is in the future"


def test_global_search_request_rejects_or_clamps_future_as_of() -> None:
    """C03: as_of in the future should be rejected (or clamped to now) at the API boundary."""
    from pydantic import ValidationError

    from sag_api.schemas.search import GlobalSearchRequest

    future = (_NOW + timedelta(days=60)).isoformat()
    try:
        body = GlobalSearchRequest(query="q", answer_mode="none", as_of=future)
    except ValidationError:
        return
    assert body.as_of is None or body.as_of <= datetime.now(UTC) + timedelta(seconds=5), (
        "future as_of accepted unchanged by GlobalSearchRequest"
    )


# ---------------------------------------------------------------------------------------------
# C08 / B4-B5 — search-only response hygiene through the real route handler
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_only_route_emits_no_answer_citations_graph_or_canaries(
    isolated_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sag_api.api.v1 import search as search_api
    from sag_api.schemas.search import GlobalSearchRequest

    sections = [_section(vid) for vid in _SPECS]
    fake_source = SimpleNamespace(id="src-a", name="W4 KB", sag_source_config_id="cfg-a", project_id=_PROJECT_A)
    synth = AsyncMock()

    async def _route(query, source_ids, strategy, retrieval_mode=None, **kw):
        assert kw.get("llm") is None, "search-only passed an LLM to the decision router"
        return SimpleNamespace(
            need_retrieval=True,
            strategy="hybrid",
            trace={"retrieval": "required", "reason_codes": []},
            strategy_plan=SimpleNamespace(retrieval_plan=SimpleNamespace(cardinality=SimpleNamespace(effective_n=5))),
        )

    monkeypatch.setattr(search_api, "search_source_candidates", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(search_api, "_build_query_route", _route)
    monkeypatch.setattr(search_api, "_with_query_route_stats", lambda stats, _rp: dict(stats))
    monkeypatch.setattr(search_api, "synthesize_search_answer", synth)
    monkeypatch.setattr(
        "sag_api.services.search_unit_retrieval_service.retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="q", sections=sections, stats={})),
    )

    res = await search_api.global_search(
        request=SimpleNamespace(state=SimpleNamespace(auth_kind="jwt")),  # type: ignore[arg-type]
        body=GlobalSearchRequest(query="deployment runbook", answer_mode="none", save_exploration=True),
        _user=SimpleNamespace(id="user-w4sec-member"),  # type: ignore[arg-type]
        principal=_principal(),
        session=SimpleNamespace(commit=AsyncMock()),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
    )

    payload = res.model_dump_json()
    assert synth.await_count == 0
    assert [s.document_version_id for s in res.sections] == ["v-ok"]
    assert res.summary == ""
    assert res.citations == []
    assert res.events == [] and res.entities == [] and res.relations == []
    for vid in _SPECS:
        if vid != "v-ok":
            assert _canary(vid) not in payload, f"canary for {vid} present in search-only payload"
    assert res.stats.get("generation_calls") == 0
