"""Wave 4 shared AI foundation: search-only retrieval mode (``answer_mode="none"``).

Contract: WAVE4_AI_PRODUCT_EXPANSION/contracts/SHARED_AI_CONTRACT_V1.md §4.1.
Search-only must never call answer generation or LLM routing, must return only exact-version
sections that pass the live revocation guard, and must fail closed on authorization errors.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.services.revocation_guard import LiveAuthorizationResult

_TENANT = "tenant-w4-a"
_PROJECT = "b40000000000000000000041"
_PARTITION = "part-w4-a"
_SOURCE = "src-w4-a"
_CFG = "cfg-w4-a"


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-w4-a",
        organization_id=_TENANT,
        issuer="https://issuer.w4.test",
        key_id="k-w4",
        token_id="tok-w4",
        issued_at=1000,
        expires_at=9999999999,
        tenant_id=_TENANT,
        allowed_project_ids=frozenset({_PROJECT}),
        allowed_partition_ids=frozenset({_PARTITION}),
    )


def _section(n: int, *, version_id: str | None, content: str = "") -> RetrievedSection:
    return RetrievedSection(
        chunk_id=f"su-w4-{n}",
        search_unit_id=f"su-w4-{n}",
        heading=f"Heading {n}",
        content=content or f"Evidence body {n}",
        score=0.9 - n * 0.01,
        rank=n,
        source_id=_SOURCE,
        source_config_id=_CFG,
        document_id=f"doc-w4-{n}",
        document_version_id=version_id,
        document_name=f"doc{n}.md",
        version_no=1 if version_id else None,
        project_id=_PROJECT,
        canonical_evidence_verified=True,
    )


@asynccontextmanager
async def _fake_session():
    yield SimpleNamespace()


def _patch_guard(monkeypatch: pytest.MonkeyPatch, *, fast_revoked: set[str], verify) -> None:
    import sag_api.core.db as core_db
    import sag_api.services.revocation_guard as guard

    async def _fast(*, version_id=None, version_ids=(), **_kw):
        ids = {version_id} if version_id else set(version_ids)
        return bool(ids & fast_revoked)

    monkeypatch.setattr(guard, "is_version_or_project_revoked", _fast)
    monkeypatch.setattr(guard, "verify_live_evidence_authorization", verify)
    monkeypatch.setattr(core_db, "SessionLocal", _fake_session)


# --------------------------------------------------------------------------------------------
# filter_live_authorized_sections (retrieval_service)
# --------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_filter_drops_unversioned_and_per_version_revoked(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    seen: list[list[str]] = []

    async def _verify(session, principal, version_ids, source_ids=(), **kw):
        seen.append(list(version_ids))
        return LiveAuthorizationResult(
            authorized=False, reason="source_revoked_in_flight", revoked_version_ids=("ver-3",)
        )

    _patch_guard(monkeypatch, fast_revoked={"ver-2"}, verify=_verify)
    sections = [
        _section(1, version_id="ver-1"),
        _section(2, version_id="ver-2"),
        _section(3, version_id="ver-3"),
        _section(4, version_id=None),
    ]
    result = await filter_live_authorized_sections(sections, principal=_principal())

    assert [s.document_version_id for s in result.sections] == ["ver-1"]
    assert result.unversioned_dropped == 1
    assert result.revoked_dropped == 2
    assert result.withheld_all is False
    # Fast-revoked versions are not re-queried; DB check runs on the remainder only.
    assert seen == [["ver-1", "ver-3"]]


@pytest.mark.asyncio
async def test_filter_fails_closed_on_lookup_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    async def _verify(session, principal, version_ids, source_ids=(), **kw):
        return LiveAuthorizationResult(
            authorized=False,
            reason="source_revoked_in_flight",
            revoked_version_ids=tuple(version_ids),
            error="auth_check_error:OperationalError",
        )

    _patch_guard(monkeypatch, fast_revoked=set(), verify=_verify)
    result = await filter_live_authorized_sections(
        [_section(1, version_id="ver-1"), _section(2, version_id="ver-2")], principal=_principal()
    )
    assert result.sections == []
    assert result.withheld_all is True


@pytest.mark.asyncio
async def test_filter_fails_closed_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    async def _verify(*_a, **_kw):
        raise RuntimeError("db down")

    _patch_guard(monkeypatch, fast_revoked=set(), verify=_verify)
    result = await filter_live_authorized_sections([_section(1, version_id="ver-1")], principal=_principal())
    assert result.sections == []
    assert result.withheld_all is True


@pytest.mark.asyncio
async def test_filter_passes_reference_time_for_explicit_historical_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import UTC, datetime

    from sag_api.services.retrieval_service import filter_live_authorized_sections

    captured: dict[str, object] = {}

    async def _verify(session, principal, version_ids, source_ids=(), **kw):
        captured.update(kw)
        captured["principal"] = principal
        return LiveAuthorizationResult(authorized=True)

    _patch_guard(monkeypatch, fast_revoked=set(), verify=_verify)
    as_of = datetime(2026, 1, 31, tzinfo=UTC)
    principal = _principal()
    result = await filter_live_authorized_sections(
        [_section(1, version_id="ver-1")], principal=principal, reference_time=as_of
    )
    assert len(result.sections) == 1
    assert captured["reference_time"] == as_of
    assert captured["project_ids"] == [_PROJECT]
    assert captured["principal"] is principal


# --------------------------------------------------------------------------------------------
# POST /api/v1/search with answer_mode="none" (api/v1/search.py)
# --------------------------------------------------------------------------------------------


def _wire_global_search(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sections: list[RetrievedSection],
    need_retrieval: bool = True,
    sources_found: bool = True,
):
    from sag_api.api.v1 import search as search_api

    fake_source = SimpleNamespace(id=_SOURCE, name="W4 KB", sag_source_config_id=_CFG, project_id=_PROJECT)
    route_calls: list[dict[str, object]] = []
    retrieve_mock = AsyncMock(return_value=SearchOutcome(query="q", sections=sections, stats={}))
    synth_mock = AsyncMock()

    async def _route(query, source_ids, strategy, retrieval_mode=None, **kw):
        route_calls.append(kw)
        return SimpleNamespace(
            need_retrieval=need_retrieval,
            strategy="hybrid",
            trace={"retrieval": "skipped" if not need_retrieval else "required", "reason_codes": []},
            strategy_plan=SimpleNamespace(
                retrieval_plan=SimpleNamespace(cardinality=SimpleNamespace(effective_n=5))
            ),
        )

    monkeypatch.setattr(
        search_api, "search_source_candidates", AsyncMock(return_value=[fake_source] if sources_found else [])
    )
    monkeypatch.setattr(search_api, "_build_query_route", _route)
    monkeypatch.setattr(search_api, "_with_query_route_stats", lambda stats, _rp: dict(stats))
    monkeypatch.setattr(search_api, "synthesize_search_answer", synth_mock)
    monkeypatch.setattr(
        "sag_api.services.search_unit_retrieval_service.retrieve_search_unit_sections", retrieve_mock
    )
    return search_api, route_calls, retrieve_mock, synth_mock


async def _call_global(search_api, body):
    return await search_api.global_search(
        request=SimpleNamespace(state=SimpleNamespace(auth_kind="jwt")),  # type: ignore[arg-type]
        body=body,
        _user=SimpleNamespace(id="user-w4-a"),  # type: ignore[arg-type]
        principal=_principal(),
        session=SimpleNamespace(commit=AsyncMock()),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_search_only_never_calls_generation_or_llm_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import LiveAuthorizedSections

    sections = [_section(1, version_id="ver-1"), _section(2, version_id="ver-2")]
    search_api, route_calls, retrieve_mock, synth_mock = _wire_global_search(monkeypatch, sections=sections)
    live_mock = AsyncMock(return_value=LiveAuthorizedSections([sections[0]], 0, 1, False))
    monkeypatch.setattr(search_api, "filter_live_authorized_sections", live_mock)

    res = await _call_global(search_api, GlobalSearchRequest(query="refresh token", answer_mode="none"))

    assert synth_mock.await_count == 0
    assert route_calls[0]["llm"] is None
    assert retrieve_mock.await_count == 1
    assert live_mock.await_count == 1
    assert [s.document_version_id for s in res.sections] == ["ver-1"]
    assert res.summary == ""
    assert res.citations == []
    assert res.answer_status == "skipped"
    assert res.no_answer_reason is None
    assert res.stats["answer_mode"] == "none"
    assert res.stats["generation_calls"] == 0
    assert res.stats["live_auth_filtered"] == 1
    assert res.stats["revoked_by_security_guard"] is False
    assert res.exploration_id is None


@pytest.mark.asyncio
async def test_search_only_forces_retrieval_when_router_says_chitchat(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import LiveAuthorizedSections

    sections = [_section(1, version_id="ver-1")]
    search_api, _route_calls, retrieve_mock, synth_mock = _wire_global_search(
        monkeypatch, sections=sections, need_retrieval=False
    )
    monkeypatch.setattr(
        search_api,
        "filter_live_authorized_sections",
        AsyncMock(return_value=LiveAuthorizedSections(sections, 0, 0, False)),
    )
    res = await _call_global(search_api, GlobalSearchRequest(query="hello", answer_mode="none"))
    assert retrieve_mock.await_count == 1
    assert synth_mock.await_count == 0
    assert len(res.sections) == 1


@pytest.mark.asyncio
async def test_search_only_withholds_everything_when_live_guard_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import LiveAuthorizedSections

    canary = "CANARY-W4-SEARCH-ONLY-REVOKED-91Q"
    sections = [_section(1, version_id="ver-1", content=f"secret {canary}")]
    search_api, _rc, _rm, synth_mock = _wire_global_search(monkeypatch, sections=sections)
    monkeypatch.setattr(
        search_api,
        "filter_live_authorized_sections",
        AsyncMock(return_value=LiveAuthorizedSections([], 0, 1, True)),
    )
    res = await _call_global(search_api, GlobalSearchRequest(query="vault", answer_mode="none"))
    assert synth_mock.await_count == 0
    assert res.sections == []
    assert res.answer_status == "no_answer"
    assert res.no_answer_reason == "source_revoked_in_flight"
    assert res.stats["revoked_by_security_guard"] is True
    assert res.stats["answer_disposition"] == "pure_abstention"
    assert canary not in res.model_dump_json()


@pytest.mark.asyncio
async def test_search_only_without_authorized_sources_skips_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.schemas.search import GlobalSearchRequest

    search_api, _rc, retrieve_mock, synth_mock = _wire_global_search(
        monkeypatch, sections=[], sources_found=False
    )
    res = await _call_global(search_api, GlobalSearchRequest(query="anything", answer_mode="none"))
    assert synth_mock.await_count == 0
    assert retrieve_mock.await_count == 0
    assert res.sections == []
    assert res.answer_status == "skipped"
    assert res.stats["generation_calls"] == 0


@pytest.mark.asyncio
async def test_default_grounded_mode_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import SearchAnswer

    sections = [_section(1, version_id="ver-1")]
    search_api, route_calls, _rm, synth_mock = _wire_global_search(monkeypatch, sections=sections)
    synth_mock.return_value = SearchAnswer("Grounded answer [1]", [], "answered")
    live_mock = AsyncMock()
    monkeypatch.setattr(search_api, "filter_live_authorized_sections", live_mock)

    body = GlobalSearchRequest(query="refresh token")
    assert body.answer_mode == "grounded"
    res = await _call_global(search_api, body)

    assert synth_mock.await_count == 1
    assert live_mock.await_count == 0
    assert route_calls[0]["llm"] is not None
    assert res.summary == "Grounded answer [1]"
    assert "answer_mode" not in res.stats


def test_answer_mode_rejects_unknown_values() -> None:
    from pydantic import ValidationError

    from sag_api.schemas.search import GlobalSearchRequest

    with pytest.raises(ValidationError):
        GlobalSearchRequest(query="q", answer_mode="stream")


@pytest.mark.asyncio
async def test_search_only_never_persists_exploration_even_when_save_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sag_api.services.universe_service as universe_service
    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import LiveAuthorizedSections

    save_expl_mock = AsyncMock(return_value=(SimpleNamespace(id="expl-bad"), None))
    monkeypatch.setattr(universe_service, "save_exploration", save_expl_mock)

    sections = [_section(1, version_id="ver-1")]
    search_api, _rc, _rm, synth_mock = _wire_global_search(monkeypatch, sections=sections)
    monkeypatch.setattr(
        search_api,
        "filter_live_authorized_sections",
        AsyncMock(return_value=LiveAuthorizedSections([], 0, 1, True)),
    )
    res = await _call_global(
        search_api,
        GlobalSearchRequest(query="vault", answer_mode="none", save_exploration=True),
    )
    assert synth_mock.await_count == 0
    assert save_expl_mock.await_count == 0
    assert res.exploration_id is None
    assert res.no_answer_reason == "source_revoked_in_flight"


@pytest.mark.asyncio
async def test_future_as_of_clamped_in_schema_and_live_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import UTC, datetime, timedelta

    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import filter_live_authorized_sections

    future = datetime.now(UTC) + timedelta(days=30)
    req = GlobalSearchRequest(query="q", answer_mode="none", as_of=future)
    assert req.as_of is not None
    assert req.as_of <= datetime.now(UTC) + timedelta(seconds=2)

    captured: dict[str, object] = {}

    async def _verify(session, principal, version_ids, source_ids=(), **kw):
        captured.update(kw)
        return LiveAuthorizationResult(authorized=True)

    _patch_guard(monkeypatch, fast_revoked=set(), verify=_verify)
    await filter_live_authorized_sections(
        [_section(1, version_id="ver-1")], principal=_principal(), reference_time=future
    )
    ref = captured["reference_time"]
    assert isinstance(ref, datetime)
    assert ref <= datetime.now(UTC) + timedelta(seconds=2)


@pytest.mark.asyncio
async def test_connector_preserves_no_answer_on_revoked_search_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V-FND-04: connector auth_kind must not overwrite withheld no_answer with skipped."""
    from sag_api.schemas.search import GlobalSearchRequest
    from sag_api.services.retrieval_service import LiveAuthorizedSections

    sections = [_section(1, version_id="ver-1")]
    search_api, _rc, _rm, synth_mock = _wire_global_search(monkeypatch, sections=sections)
    monkeypatch.setattr(
        search_api,
        "filter_live_authorized_sections",
        AsyncMock(return_value=LiveAuthorizedSections([], 0, 1, True)),
    )
    res = await search_api.global_search(
        request=SimpleNamespace(state=SimpleNamespace(auth_kind="connector")),  # type: ignore[arg-type]
        body=GlobalSearchRequest(query="vault", answer_mode="none"),
        _user=SimpleNamespace(id="connector-w4"),  # type: ignore[arg-type]
        principal=_principal(),
        session=SimpleNamespace(commit=AsyncMock()),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
    )
    assert synth_mock.await_count == 0
    assert res.sections == []
    assert res.answer_status == "no_answer"
    assert res.no_answer_reason == "source_revoked_in_flight"


