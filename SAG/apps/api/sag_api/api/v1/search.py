from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypedDict

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from sag_api.core.config import settings
from sag_api.core.db import get_session
from sag_api.core.deps import (
    get_current_user,
    get_current_user_or_connector,
    get_engine_manager,
    get_llm,
)
from sag_api.core.error_taxonomy import ErrorCode
from sag_api.core.errors import ApiError, ValidationError
from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import VerifiedPrincipal, require_project_read_principal
from sag_api.core.text_utils import normalize_text
from sag_api.core.token_usage import TokenLedger, token_usage_scope
from sag_api.db.models import Source, User
from sag_api.enums import SEARCH_STRATEGIES, normalize_search_strategy
from sag_api.generation import LLMClient
from sag_api.sag import EngineManager, RetrievedSection, SearchOutcome
from sag_api.schemas.insight import EntityOut, GraphRelationOut
from sag_api.schemas.search import (
    EvalCompareRequest,
    EvalCompareResponse,
    EvalJudgeOut,
    EvalStrategyResultOut,
    GlobalSearchRequest,
    SearchCitationOut,
    SearchEventOut,
    SearchRequest,
    SearchResponse,
    SearchSourceHitOut,
    SectionOut,
)
from sag_api.services.decision_router import CHAT_HIGH_CONFIDENCE, route_query_async
from sag_api.services.eval.llm_judge import judge_pairwise
from sag_api.services.query_analysis import analyze_query
from sag_api.services.query_strategy_planner import QueryStrategyPlan, plan_query
from sag_api.services.retrieval_service import (
    STREAM_PROGRESS_LABELS,
    EventScoreMap,
    SearchAnswer,
    filter_live_authorized_sections,
    finalize_stream_timings,
    recall_event_scores,
    retrieve_relevant_sections,
    stream_synthesize_search_answer,
    synthesize_search_answer,
)
from sag_api.services.revocation_guard import REVOKED_IN_FLIGHT_REASON
from sag_api.services.source_service import search_source_candidates, versioned_source_ids

router = APIRouter(prefix="/sources/{source_id}/search", tags=["search"])
global_router = APIRouter(prefix="/search", tags=["search"])
log = get_logger("search")


class _EventGraphFields(TypedDict):
    events: list[SearchEventOut]
    entities: list[EntityOut]
    relations: list[GraphRelationOut]


@dataclass(slots=True)
class _QueryRoutePlan:
    strategy: str
    need_retrieval: bool
    trace: dict[str, Any]
    strategy_plan: QueryStrategyPlan


def _query_feature_reason_codes(features: Any) -> list[str]:
    reasons: list[str] = []
    if features.exact_terms:
        reasons.append("EXACT_PHRASE")
    if features.identifier_terms:
        reasons.append("EXACT_IDENTIFIER")
    if features.path_terms:
        reasons.append("EXACT_PATH_OR_SYMBOL")
    if features.temporal_cues:
        reasons.append("TEMPORAL_CUE")
    if features.relation_cues:
        reasons.append("RELATION_CUE")
    if features.global_cues:
        reasons.append("GLOBAL_CUE")
    if features.multi_hop:
        reasons.append("MULTI_HOP_CUE")
    return reasons


async def _build_query_route(
    query: str,
    source_ids: list[str] | None,
    requested_strategy: str | None,
    requested_retrieval_mode: str | None = None,
    *,
    requested_top_k: int | None = None,
    as_of: datetime | None = None,
    trace_strategy_plan: bool = False,
    llm: LLMClient | None = None,
) -> _QueryRoutePlan:
    route_error = False
    try:
        decision = (
            await route_query_async(
                query,
                scoped=bool(source_ids),
                has_sources=True,
                llm_client=llm if settings.decision_provider == "llm" else None,
            )
        ).to_dict()
    except Exception:  # noqa: BLE001 - Decision Router must never break retrieval
        decision = {
            "coarse_intent": "AMBIGUOUS",
            "question_scope": "unknown",
            "is_chitchat": False,
            "need_retrieval": True,
            "suggested_strategy": "multi",
            "answer_shape": "fact_answer",
            "intent_flags": {"needs_retrieval": True},
            "confidence": 0.0,
            "model": "fallback",
            "degraded": True,
            "degraded_reason": "decision_route_error",
            "fallback_used": True,
            "fallback_reason": "decision_route_error",
            "reason_codes": ["DECISION_ROUTE_ERROR"],
            "order_mode": "relevance",
            "explicit_count": None,
            "target_unit": "passage",
            "is_catalog_query": False,
            "retrieval_mode_hint": "auto",
            "subqueries": [],
            "entities": [],
        }
        route_error = True

    routed_subqueries = tuple(str(s).strip() for s in (decision.get("subqueries") or ()) if str(s).strip())
    routed_multi_hop_hint = str(decision.get("retrieval_mode_hint") or "").strip().lower() in {"multi_hop", "multi"}
    analysis = analyze_query(
        query,
        segmentation_enabled=settings.search_chinese_segmentation_enabled,
        subqueries=routed_subqueries,
        multi_hop_hint=routed_multi_hop_hint,
    )
    strategy_plan = plan_query(
        query,
        requested_mode=requested_retrieval_mode,
        features=analysis.features,
        requested_top_k=requested_top_k,
        route_decision=decision,
        as_of=as_of,
    )

    confidence = decision.get("confidence", 0.0)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.0
    coarse_intent = str(decision.get("coarse_intent") or "").upper()
    if not coarse_intent:
        if bool(decision.get("is_chitchat")) and confidence >= CHAT_HIGH_CONFIDENCE:
            coarse_intent = "CHAT"
        elif bool(decision.get("need_retrieval", True)):
            coarse_intent = "KNOWLEDGE"
        else:
            coarse_intent = "AMBIGUOUS"
    if coarse_intent not in {"CHAT", "KNOWLEDGE", "COMMAND", "AMBIGUOUS"}:
        coarse_intent = "AMBIGUOUS"
    if coarse_intent == "CHAT" and confidence < CHAT_HIGH_CONFIDENCE:
        coarse_intent = "AMBIGUOUS"
    need_retrieval = coarse_intent != "CHAT"

    configured_strategy = normalize_search_strategy(settings.search_strategy)
    suggested_strategy = normalize_search_strategy(str(decision.get("suggested_strategy") or configured_strategy))
    if suggested_strategy not in SEARCH_STRATEGIES:
        suggested_strategy = configured_strategy if configured_strategy in SEARCH_STRATEGIES else "vector"
    effective_strategy = normalize_search_strategy(requested_strategy or suggested_strategy)
    if effective_strategy not in SEARCH_STRATEGIES:
        effective_strategy = configured_strategy if configured_strategy in SEARCH_STRATEGIES else "vector"

    degraded = bool(decision.get("degraded") or decision.get("fallback_used")) or route_error
    degraded_reason = decision.get("degraded_reason") or decision.get("fallback_reason")
    if route_error:
        degraded_reason = "decision_route_error"
    reason_codes = [str(value) for value in (decision.get("reason_codes") or [])]
    if requested_strategy:
        reason_codes.append("EXPLICIT_STRATEGY")
    reason_codes.extend(code for code in _query_feature_reason_codes(analysis.features) if code not in reason_codes)
    trace = {
        "version": "query-flow-v1",
        "query_original": query,
        "scope_source_ids": list(source_ids) if source_ids is not None else None,
        "coarse_intent": coarse_intent,
        "question_scope": str(decision.get("question_scope") or "unknown"),
        "answer_shape": str(decision.get("answer_shape") or "fact_answer"),
        "intent_flags": dict(decision.get("intent_flags") or {}),
        "confidence": round(confidence, 4),
        "model": decision.get("model", "fallback"),
        "suggested_strategy": suggested_strategy,
        "requested_strategy": requested_strategy or "auto",
        "effective_strategy": effective_strategy,
        "retrieval": "skipped" if not need_retrieval else "fallback" if degraded else "required",
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "fallback_used": degraded,
        "fallback_reason": degraded_reason,
        "reason_codes": reason_codes,
        "query_analysis": {
            "normalized_phrase": analysis.normalized_phrase,
            "lookup_terms": list(analysis.lookup_terms),
            "features": analysis.features.as_dict(),
        },
    }
    if trace_strategy_plan:
        trace["strategy_plan"] = strategy_plan.as_trace()
    return _QueryRoutePlan(
        strategy=effective_strategy,
        need_retrieval=need_retrieval,
        trace=trace,
        strategy_plan=strategy_plan,
    )


def _with_query_route_stats(
    stats: dict[str, Any],
    plan: _QueryRoutePlan,
) -> dict[str, Any]:
    merged = dict(stats)
    trace = dict(plan.trace)
    engine_fallback = bool(merged.get("fallback_used"))
    engine_effective = merged.get("effective_strategy")
    if engine_effective:
        trace["effective_strategy"] = engine_effective
    trace["retrieval_fallback_used"] = engine_fallback
    if engine_fallback:
        trace["fallback_used"] = True
        trace["retrieval"] = "fallback"
        trace["fallback_reason"] = trace["fallback_reason"] or "retrieval_strategy_fallback"
    route_degraded = bool(trace.get("degraded"))
    merged["degraded"] = bool(merged.get("degraded") or route_degraded)
    merged["degraded_reason"] = merged.get("degraded_reason") or trace.get("degraded_reason")
    merged["query_route"] = trace
    return merged


def _source_hits(events: list[SearchEventOut]) -> list[SearchSourceHitOut]:
    def utc(value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    grouped: dict[str, dict] = {}
    seen: set[tuple[str, str]] = set()
    for event in events:
        if not event.source_id:
            continue
        key = (event.source_id, event.id)
        if key in seen:
            continue
        seen.add(key)
        item = grouped.setdefault(
            event.source_id,
            {
                "source_id": event.source_id,
                "source_name": event.source_name,
                "event_hits": 0,
                "max_score": 0.0,
                "latest_event_time": None,
            },
        )
        item["event_hits"] += 1
        item["max_score"] = max(float(item["max_score"]), float(event.score or 0.0))
        if event.start_time is not None:
            event_time = utc(event.start_time)
            if item["latest_event_time"] is None or event_time > item["latest_event_time"]:
                item["latest_event_time"] = event_time
    ranked = sorted(
        grouped.values(),
        key=lambda item: (
            -int(item["event_hits"]),
            -float(item["max_score"]),
            -(item["latest_event_time"].timestamp() if item["latest_event_time"] else 0.0),
            str(item["source_id"]),
        ),
    )
    return [SearchSourceHitOut(**item) for item in ranked]


async def _event_graph_fields(
    engine_manager: EngineManager,
    sections: list[RetrievedSection],
    sources_by_config: dict[str, Source],
    *,
    event_scores: EventScoreMap | None = None,
) -> _EventGraphFields:
    event_scores = event_scores or {}
    if not sections and not event_scores:
        return {"events": [], "entities": [], "relations": []}
    graph = await engine_manager.graph_for_sections(
        sections,
        sources_by_config,
        event_limit=max(1, len(sections), len(event_scores)),
        event_scores=event_scores,
    )
    events = []
    for event in graph.events:
        source = sources_by_config.get(event.source_config_id)
        events.append(
            SearchEventOut(
                id=event.id,
                source_id=source.id if source else None,
                source_name=source.name if source else None,
                title=event.title,
                summary=event.summary,
                category=event.category,
                rank=event.rank,
                parent_id=event.parent_id,
                chunk_id=event.chunk_id,
                start_time=event.start_time,
                score=event.score,
            )
        )
    return {
        "events": events,
        "entities": [EntityOut(**entity.model_dump()) for entity in graph.entities],
        "relations": [
            GraphRelationOut(
                source_id=association.event_id,
                source_kind="event",
                target_id=association.entity_id,
                target_kind="entity",
                kind="mentions",
                weight=association.weight,
                description=association.description,
            )
            for association in graph.associations
        ],
    }


@dataclass(slots=True)
class _PreparedGlobalSearch:
    sources: list[Source]
    outcome: SearchOutcome
    response: SearchResponse
    answer_skipped: bool = False


async def _prepare_global_search(
    session: AsyncSession,
    engine_manager: EngineManager,
    body: GlobalSearchRequest,
    *,
    principal: VerifiedPrincipal,
    llm: LLMClient | None = None,
) -> _PreparedGlobalSearch:
    sources = await search_source_candidates(
        session,
        principal=principal,
        requested_source_ids=body.source_ids,
        include_project_sources=True,
    )
    # Retrieval and answer generation can be long-running. End the read-only
    # transaction as soon as source identity has been materialized so an SSE
    # request never occupies a pooled database connection while waiting on the
    # engine or model. SessionLocal uses expire_on_commit=False.
    await session.commit()
    query = normalize_text(body.query)
    resolved_project_id = _resolve_search_project_id(principal, sources)
    # Wave 4 search-only mode: no answer synthesis and no LLM decision routing.
    search_only = body.answer_mode == "none"
    as_of = body.as_of if isinstance(body.as_of, datetime) else None
    with token_usage_scope(project_id=resolved_project_id, tenant_id=principal.tenant_id):
        route_plan = await _build_query_route(
            query,
            body.source_ids,
            body.strategy,
            body.retrieval_mode,
            requested_top_k=body.top_k,
            as_of=as_of,
            trace_strategy_plan=True,
            llm=None if search_only else llm,
        )
        if search_only and not route_plan.need_retrieval:
            # A search box always searches; chit-chat routing must not empty results.
            route_plan.need_retrieval = True
            route_plan.trace["retrieval"] = "required"
            route_plan.trace.setdefault("reason_codes", []).append("SEARCH_ONLY_FORCED_RETRIEVAL")
        if not route_plan.need_retrieval:
            stats = _with_query_route_stats(
                {
                    "sources": 0,
                    "requested_strategy": route_plan.strategy,
                    "effective_strategy": None,
                    "fallback_used": False,
                },
                route_plan,
            )
            outcome = SearchOutcome(query=query, sections=[], stats=stats)
            return _PreparedGlobalSearch(
                sources=[],
                outcome=outcome,
                response=SearchResponse(
                    query=query,
                    sections=[],
                    stats=stats,
                    answer_status="skipped",
                    degraded=bool(stats.get("degraded", False)),
                    degraded_reason=stats.get("degraded_reason"),
                ),
                answer_skipped=True,
            )

        if not sources:
            stats = _with_query_route_stats(
                {"sources": 0, **({"answer_mode": "none", "generation_calls": 0} if search_only else {})},
                route_plan,
            )
            outcome = SearchOutcome(query=query, sections=[], stats=stats)
            return _PreparedGlobalSearch(
                sources=[],
                outcome=outcome,
                response=SearchResponse(
                    query=query,
                    sections=[],
                    stats=stats,
                    answer_status="skipped" if search_only else "pending",
                    degraded=bool(stats.get("degraded", False)),
                    degraded_reason=stats.get("degraded_reason"),
                ),
                answer_skipped=search_only,
            )

        refs = {source.sag_source_config_id: source for source in sources}
        from sag_api.services.search_unit_retrieval_service import retrieve_search_unit_sections

        outcome = await retrieve_search_unit_sections(
            engine_manager,
            sources,
            query,
            principal=principal,
            top_k=body.top_k,
            query_strategy_plan=route_plan.strategy_plan,
        )
    permitted_config_ids = set(refs)
    permitted_sections = [
        section
        for section in outcome.sections
        if section.source_config_id in permitted_config_ids
    ]
    acl_filtered_candidates = len(outcome.sections) - len(permitted_sections)
    search_only_stats: dict[str, Any] = {}
    withheld_all = False
    if search_only:
        live = await filter_live_authorized_sections(
            permitted_sections,
            principal=principal,
            reference_time=as_of,
            session=session,
        )
        permitted_sections = live.sections
        withheld_all = live.withheld_all
        cal_filtered = 0
        cal_empty_reason: str | None = None
        if not withheld_all and permitted_sections:
            from sag_api.services.search_only_calibration import calibrate_search_only_sections

            cal = calibrate_search_only_sections(
                query,
                permitted_sections,
                query_strategy_plan=route_plan.strategy_plan,
                retrieval_stats=outcome.stats,
            )
            permitted_sections = cal.sections
            cal_filtered = cal.dropped_count
            cal_empty_reason = cal.empty_reason
        search_only_stats = {
            "answer_mode": "none",
            "generation_calls": 0,
            "unversioned_filtered": live.unversioned_dropped,
            "live_auth_filtered": live.revoked_dropped,
            "calibration_filtered": cal_filtered,
            "calibration_empty_reason": cal_empty_reason,
            "revoked_by_security_guard": withheld_all,
            "answer_disposition": "pure_abstention" if withheld_all else None,
        }
    outcome = SearchOutcome(
        query=outcome.query,
        sections=permitted_sections,
        stats={
            **outcome.stats,
            "acl_filtered_candidates": acl_filtered_candidates,
            **search_only_stats,
        },
    )
    stats = _with_query_route_stats(
        outcome.stats,
        route_plan,
    )

    section_outputs = []
    for section in outcome.sections:
        source = refs.get(section.source_config_id or "")
        section_outputs.append(
            SectionOut(
                **{
                    **section.model_dump(),
                    "source_id": source.id if source else None,
                },
                source_name=source.name if source else None,
            )
        )

    if search_only:
        return _PreparedGlobalSearch(
            sources=sources,
            outcome=SearchOutcome(query=query, sections=outcome.sections, stats=stats),
            response=SearchResponse(
                query=query,
                sections=section_outputs,
                stats=stats,
                answer_status="no_answer" if withheld_all else "skipped",
                no_answer_reason=REVOKED_IN_FLIGHT_REASON if withheld_all else None,
                degraded=bool(stats.get("degraded", False)) or withheld_all,
                degraded_reason=stats.get("degraded_reason"),
            ),
            answer_skipped=True,
        )
    return _PreparedGlobalSearch(
        sources=sources,
        outcome=SearchOutcome(query=query, sections=outcome.sections, stats=stats),
        response=SearchResponse(
            query=query,
            sections=section_outputs,
            stats=stats,
            answer_status="pending",
            degraded=bool(stats.get("degraded", False)),
            degraded_reason=stats.get("degraded_reason"),
        ),
    )


def _answer_stats_extras(
    answer: Any,
    *,
    timings: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    revoked = bool(
        getattr(answer, "revoked_by_security_guard", False)
        or getattr(answer, "no_answer_reason", None) == REVOKED_IN_FLIGHT_REASON
    )
    status = str(getattr(answer, "status", "answered") or "answered")
    disposition = getattr(answer, "answer_disposition", None)
    if not disposition:
        disposition = "pure_abstention" if (revoked or status == "no_answer") else "answered"
    extras: dict[str, Any] = {
        "answer_disposition": disposition,
        "revoked_by_security_guard": revoked,
    }
    citation_repair = getattr(answer, "citation_repair", None)
    if citation_repair is not None:
        extras["citation_repair"] = citation_repair
    effective_timings = timings if timings is not None else getattr(answer, "timings", None)
    if effective_timings is not None:
        extras["timings"] = effective_timings
    return extras


async def _complete_global_search(
    session: AsyncSession,
    user: User,
    body: GlobalSearchRequest,
    prepared: _PreparedGlobalSearch,
    answer: SearchAnswer,
    *,
    timings: dict[str, float | None] | None = None,
) -> SearchResponse:
    revoked_in_flight = (
        answer.no_answer_reason == REVOKED_IN_FLIGHT_REASON
        or prepared.response.no_answer_reason == REVOKED_IN_FLIGHT_REASON
    )
    exploration_id = None
    if (
        not revoked_in_flight
        and not prepared.answer_skipped
        and body.answer_mode != "none"
        and body.save_exploration
        and prepared.sources
    ):
        from sag_api.services.universe_service import save_exploration

        response = prepared.response
        section_refs = [
            {
                "n": index,
                "chunk_id": item.chunk_id,
                "heading": item.heading,
                "score": item.score,
                "source_id": item.source_id,
                "source_name": item.source_name,
            }
            for index, item in enumerate(response.sections, 1)
        ]
        exploration, _step = await save_exploration(
            session,
            user_id=user.id,
            query=prepared.outcome.query,
            source_ids=[source.id for source in prepared.sources],
            summary=answer.text,
            events=[item.model_dump(mode="json") for item in response.events],
            entities=[item.model_dump(mode="json") for item in response.entities],
            relations=[item.model_dump(mode="json") for item in response.relations],
            evidence=section_refs,
        )
        exploration_id = exploration.id

    merged_stats = {
        **prepared.response.stats,
        **_answer_stats_extras(answer, timings=timings),
    }
    if prepared.answer_skipped:
        # Skipped answers keep the prepared retrieval verdict (search-only withholding included)
        # and never persist an Exploration record.
        return prepared.response.model_copy(
            update={
                "summary": "",
                "exploration_id": None,
                "stats": {**_answer_stats_extras(answer, timings=timings), **prepared.response.stats},
            }
        )
    degraded = bool(prepared.response.degraded or answer.degraded)
    degraded_reason = answer.degraded_reason or prepared.response.degraded_reason
    if revoked_in_flight:
        # W35-02 (GAP-SEC-02): Discard pre-revocation retrieved sections/graph/citations and
        # skip Exploration persistence so revoked evidence never leaks in terminal payloads.
        return prepared.response.model_copy(
            update={
                "sections": [],
                "events": [],
                "entities": [],
                "relations": [],
                "source_hits": [],
                "summary": answer.text,
                "citations": [],
                "answer_status": "no_answer",
                "no_answer_reason": REVOKED_IN_FLIGHT_REASON,
                "degraded": degraded,
                "degraded_reason": degraded_reason,
                "exploration_id": None,
                "stats": merged_stats,
            }
        )
    return prepared.response.model_copy(
        update={
            "summary": answer.text,
            "citations": [SearchCitationOut.model_validate(citation) for citation in answer.citations],
            "answer_status": answer.status,
            "no_answer_reason": answer.no_answer_reason,
            "degraded": degraded,
            "degraded_reason": degraded_reason,
            "exploration_id": exploration_id,
            "stats": merged_stats,
        }
    )


def _sse(event: str, payload: dict) -> dict[str, str]:
    return {"event": event, "data": json.dumps(payload, ensure_ascii=False)}


def _resolve_search_project_id(
    principal: VerifiedPrincipal,
    sources: list[Source] | None = None,
) -> str | None:
    for src in sources or ():
        proj_id = getattr(src, "project_id", None)
        if proj_id:
            return str(proj_id)
    if principal and principal.allowed_project_ids:
        return next(iter(sorted(principal.allowed_project_ids)), None)
    return None


def _with_token_usage_stats(response: SearchResponse, ledger: TokenLedger) -> SearchResponse:
    return response.model_copy(
        update={
            "stats": {
                **response.stats,
                "token_usage": ledger.to_summary(),
            }
        }
    )


@router.post("", response_model=SearchResponse)
async def search(
    source_id: str,
    body: SearchRequest,
    _user: User = Depends(get_current_user),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
    engine_manager: EngineManager = Depends(get_engine_manager),
    llm: LLMClient = Depends(get_llm),
) -> SearchResponse:
    from sag_api.services.source_service import get_authorized_source

    source = await get_authorized_source(session, principal=principal, source_id=source_id)
    if source is None:
        from sag_api.core.errors import NotFoundError

        raise NotFoundError("信源不存在")
    query = normalize_text(body.query)
    project_id = _resolve_search_project_id(principal, [source])
    t0 = time.perf_counter()
    with token_usage_scope(
        component="search_request",
        project_id=project_id,
        tenant_id=principal.tenant_id,
    ) as search_token_ledger:
        partitioned = source.id in await versioned_source_ids(session, [source.id])
        route_plan = await _build_query_route(
            query,
            [source_id],
            body.strategy,
            requested_top_k=body.top_k,
            as_of=body.as_of if isinstance(body.as_of, datetime) else None,
            llm=llm,
        )
        if route_plan.need_retrieval:
            if partitioned:
                from sag_api.services.search_unit_retrieval_service import retrieve_search_unit_sections

                outcome = await retrieve_search_unit_sections(
                    engine_manager,
                    [source],
                    query,
                    principal=principal,
                    top_k=body.top_k,
                    query_strategy_plan=route_plan.strategy_plan,
                )
                event_scores = {}
            else:
                outcome, event_scores = await asyncio.gather(
                    retrieve_relevant_sections(
                        engine_manager,
                        [source],
                        query,
                        strategy=route_plan.strategy,
                        top_k=body.top_k,
                        query_strategy_plan=route_plan.strategy_plan,
                    ),
                    recall_event_scores(
                        engine_manager,
                        query,
                        {source.sag_source_config_id: source},
                        limit=route_plan.strategy_plan.retrieval_plan.cardinality.effective_n,
                    ),
                )
            stats = _with_query_route_stats(
                {
                    **outcome.stats,
                    "event_candidates": len(event_scores),
                },
                route_plan,
            )
            outcome = SearchOutcome(query=query, sections=outcome.sections, stats=stats)
        else:
            event_scores = {}
            stats = _with_query_route_stats(
                {
                    "sources": 0,
                    "requested_strategy": route_plan.strategy,
                    "effective_strategy": None,
                    "fallback_used": False,
                },
                route_plan,
            )
            outcome = SearchOutcome(query=query, sections=[], stats=stats)
        for section in outcome.sections:
            section.source_config_id = section.source_config_id or source.sag_source_config_id
        graph_fields = (
            {"events": [], "entities": [], "relations": []}
            if partitioned
            else await _event_graph_fields(
                engine_manager,
                outcome.sections,
                {source.sag_source_config_id: source},
                event_scores=event_scores,
            )
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answer = (
            await synthesize_search_answer(
                query,
                outcome.sections,
                llm=llm,
                sources=[source],
                principal=principal,
                session=None,
            )
            if route_plan.need_retrieval
            else SearchAnswer("", [], "skipped")
        )
        # 对外 source_id = sag 信源 id（可路由 / 取原文），不泄漏引擎内部 id
        retrieval_degraded = bool(outcome.stats.get("degraded", False))
        retrieval_degraded_reason = outcome.stats.get("degraded_reason")
        revoked_in_flight = answer.no_answer_reason == REVOKED_IN_FLIGHT_REASON
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        search_timings = finalize_stream_timings(
            retrieval_ms=retrieval_ms,
            first_verified_answer_ms=(
                e2e_ms
                if (not revoked_in_flight and answer.status in {"answered", "extractive_fallback"})
                else None
            ),
            e2e_ms=e2e_ms,
        )
        effective_sections = (
            []
            if revoked_in_flight
            else [
                SectionOut(
                    **{**s.model_dump(), "source_id": source.id},
                    source_name=source.name,
                )
                for s in outcome.sections
            ]
        )
        effective_graph_fields: _EventGraphFields = (
            {"events": [], "entities": [], "relations": []}
            if revoked_in_flight
            else graph_fields
        )
        return SearchResponse(
            query=query,
            sections=effective_sections,
            **effective_graph_fields,
            source_hits=[] if revoked_in_flight else _source_hits(effective_graph_fields["events"]),
            summary=answer.text,
            citations=[] if revoked_in_flight else answer.citations,
            answer_status="no_answer" if revoked_in_flight else answer.status,
            no_answer_reason=REVOKED_IN_FLIGHT_REASON if revoked_in_flight else answer.no_answer_reason,
            degraded=bool(retrieval_degraded or answer.degraded),
            degraded_reason=answer.degraded_reason or retrieval_degraded_reason,
            stats={
                **outcome.stats,
                **_answer_stats_extras(answer, timings=search_timings),
                "event_hits": len(effective_graph_fields["events"]),
                "event_recall": "vector+chunk" if event_scores else "chunk",
                "token_usage": search_token_ledger.to_summary(),
            },
        )


@global_router.post("", response_model=SearchResponse)
async def global_search(
    request: Request,
    body: GlobalSearchRequest,
    _user: User = Depends(get_current_user_or_connector),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
    engine_manager: EngineManager = Depends(get_engine_manager),
    llm: LLMClient = Depends(get_llm),
) -> SearchResponse:
    """全局搜索；connector 只返回结构化证据，JWT 可生成摘要并保存探索。"""
    default_project_id = _resolve_search_project_id(principal)
    t0 = time.perf_counter()
    with token_usage_scope(
        component="search_request",
        project_id=default_project_id,
        tenant_id=principal.tenant_id,
    ) as search_token_ledger:
        prepared = await _prepare_global_search(session, engine_manager, body, principal=principal, llm=llm)
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        prepared.response = _with_token_usage_stats(prepared.response, search_token_ledger)
        if request.state.auth_kind == "connector":
            connector_status = (
                prepared.response.answer_status
                if prepared.response.no_answer_reason == REVOKED_IN_FLIGHT_REASON
                else "skipped"
            )
            return prepared.response.model_copy(
                update={"summary": "", "exploration_id": None, "answer_status": connector_status},
            )
        resolved_project_id = _resolve_search_project_id(principal, prepared.sources)
        with token_usage_scope(project_id=resolved_project_id, tenant_id=principal.tenant_id):
            answer = (
                await synthesize_search_answer(
                    prepared.outcome.query,
                    prepared.outcome.sections,
                    llm=llm,
                    sources=prepared.sources,
                    principal=principal,
                    session=None,
                )
                if not prepared.answer_skipped
                else SearchAnswer("", [], "skipped")
            )
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        revoked_in_flight = answer.no_answer_reason == REVOKED_IN_FLIGHT_REASON
        sync_timings = finalize_stream_timings(
            retrieval_ms=retrieval_ms,
            first_verified_answer_ms=(
                e2e_ms
                if (not revoked_in_flight and answer.status in {"answered", "extractive_fallback"})
                else None
            ),
            e2e_ms=e2e_ms,
        )
        completed = await _complete_global_search(
            session,
            _user,
            body,
            prepared,
            answer,
            timings=sync_timings,
        )
        return _with_token_usage_stats(completed, search_token_ledger)


@global_router.post("/stream")
async def global_search_stream(
    body: GlobalSearchRequest,
    user: User = Depends(get_current_user),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
    engine_manager: EngineManager = Depends(get_engine_manager),
    llm: LLMClient = Depends(get_llm),
) -> EventSourceResponse:
    """Stream a grounded summary after returning the stable retrieval result."""

    async def event_gen():
        default_project_id = _resolve_search_project_id(principal)
        t0 = time.perf_counter()
        first_progress_ms: float | None = None
        first_verified_answer_ms: float | None = None
        progress_enabled = bool(
            getattr(settings, "streaming_progress_events_enabled", True)
            and getattr(settings, "search_stream_progress_events_enabled", False)
        )
        with token_usage_scope(
            component="search_request",
            project_id=default_project_id,
            tenant_id=principal.tenant_id,
        ) as search_token_ledger:
            try:
                if progress_enabled:
                    first_progress_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    yield _sse(
                        "progress",
                        {
                            "phase": "searching_knowledge",
                            "label": STREAM_PROGRESS_LABELS["searching_knowledge"],
                            "elapsed_ms": first_progress_ms,
                        },
                    )
                # Run retrieval inside the response task: EventSourceResponse can
                # send keep-alive pings immediately and cancel this work as soon as
                # the browser starts a newer search or disconnects.
                prepared = await _prepare_global_search(session, engine_manager, body, principal=principal, llm=llm)
                retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                prepared.response = _with_token_usage_stats(prepared.response, search_token_ledger)
                if progress_enabled and not prepared.answer_skipped:
                    yield _sse(
                        "progress",
                        {
                            "phase": "selecting_evidence",
                            "label": STREAM_PROGRESS_LABELS["selecting_evidence"],
                            "elapsed_ms": retrieval_ms,
                        },
                    )
                yield _sse("result", prepared.response.model_dump(mode="json"))
                if prepared.answer_skipped:
                    answer = SearchAnswer("", [], "skipped")
                else:
                    answer = SearchAnswer("", [], "no_answer", "empty_evidence")
                    resolved_project_id = _resolve_search_project_id(principal, prepared.sources)
                    stream_kwargs: dict[str, Any] = {
                        "llm": llm,
                        "sources": prepared.sources,
                        "principal": principal,
                        "session": None,
                    }
                    try:
                        sig = inspect.signature(stream_synthesize_search_answer)
                        has_varkw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        if has_varkw or "emit_progress" in sig.parameters:
                            stream_kwargs["emit_progress"] = progress_enabled
                        if has_varkw or "request_started_at" in sig.parameters:
                            stream_kwargs["request_started_at"] = t0
                        if has_varkw or "retrieval_ms" in sig.parameters:
                            stream_kwargs["retrieval_ms"] = retrieval_ms
                    except (TypeError, ValueError):
                        pass
                    with token_usage_scope(project_id=resolved_project_id, tenant_id=principal.tenant_id):
                        async for update in stream_synthesize_search_answer(
                            prepared.outcome.query,
                            prepared.outcome.sections,
                            **stream_kwargs,
                        ):
                            if update.kind == "progress":
                                el = getattr(update, "elapsed_ms", None)
                                if el is None:
                                    el = round((time.perf_counter() - t0) * 1000.0, 2)
                                if first_progress_ms is None:
                                    first_progress_ms = float(el)
                                yield _sse(
                                    "progress",
                                    {
                                        "phase": getattr(update, "phase", None) or "verifying_answer",
                                        "label": update.text,
                                        "elapsed_ms": el,
                                    },
                                )
                            elif update.kind == "delta":
                                if first_verified_answer_ms is None:
                                    first_verified_answer_ms = round(
                                        (time.perf_counter() - t0) * 1000.0, 2
                                    )
                                yield _sse(
                                    "summary.delta",
                                    {
                                        "delta": update.text,
                                        "verified": bool(getattr(update, "verified", True)),
                                        "verification_tier": (
                                            getattr(update, "verification_tier", None)
                                            or "post_verification_buffered"
                                        ),
                                    },
                                )
                            else:
                                upd_revoked = bool(
                                    getattr(update, "revoked_by_security_guard", False)
                                    or update.no_answer_reason == REVOKED_IN_FLIGHT_REASON
                                )
                                upd_disp = getattr(update, "answer_disposition", None) or (
                                    "pure_abstention"
                                    if (upd_revoked or update.status == "no_answer")
                                    else "answered"
                                )
                                answer = SearchAnswer(
                                    update.text,
                                    update.citations or [],
                                    update.status,
                                    update.no_answer_reason,
                                    degraded=bool(getattr(update, "degraded", False)),
                                    degraded_reason=getattr(update, "degraded_reason", None),
                                    answer_disposition=upd_disp,
                                    revoked_by_security_guard=upd_revoked,
                                    citation_repair=getattr(update, "citation_repair", None),
                                    timings=getattr(update, "timings", None),
                                )

                ans_timings = answer.timings or {}
                stream_timings = finalize_stream_timings(
                    retrieval_ms=retrieval_ms,
                    first_progress_ms=(
                        first_progress_ms
                        if first_progress_ms is not None
                        else ans_timings.get("first_progress_ms")
                    ),
                    first_raw_provider_token_ms=ans_timings.get("first_raw_provider_token_ms"),
                    first_verified_answer_ms=(
                        first_verified_answer_ms
                        if first_verified_answer_ms is not None
                        else ans_timings.get("first_verified_answer_ms")
                    ),
                    e2e_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    cancellation_ms=ans_timings.get("cancellation_ms"),
                )
                completed = await _complete_global_search(
                    session,
                    user,
                    body,
                    prepared,
                    answer,
                    timings=stream_timings,
                )
                completed = _with_token_usage_stats(completed, search_token_ledger)
                yield _sse("completed", completed.model_dump(mode="json"))
            except asyncio.CancelledError:
                # Client disconnect/new search cancellation must stop the upstream
                # model stream, not be reported as a failed search.
                raise
            except ApiError as error:
                log.warning("搜索流异常终止：%s", error.message)
                yield _sse("error", {"code": error.code, "message": error.message})
            except Exception as error:  # noqa: BLE001
                log.exception("搜索流未处理异常：%s", error)
                yield _sse(
                    "error",
                    {"code": ErrorCode.STREAM_ERROR, "message": "搜索生成意外中断"},
                )

    return EventSourceResponse(
        event_gen(),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _run_one_strategy(
    engine_manager: EngineManager,
    sources: list[Source],
    query: str,
    strategy: str,
    top_k: int | None,
    source_refs: dict[str, Source],
    principal: VerifiedPrincipal,
    partitioned_ids: set[str],
) -> EvalStrategyResultOut:
    """一次跑一个策略,任何失败都吸掉转成 error 字段,不让 gather 把整个对比搞崩。"""
    effective_top_k = plan_query(query, requested_top_k=top_k).retrieval_plan.cardinality.effective_n
    try:
        sections = []
        stats: dict[str, Any] = {}
        canonical_sources = [source for source in sources if source.id in partitioned_ids]
        legacy_sources = [source for source in sources if source.id not in partitioned_ids]
        if canonical_sources:
            return EvalStrategyResultOut(
                strategy=strategy,  # type: ignore[arg-type]
                sections=[],
                stats={"canonical_sources": len(canonical_sources)},
                error="Legacy search strategies cannot be compared for versioned Sources",
            )
        if legacy_sources:
            legacy = await retrieve_relevant_sections(
                engine_manager,
                legacy_sources,
                query,
                strategy=strategy,
                top_k=effective_top_k,
            )
            sections.extend(legacy.sections)
            stats["legacy"] = legacy.stats
    except Exception as error:  # noqa: BLE001
        log.warning("eval-compare 策略 %s 失败:%s", strategy, error)
        return EvalStrategyResultOut(
            strategy=strategy,  # type: ignore[arg-type]
            sections=[],
            stats={},
            error=getattr(error, "message", None) or str(error),
        )
    section_outputs: list[SectionOut] = []
    sections.sort(key=lambda section: section.score, reverse=True)
    for section in sections[:effective_top_k]:
        source = source_refs.get(section.source_config_id or "")
        if source is None:
            continue
        section_outputs.append(
            SectionOut(
                **{
                    **section.model_dump(),
                    "source_id": source.id if source else section.source_id,
                },
                source_name=source.name if source else None,
            )
        )
    return EvalStrategyResultOut(
        strategy=strategy,  # type: ignore[arg-type]
        sections=section_outputs,
        stats=stats,
    )


@global_router.post("/eval-compare", response_model=EvalCompareResponse)
async def eval_compare(
    body: EvalCompareRequest,
    _user: User = Depends(get_current_user),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
    engine_manager: EngineManager = Depends(get_engine_manager),
    llm: LLMClient = Depends(get_llm),
) -> EvalCompareResponse:
    """把同一 query 在多个策略下各跑一次,可选让 LLM pairwise 打分。

    - 策略里如包含当前 provider 不支持的能力,该策略结果会带 error,不影响其它策略。
    - Judge 只在 settings.eval_llm_judge_enabled 与 body.judge 同时为真且 LLM 已配置时生效。
    """
    # 去重同时保留客户端给的顺序。
    ordered_strategies: list[str] = []
    seen: set[str] = set()
    for strategy in body.strategies:
        if strategy not in seen:
            seen.add(strategy)
            ordered_strategies.append(strategy)
    if len(ordered_strategies) < 2:
        raise ValidationError("eval-compare 至少需要两个不同策略")

    sources = await search_source_candidates(
        session,
        principal=principal,
        requested_source_ids=body.source_ids,
    )
    await session.commit()  # 释放 DB 连接;检索阶段可能长跑

    source_refs = {source.sag_source_config_id: source for source in sources}
    partitioned_ids = await versioned_source_ids(session, [source.id for source in sources])
    query = normalize_text(body.query)
    if not sources:
        empty_results = [
            EvalStrategyResultOut(
                strategy=strategy,  # type: ignore[arg-type]
                sections=[],
                stats={"sources": 0},
            )
            for strategy in ordered_strategies
        ]
        return EvalCompareResponse(
            query=query,
            results=empty_results,
            judges=[],
            judge_enabled=False,
            judge_reason="没有可检索的信源",
        )

    results = await asyncio.gather(
        *(
            _run_one_strategy(
                engine_manager,
                sources,
                query,
                strategy,
                body.top_k,
                source_refs,
                principal,
                partitioned_ids,
            )
            for strategy in ordered_strategies
        )
    )

    # Pairwise judge:两两比,含 error 的一侧直接跳过。
    judge_enabled = bool(
        body.judge and settings.eval_llm_judge_enabled and llm.configured,
    )
    judge_reason: str | None = None
    if not judge_enabled:
        if not body.judge:
            judge_reason = "本次请求关闭了 judge"
        elif not settings.eval_llm_judge_enabled:
            judge_reason = "后台已关闭 eval_llm_judge_enabled"
        elif not llm.configured:
            judge_reason = "LLM 未配置,无法执行 judge"

    judges: list[EvalJudgeOut] = []
    if judge_enabled:
        raw_by_strategy = {
            result.strategy: result for result in results if result.error is None
        }
        pairs: list[tuple[str, str]] = []
        for a_index, a in enumerate(ordered_strategies):
            for b in ordered_strategies[a_index + 1 :]:
                if a in raw_by_strategy and b in raw_by_strategy:
                    pairs.append((a, b))

        async def one_pair(a: str, b: str) -> EvalJudgeOut | None:
            a_sections = [
                RetrievedSection(**section.model_dump())
                for section in raw_by_strategy[a].sections
            ]
            b_sections = [
                RetrievedSection(**section.model_dump())
                for section in raw_by_strategy[b].sections
            ]
            verdict = await judge_pairwise(
                llm,
                query,
                a,
                a_sections,
                b,
                b_sections,
            )
            if verdict is None:
                return None
            return EvalJudgeOut(
                a_strategy=a,  # type: ignore[arg-type]
                b_strategy=b,  # type: ignore[arg-type]
                winner=verdict.winner,
                reason=verdict.reason,
            )

        pair_verdicts = await asyncio.gather(*(one_pair(a, b) for a, b in pairs))
        judges = [verdict for verdict in pair_verdicts if verdict is not None]
        if pairs and not judges:
            judge_reason = "所有 pairwise judge 都失败,已回退空结果"

    return EvalCompareResponse(
        query=query,
        results=list(results),
        judges=judges,
        judge_enabled=judge_enabled,
        judge_reason=judge_reason,
    )
