"""TDD regression tests for P2 Step 2: Unified 1-call structured output decision router."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from sag_api.core.config import settings
from sag_api.core.token_usage import get_router_degraded_metrics, reset_runtime_token_usage


def _valid_router_payload(**overrides):
    base = {
        "coarse_intent": "KNOWLEDGE",
        "question_scope": "project",
        "memory_scope": "project_documents",
        "temporal_mode": "current_effective",
        "answer_shape": "fact_answer",
        "intent_flags": {
            "needs_retrieval": True,
            "needs_time": False,
            "needs_web": False,
            "needs_clarification": False,
            "is_pure_math_or_transform": False,
        },
        "domain": "technical",
        "confidence": 0.92,
        "reason_codes": ["PROJECT_POLICY_LOOKUP"],
        "order_mode": "relevance",
        "explicit_count": None,
        "target_unit": "passage",
        "is_catalog_query": False,
        "retrieval_mode_hint": "auto",
        "subqueries": [],
        "topic_slot_key": None,
        "hierarchy_bias": "none",
        "entities": [],
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_unified_router_calls_openai_compatible_chat_completions_with_json_schema(monkeypatch) -> None:
    from sag_api.services.decision_router import clear_decision_route_cache, route_query_async

    clear_decision_route_cache()
    reset_runtime_token_usage()

    captured_requests: list[tuple[str, dict]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), body))
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"message": {"content": json.dumps(_valid_router_payload())}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
        )

    monkeypatch.setattr(settings, "decision_provider", "openai_compatible")
    monkeypatch.setattr(settings, "decision_base_url", "https://router.example.com/v1")
    monkeypatch.setattr(settings, "decision_api_key", "router-test-key")
    monkeypatch.setattr(settings, "decision_model", "qwen-router-3b")
    monkeypatch.setattr(settings, "llm_structured_output_mode", "json_schema")

    decision = await route_query_async(
        "Chính sách bảo mật dịch vụ dự án là gì?",
        has_sources=True,
        http_transport=httpx.MockTransport(_handler),
    )

    assert len(captured_requests) == 1
    url, body = captured_requests[0]
    assert url == "https://router.example.com/v1/chat/completions"
    assert body["model"] == "qwen-router-3b"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert decision.degraded is False
    assert decision.degraded_reason is None
    assert decision.coarse_intent == "KNOWLEDGE"
    assert decision.question_scope == "project"
    assert decision.memory_scope == "project_documents"
    assert decision.intent_flags.needs_retrieval is True


@pytest.mark.asyncio
async def test_unified_router_supports_llm_provider_protocol(monkeypatch) -> None:
    from sag_api.services.decision_router import clear_decision_route_cache, route_query_async

    clear_decision_route_cache()
    monkeypatch.setattr(settings, "decision_provider", "llm")
    monkeypatch.setattr(settings, "llm_structured_output_mode", "json_object")

    payload = _valid_router_payload(
        coarse_intent="CHAT",
        question_scope="general",
        memory_scope="none",
        intent_flags={
            "needs_retrieval": False,
            "needs_time": False,
            "needs_web": False,
            "needs_clarification": False,
            "is_pure_math_or_transform": False,
        },
        confidence=0.95,
    )
    complete = AsyncMock(return_value=json.dumps(payload))
    llm = SimpleNamespace(configured=True, complete=complete)

    decision = await route_query_async("Xin chào!", llm_client=llm, use_cache=False)
    complete.assert_awaited_once()
    assert complete.await_args.kwargs.get("response_format") == {"type": "json_object"}
    assert decision.coarse_intent == "CHAT"
    assert decision.question_scope == "general"
    assert decision.intent_flags.needs_retrieval is False
    assert decision.degraded is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup_kind", "expected_reason_prefix"),
    [
        ("disabled", "decision_router_disabled"),
        ("missing_key", "decision_api_key_missing"),
        ("http_502", "decision_http_502"),
        ("timeout", "decision_timeout"),
        ("invalid_json", "decision_invalid_json"),
        ("invalid_schema", "decision_invalid_schema"),
    ],
)
async def test_unified_router_fails_closed_to_degraded_without_regex_or_silent_project(
    monkeypatch,
    caplog,
    setup_kind: str,
    expected_reason_prefix: str,
) -> None:
    from sag_api.services.decision_router import clear_decision_route_cache, route_query_async

    clear_decision_route_cache()
    reset_runtime_token_usage()

    transport = None
    if setup_kind == "disabled":
        monkeypatch.setattr(settings, "decision_provider", "disabled")
    elif setup_kind == "missing_key":
        monkeypatch.setattr(settings, "decision_provider", "siliconflow")
        monkeypatch.setattr(settings, "decision_api_key", None)
        monkeypatch.setattr(settings, "siliconflow_api_key", None)
    else:
        monkeypatch.setattr(settings, "decision_provider", "siliconflow")
        monkeypatch.setattr(settings, "decision_model", "Qwen/Qwen2.5-7B-Instruct")
        monkeypatch.setattr(settings, "siliconflow_api_key", "sf-key")

        def _handler(request: httpx.Request) -> httpx.Response:
            if setup_kind == "http_502":
                return httpx.Response(502, json={"error": "bad gateway"})
            if setup_kind == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if setup_kind == "invalid_json":
                return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"coarse_intent": "BOGUS"}'}}]},
            )

        transport = httpx.MockTransport(_handler)

    # Query has both doc cues and session cues; regex fallback MUST NOT run.
    with caplog.at_level("WARNING"):
        decision = await route_query_async(
            "Tài liệu quy định dịch vụ dự án là gì?",
            http_transport=transport,
            use_cache=False,
        )

    assert decision.degraded is True
    assert decision.degraded_reason == expected_reason_prefix
    assert decision.memory_scope == "hybrid_both"
    assert decision.question_scope == "unknown"
    assert decision.coarse_intent == "AMBIGUOUS"
    assert decision.intent_flags.needs_retrieval is True
    assert decision.answer_shape == "fact_answer"
    assert decision.confidence == 0.0
    assert decision.order_mode == "relevance"
    assert decision.is_catalog_query is False
    assert get_router_degraded_metrics().get(expected_reason_prefix, 0) >= 1
    assert any("degraded" in rec.message.lower() for rec in caplog.records)


def test_unified_router_removes_legacy_regex_helpers() -> None:
    import sag_api.services.decision_router as dr

    for removed in (
        "infer_ecce_routing_signals",
        "_fallback_route",
        "_FULL_AUDIT_RE",
        "_SESSION_CUE_RE",
        "_DOC_CUE_RE",
        "_LINEAGE_CUE_RE",
        "_TEMPORAL_TARGET_RE",
        "_EFFECTIVE_STATE_RE",
        "_PAST_ANCHOR_RE",
    ):
        assert not hasattr(dr, removed), f"Legacy symbol {removed} must be removed"


def _systemone_answers(**overrides):
    base = {
        "intent_type": {"type": "choice", "choice": "factual_lookup", "confidence": 0.91},
        "question_scope": {"type": "choice", "choice": "project", "confidence": 0.78},
        "memory_scope": {"type": "choice", "choice": "project_documents", "confidence": 0.82},
        "temporal_mode": {"type": "choice", "choice": "atemporal", "confidence": 0.80},
        "answer_shape": {"type": "choice", "choice": "fact_answer", "confidence": 0.85},
        "domain": {"type": "choice", "choice": "business_hr", "confidence": 0.72},
        "retrieval_mode_hint": {"type": "choice", "choice": "auto", "confidence": 0.65},
        "needs_time": {"type": "noul", "noul": 0.02},
        "needs_web": {"type": "noul", "noul": 0.05},
        "needs_clarification": {"type": "noul", "noul": 0.12},
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_siliconflow_kev4b_calls_systemone_endpoint_and_maps_decisions(monkeypatch) -> None:
    from sag_api.services.decision_router import clear_decision_route_cache, route_query_async

    clear_decision_route_cache()
    reset_runtime_token_usage()

    captured: list[tuple[str, dict]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), body))
        state = json.loads(body["state"]) if isinstance(body.get("state"), str) else body.get("state")
        q = state.get("query", "") if isinstance(state, dict) else str(state)
        if "Xin chào" in q:
            answers = _systemone_answers(
                intent_type={"type": "choice", "choice": "chit_chat", "confidence": 0.88},
                question_scope={"type": "choice", "choice": "general", "confidence": 0.81},
                memory_scope={"type": "choice", "choice": "none", "confidence": 0.90},
                domain={"type": "choice", "choice": "general", "confidence": 0.85},
            )
        else:
            answers = _systemone_answers(
                answer_shape={"type": "choice", "choice": "document_list", "confidence": 0.90},
                retrieval_mode_hint={"type": "choice", "choice": "global_topic", "confidence": 0.76},
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "answers": answers,
                "usage": {"input_tokens": 210, "output_tokens": 180},
            },
        )

    monkeypatch.setattr(settings, "decision_provider", "siliconflow")
    monkeypatch.setattr(settings, "decision_base_url", None)
    monkeypatch.setattr(settings, "decision_api_key", None)
    monkeypatch.setattr(settings, "siliconflow_base_url", "https://api.siliconflow.com/v1")
    monkeypatch.setattr(settings, "siliconflow_api_key", "sf-live-test-key")
    monkeypatch.setattr(settings, "decision_model", "Kev-4b")

    d_chat = await route_query_async(
        "Xin chào, bạn là ai?",
        has_sources=True,
        http_transport=httpx.MockTransport(_handler),
    )
    assert len(captured) == 1
    url, body = captured[0]
    assert url == "https://api.siliconflow.com/v1/systemone"
    assert body["model"] == "Kev-4b"
    assert isinstance(body["state"], str)
    assert "questions" in body and "intent_type" in body["questions"]
    assert d_chat.degraded is False
    assert d_chat.coarse_intent == "CHAT"
    assert d_chat.is_chitchat is True
    assert d_chat.question_scope == "general"
    assert d_chat.memory_scope == "none"
    assert d_chat.intent_flags.needs_retrieval is False
    assert d_chat.confidence >= 0.85

    d_list = await route_query_async(
        "Liệt kê tất cả các tài liệu trong dự án này",
        has_sources=True,
        http_transport=httpx.MockTransport(_handler),
    )
    assert d_list.degraded is False
    assert d_list.coarse_intent == "KNOWLEDGE"
    assert d_list.answer_shape == "document_list"
    assert d_list.target_unit == "document"
    assert d_list.is_catalog_query is True
    assert d_list.intent_flags.needs_retrieval is True

    # Reconcile contradictory independent SystemOne answers:
    # memory_scope="project_documents" + question_scope="general" -> question_scope="project".
    def _reconcile_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.siliconflow.com/v1/systemone"
        return httpx.Response(
            200,
            json={
                "model": "Kev-4b",
                "answers": {
                    "intent_type": {"choice": "factual_lookup", "confidence": 0.91},
                    "question_scope": {"choice": "general", "confidence": 0.62},
                    "memory_scope": {"choice": "project_documents", "confidence": 0.88},
                    "temporal_mode": {"choice": "atemporal", "confidence": 0.9},
                    "answer_shape": {"choice": "fact_answer", "confidence": 0.92},
                    "domain": {"choice": "business_hr", "confidence": 0.87},
                    "retrieval_mode_hint": {"choice": "auto", "confidence": 0.8},
                    "needs_time": {"noul": 0.03},
                    "needs_web": {"noul": 0.04},
                    "needs_clarification": {"noul": 0.05},
                },
            },
        )

    d_reconciled = await route_query_async(
        "Tài xế xe khách đe dọa tính mạng hành khách thì bị xử phạt hành chính mức nào?",
        has_sources=True,
        http_transport=httpx.MockTransport(_reconcile_handler),
    )
    assert d_reconciled.degraded is False
    assert d_reconciled.coarse_intent == "KNOWLEDGE"
    assert d_reconciled.memory_scope == "project_documents"
    assert d_reconciled.question_scope == "project"
    assert d_reconciled.intent_flags.needs_retrieval is True

    # Also reconcile contradictory (question_scope="application", memory_scope="project_documents")
    # when a business/system-spec query mentions "hệ thống" or "service".
    def _reconcile_app_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.siliconflow.com/v1/systemone"
        return httpx.Response(
            200,
            json={
                "model": "Kev-4b",
                "answers": {
                    "intent_type": {"choice": "complex_reasoning", "confidence": 0.68},
                    "question_scope": {"choice": "application", "confidence": 0.59},
                    "memory_scope": {"choice": "project_documents", "confidence": 0.85},
                    "temporal_mode": {"choice": "atemporal", "confidence": 0.8},
                    "answer_shape": {"choice": "fact_answer", "confidence": 0.85},
                    "domain": {"choice": "technical", "confidence": 0.88},
                    "retrieval_mode_hint": {"choice": "multi_hop", "confidence": 0.72},
                    "needs_time": {"noul": 0.02},
                    "needs_web": {"noul": 0.03},
                    "needs_clarification": {"noul": 0.04},
                },
            },
        )

    d_reconciled_app = await route_query_async(
        "Hệ thống xử lý thế nào khi Trưởng phòng A tự duyệt đơn nghỉ phép?",
        has_sources=True,
        http_transport=httpx.MockTransport(_reconcile_app_handler),
    )
    assert d_reconciled_app.degraded is False
    assert d_reconciled_app.question_scope == "project"
    assert d_reconciled_app.memory_scope == "project_documents"
    assert d_reconciled_app.retrieval_mode_hint == "multi_hop"
    assert d_reconciled_app.intent_flags.needs_retrieval is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup_kind", "expected_reason"),
    [
        ("http_400", "decision_http_400"),
        ("timeout", "decision_timeout"),
        ("invalid_json", "decision_invalid_json"),
        ("missing_answers", "decision_invalid_schema"),
        ("invalid_choice", "decision_invalid_schema"),
    ],
)
async def test_siliconflow_systemone_fails_closed_to_degraded(
    monkeypatch,
    setup_kind: str,
    expected_reason: str,
) -> None:
    from sag_api.services.decision_router import clear_decision_route_cache, route_query_async

    clear_decision_route_cache()
    reset_runtime_token_usage()

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.siliconflow.com/v1/systemone"
        if setup_kind == "http_400":
            return httpx.Response(400, json={"code": 20012, "message": "bad request"})
        if setup_kind == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if setup_kind == "invalid_json":
            return httpx.Response(200, text="<html>not json</html>")
        if setup_kind == "missing_answers":
            return httpx.Response(200, json={"model": "Kev-4b"})
        return httpx.Response(
            200,
            json={"model": "Kev-4b", "answers": {"intent_type": {"type": "choice", "choice": "BOGUS"}}},
        )

    monkeypatch.setattr(settings, "decision_provider", "siliconflow")
    monkeypatch.setattr(settings, "decision_base_url", None)
    monkeypatch.setattr(settings, "decision_api_key", None)
    monkeypatch.setattr(settings, "siliconflow_base_url", "https://api.siliconflow.com/v1")
    monkeypatch.setattr(settings, "siliconflow_api_key", "sf-live-test-key")
    monkeypatch.setattr(settings, "decision_model", "Kev-4b")

    decision = await route_query_async(
        "Chính sách nghỉ phép là gì?",
        http_transport=httpx.MockTransport(_handler),
        use_cache=False,
    )
    assert decision.degraded is True
    assert decision.degraded_reason == expected_reason
    assert decision.coarse_intent == "AMBIGUOUS"
    assert decision.question_scope == "unknown"
    assert decision.intent_flags.needs_retrieval is True
