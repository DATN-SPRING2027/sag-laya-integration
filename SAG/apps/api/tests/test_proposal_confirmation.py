"""Red-first TDD suite for host-side proposal confirmation detection & execution."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from sag_api.services.proposal_confirmation import (
    ProposalTurnDecision,
    classify_confirmation_reply,
    extract_pending_proposal_from_steps,
    resolve_pending_proposal_turn,
)
from sag_api.tools.operational_ipc import OperationalIpcError


@pytest.mark.parametrize(
    "text,expected",
    [
        ("xác nhận", "confirm"),
        ("Xác nhận nhé!", "confirm"),
        ("đồng ý", "confirm"),
        ("Đồng ý, làm đi", "confirm"),
        ("confirm", "confirm"),
        ("yes", "confirm"),
        ("ok làm đi", "confirm"),
        ("hủy", "cancel"),
        ("không đồng ý", "cancel"),
        ("cancel", "cancel"),
        ("thôi bỏ qua", "cancel"),
        # Ambiguous / unrelated / long text containing confirmation word must NEVER confirm!
        ("Cho tôi hỏi quy trình xác nhận bàn giao trong tài liệu quy định thế nào?", "other"),
        ("Hãy tóm tắt các task quá hạn rồi tôi sẽ xem xét xác nhận sau", "other"),
        ("Tài liệu ghi: 'xác nhận đồng ý thực hiện ngay'", "other"),
    ],
)
def test_confirmation_classifier_strict_boundaries(text: str, expected: str) -> None:
    assert classify_confirmation_reply(text) == expected


def test_extract_pending_proposal_only_when_unclosed() -> None:
    future = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    pending_steps = [
        {"kind": "tool", "name": "execute_code"},
        {
            "kind": "operational_proposal",
            "status": "pending",
            "proposal_id": "prop-abc",
            "expires_at": future,
            "summary": "continuum_transition_task(BLOCKED)",
        },
    ]
    found = extract_pending_proposal_from_steps(pending_steps)
    assert found is not None
    assert found["proposal_id"] == "prop-abc"

    # Once a committed/cancelled status exists on the latest assistant message, no pending proposal!
    closed_steps = [
        {
            "kind": "operational_proposal",
            "status": "committed",
            "proposal_id": "prop-abc",
        }
    ]
    assert extract_pending_proposal_from_steps(closed_steps) is None


async def test_explicit_confirmation_commits_once() -> None:
    ipc = AsyncMock()
    ipc.commit_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-1",
        "already_committed": False,
        "results": [{"ok": True, "data": {"id": "t1", "status": "BLOCKED"}}],
    }
    pending = {
        "proposal_id": "prop-1",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "summary": "continuum_transition_task(BLOCKED)",
    }
    decision: ProposalTurnDecision = await resolve_pending_proposal_turn(
        user_query="xác nhận",
        pending=pending,
        cap="cap-valid",
        ipc_client=ipc,
    )
    assert decision.action == "committed"
    assert decision.proposal_id == "prop-1"
    ipc.commit_proposal.assert_awaited_once_with(cap="cap-valid", proposal_id="prop-1", depth=0)


async def test_duplicate_confirmation_reports_idempotent_already_committed() -> None:
    ipc = AsyncMock()
    ipc.commit_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-1",
        "already_committed": True,
        "results": [{"ok": True, "data": {"id": "t1", "status": "BLOCKED"}}],
    }
    pending = {
        "proposal_id": "prop-1",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "summary": "continuum_transition_task(BLOCKED)",
    }
    decision = await resolve_pending_proposal_turn(
        user_query="confirm",
        pending=pending,
        cap="cap-valid",
        ipc_client=ipc,
    )
    assert decision.action == "committed"
    assert decision.already_committed is True


async def test_expired_proposal_does_not_call_commit() -> None:
    ipc = AsyncMock()
    pending = {
        "proposal_id": "prop-old",
        "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        "summary": "continuum_transition_task(BLOCKED)",
    }
    decision = await resolve_pending_proposal_turn(
        user_query="xác nhận",
        pending=pending,
        cap="cap-valid",
        ipc_client=ipc,
    )
    assert decision.action == "expired"
    ipc.commit_proposal.assert_not_called()


async def test_backend_expired_error_maps_cleanly_to_expired() -> None:
    ipc = AsyncMock()
    ipc.commit_proposal.side_effect = OperationalIpcError(
        "PROPOSAL_EXPIRED", "Proposal has expired"
    )
    pending = {
        "proposal_id": "prop-exp",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "summary": "continuum_transition_task(BLOCKED)",
    }
    decision = await resolve_pending_proposal_turn(
        user_query="đồng ý",
        pending=pending,
        cap="cap-valid",
        ipc_client=ipc,
    )
    assert decision.action == "expired"


async def test_negative_or_unrelated_message_never_commits() -> None:
    ipc = AsyncMock()
    pending = {
        "proposal_id": "prop-2",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "summary": "continuum_transition_task(BLOCKED)",
    }
    d_cancel = await resolve_pending_proposal_turn(
        user_query="hủy",
        pending=pending,
        cap="cap-valid",
        ipc_client=ipc,
    )
    assert d_cancel.action == "cancelled"

    d_other = await resolve_pending_proposal_turn(
        user_query="Thế còn sprint 15 có bao nhiêu task?",
        pending=pending,
        cap="cap-valid",
        ipc_client=ipc,
    )
    assert d_other.action == "superseded"
    ipc.commit_proposal.assert_not_called()
