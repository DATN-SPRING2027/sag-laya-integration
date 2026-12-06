"""Host-side proposal confirmation classifier and execution gate.

Confirmation is ALWAYS detected by the host from the literal next user message;
no `confirm` tool is ever exposed to the LLM so indirect prompt injection cannot
self-confirm staged operational writes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from sag_api.core.logging import get_logger
from sag_api.db.models import Message
from sag_api.enums import MessageRole
from sag_api.tools.operational_ipc import OperationalIpcClient, OperationalIpcError

log = get_logger("codemode.confirmation")

ConfirmationIntent = Literal["confirm", "cancel", "other"]
ProposalTurnAction = Literal["committed", "expired", "cancelled", "superseded", "failed"]

_MAX_CONFIRMATION_REPLY_CHARS = 64

_SPOKEN_PARTICLE_PREFIX = r"(?:(?:ừm?|ờ|à|vâng|dạ|rồi)\s*,?\s*)*"

_CONFIRM_EXACT_RE = re.compile(
    r"^"
    + _SPOKEN_PARTICLE_PREFIX
    + r"(?:"
    r"xác\s+nhận|đồng\s+ý|chốt|duyệt|làm\s+đi|thực\s+hiện(?:\s+đi)?|tiếp\s+tục(?:\s+đi)?|"
    r"ok(?:ay|e)?(?:\s+(?:làm\s+đi|thực\s+hiện|đồng\s+ý|xác\s+nhận|nhé|nha|ạ))?|"
    r"đồng\s+ý\s*,?\s*(?:làm\s+đi|thực\s+hiện|xác\s+nhận)|"
    r"xác\s+nhận\s*,?\s*(?:làm\s+đi|thực\s+hiện|đồng\s+ý)|"
    r"confirm(?:ed)?|yes(?:\s*,?\s*(?:please|confirm|proceed|go\s+ahead|do\s+it))?|"
    r"proceed|go\s+ahead|do\s+it|approve(?:d)?"
    r")(?:\s+(?:nhé|nha|ạ|đi|đâu|giúp\s+tôi|giúp\s+mình|please))*[\s!.,?]*$",
    re.IGNORECASE,
)

_CANCEL_EXACT_RE = re.compile(
    r"^"
    + _SPOKEN_PARTICLE_PREFIX
    + r"(?:"
    r"hủy|huỷ|hủy\s+bỏ|huỷ\s+bỏ|không(?:\s+đồng\s+ý|\s+làm(?:\s+đâu)?|\s+thực\s+hiện|\s*,?\s*(?:hủy|huỷ|bỏ\s+qua|thôi))?|"
    r"thôi(?:\s*,?\s*(?:hủy|huỷ|hủy\s+bỏ|huỷ\s+bỏ|bỏ\s+qua|không\s+làm|dừng(?:\s+lại)?))?|bỏ\s+qua|dừng(?:\s+lại)?|"
    r"cancel|abort|no(?:\s*,?\s*(?:thanks|cancel|stop))?|stop|reject|never\s*mind"
    r")(?:\s+(?:nhé|nha|ạ|đi|đâu|please))*[\s!.,?]*$",
    re.IGNORECASE,
)


def classify_confirmation_reply(user_message: str) -> ConfirmationIntent:
    """Classify the literal latest user turn strictly as confirm | cancel | other."""
    cleaned = re.sub(r"\s+", " ", (user_message or "").strip())
    if not cleaned or len(cleaned) > _MAX_CONFIRMATION_REPLY_CHARS:
        return "other"
    if _CANCEL_EXACT_RE.fullmatch(cleaned):
        return "cancel"
    if _CONFIRM_EXACT_RE.fullmatch(cleaned):
        return "confirm"
    return "other"


def extract_pending_proposal_from_steps(steps: Sequence[Any] | None) -> dict[str, Any] | None:
    """Extract an unclosed pending operational_proposal record from assistant message steps."""
    if not steps:
        return None
    pending: dict[str, Any] | None = None
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        if step.get("kind") != "operational_proposal":
            continue
        status = str(step.get("status") or "").strip().lower()
        if status == "pending" and step.get("proposal_id"):
            pending = dict(step)
        elif status in {"committed", "cancelled", "expired", "superseded", "failed"}:
            if pending is None or step.get("proposal_id") == pending.get("proposal_id"):
                pending = None
    return pending


def _is_expired(expires_at_raw: str | None) -> bool:
    if not expires_at_raw:
        return False
    try:
        iso = str(expires_at_raw).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return datetime.now(UTC) >= dt
    except ValueError:
        return False


async def find_latest_pending_proposal(
    session_factory: async_sessionmaker, thread_id: str | None
) -> dict[str, Any] | None:
    """Inspect the latest assistant message in `thread_id` for a pending operational proposal."""
    if not thread_id:
        return None
    try:
        async with session_factory() as session:
            stmt = (
                select(Message)
                .where(Message.thread_id == thread_id, Message.role == MessageRole.ASSISTANT)
                .order_by(desc(Message.created_at), desc(Message.id))
                .limit(1)
            )
            result = await session.execute(stmt)
            msg = result.scalar_one_or_none()
            if msg is None:
                return None
            return extract_pending_proposal_from_steps(getattr(msg, "steps", None))
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not inspect pending proposals for thread %s: %s", thread_id, exc)
        return None


@dataclass(frozen=True, slots=True)
class ProposalTurnDecision:
    action: ProposalTurnAction
    proposal_id: str
    summary: str = ""
    already_committed: bool = False
    results: list[dict[str, Any]] | None = None
    error_code: str | None = None
    error_message: str | None = None


async def resolve_pending_proposal_turn(
    *,
    user_query: str,
    pending: Mapping[str, Any],
    cap: str | None,
    ipc_client: OperationalIpcClient | None,
) -> ProposalTurnDecision:
    """Evaluate user reply against a pending proposal and commit via IPC only on explicit confirmation."""
    proposal_id = str(pending.get("proposal_id") or "")
    summary = str(pending.get("summary") or "")
    intent = classify_confirmation_reply(user_query)

    if intent == "cancel":
        if cap and ipc_client is not None and proposal_id:
            cancel_fn = getattr(ipc_client, "cancel_proposal", None)
            if callable(cancel_fn):
                try:
                    await cancel_fn(cap=cap, proposal_id=proposal_id, depth=0)
                except OperationalIpcError as exc:
                    if exc.code in {"PROPOSAL_EXPIRED", "PROPOSAL_NOT_FOUND", "PROPOSAL_CANCELLED"}:
                        pass
                    elif exc.code == "PROPOSAL_ALREADY_COMMITTED":
                        return ProposalTurnDecision(
                            action="failed",
                            proposal_id=proposal_id,
                            summary=summary,
                            error_code=exc.code,
                            error_message=exc.message,
                        )
                    else:
                        return ProposalTurnDecision(
                            action="failed",
                            proposal_id=proposal_id,
                            summary=summary,
                            error_code=exc.code,
                            error_message=exc.message,
                        )
        return ProposalTurnDecision(action="cancelled", proposal_id=proposal_id, summary=summary)
    if intent == "other":
        return ProposalTurnDecision(action="superseded", proposal_id=proposal_id, summary=summary)

    # Explicit confirmation received from literal user message.
    if _is_expired(pending.get("expires_at")):
        return ProposalTurnDecision(action="expired", proposal_id=proposal_id, summary=summary)

    if not cap or ipc_client is None:
        return ProposalTurnDecision(
            action="failed",
            proposal_id=proposal_id,
            summary=summary,
            error_code="OPERATIONAL_IPC_UNAVAILABLE",
            error_message="Không thể kết nối máy chủ vận hành để thực thi đề xuất.",
        )

    raw_patched = pending.get("patched_writes")
    writes_override = (
        [dict(w) for w in raw_patched if isinstance(w, Mapping)]
        if isinstance(raw_patched, list) and raw_patched
        else None
    )
    try:
        commit_kwargs: dict[str, Any] = {"cap": cap, "proposal_id": proposal_id, "depth": 0}
        if writes_override is not None:
            commit_kwargs["writes_override"] = writes_override
        resp = await ipc_client.commit_proposal(**commit_kwargs)
    except OperationalIpcError as exc:
        if exc.code == "PROPOSAL_CANCELLED":
            return ProposalTurnDecision(
                action="cancelled",
                proposal_id=proposal_id,
                summary=summary,
                error_code=exc.code,
                error_message=exc.message,
            )
        if exc.code in {"PROPOSAL_EXPIRED", "PROPOSAL_NOT_FOUND"}:
            return ProposalTurnDecision(
                action="expired",
                proposal_id=proposal_id,
                summary=summary,
                error_code=exc.code,
                error_message=exc.message,
            )
        return ProposalTurnDecision(
            action="failed",
            proposal_id=proposal_id,
            summary=summary,
            error_code=exc.code,
            error_message=exc.message,
        )

    raw_results = resp.get("results")
    return ProposalTurnDecision(
        action="committed",
        proposal_id=proposal_id,
        summary=summary,
        already_committed=bool(resp.get("already_committed", False)),
        results=list(raw_results) if isinstance(raw_results, list) else [],
    )
