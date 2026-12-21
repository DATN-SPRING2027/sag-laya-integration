"""Cognitive Meeting Attention & Floor-Control Brain for Continuum Meet AI v2.

Replaces brittle wake-word regexes, colleague-addressing string heuristics, and rigid
follow-up timers with a fast, low-token structured LLM semantic classifier paired with
strict deterministic safety invariants:
  - Fail-closed to HUMAN_TO_HUMAN on low confidence (< threshold), timeout, or SILENT_SCRIBE.
  - Strict Anti-Hijack invariant: only the proposal owner may CONFIRM_PROPOSAL / CANCEL_PROPOSAL.
  - Explicit Push-to-Talk bypasses ambiguity cleanly (0ms).
  - Supports Semantic End-of-Turn (WAIT_INCOMPLETE), Interrupt/Resume (RESUME_AI),
    multimodal room signals (meeting chat, screen sharer, multi-speaker overlap), and 4 Presence Modes.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sag_api.core.logging import get_logger
from sag_api.core.token_usage import token_usage_scope
from sag_api.generation.json_parser import decode_json_values

log = get_logger("cortex.meeting_attention")

PresenceMode = Literal[
    "ACTIVE_COHOST",
    "ON_DEMAND_MENTION",
    "SILENT_SCRIBE",
    "PUSH_TO_TALK",
]
AttentionAction = Literal[
    "ADDRESS_AI",
    "WAIT_INCOMPLETE",
    "HUMAN_TO_HUMAN",
    "STOP_AI",
    "RESUME_AI",
    "CONFIRM_PROPOSAL",
    "CANCEL_PROPOSAL",
]
SpeechMode = Literal["brief", "deep", "visual_only"]
AiLiveState = Literal["IDLE", "SPEAKING", "RECENTLY_REPLIED", "INTERRUPTED"]


class DialogueTurnContext(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speaker_name: str = Field(default="Participant", max_length=120)
    text: str = Field(..., min_length=1, max_length=800)
    source: Literal["voice", "chat", "ai"] = "voice"
    overlapped_with: list[str] = Field(default_factory=list, max_length=8)


class MeetingAttentionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    presence_mode: PresenceMode = "ACTIVE_COHOST"
    room_mode: Literal["solo", "group"] = "group"
    meeting_title: str | None = Field(default=None, max_length=200)
    participants: list[str] = Field(default_factory=list, max_length=50)
    active_screen_sharer: str | None = Field(default=None, max_length=120)
    ai_state: AiLiveState = "IDLE"
    seconds_since_last_reply: float | None = Field(default=None, ge=0.0)
    last_addressed_speaker: str | None = Field(default=None, max_length=120)
    has_pending_proposal: bool = False
    proposal_owner_id: str | None = Field(default=None, max_length=64)
    proposal_owner_name: str | None = Field(default=None, max_length=120)
    proposal_summary: str | None = Field(default=None, max_length=300)
    recent_dialogue: list[DialogueTurnContext] = Field(default_factory=list, max_length=10)
    pending_buffer: str | None = Field(default=None, max_length=800)
    speaker_id: str = Field(..., min_length=1, max_length=64)
    speaker_name: str = Field(default="Participant", max_length=120)
    current_utterance: str = Field(..., min_length=1, max_length=1500)
    overlapped_with: list[str] = Field(default_factory=list, max_length=8)
    stt_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    is_push_to_talk: bool = False


class _LlmAttentionPayload(BaseModel):
    action: AttentionAction = "HUMAN_TO_HUMAN"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    resolved_query: str = ""
    speech_mode: SpeechMode = "brief"
    needs_clarification: bool = False
    reason: str = ""


class MeetingAttentionDecision(BaseModel):
    action: AttentionAction
    confidence: float = Field(ge=0.0, le=1.0)
    resolved_query: str = ""
    speech_mode: SpeechMode = "brief"
    needs_clarification: bool = False
    reason: str = ""
    degraded: bool = False
    latency_ms: int = 0


_ATTENTION_SYSTEM_PROMPT = """You are the Meeting Floor-Control & Attention Brain for Javis (Continuum AI project assistant) in a live Vietnamese/English work meeting.
Decide whether the speaker's latest utterance is addressed to Javis, incomplete, a stop/resume/proposal command, or a human-to-human conversation that Javis MUST stay silent on.

Return ONLY compact JSON matching:
{
  "action": "ADDRESS_AI" | "WAIT_INCOMPLETE" | "HUMAN_TO_HUMAN" | "STOP_AI" | "RESUME_AI" | "CONFIRM_PROPOSAL" | "CANCEL_PROPOSAL",
  "confidence": 0.0..1.0,
  "resolved_query": "<standalone resolved request for Javis if ADDRESS_AI, else empty string>",
  "speech_mode": "brief" | "deep" | "visual_only",
  "needs_clarification": false,
  "reason": "<brief 1-line rationale>"
}

Decision principles (NO brittle keyword matching — use conversational pragmatics):
1. HUMAN_TO_HUMAN (default whenever uncertain!):
   - Talking to another participant by name/pronoun, asking the team ("mọi người thấy sao?"), debating while overlapping another human speaker, muttering aloud, or talking ABOUT Javis in 3rd person ("con Jarvis hôm qua chạy chậm", "để lát hỏi Javis").
   - In presence_mode="ON_DEMAND_MENTION", return HUMAN_TO_HUMAN unless the speaker clearly invokes Javis/AI directly (even with minor phonetic STT drift like "Jarvis/Javis/trợ lý AI") OR issues STOP_AI / CONFIRM_PROPOSAL / CANCEL_PROPOSAL.
   - Even in room_mode="solo", thinking aloud or testing mic without a request for Javis is HUMAN_TO_HUMAN.
2. ADDRESS_AI:
   - Direct address to Javis/AI (in Vietnamese or English, tolerating minor STT phonetic variants naturally), OR in presence_mode="ACTIVE_COHOST" a clear project data/document/summary/task request directed at the assistant (e.g. following up on Javis's recent turn or referencing a link just shared in chat).
   - Rewrite `resolved_query` into a clean standalone query resolving pronouns ("cái đó", "link vừa gửi", "task vừa nãy", "màn hình đang share") using recent_dialogue/chat/screen_sharer context.
   - Choose `speech_mode`: "brief" (default), "deep" (speaker asks for deep analysis/explanation), or "visual_only" (speaker asks to only show/pin on screen without speaking).
   - Set `needs_clarification: true` ONLY if the utterance is clearly addressed to Javis AND critically garbled (low stt_confidence) or too ambiguous to execute safely.
3. WAIT_INCOMPLETE:
   - The speaker clearly started addressing Javis (or is continuing a pending_buffer addressed to Javis) but paused mid-thought before finishing the request (e.g. "Javis ơi, em xem giúp anh...", "Nhờ trợ lý kiểm tra...").
4. STOP_AI:
   - Speaker tells Javis to stop/pause/be quiet while ai_state is SPEAKING or RECENTLY_REPLIED.
5. RESUME_AI:
   - ONLY when ai_state is INTERRUPTED and speaker asks Javis to continue ("ừ nói tiếp đi", "đọc nốt phần cuối", "tóm lại ý chính thôi").
6. CONFIRM_PROPOSAL / CANCEL_PROPOSAL:
   - ONLY when has_pending_proposal is true AND speaker is the proposal owner clearly confirming ("đồng ý / xác nhận / tạo đi") or cancelling ("hủy / thôi đừng tạo").
"""


def _format_attention_user_prompt(inp: MeetingAttentionInput) -> str:
    lines: list[str] = [
        f"presence_mode: {inp.presence_mode}",
        f"room_mode: {inp.room_mode}",
        f"meeting_title: {inp.meeting_title or '(untitled)'}",
        f"participants: {', '.join(inp.participants[:25]) or '(unknown)'}",
        f"active_screen_sharer: {inp.active_screen_sharer or 'none'}",
        f"ai_state: {inp.ai_state}"
        + (
            f" (seconds_since_last_reply={inp.seconds_since_last_reply:.1f}s, last_addressed_speaker={inp.last_addressed_speaker or 'unknown'})"
            if inp.seconds_since_last_reply is not None
            else ""
        ),
    ]
    if inp.has_pending_proposal:
        lines.append(
            f"pending_proposal: owner={inp.proposal_owner_name or inp.proposal_owner_id} "
            f"(owner_id={inp.proposal_owner_id}), summary={inp.proposal_summary or ''}"
        )
    if inp.recent_dialogue:
        lines.append("recent_dialogue:")
        for item in inp.recent_dialogue[-8:]:
            tag = f"[{item.source}]" if item.source != "voice" else ""
            ov = f" (overlapped_with={','.join(item.overlapped_with)})" if item.overlapped_with else ""
            lines.append(f"  - {tag}{item.speaker_name}{ov}: {item.text}")
    if inp.pending_buffer:
        lines.append(f"pending_buffer_from_same_speaker: {inp.pending_buffer}")
    conf_str = f", stt_confidence={inp.stt_confidence:.2f}" if inp.stt_confidence is not None else ""
    ov_cur = f", overlapped_with={','.join(inp.overlapped_with)}" if inp.overlapped_with else ""
    lines.append(
        f"current_utterance (speaker={inp.speaker_name}, speaker_id={inp.speaker_id}{conf_str}{ov_cur}): "
        f"{inp.current_utterance}"
    )
    return "\n".join(lines)


def _apply_deterministic_safety_gates(
    inp: MeetingAttentionInput,
    raw: _LlmAttentionPayload,
    *,
    min_confidence_cohost: float = 0.72,
    min_confidence_mention: float = 0.80,
) -> MeetingAttentionDecision:
    """Enforce fail-closed anti-interruption & anti-hijack invariants over LLM classification."""
    action: AttentionAction = raw.action
    confidence = max(0.0, min(1.0, float(raw.confidence)))
    resolved_query = (raw.resolved_query or "").strip()
    speech_mode: SpeechMode = raw.speech_mode
    needs_clarification = bool(raw.needs_clarification)
    reason = (raw.reason or "").strip()

    # 1. Anti-hijack proposal invariant (strictly deterministic)
    if action in {"CONFIRM_PROPOSAL", "CANCEL_PROPOSAL"}:
        if not inp.has_pending_proposal:
            return MeetingAttentionDecision(
                action="HUMAN_TO_HUMAN",
                confidence=confidence,
                reason="no_active_proposal",
            )
        if inp.proposal_owner_id and inp.speaker_id.lower() != inp.proposal_owner_id.lower():
            return MeetingAttentionDecision(
                action="HUMAN_TO_HUMAN",
                confidence=confidence,
                reason="proposal_owner_mismatch_anti_hijack",
            )
        return MeetingAttentionDecision(
            action=action,
            confidence=confidence,
            reason=reason or "proposal_owner_verified",
        )

    # 2. Resume invariant: only valid when an interrupted turn actually exists
    if action == "RESUME_AI" and inp.ai_state != "INTERRUPTED":
        return MeetingAttentionDecision(
            action="HUMAN_TO_HUMAN",
            confidence=confidence,
            reason="no_interrupted_turn_to_resume",
        )

    # 3. Fail-closed anti-interruption confidence threshold
    if action == "ADDRESS_AI":
        threshold = (
            min_confidence_mention
            if inp.presence_mode == "ON_DEMAND_MENTION"
            else min_confidence_cohost
        )
        if confidence < threshold:
            return MeetingAttentionDecision(
                action="HUMAN_TO_HUMAN",
                confidence=confidence,
                reason=f"below_confidence_threshold({confidence:.2f}<{threshold:.2f})",
            )
        if not resolved_query:
            combined = " ".join(
                p for p in [inp.pending_buffer or "", inp.current_utterance] if p.strip()
            ).strip()
            resolved_query = combined
        # Flag clarification when STT confidence is critically low on an addressed turn
        if inp.stt_confidence is not None and inp.stt_confidence < 0.42:
            needs_clarification = True
        return MeetingAttentionDecision(
            action="ADDRESS_AI",
            confidence=confidence,
            resolved_query=resolved_query[:2000],
            speech_mode=speech_mode,
            needs_clarification=needs_clarification,
            reason=reason,
        )

    if action == "WAIT_INCOMPLETE":
        if confidence < 0.55:
            return MeetingAttentionDecision(
                action="HUMAN_TO_HUMAN",
                confidence=confidence,
                reason="low_confidence_incomplete_ignored",
            )
        return MeetingAttentionDecision(
            action="WAIT_INCOMPLETE",
            confidence=confidence,
            resolved_query=resolved_query[:2000],
            speech_mode=speech_mode,
            reason=reason,
        )

    return MeetingAttentionDecision(
        action=action,
        confidence=confidence,
        resolved_query="",
        speech_mode=speech_mode,
        needs_clarification=False,
        reason=reason,
    )


async def evaluate_meeting_turn(
    llm: Any,
    inp: MeetingAttentionInput,
    *,
    timeout_seconds: float = 7.5,
    min_confidence_cohost: float = 0.72,
    min_confidence_mention: float = 0.80,
) -> MeetingAttentionDecision:
    """Evaluate a live meeting utterance with deterministic Stage 0 guards + fast LLM Attention Brain."""
    t0 = time.perf_counter()
    utterance = inp.current_utterance.strip()
    if not utterance:
        return MeetingAttentionDecision(
            action="HUMAN_TO_HUMAN",
            confidence=1.0,
            reason="empty_utterance",
            latency_ms=0,
        )

    # Stage 0a: SILENT_SCRIBE never speaks aloud (unless explicit Push-to-Talk override is not used)
    if inp.presence_mode == "SILENT_SCRIBE" and not inp.is_push_to_talk:
        return MeetingAttentionDecision(
            action="HUMAN_TO_HUMAN",
            confidence=1.0,
            reason="silent_scribe_mode",
            latency_ms=0,
        )

    # Stage 0b: Explicit Push-to-Talk bypasses ambiguity completely (0ms)
    if inp.is_push_to_talk:
        combined = " ".join(
            p for p in [(inp.pending_buffer or "").strip(), utterance] if p
        ).strip()
        return MeetingAttentionDecision(
            action="ADDRESS_AI",
            confidence=1.0,
            resolved_query=combined[:2000],
            speech_mode="brief",
            needs_clarification=bool(inp.stt_confidence is not None and inp.stt_confidence < 0.40),
            reason="explicit_push_to_talk",
            latency_ms=0,
        )

    # Stage 0c: PUSH_TO_TALK room mode stays silent on ambient open-mic speech
    if inp.presence_mode == "PUSH_TO_TALK":
        return MeetingAttentionDecision(
            action="HUMAN_TO_HUMAN",
            confidence=1.0,
            reason="push_to_talk_mode_requires_ptt",
            latency_ms=0,
        )

    messages: Sequence[dict[str, str]] = [
        {"role": "system", "content": _ATTENTION_SYSTEM_PROMPT},
        {"role": "user", "content": _format_attention_user_prompt(inp)},
    ]

    try:
        with token_usage_scope(component="meeting_attention"):
            complete_opts = getattr(llm, "complete_with_options", None)
            if callable(complete_opts):
                raw_text = await asyncio.wait_for(
                    complete_opts(
                        messages,
                        temperature=0.0,
                        max_tokens=160,
                        enable_thinking=False,
                    ),
                    timeout=timeout_seconds,
                )
            else:
                raw_text = await asyncio.wait_for(
                    llm.complete(messages, temperature=0.0, max_tokens=160),
                    timeout=timeout_seconds,
                )
        decoded_vals = decode_json_values(str(raw_text or ""))
        parsed_obj = next((v for v in decoded_vals if isinstance(v, dict)), None)
        if not isinstance(parsed_obj, dict):
            parsed_obj = json.loads(str(raw_text or "{}"))
        payload = _LlmAttentionPayload.model_validate(parsed_obj)
        decision = _apply_deterministic_safety_gates(
            inp,
            payload,
            min_confidence_cohost=min_confidence_cohost,
            min_confidence_mention=min_confidence_mention,
        )
        decision.latency_ms = round((time.perf_counter() - t0) * 1000)
        return decision
    except (TimeoutError, ValidationError, ValueError, KeyError, Exception) as exc:  # noqa: BLE001
        elapsed = round((time.perf_counter() - t0) * 1000)
        log.warning(
            "MeetingAttentionBrain fail-closed to silence (%s, %dms)",
            type(exc).__name__,
            elapsed,
        )
        return MeetingAttentionDecision(
            action="HUMAN_TO_HUMAN",
            confidence=0.0,
            reason=f"attention_fail_closed:{type(exc).__name__}",
            degraded=True,
            latency_ms=elapsed,
        )
