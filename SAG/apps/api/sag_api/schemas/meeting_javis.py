"""Pydantic v2 schemas for internal Continuum Meeting JARVIS Voice synthesis."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RollingUtteranceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker_id: str = Field(..., min_length=1, max_length=64)
    speaker_name: str = Field(..., min_length=1, max_length=120)
    ts_ms: int = Field(..., ge=0)
    text: str = Field(..., min_length=1, max_length=1000)
    source: Literal["voice", "chat"] = Field(default="voice")
    overlapped_with: list[str] = Field(default_factory=list, max_length=8)


class PendingProposalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(..., min_length=1, max_length=128)
    summary: str = Field(default="", max_length=500)
    expires_at: str | None = Field(default=None, max_length=64)
    patched_writes: list[dict[str, Any]] | None = Field(default=None, max_length=20)


class MeetingPriorTurnIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["ROOM", "PRIVATE"] = Field(default="ROOM")
    speaker_name: str = Field(default="Participant", max_length=120)
    query: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=4000)
    ts_ms: int = Field(default=0, ge=0)


class MeetingJavisAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)
    speaker_name: str | None = Field(default=None, max_length=120)
    scope: Literal["ROOM", "PRIVATE"] = Field(default="ROOM")
    channel_profile: Literal["meeting_voice", "meeting_private_text", "default"] = Field(
        default="meeting_voice"
    )
    speech_mode: Literal["brief", "deep", "visual_only"] = Field(default="brief")
    needs_clarification: bool = Field(default=False)
    active_screen_sharer: str | None = Field(default=None, max_length=120)
    meeting_title: str | None = Field(default=None, max_length=200)
    participants: list[str] = Field(default_factory=list, max_length=50)
    prior_turns: list[MeetingPriorTurnIn] = Field(default_factory=list, max_length=12)
    rolling_context: list[RollingUtteranceIn] = Field(default_factory=list, max_length=16)
    pending_proposal: PendingProposalIn | None = Field(default=None)
    source_ids: list[str] | None = Field(default=None, max_length=64)
