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


class PendingProposalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(..., min_length=1, max_length=128)
    summary: str = Field(default="", max_length=500)
    expires_at: str | None = Field(default=None, max_length=64)
    patched_writes: list[dict[str, Any]] | None = Field(default=None, max_length=20)


class MeetingJavisAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)
    speaker_name: str | None = Field(default=None, max_length=120)
    scope: Literal["ROOM", "PRIVATE"] = Field(default="ROOM")
    channel_profile: Literal["meeting_voice", "default"] = Field(default="meeting_voice")
    rolling_context: list[RollingUtteranceIn] = Field(default_factory=list, max_length=16)
    pending_proposal: PendingProposalIn | None = Field(default=None)
    source_ids: list[str] | None = Field(default=None, max_length=64)
