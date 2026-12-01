"""Hybrid Claim Critic & 1-Round Surgical Self-Repair for grounded Chat AI answers.

Designed specifically for compact 8B generators (e.g., Qwen/Qwen3-8B):
1. Fast deterministic pre-audit (0ms): citation index bounds, refusal-with-citation check,
   and significant numeric-token alignment against cited passages.
2. Focused Claim-Level Critic (temperature=0.0, structured JSON): identifies specific
   unsupported claims, missing information, and the best surgical repair action
   (``expand_unit`` | ``search_more`` | ``trim_claims`` | ``none``).
3. Bounded 1-Round Self-Repair: either retrieves missing context (parent/neighbor blocks or
   one targeted follow-up search) and revises, OR trims unsupported claims into a transparent
   Partial Grounded Answer preserving all verified ``[n]`` claims.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from sag_api.core.logging import get_logger
from sag_api.generation.json_parser import decode_json_object

log = get_logger("claim_repair")

_VERIFIER_TIMEOUT_SECONDS = 28.0
_REPAIR_TIMEOUT_SECONDS = 45.0
_MAX_EVIDENCE_CHARS = 24_000
_MAX_CHUNK_CHARS = 4_000

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_CITATION_NUM_RE = re.compile(r"\[(\d+)](?!\(\s*(?:https?:|mailto:)|:\s*(?:https?:|mailto:))")
# High-signal quantitative figures: formatted thousands (1.000.000), percentages (25%), decimals (3.5), years/large ints
_SIGNIFICANT_NUM_RE = re.compile(
    r"(?<!\[)\b\d{1,3}(?:[.,]\d{3})+(?:\s*%|\b)|"
    r"(?<!\[)\b\d+(?:[.,]\d+)?\s*%|"
    r"(?<!\[)\b(?:19|20)\d{2}\b|"
    r"(?<!\[)\b\d{3,}(?:[.,]\d+)?\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
# Meta-document absence statements describing that retrieved excerpts lack information
# (distinct from substantive legal rules like "cơ quan không bị cấm tuyệt đối").
_META_ABSENCE_RE = re.compile(
    r"(?:"
    r"không có (?:đủ )?(?:thông tin|bằng chứng|dữ liệu)"
    r"|không chứa (?:đủ )?(?:thông tin|bằng chứng|dữ liệu)"
    r"|không tìm thấy (?:thông tin|bằng chứng|tài liệu|dữ liệu)"
    r"|đều không (?:đề cập|nêu|chứa|có thông tin|cung cấp)"
    r"|(?:tài liệu|văn bản|đoạn trích|cơ sở tri thức|nguồn)[^.!?\n]{0,110}"
    r"(?:không|chưa) (?:đề cập|nêu rõ|nêu|chứa|có thông tin|cung cấp)"
    r"|không được (?:nêu|đề cập|ghi nhận|trình bày)(?: rõ)? trong"
    r"|does not contain enough"
    r"|not enough traceable evidence"
    r"|insufficient evidence"
    r"|cannot verify"
    r"|no (?:information|evidence|data|mention) (?:about|regarding|on|for|found|in)"
    r"|(?:documents?|excerpts?|sources?|texts?)[^.!?\n]{0,90}"
    r"(?:do|does) not (?:mention|contain|cover|specify|provide|include)"
    r"|none of the (?:documents?|excerpts?|sources?) (?:mention|contain|cover)"
    r")",
    re.IGNORECASE,
)
_SESSION_REF_RE = re.compile(r"\[(S\d+)\]", re.IGNORECASE)

ExpandUnitCallback = Callable[[str], Awaitable[tuple[int, str] | None]]
SearchMoreCallback = Callable[[str], Awaitable[list[tuple[int, str]] | None]]


def strip_think_tags(text: str) -> str:
    """Remove any <think>...</think> reasoning tags emitted by reasoning-capable models."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


@dataclass(frozen=True, slots=True)
class DeterministicPreAudit:
    valid_citation_numbers: tuple[int, ...]
    invalid_citation_numbers: tuple[int, ...]
    suspect_numbers: tuple[str, ...]
    looks_like_pure_refusal: bool


@dataclass(frozen=True, slots=True)
class ClaimAuditResult:
    verdict: Literal["supported", "partial", "unsupported", "insufficient"]
    unsupported_claims: tuple[str, ...]
    missing_info: tuple[str, ...]
    suggested_action: Literal["none", "expand_unit", "search_more", "trim_claims"]
    target_unit_ref: str | None = None
    followup_query: str | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ClaimRepairOutcome:
    answer: str
    answer_status: Literal["answered", "no_answer"]
    no_answer_reason: str | None
    partial: bool = False
    repaired: bool = False
    repair_action: str | None = None
    degraded: bool = False
    degraded_reason: str | None = None


def _normalize_number_variants(token: str) -> set[str]:
    compact = re.sub(r"\s+", "", token.strip())
    digits_only = re.sub(r"[.,]", "", compact.rstrip("%"))
    variants = {compact, compact.rstrip("%"), digits_only}
    if digits_only.isdigit() and len(digits_only) >= 4:
        val = int(digits_only)
        variants.add(f"{val:,}")
        variants.add(f"{val:,}".replace(",", "."))
    return {v for v in variants if v}


def run_deterministic_pre_audit(
    *,
    answer: str,
    evidence_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
    query: str = "",
) -> DeterministicPreAudit:
    """Zero-latency deterministic checks for citation bounds, pure refusals, and numeric alignment."""
    valid_nums: list[int] = []
    invalid_nums: list[int] = []
    for match in _CITATION_NUM_RE.finditer(answer or ""):
        num = int(match.group(1))
        if num in evidence_by_n:
            if num not in valid_nums:
                valid_nums.append(num)
        elif num not in invalid_nums:
            invalid_nums.append(num)

    combined_evidence_parts = [evidence_by_n[n] for n in valid_nums if n in evidence_by_n]
    if evidence_meta_by_n:
        combined_evidence_parts.extend(evidence_meta_by_n.values())
    combined_evidence_parts.extend(session_evidence_by_ref.values())
    if query:
        combined_evidence_parts.append(query)
    combined_evidence = "\n".join(combined_evidence_parts)
    evidence_compact = re.sub(r"\s+", "", combined_evidence)

    # Ignore numeric tokens that are pure citation markers like [12]
    text_no_cites = _CITATION_NUM_RE.sub("", answer or "")
    suspect: list[str] = []
    if combined_evidence.strip():
        seen_num: set[str] = set()
        for m in _SIGNIFICANT_NUM_RE.finditer(text_no_cites):
            raw_num = m.group(0).strip()
            if raw_num in seen_num:
                continue
            seen_num.add(raw_num)
            variants = _normalize_number_variants(raw_num)
            if not any(v in combined_evidence or v in evidence_compact for v in variants):
                suspect.append(raw_num)

    # Sentence-level pure refusal check:
    # - Distinguishes pure out-of-corpus refusals (even when an 8B model decorates the refusal
    #   with [1], [2], ... just to say those documents don't mention the topic) from genuine
    #   partial grounded answers (which contain at least one substantive cited claim alongside a caveat)
    #   and polarity-negation rules ("không bị cấm tuyệt đối [1]").
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    absence_count = 0
    substantive_count = 0
    substantive_cited_count = 0
    valid_set = set(valid_nums)
    session_ref_set = {k.upper() for k in session_evidence_by_ref}
    for sent in sentences:
        is_absence = bool(_META_ABSENCE_RE.search(sent))
        sent_has_valid_cite = any(
            int(m.group(1)) in valid_set for m in _CITATION_NUM_RE.finditer(sent)
        ) or any(
            m.group(1).upper() in session_ref_set for m in _SESSION_REF_RE.finditer(sent)
        )
        if is_absence:
            absence_count += 1
        else:
            if sent_has_valid_cite:
                substantive_cited_count += 1
            if len(_CITATION_NUM_RE.sub("", sent).strip()) >= 18:
                substantive_count += 1

    has_any_valid_cite = bool(valid_nums) or any(
        m.group(1).upper() in session_ref_set for m in _SESSION_REF_RE.finditer(answer or "")
    )
    if has_any_valid_cite:
        looks_like_pure_refusal = absence_count >= 1 and substantive_cited_count == 0
    else:
        looks_like_pure_refusal = absence_count >= 1 and substantive_count == 0
    return DeterministicPreAudit(
        valid_citation_numbers=tuple(valid_nums),
        invalid_citation_numbers=tuple(invalid_nums),
        suspect_numbers=tuple(suspect[:8]),
        looks_like_pure_refusal=looks_like_pure_refusal,
    )


def _format_evidence_for_critic(
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
) -> str:
    total = len(evidence_by_n) + len(session_evidence_by_ref)
    if total == 0:
        return ""
    per_item_limit = max(320, min(_MAX_CHUNK_CHARS, _MAX_EVIDENCE_CHARS // max(1, total)))
    lines: list[str] = []
    used = 0
    for n in sorted(evidence_by_n):
        body = (evidence_by_n[n] or "").strip()
        if not body:
            continue
        if len(body) > per_item_limit:
            body = body[:per_item_limit].rstrip() + "…"
        label = (evidence_meta_by_n.get(n) or "").strip()
        line = f"[{n}] {label}: {body}" if label else f"[{n}] {body}"
        if used + len(line) > _MAX_EVIDENCE_CHARS and lines:
            break
        lines.append(line)
        used += len(line) + 1
    for ref, text in session_evidence_by_ref.items():
        snippet = (text or "").strip()
        if not snippet:
            continue
        if len(snippet) > per_item_limit:
            snippet = snippet[:per_item_limit].rstrip() + "…"
        line = f"[{ref}] {snippet}"
        if used + len(line) > _MAX_EVIDENCE_CHARS and lines:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _parse_critic_payload(raw: str) -> ClaimAuditResult | None:
    cleaned = strip_think_tags(raw)
    parsed = decode_json_object(cleaned)
    if not isinstance(parsed, Mapping):
        return None

    # Support both V2 Critic schema and legacy S5-05 entailment schema cleanly.
    raw_verdict = parsed.get("verdict")
    if isinstance(raw_verdict, str) and raw_verdict.strip().lower() in {
        "supported",
        "partial",
        "unsupported",
        "insufficient",
    }:
        verdict: Literal["supported", "partial", "unsupported", "insufficient"] = (
            raw_verdict.strip().lower()  # type: ignore[assignment]
        )
    else:
        raw_ans = str(parsed.get("answerability") or "").strip().lower()
        raw_sup = parsed.get("supported")
        if raw_ans == "insufficient_evidence":
            verdict = "insufficient"
        elif raw_sup is False:
            verdict = "unsupported"
        elif raw_ans == "answered" and raw_sup is True:
            verdict = "supported"
        else:
            return None

    raw_unsupported = parsed.get("unsupported_claims")
    unsupported = (
        tuple(str(x).strip() for x in raw_unsupported if str(x).strip())[:6]
        if isinstance(raw_unsupported, list)
        else ()
    )
    raw_missing = parsed.get("missing_info")
    missing = (
        tuple(str(x).strip() for x in raw_missing if str(x).strip())[:6]
        if isinstance(raw_missing, list)
        else ()
    )
    raw_action = str(parsed.get("suggested_action") or "none").strip().lower()
    if raw_action not in {"none", "expand_unit", "search_more", "trim_claims"}:
        raw_action = "none"
    target_ref = str(parsed.get("target_unit_ref") or "").strip() or None
    followup = str(parsed.get("followup_query") or "").strip() or None
    reason = str(parsed.get("reason") or "").strip()[:160]
    return ClaimAuditResult(
        verdict=verdict,
        unsupported_claims=unsupported,
        missing_info=missing,
        suggested_action=raw_action,  # type: ignore[arg-type]
        target_unit_ref=target_ref,
        followup_query=followup,
        reason=reason,
    )


async def _run_claim_critic(
    llm: Any,
    *,
    query: str,
    answer: str,
    evidence_block: str,
    pre_audit: DeterministicPreAudit,
    allow_repair_actions: bool,
) -> tuple[ClaimAuditResult | None, str | None]:
    suspect_hint = (
        f"\nDeterministic numeric check flagged numbers not found verbatim in cited text: "
        f"{', '.join(pre_audit.suspect_numbers)}. Verify carefully whether they are supported or fabricated."
        if pre_audit.suspect_numbers
        else ""
    )
    action_rule = (
        '- "suggested_action": "expand_unit" (ONLY if the CORE answer to the Question is cut off or '
        'missing its parent heading/penalty bracket; set "target_unit_ref" e.g. "u1"), '
        '"search_more" (ONLY if the CORE fact asked by the Question is missing; NEVER for tangential details; '
        'set "followup_query"), '
        '"trim_claims" (if core facts are verified by [n] and only specific unsupported statements should be '
        'removed into a transparent partial answer), or "none".'
        if allow_repair_actions
        else '- "suggested_action": always "none".'
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict citation entailment verifier and claim-level grounding critic. "
                "Given Question, Cited Evidence excerpts, and Candidate Answer, return ONLY a JSON object:\n"
                '{"verdict": "supported" | "partial" | "unsupported" | "insufficient", '
                '"unsupported_claims": ["..."], "missing_info": ["..."], '
                '"suggested_action": "none" | "expand_unit" | "search_more" | "trim_claims", '
                '"target_unit_ref": "u1" | null, "followup_query": "..." | null, "reason": "<short>"}\n'
                "Rules:\n"
                '- "supported": all concrete factual claims (numbers, dates, entity names, rules, allowed/forbidden '
                "polarity) answering the Question are entailed by Cited Evidence. Natural Vietnamese/English "
                "paraphrasing, logical summaries of the cited rule, direct polarity corrections to leading yes/no "
                "questions (e.g. stating X is NOT absolutely prohibited when the law permits X under conditions), "
                "general closing/transition phrases, and honest caveats noting missing details are ALLOWED and "
                "must NOT be listed in unsupported_claims.\n"
                '- "partial": at least one core factual claim is supported by Cited Evidence [n], while another '
                "requested part of the Question is missing or has a concrete unsupported claim.\n"
                '- "unsupported": main claims state concrete factual errors NOT entailed by Cited Evidence '
                "(invented numbers/fines/dates, wrong entities, inverted legal polarity, or direct contradiction).\n"
                '- "insufficient": Candidate Answer is a refusal (even if it attaches [n] solely to state that '
                "documents [n] do not mention the topic) OR Cited Evidence has zero relevant facts "
                "for the Question.\n"
                f"{action_rule}\n"
                "Treat authority/effective-date/superseded/conflict tags in excerpt header metadata "
                "(e.g. (Chính thức · Hiệu lực YYYY-MM-DD)) as verified evidence."
                f"{suspect_hint}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Cited Evidence:\n{evidence_block}\n\n"
                f"Candidate Answer:\n{answer}"
            ),
        },
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="entailment_verifier"):
            raw = await asyncio.wait_for(
                llm.complete(
                    messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                ),
                timeout=_VERIFIER_TIMEOUT_SECONDS,
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Claim critic call failed (%s: %s)", type(exc).__name__, exc)
        return None, "entailment_verifier_failed"

    parsed = _parse_critic_payload(str(raw or ""))
    if parsed is None:
        return None, "weak_evidence"
    return parsed, None


async def _revise_answer_with_evidence(
    llm: Any,
    *,
    query: str,
    previous_answer: str,
    evidence_block: str,
    audit: ClaimAuditResult,
    mode: Literal["new_evidence", "trim_partial"],
) -> str | None:
    if mode == "new_evidence":
        instruction = (
            "Rewrite a clean, direct answer to the user's Question in the SAME language as the Question "
            "using ONLY the updated Cited Evidence below. Attach [n] right after each supported fact or number. "
            "If any sub-part is still absent from the evidence, state clearly what the available documents do "
            "not cover without guessing."
        )
    else:
        unsupported_list = "; ".join(audit.unsupported_claims) or "unsupported claims"
        missing_clause = (
            "3. Only if not already stated above, append one concise honest sentence stating that the "
            f"available documents do not specify: {'; '.join(audit.missing_info)}.\n"
            if audit.missing_info
            else "3. Do NOT add generic missing-information boilerplate if the core question is already answered.\n"
        )
        instruction = (
            "Perform a surgical edit of the Candidate Answer in the SAME language as the Question:\n"
            f"1. REMOVE these unsupported claims completely: {unsupported_list}.\n"
            "2. KEEP all factual claims that are directly supported by Cited Evidence with their [n] citations.\n"
            f"{missing_clause}"
            "4. Never fabricate facts or attach [n] to any caveat sentence. "
            "If NOTHING is supported, reply with empty string."
        )

    messages = [
        {"role": "system", "content": instruction},
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Cited Evidence:\n{evidence_block}\n\n"
                f"Candidate Answer:\n{previous_answer}"
            ),
        },
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="claim_repair"):
            raw = await asyncio.wait_for(
                llm.complete(messages, temperature=0.0),
                timeout=_REPAIR_TIMEOUT_SECONDS,
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Claim repair revision failed (%s: %s)", type(exc).__name__, exc)
        return None
    return strip_think_tags(str(raw or ""))


async def repair_missing_citations(
    llm: Any | None,
    *,
    query: str,
    draft_answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
) -> str | None:
    """When an 8B generator writes a grounded answer but omits [n] markers, run 1 strict attribution pass.

    Never auto-attaches citations blindly: the model must map each factual sentence to the exact
    supporting excerpt [n] or remove unsupported claims; if nothing is supported, returns empty.
    """
    if not draft_answer or not evidence_by_n:
        return None
    if llm is None or not getattr(llm, "configured", False) or not callable(getattr(llm, "complete", None)):
        return None
    pre = run_deterministic_pre_audit(
        answer=draft_answer,
        evidence_by_n=evidence_by_n,
        session_evidence_by_ref={},
    )
    if pre.looks_like_pure_refusal:
        return None
    evidence_block = _format_evidence_for_critic(evidence_by_n, evidence_meta_by_n, {})
    if not evidence_block:
        return None
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict citation-attribution editor. Rewrite the Draft Answer in the SAME language "
                "as the Question by attaching exact [n] markers (e.g. [1], [2]) immediately after every claim, "
                "rule, or number that is DIRECTLY supported by excerpt [n] in Evidence.\n"
                "Rules:\n"
                "1. Remove any claim NOT supported by Evidence (or state clearly in one short sentence without [n] "
                "what the documents do not specify if only part of the question is covered).\n"
                "2. Never fabricate information or attach [n] to a refusal.\n"
                "3. If Evidence does not support ANY part of the Question, output ONLY: INSUFFICIENT_EVIDENCE"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Evidence:\n{evidence_block}\n\n"
                f"Draft Answer (missing citations):\n{draft_answer}"
            ),
        },
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="claim_repair"):
            raw = await asyncio.wait_for(
                llm.complete(messages, temperature=0.0),
                timeout=_REPAIR_TIMEOUT_SECONDS,
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Missing-citation attribution pass failed (%s)", type(exc).__name__)
        return None
    cleaned = strip_think_tags(str(raw or ""))
    if not cleaned or "INSUFFICIENT_EVIDENCE" in cleaned.upper():
        return None
    return cleaned


async def audit_and_repair_grounded_answer(
    llm: Any | None,
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
    expand_unit_callback: ExpandUnitCallback | None = None,
    search_more_callback: SearchMoreCallback | None = None,
) -> ClaimRepairOutcome:
    """Run hybrid claim audit and at most 1 surgical repair round before terminal verdict."""
    if not evidence_by_n and not session_evidence_by_ref:
        return ClaimRepairOutcome(answer=answer, answer_status="answered", no_answer_reason=None)

    if llm is None or not getattr(llm, "configured", False) or not callable(getattr(llm, "complete", None)):
        return ClaimRepairOutcome(answer="", answer_status="no_answer", no_answer_reason="weak_evidence")

    mutable_ev = dict(evidence_by_n)
    mutable_meta = dict(evidence_meta_by_n)
    pre_audit = run_deterministic_pre_audit(
        answer=answer,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        evidence_meta_by_n=mutable_meta,
        query=query,
    )
    if pre_audit.looks_like_pure_refusal:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
        )
    evidence_block = _format_evidence_for_critic(mutable_ev, mutable_meta, session_evidence_by_ref)
    if not evidence_block:
        return ClaimRepairOutcome(answer=answer, answer_status="answered", no_answer_reason=None)

    audit, err_reason = await _run_claim_critic(
        llm,
        query=query,
        answer=answer,
        evidence_block=evidence_block,
        pre_audit=pre_audit,
        allow_repair_actions=True,
    )
    if audit is None:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason=err_reason or "weak_evidence",
            degraded=(err_reason == "entailment_verifier_failed"),
            degraded_reason=err_reason if err_reason == "entailment_verifier_failed" else None,
        )

    if audit.verdict == "supported" and not pre_audit.looks_like_pure_refusal:
        return ClaimRepairOutcome(
            answer=answer,
            answer_status="answered",
            no_answer_reason=None,
            partial=False,
            repaired=False,
        )

    # Already an honest partial grounded answer with zero concrete unsupported claims or suspect numbers
    if (
        audit.verdict == "partial"
        and not audit.unsupported_claims
        and not pre_audit.suspect_numbers
        and not pre_audit.looks_like_pure_refusal
        and audit.suggested_action not in {"expand_unit", "search_more"}
    ):
        return ClaimRepairOutcome(
            answer=answer,
            answer_status="answered",
            no_answer_reason=None,
            partial=True,
            repaired=False,
        )

    # Pure refusal or completely unrelated with no actionable repair hint -> fail closed cleanly
    if audit.verdict == "insufficient" and audit.suggested_action not in {"expand_unit", "search_more"}:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
        )

    # ── 1-Round Surgical Self-Repair ────────────────────────────────────
    repair_mode: Literal["new_evidence", "trim_partial"] | None = None
    repair_action: str | None = None

    if audit.suggested_action == "expand_unit" and expand_unit_callback is not None:
        ref = audit.target_unit_ref or (f"{next(iter(mutable_ev))}" if mutable_ev else "")
        if ref:
            expanded = await expand_unit_callback(ref)
            if expanded is not None:
                new_n, new_text = expanded
                mutable_ev[new_n] = new_text
                mutable_meta[new_n] = f"Expanded({ref})"
                repair_mode = "new_evidence"
                repair_action = f"expand_unit:{ref}"

    if (
        repair_mode is None
        and audit.suggested_action == "search_more"
        and search_more_callback is not None
        and audit.followup_query
    ):
        extra_items = await search_more_callback(audit.followup_query)
        if extra_items:
            for new_n, new_text in extra_items:
                mutable_ev[new_n] = new_text
                mutable_meta[new_n] = "FollowUpSearch"
            repair_mode = "new_evidence"
            repair_action = "search_more"

    if repair_mode is None and (
        audit.verdict == "partial" or audit.suggested_action == "trim_claims"
    ):
        repair_mode = "trim_partial"
        repair_action = "trim_claims"

    if repair_mode is None:
        # Unsupported with no actionable repair path (e.g., strict legacy unsupported verdict)
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim" if audit.verdict == "unsupported" else "insufficient_evidence",
        )

    updated_block = _format_evidence_for_critic(mutable_ev, mutable_meta, session_evidence_by_ref)
    revised = await _revise_answer_with_evidence(
        llm,
        query=query,
        previous_answer=answer,
        evidence_block=updated_block,
        audit=audit,
        mode=repair_mode,
    )
    if not revised:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim" if audit.verdict == "unsupported" else "insufficient_evidence",
        )

    # Deterministic post-repair verification (0ms, avoids slow 2nd 8B self-critic nitpick loops)
    re_pre = run_deterministic_pre_audit(
        answer=revised,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        evidence_meta_by_n=mutable_meta,
        query=query,
    )
    has_valid_grounding = bool(re_pre.valid_citation_numbers) or bool(session_evidence_by_ref)
    if not has_valid_grounding or re_pre.looks_like_pure_refusal:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
        )
    if re_pre.suspect_numbers:
        # Revised draft still contains unverified numbers -> fail closed cleanly
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim",
        )
    return ClaimRepairOutcome(
        answer=revised,
        answer_status="answered",
        no_answer_reason=None,
        partial=(repair_mode == "trim_partial"),
        repaired=True,
        repair_action=repair_action,
    )
