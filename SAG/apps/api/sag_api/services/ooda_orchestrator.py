"""Host-Orchestrated OODA Investigation Engine for Tier 2 Deep Reasoning on Qwen/Qwen3-8B.

Drives an explicit Python state machine:
  1. Plan (Decompose into 2-4 sub-goals with explicit multi-hop bridge dependencies)
  2. Gather (Parallel search for independent goals; sequential Hop-1 -> Bridge -> Hop-2)
  3. Assess & Pivot (Max N iterations: resolve goals, trigger expand_evidence on cut chunks,
     spawn exception/contradiction follow-ups, record ContradictionNotes)
  4. Synthesize (Evidence-first generation on clean deduplicated WorkingMemory)
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sag_api.core.logging import get_logger
from sag_api.generation.json_parser import decode_json_object
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.services.claim_repair_service import strip_think_tags
from sag_api.services.cognitive_state import (
    CognitiveWorkingMemory,
    ContradictionNote,
    SubGoal,
)
from sag_api.services.evidence_service import has_traceable_locator
from sag_api.tools.base import ToolContext

log = get_logger("ooda_orchestrator")

RetrieveFn = Callable[..., Awaitable[SearchOutcome]]
ExpandFn = Callable[[str], Awaitable[RetrievedSection | None]]
EmitStepFn = Callable[[dict[str, Any]], Any]

_PLAN_TIMEOUT_S = 22.0
_ASSESS_TIMEOUT_S = 25.0
_SYNTH_TIMEOUT_S = 50.0
# Reject off-corpus human-action advice emitted as search_query by compact models
# (e.g. "Liên hệ với các nguồn tin tức...", "Contact legal authorities to verify...").
_OFF_CORPUS_ADVICE_RE = re.compile(
    r"^\s*(?:"
    r"liên hệ(?: với)?|tham khảo(?: thêm)?|hỏi ý kiến|kiểm tra với|tra cứu trên internet|"
    r"contact\b|consult\b|reach out to\b|check with\b|ask (?:an? )?expert\b|search online\b"
    r")",
    re.IGNORECASE,
)


def _is_usable_followup_query(search_query: str, existing_queries: set[str]) -> bool:
    cleaned = " ".join((search_query or "").split()).strip()
    if len(cleaned) < 2 or len(cleaned) > 220:
        return False
    if _OFF_CORPUS_ADVICE_RE.search(cleaned):
        return False
    if cleaned.casefold() in existing_queries:
        return False
    return True


@dataclass
class OodaResult:
    answer: str
    citations: list[dict[str, Any]]
    verifier_content_by_n: dict[int, str]
    verifier_meta_by_n: dict[int, dict[str, Any]]
    working_memory: CognitiveWorkingMemory
    steps: list[dict[str, Any]] = field(default_factory=list)


async def _plan_sub_goals(
    llm: Any,
    *,
    query: str,
    prior_turns: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[SubGoal], bool]:
    history_snippet = ""
    if prior_turns:
        recent = list(prior_turns)[-4:]
        lines = [
            f"{m.get('role', 'user')}: {str(m.get('content') or '')[:220]}"
            for m in recent
            if str(m.get("content") or "").strip()
        ]
        if lines:
            history_snippet = "\nRecent conversation:\n" + "\n".join(lines) + "\n"

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precision research planner for a bilingual Vietnamese/English RAG engine. "
                "Decompose the user's Question into 1 to 4 concrete sub-goals to retrieve evidence.\n"
                "Return ONLY JSON:\n"
                '{"sub_goals": [{"id": "g1", "question": "<sub-question>", "search_query": "<clean keywords>", '
                '"depends_on": null | "g1"}], "check_exceptions": true | false}\n'
                "Rules:\n"
                "- For a 2-hop bridge question (e.g. 'Which university did the director of movie X attend?'), "
                "set g1 to find the unknown bridge entity ('director of movie X', depends_on: null), "
                "and g2 to find the target attribute ('university attended', depends_on: 'g1').\n"
                "- For comparisons or multi-part questions, create 2-3 independent sub-goals (depends_on: null) "
                "so they run in parallel.\n"
                "- Set check_exceptions=true ONLY for legal, policy, compliance, or eligibility rule questions "
                "where exceptions, overrides, or amendments may apply (NEVER for factual trivia, biographies, "
                "geography, historical dates, or numeric comparisons).\n"
                "- Keep search_query concise, in the same language as the Question, fixing obvious typos."
            ),
        },
        {"role": "user", "content": f"{history_snippet}Question: {query}"},
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="ooda_planner"):
            raw = await asyncio.wait_for(
                llm.complete(messages, response_format={"type": "json_object"}, temperature=0.0),
                timeout=_PLAN_TIMEOUT_S,
            )
        parsed = decode_json_object(strip_think_tags(str(raw or "")))
    except Exception as exc:  # noqa: BLE001
        log.warning("OODA planner failed (%s); falling back to direct single-goal plan", type(exc).__name__)
        parsed = None

    goals: list[SubGoal] = []
    check_exceptions = False
    if isinstance(parsed, Mapping):
        check_exceptions = bool(parsed.get("check_exceptions", False))
        raw_goals = parsed.get("sub_goals")
        if isinstance(raw_goals, list):
            seen_ids: set[str] = set()
            for idx, item in enumerate(raw_goals[:4], start=1):
                if not isinstance(item, Mapping):
                    continue
                gid = str(item.get("id") or f"g{idx}").strip() or f"g{idx}"
                if gid in seen_ids:
                    gid = f"g{idx}"
                seen_ids.add(gid)
                q_text = str(item.get("question") or "").strip() or query
                sq = str(item.get("search_query") or "").strip() or q_text
                dep_raw = item.get("depends_on")
                dep = str(dep_raw).strip() if isinstance(dep_raw, str) and dep_raw.strip() else None
                if dep == gid:
                    dep = None
                goals.append(SubGoal(id=gid, question=q_text, search_query=sq, depends_on=dep))

    if not goals:
        goals.append(SubGoal(id="g1", question=query, search_query=query, depends_on=None))
    return goals, check_exceptions


async def _assess_working_memory(
    llm: Any,
    *,
    query: str,
    memory: CognitiveWorkingMemory,
    allow_followups: bool,
) -> Mapping[str, Any] | None:
    ledger = memory.render_for_assessor()
    followup_hint = (
        '- "followup_goals": up to 2 targeted follow-up searches if a required fact, bridge entity, '
        "or exception/newer policy is still missing.\n"
        '- "expand_refs": list of refs (e.g. ["u1"]) whose excerpt looks cut off mid-clause/missing penalty.'
        if allow_followups
        else '- "followup_goals": [] and "expand_refs": [] (final assessment).'
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are an investigative evidence assessor. Review Sub-Goals and Evidence Ledger, "
                "then return ONLY JSON:\n"
                '{"goal_updates": [{"id": "g1", "status": "resolved" | "open" | "unverified", '
                '"findings": "<short verified finding with [n]>", "bridge_entities": ["<entity name>"]}], '
                '"expand_refs": ["u1"], '
                '"followup_goals": [{"question": "...", "search_query": "..."}], '
                '"contradictions": [{"topic": "...", "position_a": "...", "cite_a": 1, '
                '"position_b": "...", "cite_b": 2, "resolution_hint": "superseded_by_newer" | '
                '"different_scope_or_exception" | "unresolved_conflict"}]}\n'
                "Rules:\n"
                "- Extract exact bridge_entities (names of people, places, laws, organizations, documents) "
                "discovered in resolved goals so dependent sub-goals can automatically search for them "
                "in the next hop.\n"
                "- Do NOT emit a followup_goal that duplicates an existing open dependent sub-goal (depends_on).\n"
                "- Every followup_goals[].search_query MUST be a concise 3-12 word search query (entity names and "
                "topic keywords) for the internal document index — NEVER external advice like 'contact news sources' "
                "or 'consult legal authorities'.\n"
                "- Record any contradiction, exception, or newer-version override in contradictions[].\n"
                f"{followup_hint}"
            ),
        },
        {"role": "user", "content": f"Original Question: {query}\n\n{ledger}"},
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="ooda_assessor"):
            raw = await asyncio.wait_for(
                llm.complete(messages, response_format={"type": "json_object"}, temperature=0.0),
                timeout=_ASSESS_TIMEOUT_S,
            )
        return decode_json_object(strip_think_tags(str(raw or "")))
    except Exception as exc:  # noqa: BLE001
        log.warning("OODA assessor failed (%s); proceeding to synthesis", type(exc).__name__)
        return None


async def _synthesize_from_working_memory(
    llm: Any,
    *,
    query: str,
    memory: CognitiveWorkingMemory,
    history: Sequence[Mapping[str, Any]] = (),
    session_citations: Sequence[Mapping[str, Any]] = (),
    user_name: str | None = None,
    thinking_budget: int = 0,
) -> str:
    evidence_pack = memory.render_for_synthesizer(
        token_budget=14_000,
        session_citations=session_citations,
    )
    findings_lines = [
        f"- {g.question}: {g.findings}"
        for g in memory.sub_goals
        if g.findings.strip()
    ]
    findings_summary = (
        "\nVerified sub-goal findings:\n" + "\n".join(findings_lines) + "\n"
        if findings_lines
        else ""
    )
    addr = f' The user\'s display name is "{user_name}".' if user_name else ""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are Continuum AI, an evidence-grounded analytical synthesizer." + addr + "\n"
                "Answer the user's Question in the SAME language as the Question using ONLY the Verified Evidence.\n"
                "Rules:\n"
                "1. Lead with a clear, direct conclusion, then lay out structured supporting details.\n"
                "2. Attach exact bracketed citations [n] (or [Sn] for session memory) immediately after EVERY "
                "factual claim, number, date, entity, or rule supported by that excerpt.\n"
                "3. Preserve exact numbers, currency units, percentages, and comparison direction.\n"
                "4. If sources contain authority tiers, effective dates, superseded versions (Bản cũ), exceptions, "
                "or conflicts, clearly prioritize higher authority / newer effective versions and distinguish "
                "exceptions or both conflicting positions with [n].\n"
                "5. If the evidence verifies part of the question but lacks another requested detail, answer the "
                "verified part completely with [n] and add one concise sentence (WITHOUT [n]) stating what the "
                "available documents do not cover. Never fabricate facts from memory."
            ),
        }
    ]
    for msg in list(history)[-4:]:
        if msg.get("role") in {"user", "assistant"} and str(msg.get("content") or "").strip():
            messages.append({"role": str(msg["role"]), "content": str(msg["content"])[:600]})
    messages.append(
        {
            "role": "user",
            "content": f"Question: {query}\n{findings_summary}\n{evidence_pack}",
        }
    )

    from sag_api.core.token_usage import token_usage_scope

    with token_usage_scope(component="ooda_synthesizer"):
        complete_with_opts = getattr(llm, "complete_with_options", None)
        if callable(complete_with_opts) and thinking_budget > 0:
            raw = await asyncio.wait_for(
                complete_with_opts(
                    messages,
                    temperature=0.2,
                    enable_thinking=True,
                    thinking_budget=thinking_budget,
                ),
                timeout=_SYNTH_TIMEOUT_S,
            )
        else:
            raw = await asyncio.wait_for(
                llm.complete(messages, temperature=0.2),
                timeout=_SYNTH_TIMEOUT_S,
            )
    return strip_think_tags(str(raw or ""))


async def run_ooda_investigation(
    llm: Any,
    *,
    query: str,
    host_context: ToolContext,
    retrieve_fn: RetrieveFn,
    expand_fn: ExpandFn | None = None,
    emit_step: EmitStepFn | None = None,
    prior_turns: Sequence[Mapping[str, Any]] = (),
    session_citations: Sequence[Mapping[str, Any]] = (),
    user_name: str | None = None,
    max_iterations: int = 2,
    thinking_budget: int = 0,
    seed_sections: Sequence[RetrievedSection] = (),
) -> OodaResult:
    """Execute the Host-Orchestrated OODA loop and return grounded synthesis + citations."""
    memory = CognitiveWorkingMemory(query, initial_citation_offset=host_context.citation_offset)
    steps: list[dict[str, Any]] = []

    def _record_step(step: dict[str, Any]) -> None:
        steps.append(step)
        if emit_step is not None:
            emit_step(step)

    if seed_sections:
        memory.add_sections(
            [s for s in seed_sections if s.canonical_evidence_verified and has_traceable_locator(s)],
            goal_id="seed",
            unit_alias_map=host_context.unit_alias_map,
        )

    # ── Phase 1: Plan ───────────────────────────────────────────────────
    t_plan = time.perf_counter()
    goals, check_exceptions = await _plan_sub_goals(llm, query=query, prior_turns=prior_turns)
    for g in goals:
        memory.add_sub_goal(g)
    plan_ms = round((time.perf_counter() - t_plan) * 1000)
    _record_step(
        {
            "kind": "tool",
            "step": 1,
            "name": "ooda_plan",
            "label": f"Phân tích & lập kế hoạch điều tra ({len(goals)} ý)",
            "ms": plan_ms,
            "count": len(goals),
            "details": {"sub_goals": [g.question for g in goals]},
        }
    )

    # ── Phase 2 & 3: Gather -> Assess -> Pivot loop ─────────────────────
    sem = asyncio.Semaphore(3)
    total_iters = max(1, min(4, int(max_iterations)))
    for iteration in range(1, total_iters + 1):
        ready = memory.ready_sub_goals()
        if not ready:
            break

        # Materialize dependent multi-hop queries using discovered bridge entities from parent goal
        for sg in ready:
            if sg.depends_on:
                parent = memory.get_sub_goal(sg.depends_on)
                if parent and parent.bridge_entities:
                    bridge_str = " ".join(parent.bridge_entities[:2])
                    if bridge_str.casefold() not in sg.search_query.casefold():
                        sg.search_query = f"{bridge_str} {sg.search_query}".strip()

        async def _run_one_goal(sg: SubGoal) -> tuple[SubGoal, list[RetrievedSection], int]:
            sg.attempts += 1
            t0 = time.perf_counter()
            async with sem:
                outcome = await retrieve_fn(sg.search_query, top_k=6)
            secs = [
                s
                for s in (outcome.sections or [])
                if s.canonical_evidence_verified and has_traceable_locator(s)
            ]
            return sg, secs, round((time.perf_counter() - t0) * 1000)

        gathered = await asyncio.gather(*(_run_one_goal(sg) for sg in ready), return_exceptions=True)
        for item in gathered:
            if isinstance(item, Exception):
                log.warning("OODA gather sub-goal failed (%s)", type(item).__name__)
                continue
            sg, secs, dt_ms = item
            memory.add_sections(secs, goal_id=sg.id, unit_alias_map=host_context.unit_alias_map)
            short_q = sg.question if len(sg.question) <= 68 else sg.question[:67].rstrip() + "…"
            _record_step(
                {
                    "kind": "tool",
                    "step": iteration,
                    "name": "search_context",
                    "label": f"Tra cứu: {short_q}",
                    "ms": dt_ms,
                    "count": len(secs),
                    "arguments": {"query": sg.search_query},
                }
            )

        # Skip redundant final-iteration assessment (synthesis reads the full WorkingMemory directly)
        if iteration >= total_iters:
            break

        # Assess current WorkingMemory & decide pivot/expand
        t_assess = time.perf_counter()
        assessment = await _assess_working_memory(
            llm,
            query=query,
            memory=memory,
            allow_followups=(iteration < total_iters),
        )
        assess_ms = round((time.perf_counter() - t_assess) * 1000)
        if isinstance(assessment, Mapping):
            for upd in assessment.get("goal_updates") or ():
                if not isinstance(upd, Mapping):
                    continue
                sg = memory.get_sub_goal(str(upd.get("id") or "").strip())
                if sg is None:
                    continue
                status = str(upd.get("status") or "").strip().lower()
                if status in {"resolved", "open", "unverified"}:
                    sg.status = status  # type: ignore[assignment]
                if str(upd.get("findings") or "").strip():
                    sg.findings = str(upd["findings"]).strip()
                raw_bridges = upd.get("bridge_entities")
                if isinstance(raw_bridges, list):
                    sg.bridge_entities = [str(b).strip() for b in raw_bridges if str(b).strip()][:4]

            for raw_c in assessment.get("contradictions") or ():
                if not isinstance(raw_c, Mapping):
                    continue
                topic = str(raw_c.get("topic") or "").strip()
                pos_a = str(raw_c.get("position_a") or "").strip()
                pos_b = str(raw_c.get("position_b") or "").strip()
                if topic and pos_a and pos_b:
                    ca = raw_c.get("cite_a")
                    cb = raw_c.get("cite_b")
                    memory.contradictions.append(
                        ContradictionNote(
                            topic=topic,
                            position_a=pos_a,
                            cite_a=int(ca) if isinstance(ca, int) else None,
                            position_b=pos_b,
                            cite_b=int(cb) if isinstance(cb, int) else None,
                            resolution_hint=str(raw_c.get("resolution_hint") or "unresolved_conflict"),
                        )
                    )

            # Execute on-demand context expansion requested by assessor
            expand_refs = [
                str(r).strip()
                for r in (assessment.get("expand_refs") or ())
                if str(r).strip()
            ][:2]
            if expand_fn is not None and expand_refs:
                for ref in expand_refs:
                    entry = memory.resolve_entry(ref)
                    if entry is None or entry.expanded:
                        continue
                    t_exp = time.perf_counter()
                    uid = str(entry.section.search_unit_id or entry.section.chunk_id or "")
                    expanded_sec = await expand_fn(uid)
                    if expanded_sec is not None:
                        memory.add_sections(
                            [expanded_sec],
                            goal_id=f"expand:{ref}",
                            unit_alias_map=host_context.unit_alias_map,
                            expanded=True,
                        )
                        _record_step(
                            {
                                "kind": "tool",
                                "step": iteration,
                                "name": "expand_evidence",
                                "label": f"Đọc mở rộng ngữ cảnh: {expanded_sec.document_name or ref}",
                                "ms": round((time.perf_counter() - t_exp) * 1000),
                                "count": 1,
                            }
                        )

            # Add follow-up goals for next iteration (e.g. exception/conflict check or missing hop)
            if iteration < total_iters:
                existing_queries = {
                    " ".join((g.search_query or "").split()).casefold() for g in memory.sub_goals
                }
                for idx_f, fg in enumerate(assessment.get("followup_goals") or (), start=1):
                    if not isinstance(fg, Mapping) or len(memory.sub_goals) >= 6:
                        break
                    fq = str(fg.get("question") or "").strip()
                    fsq = str(fg.get("search_query") or "").strip()
                    if fq and _is_usable_followup_query(fsq, existing_queries):
                        existing_queries.add(" ".join(fsq.split()).casefold())
                        memory.add_sub_goal(
                            SubGoal(id=f"f{iteration}_{idx_f}", question=fq, search_query=fsq)
                        )
                if check_exceptions and iteration == 1 and not memory.contradictions and len(memory.sub_goals) < 5:
                    has_exc = any(
                        "ngoại lệ" in g.search_query.lower() or "trừ" in g.search_query.lower()
                        for g in memory.sub_goals
                    )
                    if not has_exc:
                        memory.add_sub_goal(
                            SubGoal(
                                id="exc_1",
                                question="Kiểm tra điều kiện ngoại lệ hoặc quy định sửa đổi liên quan",
                                search_query=f"{query} ngoại lệ trừ trường hợp sửa đổi",
                            )
                        )

        _record_step(
            {
                "kind": "tool",
                "step": iteration,
                "name": "ooda_assess",
                "label": f"Đánh giá độ phủ bằng chứng (vòng {iteration}/{total_iters})",
                "ms": assess_ms,
                "count": len(memory.entries),
            }
        )
        if memory.all_resolved():
            break

    # ── Phase 4: Evidence-First Synthesis ───────────────────────────────
    source_refs = {s.sag_source_config_id: {"id": s.id, "name": s.name} for s in host_context.sources}
    citations, verifier_content, verifier_meta = memory.build_citations_and_verifier_maps(source_refs)
    if not citations and not session_citations:
        return OodaResult(
            answer="",
            citations=[],
            verifier_content_by_n={},
            verifier_meta_by_n={},
            working_memory=memory,
            steps=steps,
        )

    t_synth = time.perf_counter()
    answer = await _synthesize_from_working_memory(
        llm,
        query=query,
        memory=memory,
        history=prior_turns,
        session_citations=session_citations,
        user_name=user_name,
        thinking_budget=thinking_budget,
    )
    _record_step(
        {
            "kind": "answer",
            "step": total_iters + 1,
            "ms": round((time.perf_counter() - t_synth) * 1000),
        }
    )
    return OodaResult(
        answer=answer,
        citations=citations,
        verifier_content_by_n=verifier_content,
        verifier_meta_by_n=verifier_meta,
        working_memory=memory,
        steps=steps,
    )
