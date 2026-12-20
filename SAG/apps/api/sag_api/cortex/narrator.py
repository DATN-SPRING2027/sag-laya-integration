"""Human-readable, ACL-safe cognitive narration for Cortex v2 UI Activity Progress.

Transforms real internal Cortex cognitive structures (QuestionFrame, AnswerSlots,
ProbeSpecs, EvidenceLedger coverage, Gaps, and VerificationOutcome) into crisp,
transparent Vietnamese reasoning notes and per-probe finding summaries so users can
follow *how* the brain decomposes, investigates, self-corrects, and verifies answers
without exposing raw internal file hashes, prompts, or secrets.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from sag_api.cortex.probes import ProbeResult
from sag_api.cortex.state import (
    CognitiveState,
    EvidenceItem,
    Gap,
    GapType,
    Plane,
    ProbeKind,
    ProbeSpec,
    SlotStatus,
)

_RAW_HASH_DOC_RE = re.compile(
    r"^(?:confluence__dsid_|notion__dsid_|dsid_)?[0-9a-f]{16,}(?:\.[a-z0-9]{1,8})?$",
    re.IGNORECASE,
)
_CONFLUENCE_PREFIX_RE = re.compile(r"^confluence__dsid_[0-9a-f]+(?:\.[a-z0-9]+)?$", re.IGNORECASE)

_SHAPE_LABELS_VI: dict[str, str] = {
    "lookup": "Tra cứu thông tin chuyên sâu",
    "fact_answer": "Tra cứu thông tin xác thực",
    "comparison": "So sánh & đối chiếu kỹ thuật",
    "compare": "So sánh & đối chiếu kỹ thuật",
    "multi_facet_compare": "So sánh & phân tích đa khía cạnh",
    "policy": "Quy định & tiêu chuẩn bắt buộc",
    "compliance": "Quy định & tiêu chuẩn tuân thủ",
    "architecture": "Phân tích kiến trúc hệ thống",
    "overview": "Tổng quan dự án & tài liệu",
    "multi_hop": "Suy luận liên kết đa bước",
    "causal": "Phân tích nguyên nhân & tác động",
    "procedural": "Quy trình & hướng dẫn thực thi",
    "exhaustive_list": "Tổng hợp danh mục đầy đủ",
    "timeline": "Truy vết thay đổi theo thời gian",
    "temporal_change": "Truy vết thay đổi theo thời gian",
    "operational": "Kiểm tra dữ liệu vận hành dự án",
    "hybrid": "Kết hợp kho tri thức & dữ liệu vận hành",
    "troubleshooting": "Chẩn đoán sự cố & quy trình xử lý",
    "list": "Liệt kê đầy đủ hạng mục",
    "decision": "Phân tích quyết định & phương án",
}

_PLANE_LABELS_VI: dict[Plane, str] = {
    Plane.DOCS: "Kho tri thức dự án",
    Plane.OPS: "Dữ liệu vận hành dự án",
    Plane.SESSION: "Bộ nhớ phiên hội thoại",
    Plane.WEB: "Nguồn Internet",
}

_GAP_LABELS_VI: dict[GapType, str] = {
    GapType.EMPTY: "chưa có đoạn tài liệu khớp trực tiếp",
    GapType.WEAK: "bằng chứng hiện tại chưa đủ độ sâu hoặc thiếu chi tiết cụ thể",
    GapType.COVERAGE_GAP: "còn từ khóa/khía cạnh trong câu hỏi chưa được phủ hết",
    GapType.TRUNCATED: "đoạn trích dẫn bị cắt lửng, cần đọc mở rộng phần liền kề",
    GapType.BRIDGE_NEEDED: "cần truy vết thực thể trung gian giữa các tài liệu",
    GapType.SUPERSEDED_TOP: "tài liệu khớp cao nhất có dấu hiệu đã bị thay thế bởi bản mới hơn",
    GapType.CONFLICT: "phát hiện xung đột thông tin giữa các tài liệu cần đối chiếu",
    GapType.CARDINALITY: "câu hỏi yêu cầu liệt kê đầy đủ nên cần quét rộng thêm tài liệu",
    GapType.OPS_MISSING: "chưa có bản ghi dữ liệu vận hành tương ứng",
    GapType.PROBE_FAILED: "bước truy xuất trước gặp lỗi kỹ thuật",
    GapType.UNVERIFIED_CLAIM: "có nhận định chưa đủ minh chứng kiểm chứng",
}

_PROBE_ACTION_VI: dict[ProbeKind, str] = {
    ProbeKind.SEMANTIC: "tìm kiếm ngữ nghĩa bổ sung",
    ProbeKind.EXACT_GREP: "tìm khớp chính xác mã/từ khóa",
    ProbeKind.EXPAND: "đọc mở rộng ngữ cảnh liền kề",
    ProbeKind.READ_SECTION: "đọc trọn vẹn mục tài liệu liên quan",
    ProbeKind.CATALOG: "quét danh mục tài liệu dự án",
    ProbeKind.LINEAGE_CHECK: "kiểm tra lịch sử thay thế & xung đột phiên bản",
    ProbeKind.DELEGATE_REACT: "truy vấn dữ liệu vận hành dự án",
    ProbeKind.OUTLINE: "xem mục lục cấu trúc tài liệu",
    ProbeKind.ENTITY_HOP: "mở rộng theo thực thể liên kết",
}


def friendly_doc_title(
    document_name: str | None,
    section_path: str | None = None,
) -> str:
    """Return a clean human-readable document title, hiding raw ingestion hash filenames."""
    raw_name = (document_name or "").strip()
    raw_path = (section_path or "").strip()

    first_crumb = ""
    if raw_path:
        parts = [seg.strip() for seg in re.split(r"\s*>\s*|\s+/\s+", raw_path) if seg.strip()]
        if parts:
            first_crumb = parts[0]

    is_raw_hash = bool(raw_name and (_CONFLUENCE_PREFIX_RE.match(raw_name) or _RAW_HASH_DOC_RE.match(raw_name)))
    if is_raw_hash:
        if first_crumb and not _RAW_HASH_DOC_RE.match(first_crumb):
            return first_crumb[:96]
        return "Tài liệu Confluence đã đồng bộ"

    if raw_name:
        return raw_name[:96]
    if first_crumb:
        return first_crumb[:96]
    return "Tài liệu dự án"


def _leaf_heading(section_path: str | None, title: str | None = None) -> str:
    raw = (section_path or title or "").strip()
    if not raw:
        return ""
    parts = [seg.strip() for seg in re.split(r"\s*>\s*|\s+/\s+", raw) if seg.strip()]
    return (parts[-1] if parts else raw)[:72]


def _truncate(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: max(1, limit - 1)].rstrip()}…"


def build_framing_thought(
    state: CognitiveState,
    *,
    probe0_admitted: int = 0,
    probe0_error: str | None = None,
    top_initial_docs: Sequence[str] = (),
) -> str:
    """Build Phase 1 framing & decomposition reasoning block."""
    frame = state.frame
    shape_key = (frame.contract.shape or "lookup").strip().lower()
    shape_label = _SHAPE_LABELS_VI.get(shape_key, f"Phân tích ({shape_key})")
    planes = [
        _PLANE_LABELS_VI.get(p, p.value)
        for p in frame.planes
    ]
    planes_text = ", ".join(dict.fromkeys(planes)) or "Kho tri thức dự án"

    lines: list[str] = [
        f"• Dạng câu hỏi: {shape_label} · Nguồn kích hoạt: {planes_text}.",
    ]
    slots = frame.contract.slots
    if len(slots) == 1:
        lines.append(f"• Trọng tâm cần xác minh: {_truncate(slots[0].question, 160)}")
    else:
        lines.append(f"• Phân rã thành {len(slots)} ý cần xác minh độc lập:")
        for idx, slot in enumerate(slots[:5], start=1):
            req_tag = "" if slot.required else " (bổ sung)"
            lines.append(f"  {idx}. {_truncate(slot.question, 130)}{req_tag}")

    if probe0_error:
        lines.append(
            f"• Lượt thăm dò đầu tiên gặp lỗi ({probe0_error}) → sẽ kiểm tra lại phạm vi và xử lý lỗi truy xuất."
        )
    elif probe0_admitted > 0:
        docs_preview = ", ".join(list(dict.fromkeys(d for d in top_initial_docs if d))[:2])
        if docs_preview:
            lines.append(
                f"• Tín hiệu thăm dò ban đầu: tìm thấy {probe0_admitted} đoạn ứng viên từ {docs_preview}; đang chấm điểm độ phủ từng ý."
            )
        else:
            lines.append(
                f"• Tín hiệu thăm dò ban đầu: tìm thấy {probe0_admitted} đoạn ứng viên; đang chấm điểm độ phủ từng ý."
            )

    return "\n".join(lines)


def build_probe_result_summary(
    probe: ProbeSpec,
    *,
    res: ProbeResult | None,
    admitted_items: Sequence[EvidenceItem] = (),
    error_name: str | None = None,
) -> tuple[str, list[str]]:
    """Build a concise <=240-char tool finding summary + safe citation ref tokens."""
    if error_name:
        if "ServiceUnavailable" in error_name or "SearchIndexUnavailable" in error_name:
            return (
                f"Không thể kết nối chỉ mục tìm kiếm vector ({error_name}) — bỏ qua các lượt lặp trùng.",
                [],
            )
        if "Timeout" in error_name:
            return (
                "Truy vấn quá thời gian chờ — chuyển hướng sang chiến lược gọn hơn.",
                [],
            )
        return (f"Lỗi truy xuất ({error_name}) — đã ghi nhận để điều chỉnh bước sau.", [])

    refs: list[str] = []
    for item in admitted_items:
        ref = str(item.ref or "").strip().lstrip("[").rstrip("]")
        if ref and re.fullmatch(r"(?:R\d+|S\d+|\d+)", ref, re.IGNORECASE) and ref.upper() not in refs:
            refs.append(ref.upper())
            if len(refs) >= 6:
                break

    docs: list[str] = []
    headings: list[str] = []
    for item in admitted_items:
        doc_title = friendly_doc_title(item.document_name, item.section_path)
        if doc_title and doc_title not in docs:
            docs.append(doc_title)
        hd = _leaf_heading(item.section_path)
        if hd and hd != doc_title and hd not in headings:
            headings.append(hd)

    if not docs and res is not None:
        for sec in res.sections[:6]:
            doc_title = friendly_doc_title(
                getattr(sec, "document_name", None),
                getattr(sec, "section_path", None),
            )
            if doc_title and doc_title not in docs:
                docs.append(doc_title)
            hd = _leaf_heading(getattr(sec, "section_path", None), getattr(sec, "title", None))
            if hd and hd != doc_title and hd not in headings:
                headings.append(hd)

    count = len(admitted_items)
    query = _truncate(str(probe.args.get("query") or probe.args.get("term") or ""), 72)

    if probe.kind == ProbeKind.SEMANTIC:
        prefix = f'Truy vấn "{query}"' if query else "Tìm kiếm ngữ nghĩa"
        if count == 0:
            summary = f"{prefix} · Không tìm thấy đoạn phù hợp mới."
        else:
            doc_str = ", ".join(docs[:2])
            hd_str = f" ({', '.join(headings[:2])})" if headings else ""
            summary = f"{prefix} → {count} đoạn từ {doc_str}{hd_str}."
    elif probe.kind == ProbeKind.EXACT_GREP:
        prefix = f'Khớp chính xác "{query}"' if query else "Tìm khớp chính xác"
        if count == 0:
            summary = f"{prefix} · Không có mục khớp nguyên văn."
        else:
            summary = f"{prefix} → {count} đoạn trong {', '.join(docs[:2])}."
    elif probe.kind in {ProbeKind.EXPAND, ProbeKind.READ_SECTION}:
        target_doc = docs[0] if docs else "tài liệu liên quan"
        target_hd = f" › {headings[0]}" if headings else ""
        if count == 0:
            summary = f"Đã kiểm tra ngữ cảnh liền kề tại {target_doc} (không có đoạn mới)."
        else:
            action = "Đọc mở rộng liền kề" if probe.kind == ProbeKind.EXPAND else "Đọc chi tiết mục"
            summary = f"{action}: {target_doc}{target_hd} (+{count} đoạn)."
    elif probe.kind == ProbeKind.CATALOG:
        cat_count = len(res.catalog_items) if res is not None else count
        cat_names = [
            str(
                c.get("display_title")
                or friendly_doc_title(
                    str(c.get("filename") or c.get("document_name") or c.get("title") or ""),
                    str((c.get("top_headings") or [""])[0] or ""),
                )
            )
            for c in (res.catalog_items[:4] if res is not None else [])
            if isinstance(c, dict)
        ]
        if cat_count > 0 and cat_names:
            summary = f"Danh mục tri thức: {cat_count} tài liệu ({', '.join(cat_names)})."
        else:
            summary = f"Quét danh mục tri thức: {cat_count} tài liệu khả dụng."
    elif probe.kind == ProbeKind.LINEAGE_CHECK:
        edges_n = len(res.lineage_edges) if res is not None else 0
        summary = (
            f"Phát hiện {edges_n} liên kết thay thế/xung đột giữa các phiên bản tài liệu."
            if edges_n > 0
            else "Kiểm tra lịch sử phiên bản: không phát hiện xung đột hoặc bản ghi đè."
        )
    elif probe.kind == ProbeKind.DELEGATE_REACT:
        op_count = len(res.operational_records) if res is not None else count
        summary = f"Truy vấn dữ liệu vận hành dự án → thu được {op_count} bản ghi."
    else:
        if count > 0 and docs:
            summary = f"Thu được {count} đoạn từ {', '.join(docs[:2])}."
        else:
            summary = f"Hoàn tất bước tra cứu ({count} mục)."

    return _truncate(summary, 236), refs


def build_assessment_thought(
    state: CognitiveState,
    *,
    ledger_item_count: int,
    distinct_docs: Sequence[str],
    fast_path: bool = False,
    round_index: int = 1,
    should_stop: bool = False,
    stop_reason: str = "",
    pivot_probes: Sequence[ProbeSpec] = (),
    infra_error: str | None = None,
) -> str:
    """Build transparent metacognitive self-assessment & decision reasoning."""
    lines: list[str] = []

    if infra_error:
        lines.append(
            f"• Sự cố hạ tầng tìm kiếm ({infra_error}): kho chỉ mục vector tạm thời không phản hồi."
        )
        lines.append(
            "→ Dừng vòng tra cứu bổ sung để tránh lặp vô ích và trả thông báo minh bạch cho người dùng."
        )
        return "\n".join(lines)

    mean_cov = state.mean_required_coverage()
    if fast_path:
        doc_preview = ", ".join(list(dict.fromkeys(d for d in distinct_docs if d))[:2]) or "kho tri thức dự án"
        lines.append(
            f"• Đánh giá nhanh (System 1): thu được {ledger_item_count} đoạn bằng chứng sát nghĩa từ {doc_preview}, độ phủ đạt {mean_cov:.0%} (vượt ngưỡng tin cậy)."
        )
        lines.append(
            "→ Không phát hiện lỗ hổng hay xung đột tài liệu — bỏ qua vòng tra cứu phụ để tổng hợp trả lời ngay."
        )
        return "\n".join(lines)

    header_label = (
        f"Đánh giá bằng chứng sau vòng {round_index}"
        if round_index >= 1
        else "Đánh giá bằng chứng ban đầu"
    )
    doc_count = len(dict.fromkeys(d for d in distinct_docs if d))
    lines.append(
        f"• {header_label}: đang có {ledger_item_count} đoạn bằng chứng từ {max(1, doc_count) if ledger_item_count else 0} tài liệu · Độ phủ trung bình {mean_cov:.0%}."
    )

    # Per-slot evaluation breakdown
    gaps_by_slot: dict[str, list[Gap]] = {}
    for g in state.gaps:
        if not g.resolved:
            gaps_by_slot.setdefault(g.slot_id, []).append(g)

    for idx, slot in enumerate(state.frame.contract.slots[:4], start=1):
        slot_q = _truncate(slot.question, 92)
        if slot.status == SlotStatus.COVERED:
            lines.append(f"  ✓ Ý {idx} ({slot.coverage:.0%}): Đủ bằng chứng — {slot_q}")
        elif slot.status == SlotStatus.CONFLICTED:
            lines.append(
                f"  ⚠ Ý {idx} ({slot.coverage:.0%}): Có xung đột giữa các tài liệu cần đối chiếu — {slot_q}"
            )
        elif slot.status == SlotStatus.UNANSWERABLE:
            lines.append(
                f"  ○ Ý {idx}: Tài liệu dự án chưa có dữ liệu trả lời trực tiếp — {slot_q}"
            )
        else:
            slot_gaps = gaps_by_slot.get(slot.id, [])
            detail = (slot.missing_detail or "").strip()
            if not detail and slot_gaps:
                first_gap = slot_gaps[0]
                if first_gap.missing_terms:
                    detail = f"thiếu chi tiết về {', '.join(first_gap.missing_terms[:3])}"
                else:
                    detail = _GAP_LABELS_VI.get(first_gap.type, first_gap.detail)
            reason_suffix = f" ({_truncate(detail, 110)})" if detail else ""
            lines.append(f"  ◐ Ý {idx} ({slot.coverage:.0%}): Cần bổ sung{reason_suffix} — {slot_q}")

    if pivot_probes:
        actions = list(
            dict.fromkeys(
                _PROBE_ACTION_VI.get(p.kind, p.kind.value)
                for p in pivot_probes
            )
        )
        lines.append(
            f"→ Chiến lược đào sâu tiếp theo: {', '.join(actions)} ({len(pivot_probes)} truy vấn song song)."
        )
    elif should_stop:
        if mean_cov >= 0.75:
            lines.append(
                "→ Kết luận đánh giá: Tất cả ý trọng tâm đã đạt ngưỡng bằng chứng — chuyển sang tổng hợp & kiểm chứng trích dẫn."
            )
        elif ledger_item_count > 0:
            lines.append(
                "→ Kết luận đánh giá: Đã khai thác tối đa dữ liệu có sẵn trong phạm vi dự án — tổng hợp các phần có bằng chứng và nêu rõ điểm còn thiếu."
            )
        else:
            lines.append(
                "→ Kết luận đánh giá: Chưa tìm thấy đoạn bằng chứng xác thực phù hợp trong kho tri thức dự án."
            )

    return "\n".join(lines)


def build_answer_verification_thought(
    state: CognitiveState,
    *,
    ledger_item_count: int,
    distinct_docs: Sequence[str],
    verification_status: str | None,
    answer_status: str,
    partial: bool,
    citation_count: int,
) -> str:
    """Build final synthesis & verification summary attached to the `answer` step."""
    doc_names = list(dict.fromkeys(d for d in distinct_docs if d))
    covered_slots = sum(1 for s in state.frame.contract.slots if s.status == SlotStatus.COVERED)
    grounded_slots = sum(
        1
        for s in state.frame.contract.slots
        if s.status == SlotStatus.COVERED or (s.status != SlotStatus.UNANSWERABLE and s.coverage > 0)
    )
    total_slots = max(1, len(state.frame.contract.slots))
    mean_cov = state.mean_required_coverage()

    if answer_status != "answered":
        return (
            "• Kiểm chứng đầu ra: Không đủ bằng chứng xác thực để khẳng định — kích hoạt chế độ từ chối an toàn (không suy diễn ngoài tài liệu)."
        )

    doc_summary = ", ".join(doc_names[:3]) if doc_names else "tài liệu dự án"
    if len(doc_names) > 3:
        doc_summary = f"{doc_summary} (+{len(doc_names) - 3} tài liệu khác)"

    ver_label = (
        "Đạt chuẩn (kiểm chứng trích dẫn tự động)"
        if (verification_status or "").startswith("verified")
        else "Đã rà soát đối chiếu nguồn"
    )
    if covered_slots == total_slots:
        coverage_line = f"Đủ bằng chứng cho {covered_slots}/{total_slots} ý hỏi (độ phủ TB {mean_cov:.0%})"
    elif grounded_slots > 0:
        coverage_line = (
            f"Đã đối chiếu bằng chứng cho {grounded_slots}/{total_slots} ý hỏi "
            f"(độ phủ TB {mean_cov:.0%}, đã ghi chú rõ chi tiết tài liệu chưa đề cập)"
        )
    else:
        coverage_line = f"Độ phủ trung bình {mean_cov:.0%}"

    lines = [
        f"• Bằng chứng đối chiếu: {citation_count or ledger_item_count} đoạn từ {max(1, len(doc_names))} tài liệu ({doc_summary}).",
        f"• {coverage_line} · Kiểm chứng: {ver_label}.",
    ]
    if partial:
        lines.append(
            "• Ghi chú minh bạch: Một số thông số/chi tiết không có trong tài liệu dự án đã được nêu rõ thay vì tự suy diễn."
        )
    if state.lineage_edges:
        lines.append(
            f"• Đã áp dụng quy tắc ưu tiên phiên bản/thẩm quyền trên {len(state.lineage_edges)} liên kết tài liệu."
        )
    return "\n".join(lines)
