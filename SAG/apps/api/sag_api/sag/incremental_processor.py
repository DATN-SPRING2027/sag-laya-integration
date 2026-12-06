"""zleap-sag 0.8.2 管线适配层。

0.8.2 将 load/extract 收敛为显式管线,本模块是 SAG 文档处理(ingest+extract)
与 zleap 管线公开 API 之间的适配:

- ``engine.ingest(...)``:Parse → Chunk → Index,返回 ``ChunkSetRef``
  (含 source_id / chunk_ids / generation_id / chunk_version);
- ``engine.extract(ref, ExtractionOptions, observer, cancellation)``:
  整批抽取,返回 ``EventSetRef``(event_ids / entity_ids / stats)。

SAG 职责(保留):断点持久化、暂停/取消、进度映射、与 Job 系统的对接。
zleap 职责(0.8.2 已内置,不再由 SAG 实现):实体数契约
(``ExtractionLimits.min_entities_per_event=1``)、修复重试(``max_retries``)、
无效事项过滤(``is_valid``)、代际替换语义。

临时行为差异(与 0.7.1 相比,带 REQ 标记,待 zleap 需求落地后消除):

- REQ-1/2(事件粒度过滤与修复):0.8.2 的契约校验与修复重试是批次粒度,
  SAG 不再做逐事件过滤(0.7.1 的 ``_require_event_entities`` /
  ``guarded_save_events`` monkeypatch 已删除);一个 chunk 修复耗尽会拒绝整批。
- REQ-3(逐块断点):0.8.2 一次 extract 覆盖全部 chunks(单代提交),
  SAG 不再逐块持久化断点;暂停/取消后恢复会整批重跑(LLM 成本回归)。
  zleap 提供代际 durable prepare/commit 公开入口后恢复逐块断点。
- REQ-4/5(schema 强化与 SQLite int64 防护):0.7.1 的
  ``_strengthen_event_entity_schema`` / ``_install_sqlite_integer_guard``
  monkeypatch 目标在 0.8.2 已不可达,shim 删除,待 zleap 内置。
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import unicodedata
from collections.abc import Awaitable, Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

from zleap.sag import DataEngine
from zleap.sag.pipeline import (
    CancellationToken,
    ChunkItem,
    ChunkOptions,
    ChunkSet,
    ChunkSetRef,
    ChunkStats,
    DocumentSource,
    ExtractionExecutionOptions,
    ExtractionLimits,
    ExtractionOptions,
    FileSource,
    IndexOptions,
    RelatedEventContextOptions,
    SourceDescriptor,
    SourceReference,
    SourceType,
    WriteStatus,
)
from zleap.sag.pipeline.errors import PipelineCancelledError
from zleap.sag.pipeline.events import StageEvent, StageEventType, StageName

from sag_api.core.logging import get_logger
from sag_api.sag.dto import ProcessCheckpoint, ProcessOutcome

CheckpointCallback = Callable[[ProcessCheckpoint], Awaitable[None]]
PauseCheck = Callable[[], Awaitable[bool]]
StageCallback = Callable[[str], Awaitable[None]]

log = get_logger("sag.incremental")

_VIETNAMESE_DIACRITICS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬÈÉẺẼẸỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢÙÚỦŨỤỪỨỬỮỰỲÝỶỸỴ"
)
_VIETNAMESE_EXCLUSIVE_DIACRITICS = _VIETNAMESE_DIACRITICS - frozenset(
    "àáâèéêìíòóôùúýÀÁÂÈÉÊÌÍÒÓÔÙÚÝ"
)


def detect_document_language(text: str, configured: str | None = None) -> str:
    """Resolve extraction prompt language from explicit setting or NFC-normalized script ratios."""
    if configured is not None:
        normalized_cfg = str(configured).strip().lower()
        if normalized_cfg in {"en", "zh", "vi"}:
            return normalized_cfg
        if normalized_cfg and normalized_cfg != "auto":
            raise ValueError(f"Unsupported sag_language: {configured!r}")
    normalized_text = unicodedata.normalize("NFC", text or "")
    cjk_count = 0
    vi_diacritic_count = 0
    vi_exclusive_count = 0
    latin_alpha_count = 0
    for ch in normalized_text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            cjk_count += 1
        elif ch.isalpha():
            latin_alpha_count += 1
            if ch in _VIETNAMESE_DIACRITICS:
                vi_diacritic_count += 1
                if ch in _VIETNAMESE_EXCLUSIVE_DIACRITICS:
                    vi_exclusive_count += 1
    total_alpha = cjk_count + latin_alpha_count
    if total_alpha == 0:
        return "en"
    cjk_ratio = cjk_count / total_alpha
    vi_diacritic_ratio = vi_diacritic_count / total_alpha
    has_zh_signal = cjk_ratio >= 0.05 or (cjk_count >= 2 and cjk_ratio >= 0.02)
    has_vi_signal = (
        vi_diacritic_ratio >= 0.05
        or (vi_exclusive_count >= 1 and vi_diacritic_ratio >= 0.02)
    )
    if has_zh_signal and has_vi_signal:
        return "zh" if cjk_ratio >= vi_diacritic_ratio else "vi"
    if has_zh_signal:
        return "zh"
    if has_vi_signal:
        return "vi"
    return "en"


_PROMPT_MANAGER_OVERRIDE: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "sag_extract_prompt_manager", default=None
)
_PROMPT_MANAGER_CACHE_LOCK = threading.Lock()
_PROMPT_MANAGER_CACHE: dict[tuple[str, str], Any] = {}
_SCOPED_PROMPT_INSTALL_LOCK = threading.Lock()


class ScopedPromptManager:
    """Coroutine-safe PromptManager facade backed by immutable per-language instances.

    Reads from the current asyncio task's ContextVar override when active and otherwise
    delegates to the wrapped base PromptManager without ever mutating shared caches.
    """

    def __init__(self, base: Any) -> None:
        object.__setattr__(self, "_base", base)

    @property
    def _active(self) -> Any:
        override = _PROMPT_MANAGER_OVERRIDE.get()
        return override if override is not None else object.__getattribute__(self, "_base")

    @property
    def base(self) -> Any:
        return object.__getattribute__(self, "_base")

    @property
    def language(self) -> str:
        return str(self._active.language)

    @property
    def prompts_dir(self) -> Any:
        return self._active.prompts_dir

    @property
    def templates(self) -> dict[str, Any]:
        return self._active.templates

    @property
    def template_data(self) -> dict[str, Any]:
        return self._active.template_data

    def get(self, name: str) -> Any:
        return self._active.get(name)

    def render(self, name: str, **kwargs: Any) -> str:
        return self._active.render(name, **kwargs)

    def has(self, name: str) -> bool:
        return self._active.has(name)

    def list_templates(self) -> list[str]:
        return self._active.list_templates()

    def get_template_config(self, name: str, *, test_mode: bool = False) -> dict[str, Any]:
        return self._active.get_template_config(name, test_mode=test_mode)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._active, name)


def ensure_scoped_prompt_manager(engine: Any) -> ScopedPromptManager | None:
    """Idempotently wrap engine.resources.prompts (and engine._extractor.prompt_manager)
    in a coroutine-isolated ScopedPromptManager without mutating the base PromptManager.
    """
    resources = getattr(engine, "resources", None)
    if resources is None:
        return None
    current = getattr(resources, "prompts", None)
    if current is None:
        return None
    with _SCOPED_PROMPT_INSTALL_LOCK:
        current = getattr(resources, "prompts", None)
        if current is None:
            return None
        if isinstance(current, ScopedPromptManager):
            scoped = current
        else:
            scoped = ScopedPromptManager(current)
            resources.prompts = scoped
        extractor = getattr(engine, "_extractor", None)
        if extractor is not None and getattr(extractor, "prompt_manager", None) is not scoped:
            extractor.prompt_manager = scoped
        return scoped


def _get_immutable_prompt_manager(base_pm: Any, language: str) -> Any:
    """Return a cached immutable PromptManager for (prompts_dir, language) without mutating base_pm."""
    if getattr(base_pm, "language", None) == language:
        return base_pm
    prompts_dir = getattr(base_pm, "prompts_dir", None)
    cache_key = (str(prompts_dir or ""), language)
    with _PROMPT_MANAGER_CACHE_LOCK:
        cached = _PROMPT_MANAGER_CACHE.get(cache_key)
        if cached is not None:
            return cached
    from zleap.sag.core.prompt.manager import PromptManager

    created = (
        PromptManager(prompts_dir=prompts_dir, language=language)
        if isinstance(prompts_dir, Path)
        else PromptManager(language=language)
    )
    with _PROMPT_MANAGER_CACHE_LOCK:
        return _PROMPT_MANAGER_CACHE.setdefault(cache_key, created)


_KNOWLEDGE_EVENT_REQUIREMENTS = {
    "zh": (
        '对于书籍、报告、论文等非新闻文档，"事项"也包括可独立理解的观点、事实、定义、\n'
        "机制、因果关系、论证和结论，不要求必须包含日期、人物动作或新闻事件。\n"
        "只有目录、页眉页脚、广告、乱码、纯链接，或确实与文档主题无关的片段才可返回空结果；\n"
        "正文只要包含可复用的知识，就至少保留一个有效的顶级事项。\n"
        "每个事项的内容保持精炼（1 到 3 句事实陈述，保留精确数字、指标和标识），不要整段照抄。\n"
        '每个实体必须严格使用 {"type":"实体类型","name":"实体名称","description":"作用说明"}；\n'
        "有效实体类型为：person, organization, location, topic, product, time, event, other\n"
        "（法律、规范、任务、指标或概念请使用 'topic' 或 'other'）。\n"
        "禁止把实体类型写成字段名，例如不能输出\n"
        '{"location":"中东","name":"中东","description":"地区"}。'
    ),
    "vi": (
        'Đối với sách, báo cáo, tài liệu kỹ thuật không phải tin tức, một "sự kiện" (event) cũng bao gồm '
        "các quan điểm, dữ kiện, định nghĩa, cơ chế, quan hệ nhân quả, lập luận và kết luận có thể hiểu độc lập, "
        "không bắt buộc phải chứa ngày tháng hay hành động nhân vật.\n"
        "Chỉ mục lục, đầu/chân trang, quảng cáo, văn bản lỗi mã hóa, liên kết rời rạc hoặc đoạn hoàn toàn không liên quan "
        "mới được trả về rỗng; bất kỳ đoạn chính nào chứa tri thức tái sử dụng đều phải giữ lại ít nhất một sự kiện hợp lệ.\n"
        "Giữ nội dung mỗi sự kiện súc tích (1 đến 3 câu sự thật, bảo toàn chính xác số liệu, chỉ số và mã định danh), không sao chép nguyên văn cả đoạn.\n"
        'Mỗi thực thể bắt buộc dùng đúng cấu trúc {"type":"loại thực thể","name":"tên thực thể","description":"mô tả vai trò"}.\n'
        "Các loại thực thể hợp lệ: person, organization, location, topic, product, time, event, other "
        "(dùng 'topic' hoặc 'other' cho quy định, chính sách, nhiệm vụ, chỉ số hoặc khái niệm).\n"
        'Không dùng tên loại thực thể làm tên trường, ví dụ không xuất {"location":"Hà Nội","name":"Hà Nội","description":"thành phố"}.'
    ),
    "en": (
        'For books, reports, papers, and other non-news documents, an "event" also includes\n'
        "independently understandable viewpoints, facts, definitions, mechanisms, causal\n"
        "relationships, arguments, and conclusions. It does not need to include a date, a person's\n"
        "action, or a news event.\n"
        "Only tables of contents, headers, footers, advertisements, corrupted text, standalone links,\n"
        "or fragments genuinely unrelated to the document topic may return an empty result. Retain at\n"
        "least one valid top-level event whenever the main text contains reusable knowledge.\n"
        "Keep each event's content concise (1 to 3 factual sentences preserving exact numbers, metrics,\n"
        "and identifiers) rather than copying the entire chunk verbatim.\n"
        "Every entity must strictly use\n"
        '{"type":"entity type","name":"entity name","description":"role description"}.\n'
        "Valid entity types are: person, organization, location, topic, product, time, event, other "
        "(use 'topic' or 'other' for laws, regulations, tasks, metrics, or concepts).\n"
        "Do not use an entity type as a field name. For example, do not output\n"
        '{"location":"Middle East","name":"Middle East","description":"region"}.'
    ),
}

_CONCISE_RULES = {
    "zh": (
        "每个分块最多提取 {max_events} 个高价值事项，每个事项最多包含 {max_entities} 个核心实体；"
        "事项内容保持精炼（1-2 句），实体说明简明扼要（不超过 15 字）。"
    ),
    "vi": (
        "Trích xuất tối đa {max_events} sự kiện có giá trị thông tin cao cho mỗi đoạn và tối đa "
        "{max_entities} thực thể cốt lõi cho mỗi sự kiện; giữ nội dung sự kiện ngắn gọn (1-2 câu) "
        "và mô tả thực thể súc tích (dưới 15 từ)."
    ),
    "en": (
        "Extract at most {max_events} high-signal events per chunk and at most {max_entities} core entities per event; "
        "keep event content brief (1-2 sentences) and entity descriptions concise (under 15 words)."
    ),
}

# 进度观察节流:避免把 zleap 的每个 progress 事件都转换成一次 DB 断点写入。
_PROGRESS_COMMIT_EVERY = 5


class IncrementalDocumentProcessor:
    def __init__(
        self,
        engine: DataEngine,
        source_config_id: str,
        *,
        max_concurrency: int,
        chunk_max_tokens: int = 1_000,
        chunk_mode: str = "standard",
        document_title: str | None = None,
        max_entities_per_event: int = 20,
        write_event_entity_vectors: bool = False,
        event_entity_attempts: int = 2,
        extraction_profile: str = "concise",
        document_version_id: str | None = None,
        extract_events: bool = False,
        configured_language: str | None = None,
        concise_max_events_per_chunk: int = 3,
    ) -> None:
        self._engine = engine
        self._source_config_id = source_config_id
        self._max_concurrency = max(1, min(100, max_concurrency))
        self._chunk_max_tokens = chunk_max_tokens
        self._chunk_mode = chunk_mode if chunk_mode in {"standard", "heading_strict"} else "standard"
        self._document_title = (document_title or "").strip()
        self._max_entities_per_event = max(1, min(20, max_entities_per_event))
        self._write_event_entity_vectors = bool(write_event_entity_vectors)
        self._extraction_profile = extraction_profile if extraction_profile in {"standard", "concise"} else "concise"
        self._document_version_id = document_version_id
        self._extract_events = extract_events
        self._configured_language = configured_language
        self._concise_max_events_per_chunk = max(1, min(20, int(concise_max_events_per_chunk)))
        self._detected_language: str | None = None

        # 0.8.2 已内置契约与修复重试:
        # - event_entity_attempts → zleap ExtractionOptions.max_retries(默认 5)接管。
        self._event_entity_attempts = max(1, min(3, event_entity_attempts))

    async def _sample_language(self, path: str | Path | None) -> None:
        if path is not None:
            file_path = Path(path)
            try:
                if file_path.is_file():
                    def _read_head() -> str:
                        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
                            return f.read(4096)

                    sample = await asyncio.to_thread(_read_head)
                    if sample.strip():
                        self._detected_language = detect_document_language(
                            sample, configured=self._configured_language
                        )
                        return
            except Exception:  # noqa: BLE001
                pass
        if self._document_title:
            self._detected_language = detect_document_language(
                self._document_title, configured=self._configured_language
            )
        elif self._configured_language:
            self._detected_language = detect_document_language(
                "", configured=self._configured_language
            )

    # ── 主流程 ────────────────────────────────────────────────────────────
    async def process(
        self,
        path: str | Path | None,
        *,
        checkpoint: ProcessCheckpoint,
        on_checkpoint: CheckpointCallback,
        should_pause: PauseCheck,
        on_stage: StageCallback | None = None,
        original_path: str | Path | None = None,
    ) -> ProcessOutcome:
        current = checkpoint.model_copy(deep=True)
        await self._sample_language(path)

        # 阶段 1:解析 → 切块 → 落库(仅在断点尚未建立时)
        if not current.chunk_ids:
            if path is None:
                raise RuntimeError("文档尚未切片，无法从断点继续")
            if on_stage:
                await on_stage("loading")
            await self._ingest(current, path, on_checkpoint, original_path=original_path)

        chunk_set = self._chunk_set_ref(current)

        if not self._extract_events:
            return ProcessOutcome(
                source_id=current.source_id,
                chunk_count=len(current.chunk_ids),
                chunk_ids=list(current.chunk_ids),
            )

        # 阶段 2:整批抽取(0.8.2 批次粒度;REQ-3 落地前不逐块断点)
        if on_stage:
            await on_stage("extracting")
        cancelled, events = await self._extract(current, chunk_set, should_pause, on_checkpoint)
        paused = cancelled or bool(current.processed_chunk_ids) and len(current.processed_chunk_ids) < len(
            current.chunk_ids
        )

        if not cancelled and events is not None:
            current.event_ids = list(events.event_ids)
            current.event_count = events.event_count
            current.processed_chunk_ids = list(chunk_set.chunk_ids)
            await on_checkpoint(current.model_copy(deep=True))

        return ProcessOutcome(
            source_id=current.source_id,
            chunk_count=len(current.chunk_ids),
            event_count=current.event_count,
            chunk_ids=list(current.chunk_ids),
            event_ids=list(current.event_ids),
            processed_chunk_ids=list(current.processed_chunk_ids),
            eventless_chunk_ids=list(current.eventless_chunk_ids),
            token_usage=current.token_usage,
            paused=paused,
        )

    async def _ingest_from_canonical_search_units(
        self,
        current: ProcessCheckpoint,
        descriptor: SourceDescriptor,
        on_checkpoint: CheckpointCallback,
    ) -> bool:
        """Reuse canonical SearchUnits from Phase 2C so the document is never chunked twice."""
        if not self._document_version_id or not hasattr(self._engine, "_index"):
            return False
        relational = getattr(getattr(self._engine, "resources", None), "relational", None)
        if relational is None or not callable(getattr(relational, "session_factory", None)):
            return False

        from sqlalchemy import select

        from sag_api.db.models.routing_rag import CanonicalBlock, SearchUnit

        session_factory = relational.session_factory()
        async with session_factory() as session:
            blocks = list(
                (
                    await session.scalars(
                        select(CanonicalBlock)
                        .where(CanonicalBlock.document_version_id == self._document_version_id)
                        .order_by(CanonicalBlock.ordinal)
                    )
                ).all()
            )
            units = list(
                (
                    await session.scalars(
                        select(SearchUnit).where(
                            SearchUnit.document_version_id == self._document_version_id
                        )
                    )
                ).all()
            )
        if not blocks or not units:
            return False

        from sag_api.services.search_index_service import resolve_search_unit_text

        block_index_by_id = {b.id: idx for idx, b in enumerate(blocks)}
        units.sort(
            key=lambda u: (
                block_index_by_id.get(u.block_from_id, 0),
                u.char_start if u.char_start is not None else 0,
                int(u.page_from or 0),
                str(u.id),
            )
        )

        chunk_items: list[ChunkItem] = []
        for idx, unit in enumerate(units):
            start_idx = block_index_by_id.get(unit.block_from_id, 0)
            end_idx = block_index_by_id.get(unit.block_to_id, start_idx)
            if end_idx < start_idx:
                start_idx, end_idx = end_idx, start_idx
            unit_blocks = blocks[start_idx : end_idx + 1]
            combined_text = resolve_search_unit_text(unit, unit_blocks).strip()
            if not combined_text:
                continue
            heading = (unit.section_path or self._document_title or f"Section {idx + 1}").strip()[:500]
            rank = len(chunk_items)
            chunk_items.append(
                ChunkItem(
                    client_key=f"chunk-{rank}",
                    rank=rank,
                    heading=heading,
                    content=combined_text,
                    raw_content=combined_text,
                    chunk_type="TEXT",
                    references=(
                        SourceReference(
                            reference_type="block",
                            key=str(unit.id),
                            order=rank,
                            metadata={},
                        ),
                    ),
                    sections=(),
                    token_count=unit.token_count,
                    metadata={
                        "search_unit_id": str(unit.id),
                        "section_path": unit.section_path or "",
                    },
                )
            )

        if not chunk_items:
            return False

        index_descriptor = descriptor.model_copy(
            update={"data_source_id": self._source_config_id}
        )
        if getattr(self._engine, "_components", None) is None and callable(
            getattr(self._engine, "_ensure_source", None)
        ):
            self._engine._data_source_id = self._source_config_id
            await self._engine._ensure_source()

        source_version = sha256(
            "\n".join(u.content_hash for u in units).encode("utf-8")
        ).hexdigest()[:32]
        chunk_version = sha256(
            f"canonical-search-units:{self._document_version_id}:{len(chunk_items)}".encode()
        ).hexdigest()[:32]

        chunk_set_input = ChunkSet(
            descriptor=index_descriptor,
            source_version=source_version,
            chunk_version=chunk_version,
            chunks=tuple(chunk_items),
            units=(),
            stats=ChunkStats(
                input_units=len(blocks),
                chunk_count=len(chunk_items),
                token_count=sum(item.token_count or 0 for item in chunk_items),
            ),
            metadata={"chunker_implementation": "canonical_search_units_v1"},
        )
        chunk_set = await self._engine._index(
            chunk_set_input,
            index_descriptor,
            IndexOptions(
                embedding_batch_size=100,
                vector_batch_size=500,
            ),
        )
        current.source_id = chunk_set.source_id
        current.chunk_ids = list(chunk_set.chunk_ids)
        current.generation_id = chunk_set.generation_id
        current.chunk_version = chunk_set.chunk_version
        current.source_version = chunk_set.source_version
        current.processed_chunk_ids = []
        current.event_count = 0
        current.event_ids = []
        current.eventless_chunk_ids = []
        current.token_usage = 0
        if current.source_id:
            try:
                from sqlalchemy import update

                from sag_api.db.models import Document

                async with session_factory() as session:
                    ver = await session.get(
                        __import__("sag_api.db.models", fromlist=["DocumentVersion"]).DocumentVersion,
                        self._document_version_id,
                    )
                    if ver and ver.document_id:
                        await session.execute(
                            update(Document)
                            .where(Document.id == ver.document_id, Document.sag_source_id.is_(None))
                            .values(sag_source_id=str(current.source_id))
                        )
                        await session.commit()
            except Exception:  # noqa: BLE001
                pass
        await on_checkpoint(current.model_copy(deep=True))
        log.info(
            "Reused canonical SearchUnits for SAG index source_config_id=%s source_id=%s chunks=%d",
            self._source_config_id,
            current.source_id,
            len(current.chunk_ids),
        )
        return True

    async def _ingest(
        self,
        current: ProcessCheckpoint,
        path: str | Path,
        on_checkpoint: CheckpointCallback,
        *,
        original_path: str | Path | None = None,
    ) -> None:
        """Parse → Chunk → Index;把 ChunkSetRef 的定位信息固化进断点。"""
        descriptor = SourceDescriptor(
            source_type=SourceType.ARTICLE,
            title=self._document_title or None,
        )
        is_spreadsheet = original_path is not None and Path(original_path).suffix.lower() in {".xls", ".xlsx"}
        if not is_spreadsheet and await self._ingest_from_canonical_search_units(
            current, descriptor, on_checkpoint
        ):
            return

        source: str | DocumentSource = str(path)
        if is_spreadsheet and original_path is not None:
            original = Path(original_path)
            # Canonical Markdown alone cannot recover merged cells or record boundaries.
            content = await asyncio.to_thread(Path(path).read_text, encoding="utf-8")
            original_bytes = await asyncio.to_thread(original.read_bytes)
            source = DocumentSource(
                content=content,
                original_file=FileSource(path=str(original), format_hint=original.suffix.lower().lstrip(".")),
                original_sha256=sha256(original_bytes).hexdigest(),
                descriptor=descriptor,
                format_hint="markdown",
            )
        chunk_set = await self._engine.ingest(
            source,
            descriptor=descriptor,
            chunk_options=ChunkOptions(
                # heading_strict in 0.12.0 drops record-group metadata.
                strategy="standard" if isinstance(source, DocumentSource) else self._chunk_mode,  # type: ignore[arg-type]
                max_tokens=self._chunk_max_tokens,
            ),
            index_options=IndexOptions(
                embedding_batch_size=100,
                vector_batch_size=500,
            ),
        )
        current.source_id = chunk_set.source_id
        current.chunk_ids = list(chunk_set.chunk_ids)
        current.generation_id = chunk_set.generation_id
        current.chunk_version = chunk_set.chunk_version
        current.source_version = chunk_set.source_version
        current.processed_chunk_ids = []
        current.event_count = 0
        current.event_ids = []
        current.eventless_chunk_ids = []
        current.token_usage = 0
        if current.source_id and self._document_version_id:
            try:
                from sqlalchemy import update

                from sag_api.core.db import SessionLocal
                from sag_api.db.models import Document, DocumentVersion

                async with SessionLocal() as session:
                    ver = await session.get(DocumentVersion, self._document_version_id)
                    if ver and ver.document_id:
                        await session.execute(
                            update(Document)
                            .where(Document.id == ver.document_id, Document.sag_source_id.is_(None))
                            .values(sag_source_id=str(current.source_id))
                        )
                        await session.commit()
            except Exception:  # noqa: BLE001
                pass
        await on_checkpoint(current.model_copy(deep=True))
        log.info(
            "文档切片完成 source_config_id=%s source_id=%s chunks=%d generation=%s",
            self._source_config_id,
            current.source_id,
            len(current.chunk_ids),
            current.generation_id,
        )

    def _chunk_set_ref(self, current: ProcessCheckpoint) -> ChunkSetRef:
        """从断点重建 ChunkSetRef；普通 ingest 的 generation_id 可为空。"""
        if not current.chunk_version:
            raise RuntimeError("断点缺少 chunk_version，无法重建 ChunkSetRef；请重新处理文档")
        if current.source_id is None:
            raise RuntimeError("断点缺少 source_id，无法重建 ChunkSetRef")
        return ChunkSetRef(
            data_source_id=self._source_config_id,
            source_type=SourceType.ARTICLE,
            source_id=current.source_id,
            source_version=current.source_version or "",
            chunk_version=current.chunk_version,
            generation_id=current.generation_id,
            chunk_ids=tuple(current.chunk_ids),
            client_key_to_chunk_id={},
            relation_status=WriteStatus.SUCCEEDED,
            vector_status=WriteStatus.SUCCEEDED,
        )

    async def _extract(
        self,
        current: ProcessCheckpoint,
        chunk_set: ChunkSetRef,
        should_pause: PauseCheck,
        on_checkpoint: CheckpointCallback,
    ) -> tuple[bool, Any]:
        """整批抽取;暂停由 CancellationToken + 后台轮询驱动,进度经 observer 透出。"""
        scoped_pm = ensure_scoped_prompt_manager(self._engine)
        base_pm = (
            scoped_pm.base
            if scoped_pm is not None
            else getattr(getattr(self._engine, "resources", None), "prompts", None)
        )
        detected = (
            self._detected_language
            or self._configured_language
            or getattr(base_pm, "language", None)
            or "en"
        )
        # zleap-sag==0.12.0 PromptManager._normalize_language only accepts
        # Literal["zh", "en"] and raises PromptError on "vi"; map "vi" -> "en"
        # strictly at this third-party adapter boundary.
        prompt_lang = "zh" if detected == "zh" else "en"
        override_pm = (
            _get_immutable_prompt_manager(base_pm, prompt_lang)
            if base_pm is not None
            and hasattr(base_pm, "prompts_dir")
            and hasattr(base_pm, "language")
            else None
        )
        rule_lang = detected if detected in _CONCISE_RULES else prompt_lang
        requirements = _KNOWLEDGE_EVENT_REQUIREMENTS.get(
            rule_lang, _KNOWLEDGE_EVENT_REQUIREMENTS[prompt_lang]
        )

        is_concise = self._extraction_profile == "concise"
        concise_rule = _CONCISE_RULES[rule_lang].format(
            max_events=self._concise_max_events_per_chunk,
            max_entities=self._max_entities_per_event,
        )
        rules = (requirements, concise_rule) if is_concise else (requirements,)
        options = ExtractionOptions(
            source_type="article",
            contract="minimal" if is_concise else "rich",
            max_retries=self._event_entity_attempts,
            # Keep (20, 1, 20) so zleap.sag's ExtractionPromptComposer preserves few-shot JSON examples
            limits=ExtractionLimits(
                max_events_per_chunk=20,
                min_entities_per_event=1,
                max_entities_per_event=20,
            ),
            related_events=RelatedEventContextOptions(
                enabled=not is_concise,
            ),
            execution=ExtractionExecutionOptions(
                max_concurrency=self._max_concurrency,
                embedding_batch_size=100,
                vector_batch_size=500,
                write_entity_vectors=self._write_event_entity_vectors,
                write_event_entity_vectors=self._write_event_entity_vectors,
            ),
            guidance_rules=rules,
        )
        cancellation = CancellationToken()

        async def poll_pause() -> None:
            while not cancellation.is_cancelled:
                try:
                    if await should_pause():
                        cancellation.cancel()
                        return
                except Exception:  # noqa: BLE001 - 暂停探测失败按不暂停处理
                    pass
                await asyncio.sleep(1.0)

        poller = asyncio.create_task(poll_pause())
        last_committed_progress = -1

        async def observer(event: StageEvent) -> None:
            nonlocal last_committed_progress
            if event.stage != StageName.EXTRACT or event.type != StageEventType.PROGRESS:
                return
            completed = event.completed or 0
            total = event.total or len(chunk_set.chunk_ids)
            if completed < last_committed_progress:
                return
            current.processed_chunk_ids = list(chunk_set.chunk_ids[:completed])
            if total and (completed % _PROGRESS_COMMIT_EVERY == 0 or completed >= total):
                last_committed_progress = completed
                await on_checkpoint(current.model_copy(deep=True))

        prompt_token = (
            _PROMPT_MANAGER_OVERRIDE.set(override_pm)
            if override_pm is not None
            else None
        )
        try:
            events = await self._engine.extract(
                chunk_set,
                options,
                observer=observer,
                cancellation=cancellation,
            )
        except PipelineCancelledError:
            log.info("抽取已取消 source_config_id=%s", self._source_config_id)
            return True, None
        except asyncio.CancelledError:
            raise
        finally:
            if prompt_token is not None:
                _PROMPT_MANAGER_OVERRIDE.reset(prompt_token)
            poller.cancel()
            try:
                await poller
            except BaseException:  # noqa: BLE001 - 取消后的 CancelledError 也属预期
                pass

        stats = dict(getattr(events, "stats", {}) or {})
        current.token_usage = int(stats.get("token_usage", 0) or 0)
        # 0.8.2 统计含 zero_event_chunks(整批抽取下语义与 0.7.1 的逐块 eventless 对齐)
        zero_chunks = stats.get("zero_event_chunks", [])
        if isinstance(zero_chunks, (list, tuple)):
            current.eventless_chunk_ids = [str(item) for item in zero_chunks]
        return False, events
