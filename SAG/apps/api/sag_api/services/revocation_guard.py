"""Live post-generation revocation guard and distributed Redis revocation-epoch helper (W35-02 / GAP-SEC-02).

Provides:
1. ``verify_live_evidence_authorization``: fast indexed-PK PostgreSQL check verifying that every
   cited/context ``DocumentVersion`` and ``Source`` is still active, unrevoked, knowledge-eligible,
   temporally valid, and mapped/scoped to the active ``VerifiedPrincipal``. Fails closed on ANY
   revocation, scope mismatch, or database/authorization lookup error.
2. Distributed Redis revocation-epoch counter + pub/sub broadcaster (``bump_revocation_epoch``,
   ``get_revocation_epoch``, ``is_version_or_project_revoked``) with automatic in-process and
   database fallback when Redis is unconfigured or temporarily unavailable.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import unquote, urlsplit

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.models import (
    Document,
    DocumentVersion,
    Job,
    Source,
    SourceProjectMapping,
)
from sag_api.enums import DocumentStatus, JobStatus, JobType

log = get_logger("revocation_guard")

REVOKED_IN_FLIGHT_REASON = "source_revoked_in_flight"

_BLOCKED_DOCUMENT_STATUSES = (
    DocumentStatus.DELETING,
    DocumentStatus.DELETE_FAILED,
    DocumentStatus.PAUSING,
    DocumentStatus.PAUSED,
    DocumentStatus.FAILED,
)
BLOCKED_VERSION_STATUSES: tuple[str, ...] = (
    "REVOKED",
    "DRAFT",
    "PENDING_REVIEW",
    "CHANGES_REQUESTED",
    "REJECTED",
    "ARCHIVED",
    "FAILED",
    "DELETED",
    "INELIGIBLE",
)
_BLOCKED_VERSION_STATUSES = BLOCKED_VERSION_STATUSES
_READY_SEARCH_STATUSES = ("READY", "SEARCH_READY")

# Process-local fallback state (thread-safe; always kept >= Redis epoch when observed).
_LOCAL_LOCK = threading.RLock()
_LOCAL_PROJECT_EPOCHS: dict[str, int] = {}
_LOCAL_REVOKED_VERSIONS: dict[str, float] = {}
_LOCAL_REVOKED_DOCUMENTS: dict[str, float] = {}
_LOCAL_REVOKED_TTL_SECONDS = 86_400.0
_REDIS_COMMAND_TIMEOUT_SECONDS = 0.5
_LOCAL_PRINCIPAL_INSTANCE_ID = f"local-{secrets.token_hex(8)}"
_LOCAL_PRINCIPAL_EPOCHS: dict[str, int] = {}


@dataclass(frozen=True, slots=True)
class LiveAuthorizationResult:
    """Outcome of a live post-generation / pre-emit authorization check."""

    authorized: bool
    reason: str | None = None
    revoked_version_ids: tuple[str, ...] = ()
    revoked_source_ids: tuple[str, ...] = ()
    error: str | None = None
    latency_ms: float = 0.0


def _as_utc(value: datetime | None) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _redis_config() -> tuple[str | None, str]:
    """Read optional Redis URL and key prefix dynamically from environment."""
    raw_url = (
        os.environ.get("SAG_REDIS_URL")
        or os.environ.get("SAG_REVOCATION_REDIS_URL")
        or ""
    ).strip()
    prefix = (
        os.environ.get("SAG_REDIS_KEY_PREFIX")
        or os.environ.get("SAG_REVOCATION_REDIS_PREFIX")
        or "sag:"
    ).strip()
    if prefix and not prefix.endswith(":"):
        prefix = f"{prefix}:"
    return (raw_url or None), (prefix or "sag:")


def _parse_redis_url(redis_url: str) -> tuple[str, int, int, str | None, str | None]:
    parsed = urlsplit(redis_url)
    scheme = (parsed.scheme or "redis").lower()
    if scheme not in {"redis", "rediss"}:
        raise ValueError(f"Unsupported Redis scheme: {scheme}")
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 6379)
    db_path = (parsed.path or "").lstrip("/")
    db = int(db_path) if db_path else 0
    username = unquote(parsed.username) if parsed.username is not None else None
    password = unquote(parsed.password) if parsed.password is not None else None
    return host, port, db, username, password


def _encode_resp_command(*parts: str | bytes | int) -> bytes:
    encoded_parts = [
        p if isinstance(p, bytes) else str(p).encode("utf-8")
        for p in parts
    ]
    chunks = [f"*{len(encoded_parts)}\r\n".encode("ascii")]
    for part in encoded_parts:
        chunks.append(f"${len(part)}\r\n".encode("ascii"))
        chunks.append(part)
        chunks.append(b"\r\n")
    return b"".join(chunks)


async def _read_resp_value(reader: asyncio.StreamReader) -> Any:
    line = await reader.readline()
    if not line:
        raise ConnectionError("Redis connection closed")
    prefix = line[:1]
    body = line[1:].rstrip(b"\r\n")
    if prefix == b"+":
        return body.decode("utf-8", errors="replace")
    if prefix == b"-":
        raise RuntimeError(f"Redis error: {body.decode('utf-8', errors='replace')}")
    if prefix == b":":
        return int(body)
    if prefix == b"$":
        length = int(body)
        if length < 0:
            return None
        payload = await reader.readexactly(length + 2)
        return payload[:-2].decode("utf-8", errors="replace")
    if prefix == b"*":
        count = int(body)
        if count < 0:
            return None
        items = []
        for _ in range(count):
            items.append(await _read_resp_value(reader))
        return items
    raise RuntimeError("Invalid RESP frame from Redis")


_REDIS_POOL_MAX_IDLE_PER_URL = 16
_REDIS_LOOP_POOLS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[str, deque[tuple[asyncio.StreamReader, asyncio.StreamWriter]]],
] = weakref.WeakKeyDictionary()


def _get_redis_pool(
    redis_url: str,
) -> deque[tuple[asyncio.StreamReader, asyncio.StreamWriter]]:
    loop = asyncio.get_running_loop()
    per_loop = _REDIS_LOOP_POOLS.get(loop)
    if per_loop is None:
        per_loop = {}
        _REDIS_LOOP_POOLS[loop] = per_loop
    pool = per_loop.get(redis_url)
    if pool is None:
        pool = deque()
        per_loop[redis_url] = pool
    return pool


async def _close_redis_writer(writer: asyncio.StreamWriter) -> None:
    try:
        writer.close()
        await writer.wait_closed()
    except Exception:  # noqa: BLE001
        pass


async def _open_authenticated_redis_connection(
    redis_url: str,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    host, port, db, username, password = _parse_redis_url(redis_url)
    use_ssl = urlsplit(redis_url).scheme.lower() == "rediss"
    reader, writer = await asyncio.open_connection(host, port, ssl=use_ssl or None)
    try:
        preamble: list[tuple[str | bytes | int, ...]] = []
        if password is not None:
            if username:
                preamble.append(("AUTH", username, password))
            else:
                preamble.append(("AUTH", password))
        if db != 0:
            preamble.append(("SELECT", db))
        if preamble:
            writer.write(b"".join(_encode_resp_command(*cmd) for cmd in preamble))
            await writer.drain()
            for _ in preamble:
                await _read_resp_value(reader)
        return reader, writer
    except BaseException:
        await _close_redis_writer(writer)
        raise


async def _exec_redis_commands(
    redis_url: str,
    commands: Sequence[tuple[str | bytes | int, ...]],
    *,
    timeout: float = _REDIS_COMMAND_TIMEOUT_SECONDS,
) -> list[Any]:
    """Execute one or more RESP2 commands over a pooled, bounded-timeout TCP connection.

    Uses pure Python asyncio with a bounded per-event-loop keep-alive pool so concurrent
    revocation checks reuse sockets (avoiding ephemeral TCP churn) while failing closed
    within ``timeout`` when Redis is unavailable.
    """
    payload = b"".join(_encode_resp_command(*cmd) for cmd in commands)
    expected_count = len(commands)

    async def _run() -> list[Any]:
        pool = _get_redis_pool(redis_url)
        # Attempt 0: reuse an idle pooled connection if available; on broken/EOF
        # pipe, transparently discard and retry once with a fresh connection.
        for attempt in range(2):
            reused = False
            reader: asyncio.StreamReader | None = None
            writer: asyncio.StreamWriter | None = None
            if attempt == 0:
                while pool:
                    cand_r, cand_w = pool.pop()
                    if cand_w.is_closing() or cand_r.at_eof():
                        await _close_redis_writer(cand_w)
                        continue
                    reader, writer = cand_r, cand_w
                    reused = True
                    break
            if reader is None or writer is None:
                reader, writer = await _open_authenticated_redis_connection(redis_url)
            try:
                writer.write(payload)
                await writer.drain()
                results = [await _read_resp_value(reader) for _ in range(expected_count)]
            except (ConnectionError, EOFError, OSError):
                await _close_redis_writer(writer)
                if reused and attempt == 0:
                    continue
                raise
            except BaseException:
                await _close_redis_writer(writer)
                raise

            if len(pool) < _REDIS_POOL_MAX_IDLE_PER_URL and not writer.is_closing():
                pool.append((reader, writer))
            else:
                await _close_redis_writer(writer)
            return results
        raise ConnectionError("Redis connection retry exhausted")

    return await asyncio.wait_for(_run(), timeout=timeout)


def _prune_local_revoked_locked(now_mono: float) -> None:
    cutoff = now_mono - _LOCAL_REVOKED_TTL_SECONDS
    for mapping in (_LOCAL_REVOKED_VERSIONS, _LOCAL_REVOKED_DOCUMENTS):
        expired = [k for k, ts in mapping.items() if ts < cutoff]
        for key in expired:
            mapping.pop(key, None)


def reset_local_revocation_state_for_tests() -> None:
    """Clear process-local revocation epoch state (for test isolation only)."""
    global _LOCAL_PRINCIPAL_INSTANCE_ID
    with _LOCAL_LOCK:
        _LOCAL_PROJECT_EPOCHS.clear()
        _LOCAL_REVOKED_VERSIONS.clear()
        _LOCAL_REVOKED_DOCUMENTS.clear()
        _LOCAL_PRINCIPAL_EPOCHS.clear()
        _LOCAL_PRINCIPAL_INSTANCE_ID = f"local-{secrets.token_hex(8)}"


def get_local_revocation_epoch(project_id: str) -> int:
    """Synchronous O(1) read of the highest known revocation epoch for a project."""
    key = (project_id or "").strip()
    if not key:
        return 0
    with _LOCAL_LOCK:
        return int(_LOCAL_PROJECT_EPOCHS.get(key, 0))


def _record_local_revocation(
    project_id: str,
    *,
    version_ids: Sequence[str] = (),
    document_id: str | None = None,
    min_epoch: int | None = None,
) -> int:
    now_mono = time.monotonic()
    proj = (project_id or "").strip()
    with _LOCAL_LOCK:
        _prune_local_revoked_locked(now_mono)
        current = _LOCAL_PROJECT_EPOCHS.get(proj, 0)
        next_epoch = max(current + 1, int(min_epoch or 0)) if proj else 0
        if proj:
            _LOCAL_PROJECT_EPOCHS[proj] = next_epoch
        for vid in version_ids:
            cleaned = str(vid or "").strip()
            if cleaned:
                _LOCAL_REVOKED_VERSIONS[cleaned] = now_mono
        doc_clean = str(document_id or "").strip()
        if doc_clean:
            _LOCAL_REVOKED_DOCUMENTS[doc_clean] = now_mono
        return next_epoch


def _evict_in_process_caches(project_id: str) -> None:
    """Immediately evict in-process retrieval, graph, route, session, and universe caches.

    Checks ``sys.modules`` first so revocation never triggers cold lazy imports
    (e.g., plotting/universe dependencies) on an urgent security hot path: an
    unimported module cannot hold cached entries in this process.
    """
    proj = (project_id or "").strip()
    surs = sys.modules.get("sag_api.services.search_unit_retrieval_service")
    if surs is not None:
        fn = getattr(surs, "invalidate_retrieval_caches", None)
        if callable(fn):
            try:
                fn(project_id=proj or None)
            except Exception:  # noqa: BLE001
                pass
    rcs = sys.modules.get("sag_api.services.route_cache_service")
    if rcs is not None:
        cache = getattr(rcs, "route_decision_cache", None)
        if cache is not None and hasattr(cache, "clear"):
            try:
                cache.clear()
            except Exception:  # noqa: BLE001
                pass
    if proj:
        sc_rt = sys.modules.get("sag_api.services.session_context.runtime")
        if sc_rt is not None:
            bump_fn = getattr(sc_rt, "bump_project_session_revocation_epoch", None)
            if callable(bump_fn):
                try:
                    bump_fn(proj)
                except Exception:  # noqa: BLE001
                    pass
        univ = sys.modules.get("sag_api.api.v1.universe")
        if univ is not None:
            clear_fn = getattr(univ, "clear_universe_caches", None)
            if callable(clear_fn):
                try:
                    clear_fn(proj)
                except Exception:  # noqa: BLE001
                    pass


def _project_epoch_redis_key(prefix: str, project_id: str) -> str:
    return f"{prefix}revocation:epoch:project:{project_id}"


def _version_revoked_redis_key(prefix: str, version_id: str) -> str:
    return f"{prefix}revocation:version:{version_id}"


def _document_revoked_redis_key(prefix: str, document_id: str) -> str:
    return f"{prefix}revocation:document:{document_id}"


def principal_revocation_namespace() -> str:
    """Canonical shared Redis namespace for BE + SAG principal revocation epochs (TB4)."""
    from sag_api.core.config import settings

    raw = (
        os.environ.get("SAG_CONTINUUM_PRINCIPAL_REVOCATION_PREFIX")
        or os.environ.get("CONTINUUM_PRINCIPAL_REVOCATION_PREFIX")
        or getattr(settings, "continuum_principal_revocation_prefix", "")
        or "continuum:sag:principal_rev"
    ).strip()
    cleaned = raw.rstrip(":")
    return cleaned or "continuum:sag:principal_rev"


def is_principal_revocation_enforced() -> bool:
    """Return True whenever live Redis principal revocation verification is mandatory."""
    from sag_api.core.config import settings

    redis_url, _ = _redis_config()
    return bool(
        redis_url
        or settings.environment == "prod"
        or getattr(settings, "continuum_principal_revocation_required", False)
    )


def _principal_instance_key(ns: str) -> str:
    return f"{ns}:instance_id"


def _principal_user_epoch_key(ns: str, user_id: str) -> str:
    return f"{ns}:user:{user_id.strip().lower()}"


def _principal_org_user_epoch_key(ns: str, org_id: str, user_id: str) -> str:
    return f"{ns}:org:{org_id.strip().lower()}:user:{user_id.strip().lower()}"


def _principal_project_user_epoch_key(ns: str, project_id: str, user_id: str) -> str:
    return f"{ns}:project:{project_id.strip().lower()}:user:{user_id.strip().lower()}"


def _principal_project_all_epoch_key(ns: str, project_id: str) -> str:
    return f"{ns}:project:{project_id.strip().lower()}"


def _parse_non_negative_epoch(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _build_principal_epoch_keys(
    *,
    ns: str,
    user_id: str,
    organization_id: str,
    project_id: str,
    allowed_project_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> tuple[list[str], list[str], bool]:
    is_all = project_id.strip().lower() == "all"
    target_projects = (
        sorted({str(p).strip().lower() for p in (allowed_project_ids or ()) if str(p or "").strip()})
        if is_all
        else [project_id.strip().lower()]
    )
    keys = [
        _principal_instance_key(ns),
        _principal_user_epoch_key(ns, user_id),
        _principal_org_user_epoch_key(ns, organization_id, user_id),
        *(_principal_project_user_epoch_key(ns, pid, user_id) for pid in target_projects),
        *(_principal_project_all_epoch_key(ns, pid) for pid in target_projects),
    ]
    return keys, target_projects, is_all


def bump_local_principal_revocation_for_tests(
    *,
    user_id: str | None = None,
    organization_id: str | None = None,
    project_id: str | None = None,
    rotate_instance: bool = False,
) -> None:
    """Test helper for bumping process-local principal epochs without Redis."""
    global _LOCAL_PRINCIPAL_INSTANCE_ID
    ns = principal_revocation_namespace()
    with _LOCAL_LOCK:
        if rotate_instance:
            _LOCAL_PRINCIPAL_INSTANCE_ID = f"local-{secrets.token_hex(8)}"
        if user_id and not organization_id and not project_id:
            k = _principal_user_epoch_key(ns, user_id)
            _LOCAL_PRINCIPAL_EPOCHS[k] = _LOCAL_PRINCIPAL_EPOCHS.get(k, 0) + 1
        if organization_id and user_id:
            k = _principal_org_user_epoch_key(ns, organization_id, user_id)
            _LOCAL_PRINCIPAL_EPOCHS[k] = _LOCAL_PRINCIPAL_EPOCHS.get(k, 0) + 1
        if project_id and user_id:
            k = _principal_project_user_epoch_key(ns, project_id, user_id)
            _LOCAL_PRINCIPAL_EPOCHS[k] = _LOCAL_PRINCIPAL_EPOCHS.get(k, 0) + 1
        elif project_id:
            k = _principal_project_all_epoch_key(ns, project_id)
            _LOCAL_PRINCIPAL_EPOCHS[k] = _LOCAL_PRINCIPAL_EPOCHS.get(k, 0) + 1


async def snapshot_principal_revocation_claims(
    *,
    user_id: str,
    organization_id: str,
    project_id: str,
    allowed_project_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Capture current principal revocation boot nonce & monotonic epochs for JWT minting.

    Fails closed (HTTP 503 ``ServiceUnavailableError``) if principal revocation is enforced
    and Redis is unconfigured, unreachable, or times out.
    """
    from sag_api.core.errors import ServiceUnavailableError

    ns = principal_revocation_namespace()
    keys, target_projects, is_all = _build_principal_epoch_keys(
        ns=ns,
        user_id=user_id,
        organization_id=organization_id,
        project_id=project_id,
        allowed_project_ids=allowed_project_ids,
    )
    enforced = is_principal_revocation_enforced()
    redis_url, _ = _redis_config()

    if enforced:
        if not redis_url:
            raise ServiceUnavailableError("Principal revocation store is not configured")
        fresh_inst = secrets.token_hex(16)
        try:
            results = await _exec_redis_commands(
                redis_url,
                [
                    ("SETNX", keys[0], fresh_inst),
                    ("MGET", *keys),
                ],
            )
            values = results[1] if len(results) >= 2 and isinstance(results[1], list) else None
            if values is None or len(values) != len(keys) or not isinstance(values[0], str) or not values[0].strip():
                raise RuntimeError("Malformed Redis principal revocation snapshot")
            live_inst = values[0].strip()
            u_ep = int(values[1]) if values[1] is not None else 0
            o_ep = int(values[2]) if values[2] is not None else 0
            p_count = len(target_projects)
            p_vals = [int(v) if v is not None else 0 for v in values[3 : 3 + p_count]]
            pa_vals = [int(v) if v is not None else 0 for v in values[3 + p_count : 3 + 2 * p_count]]
        except ServiceUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - mandatory fail-closed boundary
            log.warning(
                "Principal revocation snapshot unavailable during continuum-login; failing closed error_type=%s",
                type(exc).__name__,
            )
            raise ServiceUnavailableError("Principal revocation store is temporarily unavailable") from exc
    else:
        with _LOCAL_LOCK:
            live_inst = _LOCAL_PRINCIPAL_INSTANCE_ID
            u_ep = int(_LOCAL_PRINCIPAL_EPOCHS.get(keys[1], 0))
            o_ep = int(_LOCAL_PRINCIPAL_EPOCHS.get(keys[2], 0))
            p_count = len(target_projects)
            p_vals = [int(_LOCAL_PRINCIPAL_EPOCHS.get(k, 0)) for k in keys[3 : 3 + p_count]]
            pa_vals = [int(_LOCAL_PRINCIPAL_EPOCHS.get(k, 0)) for k in keys[3 + p_count : 3 + 2 * p_count]]

    if is_all:
        p_claim: Any = dict(zip(target_projects, p_vals, strict=True))
        pa_claim: Any = dict(zip(target_projects, pa_vals, strict=True))
    else:
        p_claim = p_vals[0] if p_vals else 0
        pa_claim = pa_vals[0] if pa_vals else 0

    return live_inst, {"u": u_ep, "o": o_ep, "p": p_claim, "pa": pa_claim}


async def verify_continuum_principal_token_claims(
    payload: Mapping[str, Any],
    *,
    request: Any | None = None,
    bypass_request_memo: bool = False,
) -> None:
    """Verify Continuum JWT principal revocation epochs against Redis (0s window, fail-closed).

    Enforces:
    - ``p_inst`` matches live Redis boot nonce (Redis restart/flush immediately returns ``401``).
    - Every scoped monotonic epoch (user, org+user, project+user, project-all) is ``<=`` live epoch;
      any increment immediately returns ``401`` and evicts in-process caches.
    - Any Redis outage/timeout when enforced fails closed with HTTP ``503``.
    """
    from sag_api.core.config import settings
    from sag_api.core.errors import AuthError, ServiceUnavailableError
    from sag_api.core.security import CONTINUUM_JWT_AUDIENCE, CONTINUUM_JWT_ISSUER

    if settings.auth_mode != "continuum" and payload.get("auth_mode") != "continuum":
        return

    token_jti = payload.get("jti")
    if (
        not bypass_request_memo
        and request is not None
        and isinstance(token_jti, str)
        and token_jti
        and getattr(request.state, "_continuum_principal_rev_ok_jti", None) == token_jti
    ):
        return

    enforced = is_principal_revocation_enforced()
    tok_inst = payload.get("p_inst")
    tok_epochs = payload.get("p_epochs")

    if not enforced and tok_inst is None and tok_epochs is None:
        return

    if enforced:
        if payload.get("iss") != CONTINUUM_JWT_ISSUER or payload.get("aud") != CONTINUUM_JWT_AUDIENCE:
            raise AuthError("Continuum SAG session has invalid issuer or audience")

    subject = payload.get("sub")
    org_id = payload.get("org_id")
    project_id = payload.get("project_id")
    allowed_project_ids = payload.get("allowed_project_ids")
    if (
        not isinstance(subject, str)
        or not subject.strip()
        or not isinstance(org_id, str)
        or not org_id.strip()
        or not isinstance(project_id, str)
        or not project_id.strip()
    ):
        raise AuthError("Continuum SAG session has incomplete principal claims")

    if not isinstance(tok_inst, str) or not tok_inst.strip() or not isinstance(tok_epochs, Mapping):
        raise AuthError("Continuum SAG session is missing principal revocation binding")

    tok_u = _parse_non_negative_epoch(tok_epochs.get("u"))
    tok_o = _parse_non_negative_epoch(tok_epochs.get("o"))
    if tok_u is None or tok_o is None:
        raise AuthError("Continuum SAG session has malformed revocation epochs")

    ns = principal_revocation_namespace()
    keys, target_projects, is_all = _build_principal_epoch_keys(
        ns=ns,
        user_id=subject,
        organization_id=org_id,
        project_id=project_id,
        allowed_project_ids=allowed_project_ids if isinstance(allowed_project_ids, list) else None,
    )
    if not target_projects:
        raise AuthError("Continuum SAG session has no valid project scope")

    tok_p_vals: list[int] = []
    tok_pa_vals: list[int] = []
    if is_all:
        raw_p_map = tok_epochs.get("p")
        raw_pa_map = tok_epochs.get("pa")
        if not isinstance(raw_p_map, Mapping) or not isinstance(raw_pa_map, Mapping):
            raise AuthError("Continuum SAG session has malformed all-projects revocation epochs")
        for pid in target_projects:
            pv = _parse_non_negative_epoch(raw_p_map.get(pid))
            pav = _parse_non_negative_epoch(raw_pa_map.get(pid))
            if pv is None or pav is None:
                raise AuthError("Continuum SAG session has missing project revocation epoch")
            tok_p_vals.append(pv)
            tok_pa_vals.append(pav)
    else:
        pv = _parse_non_negative_epoch(tok_epochs.get("p"))
        pav = _parse_non_negative_epoch(tok_epochs.get("pa"))
        if pv is None or pav is None:
            raise AuthError("Continuum SAG session has malformed project revocation epochs")
        tok_p_vals.append(pv)
        tok_pa_vals.append(pav)

    expected_epochs = [tok_u, tok_o, *tok_p_vals, *tok_pa_vals]

    redis_url, _ = _redis_config()
    if enforced:
        if not redis_url:
            raise ServiceUnavailableError("Principal revocation store is not configured")
        try:
            results = await _exec_redis_commands(redis_url, [("MGET", *keys)])
            values = results[0] if results and isinstance(results[0], list) else None
            if values is None or len(values) != len(keys):
                raise RuntimeError("Malformed Redis MGET response")
            live_inst = values[0]
            live_epochs = [int(v) if v is not None else 0 for v in values[1:]]
        except ServiceUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - mandatory fail-closed boundary
            log.warning(
                "Principal revocation check failed (Redis unavailable); failing closed error_type=%s",
                type(exc).__name__,
            )
            raise ServiceUnavailableError("Principal revocation verification is temporarily unavailable") from exc
    else:
        with _LOCAL_LOCK:
            live_inst = _LOCAL_PRINCIPAL_INSTANCE_ID
            live_epochs = [int(_LOCAL_PRINCIPAL_EPOCHS.get(k, 0)) for k in keys[1:]]

    if not isinstance(live_inst, str) or not live_inst.strip() or live_inst.strip() != tok_inst.strip():
        for pid in target_projects:
            _evict_in_process_caches(pid)
        raise AuthError("Continuum SAG session has been invalidated")

    for live_ep, tok_ep in zip(live_epochs, expected_epochs, strict=True):
        if live_ep > tok_ep:
            for pid in target_projects:
                _evict_in_process_caches(pid)
            raise AuthError("Continuum SAG session has been revoked")

    if request is not None and isinstance(token_jti, str) and token_jti:
        request.state._continuum_principal_rev_ok_jti = token_jti


async def verify_continuum_principal_live(principal: VerifiedPrincipal | None) -> tuple[bool, str | None]:
    """Post-generation / pre-emit live check catching in-flight membership or session revocation."""
    if principal is None or principal.issuer != "continuum-sag-session":
        return True, None
    enforced = is_principal_revocation_enforced()
    if not enforced and principal.principal_revocation_instance is None:
        return True, None

    from sag_api.core.errors import AuthError, ServiceUnavailableError
    from sag_api.core.security import CONTINUUM_JWT_AUDIENCE, CONTINUUM_JWT_ISSUER

    is_all = principal.conversation_scope == "all"
    project_id = "all" if is_all else next(iter(sorted(principal.allowed_project_ids)), "")
    payload: dict[str, Any] = {
        "auth_mode": "continuum",
        "iss": CONTINUUM_JWT_ISSUER,
        "aud": CONTINUUM_JWT_AUDIENCE,
        "sub": principal.subject,
        "org_id": principal.organization_id,
        "project_id": project_id,
        "jti": principal.token_id,
        "p_inst": principal.principal_revocation_instance,
        "p_epochs": principal.principal_revocation_epochs,
    }
    if is_all:
        payload["allowed_project_ids"] = sorted(principal.allowed_project_ids)
    try:
        await verify_continuum_principal_token_claims(payload, request=None, bypass_request_memo=True)
        return True, None
    except AuthError:
        return False, "principal_revoked_in_flight"
    except ServiceUnavailableError:
        return False, "principal_revocation_unavailable"
    except Exception as exc:  # noqa: BLE001 - mandatory fail-closed boundary
        return False, f"principal_revocation_error:{type(exc).__name__}"


def revocation_pubsub_channel(prefix: str | None = None) -> str:
    _, default_prefix = _redis_config()
    eff_prefix = prefix if prefix is not None else default_prefix
    if eff_prefix and not eff_prefix.endswith(":"):
        eff_prefix = f"{eff_prefix}:"
    return f"{eff_prefix}revocation:events"


def _clear_local_revocation_markers(
    project_id: str,
    *,
    version_ids: Sequence[str] = (),
    document_id: str | None = None,
    min_epoch: int | None = None,
) -> int:
    """Clear stale version/document revocation markers upon explicit re-approval while bumping epoch.

    Bumping the project epoch guarantees any older in-flight turn that started BEFORE
    re-approval still observes an epoch change and aborts/revalidates, while brand-new turns
    starting AFTER re-approval are no longer blocked by the 24h revocation blocklist.
    """
    proj = (project_id or "").strip()
    with _LOCAL_LOCK:
        current = _LOCAL_PROJECT_EPOCHS.get(proj, 0)
        next_epoch = max(current + 1, int(min_epoch or 0)) if proj else 0
        if proj:
            _LOCAL_PROJECT_EPOCHS[proj] = next_epoch
        for vid in version_ids:
            cleaned = str(vid or "").strip()
            if cleaned:
                _LOCAL_REVOKED_VERSIONS.pop(cleaned, None)
        doc_clean = str(document_id or "").strip()
        if doc_clean:
            _LOCAL_REVOKED_DOCUMENTS.pop(doc_clean, None)
        return next_epoch


async def clear_version_revocation_marker(
    project_id: str,
    *,
    version_id: str | None = None,
    version_ids: Sequence[str] = (),
    document_id: str | None = None,
    reason: str | None = None,
) -> int:
    """Clear stale revocation markers after explicit re-approval (SAG-04) across local+Redis."""
    proj = (project_id or "").strip()
    norm_vids = sorted(
        {
            str(v).strip()
            for v in ([version_id] if version_id else []) + list(version_ids)
            if str(v or "").strip()
        }
    )
    doc_clean = (document_id or "").strip() or None
    local_epoch = _clear_local_revocation_markers(
        proj,
        version_ids=norm_vids,
        document_id=doc_clean,
    )
    _evict_in_process_caches(proj)

    redis_url, prefix = _redis_config()
    if not redis_url or not proj:
        return local_epoch

    epoch_key = _project_epoch_redis_key(prefix, proj)
    del_keys = [_version_revoked_redis_key(prefix, vid) for vid in norm_vids]
    if doc_clean:
        del_keys.append(_document_revoked_redis_key(prefix, doc_clean))
    commands: list[tuple[str | bytes | int, ...]] = [("INCR", epoch_key)]
    if del_keys:
        commands.append(("DEL", *del_keys))

    try:
        results = await _exec_redis_commands(redis_url, commands)
        redis_epoch = int(results[0]) if results else local_epoch
        effective_epoch = max(local_epoch, redis_epoch)
        with _LOCAL_LOCK:
            _LOCAL_PROJECT_EPOCHS[proj] = max(_LOCAL_PROJECT_EPOCHS.get(proj, 0), effective_epoch)
        event_payload = json.dumps(
            {
                "action": "reapproved",
                "project_id": proj,
                "document_id": doc_clean,
                "version_ids": norm_vids,
                "epoch": effective_epoch,
                "reason": (reason or "eligibility_reapproved").strip()[:120],
                "ts": datetime.now(UTC).isoformat(),
            },
            separators=(",", ":"),
            ensure_ascii=True,
        )
        await _exec_redis_commands(
            redis_url,
            [("PUBLISH", revocation_pubsub_channel(prefix), event_payload)],
        )
        return effective_epoch
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "Redis revocation marker clear unavailable; local markers cleared error_type=%s",
            type(exc).__name__,
        )
        return local_epoch


async def bump_revocation_epoch(
    project_id: str,
    *,
    version_id: str | None = None,
    version_ids: Sequence[str] = (),
    document_id: str | None = None,
    reason: str | None = None,
) -> int:
    """Atomically bump revocation epoch across process-local caches and Redis pub/sub.

    Falls back cleanly to in-process epoch tracking (with PostgreSQL live verification as
    authoritative source of truth) if Redis is unconfigured or unreachable.
    """
    proj = (project_id or "").strip()
    norm_vids = sorted(
        {
            str(v).strip()
            for v in ([version_id] if version_id else []) + list(version_ids)
            if str(v or "").strip()
        }
    )
    doc_clean = (document_id or "").strip() or None

    local_epoch = _record_local_revocation(
        proj,
        version_ids=norm_vids,
        document_id=doc_clean,
    )
    _evict_in_process_caches(proj)

    redis_url, prefix = _redis_config()
    if not redis_url or not proj:
        return local_epoch

    ttl_int = int(_LOCAL_REVOKED_TTL_SECONDS)
    epoch_key = _project_epoch_redis_key(prefix, proj)
    commands: list[tuple[str | bytes | int, ...]] = [("INCR", epoch_key)]
    for vid in norm_vids:
        commands.append(("SETEX", _version_revoked_redis_key(prefix, vid), ttl_int, "1"))
    if doc_clean:
        commands.append(("SETEX", _document_revoked_redis_key(prefix, doc_clean), ttl_int, "1"))

    try:
        results = await _exec_redis_commands(redis_url, commands)
        redis_epoch = int(results[0]) if results else local_epoch
        effective_epoch = max(local_epoch, redis_epoch)
        with _LOCAL_LOCK:
            _LOCAL_PROJECT_EPOCHS[proj] = max(_LOCAL_PROJECT_EPOCHS.get(proj, 0), effective_epoch)
        event_payload = json.dumps(
            {
                "project_id": proj,
                "document_id": doc_clean,
                "version_ids": norm_vids,
                "epoch": effective_epoch,
                "reason": (reason or "revoked").strip()[:120],
                "ts": datetime.now(UTC).isoformat(),
            },
            separators=(",", ":"),
            ensure_ascii=True,
        )
        await _exec_redis_commands(
            redis_url,
            [("PUBLISH", revocation_pubsub_channel(prefix), event_payload)],
        )
        return effective_epoch
    except Exception as exc:  # noqa: BLE001 - DB remains authoritative fallback
        log.warning(
            "Redis revocation epoch bump unavailable; using local+DB fallback error_type=%s",
            type(exc).__name__,
        )
        return local_epoch


async def get_revocation_epoch(project_id: str) -> int:
    """Return the latest revocation epoch for ``project_id`` (Redis-backed with local fallback)."""
    proj = (project_id or "").strip()
    if not proj:
        return 0
    local_epoch = get_local_revocation_epoch(proj)
    redis_url, prefix = _redis_config()
    if not redis_url:
        return local_epoch
    try:
        results = await _exec_redis_commands(
            redis_url,
            [("GET", _project_epoch_redis_key(prefix, proj))],
        )
        raw_val = results[0] if results else None
        redis_epoch = int(raw_val) if raw_val is not None else 0
        if redis_epoch > local_epoch:
            with _LOCAL_LOCK:
                _LOCAL_PROJECT_EPOCHS[proj] = max(_LOCAL_PROJECT_EPOCHS.get(proj, 0), redis_epoch)
            return redis_epoch
        return local_epoch
    except Exception as exc:  # noqa: BLE001
        log.debug(
            "Redis revocation epoch read unavailable; using local fallback error_type=%s",
            type(exc).__name__,
        )
        return local_epoch


async def capture_revocation_epoch_snapshot(
    project_ids: Sequence[str] | set[str] | frozenset[str],
) -> dict[str, int]:
    """Capture current revocation epochs for all projects in one Redis round-trip."""
    norm_projects = sorted({str(p).strip() for p in project_ids if str(p or "").strip()})
    if not norm_projects:
        return {}
    snapshot = {p: get_local_revocation_epoch(p) for p in norm_projects}
    redis_url, prefix = _redis_config()
    if not redis_url:
        return snapshot
    try:
        keys = [_project_epoch_redis_key(prefix, p) for p in norm_projects]
        results = await _exec_redis_commands(redis_url, [("MGET", *keys)])
        values = results[0] if results and isinstance(results[0], list) else []
        with _LOCAL_LOCK:
            for proj, raw_val in zip(norm_projects, values, strict=False):
                if raw_val is not None:
                    r_epoch = int(raw_val)
                    if r_epoch > snapshot[proj]:
                        snapshot[proj] = r_epoch
                    if r_epoch > _LOCAL_PROJECT_EPOCHS.get(proj, 0):
                        _LOCAL_PROJECT_EPOCHS[proj] = r_epoch
    except Exception as exc:  # noqa: BLE001
        log.debug(
            "Redis revocation snapshot unavailable; using local fallback error_type=%s",
            type(exc).__name__,
        )
    return snapshot


async def is_version_or_project_revoked(
    *,
    project_id: str | None = None,
    project_ids: Sequence[str] | set[str] | frozenset[str] = (),
    version_id: str | None = None,
    version_ids: Sequence[str] | set[str] | frozenset[str] = (),
    document_id: str | None = None,
    since_epoch: int | None = None,
    since_epochs: Mapping[str, int] | None = None,
) -> bool:
    """Fast check whether a version/document was revoked or a project's epoch advanced."""
    norm_vids = sorted(
        {
            str(v).strip()
            for v in ([version_id] if version_id else []) + list(version_ids)
            if str(v or "").strip()
        }
    )
    norm_projs = sorted(
        {
            str(p).strip()
            for p in ([project_id] if project_id else [])
            + list(project_ids)
            + list((since_epochs or {}).keys())
            if str(p or "").strip()
        }
    )
    doc_clean = (document_id or "").strip() or None

    now_mono = time.monotonic()
    with _LOCAL_LOCK:
        _prune_local_revoked_locked(now_mono)
        if any(vid in _LOCAL_REVOKED_VERSIONS for vid in norm_vids):
            return True
        if doc_clean and doc_clean in _LOCAL_REVOKED_DOCUMENTS:
            return True
        if since_epoch is not None and project_id:
            if _LOCAL_PROJECT_EPOCHS.get(project_id.strip(), 0) > since_epoch:
                return True
        if since_epochs:
            for p_id, base_ep in since_epochs.items():
                if _LOCAL_PROJECT_EPOCHS.get(p_id, 0) > int(base_ep):
                    return True

    redis_url, prefix = _redis_config()
    if not redis_url:
        return False

    lookup_keys: list[tuple[str, str]] = []
    for vid in norm_vids:
        lookup_keys.append(("version", _version_revoked_redis_key(prefix, vid)))
    if doc_clean:
        lookup_keys.append(("document", _document_revoked_redis_key(prefix, doc_clean)))
    for p_id in norm_projs:
        if (since_epoch is not None and p_id == (project_id or "").strip()) or (
            since_epochs is not None and p_id in since_epochs
        ):
            lookup_keys.append((f"project:{p_id}", _project_epoch_redis_key(prefix, p_id)))
    if not lookup_keys:
        return False

    try:
        res = await _exec_redis_commands(
            redis_url,
            [("MGET", *(k for _kind, k in lookup_keys))],
        )
        values = res[0] if res and isinstance(res[0], list) else []
        for (kind, _rkey), raw_val in zip(lookup_keys, values, strict=False):
            if raw_val is None:
                continue
            if kind in {"version", "document"}:
                return True
            if kind.startswith("project:"):
                p_id = kind[len("project:") :]
                r_epoch = int(raw_val)
                with _LOCAL_LOCK:
                    if r_epoch > _LOCAL_PROJECT_EPOCHS.get(p_id, 0):
                        _LOCAL_PROJECT_EPOCHS[p_id] = r_epoch
                if since_epochs is not None and p_id in since_epochs and r_epoch > int(since_epochs[p_id]):
                    return True
                if since_epoch is not None and p_id == (project_id or "").strip() and r_epoch > int(since_epoch):
                    return True
    except Exception as exc:  # noqa: BLE001
        log.debug(
            "Redis revocation check unavailable; deferring to authoritative DB check error_type=%s",
            type(exc).__name__,
        )
    return False


async def wait_for_revocation_event(
    *,
    timeout: float = 2.0,
    ready_event: asyncio.Event | None = None,
) -> dict[str, Any] | None:
    """Subscribe to the Redis revocation pub/sub channel and await the next event.

    Intended for replica synchronization and distributed revocation verification tests.
    """
    redis_url, prefix = _redis_config()
    if not redis_url:
        return None
    channel = revocation_pubsub_channel(prefix)
    host, port, db, username, password = _parse_redis_url(redis_url)
    use_ssl = urlsplit(redis_url).scheme.lower() == "rediss"

    async def _listen() -> dict[str, Any] | None:
        reader, writer = await asyncio.open_connection(host, port, ssl=use_ssl or None)
        try:
            if password is not None:
                auth_cmd = ("AUTH", username, password) if username else ("AUTH", password)
                writer.write(_encode_resp_command(*auth_cmd))
                await writer.drain()
                await _read_resp_value(reader)
            if db != 0:
                writer.write(_encode_resp_command("SELECT", db))
                await writer.drain()
                await _read_resp_value(reader)
            writer.write(_encode_resp_command("SUBSCRIBE", channel))
            await writer.drain()
            sub_ack = await _read_resp_value(reader)
            if not isinstance(sub_ack, list) or not sub_ack or sub_ack[0] != "subscribe":
                return None
            if ready_event is not None:
                ready_event.set()
            while True:
                msg = await _read_resp_value(reader)
                if isinstance(msg, list) and len(msg) >= 3 and msg[0] == "message":
                    raw = msg[2]
                    if isinstance(raw, str):
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            p_id = str(parsed.get("project_id") or "").strip()
                            v_ids = parsed.get("version_ids") or []
                            d_id = parsed.get("document_id")
                            ep = parsed.get("epoch")
                            if p_id:
                                if str(parsed.get("action") or "").strip().lower() == "reapproved":
                                    _clear_local_revocation_markers(
                                        p_id,
                                        version_ids=[str(v) for v in v_ids if v],
                                        document_id=str(d_id) if d_id else None,
                                        min_epoch=int(ep) if isinstance(ep, int) else None,
                                    )
                                else:
                                    _record_local_revocation(
                                        p_id,
                                        version_ids=[str(v) for v in v_ids if v],
                                        document_id=str(d_id) if d_id else None,
                                        min_epoch=int(ep) if isinstance(ep, int) else None,
                                    )
                                _evict_in_process_caches(p_id)
                            return parsed
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass

    return await asyncio.wait_for(_listen(), timeout=timeout)


async def verify_live_evidence_authorization(
    session: AsyncSession | None,
    principal: VerifiedPrincipal | None,
    version_ids: Sequence[str] | set[str] | frozenset[str],
    source_ids: Sequence[str] | set[str] | frozenset[str] = (),
    *,
    reference_time: datetime | None = None,
    include_ineligible: bool = False,
    include_superseded: bool = False,
    project_ids: Sequence[str] | set[str] | frozenset[str] = (),
    epoch_snapshot: Mapping[str, int] | None = None,
) -> LiveAuthorizationResult:
    """Re-verify live PostgreSQL authorization for all cited/context evidence before emit/persist.

    Checks ``Document.is_active``, ``Document.status``, ``DocumentVersion.status``,
    ``DocumentVersion.knowledge_eligible``, ``DocumentVersion.valid_from``/``valid_to``,
    ``SourceProjectMapping.state == 'CONFIRMED'``, active delete/reprocess barriers,
    and ``principal`` tenant/organization/project/partition scope.

    **FAIL-CLOSED:** Any revoked/ineligible/expired/missing version, scope violation,
    or DB/lookup error returns ``LiveAuthorizationResult(authorized=False, reason='source_revoked_in_flight')``.
    """
    t0 = time.perf_counter()
    norm_vids = sorted({str(v).strip() for v in version_ids if str(v or "").strip()})
    norm_sids = sorted({str(s).strip() for s in source_ids if str(s or "").strip()})
    norm_pids = sorted({str(p).strip() for p in project_ids if str(p or "").strip()})

    if not norm_vids and not norm_sids:
        principal_ok, principal_err = await verify_continuum_principal_live(principal)
        if not principal_ok:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return LiveAuthorizationResult(
                authorized=False,
                reason=REVOKED_IN_FLIGHT_REASON,
                error=principal_err,
                latency_ms=elapsed,
            )
        return LiveAuthorizationResult(authorized=True, latency_ms=0.0)

    principal_ok, principal_err = await verify_continuum_principal_live(principal)
    if not principal_ok:
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return LiveAuthorizationResult(
            authorized=False,
            reason=REVOKED_IN_FLIGHT_REASON,
            revoked_version_ids=tuple(norm_vids),
            revoked_source_ids=tuple(norm_sids),
            error=principal_err,
            latency_ms=elapsed,
        )

    # Fast check against explicitly recorded version revocations in local/Redis store.
    if norm_vids and await is_version_or_project_revoked(version_ids=norm_vids):
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return LiveAuthorizationResult(
            authorized=False,
            reason=REVOKED_IN_FLIGHT_REASON,
            revoked_version_ids=tuple(norm_vids),
            latency_ms=elapsed,
        )

    if session is None:
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return LiveAuthorizationResult(
            authorized=False,
            reason=REVOKED_IN_FLIGHT_REASON,
            revoked_version_ids=tuple(norm_vids),
            revoked_source_ids=tuple(norm_sids),
            error="missing_db_session",
            latency_ms=elapsed,
        )

    if principal is not None and (
        not principal.tenant_id
        or not principal.allowed_project_ids
        or not principal.allowed_partition_ids
    ):
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return LiveAuthorizationResult(
            authorized=False,
            reason=REVOKED_IN_FLIGHT_REASON,
            revoked_version_ids=tuple(norm_vids),
            revoked_source_ids=tuple(norm_sids),
            error="empty_principal_scope",
            latency_ms=elapsed,
        )

    eval_time = _as_utc(reference_time) if reference_time is not None else datetime.now(UTC)
    assert eval_time is not None

    try:
        if norm_vids:
            eligible_col = getattr(DocumentVersion, "knowledge_eligible", None)
            partition_expr = DocumentVersion.metadata_json["security_partition_id"].as_string()
            columns: list[Any] = [
                DocumentVersion.id.label("version_id"),
                DocumentVersion.document_id.label("document_id"),
                DocumentVersion.status.label("version_status"),
                DocumentVersion.search_status.label("search_status"),
                DocumentVersion.search_ready_at.label("search_ready_at"),
                DocumentVersion.valid_from.label("valid_from"),
                DocumentVersion.valid_to.label("valid_to"),
                partition_expr.label("security_partition_id"),
                Document.is_active.label("doc_is_active"),
                Document.status.label("doc_status"),
                Document.source_id.label("source_id"),
                Document.project_id.label("project_id"),
                Document.tenant_id.label("tenant_id"),
                SourceProjectMapping.state.label("mapping_state"),
                SourceProjectMapping.organization_id.label("mapping_org_id"),
            ]
            if eligible_col is not None:
                columns.append(eligible_col.label("knowledge_eligible"))

            predicates: list[Any] = [
                DocumentVersion.id.in_(norm_vids),
                Document.is_active.is_(True),
                Document.status.notin_(_BLOCKED_DOCUMENT_STATUSES),
                DocumentVersion.status.notin_(_BLOCKED_VERSION_STATUSES),
                DocumentVersion.search_status.in_(_READY_SEARCH_STATUSES),
                DocumentVersion.search_ready_at.is_not(None),
                DocumentVersion.valid_from <= eval_time,
                SourceProjectMapping.project_id == Document.project_id,
                SourceProjectMapping.state == "CONFIRMED",
            ]
            if not include_superseded:
                predicates.append(DocumentVersion.valid_to > eval_time)
            if not include_ineligible and eligible_col is not None:
                predicates.append(eligible_col.is_(True))
            if norm_sids:
                predicates.append(Document.source_id.in_(norm_sids))
            if principal is not None:
                predicates.extend(
                    [
                        Document.tenant_id == principal.tenant_id,
                        Document.project_id.in_(sorted(principal.allowed_project_ids)),
                        SourceProjectMapping.organization_id == principal.organization_id,
                        partition_expr.in_(sorted(principal.allowed_partition_ids)),
                    ]
                )

            rows = (
                await session.execute(
                    select(*columns)
                    .join(Document, Document.id == DocumentVersion.document_id)
                    .join(SourceProjectMapping, SourceProjectMapping.source_id == Document.source_id)
                    .where(*predicates)
                )
            ).all()

            authorized_by_vid: dict[str, str] = {}
            doc_ids: set[str] = set()
            row_projects: set[str] = set(norm_pids)
            for row in rows:
                vid = str(row.version_id)
                if not include_ineligible and eligible_col is not None:
                    if getattr(row, "knowledge_eligible", False) is not True:
                        continue
                if principal is not None:
                    part = str(getattr(row, "security_partition_id", "") or "").strip()
                    if not part or part not in principal.allowed_partition_ids:
                        continue
                authorized_by_vid[vid] = str(row.document_id)
                doc_ids.add(str(row.document_id))
                if getattr(row, "project_id", None):
                    row_projects.add(str(row.project_id))

            # Also check active DELETE_DOCUMENT / REPROCESS_DOCUMENT visibility barriers.
            # Aligned with `_hidden_reprocess_document_ids`: only treat a historical FAILED
            # control job as a visibility barrier when Document.status itself is FAILED or
            # DELETE_FAILED so healthy READY documents are never falsely denied (W35-02 F-04b).
            if doc_ids:
                hidden_docs = set(
                    str(d_id)
                    for d_id in (
                        await session.scalars(
                            select(Job.document_id)
                            .outerjoin(Document, Document.id == Job.document_id)
                            .where(
                                Job.document_id.in_(sorted(doc_ids)),
                                Job.type.in_((JobType.DELETE_DOCUMENT, JobType.REPROCESS_DOCUMENT)),
                                (
                                    Job.status.in_(
                                        (
                                            JobStatus.QUEUED,
                                            JobStatus.RUNNING,
                                            JobStatus.PAUSED,
                                        )
                                    )
                                    | (
                                        (Job.status == JobStatus.FAILED)
                                        & Document.status.in_(
                                            (DocumentStatus.FAILED, DocumentStatus.DELETE_FAILED)
                                        )
                                    )
                                ),
                            )
                            .distinct()
                        )
                    ).all()
                    if d_id
                )
                if hidden_docs:
                    authorized_by_vid = {
                        vid: did for vid, did in authorized_by_vid.items() if did not in hidden_docs
                    }

            revoked_vids = tuple(v for v in norm_vids if v not in authorized_by_vid)
            if revoked_vids:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                return LiveAuthorizationResult(
                    authorized=False,
                    reason=REVOKED_IN_FLIGHT_REASON,
                    revoked_version_ids=revoked_vids,
                    latency_ms=elapsed,
                )

            # Refresh local epoch cache if Redis advanced on another replica (does not falsely
            # deny an unrelated still-authorized version, since DB verified every version above).
            if epoch_snapshot and row_projects:
                await capture_revocation_epoch_snapshot(row_projects)
        elif norm_sids:
            # Source-only live verification when no document_version_id is attached.
            src_preds: list[Any] = [
                Source.id.in_(norm_sids),
                SourceProjectMapping.source_id == Source.id,
                SourceProjectMapping.state == "CONFIRMED",
            ]
            if principal is not None:
                src_preds.extend(
                    [
                        SourceProjectMapping.organization_id == principal.organization_id,
                        SourceProjectMapping.project_id.in_(sorted(principal.allowed_project_ids)),
                    ]
                )
            matched_sids = set(
                str(sid)
                for sid in (
                    await session.scalars(
                        select(Source.id)
                        .join(SourceProjectMapping, SourceProjectMapping.source_id == Source.id)
                        .where(*src_preds)
                        .distinct()
                    )
                ).all()
                if sid
            )
            missing_sids = tuple(s for s in norm_sids if s not in matched_sids)
            if missing_sids:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                return LiveAuthorizationResult(
                    authorized=False,
                    reason=REVOKED_IN_FLIGHT_REASON,
                    revoked_source_ids=missing_sids,
                    latency_ms=elapsed,
                )
    except Exception as exc:  # noqa: BLE001 - mandatory fail-closed boundary
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        log.warning(
            "Live evidence authorization check failed; failing closed error_type=%s latency_ms=%.2f",
            type(exc).__name__,
            elapsed,
        )
        return LiveAuthorizationResult(
            authorized=False,
            reason=REVOKED_IN_FLIGHT_REASON,
            revoked_version_ids=tuple(norm_vids),
            revoked_source_ids=tuple(norm_sids),
            error=f"auth_check_error:{type(exc).__name__}",
            latency_ms=elapsed,
        )

    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
    return LiveAuthorizationResult(authorized=True, latency_ms=elapsed)
