"""Wave 4 Priority 0 independent security regressions for Direct SAG JWT Revocation (TB4).

Owner: ``security`` (Wave 4 Agent 09).
Covers:
  - Strict ``iss`` / ``aud`` / ``p_inst`` / ``p_epochs`` claim validation (HS256 Continuum sessions).
  - Immediate (0s window) rejection on project removal, org suspension, user suspension/logout,
    and project archival/deletion across BOTH ``require_project_read_principal`` and ``get_current_user``
    / ``_authenticate_user_principal``.
  - Multi-project ``all``-scope JWT invalidation when ANY single allowed project is revoked.
  - Multi-replica shared Redis consistency (Replica A mint -> BE bump -> Replica B immediate 401).
  - Redis restart / flush (``instance_id`` cleared or rotated) -> immediate 401 fail-closed.
  - Redis unavailable / connection refused / timeout -> immediate 503 ``ServiceUnavailableError``
    fail-closed (never degrades to stateless JWT acceptance), including a real unreachable loopback TCP check.
  - In-flight post-generation membership revocation caught by ``verify_live_evidence_authorization``
    (bypassing per-request ingress memo).
  - Clean re-add after removal (freshly minted JWT carries bumped epoch while stale JWT stays 401).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
from starlette.requests import Request

from sag_api.core.config import settings
from sag_api.core.deps import _authenticate_user_principal, get_current_user
from sag_api.core.errors import AuthError, ServiceUnavailableError
from sag_api.core.principal_assertion import VerifiedPrincipal, require_project_read_principal
from sag_api.core.security import (
    CONTINUUM_JWT_AUDIENCE,
    CONTINUUM_JWT_ISSUER,
    create_access_token,
)
from sag_api.services import revocation_guard

USER_ID = "65900000000000000000000c"
OTHER_USER_ID = "65900000000000000000000d"
ORG_ID = "651000000000000000000001"
PROJ_A = "65200000000000000000000a"
PROJ_B = "65200000000000000000000b"
NS = "continuum:sag:principal_rev"


class FakeSharedRedis:
    """In-memory multi-replica Redis command executor matching revocation_guard._exec_redis_commands."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.down: bool = False
        self.calls: list[list[tuple[Any, ...]]] = []

    def incr(self, key: str) -> int:
        cur = int(self.store.get(key, "0")) + 1
        self.store[key] = str(cur)
        return cur

    def flush_all(self) -> None:
        self.store.clear()

    async def exec_commands(
        self,
        _redis_url: str,
        commands: list[tuple[Any, ...]],
        **_kwargs: Any,
    ) -> list[Any]:
        self.calls.append(list(commands))
        if self.down:
            raise ConnectionRefusedError("Simulated Redis outage")
        out: list[Any] = []
        for cmd in commands:
            op = str(cmd[0]).upper()
            if op == "SETNX":
                k, v = str(cmd[1]), str(cmd[2])
                if k not in self.store:
                    self.store[k] = v
                    out.append(1)
                else:
                    out.append(0)
            elif op == "MGET":
                out.append([self.store.get(str(k)) for k in cmd[1:]])
            elif op == "GET":
                out.append(self.store.get(str(cmd[1])))
            elif op == "INCR":
                out.append(self.incr(str(cmd[1])))
            else:
                out.append("OK")
        return out


def _make_request(token: str) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/search",
        "headers": [(b"authorization", f"Bearer {token}".encode("ascii"))],
        "query_string": b"",
    }
    return Request(scope)


def _mint_continuum_jwt(
    *,
    subject: str = USER_ID,
    org_id: str = ORG_ID,
    project_id: str = PROJ_A,
    allowed_project_ids: list[str] | None = None,
    p_inst: str | None = "inst-001",
    p_epochs: dict[str, Any] | None = None,
    extra_override: dict[str, Any] | None = None,
) -> str:
    extra: dict[str, Any] = {
        "org_id": org_id,
        "tenant_id": org_id,
        "project_id": project_id,
        "security_partition": project_id,
        "jti": "jti-tb4-sec-test",
    }
    if allowed_project_ids is not None:
        extra["allowed_project_ids"] = allowed_project_ids
        extra["allowed_partition_ids"] = allowed_project_ids
    if p_inst is not None:
        extra["p_inst"] = p_inst
    if p_epochs is not None:
        extra["p_epochs"] = p_epochs
    if extra_override:
        extra.update(extra_override)
    return create_access_token(subject, extra=extra)


@pytest.fixture()
def enforced_continuum_env(monkeypatch: pytest.MonkeyPatch) -> FakeSharedRedis:
    fake_redis = FakeSharedRedis()
    monkeypatch.setattr(settings, "auth_mode", "continuum")
    monkeypatch.setattr(settings, "secret_key", "wave4-security-tb4-test-secret-key-32bytes!")
    monkeypatch.setenv("SAG_REDIS_URL", "redis://127.0.0.1:6380/0")
    monkeypatch.setenv("CONTINUUM_PRINCIPAL_REVOCATION_PREFIX", NS)
    monkeypatch.setattr(revocation_guard, "_exec_redis_commands", fake_redis.exec_commands)
    revocation_guard.reset_local_revocation_state_for_tests()
    return fake_redis


@pytest.mark.asyncio
async def test_tb4_sec_01_rejects_missing_or_mismatched_iss_and_aud(
    enforced_continuum_env: FakeSharedRedis,
) -> None:
    """Legacy/forged Continuum JWTs lacking strict iss or aud MUST be rejected with 401."""
    p_inst, p_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    now = datetime.now(UTC)
    base_claims = {
        "sub": USER_ID,
        "auth_mode": "continuum",
        "org_id": ORG_ID,
        "tenant_id": ORG_ID,
        "project_id": PROJ_A,
        "security_partition": PROJ_A,
        "jti": "jti-legacy-1",
        "iat": now,
        "exp": now + timedelta(seconds=300),
        "p_inst": p_inst,
        "p_epochs": p_epochs,
    }
    bad_variants = [
        dict(base_claims),  # missing both iss and aud (pre-fix legacy JWT shape!)
        {**base_claims, "iss": "wrong-issuer", "aud": CONTINUUM_JWT_AUDIENCE},
        {**base_claims, "iss": CONTINUUM_JWT_ISSUER, "aud": "wrong-audience"},
        {**base_claims, "iss": CONTINUUM_JWT_ISSUER},  # missing aud
    ]
    fake_session = MagicMock()
    for bad_claims in bad_variants:
        bad_tok = jwt.encode(bad_claims, settings.secret_key, algorithm="HS256")
        with pytest.raises(AuthError):
            await require_project_read_principal(_make_request(bad_tok))
        with pytest.raises(AuthError):
            await get_current_user(_make_request(bad_tok), token=bad_tok, session=fake_session)


@pytest.mark.asyncio
async def test_tb4_sec_02_rejects_missing_or_malformed_revocation_claims(
    enforced_continuum_env: FakeSharedRedis,
) -> None:
    """Continuum JWTs missing p_inst/p_epochs or carrying bool/negative epochs MUST fail closed (401)."""
    p_inst, _ = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    malformed_tokens = [
        _mint_continuum_jwt(p_inst=None, p_epochs=None),
        _mint_continuum_jwt(p_inst="", p_epochs={"u": 0, "o": 0, "p": 0, "pa": 0}),
        _mint_continuum_jwt(p_inst=p_inst, p_epochs={"u": True, "o": 0, "p": 0, "pa": 0}),
        _mint_continuum_jwt(p_inst=p_inst, p_epochs={"u": -1, "o": 0, "p": 0, "pa": 0}),
        _mint_continuum_jwt(p_inst=p_inst, p_epochs={"u": 0, "o": 0, "p": "0", "pa": 0}),
        # all-projects scope missing one project's epoch key
        _mint_continuum_jwt(
            project_id="all",
            allowed_project_ids=[PROJ_A, PROJ_B],
            p_inst=p_inst,
            p_epochs={"u": 0, "o": 0, "p": {PROJ_A: 0}, "pa": {PROJ_A: 0, PROJ_B: 0}},
        ),
    ]
    for tok in malformed_tokens:
        with pytest.raises(AuthError):
            await require_project_read_principal(_make_request(tok))


@pytest.mark.asyncio
async def test_tb4_sec_03_immediate_revocation_across_all_4_scopes_and_all_projects_jwt(
    enforced_continuum_env: FakeSharedRedis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bumping any of project:user, project-all, org:user, or user epochs immediately denies pre-revocation JWTs."""
    fake_user = SimpleNamespace(id=USER_ID, is_active=True, email="continuum-test@sag.invalid")
    monkeypatch.setattr("sag_api.core.deps.get_user", AsyncMock(return_value=fake_user))
    fake_session = MagicMock()

    # 1. Project membership removed -> immediate 401 on BOTH require_project_read_principal and get_current_user
    p_inst, p_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    tok_proj = _mint_continuum_jwt(p_inst=p_inst, p_epochs=p_epochs)
    principal = await require_project_read_principal(_make_request(tok_proj))
    assert principal.subject == USER_ID

    enforced_continuum_env.incr(f"{NS}:project:{PROJ_A}:user:{USER_ID}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok_proj))
    with pytest.raises(AuthError):
        await get_current_user(_make_request(tok_proj), token=tok_proj, session=fake_session)
    assert await _authenticate_user_principal(fake_session, tok_proj) is None

    # Unrelated user in same project is NOT falsely revoked!
    other_inst, other_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=OTHER_USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    tok_other = _mint_continuum_jwt(subject=OTHER_USER_ID, p_inst=other_inst, p_epochs=other_epochs)
    other_principal = await require_project_read_principal(_make_request(tok_other))
    assert other_principal.subject == OTHER_USER_ID

    # 2. Re-add USER_ID -> fresh JWT with bumped epoch works, stale tok_proj STILL denied 401!
    p_inst2, p_epochs2 = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    assert p_epochs2["p"] == 1
    tok_readded = _mint_continuum_jwt(p_inst=p_inst2, p_epochs=p_epochs2)
    assert (await require_project_read_principal(_make_request(tok_readded))).subject == USER_ID
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok_proj))

    # 3. All-projects JWT ([PROJ_A, PROJ_B]) revoked immediately when ONLY PROJ_B membership is removed!
    all_inst, all_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id="all", allowed_project_ids=[PROJ_A, PROJ_B]
    )
    tok_all = _mint_continuum_jwt(
        project_id="all", allowed_project_ids=[PROJ_A, PROJ_B], p_inst=all_inst, p_epochs=all_epochs
    )
    assert (await require_project_read_principal(_make_request(tok_all))).conversation_scope == "all"
    enforced_continuum_env.incr(f"{NS}:project:{PROJ_B}:user:{USER_ID}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok_all))

    # 4. Org membership suspended/removed -> immediate 401
    enforced_continuum_env.incr(f"{NS}:org:{ORG_ID}:user:{USER_ID}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok_readded))

    # 5. Project deleted/archived -> immediate 401 even for OTHER_USER_ID
    enforced_continuum_env.incr(f"{NS}:project:{PROJ_A}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok_other))

    # 6. User suspended / logged out / revoke-all-sessions -> immediate 401
    u_inst, u_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_B
    )
    tok_b = _mint_continuum_jwt(project_id=PROJ_B, p_inst=u_inst, p_epochs=u_epochs)
    assert (await require_project_read_principal(_make_request(tok_b))).subject == USER_ID
    enforced_continuum_env.incr(f"{NS}:user:{USER_ID}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok_b))


@pytest.mark.asyncio
async def test_tb4_sec_04_multi_replica_and_redis_flush_fail_closed_401(
    enforced_continuum_env: FakeSharedRedis,
) -> None:
    """Multi-replica shared Redis consistency + Redis restart/flush invalidates ALL prior JWTs (401)."""
    # Replica A mints JWT
    p_inst, p_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    tok = _mint_continuum_jwt(p_inst=p_inst, p_epochs=p_epochs)

    # Replica B (fresh in-process state, zero local cache) verifies OK while active
    revocation_guard.reset_local_revocation_state_for_tests()
    assert (await require_project_read_principal(_make_request(tok))).subject == USER_ID

    # Simulate Redis restart / FLUSHALL (empty Redis -> live_inst is None!)
    enforced_continuum_env.flush_all()
    revocation_guard.reset_local_revocation_state_for_tests()
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok))

    # Even after a new login re-initializes instance_id to a fresh UUID, the pre-flush JWT MUST STAY 401!
    new_inst, _ = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=OTHER_USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    assert new_inst != p_inst
    with pytest.raises(AuthError):
        await require_project_read_principal(_make_request(tok))


@pytest.mark.asyncio
async def test_tb4_sec_05_redis_unavailable_fails_closed_503_including_real_unreachable_socket(
    enforced_continuum_env: FakeSharedRedis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redis outage MUST fail closed with 503 ServiceUnavailableError — NEVER accept stateless JWTs."""
    p_inst, p_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    tok = _mint_continuum_jwt(p_inst=p_inst, p_epochs=p_epochs)

    # 1. Simulated Redis outage
    enforced_continuum_env.down = True
    fake_session = MagicMock()
    with pytest.raises(ServiceUnavailableError):
        await revocation_guard.snapshot_principal_revocation_claims(
            user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
        )
    with pytest.raises(ServiceUnavailableError):
        await require_project_read_principal(_make_request(tok))
    with pytest.raises(ServiceUnavailableError):
        await get_current_user(_make_request(tok), token=tok, session=fake_session)
    with pytest.raises(ServiceUnavailableError):
        await _authenticate_user_principal(fake_session, tok)

    # 2. Real TCP failure against an unbound loopback port (unmocked _exec_redis_commands!)
    monkeypatch.undo()
    monkeypatch.setattr(settings, "auth_mode", "continuum")
    monkeypatch.setattr(settings, "secret_key", "wave4-security-tb4-test-secret-key-32bytes!")
    # Bind ephemeral port then close immediately so OS refuses TCP connection fast
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    closed_port = s.getsockname()[1]
    s.close()

    monkeypatch.setenv("SAG_REDIS_URL", f"redis://127.0.0.1:{closed_port}/0")
    monkeypatch.setenv("CONTINUUM_PRINCIPAL_REVOCATION_PREFIX", NS)
    with pytest.raises(ServiceUnavailableError):
        await require_project_read_principal(_make_request(tok))


@pytest.mark.asyncio
async def test_tb4_sec_06_in_flight_membership_revocation_caught_post_generation(
    enforced_continuum_env: FakeSharedRedis,
) -> None:
    """Membership revoked mid-request (after ingress auth passed) MUST withhold output in verify_live_evidence_authorization."""
    p_inst, p_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    tok = _mint_continuum_jwt(p_inst=p_inst, p_epochs=p_epochs)
    req = _make_request(tok)

    # Ingress succeeds while member is active
    principal: VerifiedPrincipal = await require_project_read_principal(req)
    assert principal.principal_revocation_instance == p_inst

    # Mid-generation: BE removes user from PROJ_A (bumps Redis project:user epoch)
    enforced_continuum_env.incr(f"{NS}:project:{PROJ_A}:user:{USER_ID}")

    # Post-generation pre-emit check MUST fail closed with source_revoked_in_flight
    res = await revocation_guard.verify_live_evidence_authorization(
        session=None,
        principal=principal,
        version_ids=["ver-1"],
        source_ids=["src-1"],
    )
    assert res.authorized is False
    assert res.reason == revocation_guard.REVOKED_IN_FLIGHT_REASON
    assert res.error == "principal_revoked_in_flight"

    # Also verify fail-closed if Redis drops mid-generation
    enforced_continuum_env.down = True
    res_down = await revocation_guard.verify_live_evidence_authorization(
        session=None,
        principal=principal,
        version_ids=["ver-1"],
    )
    assert res_down.authorized is False
    assert res_down.error == "principal_revocation_unavailable"


@pytest.mark.asyncio
async def test_tb4_sec_07_single_mget_dedup_within_request_but_fresh_across_requests(
    enforced_continuum_env: FakeSharedRedis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same request sharing get_current_user + require_project_read_principal runs 1 MGET, while next request runs fresh MGET."""
    fake_user = SimpleNamespace(id=USER_ID, is_active=True, email="continuum-test@sag.invalid")
    monkeypatch.setattr("sag_api.core.deps.get_user", AsyncMock(return_value=fake_user))
    fake_session = MagicMock()

    p_inst, p_epochs = await revocation_guard.snapshot_principal_revocation_claims(
        user_id=USER_ID, organization_id=ORG_ID, project_id=PROJ_A
    )
    tok = _mint_continuum_jwt(p_inst=p_inst, p_epochs=p_epochs)
    enforced_continuum_env.calls.clear()

    # Request 1: both dependencies share the same Request object -> 1 Redis MGET
    req1 = _make_request(tok)
    await get_current_user(req1, token=tok, session=fake_session)
    await require_project_read_principal(req1)
    assert len(enforced_continuum_env.calls) == 1

    # Revoke before Request 2 -> fresh Request object MUST NOT reuse Request 1 memo!
    enforced_continuum_env.incr(f"{NS}:user:{USER_ID}")
    req2 = _make_request(tok)
    with pytest.raises(AuthError):
        await require_project_read_principal(req2)
    assert len(enforced_continuum_env.calls) == 2
    await asyncio.sleep(0)
