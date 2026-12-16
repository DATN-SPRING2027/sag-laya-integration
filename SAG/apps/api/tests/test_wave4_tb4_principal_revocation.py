"""Unit tests for Wave 4 Priority 0 (TB4) Direct SAG JWT Principal Revocation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jwt
import pytest

from sag_api.core.config import settings
from sag_api.core.errors import AuthError, ServiceUnavailableError
from sag_api.core.principal_assertion import VerifiedPrincipal, require_project_read_principal
from sag_api.core.security import (
    CONTINUUM_JWT_AUDIENCE,
    CONTINUUM_JWT_ISSUER,
    create_access_token,
    decode_token,
)
from sag_api.services import revocation_guard as rg


class _FakeRedisStore:
    """Deterministic in-memory Redis simulator matching _exec_redis_commands semantics."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.down: bool = False
        self.calls: list[list[tuple[Any, ...]]] = []

    async def exec(self, _redis_url: str, commands: list[tuple[Any, ...]], **_kw: Any) -> list[Any]:
        self.calls.append(list(commands))
        if self.down:
            raise ConnectionError("Redis unavailable (simulated outage)")
        out: list[Any] = []
        for cmd in commands:
            op = str(cmd[0]).upper()
            if op == "SETNX":
                key, val = str(cmd[1]), str(cmd[2])
                if key not in self.data:
                    self.data[key] = val
                    out.append(1)
                else:
                    out.append(0)
            elif op == "MGET":
                out.append([self.data.get(str(k)) for k in cmd[1:]])
            elif op == "INCR":
                key = str(cmd[1])
                nxt = int(self.data.get(key, "0")) + 1
                self.data[key] = str(nxt)
                out.append(nxt)
            else:
                raise AssertionError(f"Unsupported fake Redis op: {op}")
        return out

    def incr(self, key: str) -> int:
        nxt = int(self.data.get(key, "0")) + 1
        self.data[key] = str(nxt)
        return nxt

    def flush(self) -> None:
        self.data.clear()


class _FakeHeaders:
    def __init__(self, pairs: dict[str, str]) -> None:
        self._pairs = {k.lower(): v for k, v in pairs.items()}

    def getlist(self, name: str) -> list[str]:
        val = self._pairs.get(name.lower())
        return [val] if val is not None else []


def _fake_request(token: str) -> Any:
    return SimpleNamespace(
        headers=_FakeHeaders({"authorization": f"Bearer {token}"}),
        state=SimpleNamespace(),
    )


def _setup_continuum_redis(monkeypatch: pytest.MonkeyPatch) -> _FakeRedisStore:
    rg.reset_local_revocation_state_for_tests()
    store = _FakeRedisStore()
    monkeypatch.setattr(settings, "auth_mode", "continuum")
    monkeypatch.setenv("SAG_REDIS_URL", "redis://127.0.0.1:6380/0")
    monkeypatch.setattr(rg, "_exec_redis_commands", store.exec)
    return store


@pytest.mark.asyncio
async def test_continuum_jwt_embeds_iss_aud_p_inst_and_revokes_immediately_across_all_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _setup_continuum_redis(monkeypatch)
    ns = rg.principal_revocation_namespace()
    uid = "507f1f77bcf86cd7994390AA"
    org = "607f1f77bcf86cd7994390BB"
    proj = "707f1f77bcf86cd7994390CC"

    p_inst, p_epochs = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    token = create_access_token(
        uid,
        extra={
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-1",
            "p_inst": p_inst,
            "p_epochs": p_epochs,
        },
    )
    decoded = decode_token(token)
    assert decoded["iss"] == CONTINUUM_JWT_ISSUER
    assert decoded["aud"] == CONTINUUM_JWT_AUDIENCE
    assert decoded["p_inst"] == p_inst
    assert decoded["p_epochs"] == {"u": 0, "o": 0, "p": 0, "pa": 0}

    # 1) Active member passes & populates per-request memo
    req = _fake_request(token)
    principal = await require_project_read_principal(req)
    assert principal.subject == uid
    assert principal.principal_revocation_instance == p_inst
    mget_before = len(store.calls)
    await rg.verify_continuum_principal_token_claims(decoded, request=req)
    assert len(store.calls) == mget_before  # memoized within same request only!

    # 2) Project membership removed (even with mixed-case IDs!) -> immediate 401
    store.incr(f"{ns}:project:{proj.lower()}:user:{uid.lower()}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(token))

    # 3) Re-minted token after re-add works; org suspend -> immediate 401
    p_inst2, p_epochs2 = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    assert p_epochs2["p"] == 1
    tok2 = create_access_token(
        uid,
        extra={
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-2",
            "p_inst": p_inst2,
            "p_epochs": p_epochs2,
        },
    )
    await require_project_read_principal(_fake_request(tok2))
    store.incr(f"{ns}:org:{org.lower()}:user:{uid.lower()}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(tok2))

    # 4) User logout / suspend -> immediate 401; project delete/archive -> immediate 401
    p_inst3, p_epochs3 = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    tok3 = create_access_token(
        uid,
        extra={
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-3",
            "p_inst": p_inst3,
            "p_epochs": p_epochs3,
        },
    )
    store.incr(f"{ns}:user:{uid.lower()}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(tok3))

    p_inst4, p_epochs4 = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    tok4 = create_access_token(
        uid,
        extra={
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-4",
            "p_inst": p_inst4,
            "p_epochs": p_epochs4,
        },
    )
    store.incr(f"{ns}:project:{proj.lower()}")
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(tok4))


@pytest.mark.asyncio
async def test_redis_flush_invalidates_prior_tokens_and_redis_outage_fails_closed_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _setup_continuum_redis(monkeypatch)
    uid = "507f1f77bcf86cd799439011"
    org = "607f1f77bcf86cd799439022"
    proj = "707f1f77bcf86cd799439033"

    p_inst, p_epochs = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    token = create_access_token(
        uid,
        extra={
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-flush",
            "p_inst": p_inst,
            "p_epochs": p_epochs,
        },
    )

    # Redis outage -> FAIL CLOSED 503 on both verify and new mint!
    store.down = True
    with pytest.raises(ServiceUnavailableError):
        await require_project_read_principal(_fake_request(token))
    with pytest.raises(ServiceUnavailableError):
        await rg.snapshot_principal_revocation_claims(
            user_id=uid, organization_id=org, project_id=proj
        )

    # Redis recovers AFTER flush -> old instance_id is gone/rotated -> immediate 401!
    store.down = False
    store.flush()
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(token))
    # Even after a new mint initializes a fresh instance_id, old token STILL gets 401
    new_inst, _ = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    assert new_inst != p_inst
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(token))


@pytest.mark.asyncio
async def test_missing_binding_or_wrong_iss_aud_rejected_and_inflight_guard_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _setup_continuum_redis(monkeypatch)
    ns = rg.principal_revocation_namespace()
    uid = "507f1f77bcf86cd799439011"
    org = "607f1f77bcf86cd799439022"
    proj = "707f1f77bcf86cd799439033"

    # Legacy stateless JWT missing p_inst / p_epochs -> 401
    legacy_tok = create_access_token(
        uid,
        extra={
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-legacy",
        },
    )
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(legacy_tok))

    # Wrong aud/iss -> PyJWTError -> 401
    bad_aud = jwt.encode(
        {
            "sub": uid,
            "auth_mode": "continuum",
            "iss": "other-issuer",
            "aud": "other-aud",
            "org_id": org,
            "tenant_id": org,
            "project_id": proj,
            "security_partition": proj,
            "jti": "jti-bad",
            "iat": 1_700_000_000,
            "exp": 2_000_000_000,
        },
        settings.secret_key,
        algorithm="HS256",
    )
    with pytest.raises(AuthError):
        await require_project_read_principal(_fake_request(bad_aud))

    # In-flight revocation inside verify_live_evidence_authorization blocks post-generation!
    p_inst, p_epochs = await rg.snapshot_principal_revocation_claims(
        user_id=uid, organization_id=org, project_id=proj
    )
    principal = VerifiedPrincipal(
        subject=uid,
        organization_id=org,
        allowed_project_ids=frozenset({proj}),
        issuer=CONTINUUM_JWT_ISSUER,
        key_id="sag-hs256-session",
        token_id="jti-inflight",
        issued_at=1_700_000_000,
        expires_at=2_000_000_000,
        tenant_id=org,
        allowed_partition_ids=frozenset({proj}),
        principal_revocation_instance=p_inst,
        principal_revocation_epochs=p_epochs,
    )
    store.incr(f"{ns}:project:{proj.lower()}:user:{uid.lower()}")
    res = await rg.verify_live_evidence_authorization(
        session=None,
        principal=principal,
        version_ids=["v-1"],
    )
    assert res.authorized is False
    assert res.reason == rg.REVOKED_IN_FLIGHT_REASON
    assert res.error == "principal_revoked_in_flight"
